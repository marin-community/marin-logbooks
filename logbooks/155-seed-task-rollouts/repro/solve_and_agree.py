#!/usr/bin/env python3
"""Make the fuzzed eval items gradable by "solve and agree" (user decision 2026-12-17 21:10).

For each fuzzed item: eight solves, four with GLM-5.3-Flash on Together and four with
deepseek/deepseek-v4.1-flash-1017 on OpenRouter. An item keeps a reference answer only when at
least six of the eight agree and both model majorities name that same answer; the surviving
answer becomes the reference and the grader is the source's own exact or numeric checker.
Free-form sources cannot be settled by agreement: they are graded by a reference-free rubric
judge and flagged as weaker.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
UA = "curl/8.0"
SECRET_DIR = Path("/run/rigging/secrets")
GLM = "zai-org/GLM-5.3-Flash"
DEEPSEEK = "deepseek/deepseek-v4.1-flash-1017"
SOLVES_PER_MODEL = 4
MIN_AGREEMENT = 6
KEY_SEED = 20261222
ITEMS_PER_SOURCE = 80
SOURCE_LIMIT = 12000

# Answer format per source. Free-form sources have no extractable answer and take the rubric path.
FORMATS = {
    "bytedance_seed_beyondaime": "integer",
    "openstellarteam_chinese_simpleqa": "short",
}
FREE_FORM = {
    "cyberagent_adtec",
    "facebook_advancedif",
    "bytedance_seed_discox",
    "abachaa_medec",
    "marcusm117_proofnet_verified",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("solve_and_agree")


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        if "=" in text and text.split("=", 1)[0].strip() == name:
            return text.split("=", 1)[1].strip()
        return text
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def call(url: str, key: str, model: str, prompt: str, temperature: float, max_tokens: int = 2048) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
    ).encode()
    last: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": UA},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode())["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{model} failed: {last}")


def extract_answer(text: str, fmt: str) -> str:
    declared = re.findall(r"(?:FINAL ANSWER|ANSWER)\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    raw = declared[-1] if declared else (text.strip().splitlines()[-1] if text.strip() else "")
    raw = raw.strip().strip("*_`\"' ")
    if fmt == "integer":
        nums = re.findall(r"-?\d+", raw.replace(",", ""))
        return nums[-1] if nums else ""
    raw = re.sub(r"^(答案|answer)\s*[:：]\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s+", " ", raw).strip().strip(".").lower()
    return raw[:200]


SOLVE_PROMPT = (
    "Solve the task below. Reply with exactly one line, `FINAL ANSWER: <answer>`, containing only "
    "the final answer value: {hint}\n\n{task}"
)
HINTS = {
    "integer": "a single integer",
    "short": "a short factual phrase, no explanation",
}


def solve_item(task: str, slug: str, glm_key: str, or_key: str) -> dict[str, Any]:
    fmt = FORMATS[slug]
    prompt = SOLVE_PROMPT.format(hint=HINTS[fmt], task=task[:SOURCE_LIMIT])
    jobs: list[tuple[str, str, str, float]] = []
    for i in range(SOLVES_PER_MODEL):
        jobs.append(("glm", TOGETHER_URL, glm_key, 0.0 if i == 0 else 0.7))
        jobs.append(("ds", OPENROUTER_URL, or_key, 0.0 if i == 0 else 0.7))
    answers: list[dict[str, str]] = []
    for family, url, key, temp in jobs:
        model = GLM if family == "glm" else DEEPSEEK
        try:
            text = call(url, key, model, prompt, temp)
            answers.append({"family": family, "answer": extract_answer(text, fmt)})
        except Exception as exc:  # noqa: BLE001 - an item records its own failures
            answers.append({"family": family, "answer": f"<error {type(exc).__name__}>"})
    by_family: dict[str, list[str]] = collections.defaultdict(list)
    for a in answers:
        by_family[a["family"]].append(a["answer"])
    counts = collections.Counter(a["answer"] for a in answers)
    top, top_n = counts.most_common(1)[0] if counts else ("", 0)
    majors = []
    for family in ("glm", "ds"):
        fam_counts = collections.Counter(by_family[family])
        majors.append(fam_counts.most_common(1)[0][0] if fam_counts else "")
    kept = bool(top) and top_n >= MIN_AGREEMENT and all(m == top for m in majors)
    return {
        "format": fmt,
        "answers": answers,
        "agreement": top_n,
        "majorities": majors,
        "key": top if kept else None,
        "kept": kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shipped", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--items-per-source", type=int, default=ITEMS_PER_SOURCE)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    import io

    import fsspec
    import pyarrow.parquet as pq

    glm_key = secret("TOGETHER_API_KEY")
    or_key = secret("OPENROUTER_API_KEY")
    fs, path = fsspec.core.url_to_fs(args.shipped)
    tbl = pq.read_table(io.BytesIO(fs.cat_file(path)), columns=["TASK", "TASK_ID", "SOURCE"])

    by_slug: dict[str, list[dict[str, str]]] = {s: [] for s in list(FORMATS) + sorted(FREE_FORM)}
    for task, tid, source in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist(), tbl["SOURCE"].to_pylist()):
        slug = (tid or "").split(":", 1)[0]
        slug = slug[: -len("_fuzzed")] if slug.endswith("_fuzzed") else slug
        if slug in by_slug:
            by_slug[slug].append({"task": task or "", "task_id": tid or "", "source": source or ""})

    rows_out: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    for slug in sorted(by_slug):
        items = by_slug[slug]
        rng = random.Random(f"{slug}:{KEY_SEED}")
        picked = items if len(items) <= args.items_per_source else rng.sample(items, args.items_per_source)
        if slug in FREE_FORM:
            stats[slug] = {
                "items_in_source": len(items),
                "items_sampled": len(picked),
                "mode": "rubric_judge",
                "kept": 0,
                "dropped": 0,
                "agreement_rate": None,
                "note": "free-form answers cannot be settled by agreement; graded by a reference-free rubric judge and flagged weaker",
            }
            log.info("[%s] free-form: rubric judge for %d sampled items", slug, len(picked))
            continue
        log.info("[%s] solving %d/%d items x8", slug, len(picked), len(items))
        results: list[dict[str, Any] | None] = [None] * len(picked)

        def work(i: int, item: dict[str, str]) -> tuple[int, dict[str, Any]]:
            rec = {
                "slug": slug,
                "source": item["source"],
                "task_id": item["task_id"],
                "task_sha256": hashlib.sha256(item["task"].encode()).hexdigest(),
                "format": FORMATS[slug],
                "models": {"glm": GLM, "deepseek": DEEPSEEK},
                "min_agreement": MIN_AGREEMENT,
            }
            try:
                rec.update(solve_item(item["task"], slug, glm_key, or_key))
            except Exception as exc:  # noqa: BLE001 - one item must not stop the source
                rec.update({"error": f"{type(exc).__name__}: {exc}"[:200], "key": None, "kept": False})
            return i, rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, i, item) for i, item in enumerate(picked)]
            for fut in concurrent.futures.as_completed(futs):
                i, rec = fut.result()
                results[i] = rec
        kept = [r for r in results if r and r.get("kept")]
        agreements = [r.get("agreement", 0) for r in results if r]
        stats[slug] = {
            "items_in_source": len(items),
            "items_sampled": len(picked),
            "mode": "solve_and_agree",
            "kept": len(kept),
            "dropped": len(picked) - len(kept),
            "agreement_rate": round(sum(agreements) / max(1, len(agreements)) / 8, 3),
            "note": f">= {MIN_AGREEMENT}/8 with both model majorities matching",
        }
        log.info("[%s] kept %d/%d (mean agreement %.1f/8)", slug, len(kept), len(picked), 8 * stats[slug]["agreement_rate"])
        for rec in results:
            if rec:
                rows_out.append(rec)

    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    keys_path = f"{root}/eval_reference_keys.jsonl"
    with fs_out.open(keys_path, "wb") as fh:
        for rec in rows_out:
            fh.write(json.dumps(rec, ensure_ascii=False).encode() + b"\n")
    summary = {
        "protocol": "solve and agree, 4x GLM-5.3-Flash + 4x DeepSeek-V4.1-Flash, keep >=6/8 with both majorities matching",
        "keys_path": keys_path,
        "seed": KEY_SEED,
        "per_source": stats,
    }
    with fs_out.open(f"{root}/eval_reference_keys_summary.json", "wb") as fh:
        fh.write(json.dumps(summary, indent=2).encode())
    print(json.dumps(summary["per_source"], indent=2))


if __name__ == "__main__":
    sys.exit(main())
