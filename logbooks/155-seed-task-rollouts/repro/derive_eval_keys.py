#!/usr/bin/env python3
"""Derive reference answers for the seven fuzzed eval sources.

The published fuzzed rows carry no reference answer: the fuzzer was asked to emit a problem
only. A row can still be graded if a reference answer is derived independently of the model
under test, so this job solves each shipped task twice with two different non-GLM models and
keeps the answer only when both agree. Keys are published beside the parquet; the parquet is
not modified.
"""
from __future__ import annotations

import argparse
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
UA = "curl/8.0"
SECRET_DIR = Path("/run/rigging/secrets")
SOLVERS = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "moonshotai/Kimi-K3.1-Pro")
EVAL_SLUGS = {
    "bytedance_seed_beyondaime",
    "cyberagent_adtec",
    "facebook_advancedif",
    "openstellarteam_chinese_simpleqa",
    "bytedance_seed_discox",
    "abachaa_medec",
    "marcusm117_proofnet_verified",
}
STATEMENT_LIMIT = 8000
KEY_SEED = 20261221

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("evalkeys")


def together_key() -> str:
    key = os.environ.get("TOGETHER_API_KEY")
    if key:
        return key
    for name in ("TOGETHER_API_KEY", "together_api_key"):
        path = SECRET_DIR / name
        if path.exists():
            text = path.read_text().strip()
            return text.split("=", 1)[1].strip() if text.startswith("TOGETHER_API_KEY=") else text
    raise RuntimeError(f"no TOGETHER_API_KEY in the environment or {SECRET_DIR}")


def call(model: str, prompt: str, max_tokens: int = 1024) -> str:
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": max_tokens}
    ).encode()
    last: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=body,
                headers={"Authorization": f"Bearer {together_key()}", "Content-Type": "application/json", "User-Agent": UA},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode())["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{model} failed: {last}")


def normalise(answer: str) -> str:
    text = answer.strip().splitlines()[-1] if answer.strip() else ""
    text = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip().strip(".").lower()
    return text


SOLVE_PROMPT = (
    "Solve the task below and reply with ONE line, exactly `FINAL ANSWER: <answer>`. "
    "Give only the final answer value, not the reasoning.\n\n{task}"
)


def derive(task: str) -> dict[str, Any]:
    prompt = SOLVE_PROMPT.format(task=task[:STATEMENT_LIMIT])
    a = normalise(call(SOLVERS[0], prompt))
    b = normalise(call(SOLVERS[1], prompt))
    agree = bool(a) and a == b
    return {"a": a, "b": b, "agree": agree}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shipped", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-source", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq

    fs, path = fsspec.core.url_to_fs(args.shipped)
    payload = fs.cat_file(path)
    import io

    tbl = pq.read_table(io.BytesIO(payload), columns=["TASK", "TASK_ID", "SOURCE"])

    by_slug: dict[str, list[dict[str, str]]] = {s: [] for s in EVAL_SLUGS}
    for task, tid, source in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist(), tbl["SOURCE"].to_pylist()):
        slug = (tid or "").split(":", 1)[0]
        slug = slug[: -len("_fuzzed")] if slug.endswith("_fuzzed") else slug
        if slug in by_slug:
            by_slug[slug].append({"task": task or "", "task_id": tid or "", "source": source or ""})

    out_rows: list[dict[str, Any]] = []
    for slug, rows in sorted(by_slug.items()):
        rng = random.Random(f"{slug}:{KEY_SEED}")
        picked = rows if len(rows) <= args.per_source else rng.sample(rows, args.per_source)
        log.info("[%s] deriving keys for %d/%d rows", slug, len(picked), len(rows))
        results: list[dict[str, Any] | None] = [None] * len(picked)

        def work(i: int, row: dict[str, str]) -> tuple[int, dict[str, Any]]:
            rec = {
                "slug": slug,
                "source": row["source"],
                "task_id": row["task_id"],
                "task_sha256": hashlib.sha256(row["task"].encode()).hexdigest(),
                "solvers": list(SOLVERS),
            }
            try:
                rec.update(derive(row["task"]))
            except Exception as exc:  # noqa: BLE001 - reported per row
                rec.update({"error": f"{type(exc).__name__}: {exc}"[:200], "agree": False})
            return i, rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, i, row) for i, row in enumerate(picked)]
            for fut in concurrent.futures.as_completed(futs):
                i, rec = fut.result()
                results[i] = rec
        agreed = [r for r in results if r and r.get("agree")]
        log.info("[%s] keys agreed %d/%d", slug, len(agreed), len(picked))
        for rec in results:
            if rec and rec.get("agree"):
                rec["key"] = rec["a"]
                out_rows.append(rec)
            elif rec:
                rec["key"] = None
                out_rows.append(rec)

    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    path_out = f"{root}/eval_reference_keys.jsonl"
    with fs_out.open(path_out, "wb") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False).encode() + b"\n")
    summary = {
        "keys_path": path_out,
        "solvers": list(SOLVERS),
        "seed": KEY_SEED,
        "per_slug": {
            slug: {
                "rows": sum(1 for r in out_rows if r["slug"] == slug),
                "keys": sum(1 for r in out_rows if r["slug"] == slug and r.get("key")),
            }
            for slug in sorted(by_slug)
        },
    }
    with fs_out.open(f"{root}/eval_reference_keys_summary.json", "wb") as fh:
        fh.write(json.dumps(summary, indent=2).encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
