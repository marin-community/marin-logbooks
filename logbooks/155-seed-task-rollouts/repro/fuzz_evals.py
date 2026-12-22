#!/usr/bin/env python3
"""Generate decontaminated fuzzed variants for the 7 eval sources using
Ricardo Olmedo's synth-data method (rdolmedo/synth-data @ d1498ae96e77276766eb06f653e2a4a7b3d4d9ef):
  1. Read eval benchmark ONLY for class-level stats & decontamination index (never emitted).
  2. Synthesize brand-new tasks from domain/taxonomy facets blind to original test items.
  3. Filter out any candidate with 8-gram (or 12-char CJK) overlap or high Jaccard similarity
     against any original eval item, plus exact/near duplicates.
  4. Write fuzzed per-source parquet + meta.json to regional S3.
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
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

from build_seed_tasks import (
    MASTER_SEED,
    SCHEMA,
    load_csv_sampled,
    load_github_source,
    load_jsonl_sampled,
    load_parquet_sampled,
    pick_hf_files,
    render_generic_row,
    source_rng,
)
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fuzz_evals")

SYNTH_DATA_COMMIT = "d1498ae96e77276766eb06f653e2a4a7b3d4d9ef"
SYNTH_DATA_REF = f"rdolmedo/synth-data@{SYNTH_DATA_COMMIT}"

# Target fuzzed counts & domain/format specs per eval source (blind to original test items)
EVAL_SPECS: dict[str, dict[str, Any]] = {
    "bytedance_seed_beyondaime": {
        "target": 200,
        "cjk": False,
        "facets": [
            "combinatorics & graph counting", "number theory & modular arithmetic",
            "Euclidean & analytic geometry", "polynomials & functional equations",
            "probability & expected value", "recurrences & generating functions",
            "inequalities & optimization", "complex numbers & trigonometry",
        ],
        "prompt": (
            "Write a brand-new, challenging Olympiad-level mathematics problem (AIME / BeyondAIME difficulty) "
            "whose unique final answer is a non-negative integer. Include all definitions and constraints cleanly "
            "so the problem is completely self-contained. Output ONLY the problem statement (no solution, no answer)."
        ),
    },
    "marcusm117_proofnet_verified": {
        "target": 365,
        "cjk": False,
        "facets": [
            "real analysis (sequences, continuity, compactness)", "abstract algebra (groups, rings, ideals)",
            "linear algebra (eigenvalues, inner product spaces)", "point-set topology (connectedness, Hausdorff spaces)",
            "complex analysis (holomorphic functions, contour integrals)", "number theory (primes, congruences, divisibility)",
            "measure theory & integration", "combinatorics & finite sets",
        ],
        "prompt": (
            "Write a brand-new undergraduate mathematics theorem to be proved in Lean 4 (Mathlib style). "
            "Provide both a concise informal statement and a valid Lean 4 theorem signature ending with `:= by sorry` "
            "(using standard Mathlib imports like `import Mathlib`). Output ONLY the task prompt with the informal "
            "statement and Lean 4 theorem signature (no proof)."
        ),
    },
    "facebook_advancedif": {
        "target": 500,
        "cjk": False,
        "facets": [
            "technical documentation with strict structural constraints", "business memo with exact word/paragraph/format rules",
            "creative writing with lexical & persona constraints", "comparative analysis with table & citation rules",
            "step-by-step tutorial with forbidden words & section headers", "policy brief with exact bullet counts & tone constraints",
            "data summary with JSON + prose hybrid formatting", "multilingual/bilingual communication with formatting rules",
        ],
        "prompt": (
            "Write a brand-new, complex instruction-following prompt with 4 to 7 distinct, verifiable, non-contradictory "
            "constraints (combining content requirements, formatting/structure, length bounds, lexical/keyword rules, "
            "and tone/audience). Make the scenario realistic and self-contained. Output ONLY the user prompt (no answer)."
        ),
    },
    "openstellarteam_chinese_simpleqa": {
        "target": 500,
        "cjk": True,
        "facets": [
            "中国历史与考古", "自然科学与物理化学", "世界地理与人文", "文学艺术与电影",
            "现代科技与计算机", "医学与生命科学", "体育与重大赛事", "经济金融与法律",
        ],
        "prompt": (
            "用中文编写一个全新的、客观的、有唯一确定简短答案的事实性问答题目（类似 Chinese-SimpleQA 风格，"
            "考察具体历史事件、人物、作品、科学事实或地理信息，答案不随时间变化）。仅输出问题本身，不要输出答案。"
        ),
    },
    "bytedance_seed_discox": {
        "target": 500,
        "cjk": False,
        "facets": [
            "literary fiction passage (English <-> Chinese)", "legal/contractual clause (English <-> Chinese)",
            "scientific abstract with terminology (English <-> Chinese)", "news editorial with idioms & discourse markers (English <-> Chinese)",
            "technical product manual (English <-> Chinese)", "historical essay with cultural references (English <-> Chinese)",
            "dialogue/screenplay with pragmatic nuance (English <-> Chinese)", "financial report commentary (English <-> Chinese)",
        ],
        "prompt": (
            "Write a brand-new professional translation task (DiscoX style) containing a coherent 3-to-5-sentence "
            "source passage with discourse-level challenges (coreference, idioms, domain terminology, register) and "
            "clear instructions specifying the target language and register. Output ONLY the translation task prompt "
            "(including the source passage), with no reference translation."
        ),
    },
    "abachaa_medec": {
        "target": 500,
        "cjk": False,
        "facets": [
            "cardiology clinical vignette (diagnosis or management)", "infectious disease clinical note (antibiotic choice/dosing)",
            "endocrinology & metabolism note (lab interpretation)", "neurology presentation (imaging/workup)",
            "pediatrics clinical note (vaccination or weight-based care)", "emergency medicine triage note",
            "pulmonology & critical care vignette", "gastroenterology & hepatology note",
        ],
        "prompt": (
            "Write a brand-new medical error detection task (MEDEC style): present a concise, realistic 5-to-8-sentence "
            "clinical note (either containing one subtle medical error in diagnosis, pharmacotherapy, diagnostic workup, "
            "or causal organism, OR completely error-free) and ask the responder to identify whether an error is present, "
            "quote the erroneous sentence if so, and provide the corrected sentence. Output ONLY the task prompt with the "
            "clinical note (no ground-truth label or correction)."
        ),
    },
    "cyberagent_adtec": {
        "target": 500,
        "cjk": False,
        "facets": [
            "consumer electronics e-commerce product", "SaaS productivity tool for small businesses",
            "sustainable fashion & apparel brand", "specialty food & beverage subscription",
            "travel & hospitality seasonal campaign", "fitness & wellness mobile app",
            "home & garden smart appliance", "online education & skill-building course",
        ],
        "prompt": (
            "Write a brand-new advertisement copywriting & evaluation task (AdTEC style): provide a fictional brand/product "
            "brief (product features, target audience, platform/channel, character limits, and compliance/tone constraints) "
            "and ask the responder to craft high-CTR ad copy satisfying every constraint. Output ONLY the task prompt "
            "(no sample ad copy or answer)."
        ),
    },
}


def get_openrouter_key() -> str:
    for p in ("/run/rigging/secrets/OPENROUTER_API_KEY",):
        if Path(p).is_file():
            return Path(p).read_text(encoding="utf-8").strip()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not found in /run/rigging/secrets or env")
    return key


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def shingles(text: str, cjk: bool) -> set[str]:
    norm = normalize_text(text)
    if cjk:
        compact = re.sub(r"\s+", "", norm)
        n = 12
        return {compact[i:i + n] for i in range(max(0, len(compact) - n + 1))} if len(compact) >= n else {compact}
    words = re.findall(r"[a-z0-9]+", norm)
    n = 8
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))} if len(words) >= n else set()


def token_set(text: str, cjk: bool) -> set[str]:
    norm = normalize_text(text)
    if cjk:
        compact = re.sub(r"\s+", "", norm)
        return {compact[i:i + 2] for i in range(max(0, len(compact) - 1))}
    return set(re.findall(r"[a-z0-9]{3,}", norm))


def load_original_eval_texts(src: dict[str, Any]) -> list[str]:
    """Load original eval texts ONLY to build the decontamination index (never emitted)."""
    rng = source_rng(f"decon:{src['slug']}")
    api = HfApi(token=None)
    with tempfile.TemporaryDirectory(prefix=f"decon_{src['slug'][:16]}_") as td:
        tmp_dir = Path(td)
        if src["kind"] == "gh":
            raw_rows, _, _ = load_github_source(src, rng, tmp_dir)
        else:
            all_files = api.list_repo_files(src["repo"], revision=src["revision"], repo_type="dataset")
            kind, matched = pick_hf_files(all_files, src.get("subset"))
            if kind == "parquet":
                raw_rows, _, _ = load_parquet_sampled(src["repo"], src["revision"], matched, rng, None, tmp_dir)
            elif kind == "jsonl":
                raw_rows, _, _ = load_jsonl_sampled(src["repo"], src["revision"], matched, rng, None, tmp_dir)
            elif kind == "csv":
                raw_rows, _, _ = load_csv_sampled(src["repo"], src["revision"], matched, rng, None, tmp_dir)
            else:
                raw_rows = []
        texts = []
        for r in raw_rows:
            t, _, _ = render_generic_row(r, src)
            if t:
                texts.append(t)
        return texts


def call_openrouter_batch(
    api_key: str,
    model: str,
    spec: dict[str, Any],
    facet: str,
    batch_size: int,
    seed_tag: str,
) -> list[str]:
    sys_msg = (
        "You are an expert synthetic benchmark task author following strict anti-contamination rules. "
        "Return a JSON object with a single key `tasks` containing a list of distinct, self-contained task prompt strings. "
        "Never include solutions, reference answers, or explanations."
    )
    user_msg = (
        f"Domain/Facet: {facet}\n"
        f"Diversity Seed: {seed_tag}\n"
        f"Count: {batch_size} completely distinct tasks.\n\n"
        f"Instructions:\n{spec['prompt']}\n\n"
        f"Return valid JSON ONLY in the form: {{\"tasks\": [\"...\", ...]}}"
    )
    payload = {
        "model": model,
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://marin.community",
            "X-Title": "marin-seed-tasks-fuzz",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            # Strip markdown code fences if present
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
            parsed = json.loads(content)
            tasks = parsed.get("tasks") if isinstance(parsed, dict) else parsed
            if isinstance(tasks, list):
                return [str(t).strip() for t in tasks if isinstance(t, str) and len(t.strip()) >= 15]
            return []
        except Exception as e:
            if attempt == 3:
                log.warning("OpenRouter batch failed (%s): %s", seed_tag, str(e)[:120])
                return []
            time.sleep(2 ** attempt)
    return []


def fuzz_one_eval(
    src: dict[str, Any],
    s3_prefix: str,
    api_key: str,
    model: str,
    workers: int,
    force: bool,
) -> dict[str, Any]:
    slug = src["slug"]
    spec = EVAL_SPECS[slug]
    target = spec["target"]
    cjk = spec["cjk"]

    fs, root_path = fsspec.core.url_to_fs(s3_prefix)
    per_dir = f"{root_path.rstrip('/')}/per_source"
    pq_path = f"{per_dir}/{slug}.parquet"
    meta_path = f"{per_dir}/{slug}.meta.json"

    if not force and fs.exists(meta_path) and fs.exists(pq_path):
        existing = json.loads(fs.cat_file(meta_path).decode("utf-8"))
        if existing.get("status") == "ok" and existing.get("fuzzed"):
            log.info("[%s] SKIP already fuzzed (%d rows)", slug, existing["kept_rows"])
            return existing

    log.info("[%s] Loading original eval items for decontamination index...", slug)
    orig_texts = load_original_eval_texts(src)
    orig_shingles: set[str] = set()
    orig_tok_sets: list[set[str]] = []
    for t in orig_texts:
        orig_shingles.update(shingles(t, cjk))
        ts = token_set(t, cjk)
        if ts:
            orig_tok_sets.append(ts)
    log.info("[%s] Decontam index built: %d original items, %d shingles", slug, len(orig_texts), len(orig_shingles))

    rng = source_rng(f"fuzz:{slug}")
    batch_size = 5
    # Oversample by 20% to cover any decontam/dup drops
    num_batches = int((target * 1.25 + batch_size - 1) // batch_size)
    jobs = [
        (spec["facets"][i % len(spec["facets"])], f"{slug}-b{i:04d}-{rng.randint(10000, 99999)}")
        for i in range(num_batches)
    ]

    candidates: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(call_openrouter_batch, api_key, model, spec, facet, batch_size, tag)
            for facet, tag in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            candidates.extend(fut.result())

    # Decontaminate + deduplicate
    kept_texts: list[str] = []
    seen_norm: set[str] = set()
    seen_shingles: set[str] = set()
    dropped_decontam = 0
    dropped_dup = 0

    for cand in candidates:
        if len(kept_texts) >= target:
            break
        norm = normalize_text(cand)
        if norm in seen_norm:
            dropped_dup += 1
            continue
        sh = shingles(cand, cjk)
        if sh and (sh & orig_shingles):
            dropped_decontam += 1
            continue
        # Jaccard check against original items
        ct = token_set(cand, cjk)
        contaminated = False
        if ct:
            for ots in orig_tok_sets:
                inter = len(ct & ots)
                if inter and (inter / len(ct | ots)) >= 0.40:
                    contaminated = True
                    break
        if contaminated:
            dropped_decontam += 1
            continue
        if sh and (sh & seen_shingles):
            dropped_dup += 1
            continue
        seen_norm.add(norm)
        seen_shingles.update(sh)
        kept_texts.append(cand)

    rev_str = f"{src['repo']}@{src['revision']}+fuzzed:{SYNTH_DATA_REF}"
    out_rows = [
        {
            "TASK": txt,
            "SOURCE": f"{src['label']} (fuzzed)",
            "MODEL": "",
            "HARNESS": "",
            "RESPONSE": "",
            "GRADER": f"{src['grader']} [fuzzed variant via {SYNTH_DATA_REF}; no original eval items]",
            "LICENSE": src["license"],
            "TASK_ID": f"{slug}_fuzzed:{i:05d}",
            "BACKEND": "",
            "REVISION": rev_str,
            "ENV_SPEC": "",
        }
        for i, txt in enumerate(kept_texts)
    ]

    meta = {
        "slug": slug,
        "source": f"{src['label']} (fuzzed)",
        "repo": src["repo"],
        "revision": src["revision"],
        "fuzz_method": SYNTH_DATA_REF,
        "fuzz_model": model,
        "fuzzed": True,
        "subset": src.get("subset"),
        "license": src["license"],
        "agentic": False,
        "sft_tasks_only": False,
        "grader": f"{src['grader']} [fuzzed variant via {SYNTH_DATA_REF}]",
        "seed": MASTER_SEED,
        "status": "ok" if out_rows else "empty",
        "orig_benchmark_rows": len(orig_texts),
        "generated_candidates": len(candidates),
        "dropped_decontam": dropped_decontam,
        "dropped_dup": dropped_dup,
        "total_rows": len(candidates),
        "kept_rows": len(out_rows),
        "dropped_empty": 0,
        "sample_task_preview": out_rows[0]["TASK"][:300] if out_rows else "",
        "notes": f"fuzzed_only; {SYNTH_DATA_REF}; model={model}; orig={len(orig_texts)}; decontam_dropped={dropped_decontam}",
    }

    with tempfile.TemporaryDirectory(prefix=f"fuzz_out_{slug[:16]}_") as td:
        local_pq = Path(td) / f"{slug}.parquet"
        pq.write_table(pa.Table.from_pylist(out_rows, schema=SCHEMA), local_pq, compression="zstd")
        fs.makedirs(per_dir, exist_ok=True)
        fs.put_file(str(local_pq), pq_path)
    with fs.open(meta_path, "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))

    log.info(
        "[%s] FUZZED ok | kept=%d / gen=%d (decontam_drop=%d, dup_drop=%d, orig_eval=%d)",
        slug, len(out_rows), len(candidates), dropped_decontam, dropped_dup, len(orig_texts),
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="sources.json")
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--model", default="deepseek/deepseek-chat-v3-0324")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    api_key = get_openrouter_key()
    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    eval_sources = [s for s in sources if s.get("is_eval")]
    log.info("Fuzzing %d eval sources with model=%s (%s)", len(eval_sources), args.model, SYNTH_DATA_REF)

    results = []
    for src in eval_sources:
        results.append(fuzz_one_eval(src, args.s3_prefix, api_key, args.model, args.workers, args.force))

    total = sum(r["kept_rows"] for r in results)
    log.info("=== FUZZ SUMMARY: %d/%d ok, total_fuzzed_kept=%d ===", sum(r["status"] == "ok" for r in results), len(results), total)


if __name__ == "__main__":
    main()
