# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-region Iris CPU harvester for all Snowball evaluation records in CoreWeave S3.

Scans canonical and legacy EvalDash prefixes on cw-us-east-02a in parallel without
pulling bulk data to a local workstation, writes a compact JSON index to S3, and
prints a coverage summary (GPQA-D by length/hinting + all agentic targets).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import re
import time
from typing import Any

from evalrecords.records import CW_RECORDS_PREFIX, LEGACY_CW_RECORDS_PREFIX, list_record_paths
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SNOWBALL_RE = re.compile(
    r"snowball|grug[-_ /]?67b|june[-_ ]?67b|smartie|datakit[-_ ]?sft|relay[-_ ]?sft|"
    r"cruxeval[-_ ]?(expert|plain|rs|opd)|mmlupro[-_ ]?expert|identity[-_ ]?pathb|"
    r"mixed[-_ ]?(rlvr|plain|rs)|mopd[-_ ]?step|12677|v0\.?1|v0\.?2|v0\.?25",
    re.IGNORECASE,
)
NON_SNOWBALL_RE = re.compile(
    r"mochi|mochiko|qwen|gemma|llama|mistral|deepseek|glm[-_ ]?[45]|kimi|gpt[-_ ]?oss|"
    r"claude|gemini|o[134]-|olmo|nemotron[-_ ]?(nano|super|3|ultra)|smollm|phi[-_ ]?[34]|"
    r"step[-_ ]?3\.5|minimax|trinity|muse|inkling|ergo",
    re.IGNORECASE,
)


def is_snowball_record(raw: dict[str, Any]) -> bool:
    model = raw.get("model") or {}
    cfg = model.get("config") or {}
    haystack = " ".join(
        str(x or "")
        for x in (
            model.get("name"),
            model.get("location"),
            cfg.get("name"),
            cfg.get("location"),
            raw.get("run_id"),
            raw.get("description"),
        )
    )
    if not SNOWBALL_RE.search(haystack):
        return False
    model_str = " ".join(str(x or "") for x in (model.get("name"), model.get("location"), cfg.get("name")))
    if re.search(r"snowball|grug[-_ /]?67b|june[-_ ]?67b", model_str, re.IGNORECASE):
        return True
    if NON_SNOWBALL_RE.search(model_str):
        return False
    return True


def extract_compact(raw: dict[str, Any], source_prefix: str) -> dict[str, Any]:
    model = raw.get("model") or {}
    cfg = model.get("config") or {}
    serve = cfg.get("serve") or {}
    gen = cfg.get("generation") or {}
    ev = raw.get("eval") or {}
    evalchemy = ev.get("evalchemy") or {}
    harbor = ev.get("harbor") or {}
    curated = ev.get("curated") or {}
    curated_settings = curated.get("settings") or {}
    serving = raw.get("serving") or {}

    tasks = []
    for t in ev.get("tasks") or []:
        if isinstance(t, dict):
            tasks.append(t.get("name") or t.get("task_alias"))
        else:
            tasks.append(str(t))

    return {
        "run_id": raw.get("run_id"),
        "group_id": raw.get("group_id"),
        "created_at": raw.get("created_at"),
        "status": raw.get("status"),
        "step_status": raw.get("step_status"),
        "version": raw.get("version"),
        "description": raw.get("description"),
        "error": (raw.get("error") or "")[:300] or None,
        "source_prefix": source_prefix,
        "model_name": model.get("name"),
        "model_location": model.get("location"),
        "model_revision": cfg.get("revision"),
        "model_identity": cfg.get("identity"),
        "model_config_name": cfg.get("name"),
        "eval_name": ev.get("name"),
        "eval_family": ev.get("family"),
        "mechanism": ev.get("mechanism"),
        "tasks": tasks,
        "max_model_len": serving.get("max_model_len") or serve.get("max_model_len"),
        "max_gen_tokens": serving.get("max_gen_tokens"),
        "serve_max_gen_toks": gen.get("max_gen_toks"),
        "evalchemy_max_gen_toks": evalchemy.get("max_gen_toks"),
        "evalchemy_max_length": evalchemy.get("max_length"),
        "harbor_max_output_tokens": harbor.get("max_output_tokens"),
        "curated_max_tokens": curated_settings.get("max_tokens"),
        "extra_gen_kwargs": evalchemy.get("extra_gen_kwargs") or gen.get("extra_gen_kwargs") or {},
        "chat_template_kwargs": evalchemy.get("chat_template_kwargs") or gen.get("chat_template_kwargs") or {},
        "metrics": raw.get("metrics") or {},
        "canonical_metrics": raw.get("canonical_metrics") or {},
        "coverage": raw.get("coverage") or {},
        "repeat_aggregates": raw.get("repeat_aggregates") or {},
    }


def scan_prefix(prefix: str, max_workers: int) -> tuple[list[dict[str, Any]], int, int]:
    t0 = time.monotonic()
    urls = list_record_paths(prefix)
    logger.info("Listed %d candidate records under %s in %.1fs", len(urls), prefix, time.monotonic() - t0)

    def fetch(url: str) -> tuple[dict[str, Any] | None, bool]:
        try:
            with open_url(url, "rb") as f:
                raw = json.loads(f.read())
            if is_snowball_record(raw):
                return extract_compact(raw, prefix), False
            return None, False
        except FileNotFoundError:
            return None, False
        except Exception:
            return None, True

    matched: list[dict[str, Any]] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (rec, err) in enumerate(pool.map(fetch, urls), 1):
            if err:
                errors += 1
            elif rec is not None:
                matched.append(rec)
            if idx % 2500 == 0:
                logger.info("  scanned %d/%d under %s (matched=%d, err=%d)", idx, len(urls), prefix, len(matched), errors)
    logger.info("Finished %s: scanned=%d matched=%d err=%d in %.1fs", prefix, len(urls), len(matched), errors, time.monotonic() - t0)
    return matched, len(urls), errors


def primary_score(rec: dict[str, Any]) -> float | None:
    for bucket in (rec.get("canonical_metrics") or {}, rec.get("metrics") or {}):
        for _, m in bucket.items():
            if not isinstance(m, dict):
                continue
            for key in ("accuracy", "acc,none", "pass_at_1", "exact_match", "reward", "score", "mean_reward", "pass@1"):
                if key in m and m[key] is not None:
                    return float(m[key])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--max-workers", type=int, default=64)
    args = ap.parse_args()

    configure_coreweave_s3()
    by_run_id: dict[str, dict[str, Any]] = {}
    stats = {}
    for prefix in (CW_RECORDS_PREFIX, LEGACY_CW_RECORDS_PREFIX):
        matched, scanned, errs = scan_prefix(prefix, args.max_workers)
        stats[prefix] = {"scanned": scanned, "matched": len(matched), "errors": errs}
        for rec in matched:
            rid = rec.get("run_id") or ""
            if rid and rid not in by_run_id:
                by_run_id[rid] = rec

    records = sorted(by_run_id.values(), key=lambda r: (r.get("created_at") or "", r.get("run_id") or ""))
    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scan_stats": stats,
        "total_unique_snowball_records": len(records),
        "records": records,
    }
    with open_url(args.output_path, "w") as f:
        json.dump(payload, f)
    logger.info("Wrote %d Snowball records to %s", len(records), args.output_path)

    # Print rich summary for stdout inspection
    status_counts = Counter(r.get("status") for r in records)
    eval_counts = Counter((r.get("eval_family") or r.get("eval_name") or "?") for r in records if r.get("status") == "succeeded")
    print(f"\n=== HARVEST SUMMARY ===")
    print(f"Scan stats: {json.dumps(stats)}")
    print(f"Unique Snowball records: {len(records)} | status: {dict(status_counts)}")
    print("\nTop succeeded eval families/names:")
    for name, cnt in eval_counts.most_common(45):
        print(f"  {cnt:4d}  {name}")

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("status") != "succeeded":
            continue
        key = f"{r.get('model_name')} | {r.get('model_location')}@{r.get('model_revision') or '-'}"
        by_model[key].append(r)

    print(f"\nDistinct models with >=1 succeeded record: {len(by_model)}")
    gpqa_models = set()
    agentic_models = set()
    agentic_re = re.compile(
        r"terminal|tb2|swe|tau|browse|deepsearch|bfcl|tool|agent|micro210|research|gaia|osworld|webarena",
        re.IGNORECASE,
    )
    gpqa_re = re.compile(r"gpqa", re.IGNORECASE)

    rows = []
    for mkey, recs in sorted(by_model.items()):
        gpqa_hits = []
        ag_hits = {}
        for r in recs:
            ename = str(r.get("eval_family") or r.get("eval_name") or "")
            sc = primary_score(r)
            if gpqa_re.search(ename) and sc is not None:
                mtok = (
                    r.get("curated_max_tokens")
                    or r.get("evalchemy_max_gen_toks")
                    or r.get("max_gen_tokens")
                    or r.get("serve_max_gen_toks")
                    or r.get("max_model_len")
                )
                gpqa_hits.append((ename, mtok, round(sc, 4), r.get("version") or ""))
            if agentic_re.search(ename) and sc is not None:
                ag_hits[ename] = round(sc, 4)
        if gpqa_hits:
            gpqa_models.add(mkey)
        if ag_hits:
            agentic_models.add(mkey)
        rows.append((len(ag_hits), len(gpqa_hits), len(recs), mkey, gpqa_hits, ag_hits))

    both = gpqa_models & agentic_models
    print(f"Models with succeeded GPQA: {len(gpqa_models)} | with >=1 agentic eval: {len(agentic_models)} | BOTH: {len(both)}")
    print("\n--- Per-model breakdown (sorted by agentic count, then GPQA count) ---")
    for n_ag, n_gpqa, n_tot, mkey, gpqa_hits, ag_hits in sorted(rows, reverse=True):
        if n_ag == 0 and n_gpqa == 0 and n_tot < 3:
            continue
        gpqa_str = ", ".join(f"{e}@{t}={s}" for e, t, s, _ in gpqa_hits[:4])
        ag_str = ", ".join(f"{k}={v}" for k, v in sorted(ag_hits.items())[:8])
        print(f"[tot={n_tot:3d} gpqa={n_gpqa:2d} ag={n_ag:2d}] {mkey}")
        if gpqa_str:
            print(f"    GPQA: {gpqa_str}")
        if ag_str:
            print(f"    AG  : {ag_str}")


if __name__ == "__main__":
    main()
