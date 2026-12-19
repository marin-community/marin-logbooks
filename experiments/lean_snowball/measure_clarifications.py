# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only in-region measurements for #152 collaborator clarifications (items 2, 3, 4)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import statistics

from finestore.store import DataStore
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.lean_snowball.aggregate_compiler_eval import DEFAULT_RECORDS_PREFIX, _discover_archives, _is_passed

logger = logging.getLogger(__name__)

RECEIPT_URI = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data/receipt.json"
GOEDEL_LENGTHS_URI = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/goedel_lengths.json"
GOEDEL_REG_ROOTS = (
    "s3://marin-rno2a/marin/datakit/sft-registration/goedel-prover-v3/iter1_0e6c060c",
    "s3://marin-rno2a/marin/datakit/sft-registration/goedel-prover-v3/iter2_2c2f403e",
)

PART_B_RUNS = (
    ("base", "leansnow-base-compiler-miniswe-v2"),
    ("arm1", "leansnow-arm1-7p26-compiler-miniswe-v1"),
    ("arm2", "leansnow-arm2-7p26-compiler-miniswe-v1"),
    ("arm3_partial", "leansnow-arm3-7p26-compiler-miniswe-v1"),
)


def _measure_goedel_32k_from_registration() -> dict:
    """Measure exact per-trace token counts (<32k, >32k, >131k, median) from Goedel SFT registration data."""
    import pyarrow.parquet as pq

    lengths: list[int] = []
    sources: list[str] = []
    for root in GOEDEL_REG_ROOTS:
        fs, path = filesystem_for(root)
        if not fs.exists(path):
            continue
        files = [k for k, v in fs.find(path, detail=True).items() if v.get("type") == "file" and k.endswith(".parquet")]
        for f in sorted(files):
            if "quarantine" in f or "dropped" in f or "eval" in f:
                continue
            with fs.open(f, "rb") as fh:
                pf = pq.ParquetFile(fh)
                cols = set(pf.schema_arrow.names)
                col = None
                for cand in ("token_count", "num_tokens", "total_tokens", "input_ids"):
                    if cand in cols:
                        col = cand
                        break
                if col is None:
                    continue
                sources.append(f"{f} ({col})")
                tbl = pf.read(columns=[col])
                vals = tbl[col].to_pylist()
                if col == "input_ids":
                    lengths.extend(len(x) for x in vals)
                else:
                    lengths.extend(int(x) for x in vals)
    if not lengths:
        return {"found": False, "sources": sources}
    lengths.sort()
    n = len(lengths)
    under_32k = sum(1 for x in lengths if x <= 32768)
    over_32k = sum(1 for x in lengths if x > 32768)
    over_131k = sum(1 for x in lengths if x > 131072)
    return {
        "found": True,
        "rows": n,
        "sources_count": len(sources),
        "min": lengths[0],
        "p25": lengths[int(0.25 * n)],
        "median": int(statistics.median(lengths)),
        "mean": round(sum(lengths) / n, 1),
        "p75": lengths[int(0.75 * n)],
        "p90": lengths[int(0.90 * n)],
        "p95": lengths[int(0.95 * n)],
        "max": lengths[-1],
        "le_32768": under_32k,
        "pct_le_32768": round(100.0 * under_32k / n, 2),
        "gt_32768": over_32k,
        "pct_gt_32768": round(100.0 * over_32k / n, 2),
        "gt_131072": over_131k,
        "pct_gt_131072": round(100.0 * over_131k / n, 2),
    }


def _scan_messages_for_mathlib(messages: list[dict]) -> dict:
    """Scan a single attempt's conversation messages for /deps/mathlib vs /opt/lean/mathlib usage."""
    deps_calls = 0
    deps_failed_calls = 0
    opt_lean_calls = 0
    opt_lean_failed_calls = 0
    other_mathlib_search = 0
    call_id_kind: dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or ""
                if isinstance(raw_args, dict):
                    cmd = str(raw_args.get("command") or "")
                else:
                    try:
                        cmd = str(json.loads(raw_args).get("command") or "")
                    except Exception:
                        cmd = str(raw_args)
                tc_id = str(tc.get("id") or "")
                if "/deps/mathlib" in cmd or "/deps/" in cmd:
                    deps_calls += 1
                    if tc_id:
                        call_id_kind[tc_id] = "deps"
                elif "/opt/lean/mathlib" in cmd or "/opt/lean" in cmd:
                    opt_lean_calls += 1
                    if tc_id:
                        call_id_kind[tc_id] = "opt_lean"
                elif "mathlib" in cmd.lower() and any(k in cmd for k in ("grep", "rg", "find", "ls ", "cat ")):
                    other_mathlib_search += 1
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            kind = call_id_kind.get(tc_id)
            if not kind:
                continue
            content = str(msg.get("content") or "")
            failed = False
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    rc = parsed.get("returncode")
                    out = str(parsed.get("output") or "")
                    if (rc is not None and int(rc) != 0) or "No such file or directory" in out:
                        failed = True
            except Exception:
                if "No such file or directory" in content or "not found" in content.lower():
                    failed = True
            if kind == "deps" and failed:
                deps_failed_calls += 1
            elif kind == "opt_lean" and failed:
                opt_lean_failed_calls += 1

    return {
        "deps_calls": deps_calls,
        "deps_failed_calls": deps_failed_calls,
        "opt_lean_calls": opt_lean_calls,
        "opt_lean_failed_calls": opt_lean_failed_calls,
        "other_mathlib_search": other_mathlib_search,
    }


def _measure_partb_run(run_id: str) -> dict:
    archives = _discover_archives(DEFAULT_RECORDS_PREFIX, run_id)
    if not archives:
        return {"run_id": run_id, "archives": 0}

    # Deduplicate samples per (task, doc_id, trial_id)
    sample_by_key: dict[tuple[str, str, str], dict] = {}
    rollout_by_attempt: dict[str, dict] = {}
    blob_store_by_attempt: dict[str, tuple[object, str]] = {}

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()
        tables = set(view.table_names())
        if "samples" not in tables:
            continue
        for row in view.iter_rows("samples"):
            task = str(row.get("task") or "unknown")
            doc_id = str(row.get("doc_id") or "")
            trial_id = str(row.get("trial_id") or "")
            sample_by_key[(task, doc_id, trial_id)] = row
        if "rollouts_v1" in tables:
            for r in view.iter_rows("rollouts_v1"):
                aid = str(r.get("attempt_id") or "")
                if aid:
                    rollout_by_attempt[aid] = r
                    blob_ref = r.get("messages_blob") or r.get("trajectory_blob") or r.get("result_blob")
                    if blob_ref:
                        blob_store_by_attempt[aid] = (view, str(blob_ref))

    stop_reasons = Counter()
    stop_reasons_by_bench: dict[str, Counter] = defaultdict(Counter)
    traj_total_tokens: list[int] = []
    traj_completion_tokens: list[int] = []
    traj_max_prompt_tokens: list[int] = []
    traj_turns: list[int] = []

    mathlib_stats = Counter()
    blobs_read = 0
    blobs_missing = 0

    for (task, _doc_id, _trial_id), row in sample_by_key.items():
        sr = str(row.get("stop_reason") or "none")
        stop_reasons[sr] += 1
        stop_reasons_by_bench[task][sr] += 1

        grading = row.get("grading") or {}
        if isinstance(grading, str):
            grading = json.loads(grading)
        passed = _is_passed(grading)

        aid = str(row.get("attempt_id") or "")
        r = rollout_by_attempt.get(aid)

        # Extract token/turn metrics from rollout or sample
        turns = row.get("turns") or (r.get("turns") if r else None)
        if turns is not None:
            traj_turns.append(int(turns))

        # Try reading messages from blob if available
        messages = None
        if aid in blob_store_by_attempt:
            view, ref = blob_store_by_attempt[aid]
            try:
                raw = view.read_blob(ref)
                data = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
                if isinstance(data, list):
                    messages = data
                elif isinstance(data, dict):
                    messages = data.get("messages") or data.get("conversation") or (data.get("trajectory") or {}).get("messages")
                    usage = data.get("usage") or {}
                    if isinstance(usage, dict):
                        if usage.get("total_tokens"):
                            traj_total_tokens.append(int(usage["total_tokens"]))
                        if usage.get("completion_tokens"):
                            traj_completion_tokens.append(int(usage["completion_tokens"]))
                        if usage.get("prompt_tokens"):
                            traj_max_prompt_tokens.append(int(usage["prompt_tokens"]))
                blobs_read += 1
            except Exception:
                blobs_missing += 1

        # Fallback: check usage columns directly on sample or rollout row
        for src in (row, r or {}):
            if not src:
                continue
            for k in ("total_tokens", "output_tokens", "completion_tokens", "prompt_tokens"):
                if k in src and src[k] is not None:
                    if k == "total_tokens" and len(traj_total_tokens) < len(sample_by_key):
                        traj_total_tokens.append(int(src[k]))
                    elif k in ("output_tokens", "completion_tokens") and len(traj_completion_tokens) < len(sample_by_key):
                        traj_completion_tokens.append(int(src[k]))
                    elif k == "prompt_tokens" and len(traj_max_prompt_tokens) < len(sample_by_key):
                        traj_max_prompt_tokens.append(int(src[k]))

        if messages:
            ml = _scan_messages_for_mathlib(messages)
            if ml["deps_calls"] > 0:
                mathlib_stats["attempts_tried_deps"] += 1
                mathlib_stats["total_deps_calls"] += ml["deps_calls"]
                if ml["deps_failed_calls"] > 0:
                    mathlib_stats["attempts_deps_failed"] += 1
                    mathlib_stats["total_deps_failed_calls"] += ml["deps_failed_calls"]
                if passed:
                    mathlib_stats["attempts_tried_deps_and_passed"] += 1
            if ml["opt_lean_calls"] > 0:
                mathlib_stats["attempts_tried_opt_lean"] += 1
                mathlib_stats["total_opt_lean_calls"] += ml["opt_lean_calls"]
                if passed:
                    mathlib_stats["attempts_tried_opt_lean_and_passed"] += 1
            if ml["other_mathlib_search"] > 0:
                mathlib_stats["attempts_other_mathlib_search"] += 1

    def _dist(xs: list[int]) -> dict:
        if not xs:
            return {"count": 0}
        xs_s = sorted(xs)
        n = len(xs_s)
        return {
            "count": n,
            "median": int(statistics.median(xs_s)),
            "p90": xs_s[int(0.90 * n)],
            "max": xs_s[-1],
            "gt_32768": sum(1 for x in xs_s if x > 32768),
            "gt_100000": sum(1 for x in xs_s if x > 100000),
        }

    return {
        "run_id": run_id,
        "archives": len(archives),
        "attempts": len(sample_by_key),
        "blobs_read": blobs_read,
        "blobs_missing": blobs_missing,
        "stop_reasons": dict(stop_reasons),
        "stop_reasons_by_bench": {k: dict(v) for k, v in sorted(stop_reasons_by_bench.items())},
        "turns": _dist(traj_turns),
        "total_tokens": _dist(traj_total_tokens),
        "completion_tokens": _dist(traj_completion_tokens),
        "prompt_tokens": _dist(traj_max_prompt_tokens),
        "mathlib": dict(mathlib_stats),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configure_coreweave_s3()

    receipt = json.loads(StoragePath(RECEIPT_URI).read_text())
    goedel_lengths = json.loads(StoragePath(GOEDEL_LENGTHS_URI).read_text())
    goedel_reg_32k = _measure_goedel_32k_from_registration()

    partb = {}
    for label, run_id in PART_B_RUNS:
        logger.info("Measuring Part B %s (%s)...", label, run_id)
        partb[label] = _measure_partb_run(run_id)

    print(
        json.dumps(
            {
                "sft_receipt": receipt,
                "goedel_lengths": goedel_lengths,
                "goedel_reg_32k": goedel_reg_32k,
                "partb": partb,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
