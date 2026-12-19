# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only in-region measurements for #152 collaborator clarifications (items 2, 3, 4)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import statistics

from finestore.store import DataStore
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.lean_snowball.aggregate_compiler_eval import DEFAULT_RECORDS_PREFIX, _discover_archives

logger = logging.getLogger(__name__)

RECEIPT_URI = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data/receipt.json"
GOEDEL_LENGTHS_URI = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/goedel_lengths.json"
ARM1_CACHE_URI = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data/arm1-goedel/train"

PART_B_RUNS = (
    ("base", "leansnow-base-compiler-miniswe-v2"),
    ("arm1", "leansnow-arm1-7p26-compiler-miniswe-v1"),
    ("arm2", "leansnow-arm2-7p26-compiler-miniswe-v1"),
    ("arm3_partial", "leansnow-arm3-7p26-compiler-miniswe-v1"),
)


def _measure_goedel_32k_from_cache() -> dict:
    """Measure exact Snowball-tokenized lengths of all 7,422 Arm 1 Goedel traces from TreeCache."""
    from levanter.store.cache import TreeCache

    from experiments.lean_snowball.prepare_sft_data import EXEMPLAR

    cache = TreeCache.load(ARM1_CACHE_URI, EXEMPLAR)
    n = len(cache)
    trace_lengths = [len(cache[i]["input_ids"]) for i in range(n)]
    trace_lengths.sort()
    le_32k = sum(1 for x in trace_lengths if x <= 32768)
    gt_32k = sum(1 for x in trace_lengths if x > 32768)
    gt_64k = sum(1 for x in trace_lengths if x > 65536)
    gt_131k = sum(1 for x in trace_lengths if x > 131072)
    return {
        "traces": n,
        "sum_tokens": sum(trace_lengths),
        "min": trace_lengths[0],
        "p25": trace_lengths[int(0.25 * n)],
        "median": int(statistics.median(trace_lengths)),
        "mean": round(sum(trace_lengths) / n, 1),
        "p75": trace_lengths[int(0.75 * n)],
        "p90": trace_lengths[int(0.90 * n)],
        "max": trace_lengths[-1],
        "le_32768": le_32k,
        "pct_le_32768": round(100.0 * le_32k / n, 2),
        "gt_32768": gt_32k,
        "pct_gt_32768": round(100.0 * gt_32k / n, 2),
        "gt_65536": gt_64k,
        "pct_gt_65536": round(100.0 * gt_64k / n, 2),
        "gt_131072": gt_131k,
        "pct_gt_131072": round(100.0 * gt_131k / n, 2),
    }


def _extract_messages(blob_obj: object) -> tuple[list[dict], int]:
    """Return (messages, turn_count) from a RolloutEngine result_blob JSON."""
    if isinstance(blob_obj, list):
        return blob_obj, sum(1 for m in blob_obj if isinstance(m, dict) and m.get("role") == "assistant")
    if not isinstance(blob_obj, dict):
        return [], 0
    if isinstance(blob_obj.get("conversations"), list):
        msgs: list[dict] = []
        for conv in blob_obj["conversations"]:
            if isinstance(conv, dict):
                c_msgs = conv.get("messages") or conv.get("turns") or []
                if isinstance(c_msgs, list):
                    msgs.extend(m for m in c_msgs if isinstance(m, dict))
            elif isinstance(conv, list):
                msgs.extend(m for m in conv if isinstance(m, dict))
        if msgs:
            return msgs, sum(1 for m in msgs if m.get("role") == "assistant")
    for key in ("messages", "conversation"):
        if isinstance(blob_obj.get(key), list):
            msgs = blob_obj[key]
            return msgs, sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant")
    # RolloutEngine Result format: {"rollout": {"messages": ...}} or {"turns": [...]}
    for sub in ("rollout", "trajectory", "result"):
        sub_obj = blob_obj.get(sub)
        if isinstance(sub_obj, dict):
            msgs, turns = _extract_messages(sub_obj)
            if msgs:
                return msgs, turns
    if isinstance(blob_obj.get("turns"), list):
        msgs: list[dict] = []
        for t in blob_obj["turns"]:
            if isinstance(t, dict):
                if isinstance(t.get("messages"), list):
                    msgs.extend(t["messages"])
                elif t.get("role"):
                    msgs.append(t)
        return msgs, len(blob_obj["turns"])
    return [], 0


def _scan_messages_for_mathlib(messages: list[dict]) -> dict:
    deps_calls = 0
    deps_failed_calls = 0
    opt_lean_calls = 0
    opt_lean_failed_calls = 0
    other_mathlib_search = 0
    call_id_kind: dict[str, str] = {}

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or tc.get("arguments") or ""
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

    stop_reasons = Counter()
    stop_reasons_by_bench: dict[str, Counter] = defaultdict(Counter)
    errors = Counter()
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    total_tokens_list: list[int] = []
    turns_list: list[int] = []
    mathlib_stats = Counter()
    total_attempts = 0
    blobs_read = 0
    blobs_with_messages = 0
    sample_blob_keys: list[str] | None = None

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()
        if "evaluation_attempts" not in set(view.table_names()):
            continue
        # Deduplicate finished attempts per (dataset, task_id, trial) keeping latest retry
        best: dict[tuple[str, str, int], dict] = {}
        for row in view.iter_rows("evaluation_attempts"):
            if row.get("phase") != "finished":
                continue
            key = (str(row.get("dataset") or ""), str(row.get("task_id") or ""), int(row.get("trial") or 0))
            retry = int(row.get("retry") or 0)
            prev = best.get(key)
            if prev is None or retry >= int(prev.get("retry") or 0):
                best[key] = row

        blob_names = [str(r["result_blob"]) for r in best.values() if r.get("result_blob")]
        blobs = view.read_blobs(blob_names) if blob_names else {}

        for (dataset, _task_id, _trial), row in best.items():
            total_attempts += 1
            sr = str(row.get("stop_reason") or "none")
            stop_reasons[sr] += 1
            stop_reasons_by_bench[dataset][sr] += 1
            err = row.get("error")
            if err:
                err_s = str(err)
                if "context" in err_s.lower() or "131072" in err_s or "maximum context length" in err_s.lower():
                    errors["context_length_error"] += 1
                else:
                    errors[err_s[:80]] += 1

            pt = row.get("prompt_tokens")
            ct = row.get("completion_tokens")
            if pt is not None:
                prompt_tokens_list.append(int(pt))
            if ct is not None:
                completion_tokens_list.append(int(ct))
            if pt is not None and ct is not None:
                total_tokens_list.append(int(pt) + int(ct))

            outcome = row.get("outcome")
            passed = False
            if isinstance(outcome, dict):
                passed = float(outcome.get("score") or 0.0) > 0.5
            elif isinstance(outcome, str):
                try:
                    passed = float(json.loads(outcome).get("score") or 0.0) > 0.5
                except Exception:
                    pass

            bname = row.get("result_blob")
            raw = blobs.get(str(bname)) if bname else None
            if raw:
                blobs_read += 1
                try:
                    obj = json.loads(raw.decode("utf-8"))
                    if sample_blob_keys is None and isinstance(obj, dict):
                        sample_blob_keys = sorted(obj.keys())
                    msgs, turns = _extract_messages(obj)
                    if msgs:
                        blobs_with_messages += 1
                        turns_list.append(turns)
                        ml = _scan_messages_for_mathlib(msgs)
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
                except Exception:
                    pass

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
            "gt_120000": sum(1 for x in xs_s if x > 120000),
        }

    return {
        "run_id": run_id,
        "archives": len(archives),
        "attempts": total_attempts,
        "blobs_read": blobs_read,
        "blobs_with_messages": blobs_with_messages,
        "sample_blob_keys": sample_blob_keys,
        "stop_reasons": dict(stop_reasons),
        "stop_reasons_by_bench": {k: dict(v) for k, v in sorted(stop_reasons_by_bench.items())},
        "errors": dict(errors),
        "turns": _dist(turns_list),
        "prompt_tokens": _dist(prompt_tokens_list),
        "completion_tokens": _dist(completion_tokens_list),
        "total_tokens": _dist(total_tokens_list),
        "mathlib": dict(mathlib_stats),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configure_coreweave_s3()

    goedel_32k = _measure_goedel_32k_from_cache()
    partb = {}
    for label, run_id in PART_B_RUNS:
        logger.info("Measuring Part B %s (%s)...", label, run_id)
        partb[label] = _measure_partb_run(run_id)

    print(json.dumps({"goedel_32k": goedel_32k, "partb": partb}, indent=2))


if __name__ == "__main__":
    main()
