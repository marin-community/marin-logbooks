# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose why leansnow-base-compiler-v7 scored 0.15% / 0.03% with sorry untouched in 98% of attempts."""

import json
import random
import re
from collections import Counter, defaultdict

from finestore.layout import HEAD_FILE
from finestore.store import DataStore
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

RECORDS_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/evals"
RUN_ID = "leansnow-base-compiler-v7"
OUT_PATH = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/compiler_v7_trace_diagnosis.json"

_UNPARSED_TOOL_PAT = re.compile(
    r"<tool_call>|<\|call\||<\|python_tag\||\"name\"\s*:\s*\"bash\"|```json\s*\{\s*\"command\"",
    re.IGNORECASE,
)
_LEAN_PROOF_IN_TEXT_PAT = re.compile(r"```lean4?\b|\btheorem\s+\w+.*?:=\s*by\b", re.DOTALL | re.IGNORECASE)
_WROTE_MAIN_PAT = re.compile(r"Main\.lean", re.IGNORECASE)


def _discover_archives() -> list[str]:
    pattern = StoragePath(f"{RECORDS_PREFIX}/{RUN_ID}-*/results/{HEAD_FILE}")
    return sorted(str(StoragePath(p).parent) for p in pattern.glob())


def _parse_verdict(grading: dict) -> tuple[str, str]:
    detail_raw = grading.get("detail")
    detail = json.loads(detail_raw) if isinstance(detail_raw, str) else (detail_raw or {})
    stderr = str((detail.get("diagnostics") or {}).get("stderr") or "")
    for line in reversed(stderr.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                p = json.loads(line)
                st = str(p.get("status") or "")
                v = p.get("verdict") or {}
                targets = v.get("targets") or []
                reason = str(targets[0].get("reason") if targets and isinstance(targets[0], dict) else v.get("error") or "")
                return st, reason
            except json.JSONDecodeError:
                pass
    return str(detail.get("status") or ""), str(detail.get("error") or "")


def _extract_messages_from_blob(view, blob_path: str) -> tuple[list[dict], str | None]:
    try:
        raw = json.loads(view.read_blob(blob_path).decode("utf-8", errors="replace"))
    except Exception:
        return [], None
    # Inspect rollout/conversation events
    events = (
        raw.get("events")
        or (raw.get("execution") or {}).get("events")
        or (raw.get("trajectory") or {}).get("events")
        or (raw.get("conversation") or {}).get("events")
        or []
    )
    stop_reason = raw.get("stop_reason") or (raw.get("execution") or {}).get("stop_reason")
    return events, stop_reason


def main() -> None:
    configure_coreweave_s3()
    archives = _discover_archives()
    print(f"Found {len(archives)} archives for {RUN_ID}")

    # Inspect schema of first blob to be 100% sure where conversation/events live
    first_store = DataStore.open(archives[0])
    first_view = first_store.read_view()
    print("Tables:", first_view.table_names())
    first_attempts = list(first_view.iter_rows("evaluation_attempts"))
    first_blob_key = next((r.get("result_blob") for r in first_attempts if r.get("result_blob")), None)
    if first_blob_key:
        first_blob = json.loads(first_view.read_blob(first_blob_key).decode("utf-8", errors="replace"))
        print("Blob top-level keys:", sorted(first_blob.keys()))
        if "result" in first_blob and isinstance(first_blob["result"], dict):
            print("Blob result keys:", sorted(first_blob["result"].keys()))
        if "execution" in first_blob and isinstance(first_blob["execution"], dict):
            print("Blob execution keys:", sorted(first_blob["execution"].keys()))

    # Also check rollouts_v1 columns
    rollout_sample = next(iter(first_view.iter_rows("rollouts_v1")), None)
    if rollout_sample:
        print("rollouts_v1 keys:", sorted(rollout_sample.keys()))

    stats_by_bench: dict[str, Counter] = defaultdict(Counter)
    turns_by_bench: dict[str, list[int]] = defaultdict(list)
    tool_err_by_bench: dict[str, Counter] = defaultdict(Counter)
    stop_by_bench: dict[str, Counter] = defaultdict(Counter)
    all_records_by_bench: dict[str, list[dict]] = defaultdict(list)

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()
        # Index rollouts_v1 by trial_id
        rollouts_by_trial: dict[str, list[dict]] = defaultdict(list)
        if "rollouts_v1" in view.table_names():
            for r in view.iter_rows("rollouts_v1"):
                tid = str(r.get("trial_id") or "")
                rollouts_by_trial[tid].append(r)

        # Index evaluation_attempts finished rows by (task_id, trial)
        attempts_meta: dict[str, dict] = {}
        if "evaluation_attempts" in view.table_names():
            for a in view.iter_rows("evaluation_attempts"):
                if a.get("phase") == "finished":
                    key = f"{a.get('dataset')}/{a.get('trial')}/{a.get('retry')}"
                    attempts_meta[key] = a

        for s in view.iter_rows("samples"):
            bench = str(s.get("task") or "unknown")
            tid = str(s.get("trial_id") or "")
            grading = s.get("grading") or {}
            if isinstance(grading, str):
                grading = json.loads(grading)
            score = float(grading.get("score") or 0.0)
            v_status, v_reason = _parse_verdict(grading)

            st = stats_by_bench[bench]
            st["total_attempts"] += 1
            if score >= 1.0:
                st["passed"] += 1

            # Extract messages from rollouts_v1
            r_rows = sorted(rollouts_by_trial.get(tid, []), key=lambda x: x.get("step_index", x.get("index", 0)))
            assistant_turns = 0
            tool_calls_count = 0
            tool_results_count = 0
            unparsed_tool_call = False
            wrote_main_via_tool = False
            proof_in_final_text = False
            tool_errors: list[str] = []
            convo_preview: list[dict] = []

            for r in r_rows:
                role = str(r.get("role") or r.get("participant") or "")
                ctype = str(r.get("content_type") or "")
                content = str(r.get("content") or r.get("text") or "")
                if role == "assistant":
                    if ctype in ("tool_call", "tool_calls"):
                        tool_calls_count += 1
                        if _WROTE_MAIN_PAT.search(content):
                            wrote_main_via_tool = True
                    else:
                        assistant_turns += 1
                        if _UNPARSED_TOOL_PAT.search(content):
                            unparsed_tool_call = True
                elif role == "tool" or ctype == "tool_result":
                    tool_results_count += 1
                    low = content.lower()
                    if "read-only file system" in low or "permission denied" in low:
                        tool_errors.append("read_only_or_perm")
                    elif "no such file or directory" in low and "main.lean" in low:
                        tool_errors.append("main_lean_missing")
                    elif "lean: not found" in low or "command not found" in low:
                        tool_errors.append("cmd_not_found")
                    elif "unknown module" in low or "mathlib" in low and "not found" in low:
                        tool_errors.append("mathlib_missing")
                    elif "network" in low or "temporary failure in name resolution" in low:
                        tool_errors.append("network_err")
                    elif "exit_code=" in low and "exit_code=0" not in low:
                        tool_errors.append("nonzero_exit")
                    elif "error:" in low:
                        tool_errors.append("lean_or_tool_error")
                if len(convo_preview) < 8:
                    convo_preview.append({"role": role, "type": ctype, "text": content[:400]})

            final_out = str(s.get("output") or "")
            if _UNPARSED_TOOL_PAT.search(final_out):
                unparsed_tool_call = True
            if _LEAN_PROOF_IN_TEXT_PAT.search(final_out):
                proof_in_final_text = True

            turns_by_bench[bench].append(assistant_turns)
            if tool_calls_count == 0:
                st["zero_tool_calls"] += 1
            else:
                st["with_tool_calls"] += 1
            if unparsed_tool_call:
                st["unparsed_tool_call_text"] += 1
            if proof_in_final_text and not wrote_main_via_tool:
                st["proof_in_final_reply_never_edited_file"] += 1
            if wrote_main_via_tool:
                st["tool_mentioned_main_lean"] += 1
                if "sorryax" in v_reason.lower():
                    st["mentioned_main_lean_but_grader_saw_sorry"] += 1
                else:
                    st["mentioned_main_lean_and_grader_saw_edit"] += 1
            for te in set(tool_errors):
                tool_err_by_bench[bench][te] += 1

            # Check stop reason from attempts_meta
            att = attempts_meta.get(tid) or {}
            sr = str(att.get("stop_reason") or "unknown")
            stop_by_bench[bench][sr] += 1

            all_records_by_bench[bench].append(
                {
                    "doc_id": s.get("doc_id"),
                    "trial_id": tid,
                    "score": score,
                    "verdict_status": v_status,
                    "verdict_reason": v_reason,
                    "stop_reason": sr,
                    "assistant_turns": assistant_turns,
                    "tool_calls": tool_calls_count,
                    "tool_results": tool_results_count,
                    "unparsed_tool_call": unparsed_tool_call,
                    "wrote_main_via_tool": wrote_main_via_tool,
                    "proof_in_final_text": proof_in_final_text,
                    "tool_errors": sorted(set(tool_errors)),
                    "final_output_head": final_out[:500],
                    "final_output_tail": final_out[-500:],
                    "convo_preview": convo_preview,
                }
            )

    summary = {}
    rng = random.Random(42)
    sampled_30 = {}
    for bench in sorted(stats_by_bench):
        turns = sorted(turns_by_bench[bench])
        n = len(turns)
        summary[bench] = {
            "stats": dict(stats_by_bench[bench]),
            "turns": {
                "mean": round(sum(turns) / n, 2) if n else 0,
                "p50": turns[n // 2] if n else 0,
                "p90": turns[int(0.9 * n)] if n else 0,
                "max": turns[-1] if n else 0,
                "hist": dict(Counter(turns)),
            },
            "tool_errors": dict(tool_err_by_bench[bench]),
            "stop_reasons": dict(stop_by_bench[bench]),
        }
        recs = all_records_by_bench[bench]
        sampled_30[bench] = rng.sample(recs, min(15, len(recs)))

    print("=== SUMMARY ACROSS ALL 4,872 ATTEMPTS ===")
    print(json.dumps(summary, indent=2))
    print("=== 5 QUOTED EXAMPLES ===")
    examples = sampled_30.get("minif2f-compiler", [])[:3] + sampled_30.get("proofnet-verified-compiler", [])[:2]
    for idx, ex in enumerate(examples, 1):
        print(f"--- Example {idx}: {ex['doc_id']} (score={ex['score']}, turns={ex['assistant_turns']}, tool_calls={ex['tool_calls']}, stop={ex['stop_reason']}, verdict={ex['verdict_status']}:{ex['verdict_reason']}) ---")
        print("CONVO PREVIEW:", json.dumps(ex["convo_preview"][:4], indent=2)[:1000])
        print("FINAL OUTPUT TAIL:", ex["final_output_tail"][:400])

    StoragePath(OUT_PATH).write_text(json.dumps({"summary": summary, "sampled_30": sampled_30}, indent=2) + "\n")
    print(f"Saved full diagnosis to {OUT_PATH}")


if __name__ == "__main__":
    main()
