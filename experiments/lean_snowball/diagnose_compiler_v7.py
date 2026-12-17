# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose leansnow-base-compiler-v7 traces using rollouts_v1 (participant_type/metadata_json) + result_blobs."""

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
OUT_PATH = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/compiler_v7_trace_diagnosis_v2.json"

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


def _classify_tool_error(text: str) -> str | None:
    low = text.lower()
    if "read-only file system" in low or "permission denied" in low:
        return "read_only_or_perm"
    if "no such file or directory" in low and "main.lean" in low:
        return "main_lean_missing"
    if "lean: not found" in low or "bash: not found" in low or "command not found" in low:
        return "cmd_not_found"
    if "unknown module" in low or ("mathlib" in low and "not found" in low):
        return "mathlib_missing"
    if "temporary failure in name resolution" in low or "network is unreachable" in low:
        return "network_err"
    if "exit_code=" in low and "exit_code=0" not in low:
        return "nonzero_exit"
    if '"returncode":' in low and '"returncode": 0' not in low and '"returncode":0' not in low:
        return "nonzero_exit"
    if "error:" in low:
        return "lean_or_tool_error"
    return None


def main() -> None:
    configure_coreweave_s3()
    archives = _discover_archives()

    stats_by_bench: dict[str, Counter] = defaultdict(Counter)
    turns_by_bench: dict[str, list[int]] = defaultdict(list)
    tool_calls_hist: dict[str, Counter] = defaultdict(Counter)
    tool_err_by_bench: dict[str, Counter] = defaultdict(Counter)
    stop_by_bench: dict[str, Counter] = defaultdict(Counter)
    all_records_by_bench: dict[str, list[dict]] = defaultdict(list)

    # Print one full conversations blob structure for verification
    printed_schema = False

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()

        attempts_by_tid: dict[str, dict] = {}
        for a in view.iter_rows("evaluation_attempts"):
            if a.get("phase") == "finished":
                tid = f"{a.get('dataset')}/{a.get('trial')}/{a.get('retry')}"
                attempts_by_tid[tid] = a

        # Group rollouts_v1 by trial_id
        rollouts_by_tid: dict[str, list[dict]] = defaultdict(list)
        for r in view.iter_rows("rollouts_v1"):
            rollouts_by_tid[str(r.get("trial_id") or "")].append(r)

        for s in view.iter_rows("samples"):
            bench = str(s.get("task") or "unknown")
            tid = str(s.get("trial_id") or "")
            grading = s.get("grading") or {}
            if isinstance(grading, str):
                grading = json.loads(grading)
            score = float(grading.get("score") or 0.0)
            v_status, v_reason = _parse_verdict(grading)
            att = attempts_by_tid.get(tid) or {}
            sr = str(att.get("stop_reason") or "unknown")
            stop_by_bench[bench][sr] += 1

            r_rows = sorted(
                rollouts_by_tid.get(tid, []),
                key=lambda x: (int(x.get("turn_id") or 0), int(x.get("part_id") or 0)),
            )

            if not printed_schema and att.get("result_blob"):
                blob = json.loads(view.read_blob(att["result_blob"]).decode("utf-8", errors="replace"))
                print("Sample blob conversations:", json.dumps(blob.get("conversations"), indent=2)[:1500])
                print(
                    "Sample rollouts_v1 rows:",
                    json.dumps(
                        [
                            {
                                "turn_id": r.get("turn_id"),
                                "part_id": r.get("part_id"),
                                "participant_type": r.get("participant_type"),
                                "content_type": r.get("content_type"),
                                "content_head": str(r.get("content") or "")[:120],
                                "metadata_json": str(r.get("metadata_json") or "")[:120],
                            }
                            for r in r_rows[:6]
                        ],
                        indent=2,
                    ),
                )
                printed_schema = True

            assistant_turn_ids: set[int] = set()
            tool_calls_count = 0
            tool_results_count = 0
            unparsed_tool_call = False
            wrote_main_via_tool = False
            tool_errors: list[str] = []
            convo_preview: list[dict] = []

            for r in r_rows:
                ptype = str(r.get("participant_type") or "")
                ctype = str(r.get("content_type") or "")
                content = str(r.get("content") or "")
                meta = str(r.get("metadata_json") or "")
                turn_id = int(r.get("turn_id") or 0)

                if ptype in ("model", "assistant"):
                    assistant_turn_ids.add(turn_id)
                    if ctype == "tool_call" or '"tool_calls"' in meta:
                        tool_calls_count += 1
                        if _WROTE_MAIN_PAT.search(content) or _WROTE_MAIN_PAT.search(meta):
                            wrote_main_via_tool = True
                    else:
                        if _UNPARSED_TOOL_PAT.search(content):
                            unparsed_tool_call = True
                elif ptype in ("tool", "environment") or ctype == "tool_result":
                    tool_results_count += 1
                    err = _classify_tool_error(content)
                    if err:
                        tool_errors.append(err)

                if len(convo_preview) < 10 and ptype not in ("system",):
                    convo_preview.append(
                        {
                            "turn": turn_id,
                            "ptype": ptype,
                            "ctype": ctype,
                            "text": content[:350],
                        }
                    )

            final_out = str(s.get("output") or "")
            if _UNPARSED_TOOL_PAT.search(final_out):
                unparsed_tool_call = True
            proof_in_final_text = bool(_LEAN_PROOF_IN_TEXT_PAT.search(final_out))

            st = stats_by_bench[bench]
            st["total_attempts"] += 1
            if score >= 1.0:
                st["passed"] += 1
            turns_by_bench[bench].append(len(assistant_turn_ids))
            tool_calls_hist[bench][min(tool_calls_count, 10)] += 1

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

            all_records_by_bench[bench].append(
                {
                    "doc_id": s.get("doc_id"),
                    "trial_id": tid,
                    "score": score,
                    "verdict_status": v_status,
                    "verdict_reason": v_reason,
                    "stop_reason": sr,
                    "assistant_turns": len(assistant_turn_ids),
                    "tool_calls": tool_calls_count,
                    "tool_results": tool_results_count,
                    "unparsed_tool_call": unparsed_tool_call,
                    "wrote_main_via_tool": wrote_main_via_tool,
                    "proof_in_final_text": proof_in_final_text,
                    "tool_errors": sorted(set(tool_errors)),
                    "final_output_head": final_out[:400],
                    "final_output_tail": final_out[-400:],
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
                "hist": dict(sorted(Counter(turns).items())),
            },
            "tool_calls_hist_capped_10": dict(sorted(tool_calls_hist[bench].items())),
            "tool_errors": dict(tool_err_by_bench[bench]),
            "stop_reasons": dict(stop_by_bench[bench]),
        }
        recs = all_records_by_bench[bench]
        sampled_30[bench] = rng.sample(recs, min(15, len(recs)))

    print("=== SUMMARY ACROSS ALL 4,872 ATTEMPTS ===")
    print(json.dumps(summary, indent=2))
    print("=== 5 QUOTED EXAMPLES (mix of tool-calling, zero-tool-call, and passing) ===")
    all_recs = all_records_by_bench.get("minif2f-compiler", []) + all_records_by_bench.get("proofnet-verified-compiler", [])
    with_tc = [r for r in all_recs if r["tool_calls"] > 0]
    zero_tc = [r for r in all_recs if r["tool_calls"] == 0]
    passed = [r for r in all_recs if r["score"] >= 1.0]
    examples = (passed[:1] + with_tc[:2] + zero_tc[:2])[:5]
    for idx, ex in enumerate(examples, 1):
        print(
            f"--- Example {idx}: {ex['doc_id']} (score={ex['score']}, turns={ex['assistant_turns']}, "
            f"tool_calls={ex['tool_calls']}, stop={ex['stop_reason']}, verdict={ex['verdict_status']}:{ex['verdict_reason']}) ---"
        )
        print("CONVO:", json.dumps(ex["convo_preview"][:6], indent=2)[:1200])

    StoragePath(OUT_PATH).write_text(json.dumps({"summary": summary, "sampled_30": sampled_30}, indent=2) + "\n")
    print(f"Saved full diagnosis to {OUT_PATH}")


if __name__ == "__main__":
    main()
