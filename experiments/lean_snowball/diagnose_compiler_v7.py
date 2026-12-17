# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose leansnow-base-compiler-v7 traces from evaluation_attempts result_blobs + samples."""

import json
import random
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from finestore.layout import HEAD_FILE
from finestore.store import DataStore
from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

RECORDS_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/evals"
RUN_ID = "leansnow-base-compiler-v7"
GOEDEL_SAMPLE_PATH = "s3://marin-rno2a/marin/raw/goedel-prover-v3/iter1/train.parquet"
OUT_PATH = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/compiler_v7_trace_diagnosis_v4.json"

_UNPARSED_TOOL_PAT = re.compile(
    r"<tool_call>|<\|call\||<\|python_tag\||\"name\"\s*:\s*\"bash\"|```json\s*\{\s*\"command\"",
    re.IGNORECASE,
)
_LEAN_PROOF_IN_TEXT_PAT = re.compile(r"```lean4?\b|\btheorem\s+\w+.*?:=\s*by\b", re.DOTALL | re.IGNORECASE)
_WROTE_MAIN_PAT = re.compile(r"Main\.lean", re.IGNORECASE)
_EDITED_MAIN_PAT = re.compile(r"(?:>|>>|\btee\b|\bsed\b|\bpython3?\b|\bcat\b|\bprintf\b|\becho\b).*Main\.lean", re.DOTALL)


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
    if "timed out" in low or "timeout" in low:
        return "tool_timeout"
    if '"exit_code":' in low and '"exit_code": 0' not in low and '"exit_code":0' not in low:
        return "nonzero_exit"
    if '"returncode":' in low and '"returncode": 0' not in low and '"returncode":0' not in low:
        return "nonzero_exit"
    if "error:" in low:
        return "lean_or_tool_error"
    return None


def _inspect_goedel_format() -> dict:
    try:
        from huggingface_hub import hf_hub_download
        from marin.datakit.download.goedel_prover_v3 import REPOSITORY, REVISION

        p = hf_hub_download(REPOSITORY, "iter1/train.parquet", repo_type="dataset", revision=REVISION)
        pf = pq.ParquetFile(p)
        row = next(pf.iter_batches(batch_size=1, row_groups=[0])).to_pylist()[0]
        msgs = row.get("messages") or []
        tools = row.get("tools") or []
        sample_msgs = []
        for idx, m in enumerate(msgs):
            if idx < 6 or idx >= len(msgs) - 4:
                sample_msgs.append(
                    {
                        "idx": idx,
                        "role": m.get("role"),
                        "loss": m.get("loss"),
                        "content_head": str(m.get("content") or "")[:600],
                        "reasoning_head": str(m.get("reasoning_content") or "")[:200],
                        "tool_calls": m.get("tool_calls"),
                    }
                )
        return {
            "path": p,
            "tools": tools,
            "num_messages": len(msgs),
            "sample_messages": sample_msgs,
        }
    except Exception as exc:
        return {"error": repr(exc)}


def main() -> None:
    configure_coreweave_s3()
    archives = _discover_archives()

    stats_by_bench: dict[str, Counter] = defaultdict(Counter)
    turns_by_bench: dict[str, list[int]] = defaultdict(list)
    tool_calls_hist: dict[str, Counter] = defaultdict(Counter)
    tool_err_by_bench: dict[str, Counter] = defaultdict(Counter)
    stop_by_bench: dict[str, Counter] = defaultdict(Counter)
    step_stop_by_bench: dict[str, Counter] = defaultdict(Counter)
    all_records_by_bench: dict[str, list[dict]] = defaultdict(list)
    blob_missing = 0

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()

        attempts_by_key: dict[tuple[str, str], dict] = {}
        for a in view.iter_rows("evaluation_attempts"):
            if a.get("phase") == "finished":
                tid = f"{a.get('dataset')}/{a.get('trial')}/{a.get('retry')}"
                attempts_by_key[(str(a.get("task_id") or ""), tid)] = a

        for s in view.iter_rows("samples"):
            bench = str(s.get("task") or "unknown")
            doc_id = str(s.get("doc_id") or "")
            tid = str(s.get("trial_id") or "")
            grading = s.get("grading") or {}
            if isinstance(grading, str):
                grading = json.loads(grading)
            score = float(grading.get("score") or 0.0)
            v_status, v_reason = _parse_verdict(grading)
            att = attempts_by_key.get((doc_id, tid)) or {}
            sr = str(att.get("stop_reason") or "unknown")
            stop_by_bench[bench][sr] += 1

            blob_ref = att.get("result_blob")
            if not blob_ref:
                blob_missing += 1
                msgs = []
                steps = []
            else:
                blob = json.loads(view.read_blob(blob_ref).decode("utf-8", errors="replace"))
                convos = blob.get("conversations") or []
                convo0 = convos[0] if convos else {}
                msgs = convo0.get("messages") or []
                steps = convo0.get("steps") or []

            assistant_turns = 0
            tool_calls_count = 0
            tool_results_count = 0
            unparsed_tool_call = False
            wrote_main_via_tool = False
            edited_main_via_tool = False
            tool_errors: list[str] = []
            convo_preview: list[dict] = []
            last_assistant_text = ""
            had_nonempty_reasoning = False
            empty_content_and_no_tc = 0

            for st_obj in steps:
                t_obj = st_obj.get("turn") or {}
                t_sr = str(t_obj.get("stop_reason") or "")
                if t_sr:
                    step_stop_by_bench[bench][t_sr] += 1
            comp_toks = att.get("completion_tokens") or 0
            prompt_toks = att.get("prompt_tokens") or 0
            if comp_toks >= 16000:
                stats_by_bench[bench]["hit_16k_comp_tokens"] += 1
            if prompt_toks >= 120000:
                stats_by_bench[bench]["hit_120k_prompt_tokens"] += 1

            step_msgs = [(st_obj.get("turn") or {}).get("message") or {} for st_obj in steps]
            step_idx = 0
            for m_idx, m in enumerate(msgs):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                sm = step_msgs[step_idx] if role == "assistant" and step_idx < len(step_msgs) else {}
                if role == "assistant":
                    step_idx += 1
                reasoning = str(
                    m.get("reasoning_content")
                    or m.get("reasoning")
                    or sm.get("reasoning_content")
                    or sm.get("reasoning")
                    or ""
                )
                tcs = m.get("tool_calls") or sm.get("tool_calls") or []

                if role == "assistant":
                    assistant_turns += 1
                    if reasoning.strip():
                        had_nonempty_reasoning = True
                    if tcs:
                        tool_calls_count += len(tcs)
                        for tc in tcs:
                            fn = tc.get("function") or {}
                            args = str(fn.get("arguments") or "")
                            if _WROTE_MAIN_PAT.search(args):
                                wrote_main_via_tool = True
                            if _EDITED_MAIN_PAT.search(args):
                                edited_main_via_tool = True
                    else:
                        if not content.strip():
                            empty_content_and_no_tc += 1
                        if _UNPARSED_TOOL_PAT.search(content) or _UNPARSED_TOOL_PAT.search(reasoning):
                            unparsed_tool_call = True
                    last_assistant_text = content or reasoning
                elif role == "tool":
                    tool_results_count += 1
                    err = _classify_tool_error(content)
                    if err:
                        tool_errors.append(err)

                if role != "system" and len(convo_preview) < 8:
                    entry = {"idx": m_idx, "role": role, "content": content[:350]}
                    if reasoning:
                        entry["reasoning_head"] = reasoning[:200]
                        entry["reasoning_tail"] = reasoning[-200:]
                    if tcs:
                        entry["tool_calls"] = [
                            {
                                "name": (tc.get("function") or {}).get("name"),
                                "args": str((tc.get("function") or {}).get("arguments") or "")[:300],
                            }
                            for tc in tcs[:3]
                        ]
                    convo_preview.append(entry)

            final_out = str(s.get("output") or "") or last_assistant_text
            if _UNPARSED_TOOL_PAT.search(final_out):
                unparsed_tool_call = True
            proof_in_final_text = bool(_LEAN_PROOF_IN_TEXT_PAT.search(final_out))

            st = stats_by_bench[bench]
            st["total_attempts"] += 1
            if score >= 1.0:
                st["passed"] += 1
            turns_by_bench[bench].append(assistant_turns)
            tool_calls_hist[bench][min(tool_calls_count, 10)] += 1

            if tool_calls_count == 0:
                st["zero_tool_calls"] += 1
            else:
                st["with_tool_calls"] += 1
            if empty_content_and_no_tc > 0 and tool_calls_count == 0:
                st["empty_reply_no_tool_call"] += 1
            if had_nonempty_reasoning:
                st["had_reasoning_field"] += 1
            if unparsed_tool_call:
                st["unparsed_tool_call_text"] += 1
            if proof_in_final_text and not edited_main_via_tool:
                st["proof_in_final_reply_never_edited_file"] += 1
            if wrote_main_via_tool:
                st["tool_mentioned_main_lean"] += 1
            if edited_main_via_tool:
                st["tool_edited_main_lean"] += 1
                if "sorryax" in v_reason.lower():
                    st["edited_main_lean_but_grader_saw_sorry"] += 1
                else:
                    st["edited_main_lean_and_grader_saw_edit"] += 1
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
                    "assistant_turns": assistant_turns,
                    "tool_calls": tool_calls_count,
                    "tool_results": tool_results_count,
                    "unparsed_tool_call": unparsed_tool_call,
                    "wrote_main_via_tool": wrote_main_via_tool,
                    "edited_main_via_tool": edited_main_via_tool,
                    "proof_in_final_text": proof_in_final_text,
                    "tool_errors": sorted(set(tool_errors)),
                    "convo_preview": convo_preview,
                }
            )

    summary = {"blob_missing": blob_missing}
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
                "hist_capped_15": dict(sorted(Counter(min(t, 15) for t in turns).items())),
            },
            "tool_calls_hist_capped_10": dict(sorted(tool_calls_hist[bench].items())),
            "tool_errors": dict(tool_err_by_bench[bench]),
            "attempt_stop_reasons": dict(stop_by_bench[bench]),
            "step_stop_reasons": dict(step_stop_by_bench[bench]),
        }
        recs = all_records_by_bench[bench]
        sampled_30[bench] = rng.sample(recs, min(15, len(recs)))

    goedel_fmt = _inspect_goedel_format()

    print("=== SUMMARY ACROSS ALL 4,872 ATTEMPTS ===")
    print(json.dumps(summary, indent=2))
    print("=== 5 QUOTED EXAMPLES ===")
    all_recs = all_records_by_bench.get("minif2f-compiler", []) + all_records_by_bench.get("proofnet-verified-compiler", [])
    passed = [r for r in all_recs if r["score"] >= 1.0]
    with_tc_fail = [r for r in all_recs if r["tool_calls"] > 0 and r["score"] < 1.0]
    unparsed = [r for r in all_recs if r["unparsed_tool_call"] and r["tool_calls"] == 0]
    zero_tc_proof = [r for r in all_recs if r["tool_calls"] == 0 and r["proof_in_final_text"] and not r["unparsed_tool_call"]]
    examples = (passed[:1] + with_tc_fail[:2] + unparsed[:1] + zero_tc_proof[:1])[:5]
    for idx, ex in enumerate(examples, 1):
        print(
            f"--- Example {idx}: {ex['doc_id']} (score={ex['score']}, turns={ex['assistant_turns']}, "
            f"tool_calls={ex['tool_calls']}, edited={ex['edited_main_via_tool']}, unparsed={ex['unparsed_tool_call']}, "
            f"stop={ex['stop_reason']}, verdict={ex['verdict_status']}:{ex['verdict_reason']}) ---"
        )
        print("CONVO:", json.dumps(ex["convo_preview"], indent=2)[:2500])

    print("=== GOEDEL FORMAT SAMPLE ===")
    print(json.dumps(goedel_fmt, indent=2)[:3000])

    StoragePath(OUT_PATH).write_text(
        json.dumps({"summary": summary, "sampled_30": sampled_30, "goedel_format": goedel_fmt}, indent=2) + "\n"
    )
    print(f"Saved full diagnosis to {OUT_PATH}")


if __name__ == "__main__":
    main()
