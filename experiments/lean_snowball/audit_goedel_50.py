# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check cw-rno2a vs cw-us-east-02a decon models + audit 50 random Goedel-Prover-V3 traces."""

import json
import os
import random
import re
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.datakit.download.goedel_prover_v3 import (
    ANSWER_SEEKING_TURNS_FILE,
    AUDIT_DATASET_ID,
    AUDIT_DIRECTORY,
    AUDIT_REVISION,
    EVAL_OVERLAP_FILE,
    EVAL_OVERLAP_KEYS,
    ITERATIONS,
    REPOSITORY,
    REVISION,
    SUMMARY_TURNS_FILE,
    load_audit_lists,
    row_to_chat_doc,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.decontam.config import MODEL_NAMES, MODELS_RELATIVE

OUT_PATH = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis/goedel_50_trace_audit_v2.json"

_REPEAT_PAT = re.compile(r"(.{40,120})\1{3,}", re.DOTALL)


def _check_models() -> dict:
    out = {}
    for region, prefix in [
        ("cw-rno2a", "s3://marin-rno2a/marin"),
        ("cw-us-east-02a", "s3://marin-us-east-02a/marin"),
    ]:
        models = {}
        for name in MODEL_NAMES:
            p = prefix_join(prefix, f"{MODELS_RELATIVE}/{name}")
            files = StoragePath(prefix_join(p, "*")).glob()
            models[name] = {"path": p, "exists": bool(files), "file_count": len(files)}
        out[region] = models
    return out


def _get_cmd(tc: dict) -> str:
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, dict):
        return str(args.get("command") or "")
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return str(parsed.get("command") or "")
        except json.JSONDecodeError:
            return args
    return ""


def _parse_tool_obs(content: str) -> tuple[int | None, str]:
    try:
        obj = json.loads(content)
        if isinstance(obj, dict) and "returncode" in obj:
            rc = obj.get("returncode")
            out = str(obj.get("output") or obj.get("output_head") or "")
            return (int(rc) if rc is not None else None), out
    except Exception:
        pass
    return None, content


def main() -> None:
    configure_coreweave_s3()
    model_check = _check_models()
    print("=== DECON MODELS CHECK ===")
    print(json.dumps(model_check, indent=2))

    # Download audit files locally
    audit_dir = None
    for fname in (EVAL_OVERLAP_FILE, SUMMARY_TURNS_FILE, ANSWER_SEEKING_TURNS_FILE):
        local = hf_hub_download(AUDIT_DATASET_ID, f"{AUDIT_DIRECTORY}/{fname}", repo_type="dataset", revision=AUDIT_REVISION)
        if audit_dir is None:
            audit_dir = str(os.path.dirname(os.path.dirname(os.path.dirname(local))))

    # Collect all (iter, row_idx, key) for non-overlap rows so we can sample 50 uniformly across the 7,422 rows
    parquets = {}
    audits = {}
    index_pool: list[tuple[str, int]] = []
    for it in ITERATIONS:
        parquets[it] = hf_hub_download(REPOSITORY, f"{it}/train.parquet", repo_type="dataset", revision=REVISION)
        audits[it] = load_audit_lists(audit_dir, it)
        pf = pq.ParquetFile(parquets[it])
        idx = 0
        for batch in pf.iter_batches(batch_size=256, columns=["key"]):
            for k in batch.column("key").to_pylist():
                if k not in EVAL_OVERLAP_KEYS:
                    index_pool.append((it, idx))
                idx += 1

    rng = random.Random(20261217)
    chosen = set(rng.sample(index_pool, 50))
    chosen_by_iter: dict[str, set[int]] = {it: set() for it in ITERATIONS}
    for it, idx in chosen:
        chosen_by_iter[it].add(idx)

    counts = Counter()
    records = []

    for it in ITERATIONS:
        if not chosen_by_iter[it]:
            continue
        pf = pq.ParquetFile(parquets[it])
        idx = 0
        for batch in pf.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                if idx in chosen_by_iter[it]:
                    raw_msgs = list(row.get("messages") or [])
                    has_summary = bool(row.get("summary"))
                    docs = row_to_chat_doc(row, iteration=it, row_index=idx, audit=audits[it])
                    conv_dropped = len(docs) == 0

                    # Analyze raw trajectory (before summary drop)
                    lean_checks = 0
                    lean_clean_ok = False
                    last_lean_ok = False
                    submitted = False
                    reasoning_loop = False
                    cutoff_reply = False
                    sorry_warning_at_last_lean = False
                    last_assistant_idx = -1
                    num_assistant = 0
                    num_tool_calls = 0

                    # Track paired tool_call_id -> command
                    cmd_by_id: dict[str, str] = {}
                    for m_i, m in enumerate(raw_msgs):
                        role = m.get("role")
                        content = str(m.get("content") or "")
                        reasoning = str(m.get("reasoning_content") or "")
                        tcs = m.get("tool_calls") or []
                        if role == "assistant":
                            num_assistant += 1
                            last_assistant_idx = m_i
                            if _REPEAT_PAT.search(reasoning) or _REPEAT_PAT.search(content):
                                reasoning_loop = True
                            for tc in tcs:
                                num_tool_calls += 1
                                cmd = _get_cmd(tc)
                                tc_id = str(tc.get("id") or "")
                                if tc_id:
                                    cmd_by_id[tc_id] = cmd
                                if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmd:
                                    submitted = True
                        elif role == "tool":
                            tc_id = str(m.get("tool_call_id") or "")
                            cmd = cmd_by_id.get(tc_id, "")
                            rc, out = _parse_tool_obs(content)
                            if "lean" in cmd and "Main.lean" in cmd:
                                lean_checks += 1
                                has_sorry_warn = "uses `sorry`" in out or "uses 'sorry'" in out
                                has_err = "error:" in out.lower()
                                if rc == 0 and not has_sorry_warn and not has_err:
                                    lean_clean_ok = True
                                    last_lean_ok = True
                                    sorry_warning_at_last_lean = False
                                else:
                                    last_lean_ok = False
                                    sorry_warning_at_last_lean = has_sorry_warn

                    # Check if raw trajectory ended without submission (e.g. hit summary compaction or unfinished)
                    if not submitted:
                        counts["no_submit_command_in_segment"] += 1
                    if has_summary:
                        counts["compaction_summary_segment"] += 1
                    if not submitted and not has_summary:
                        counts["unfinished_non_compaction"] += 1

                    # Check last assistant reply for cut-off (no tool call and ends mid-sentence, or empty)
                    if last_assistant_idx >= 0:
                        lm = raw_msgs[last_assistant_idx]
                        l_content = str(lm.get("content") or "").strip()
                        l_tcs = lm.get("tool_calls") or []
                        if not l_tcs and not has_summary:
                            if not l_content or (l_content[-1] not in ".!?`\"')]}"):
                                cutoff_reply = True

                    # Check conversion damage in Harmony chat doc
                    conv_issues = []
                    if conv_dropped:
                        conv_issues.append("dropped_by_row_to_chat_doc")
                    else:
                        doc = docs[0]
                        d_msgs = doc["messages"]
                        # Verify role sequence & that no tool output is trained
                        train_turns = doc.get("source_train_turns") or []
                        if len(train_turns) != len(d_msgs):
                            conv_issues.append(f"train_turns_len_mismatch:{len(train_turns)}!={len(d_msgs)}")
                        for dm, tr in zip(d_msgs, train_turns, strict=False):
                            if tr and dm.get("role") != "assistant":
                                conv_issues.append(f"non_assistant_trained:{dm.get('role')}")
                        if d_msgs and d_msgs[-1].get("role") == "tool":
                            conv_issues.append("ends_on_tool_message")
                        if has_summary and d_msgs:
                            # Confirm summary was stripped
                            if "summary" in str(d_msgs[-1]).lower() and len(d_msgs) >= len(raw_msgs):
                                conv_issues.append("summary_not_stripped")

                    if lean_clean_ok:
                        counts["compiled_clean_at_least_once"] += 1
                    if last_lean_ok:
                        counts["last_lean_check_clean"] += 1
                    if not lean_clean_ok and not has_summary:
                        counts["never_compiled_clean_non_compaction"] += 1
                    if reasoning_loop:
                        counts["reasoning_loop_detected"] += 1
                    if cutoff_reply:
                        counts["cutoff_reply"] += 1
                    if conv_issues:
                        counts["conversion_damage"] += 1

                    records.append(
                        {
                            "iter": it,
                            "row_idx": idx,
                            "key": row.get("key"),
                            "segment": row.get("segment"),
                            "has_summary": has_summary,
                            "num_assistant_turns": num_assistant,
                            "num_tool_calls": num_tool_calls,
                            "lean_checks": lean_checks,
                            "lean_clean_ok": lean_clean_ok,
                            "last_lean_ok": last_lean_ok,
                            "submitted": submitted,
                            "reasoning_loop": reasoning_loop,
                            "cutoff_reply": cutoff_reply,
                            "conv_issues": conv_issues,
                        }
                    )
                idx += 1

    summary = {
        "sample_size": len(records),
        "total_non_overlap_pool": len(index_pool),
        "counts": dict(counts),
        "decon_models": model_check,
    }
    print("=== 50-TRACE GOEDEL AUDIT V2 ===")
    print(json.dumps(summary, indent=2))
    StoragePath(OUT_PATH).write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
