# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure Goedel-Prover-V3 token lengths under Snowball's tokenizer, check eval overlaps, and list Numina/Goedel overlaps."""

import argparse
import gzip
import json
import logging
import re
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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
    SUMMARY_TURNS_FILE,
    load_audit_lists,
)
from marin.datakit.download.goedel_prover_v3 import (
    REPOSITORY as GOEDEL_REPO,
)
from marin.datakit.download.goedel_prover_v3 import (
    REVISION as GOEDEL_REVISION,
)
from marin.datakit.download.nemotron_lean_upgrade import (
    RENAMED_PROOF_VERIFICATION,
    UNCHANGED_PROOF_VERIFICATIONS,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.evaluation.benchmarks.lean import MINIF2F_TEST_URL
from experiments.post_training.task_curation.datasets.lean.eval_overlap import statement_key
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    _extract_main_lean,
    protected_target,
)
from experiments.post_training.task_curation.datasets.lean.numina import NUMINA_FILE, NUMINA_REVISION
from experiments.post_training.task_curation.datasets.lean.proofs import PROOFNET_VERIFIED_REVISION
from experiments.sft_new_mix.sources import (
    LEAN_UPGRADE_DATASET_ID,
    LEAN_UPGRADE_FILE,
    LEAN_UPGRADE_REVISION,
)

SNOWBALL_BASE_REPO = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21"
SNOWBALL_BASE_REVISION = "fe666478454e79fe6027a0bab0388d9abd68f51a"
DEFAULT_OUTPUT_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/analysis"
CONTEXT_WINDOWS = (65536, 131072, 262144)


def _quantiles(values: list[int]) -> dict[str, float]:
    arr = np.array(values, dtype=np.int64)
    return {
        "count": int(arr.size),
        "sum": int(arr.sum()),
        "mean": round(float(arr.mean()), 1) if arr.size else 0.0,
        "min": int(arr.min()) if arr.size else 0,
        "p25": round(float(np.percentile(arr, 25)), 1) if arr.size else 0.0,
        "p50": round(float(np.percentile(arr, 50)), 1) if arr.size else 0.0,
        "p75": round(float(np.percentile(arr, 75)), 1) if arr.size else 0.0,
        "p90": round(float(np.percentile(arr, 90)), 1) if arr.size else 0.0,
        "p95": round(float(np.percentile(arr, 95)), 1) if arr.size else 0.0,
        "p99": round(float(np.percentile(arr, 99)), 1) if arr.size else 0.0,
        "max": int(arr.max()) if arr.size else 0,
    }


def _to_template_messages(raw_messages: list[dict], tools_raw: str | list | None) -> tuple[list[dict], list[dict]]:
    tools: list[dict] = []
    if isinstance(tools_raw, str) and tools_raw.strip():
        tools = json.loads(tools_raw)
    elif isinstance(tools_raw, list):
        tools = tools_raw
    converted: list[dict] = []
    for msg in raw_messages:
        role = msg.get("role")
        entry: dict = {"role": role, "content": msg.get("content") or ""}
        if msg.get("reasoning_content"):
            entry["reasoning_content"] = msg["reasoning_content"]
        if msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            entry["name"] = msg["name"]
        converted.append(entry)
    return converted, tools


def _measure_goedel(tmp: Path, tokenizer) -> tuple[dict, set[str], set[str]]:
    """Measure Goedel-Prover-V3 audited row lengths and extract keys/statements for Numina overlap."""
    audit_dir = tmp / "audit"
    for name in (EVAL_OVERLAP_FILE, SUMMARY_TURNS_FILE, ANSWER_SEEKING_TURNS_FILE):
        downloaded = hf_hub_download(
            repo_id=AUDIT_DATASET_ID,
            revision=AUDIT_REVISION,
            filename=f"{AUDIT_DIRECTORY}/{name}",
            repo_type="dataset",
        )
        dest = audit_dir / AUDIT_DIRECTORY / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Path(downloaded).read_bytes())

    total_lengths: list[int] = []
    trained_lengths: list[int] = []
    # For each context window: whole rows kept (rows, trained_tokens) and turn-boundary split (chunks, trained_tokens)
    whole_kept = {ctx: {"rows": 0, "trained_tokens": 0} for ctx in CONTEXT_WINDOWS}
    split_kept = {ctx: {"chunks": 0, "trained_tokens": 0} for ctx in CONTEXT_WINDOWS}
    goedel_keys: set[str] = set()
    goedel_norm_stmts: set[str] = set()
    rows_dropped_overlap = 0

    for iteration in ITERATIONS:
        audit = load_audit_lists(str(audit_dir), iteration)
        parquet_path = hf_hub_download(
            repo_id=GOEDEL_REPO,
            revision=GOEDEL_REVISION,
            filename=f"{iteration}/train.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(parquet_path)
        row_offset = 0
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx)
            for row in table.to_pylist():
                row_idx = row_offset
                row_offset += 1
                key = row.get("key")
                if isinstance(key, str):
                    goedel_keys.add(key)
                if key in EVAL_OVERLAP_KEYS:
                    rows_dropped_overlap += 1
                    continue
                target = protected_target(row)
                if target is not None:
                    extracted = _extract_main_lean(row["messages"], target)
                    if extracted is not None:
                        stmt_key = statement_key(extracted[1])
                        if stmt_key:
                            goedel_norm_stmts.add(stmt_key)

                messages = list(row["messages"])
                entry = audit.rows.get(row_idx)
                masked_indices: set[int] = set()
                if entry is not None:
                    if entry.eval_name is not None:
                        rows_dropped_overlap += 1
                        continue
                    if entry.drop_turns is not None:
                        start_drop = entry.drop_turns[0]
                        # Drop observation before summary request too, matching goedel_prover_v3.py
                        cut = (
                            start_drop - 1
                            if start_drop > 0 and messages[start_drop - 1].get("role") == "tool"
                            else start_drop
                        )
                        messages = messages[:cut]
                    masked_indices = set(entry.answer_seeking_turns)

                tpl_msgs, tools = _to_template_messages(messages, row.get("tools"))
                # Tokenize prefix (system + initial user + tools) once, then per-turn increments
                if len(tpl_msgs) < 2:
                    continue
                prefix_end = 1
                while prefix_end < len(tpl_msgs) and tpl_msgs[prefix_end]["role"] in ("system", "user"):
                    prefix_end += 1
                prefix_text = tokenizer.apply_chat_template(
                    tpl_msgs[:prefix_end], tools=tools or None, tokenize=False, enable_thinking=True
                )
                prefix_toks = len(tokenizer.encode(prefix_text, add_special_tokens=False))

                # Measure each message's token contribution cleanly via full render + per-message deltas
                full_text = tokenizer.apply_chat_template(
                    tpl_msgs, tools=tools or None, tokenize=False, enable_thinking=True
                )
                total_toks = len(tokenizer.encode(full_text, add_special_tokens=False))

                # Approximate per-message token counts by encoding each message's rendered turn segment
                turn_toks: list[tuple[int, int]] = []  # (total_msg_toks, trained_msg_toks)
                idx = prefix_end
                row_trained = 0
                while idx < len(tpl_msgs):
                    # Group one assistant message + its following tool/user responses as one turn boundary
                    group_start = idx
                    idx += 1
                    while idx < len(tpl_msgs) and tpl_msgs[idx]["role"] != "assistant":
                        idx += 1
                    seg_toks = 0
                    seg_trained = 0
                    for m_i in range(group_start, idx):
                        m = tpl_msgs[m_i]
                        m_text = (m.get("reasoning_content") or "") + (m.get("content") or "")
                        if m.get("tool_calls"):
                            m_text += json.dumps(m["tool_calls"])
                        m_len = len(tokenizer.encode(m_text, add_special_tokens=False)) + 8
                        seg_toks += m_len
                        if m["role"] == "assistant" and m_i not in masked_indices:
                            seg_trained += m_len
                    turn_toks.append((seg_toks, seg_trained))
                    row_trained += seg_trained

                total_lengths.append(total_toks)
                trained_lengths.append(row_trained)
                for ctx in CONTEXT_WINDOWS:
                    if total_toks <= ctx:
                        whole_kept[ctx]["rows"] += 1
                        whole_kept[ctx]["trained_tokens"] += row_trained
                    # Simulate turn-boundary splitting keeping prefix (system + task + tools + ~512 tok state summary)
                    cur = prefix_toks + 512
                    cur_trained = 0
                    chunks = 0
                    for t_tot, t_tr in turn_toks:
                        if cur + t_tot > ctx:
                            if cur_trained > 0:
                                chunks += 1
                                split_kept[ctx]["trained_tokens"] += cur_trained
                            cur = prefix_toks + 512 + t_tot
                            cur_trained = t_tr if cur <= ctx else 0
                        else:
                            cur += t_tot
                            cur_trained += t_tr
                    if cur_trained > 0:
                        chunks += 1
                        split_kept[ctx]["trained_tokens"] += cur_trained
                    split_kept[ctx]["chunks"] += chunks

        logging.info("Processed Goedel %s: %d rows so far", iteration, len(total_lengths))

    summary = {
        "rows_measured": len(total_lengths),
        "rows_dropped_overlap": rows_dropped_overlap,
        "total_tokens": _quantiles(total_lengths),
        "trained_tokens_unmasked": _quantiles(trained_lengths),
        "whole_row_kept_by_context": whole_kept,
        "turn_boundary_split_by_context": split_kept,
    }
    return summary, goedel_keys, goedel_norm_stmts


def _measure_numina_goedel_overlap(goedel_keys: set[str], goedel_norm_stmts: set[str]) -> dict:
    """List NuminaMath-LEAN rows sharing a problem with Goedel-Prover-V3 (by uuid or normalized statement)."""
    numina_path = hf_hub_download(
        repo_id="project-numina/NuminaMath-LEAN",
        revision=NUMINA_REVISION,
        filename=NUMINA_FILE,
        repo_type="dataset",
    )
    rows = pq.read_table(numina_path).to_pylist()
    numina_key_uuids = {k.removeprefix("numina/") for k in goedel_keys if k.startswith("numina/")}
    overlap_by_key: list[str] = []
    overlap_by_stmt: list[str] = []
    for row in rows:
        uuid = row.get("uuid")
        if not isinstance(uuid, str):
            continue
        if uuid in numina_key_uuids:
            overlap_by_key.append(uuid)
            continue
        stmt = row.get("formal_statement") or ""
        stmt_key = statement_key(stmt) if stmt else None
        if stmt_key and stmt_key in goedel_norm_stmts:
            overlap_by_stmt.append(uuid)
    all_overlap = sorted(set(overlap_by_key) | set(overlap_by_stmt))
    return {
        "numina_total_rows": len(rows),
        "overlap_by_key_count": len(overlap_by_key),
        "overlap_by_statement_only_count": len(overlap_by_stmt),
        "total_overlapping_uuids": len(all_overlap),
        "overlapping_uuids": all_overlap,
    }


def _check_nemotron_upgrade_and_eval_overlap() -> dict:
    """Count #11648 verified Nemotron Lean proofs and check normalized statement overlap with eval benchmarks."""
    upgrade_path = hf_hub_download(
        repo_id=LEAN_UPGRADE_DATASET_ID,
        revision=LEAN_UPGRADE_REVISION,
        filename=LEAN_UPGRADE_FILE,
        repo_type="dataset",
    )
    # Load ProofNet-Verified + miniF2F statements for quick statement overlap check
    proofnet_path = hf_hub_download(
        repo_id="marcusm117/ProofNet-Verified",
        revision=PROOFNET_VERIFIED_REVISION,
        filename="proofnet-verified.jsonl",
        repo_type="dataset",
    )
    eval_stmts: dict[str, str] = {}
    with Path(proofnet_path).open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("formal_stmt"):
                stmt_key = statement_key(row["formal_stmt"])
                if stmt_key:
                    eval_stmts[stmt_key] = f"proofnet:{row.get('name')}"

    minif2f_text = urllib.request.urlopen(MINIF2F_TEST_URL).read().decode()
    for match in re.finditer(r"theorem\s+(\S+).*?:=", minif2f_text, re.DOTALL):
        stmt_key = statement_key(match.group(0))
        if stmt_key:
            eval_stmts[stmt_key] = f"minif2f:{match.group(1)}"

    kept_unchanged = 0
    kept_renamed = 0
    overlaps: list[dict] = []
    with gzip.open(upgrade_path, "rt") as f:
        for line in f:
            row = json.loads(line)
            v = row.get("verified_by")
            if v in UNCHANGED_PROOF_VERIFICATIONS:
                kept_unchanged += 1
            elif v == RENAMED_PROOF_VERIFICATION:
                kept_renamed += 1
            else:
                continue
            lean_text = row.get("lean") or ""
            m = re.search(r"(?:theorem|lemma)\s+\S+.*?:=", lean_text, re.DOTALL)
            if m is not None:
                norm = statement_key(m.group(0))
                if norm and norm in eval_stmts:
                    overlaps.append({"uuid": row.get("uuid"), "eval": eval_stmts[norm]})

    return {
        "kept_unchanged": kept_unchanged,
        "kept_renamed": kept_renamed,
        "total_kept_uuids": kept_unchanged + kept_renamed,
        "eval_statement_overlaps_found": len(overlaps),
        "eval_statement_overlaps": overlaps[:200],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    args = parser.parse_args()
    configure_coreweave_s3()

    tokenizer = AutoTokenizer.from_pretrained(SNOWBALL_BASE_REPO, revision=SNOWBALL_BASE_REVISION)
    with TemporaryDirectory() as tmpdir:
        goedel_summary, goedel_keys, goedel_norm_stmts = _measure_goedel(Path(tmpdir), tokenizer)
    numina_overlap = _measure_numina_goedel_overlap(goedel_keys, goedel_norm_stmts)
    nemotron_summary = _check_nemotron_upgrade_and_eval_overlap()

    out = StoragePath(args.output_prefix)
    (out / "goedel_lengths.json").write_text(json.dumps(goedel_summary, indent=2), auto_mkdir=True)
    (out / "numina_goedel_overlap.json").write_text(json.dumps(numina_overlap, indent=2), auto_mkdir=True)
    (out / "nemotron_eval_overlap.json").write_text(json.dumps(nemotron_summary, indent=2), auto_mkdir=True)

    logging.info("GOEDEL SUMMARY: %s", json.dumps(goedel_summary))
    logging.info(
        "NUMINA/GOEDEL OVERLAP: %d/%d (by_key=%d, by_stmt=%d)",
        numina_overlap["total_overlapping_uuids"],
        numina_overlap["numina_total_rows"],
        numina_overlap["overlap_by_key_count"],
        numina_overlap["overlap_by_statement_only_count"],
    )
    logging.info(
        "NEMOTRON SUMMARY: %s", json.dumps({k: v for k, v in nemotron_summary.items() if k != "eval_statement_overlaps"})
    )


if __name__ == "__main__":
    main()
