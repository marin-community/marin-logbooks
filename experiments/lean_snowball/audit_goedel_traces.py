# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check cw-rno2a SFT registration prerequisites and audit 50 random Goedel-Prover-V3 traces."""

import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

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
    REPOSITORY as GOEDEL_REPO,
    REVISION as GOEDEL_REVISION,
    SUMMARY_TURNS_FILE,
    load_audit_lists,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.datakit.decontam.config import decon_models
from experiments.datakit.decontam.items import prepared_items_step
from experiments.datakit.decontam.required_binding import required_eval_binding


def check_rno2a_prereqs() -> dict:
    """Check whether SFT registration prerequisites exist in cw-rno2a vs us-east-02a (read-only)."""
    results = {}
    for prefix_name, prefix in (
        ("cw-rno2a", "s3://marin-rno2a/marin"),
        ("cw-us-east-02a", "s3://marin-us-east-02a/marin"),
    ):
        os.environ["MARIN_PREFIX"] = prefix
        entry = {}
        try:
            items_step = prepared_items_step()
            entry["items_path"] = items_step.output_path
            entry["items_exists"] = StoragePath(items_step.output_path).exists()
        except Exception as exc:
            entry["items_error"] = repr(exc)
        try:
            models = decon_models()
            entry["decon_models"] = {
                "encoder": str(models.encoder_path),
                "encoder_exists": StoragePath(models.encoder_path).exists(),
                "scorer": str(models.scorer_path),
                "scorer_exists": StoragePath(models.scorer_path).exists(),
            }
        except Exception as exc:
            entry["decon_models_error"] = repr(exc)
        try:
            binding = required_eval_binding()
            entry["eval_binding"] = {
                "aa_manifest": binding.aa.manifest_path,
                "aa_exists": StoragePath(binding.aa.manifest_path).exists(),
                "uncheatable_manifest": binding.uncheatable.manifest_path,
                "uncheatable_exists": StoragePath(binding.uncheatable.manifest_path).exists(),
                "lmh_manifest": binding.lmh.manifest_path,
                "lmh_exists": StoragePath(binding.lmh.manifest_path).exists(),
                "atlas_path": binding.atlas.path,
                "atlas_exists": StoragePath(binding.atlas.path).exists(),
            }
        except Exception as exc:
            entry["eval_binding_error"] = repr(exc)
        # Check for any pre-built DeconKeys directories
        try:
            keys_matches = [str(p) for p in StoragePath(f"{prefix}/datakit/decontam/_keys*").glob()]
            entry["keys_dirs"] = keys_matches[:5]
        except Exception as exc:
            entry["keys_error"] = repr(exc)
        results[prefix_name] = entry
    return results


def audit_50_goedel_traces() -> dict:
    """Sample 50 random audited Goedel-Prover-V3 traces and inspect for quality/damage issues."""
    with TemporaryDirectory(prefix="goedel-50-audit-") as tmp_str:
        tmp = Path(tmp_str)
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

        all_rows: list[tuple[str, int, dict]] = []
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
                for row in pf.read_row_group(rg_idx).to_pylist():
                    row_idx = row_offset
                    row_offset += 1
                    key = row.get("key")
                    if key in EVAL_OVERLAP_KEYS:
                        continue
                    entry = audit.rows.get(row_idx)
                    if entry is not None and entry.eval_name is not None:
                        continue
                    messages = list(row["messages"])
                    masked_indices: set[int] = set()
                    if entry is not None:
                        if entry.drop_turns is not None:
                            start_drop = entry.drop_turns[0]
                            cut = (
                                start_drop - 1
                                if start_drop > 0 and messages[start_drop - 1].get("role") == "tool"
                                else start_drop
                            )
                            messages = messages[:cut]
                        if entry.answer_seeking_turns:
                            masked_indices = set(entry.answer_seeking_turns)
                    all_rows.append((iteration, row_idx, {"key": key, "messages": messages, "masked": sorted(masked_indices)}))

        rng = random.Random(42)
        sample = rng.sample(all_rows, 50)
        counts: Counter[str] = Counter()
        records: list[dict] = []

        for iteration, row_idx, item in sample:
            msgs = item["messages"]
            flags: list[str] = []

            # 1. Check conversion damage: missing/empty roles, malformed tool_calls JSON, orphan tool turns
            prev_had_tc = False
            for i, m in enumerate(msgs):
                role = m.get("role")
                tcs = m.get("tool_calls") or []
                if role not in ("system", "user", "assistant", "tool"):
                    flags.append("conversion_bad_role")
                if role == "tool" and not prev_had_tc:
                    flags.append("conversion_orphan_tool")
                if role == "assistant":
                    if not (m.get("content") or "").strip() and not (m.get("reasoning_content") or "").strip() and not tcs:
                        flags.append("conversion_empty_assistant")
                    for tc in tcs:
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        args_str = fn.get("arguments") if isinstance(fn, dict) else None
                        if isinstance(args_str, str):
                            try:
                                parsed = json.loads(args_str)
                                if not isinstance(parsed, dict) or "command" not in parsed:
                                    flags.append("conversion_bad_tool_args")
                            except json.JSONDecodeError:
                                flags.append("conversion_invalid_tool_json")
                prev_had_tc = bool(tcs)

            # 2. Check cut-off replies: last message is not assistant, or last assistant has tool_calls (unresolved) or ends mid-sentence
            last_msg = msgs[-1] if msgs else {}
            last_role = last_msg.get("role")
            last_content = (last_msg.get("content") or "").strip()
            last_reasoning = (last_msg.get("reasoning_content") or "").strip()
            if last_role != "assistant":
                flags.append("cutoff_ends_on_non_assistant")
            elif last_msg.get("tool_calls"):
                flags.append("cutoff_dangling_tool_call")
            elif last_content and last_content[-1] not in ".!?`'\")}]*":
                flags.append("cutoff_mid_sentence")
            elif not last_content and last_reasoning:
                flags.append("cutoff_reasoning_only_final")

            # 3. Check reasoning loops: repeated identical bash commands >=3 times OR repeated 80-char reasoning phrases >=4 times
            cmds: list[str] = []
            has_reasoning_loop = False
            for m in msgs:
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        args_str = fn.get("arguments") or ""
                        try:
                            cmd = json.loads(args_str).get("command", "").strip()
                            if cmd:
                                cmds.append(cmd)
                        except Exception:
                            pass
                    rc = m.get("reasoning_content") or ""
                    if len(rc) > 400:
                        # Check for 60-char substring repeated >= 4 times inside one turn
                        chunks = [rc[k : k + 60] for k in range(0, len(rc) - 60, 60)]
                        if chunks and Counter(chunks).most_common(1)[0][1] >= 4:
                            has_reasoning_loop = True
            if cmds and Counter(cmds).most_common(1)[0][1] >= 3:
                flags.append("loop_repeated_command_3x")
            if has_reasoning_loop:
                flags.append("loop_repeated_reasoning")

            # 4. Check wrong or unfinished proof: look at the last `lean` compile observation & last Main.lean write
            last_lean_obs = None
            last_lean_had_error = False
            last_lean_had_sorry = False
            for i, m in enumerate(msgs):
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        try:
                            cmd = json.loads(fn.get("arguments") or "{}").get("command", "")
                        except Exception:
                            cmd = ""
                        if "lean " in cmd or "lake " in cmd:
                            if i + 1 < len(msgs) and msgs[i + 1].get("role") == "tool":
                                obs = msgs[i + 1].get("content") or ""
                                last_lean_obs = obs[:400]
                                obs_low = obs.lower()
                                last_lean_had_error = ("error:" in obs_low or "exit_code=1" in obs_low or "exited with" in obs_low)
                                last_lean_had_sorry = ("declaration uses 'sorry'" in obs_low or "sorryax" in obs_low)
            if last_lean_obs is None:
                flags.append("proof_never_compiled")
            elif last_lean_had_error:
                flags.append("proof_last_compile_error")
            elif last_lean_had_sorry:
                flags.append("proof_last_compile_sorry")

            unique_flags = sorted(set(flags))
            for f in unique_flags:
                counts[f] += 1
            if not unique_flags:
                counts["clean"] += 1

            records.append(
                {
                    "iteration": iteration,
                    "row_idx": row_idx,
                    "key": item["key"],
                    "num_messages": len(msgs),
                    "num_masked_turns": len(item["masked"]),
                    "last_role": last_role,
                    "flags": unique_flags,
                    "last_content_tail": last_content[-250:],
                    "last_lean_obs": last_lean_obs,
                }
            )

        return {
            "sample_size": len(sample),
            "total_audited_pool": len(all_rows),
            "flag_counts": dict(counts),
            "records": records,
        }


def main() -> None:
    configure_coreweave_s3()
    prereqs = check_rno2a_prereqs()
    print("=== PREREQS ===")
    print(json.dumps(prereqs, indent=2))
    audit = audit_50_goedel_traces()
    print("=== 50-TRACE AUDIT SUMMARY ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "records"}, indent=2))
    out = StoragePath("s3://marin-rno2a/marin/experiments/lean-snowball/analysis/goedel_50_trace_audit.json")
    out.write_text(json.dumps({"prereqs": prereqs, "audit": audit}, indent=2) + "\n")
    print(f"Saved full audit to {out}")


if __name__ == "__main__":
    main()
