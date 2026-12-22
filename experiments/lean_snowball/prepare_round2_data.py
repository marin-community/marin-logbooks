# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare tokenized 262k Levanter TreeCache for Lean-on-Snowball Round 2 self-distillation SFT.

Implements PLAN-ROUND2.md:
1. Reads all k=8 compiler-interactive rollouts from Round 2 sampling FineStore archives.
2. Computes per-task solve rate s = passed / total and applies the Goedel drop rule (drop easy tasks s >= 7/8).
3. Filters passing self-proofs from frontier tasks (1 <= passed <= 6):
   - stop_reason == "tool_calls" on final assistant turn (clean submission)
   - passes Snowball's own chat template tokenization & tool-call format validation
   - no severe repetition loop (4x repeated 40-120 char span)
   - total tokens <= 262,144; assistant-only loss (mask_user_turns=True)
   - deduplicates and keeps up to 3 shortest/cleanest passing trajectories per frontier task
4. Retains audited Goedel-Prover-V3 teacher traces for unsolved tasks (passed == 0).
5. Adds ~17.5% replay by supervised tokens (~10% verified #11648 Nemotron single-shot proofs + ~7.5% easy Goedel).
6. Writes TreeCache + data.json + receipt.json to s3://marin-rno2a/marin/experiments/lean-snowball/sft-data-r2/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from finestore.store import DataStore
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
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.mini_swe.agent import BASH_TOOL

from experiments.lean_snowball.aggregate_compiler_eval import _discover_archives, _is_passed
from experiments.lean_snowball.measure_clarifications import _extract_messages
from experiments.lean_snowball.prepare_sft_data import (
    DEFAULT_BASE_MODEL,
    PACK,
    SEQ_LEN,
    _build_eval_overlap_index,
    _build_inverted_index,
    _collect_arm2_nemotron,
    _download_tokenizer,
    _matches_informal_overlap,
    _to_template_messages,
    _tokenize_with_turn_mask,
    _write_arm,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import statement_key
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import _extract_main_lean, protected_target

LOGGER = logging.getLogger(__name__)
DEFAULT_SAMPLING_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/round2-sampling"
DEFAULT_SAMPLING_RUN_ID = "leansnow-r2-sample-goedel-v6"
DEFAULT_OUTPUT_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data-r2"
_REPETITION_RE = re.compile(r"(.{40,120}?)\1{3,}", re.DOTALL)


def has_repetition_loop(messages: list[dict]) -> bool:
    """Return True if any assistant turn contains a 4x repeated 40-120 char span."""
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for field in ("content", "reasoning_content", "reasoning"):
            text = msg.get(field)
            if isinstance(text, str) and len(text) >= 160 and _REPETITION_RE.search(text) is not None:
                return True
    return False


def _normalize_rollout_messages(raw_messages: list[dict]) -> list[dict] | None:
    """Normalize RolloutEngine/MiniSweAgent messages to Snowball chat template format."""
    cleaned: list[dict] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        entry: dict = {"role": role, "content": msg.get("content") or ""}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            entry["reasoning_content"] = reasoning
        if role == "assistant" and msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        if role == "tool":
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = msg["tool_call_id"]
            if msg.get("name"):
                entry["name"] = msg["name"]
        cleaned.append(entry)
    if not cleaned:
        return None
    # Verify final assistant turn ends with a tool call (clean submission).
    last_assistant = next((m for m in reversed(cleaned) if m["role"] == "assistant"), None)
    if last_assistant is None or not last_assistant.get("tool_calls"):
        return None
    return cleaned


def _load_source_row_to_key() -> dict[str, str]:
    """Map 'iter{1,2}/train.parquet:<row_idx>' -> Goedel problem key."""
    mapping: dict[str, str] = {}
    for iteration in ITERATIONS:
        fn = f"{iteration}/train.parquet"
        path = hf_hub_download(repo_id=GOEDEL_REPO, revision=GOEDEL_REVISION, filename=fn, repo_type="dataset")
        table = pq.read_table(path, columns=["key"])
        for idx, key in enumerate(table["key"].to_pylist()):
            if key is not None:
                mapping[f"{fn}:{idx}"] = str(key)
    return mapping


def _collect_round2_self_proofs(
    sampling_prefix: str,
    run_id: str,
    source_row_to_key: dict[str, str],
    tokenizer,
    max_per_task: int,
    easy_drop_threshold: int,
) -> tuple[list[dict[str, np.ndarray]], set[str], set[str], set[str], dict]:
    """Read Round 2 k=8 FineStore archives, apply >=7/8 drop rule, and tokenize passing frontier self-proofs."""
    archives = _discover_archives(sampling_prefix, run_id)
    if not archives:
        raise ValueError(f"No FineStore archives found for {run_id!r} under {sampling_prefix}")
    LOGGER.info("Discovered %d Round 2 sampling archives for %s", len(archives), run_id)

    task_attempts: dict[str, list[tuple[dict, bool, str, str]]] = defaultdict(list)
    task_to_key: dict[str, str] = {}

    for uri in archives:
        store = DataStore.open(uri)
        view = store.read_view()
        tables = set(view.table_names())
        if "evaluation_attempts" not in tables or "samples" not in tables:
            continue

        # Map (doc_id, trial_int) -> passed from the authoritative `samples` table.
        sample_passed: dict[tuple[str, int], bool] = {}
        for srow in view.iter_rows("samples"):
            doc_id = str(srow.get("doc_id") or "")
            raw_tid = srow.get("trial_id")
            if raw_tid is None:
                continue
            try:
                trial_num = int(str(raw_tid).rsplit(":", 1)[-1])
            except ValueError:
                continue
            grading = srow.get("grading") or {}
            if isinstance(grading, str):
                try:
                    grading = json.loads(grading)
                except json.JSONDecodeError:
                    grading = {}
            sample_passed[(doc_id, trial_num)] = _is_passed(grading)

        best: dict[tuple[str, int], dict] = {}
        for row in view.iter_rows("evaluation_attempts"):
            if row.get("phase") != "finished":
                continue
            tid = str(row.get("task_id") or "")
            trial = int(row.get("trial") or 0)
            retry = int(row.get("retry") or 0)
            srow_str = str(row.get("source_row") or "")
            if tid and srow_str in source_row_to_key:
                task_to_key[tid] = source_row_to_key[srow_str]
            prev = best.get((tid, trial))
            if prev is None or retry >= int(prev.get("retry") or 0):
                best[(tid, trial)] = row

        for (tid, trial), row in best.items():
            blob_name = str(row.get("result_blob") or "")
            passed = sample_passed.get((tid, trial), False)
            task_attempts[tid].append((row, passed, uri, blob_name))

    solve_hist: Counter[int] = Counter()
    frontier_tasks: set[str] = set()
    unsolved_keys: set[str] = set()
    easy_keys: set[str] = set()
    frontier_keys: set[str] = set()
    total_attempts = 0
    total_passed = 0

    for tid, rows in task_attempts.items():
        passed_count = 0
        for _row, passed, _uri, _blob in rows:
            total_attempts += 1
            if passed:
                passed_count += 1
        total_passed += passed_count
        solve_hist[passed_count] += 1
        gkey = task_to_key.get(tid)
        if passed_count == 0:
            if gkey:
                unsolved_keys.add(gkey)
        elif passed_count >= easy_drop_threshold:
            if gkey:
                easy_keys.add(gkey)
        else:
            frontier_tasks.add(tid)
            if gkey:
                frontier_keys.add(gkey)

    # Read passing blobs only for frontier tasks, grouped by archive URI to batch S3 reads.
    uri_to_blobs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for tid in frontier_tasks:
        for row, passed, uri, blob_name in task_attempts[tid]:
            if passed and blob_name:
                sr = str(row.get("stop_reason") or "")
                if sr and sr != "tool_calls":
                    continue
                uri_to_blobs[uri].append((tid, blob_name))

    filter_counts: Counter[str] = Counter()
    candidates_by_task: dict[str, list[tuple[int, str, dict[str, np.ndarray]]]] = defaultdict(list)
    tools = [BASH_TOOL]

    for uri, pairs in uri_to_blobs.items():
        store = DataStore.open(uri)
        view = store.read_view()
        blob_names = [b for _, b in pairs]
        blobs = view.read_blobs(blob_names) if blob_names else {}
        for tid, blob_name in pairs:
            raw = blobs.get(blob_name)
            if not raw:
                filter_counts["missing_blob"] += 1
                continue
            try:
                blob_obj = json.loads(raw)
            except Exception:
                filter_counts["bad_json"] += 1
                continue
            msgs, _ = _extract_messages(blob_obj)
            cleaned = _normalize_rollout_messages(msgs)
            if cleaned is None:
                filter_counts["bad_format_or_no_submit_toolcall"] += 1
                continue
            if has_repetition_loop(cleaned):
                filter_counts["repetition_loop"] += 1
                continue
            trained_indices = {i for i, m in enumerate(cleaned) if m.get("role") == "assistant"}
            try:
                ids, mask = _tokenize_with_turn_mask(tokenizer, cleaned, tools, trained_indices)
            except Exception:
                filter_counts["chat_template_error"] += 1
                continue
            if len(ids) > SEQ_LEN:
                filter_counts["over_262k_tokens"] += 1
                continue
            if int(mask.sum()) == 0:
                filter_counts["zero_trained_tokens"] += 1
                continue
            digest = hashlib.sha256(ids.tobytes()).hexdigest()
            candidates_by_task[tid].append((len(ids), digest, {"input_ids": ids, "assistant_masks": mask}))

    kept_examples: list[dict[str, np.ndarray]] = []
    for _tid, cands in sorted(candidates_by_task.items()):
        cands.sort(key=lambda item: item[0])
        seen_digests: set[str] = set()
        kept_for_task = 0
        for _length, digest, example in cands:
            if digest in seen_digests:
                filter_counts["duplicate_trajectory"] += 1
                continue
            seen_digests.add(digest)
            kept_examples.append(example)
            kept_for_task += 1
            if kept_for_task >= max_per_task:
                break

    stats = {
        "archives": len(archives),
        "unique_tasks_sampled": len(task_attempts),
        "total_attempts": total_attempts,
        "total_passed": total_passed,
        "overall_pass_rate": round(total_passed / max(total_attempts, 1), 4),
        "solve_rate_histogram": {str(k): v for k, v in sorted(solve_hist.items())},
        "frontier_tasks_count": len(frontier_tasks),
        "unsolved_keys_count": len(unsolved_keys),
        "easy_dropped_keys_count": len(easy_keys),
        "self_proofs_kept": len(kept_examples),
        "self_proofs_total_tokens": sum(len(e["input_ids"]) for e in kept_examples),
        "self_proofs_trained_tokens": sum(int(e["assistant_masks"].sum()) for e in kept_examples),
        "filter_rejections": dict(filter_counts),
    }
    LOGGER.info("Round 2 self-proofs collected: %s", json.dumps(stats))
    return kept_examples, frontier_keys, unsolved_keys, easy_keys, stats


def _collect_goedel_teacher_subsets(
    tmp: Path,
    tokenizer,
    formal_keys: set[str],
    eval_shingles: list[tuple[str, frozenset[tuple[str, ...]]]],
    inverted: dict[tuple[str, ...], list[int]],
    unsolved_keys: set[str],
    easy_keys: set[str],
    frontier_keys: set[str],
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], dict]:
    """Collect audited Goedel teacher traces split into (hard/unsolved, easy_replay_pool)."""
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

    hard_examples: list[dict[str, np.ndarray]] = []
    easy_pool: list[dict[str, np.ndarray]] = []
    skipped_frontier = 0
    dropped_overlap = 0
    dropped_too_long = 0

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
                key = str(row.get("key") or "")
                if key in EVAL_OVERLAP_KEYS:
                    dropped_overlap += 1
                    continue
                if key in frontier_keys:
                    skipped_frontier += 1
                    continue
                is_easy = key in easy_keys
                entry = audit.rows.get(row_idx)
                if entry is not None and entry.eval_name is not None:
                    dropped_overlap += 1
                    continue
                target = protected_target(row)
                if target is not None:
                    extracted = _extract_main_lean(row["messages"], target)
                    if extracted is not None:
                        sk = statement_key(extracted[1])
                        if sk and sk in formal_keys:
                            dropped_overlap += 1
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
                user_text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
                if _matches_informal_overlap(user_text, eval_shingles, inverted) is not None:
                    dropped_overlap += 1
                    continue
                converted, tools = _to_template_messages(messages, row.get("tools"))
                trained_indices = {
                    i for i, m in enumerate(converted) if m.get("role") == "assistant" and i not in masked_indices
                }
                if not trained_indices:
                    continue
                ids, mask = _tokenize_with_turn_mask(tokenizer, converted, tools, trained_indices)
                if len(ids) > SEQ_LEN:
                    dropped_too_long += 1
                    continue
                ex = {"input_ids": ids, "assistant_masks": mask}
                if is_easy:
                    easy_pool.append(ex)
                else:
                    # Unsolved (0/8) or audited rows whose key wasn't in the sampled pool
                    hard_examples.append(ex)

    stats = {
        "hard_teacher_rows": len(hard_examples),
        "hard_teacher_trained_tokens": sum(int(e["assistant_masks"].sum()) for e in hard_examples),
        "easy_pool_rows": len(easy_pool),
        "easy_pool_trained_tokens": sum(int(e["assistant_masks"].sum()) for e in easy_pool),
        "skipped_frontier_teacher_rows": skipped_frontier,
        "dropped_overlap": dropped_overlap,
        "dropped_too_long": dropped_too_long,
    }
    LOGGER.info("Goedel teacher subsets collected: %s", json.dumps(stats))
    return hard_examples, easy_pool, stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sampling-prefix", default=DEFAULT_SAMPLING_PREFIX)
    parser.add_argument("--sampling-run-id", default=DEFAULT_SAMPLING_RUN_ID)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--max-per-task", type=int, default=3)
    parser.add_argument("--easy-drop-threshold", type=int, default=7)
    parser.add_argument("--nemotron-replay-fraction", type=float, default=0.10)
    parser.add_argument("--easy-replay-fraction", type=float, default=0.075)
    args = parser.parse_args()

    configure_coreweave_s3()
    with TemporaryDirectory(prefix="leansnow-r2-prep-") as tmp_str:
        tmp = Path(tmp_str)
        tokenizer, template = _download_tokenizer(args.base_model, tmp / "tokenizer")
        formal_keys, eval_shingles = _build_eval_overlap_index(tmp)
        inverted = _build_inverted_index(eval_shingles)
        source_row_to_key = _load_source_row_to_key()

        self_proofs, frontier_keys, unsolved_keys, easy_keys, self_stats = _collect_round2_self_proofs(
            args.sampling_prefix,
            args.sampling_run_id,
            source_row_to_key,
            tokenizer,
            args.max_per_task,
            args.easy_drop_threshold,
        )
        hard_teachers, easy_pool, teacher_stats = _collect_goedel_teacher_subsets(
            tmp, tokenizer, formal_keys, eval_shingles, inverted, unsolved_keys, easy_keys, frontier_keys
        )

        core_trained = sum(int(e["assistant_masks"].sum()) for e in self_proofs) + sum(
            int(e["assistant_masks"].sum()) for e in hard_teachers
        )
        replay_total_frac = args.nemotron_replay_fraction + args.easy_replay_fraction
        target_total_trained = int(core_trained / max(1.0 - replay_total_frac, 0.5))
        target_nemotron_trained = int(target_total_trained * args.nemotron_replay_fraction)
        target_easy_trained = int(target_total_trained * args.easy_replay_fraction)

        nemotron_examples, nemotron_stats = _collect_arm2_nemotron(
            tmp, tokenizer, target_nemotron_trained, formal_keys, eval_shingles, inverted
        )

        rng = random.Random(42)
        rng.shuffle(easy_pool)
        easy_replay: list[dict[str, np.ndarray]] = []
        easy_trained_acc = 0
        for ex in easy_pool:
            if easy_trained_acc >= target_easy_trained:
                break
            easy_replay.append(ex)
            easy_trained_acc += int(ex["assistant_masks"].sum())

        combined = [*self_proofs, *hard_teachers, *nemotron_examples, *easy_replay]
        rng.shuffle(combined)

        arm_receipt = _write_arm("round2-selfdistill", combined, args.output_prefix, template, args.base_model)
        packed_rows = arm_receipt["packed_262k_rows"]
        steps_4ep = math.ceil(4 * packed_rows / 64)
        steps_2ep = math.ceil(2 * packed_rows / 64)

        receipt = {
            "seq_len": SEQ_LEN,
            "pack": PACK,
            "base_model": args.base_model,
            "sampling_prefix": args.sampling_prefix,
            "sampling_run_id": args.sampling_run_id,
            "max_per_task": args.max_per_task,
            "easy_drop_threshold": args.easy_drop_threshold,
            "self_proofs_stats": self_stats,
            "teacher_stats": teacher_stats,
            "nemotron_replay_stats": nemotron_stats,
            "easy_replay_rows": len(easy_replay),
            "easy_replay_trained_tokens": easy_trained_acc,
            "arm": arm_receipt,
            "recommended_schedule": {
                "batch_size": 64,
                "epochs": 4,
                "steps_2_epochs": steps_2ep,
                "steps_4_epochs": steps_4ep,
            },
        }
        out = StoragePath(args.output_prefix) / "receipt.json"
        out.write_text(json.dumps(receipt, indent=2) + "\n")
        LOGGER.info("Round 2 SFT data prep receipt saved to %s:\n%s", out, json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
