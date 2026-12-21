# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare tokenized 262k Levanter TreeCaches for the three Lean-on-Snowball SFT arms.

Arm 1: All audited Goedel-Prover-V3 traces (applying Min Li's audit and masking answer-seeking turns).
Arm 2: #11648 verified Nemotron-Math-Proofs-v1 Lean proofs (with v4.34.1 mechanical renames), matched
       to Arm 1's exact unmasked trained token count.
Arm 3: Arm 1 + Arm 2 combined.

All arms exclude statement/informal overlaps with miniF2F, ProofNet-Verified, PutnamBench, and
IMO-LeanProofBench, and write ChatLmDatasetFormat TreeCaches (input_ids + assistant_masks) in Reno.
"""

import argparse
import hashlib
import json
import logging
import random
import re
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from haliax import Axis
from huggingface_hub import hf_hub_download
from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig, dataset_for_component
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import SerialCacheWriter, TreeCache
from levanter.utils.thread_utils import blocking_wait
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
from marin.datakit.download.nemotron_lean_upgrade import load_lean_upgrade, upgrade_messages
from marin.datakit.download.nemotron_sft_v3 import NEMOTRON_SFT_V3_REPOSITORIES
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    PINNED_INPUTS,
    eval_problems,
    shingles,
    statement_key,
)
from experiments.post_training.task_curation.datasets.lean.eval_overlap import (
    THRESHOLD as OVERLAP_THRESHOLD,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    _extract_main_lean,
    protected_target,
)
from experiments.sft_new_mix.sources import (
    LEAN_UPGRADE_DATASET_ID,
    LEAN_UPGRADE_FILE,
    LEAN_UPGRADE_REVISION,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_BASE_MODEL = "s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1/base"
DEFAULT_OUTPUT_PREFIX = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data"
SEQ_LEN = 262_144
PACK = 256
EXEMPLAR = {
    "input_ids": np.zeros((0,), dtype=np.int32),
    "assistant_masks": np.zeros((0,), dtype=np.int32),
}
_LEAN_FENCE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL)


def _download_tokenizer(base_model_uri: str, dst: Path) -> tuple[AutoTokenizer, str]:
    dst.mkdir(parents=True, exist_ok=True)
    src = StoragePath(base_model_uri)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        remote = src / name
        if remote.exists():
            (dst / name).write_bytes(remote.read_bytes())
    tok = AutoTokenizer.from_pretrained(str(dst))
    template = json.loads((dst / "tokenizer_config.json").read_text())["chat_template"]
    return tok, template


def _build_eval_overlap_index(tmp: Path) -> tuple[set[str], list[tuple[str, frozenset[tuple[str, ...]]]]]:
    """Load miniF2F (Test+Valid), ProofNet-Verified, PutnamBench, and IMO-LeanProofBench overlap keys."""
    eval_dir = tmp / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("Test.lean", "Valid.lean", "proofnet-verified.jsonl", "putnam.json", "lean_proof_bench_v2.csv"):
        url = PINNED_INPUTS[filename]
        dest = eval_dir / filename
        req = urllib.request.Request(url, headers={"User-Agent": "marin-lean-snowball"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
    problems = eval_problems(
        [eval_dir / "Test.lean", eval_dir / "Valid.lean"],
        eval_dir / "proofnet-verified.jsonl",
        eval_dir / "putnam.json",
        eval_dir / "lean_proof_bench_v2.csv",
    )
    formal_keys: set[str] = set()
    informal_shingles: list[tuple[str, frozenset[tuple[str, ...]]]] = []
    for prob in problems:
        if prob.get("formal"):
            key = statement_key(prob["formal"])
            if key:
                formal_keys.add(key)
        if prob.get("informal"):
            sh = shingles(prob["informal"])
            if sh:
                informal_shingles.append((prob["eval"], sh))
    LOGGER.info(
        "Loaded 4-benchmark eval overlap index: %d problems, %d formal keys, %d informal shingle sets",
        len(problems),
        len(formal_keys),
        len(informal_shingles),
    )
    return formal_keys, informal_shingles


def _matches_informal_overlap(
    text: str,
    eval_shingles: list[tuple[str, frozenset[tuple[str, ...]]]],
    inverted: dict[tuple[str, ...], list[int]],
) -> str | None:
    cand = shingles(text)
    if not cand:
        return None
    hits: dict[int, int] = {}
    for sh in cand:
        for idx in inverted.get(sh, ()):
            hits[idx] = hits.get(idx, 0) + 1
    for idx, inter in hits.items():
        name, ref = eval_shingles[idx]
        union = len(cand) + len(ref) - inter
        if union > 0 and inter / union >= OVERLAP_THRESHOLD:
            return name
    return None


def _build_inverted_index(
    eval_shingles: list[tuple[str, frozenset[tuple[str, ...]]]],
) -> dict[tuple[str, ...], list[int]]:
    inv: dict[tuple[str, ...], list[int]] = {}
    for idx, (_, sh_set) in enumerate(eval_shingles):
        for sh in sh_set:
            inv.setdefault(sh, []).append(idx)
    return inv


def _to_template_messages(raw_messages: list[dict], tools_raw: str | list | None) -> tuple[list[dict], list[dict]]:
    tools: list[dict] = []
    if isinstance(tools_raw, str) and tools_raw.strip():
        tools = json.loads(tools_raw)
    elif isinstance(tools_raw, list):
        tools = tools_raw
    converted: list[dict] = []
    for msg in raw_messages:
        entry: dict = {"role": msg.get("role"), "content": msg.get("content") or ""}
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


_MSG_START_ID = 128006
_ASSISTANT_PREFIX = (128006, 78191, 128007, 198)


def _tokenize_with_turn_mask(
    tokenizer: AutoTokenizer,
    messages: list[dict],
    tools: list[dict],
    trained_assistant_indices: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize a conversation in O(N) and return (input_ids, assistant_masks) respecting per-turn masks."""
    kwargs = {"tools": tools, "enable_thinking": True} if tools else {"enable_thinking": True}
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **kwargs)
    if hasattr(full_ids, "input_ids"):
        full_ids = full_ids.input_ids
    full_ids = list(full_ids)
    n = len(full_ids)
    mask = np.zeros(n, dtype=np.int32)

    assistant_msg_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    # Find all Llama-3 message boundaries (token 128006) in a single O(N) scan
    msg_starts = [pos for pos, tok in enumerate(full_ids) if tok == _MSG_START_ID]
    assistant_spans: list[tuple[int, int]] = []
    for k, pos in enumerate(msg_starts):
        if pos + 4 <= n and tuple(full_ids[pos : pos + 4]) == _ASSISTANT_PREFIX:
            end = msg_starts[k + 1] if k + 1 < len(msg_starts) else n
            assistant_spans.append((pos + 4, end))

    if len(assistant_spans) == len(assistant_msg_indices):
        for msg_idx, (start, end) in zip(assistant_msg_indices, assistant_spans, strict=True):
            if msg_idx in trained_assistant_indices:
                mask[start:end] = 1
        return np.asarray(full_ids, dtype=np.int32), mask

    # Fallback if a message contained a literal 128006 token or non-standard header
    prev_len = 0
    for idx, msg in enumerate(messages):
        prefix_ids = tokenizer.apply_chat_template(
            messages[: idx + 1], tokenize=True, add_generation_prompt=False, **kwargs
        )
        if hasattr(prefix_ids, "input_ids"):
            prefix_ids = prefix_ids.input_ids
        cur_len = len(prefix_ids)
        if msg.get("role") == "assistant" and idx in trained_assistant_indices:
            start = prev_len
            for pos in range(prev_len, min(cur_len, prev_len + 12)):
                if full_ids[pos] == 128007:
                    start = pos + 2 if pos + 1 < cur_len and full_ids[pos + 1] == 198 else pos + 1
                    break
            mask[start:cur_len] = 1
        prev_len = cur_len
    return np.asarray(full_ids, dtype=np.int32), mask


def _tokenize_onereply(tokenizer: AutoTokenizer, messages: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Fast tokenization for 2-turn (user -> assistant) or 3-turn (system -> user -> assistant) Nemotron rows."""
    kwargs = {"enable_thinking": True}
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **kwargs)
    if hasattr(full_ids, "input_ids"):
        full_ids = full_ids.input_ids
    full_ids = list(full_ids)
    prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, **kwargs)
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids.input_ids
    mask = np.zeros(len(full_ids), dtype=np.int32)
    mask[len(prompt_ids) :] = 1
    return np.asarray(full_ids, dtype=np.int32), mask


def _collect_arm1_goedel(
    tmp: Path,
    tokenizer: AutoTokenizer,
    formal_keys: set[str],
    eval_shingles: list[tuple[str, frozenset[tuple[str, ...]]]],
    inverted: dict[tuple[str, ...], list[int]],
) -> tuple[list[dict[str, np.ndarray]], dict]:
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

    examples: list[dict[str, np.ndarray]] = []
    dropped_overlap = 0
    dropped_too_long = 0
    total_tokens = 0
    trained_tokens = 0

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
                    dropped_overlap += 1
                    continue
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
                examples.append({"input_ids": ids, "assistant_masks": mask})
                total_tokens += len(ids)
                trained_tokens += int(mask.sum())
                if len(examples) % 500 == 0:
                    LOGGER.info(
                        "Arm 1 (Goedel): %d rows tokenized (%dM trained tok)", len(examples), trained_tokens // 1_000_000
                    )

    stats = {
        "rows": len(examples),
        "dropped_overlap": dropped_overlap,
        "dropped_too_long": dropped_too_long,
        "total_tokens": total_tokens,
        "trained_tokens": trained_tokens,
    }
    LOGGER.info("Arm 1 (Goedel) complete: %s", stats)
    return examples, stats


def _collect_arm2_nemotron(
    tmp: Path,
    tokenizer: AutoTokenizer,
    target_trained_tokens: int,
    formal_keys: set[str],
    eval_shingles: list[tuple[str, frozenset[tuple[str, ...]]]],
    inverted: dict[tuple[str, ...], list[int]],
) -> tuple[list[dict[str, np.ndarray]], dict]:
    upgrade_file = hf_hub_download(
        repo_id=LEAN_UPGRADE_DATASET_ID,
        revision=LEAN_UPGRADE_REVISION,
        filename=LEAN_UPGRADE_FILE,
        repo_type="dataset",
    )
    upgrade = load_lean_upgrade(str(Path(upgrade_file).parent), Path(upgrade_file).name)
    LOGGER.info(
        "Loaded #11648 Lean upgrade: %d unchanged, %d mechanical renamed",
        len(upgrade.unchanged),
        len(upgrade.renamed),
    )
    repo_id, revision, files = NEMOTRON_SFT_V3_REPOSITORIES["math_proofs_v1"]
    lean_jsonl = hf_hub_download(
        repo_id=repo_id,
        revision=revision,
        filename=files["lean"],
        repo_type="dataset",
    )

    # First pass: collect eligible verified UUIDs ranked deterministically by sha256 so we only tokenize what we need
    # (we tokenize in ranked order until we reach target_trained_tokens).
    eligible_uuids = upgrade.unchanged | set(upgrade.renamed.keys())
    ranked = sorted(eligible_uuids, key=lambda u: hashlib.sha256(f"leansnow-arm2:{u}".encode()).digest())
    # Estimate ~5,500 trained tokens per Nemotron proof -> 526.7M / 5,500 ≈ 96k rows; take top 140k UUIDs in one scan.
    needed_pool = set(ranked[:160_000])
    rank_order = {u: i for i, u in enumerate(ranked[:160_000])}

    pool_rows: list[tuple[int, str, list[dict]]] = []
    dropped_rename_fail = 0
    dropped_overlap = 0
    with Path(lean_jsonl).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            uuid = row.get("uuid")
            if uuid not in needed_pool:
                continue
            messages = row.get("messages") or []
            if not messages or messages[-1].get("role") != "assistant":
                continue
            if uuid in upgrade.renamed:
                upgraded = upgrade_messages(messages, upgrade.renamed[uuid])
                if upgraded is None:
                    dropped_rename_fail += 1
                    continue
                messages = upgraded
            # Check formal + informal overlap against all 4 eval suites
            overlap = False
            for m in messages:
                content = m.get("content") or ""
                for block in _LEAN_FENCE.findall(content):
                    sk = statement_key(block)
                    if sk and sk in formal_keys:
                        overlap = True
                        break
                if overlap:
                    break
            if not overlap:
                user_text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
                if _matches_informal_overlap(user_text, eval_shingles, inverted) is not None:
                    overlap = True
            if overlap:
                dropped_overlap += 1
                continue
            # Drop leading empty system message if present, matching nemotron_sft_v3.py
            if messages[0].get("role") == "system" and not (messages[0].get("content") or "").strip():
                messages = messages[1:]
            pool_rows.append((rank_order[uuid], uuid, messages))

    pool_rows.sort(key=lambda item: item[0])
    LOGGER.info(
        "Arm 2 (Nemotron): scanned pool -> %d clean verified rows (dropped %d rename_fail, %d eval_overlap)",
        len(pool_rows),
        dropped_rename_fail,
        dropped_overlap,
    )

    examples: list[dict[str, np.ndarray]] = []
    total_tokens = 0
    trained_tokens = 0
    dropped_too_long = 0
    for _, _, messages in pool_rows:
        if trained_tokens >= target_trained_tokens:
            break
        converted, _ = _to_template_messages(messages, None)
        ids, mask = _tokenize_onereply(tokenizer, converted)
        if len(ids) > SEQ_LEN or not np.any(mask):
            dropped_too_long += 1
            continue
        examples.append({"input_ids": ids, "assistant_masks": mask})
        total_tokens += len(ids)
        trained_tokens += int(mask.sum())
        if len(examples) % 5000 == 0:
            LOGGER.info(
                "Arm 2 (Nemotron): %d rows tokenized (%dM / %dM trained tok)",
                len(examples),
                trained_tokens // 1_000_000,
                target_trained_tokens // 1_000_000,
            )

    stats = {
        "rows": len(examples),
        "dropped_rename_fail": dropped_rename_fail,
        "dropped_overlap": dropped_overlap,
        "dropped_too_long": dropped_too_long,
        "total_tokens": total_tokens,
        "trained_tokens": trained_tokens,
        "target_trained_tokens": target_trained_tokens,
    }
    LOGGER.info("Arm 2 (Nemotron) complete: %s", stats)
    return examples, stats


def _write_arm(
    arm_name: str,
    examples: list[dict[str, np.ndarray]],
    output_prefix: str,
    template: str,
    tokenizer_uri: str,
) -> dict:
    arm_dir = f"{output_prefix.rstrip('/')}/{arm_name}"
    cache_dir = f"{arm_dir}/train"
    LOGGER.info("Writing %s (%d examples) to %s", arm_name, len(examples), cache_dir)
    with SerialCacheWriter(cache_dir, EXEMPLAR) as writer:
        for i in range(0, len(examples), 256):
            writer.write_batch(examples[i : i + 256])

    fmt = ChatLmDatasetFormat(chat_template=template, mask_user_turns=True, slice_strategy="drop")
    component = DatasetComponent(
        source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=arm_dir),
        cache_dir=arm_dir,
        format=fmt,
        split="train",
        pack=PACK,
    )
    cache = TreeCache.load(cache_dir, EXEMPLAR)
    packed = dataset_for_component(
        component,
        Axis("position", SEQ_LEN),
        cache,
        eos_id=None,
        block_cross_document_attention=True,
        remainder="pad",
    )
    packed_rows = blocking_wait(packed.async_len())

    manifest = {
        "tokenizer": tokenizer_uri,
        "components": {
            arm_name: {
                "type": "cached",
                "cache_dir": arm_dir,
                "format": {
                    "type": "chat",
                    "chat_template": template,
                    "mask_user_turns": True,
                    "slice_strategy": "drop",
                },
                "pack": PACK,
            }
        },
        "train_weights": {arm_name: 1.0},
    }
    manifest_dir = StoragePath(arm_dir)
    manifest_dir.mkdirs()
    (manifest_dir / "data.json").write_text(json.dumps(manifest, indent=2) + "\n")
    LOGGER.info("%s written: rows=%d packed_262k_rows=%d", arm_name, len(examples), packed_rows)
    return {
        "arm": arm_name,
        "dir": arm_dir,
        "rows": len(examples),
        "packed_262k_rows": packed_rows,
        "total_tokens": sum(len(e["input_ids"]) for e in examples),
        "trained_tokens": sum(int(e["assistant_masks"].sum()) for e in examples),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    args = parser.parse_args()

    configure_coreweave_s3()
    with TemporaryDirectory(prefix="leansnow-sft-prep-") as tmp_str:
        tmp = Path(tmp_str)
        tokenizer, template = _download_tokenizer(args.base_model, tmp / "tokenizer")
        formal_keys, eval_shingles = _build_eval_overlap_index(tmp)
        inverted = _build_inverted_index(eval_shingles)

        arm1_examples, arm1_stats = _collect_arm1_goedel(tmp, tokenizer, formal_keys, eval_shingles, inverted)
        arm2_examples, arm2_stats = _collect_arm2_nemotron(
            tmp, tokenizer, arm1_stats["trained_tokens"], formal_keys, eval_shingles, inverted
        )

        rng = random.Random(42)
        arm1_shuffled = list(arm1_examples)
        rng.shuffle(arm1_shuffled)
        arm2_shuffled = list(arm2_examples)
        rng.shuffle(arm2_shuffled)
        arm3_shuffled = [*arm1_examples, *arm2_examples]
        rng.shuffle(arm3_shuffled)

        arm1_receipt = _write_arm("arm1-goedel", arm1_shuffled, args.output_prefix, template, args.base_model)
        arm2_receipt = _write_arm("arm2-nemotron", arm2_shuffled, args.output_prefix, template, args.base_model)
        arm3_receipt = _write_arm("arm3-both", arm3_shuffled, args.output_prefix, template, args.base_model)

        receipt = {
            "seq_len": SEQ_LEN,
            "pack": PACK,
            "base_model": args.base_model,
            "arm1_stats": arm1_stats,
            "arm2_stats": arm2_stats,
            "arms": {
                "arm1-goedel": arm1_receipt,
                "arm2-nemotron": arm2_receipt,
                "arm3-both": arm3_receipt,
            },
        }
        out = StoragePath(args.output_prefix) / "receipt.json"
        out.write_text(json.dumps(receipt, indent=2) + "\n")
        LOGGER.info("SFT data prep receipt saved to %s:\n%s", out, json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
