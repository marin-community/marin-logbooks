# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run PACKED_SNOWBALL_BASE_PREPARED (AnchorRowInit) and verify every tensor, qk_mult, and tokenizer."""

import argparse
import hashlib
import json
import logging

import numpy as np
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import lower
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from safetensors.numpy import load as load_safetensors

from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER
from experiments.post_training.snowball_sft import (
    HF_MODEL,
    HF_REVISION,
    PACKED_SNOWBALL_ANCHORS,
    PACKED_SNOWBALL_BASE_PREPARED,
)
from experiments.sft.prepare_checkpoint import (
    _LM_HEAD_TENSOR,
    _SAFETENSORS_INDEX,
    HubCheckpoint,
    _resolve_source,
)

logger = logging.getLogger(__name__)

EXPECTED_QK_MULT = 1.75
VERIFY_PROMPTS = (
    "<|start_header_id|>user<|end_header_id|>\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n",
    "<|start_think|>reasoning<|end_think|>final answer<|eot_id|>",
)


def _sha256_stream(fs, path: str, chunk_size: int = 32 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with fs.open(path, "rb") as src:
        while chunk := src.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_prepared_base(
    prepared_dir: str,
    *,
    source_repo: str = HF_MODEL,
    source_revision: str = HF_REVISION,
    anchors: dict[int, int] = PACKED_SNOWBALL_ANCHORS,
    reference_tokenizer: str = SFT_MIX_TOKENIZER,
) -> dict:
    """Verify AnchorRowInit rows, tensor invariance, qk_mult=1.75, and tokenizer parity."""
    source = _resolve_source(HubCheckpoint(source_repo, source_revision))

    # 1. Config check: qk_mult == 1.75
    cfg = json.loads(StoragePath(prefix_join(prepared_dir, "config.json")).read_text())
    qk_mult = cfg.get("qk_mult")
    if qk_mult != EXPECTED_QK_MULT:
        raise ValueError(f"Expected qk_mult={EXPECTED_QK_MULT}, got {qk_mult!r}")

    # 2. Target LM-head shard check: 7 rows equal anchors, every other row & tensor unchanged
    index = json.loads(StoragePath(prefix_join(prepared_dir, _SAFETENSORS_INDEX)).read_text())
    weight_map: dict[str, str] = index["weight_map"]
    lm_head_shard = weight_map[_LM_HEAD_TENSOR]

    orig_tensors = load_safetensors(source.fs.cat_file(source.path(lm_head_shard)))
    prep_tensors = load_safetensors(StoragePath(prefix_join(prepared_dir, lm_head_shard)).read_bytes())
    if set(orig_tensors) != set(prep_tensors):
        raise ValueError(f"Tensor key mismatch in {lm_head_shard}")

    orig_head = orig_tensors[_LM_HEAD_TENSOR]
    prep_head = prep_tensors[_LM_HEAD_TENSOR]
    if orig_head.shape != prep_head.shape or orig_head.dtype != prep_head.dtype:
        raise ValueError(
            f"lm_head shape/dtype changed: {orig_head.shape}/{orig_head.dtype} -> {prep_head.shape}/{prep_head.dtype}"
        )

    for tid, aid in anchors.items():
        if not np.array_equal(prep_head[tid], orig_head[aid]):
            raise ValueError(f"LM-head row {tid} does not equal anchor row {aid}")
        if not np.array_equal(prep_head[aid], orig_head[aid]):
            raise ValueError(f"Anchor row {aid} was unexpectedly modified")

    mask = np.ones(orig_head.shape[0], dtype=bool)
    mask[list(anchors.keys())] = False
    if not np.array_equal(prep_head[mask], orig_head[mask]):
        raise ValueError("Non-reseeded rows of lm_head.weight changed")

    other_tensors_checked = 0
    for name in orig_tensors:
        if name == _LM_HEAD_TENSOR:
            continue
        if not np.array_equal(prep_tensors[name], orig_tensors[name]):
            raise ValueError(f"Tensor {name} in {lm_head_shard} unexpectedly changed")
        other_tensors_checked += 1

    # 3. Every unmodified shard file matches source byte-for-byte via SHA-256
    unmodified_shards = sorted({s for s in weight_map.values() if s != lm_head_shard})
    for shard in unmodified_shards:
        src_sha = _sha256_stream(source.fs, source.path(shard))
        dst_path = StoragePath(prefix_join(prepared_dir, shard))
        dst_h = hashlib.sha256()
        with dst_path.open("rb") as f:
            while chunk := f.read(32 * 1024 * 1024):
                dst_h.update(chunk)
        if dst_h.hexdigest() != src_sha:
            raise ValueError(f"Unmodified shard {shard} SHA-256 mismatch")

    # 4. Tokenizer parity with SFT_MIX_TOKENIZER
    prep_tok = load_tokenizer(prepared_dir)
    ref_tok = load_tokenizer(reference_tokenizer)
    if prep_tok.vocab_size != ref_tok.vocab_size:
        raise ValueError(f"Tokenizer vocab_size mismatch: {prep_tok.vocab_size} != {ref_tok.vocab_size}")
    for prompt in VERIFY_PROMPTS:
        if prep_tok.encode(prompt) != ref_tok.encode(prompt):
            raise ValueError(f"Tokenizer encode mismatch on {prompt!r}")

    report = {
        "prepared_dir": prepared_dir,
        "source": f"{source_repo}@{source_revision}",
        "qk_mult": qk_mult,
        "lm_head_shard": lm_head_shard,
        "anchors_verified": {str(k): v for k, v in anchors.items()},
        "other_tensors_in_lm_head_shard_unchanged": other_tensors_checked,
        "unmodified_shards_sha256_verified": len(unmodified_shards),
        "tokenizer_vocab_size": prep_tok.vocab_size,
        "tokenizer_matches_sft_mix_tokenizer": True,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", default=None, help="Verify an existing prepared directory without running.")
    args = parser.parse_args()

    configure_logging()
    configure_coreweave_s3()

    if args.verify_only:
        prepared_dir = args.verify_only
    else:
        spec = lower(PACKED_SNOWBALL_BASE_PREPARED)
        StepRunner().run([spec])
        prepared_dir = spec.output_path

    report = verify_prepared_base(prepared_dir)
    report_path = prefix_join(prepared_dir, "anchor_init_verification.json")
    StoragePath(report_path).write_text(json.dumps(report, indent=2, sort_keys=True))
    logger.info("Verification PASSED; wrote %s", report_path)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
