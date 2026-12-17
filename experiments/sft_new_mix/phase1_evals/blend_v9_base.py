# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""(D) Blend v9 step-49 weights 25% back toward 10/05 base (0.75 * v9 + 0.25 * base) in BF16 schema-v2."""

import argparse
import gc
import json
import logging
import tempfile
from pathlib import Path

import ml_dtypes
import numpy as np
import safetensors.numpy as stnp
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.sft_new_mix.phase1_evals.audit_weight_deltas import BASE_URI, ORIG_URI, V9_URI, _CheckpointReader
from experiments.sft_new_mix.phase1_evals.reexport_v9_schema2 import (
    MAX_SHARD_BYTES,
    METADATA_FILES,
    _flush_shard,
    _split_and_cast_bf16,
)

logger = logging.getLogger(__name__)

DST_BLEND25 = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf-blend25/step-49"


def blend_to_schema2_bf16(
    v9_url: str,
    base_url: str,
    ref_url: str,
    dst_url: str,
    *,
    alpha_base: float = 0.25,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict:
    v9_r = _CheckpointReader(v9_url, max_cached_shards=1)
    base_r = _CheckpointReader(base_url, max_cached_shards=2)
    ref = StoragePath(ref_url)
    dst = StoragePath(dst_url)
    dst.mkdirs()

    ref_index = json.loads((ref / "model.safetensors.index.json").read_text())
    ref_keys = set(ref_index["weight_map"].keys())

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in v9_r.weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    written_files: list[tuple[str, list[str]]] = []
    cur_shard: dict[str, np.ndarray] = {}
    cur_bytes = 0
    total_bytes = 0
    written_keys: set[str] = set()
    w_v9 = np.float32(1.0 - alpha_base)
    w_base = np.float32(alpha_base)

    for s_idx, sh in enumerate(sorted(shard_to_keys), start=1):
        for key in sorted(shard_to_keys[sh]):
            v9_arr = v9_r.get_tensor(key).astype(np.float32)
            base_arr = base_r.get_tensor(key).astype(np.float32)
            blended = w_v9 * v9_arr + w_base * base_arr
            del v9_arr, base_arr
            for out_name, out_arr in _split_and_cast_bf16(key, blended):
                nbytes = out_arr.nbytes
                if cur_shard and cur_bytes + nbytes > max_shard_bytes:
                    _flush_shard(dst, cur_shard, len(written_files) + 1, written_files)
                    cur_shard.clear()
                    cur_bytes = 0
                    gc.collect()
                cur_shard[out_name] = out_arr
                cur_bytes += nbytes
                total_bytes += nbytes
                written_keys.add(out_name)
            del blended
        if s_idx % 10 == 0 or s_idx == len(shard_to_keys):
            logger.info("Blended %d/%d v9 shards (%d output tensors)", s_idx, len(shard_to_keys), len(written_keys))

    if cur_shard:
        _flush_shard(dst, cur_shard, len(written_files) + 1, written_files)
        cur_shard.clear()
        gc.collect()

    if written_keys != ref_keys:
        raise ValueError(f"Output key set mismatch: missing={sorted(ref_keys - written_keys)[:5]}")

    weight_map = {k: shard_name for shard_name, keys in written_files for k in keys}
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2, sort_keys=True) + "\n"
    )
    for fname in METADATA_FILES:
        src_meta = ref / fname
        if src_meta.exists():
            (dst / fname).write_bytes(src_meta.read_bytes())

    summary = {
        "v9": v9_url,
        "base": base_url,
        "dst": dst_url,
        "alpha_base": alpha_base,
        "num_shards": len(written_files),
        "num_tensors": len(written_keys),
        "total_bytes": total_bytes,
    }
    (dst / "blend-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _run_dry_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        b_dir, v_dir, r_dir, d_dir = root / "base", root / "v9", root / "ref", root / "dst"
        for d in (b_dir, v_dir, r_dir):
            d.mkdir()
        base_t = np.zeros((2, 2, 2), dtype=ml_dtypes.bfloat16)
        v9_t = np.ones((2, 2, 2), dtype=np.float32) * 4.0
        (b_dir / "s1.safetensors").write_bytes(stnp.save({"model.layers.0.mlp.experts.gate_proj.weight": base_t}))
        (b_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.layers.0.mlp.experts.gate_proj.weight": "s1.safetensors"}})
        )
        (v_dir / "s1.safetensors").write_bytes(stnp.save({"model.layers.0.mlp.experts.gate_proj.weight": v9_t}))
        (v_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.layers.0.mlp.experts.gate_proj.weight": "s1.safetensors"}})
        )
        (r_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.layers.0.mlp.experts.0.gate_proj.weight": "s1.safetensors",
                        "model.layers.0.mlp.experts.1.gate_proj.weight": "s1.safetensors",
                    }
                }
            )
        )
        (r_dir / "config.json").write_text(json.dumps({"grugmoe_artifact_schema_version": 2}))
        (r_dir / "generation_config.json").write_text(json.dumps({"eos_token_id": [128001, 128009]}))
        summary = blend_to_schema2_bf16(str(v_dir), str(b_dir), str(r_dir), str(d_dir), alpha_base=0.25)
        assert summary["num_tensors"] == 2
        print("LOCAL DRY-RUN OK:", json.dumps(summary))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _run_dry_run()
        return
    configure_coreweave_s3()
    summary = blend_to_schema2_bf16(V9_URI, BASE_URI, ORIG_URI, DST_BLEND25, alpha_base=0.25)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
