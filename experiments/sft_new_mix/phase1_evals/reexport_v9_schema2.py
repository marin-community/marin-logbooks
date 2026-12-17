# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Re-export phase1-n10000-repro-v9 step-49 into the original n10000-v1 BF16 schema-v2 layout."""

import argparse
import gc
import json
import logging
import re
import tempfile
from pathlib import Path

import ml_dtypes
import numpy as np
import safetensors.numpy as stnp
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

SRC_V9 = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf/step-49"
REF_ORIG = "s3://marin-rno2a/marin/experiments/sftscale134/exports/n10000-v1/hf"
DST_V9_SCHEMA2 = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf-v2-bf16/step-49"

EXPERT_BANK_RE = re.compile(r"^(.*\.mlp\.experts)\.(gate_proj|up_proj|down_proj)\.weight$")
MAX_SHARD_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB, matching HF DEFAULT_MAX_SHARD_SIZE
METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)


def _split_and_cast_bf16(name: str, arr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    bf16 = np.ascontiguousarray(arr.astype(ml_dtypes.bfloat16))
    match = EXPERT_BANK_RE.fullmatch(name)
    if match is None:
        out_name = name.replace(".shared_expert.", ".shared_experts.0.")
        return [(out_name, bf16)]
    if bf16.ndim != 3:
        raise ValueError(f"Expected 3D stacked expert tensor for {name}, got shape {bf16.shape}")
    prefix, proj = match.group(1), match.group(2)
    return [(f"{prefix}.{i}.{proj}.weight", np.ascontiguousarray(bf16[i])) for i in range(bf16.shape[0])]


def _flush_shard(
    dst: StoragePath,
    shard_tensors: dict[str, np.ndarray],
    shard_idx: int,
    written_files: list[tuple[str, list[str]]],
) -> None:
    shard_name = f"model-{shard_idx:05d}.safetensors"
    blob = stnp.save(shard_tensors)
    (dst / shard_name).write_bytes(blob)
    written_files.append((shard_name, list(shard_tensors.keys())))
    logger.info(
        "Wrote %s (%d tensors, %.2f GiB)",
        shard_name,
        len(shard_tensors),
        len(blob) / (1024**3),
    )


def convert_v1_f32_to_v2_bf16(
    src_url: str, ref_url: str, dst_url: str, *, max_shard_bytes: int = MAX_SHARD_BYTES
) -> dict:
    src = StoragePath(src_url)
    ref = StoragePath(ref_url)
    dst = StoragePath(dst_url)
    dst.mkdirs()

    src_index = json.loads((src / "model.safetensors.index.json").read_text())
    ref_index = json.loads((ref / "model.safetensors.index.json").read_text())
    ref_keys = set(ref_index["weight_map"].keys())

    # Group source tensors by source shard so each source shard is read exactly once.
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard_file in src_index["weight_map"].items():
        shard_to_keys.setdefault(shard_file, []).append(key)

    written_files: list[tuple[str, list[str]]] = []
    cur_shard: dict[str, np.ndarray] = {}
    cur_bytes = 0
    total_bytes = 0
    written_keys: set[str] = set()

    for idx, shard_file in enumerate(sorted(shard_to_keys), start=1):
        raw = (src / shard_file).read_bytes()
        tensors = stnp.load(raw)
        del raw
        for key in sorted(shard_to_keys[shard_file]):
            for out_name, out_arr in _split_and_cast_bf16(key, tensors[key]):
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
        del tensors
        if idx % 10 == 0 or idx == len(shard_to_keys):
            logger.info(
                "Processed %d/%d source shards (%d output tensors so far)", idx, len(shard_to_keys), len(written_keys)
            )

    if cur_shard:
        _flush_shard(dst, cur_shard, len(written_files) + 1, written_files)
        cur_shard.clear()
        gc.collect()

    if written_keys != ref_keys:
        missing = sorted(ref_keys - written_keys)[:10]
        extra = sorted(written_keys - ref_keys)[:10]
        raise ValueError(f"Output key set mismatch vs reference! missing={missing}, extra={extra}")

    num_shards = len(written_files)
    weight_map = {k: shard_name for shard_name, keys in written_files for k in keys}

    index_payload = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index_payload, indent=2, sort_keys=True) + "\n")

    # Copy exact schema-v2 config/generation/tokenizer files from original n10000-v1/hf.
    copied_meta = []
    for fname in METADATA_FILES:
        src_meta = ref / fname
        if src_meta.exists():
            (dst / fname).write_bytes(src_meta.read_bytes())
            copied_meta.append(fname)

    # Sanity-check the copied config.json & generation_config.json.
    cfg = json.loads((dst / "config.json").read_text())
    gen = json.loads((dst / "generation_config.json").read_text())
    if cfg.get("grugmoe_artifact_schema_version") != 2:
        raise ValueError(f"Expected schema version 2, got {cfg.get('grugmoe_artifact_schema_version')}")
    if cfg.get("begin_suppress_tokens") is not None:
        raise ValueError(f"Unexpected begin_suppress_tokens={cfg.get('begin_suppress_tokens')}")
    if gen.get("eos_token_id") != [128001, 128009]:
        raise ValueError(f"Unexpected eos_token_id={gen.get('eos_token_id')}")

    summary = {
        "src": src_url,
        "ref": ref_url,
        "dst": dst_url,
        "num_shards": num_shards,
        "num_tensors": len(written_keys),
        "total_bytes": total_bytes,
        "copied_meta": copied_meta,
    }
    (dst / "reexport-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _run_local_dry_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, ref, dst = root / "src", root / "ref", root / "dst"
        src.mkdir()
        ref.mkdir()
        # Synthetic 2-expert stacked F32 source
        stacked = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        dense = np.ones((4, 4), dtype=np.float32) * 0.5
        (src / "model-00001-of-00001.safetensors").write_bytes(
            stnp.save({"model.layers.0.mlp.experts.gate_proj.weight": stacked, "model.embed_tokens.weight": dense})
        )
        (src / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.layers.0.mlp.experts.gate_proj.weight": "model-00001-of-00001.safetensors",
                        "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                    }
                }
            )
        )
        # Reference schema-v2 index & configs
        (ref / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.layers.0.mlp.experts.0.gate_proj.weight": "model-00001-of-00001.safetensors",
                        "model.layers.0.mlp.experts.1.gate_proj.weight": "model-00001-of-00001.safetensors",
                        "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                    }
                }
            )
        )
        (ref / "config.json").write_text(
            json.dumps({"grugmoe_artifact_schema_version": 2, "global_every": 4, "sconv": False})
        )
        (ref / "generation_config.json").write_text(json.dumps({"eos_token_id": [128001, 128009]}))
        summary = convert_v1_f32_to_v2_bf16(str(src), str(ref), str(dst), max_shard_bytes=64)
        assert summary["num_tensors"] == 3
        assert summary["total_bytes"] == (2 * 3 * 4 + 4 * 4) * 2
        print("LOCAL DRY-RUN OK:", json.dumps(summary))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=SRC_V9)
    parser.add_argument("--ref", default=REF_ORIG)
    parser.add_argument("--dst", default=DST_V9_SCHEMA2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _run_local_dry_run()
        return
    configure_coreweave_s3()
    summary = convert_v1_f32_to_v2_bf16(args.src, args.ref, args.dst)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
