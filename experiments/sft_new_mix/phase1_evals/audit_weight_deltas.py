# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""(A1) Audit unchanged weight share and update norms: base vs orig n10000 vs v9."""

import argparse
import gc
import json
import logging
import re
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import ml_dtypes
import numpy as np
import safetensors.numpy as stnp
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

BASE_URI = "s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1/base"
ORIG_URI = "s3://marin-rno2a/marin/experiments/sftscale134/exports/n10000-v1/hf"
V9_URI = "s3://marin-rno2a/marin/checkpoints/snowball/phase1-n10000-repro/2026.12.16.5/hf/step-49"

EXPERT_BANK_RE = re.compile(r"^(.*\.mlp\.experts)\.(gate_proj|up_proj|down_proj)\.weight$")
BIN_EDGES = np.array([0.0, 2**-9, 2**-8, 2**-7, 2**-6, 2**-5, 2**-4, 2**-3, np.inf], dtype=np.float32)
BIN_LABELS = (
    "[0, 2^-9)",
    "[2^-9, 2^-8)",
    "[2^-8, 2^-7=0.00781)",
    "[2^-7=0.00781, 2^-6=0.01563)",
    "[2^-6=0.01563, 2^-5=0.03125)",
    "[2^-5=0.03125, 2^-4=0.0625)",
    "[2^-4=0.0625, 2^-3=0.125)",
    "[2^-3=0.125, inf)",
)


def _tensor_group(name: str) -> str:
    if ".mlp.experts." in name:
        return "expert_mlp (Adam)"
    if ".mlp.shared_expert" in name:
        return "shared_expert (MuonH)"
    if ".self_attn.attn_gate" in name or name.endswith(".attn_gate"):
        return "attn_gate (Adam)"
    if ".self_attn." in name:
        return "attn (MuonH)"
    if "gated_norm" in name:
        return "gated_norm (MuonH)"
    if "router.bias" in name or "router_bias" in name:
        return "router_bias (frozen)"
    if "router" in name:
        return "router (Adam)"
    if "embed_tokens" in name:
        return "token_embed (Adam+sp)"
    if "lm_head" in name:
        return "output_proj (AdamH+sp)"
    if "norm" in name:
        return "rms_norm (MuonH/Adam)"
    return "other"


def _load_safetensors_any_dtype(raw: bytes) -> dict[str, np.ndarray]:
    """Load both F32 and BF16 safetensors blobs without torch."""
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hlen])
    data = memoryview(raw)[8 + hlen :]
    out: dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dt = meta["dtype"]
        if dt == "BF16":
            arr = np.frombuffer(data[start:end], dtype=ml_dtypes.bfloat16).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(data[start:end], dtype=np.float32).reshape(shape)
        elif dt == "F16":
            arr = np.frombuffer(data[start:end], dtype=np.float16).reshape(shape)
        else:
            raise ValueError(f"Unsupported dtype {dt} for {k}")
        out[k] = arr
    return out


class _CheckpointReader:
    def __init__(self, uri: str, max_cached_shards: int = 2) -> None:
        self.root = StoragePath(uri)
        idx = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.max_cached = max_cached_shards
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def _get_shard(self, shard_name: str) -> dict[str, np.ndarray]:
        if shard_name in self._cache:
            self._cache.move_to_end(shard_name)
            return self._cache[shard_name]
        raw = (self.root / shard_name).read_bytes()
        tensors = _load_safetensors_any_dtype(raw)
        del raw
        self._cache[shard_name] = tensors
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)
            gc.collect()
        return tensors

    def get_tensor(self, name: str) -> np.ndarray:
        if name in self.weight_map:
            return self._get_shard(self.weight_map[name])[name]
        # Schema v1 uses .shared_expert.; schema v2 uses .shared_experts.0.
        if ".shared_expert." in name:
            alt = name.replace(".shared_expert.", ".shared_experts.0.")
            if alt in self.weight_map:
                return self._get_shard(self.weight_map[alt])[alt]
        # Handle schema v1 stacked key requested from a schema v2 split checkpoint.
        match = EXPERT_BANK_RE.fullmatch(name)
        if match is not None:
            prefix, proj = match.group(1), match.group(2)
            # Determine num_experts from keys
            first_key = f"{prefix}.0.{proj}.weight"
            if first_key in self.weight_map:
                slices = []
                i = 0
                while True:
                    k = f"{prefix}.{i}.{proj}.weight"
                    if k not in self.weight_map:
                        break
                    slices.append(self._get_shard(self.weight_map[k])[k])
                    i += 1
                return np.stack(slices, axis=0)
        raise KeyError(f"Tensor {name} not found in {self.root}")


def _empty_accum() -> dict:
    return {
        "n": 0,
        "unchanged_bf16": 0,
        "unchanged_f32": 0,
        "sq_diff": 0.0,
        "sq_base": 0.0,
    }


def _finalize(acc: dict) -> dict:
    n = acc["n"]
    if n == 0:
        return {"n": 0}
    l2_diff = float(np.sqrt(acc["sq_diff"]))
    l2_base = float(np.sqrt(acc["sq_base"]))
    return {
        "n": n,
        "unchanged_bf16_frac": acc["unchanged_bf16"] / n,
        "unchanged_f32_frac": acc["unchanged_f32"] / n,
        "update_l2": l2_diff,
        "base_l2": l2_base,
        "rel_update_l2": l2_diff / l2_base if l2_base > 0 else 0.0,
        "rms_update": float(np.sqrt(acc["sq_diff"] / n)),
    }


def _empty_proj() -> dict:
    return {"dot_orig_v9": 0.0, "sq_orig": 0.0, "sq_v9": 0.0}


def _finalize_proj(p: dict) -> dict:
    sq_o, sq_v, dot = p["sq_orig"], p["sq_v9"], p["dot_orig_v9"]
    norm_o, norm_v = float(np.sqrt(sq_o)), float(np.sqrt(sq_v))
    return {
        "proj_orig_on_v9": dot / sq_v if sq_v > 0 else 0.0,
        "cosine_sim": dot / (norm_o * norm_v) if (norm_o > 0 and norm_v > 0) else 0.0,
        "norm_ratio_orig_over_v9": norm_o / norm_v if norm_v > 0 else 0.0,
    }


def run_audit(base_uri: str, orig_uri: str, v9_uri: str) -> dict:
    base_r = _CheckpointReader(base_uri, max_cached_shards=2)
    orig_r = _CheckpointReader(orig_uri, max_cached_shards=2)
    v9_r = _CheckpointReader(v9_uri, max_cached_shards=1)

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in v9_r.weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    stats = {
        "orig_vs_base": {
            "total": _empty_accum(),
            "by_group": {},
            "by_abs_bin": {lb: _empty_accum() for lb in BIN_LABELS},
        },
        "v9_vs_base": {"total": _empty_accum(), "by_group": {}, "by_abs_bin": {lb: _empty_accum() for lb in BIN_LABELS}},
    }
    proj = {"total": _empty_proj(), "by_group": {}, "by_abs_bin": {lb: _empty_proj() for lb in BIN_LABELS}}

    for s_idx, sh in enumerate(sorted(shard_to_keys), start=1):
        for key in sorted(shard_to_keys[sh]):
            grp = _tensor_group(key)
            for tag in stats:
                stats[tag]["by_group"].setdefault(grp, _empty_accum())
            proj["by_group"].setdefault(grp, _empty_proj())
            v9_arr = v9_r.get_tensor(key)
            base_arr = base_r.get_tensor(key)
            orig_arr = orig_r.get_tensor(key)
            assert base_arr.shape == v9_arr.shape == orig_arr.shape, f"Shape mismatch on {key}"

            # Process in 16M-element chunks so peak RAM stays well under 16 GB even on 838M-element expert banks.
            base_flat = base_arr.ravel()
            orig_flat = orig_arr.ravel()
            v9_flat = v9_arr.ravel()
            chunk = 16_777_216
            for start in range(0, base_flat.size, chunk):
                end = min(start + chunk, base_flat.size)
                b_raw = base_flat[start:end]
                o_raw = orig_flat[start:end]
                v_raw = v9_flat[start:end]

                b_f32 = b_raw.astype(np.float32)
                o_f32 = o_raw.astype(np.float32)
                v_f32 = v_raw.astype(np.float32)
                b_u16 = b_raw.astype(ml_dtypes.bfloat16).view(np.uint16)
                o_u16 = o_raw.astype(ml_dtypes.bfloat16).view(np.uint16)
                v_u16 = v_raw.astype(ml_dtypes.bfloat16).view(np.uint16)

                d_o = (o_f32 - b_f32).astype(np.float64)
                d_v = (v_f32 - b_f32).astype(np.float64)
                b_sq = b_f32.astype(np.float64) ** 2
                o_sq = d_o**2
                v_sq = d_v**2
                n_c = int(b_f32.size)

                eq_o_b16 = b_u16 == o_u16
                eq_v_b16 = b_u16 == v_u16
                eq_o_f32 = b_f32 == o_f32
                eq_v_f32 = b_f32 == v_f32

                o_dot_v = float(np.dot(d_o, d_v))
                o_sum_sq = float(np.sum(o_sq))
                v_sum_sq = float(np.sum(v_sq))
                b_sum_sq = float(np.sum(b_sq))

                for acc in (stats["orig_vs_base"]["total"], stats["orig_vs_base"]["by_group"][grp]):
                    acc["n"] += n_c
                    acc["unchanged_bf16"] += int(np.count_nonzero(eq_o_b16))
                    acc["unchanged_f32"] += int(np.count_nonzero(eq_o_f32))
                    acc["sq_diff"] += o_sum_sq
                    acc["sq_base"] += b_sum_sq
                for acc in (stats["v9_vs_base"]["total"], stats["v9_vs_base"]["by_group"][grp]):
                    acc["n"] += n_c
                    acc["unchanged_bf16"] += int(np.count_nonzero(eq_v_b16))
                    acc["unchanged_f32"] += int(np.count_nonzero(eq_v_f32))
                    acc["sq_diff"] += v_sum_sq
                    acc["sq_base"] += b_sum_sq
                for p_acc in (proj["total"], proj["by_group"][grp]):
                    p_acc["dot_orig_v9"] += o_dot_v
                    p_acc["sq_orig"] += o_sum_sq
                    p_acc["sq_v9"] += v_sum_sq

                bin_ids = np.searchsorted(BIN_EDGES[1:], np.abs(b_f32), side="right")
                for bi, lb in enumerate(BIN_LABELS):
                    mask = bin_ids == bi
                    cnt = int(np.count_nonzero(mask))
                    if cnt == 0:
                        continue
                    acc_o = stats["orig_vs_base"]["by_abs_bin"][lb]
                    acc_v = stats["v9_vs_base"]["by_abs_bin"][lb]
                    pb = proj["by_abs_bin"][lb]
                    bm_sq = float(np.sum(b_sq[mask]))
                    om_sq = float(np.sum(o_sq[mask]))
                    vm_sq = float(np.sum(v_sq[mask]))
                    acc_o["n"] += cnt
                    acc_o["unchanged_bf16"] += int(np.count_nonzero(eq_o_b16[mask]))
                    acc_o["unchanged_f32"] += int(np.count_nonzero(eq_o_f32[mask]))
                    acc_o["sq_diff"] += om_sq
                    acc_o["sq_base"] += bm_sq
                    acc_v["n"] += cnt
                    acc_v["unchanged_bf16"] += int(np.count_nonzero(eq_v_b16[mask]))
                    acc_v["unchanged_f32"] += int(np.count_nonzero(eq_v_f32[mask]))
                    acc_v["sq_diff"] += vm_sq
                    acc_v["sq_base"] += bm_sq
                    pb["dot_orig_v9"] += float(np.dot(d_o[mask], d_v[mask]))
                    pb["sq_orig"] += om_sq
                    pb["sq_v9"] += vm_sq
        if s_idx % 10 == 0 or s_idx == len(shard_to_keys):
            logger.info("Audited %d/%d v9 shards", s_idx, len(shard_to_keys))

    out: dict = {}
    for tag, st in stats.items():
        out[tag] = {
            "total": _finalize(st["total"]),
            "by_group": {g: _finalize(a) for g, a in sorted(st["by_group"].items())},
            "by_abs_bin": {lb: _finalize(st["by_abs_bin"][lb]) for lb in BIN_LABELS},
        }
    out["projection_orig_on_v9"] = {
        "total": _finalize_proj(proj["total"]),
        "by_group": {g: _finalize_proj(a) for g, a in sorted(proj["by_group"].items())},
        "by_abs_bin": {lb: _finalize_proj(proj["by_abs_bin"][lb]) for lb in BIN_LABELS},
    }
    return out


def _run_dry_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        b_dir, o_dir, v_dir = root / "base", root / "orig", root / "v9"
        for d in (b_dir, o_dir, v_dir):
            d.mkdir()
        base_ex = np.array([[[0.02, 0.005], [0.04, 0.01]], [[0.02, 0.005], [0.04, 0.01]]], dtype=ml_dtypes.bfloat16)
        orig_ex = base_ex.copy()
        v9_ex = base_ex.astype(np.float32) + 5e-5
        (b_dir / "s1.safetensors").write_bytes(stnp.save({"model.layers.0.mlp.experts.gate_proj.weight": base_ex}))
        (b_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.layers.0.mlp.experts.gate_proj.weight": "s1.safetensors"}})
        )
        (o_dir / "s1.safetensors").write_bytes(
            stnp.save(
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": orig_ex[0],
                    "model.layers.0.mlp.experts.1.gate_proj.weight": orig_ex[1],
                }
            )
        )
        (o_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.layers.0.mlp.experts.0.gate_proj.weight": "s1.safetensors",
                        "model.layers.0.mlp.experts.1.gate_proj.weight": "s1.safetensors",
                    }
                }
            )
        )
        (v_dir / "s1.safetensors").write_bytes(stnp.save({"model.layers.0.mlp.experts.gate_proj.weight": v9_ex}))
        (v_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.layers.0.mlp.experts.gate_proj.weight": "s1.safetensors"}})
        )
        res = run_audit(str(b_dir), str(o_dir), str(v_dir))
        assert res["orig_vs_base"]["total"]["unchanged_bf16_frac"] == 1.0
        assert res["v9_vs_base"]["total"]["unchanged_f32_frac"] == 0.0
        print("LOCAL DRY-RUN OK:", json.dumps(res["v9_vs_base"]["total"]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _run_dry_run()
        return
    configure_coreweave_s3()
    res = run_audit(BASE_URI, ORIG_URI, V9_URI)
    print("WEIGHT_DELTA_AUDIT:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
