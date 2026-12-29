# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build rank-9 exit-token-orthogonalized F1 v3 and Arm H3 hooks (zero retrain).

Projects L45 and L46 W_dec columns orthogonal to gamma * lm_head[{<|end_think|>, <|eot_id|>,
<|end_of_text|>, ' Answer', ' answer', 'answer', ' ANSW', 'Final', 'Answer'}] so direct
exit-token suppression and EOS boost are identically 0.0000 while keeping >99.3% of ||W_dec||^2.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

HF_DIR = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
HOOK_F1_V3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armF1-v3-L45-L46-urms.npz"
HOOK_H3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-armC-f2v2-L45-L46-urms.npz"
OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/hooks_sweep_exit_orth"

EXIT_TOKEN_IDS = [
    128003,  # <|end_think|>
    128009,  # <|eot_id|>
    128001,  # <|end_of_text|>
    22559,   # ' Answer'
    4320,    # ' answer'
    9399,    # 'answer'
    97804,   # ' ANSW'
    19918,   # 'Final'
    16533,   # 'Answer'
]


def _dl(uri: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    fs, pth = fs_factory.url_to_fs(uri)
    fs.get_file(pth, str(dest))
    return dest


def _read_safetensors_f32(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for n in names:
            meta = header[n]
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dtype_str == "BF16":
                u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape)
            elif dtype_str == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
            else:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            out[n] = arr
    return out


def _orth_w_dec(w_dec: np.ndarray, q_exit: np.ndarray, tag: str) -> np.ndarray:
    # w_dec: [D, K], q_exit: [D, M] orthonormal
    proj = q_exit @ (q_exit.T @ w_dec)
    w_clean = (w_dec - proj).astype(np.float32)
    orig_n = np.linalg.norm(w_dec, axis=0)
    new_n = np.linalg.norm(w_clean, axis=0)
    ret = new_n / (orig_n + 1e-8)
    print(f"  {tag}: norm retention min={ret.min():.5f} mean={ret.mean():.5f} max={ret.max():.5f}", flush=True)
    return w_clean


def _prune_layer(arrs: dict[str, Any], L: int, drop_slots: set[int]) -> None:
    pfx = f"f1_L{L}_"
    k = arrs[pfx + "alpha"].shape[0]
    keep = np.array([i for i in range(k) if i not in drop_slots], dtype=np.int64)
    arrs[pfx + "w_enc"] = arrs[pfx + "w_enc"][keep]
    arrs[pfx + "b_enc"] = arrs[pfx + "b_enc"][keep]
    arrs[pfx + "w_dec"] = arrs[pfx + "w_dec"][:, keep]
    arrs[pfx + "thresh"] = arrs[pfx + "thresh"][keep]
    arrs[pfx + "alpha"] = arrs[pfx + "alpha"][keep]


def _transform_and_save(
    src_npz: Path,
    name: str,
    q_exit: np.ndarray,
    tmp: Path,
    drop_L45: set[int] | None = None,
    drop_L46: set[int] | None = None,
    alpha_override: dict[int, float] | None = None,
) -> None:
    with np.load(src_npz, allow_pickle=False) as d:
        spec = json.loads(str(d["spec_json"].item()))
        arrs = {k: d[k].copy() for k in d.files if k != "spec_json"}
    spec["name"] = name
    for L in (45, 46):
        k_w = f"f1_L{L}_w_dec"
        if k_w in arrs:
            arrs[k_w] = _orth_w_dec(arrs[k_w].astype(np.float32), q_exit, f"{name}:L{L}")
    if drop_L45:
        _prune_layer(arrs, 45, drop_L45)
    if drop_L46:
        _prune_layer(arrs, 46, drop_L46)
    if alpha_override:
        for L, aval in alpha_override.items():
            k_a = f"f1_L{L}_alpha"
            if k_a in arrs:
                arrs[k_a] = np.full_like(arrs[k_a], aval, dtype=np.float32)
    arrs["spec_json"] = np.array(json.dumps(spec))
    lp = tmp / f"{name}.npz"
    np.savez(lp, **arrs)
    ofs, opfx = fs_factory.url_to_fs(OUT_PREFIX)
    ofs.put_file(str(lp), f"{opfx}/{name}.npz")
    print(f"Published {OUT_PREFIX}/{name}.npz ({lp.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    tmp = Path("/tmp/build_exit_orth")
    tmp.mkdir(parents=True, exist_ok=True)
    idx_path = _dl(f"{HF_DIR}/model.safetensors.index.json", tmp / "index.json")
    wm = json.loads(idx_path.read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k in ("lm_head.weight", "model.norm.weight"):
        by_shard.setdefault(wm[k], []).append(k)
    tensors: dict[str, np.ndarray] = {}
    for shard, names in by_shard.items():
        lp = _dl(f"{HF_DIR}/{shard}", tmp / shard)
        tensors.update(_read_safetensors_f32(lp, names))
    e_exit = tensors["lm_head.weight"][EXIT_TOKEN_IDS] * tensors["model.norm.weight"][None, :]  # [9, 6144]
    q_exit, _ = np.linalg.qr(e_exit.T)  # [6144, 9]
    print(f"Built orthonormal exit subspace Q_exit shape={q_exit.shape}", flush=True)

    f1v3_p = _dl(HOOK_F1_V3, tmp / "f1v3.npz")
    h3_p = _dl(HOOK_H3, tmp / "h3.npz")

    _transform_and_save(f1v3_p, "f1v3-orth-exit", q_exit, tmp)
    _transform_and_save(f1v3_p, "f1v3-orth-prune45s4", q_exit, tmp, drop_L45={4})
    _transform_and_save(f1v3_p, "f1v3-orth-prune4", q_exit, tmp, drop_L45={4}, drop_L46={0, 2, 6})
    _transform_and_save(h3_p, "h3-orth-exit", q_exit, tmp)
    _transform_and_save(h3_p, "h3-orth-prune4", q_exit, tmp, drop_L45={4}, drop_L46={0, 2, 6})
    _transform_and_save(h3_p, "h3-orth-a6", q_exit, tmp, alpha_override={45: 6.0, 46: 6.0})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
