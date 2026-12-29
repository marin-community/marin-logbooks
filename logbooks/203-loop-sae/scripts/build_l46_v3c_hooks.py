# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build 4 latched-gate F1 v3 (5L + L46 unit_rms) hooks with zero early-layer gate attenuation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

SAE_V2 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_jrelu_v2"
SAE_L46 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_l46_recipes"
F2V2_BUNDLE = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes/f2_v2_probes_bundle.npz"
OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/hooks_sweep_l46_v3c"


def _dl(uri: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    fs, pth = fs_factory.url_to_fs(uri)
    fs.get_file(pth, str(dest))
    return dest


def _load_probe(bd: Any, L: int, th_key: str = "p995") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = bd[f"L{L}_w"].astype(np.float32).reshape(1, -1)
    b = np.asarray([float(bd[f"L{L}_b_raw"].item()) - float(bd[f"L{L}_th_{th_key}"].item())], dtype=np.float32)
    return w, b, np.asarray([2.0], dtype=np.float32)


def _add_latched_slice(payload: dict[str, Any], L: int, slice_path: Path, k_use: int, alpha: float, tmode: str) -> None:
    with np.load(slice_path, allow_pickle=False) as d:
        k = min(k_use, d["w_enc"].shape[0])
        pfx = f"f1_L{L}_"
        payload[pfx + "w_enc"] = d["w_enc"][:k].astype(np.float32)
        payload[pfx + "b_enc"] = d["b_enc"][:k].astype(np.float32)
        payload[pfx + "w_dec"] = d["w_dec"][:, :k].astype(np.float32)
        payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
        payload[pfx + "thresh"] = d[f"thresh_{tmode}"][:k].astype(np.float32)
        payload[pfx + "alpha"] = np.full(k, alpha, dtype=np.float32)
        payload[pfx + "use_latched_gate"] = np.int32(1)
        if "input_mode" in d and str(d["input_mode"].item()) == "unit_rms":
            payload[pfx + "unit_rms"] = np.int32(1)


def _save(name: str, payload: dict[str, Any], spec: dict[str, Any], tmp: Path) -> None:
    payload["spec_json"] = np.array(json.dumps(spec))
    lp = tmp / f"{name}.npz"
    np.savez(lp, **payload)
    ofs, opfx = fs_factory.url_to_fs(OUT_PREFIX)
    ofs.put_file(str(lp), f"{opfx}/{name}.npz")
    print(f"Published {OUT_PREFIX}/{name}.npz ({lp.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    tmp = Path("/tmp/loopsae_l46_v3c")
    tmp.mkdir(parents=True, exist_ok=True)
    bd = np.load(_dl(F2V2_BUNDLE, tmp / "f2v2_bundle.npz"), allow_pickle=False)
    p34 = _load_probe(bd, 34, "p995")
    p45 = _load_probe(bd, 45, "p995")

    s = {
        35: _dl(f"{SAE_V2}/L35_jrelu_d16384_l064_rms_mse_top26_slice.npz", tmp / "L35.npz"),
        39: _dl(f"{SAE_V2}/L39_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L39.npz"),
        43: _dl(f"{SAE_V2}/L43_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L43.npz"),
        44: _dl(f"{SAE_V2}/L44_jrelu_d16384_l064_rms_mse_top24_slice.npz", tmp / "L44.npz"),
        45: _dl(f"{SAE_V2}/L45_jrelu_d32768_l064_rms_mse_top32_slice.npz", tmp / "L45_d32k.npz"),
        46: _dl(f"{SAE_L46}/L46_recipe_b_unit_rms_d16k_top24_slice.npz", tmp / "L46_b16k.npz"),
    }

    # 1. L45 + L46 latched on pre-clamp L45 output (@p995)
    p: dict[str, Any] = {"f1_latch_w": p45[0], "f1_latch_b": p45[1], "f1_latch_sharpness": p45[2]}
    _add_latched_slice(p, 45, s[45], 16, 8.0, "p99")
    _add_latched_slice(p, 46, s[46], 12, 8.0, "p99")
    _save(
        "f1v3-L45-L46-latch45-a88",
        p,
        {
            "name": "f1v3-L45-L46-latch45-a88",
            "f1_layers": [45, 46],
            "f1_latch_layer": 45,
            "f1_latch_on_input": False,
            "f2_layers": [],
            "static_layers": [],
        },
        tmp,
    )

    # 2-4. Full 5L + L46 (6 layers!) latched on 100% unedited L34 output (L35 input, @p995)
    for tag, a_early, a45, a46 in [
        ("f1v3-6L-latch34-a688", 6.0, 8.0, 8.0),
        ("f1v3-6L-latch34-a388", 3.0, 8.0, 8.0),
        ("f1v3-6L-latch34-a366", 3.0, 6.0, 6.0),
    ]:
        p = {"f1_latch_w": p34[0], "f1_latch_b": p34[1], "f1_latch_sharpness": p34[2]}
        for L, k in [(35, 8), (39, 8), (43, 10), (44, 10)]:
            _add_latched_slice(p, L, s[L], k, a_early, "p999")
        _add_latched_slice(p, 45, s[45], 16, a45, "p99")
        _add_latched_slice(p, 46, s[46], 12, a46, "p99")
        _save(
            tag,
            p,
            {
                "name": tag,
                "f1_layers": [35, 39, 43, 44, 45, 46],
                "f1_latch_layer": 35,
                "f1_latch_on_input": True,
                "f2_layers": [],
                "static_layers": [],
            },
            tmp,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
