# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build 5 targeted F1 v3 (5L + L46 unit_rms) hooks fixing early-layer gate attenuation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

SAE_V2 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_jrelu_v2"
SAE_L46 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_l46_recipes"
F2V2_BUNDLE = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes/f2_v2_probes_bundle.npz"
H2_HOOK = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH2-armC-f2v2-jrelu.npz"
OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/hooks_sweep_l46_v3b"


def _dl(uri: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    fs, pth = fs_factory.url_to_fs(uri)
    fs.get_file(pth, str(dest))
    return dest


def _load_probes(tmp: Path, th_key: str) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    bd = np.load(_dl(F2V2_BUNDLE, tmp / "f2v2_bundle.npz"), allow_pickle=False)
    probes = {}
    for L in (34, 38, 42, 43, 44, 45):
        w = bd[f"L{L}_w"].astype(np.float32).reshape(1, -1)
        b_eff = np.asarray([float(bd[f"L{L}_b_raw"].item()) - float(bd[f"L{L}_th_{th_key}"].item())], dtype=np.float32)
        probes[L] = (w, b_eff, np.asarray([2.0], dtype=np.float32))
    return probes


def _add_slice(
    payload: dict[str, Any],
    L: int,
    slice_path: Path,
    k_use: int,
    alpha: float,
    tmode: str,
    probe: tuple[np.ndarray, np.ndarray, np.ndarray],
    gate_on_input: bool = False,
) -> None:
    with np.load(slice_path, allow_pickle=False) as d:
        k = min(k_use, d["w_enc"].shape[0])
        pfx = f"f1_L{L}_"
        payload[pfx + "w_enc"] = d["w_enc"][:k].astype(np.float32)
        payload[pfx + "b_enc"] = d["b_enc"][:k].astype(np.float32)
        payload[pfx + "w_dec"] = d["w_dec"][:, :k].astype(np.float32)
        payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
        payload[pfx + "thresh"] = d[f"thresh_{tmode}"][:k].astype(np.float32)
        payload[pfx + "alpha"] = np.full(k, alpha, dtype=np.float32)
        if "input_mode" in d and str(d["input_mode"].item()) == "unit_rms":
            payload[pfx + "unit_rms"] = np.int32(1)
        payload[pfx + "gate_w"] = probe[0]
        payload[pfx + "gate_b"] = probe[1]
        payload[pfx + "gate_sharpness"] = probe[2]
        payload[pfx + "gate_on_input"] = np.int32(1 if gate_on_input else 0)


def _save(name: str, payload: dict[str, Any], spec: dict[str, Any], tmp: Path) -> None:
    payload["spec_json"] = np.array(json.dumps(spec))
    lp = tmp / f"{name}.npz"
    np.savez(lp, **payload)
    ofs, opfx = fs_factory.url_to_fs(OUT_PREFIX)
    ofs.put_file(str(lp), f"{opfx}/{name}.npz")
    print(f"Published {OUT_PREFIX}/{name}.npz ({lp.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    tmp = Path("/tmp/loopsae_l46_v3b")
    tmp.mkdir(parents=True, exist_ok=True)
    p995 = _load_probes(tmp, "p995")
    p990 = _load_probes(tmp, "p990")

    s = {
        35: _dl(f"{SAE_V2}/L35_jrelu_d16384_l064_rms_mse_top26_slice.npz", tmp / "L35.npz"),
        39: _dl(f"{SAE_V2}/L39_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L39.npz"),
        43: _dl(f"{SAE_V2}/L43_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L43.npz"),
        44: _dl(f"{SAE_V2}/L44_jrelu_d16384_l064_rms_mse_top24_slice.npz", tmp / "L44.npz"),
        45: _dl(f"{SAE_V2}/L45_jrelu_d32768_l064_rms_mse_top32_slice.npz", tmp / "L45_d32k.npz"),
        46: _dl(f"{SAE_L46}/L46_recipe_b_unit_rms_d16k_top24_slice.npz", tmp / "L46_b16k.npz"),
    }

    # 1. L45 d32k a=8 (@p995) + L46 unit_rms d16k a=8 (@p990 on L46 input)
    p: dict[str, Any] = {}
    _add_slice(p, 45, s[45], 16, 8.0, "p99", p995[45], gate_on_input=False)
    _add_slice(p, 46, s[46], 12, 8.0, "p99", p990[45], gate_on_input=True)
    _save("f1v3-L45-L46-p990g", p, {"name": "f1v3-L45-L46-p990g", "f1_layers": [45, 46], "f2_layers": [], "static_layers": []}, tmp)

    # 2. 5L (light L35..44 a=3.0 @p995, L45 d32k a=8.0 @p990) + L46 unit_rms d16k a=8.0 (@p990)
    p = {}
    for L, k, prb, gin in [(35, 8, p995[34], True), (39, 8, p995[38], True), (43, 10, p995[43], False), (44, 10, p995[44], False)]:
        _add_slice(p, L, s[L], k, 3.0, "p999", prb, gate_on_input=gin)
    _add_slice(p, 45, s[45], 16, 8.0, "p99", p990[45], gate_on_input=False)
    _add_slice(p, 46, s[46], 12, 8.0, "p99", p990[45], gate_on_input=True)
    _save("f1v3-5L-light-L46-a8-p990g", p, {"name": "f1v3-5L-light-L46-a8-p990g", "f1_layers": [35, 39, 43, 44, 45, 46], "f2_layers": [], "static_layers": []}, tmp)

    # 3. 5L (L35..44 a=3.0 @p995, L45 d32k a=8.0 @p995) + L46 unit_rms d16k a=8.0 (@p995)
    p = {}
    for L, k, prb, gin in [(35, 8, p995[34], True), (39, 8, p995[38], True), (43, 10, p995[43], False), (44, 10, p995[44], False)]:
        _add_slice(p, L, s[L], k, 3.0, "p999", prb, gate_on_input=gin)
    _add_slice(p, 45, s[45], 16, 8.0, "p99", p995[45], gate_on_input=False)
    _add_slice(p, 46, s[46], 12, 8.0, "p99", p995[45], gate_on_input=True)
    _save("f1v3-5L-light-L46-a8-p995g", p, {"name": "f1v3-5L-light-L46-a8-p995g", "f1_layers": [35, 39, 43, 44, 45, 46], "f2_layers": [], "static_layers": []}, tmp)

    # 4. 5L (L35..44 a=6.0 @p995, L45 d32k a=8.0 @p990) + L46 unit_rms d16k a=8.0 (@p990)
    p = {}
    for L, k, prb, gin in [(35, 8, p995[34], True), (39, 8, p995[38], True), (43, 10, p995[43], False), (44, 10, p995[44], False)]:
        _add_slice(p, L, s[L], k, 6.0, "p999", prb, gate_on_input=gin)
    _add_slice(p, 45, s[45], 16, 8.0, "p99", p990[45], gate_on_input=False)
    _add_slice(p, 46, s[46], 12, 8.0, "p99", p990[45], gate_on_input=True)
    _save("f1v3-5L-full-L46-a8-p990g", p, {"name": "f1v3-5L-full-L46-a8-p990g", "f1_layers": [35, 39, 43, 44, 45, 46], "f2_layers": [], "static_layers": []}, tmp)

    # 5. Arm H2 + L46 unit_rms d16k a=8.0 (@p990 on L46 input)
    with np.load(_dl(H2_HOOK, tmp / "h2.npz"), allow_pickle=False) as h2:
        h2_spec = json.loads(str(h2["spec_json"].item()))
        p = {k: h2[k].copy() for k in h2.files if k != "spec_json"}
    _add_slice(p, 46, s[46], 12, 8.0, "p99", p990[45], gate_on_input=True)
    h2_spec["name"] = "armH2-plus-L46-b16k-a8"
    h2_spec["f1_layers"] = sorted(set(list(h2_spec.get("f1_layers", [])) + [46]))
    _save("armH2-plus-L46-b16k-a8", p, h2_spec, tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
