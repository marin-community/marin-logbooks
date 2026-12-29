# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build Causal Sweep v3 hooks for DIRECTIVE-1145-L46 (Recipes b & d standalone + F1 v3 5L+L46)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

SAE_V2 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_jrelu_v2"
SAE_L46 = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_l46_recipes"
F2V2_BUNDLE = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes/f2_v2_probes_bundle.npz"
H1_HOOK = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH1-armC-f2v2.npz"
OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/hooks_sweep_l46_v3"


def _dl(uri: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    fs, pth = fs_factory.url_to_fs(uri)
    fs.get_file(pth, str(dest))
    return dest


def _load_f2v2_probes(tmp: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return {resid_layer: (w [1, D], b_p995 [1], sharpness [1])} verified against H1."""
    bd = np.load(_dl(F2V2_BUNDLE, tmp / "f2v2_bundle.npz"), allow_pickle=False)
    h1 = np.load(_dl(H1_HOOK, tmp / "h1.npz"), allow_pickle=False)

    probes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for L in (34, 38, 42, 43, 44, 45):
        w = bd[f"L{L}_w"].astype(np.float32).reshape(1, -1)
        b_eff = np.asarray([float(bd[f"L{L}_b_raw"].item()) - float(bd[f"L{L}_th_p995"].item())], dtype=np.float32)
        sharp = np.asarray([2.0], dtype=np.float32)
        probes[L] = (w, b_eff, sharp)

    # Verify exact match with H1's L46 probe (which operates on L45 output residual!)
    diff_b = abs(float(probes[45][1].item()) - float(h1["f2_L46_b"].item()))
    print(f"[build_l46_hooks] Verified F2v2 L45 @p995 vs H1 f2_L46_b: b={probes[45][1].item():.5f} vs {h1['f2_L46_b'].item():.5f} (diff={diff_b:.2e})", flush=True)
    if diff_b > 1e-3:
        # Use exact H1 L46 offset convention if b_raw already includes threshold
        probes[45] = (h1["f2_L46_w"].astype(np.float32), h1["f2_L46_b"].astype(np.float32), h1["f2_L46_sharpness"].astype(np.float32))
        probes[34] = (h1["f2_L35_w"].astype(np.float32), h1["f2_L35_b"].astype(np.float32), h1["f2_L35_sharpness"].astype(np.float32))
        probes[38] = (h1["f2_L39_w"].astype(np.float32), h1["f2_L39_b"].astype(np.float32), h1["f2_L39_sharpness"].astype(np.float32))
        probes[42] = (h1["f2_L43_w"].astype(np.float32), h1["f2_L43_b"].astype(np.float32), h1["f2_L43_sharpness"].astype(np.float32))
        print("[build_l46_hooks] Used exact H1 bias convention for L34/38/42/45", flush=True)
    return probes


def _add_slice(
    payload: dict[str, Any],
    tag: str,
    L: int,
    slice_path: Path,
    k_use: int,
    alpha: float,
    tmode: str,
    probe: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    gate_on_input: bool = False,
) -> None:
    with np.load(slice_path, allow_pickle=False) as d:
        k = min(k_use, d["w_enc"].shape[0])
        pfx = f"{tag}_L{L}_"
        payload[pfx + "w_enc"] = d["w_enc"][:k].astype(np.float32)
        payload[pfx + "b_enc"] = d["b_enc"][:k].astype(np.float32)
        payload[pfx + "w_dec"] = d["w_dec"][:, :k].astype(np.float32)
        payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
        payload[pfx + "thresh"] = d[f"thresh_{tmode}"][:k].astype(np.float32)
        payload[pfx + "alpha"] = np.full(k, alpha, dtype=np.float32)
        if "input_mode" in d and str(d["input_mode"].item()) == "unit_rms":
            payload[pfx + "unit_rms"] = np.int32(1)
        if probe is not None:
            payload[pfx + "gate_w"] = probe[0]
            payload[pfx + "gate_b"] = probe[1]
            payload[pfx + "gate_sharpness"] = probe[2]
            payload[pfx + "gate_on_input"] = np.int32(1 if gate_on_input else 0)


def _add_5l_f2g(payload: dict[str, Any], slices_5l: dict[int, Path], probes: dict[int, Any]) -> list[int]:
    # Exact Causal Sweep v2 winner schedule (matching Arm H2): L35/39/43/44 d16k @p999 a=6, L45 d32k @p99 a=8
    cfg = [
        (35, 8, 6.0, "p999", probes[34], True),
        (39, 8, 6.0, "p999", probes[38], True),
        (43, 10, 6.0, "p999", probes[43], False),
        (44, 10, 6.0, "p999", probes[44], False),
        (45, 16, 8.0, "p99", probes[45], False),
    ]
    for L, k, a, tm, prb, g_in in cfg:
        _add_slice(payload, "f1", L, slices_5l[L], k, a, tm, prb, gate_on_input=g_in)
    return [35, 39, 43, 44, 45]


def _save_hook(name: str, payload: dict[str, Any], spec: dict[str, Any], tmp: Path, out_prefix: str) -> None:
    payload["spec_json"] = np.array(json.dumps(spec))
    lp = tmp / f"{name}.npz"
    np.savez(lp, **payload)
    ofs, opfx = fs_factory.url_to_fs(out_prefix.rstrip("/"))
    ofs.put_file(str(lp), f"{opfx}/{name}.npz")
    print(f"Published {out_prefix.rstrip('/')}/{name}.npz ({lp.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    tmp = Path("/tmp/loopsae_l46_hooks_v3")
    tmp.mkdir(parents=True, exist_ok=True)
    probes = _load_f2v2_probes(tmp)

    s5 = {
        35: _dl(f"{SAE_V2}/L35_jrelu_d16384_l064_rms_mse_top26_slice.npz", tmp / "L35.npz"),
        39: _dl(f"{SAE_V2}/L39_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L39.npz"),
        43: _dl(f"{SAE_V2}/L43_jrelu_d16384_l064_rms_mse_top25_slice.npz", tmp / "L43.npz"),
        44: _dl(f"{SAE_V2}/L44_jrelu_d16384_l064_rms_mse_top24_slice.npz", tmp / "L44.npz"),
        45: _dl(f"{SAE_V2}/L45_jrelu_d32768_l064_rms_mse_top32_slice.npz", tmp / "L45_d32k.npz"),
    }
    sl46 = {
        "b16k": _dl(f"{SAE_L46}/L46_recipe_b_unit_rms_d16k_top24_slice.npz", tmp / "L46_b16k.npz"),
        "b32k": _dl(f"{SAE_L46}/L46_recipe_b_unit_rms_d32k_top20_slice.npz", tmp / "L46_b32k.npz"),
        "d_attn_rms": _dl(f"{SAE_L46}/L46_recipe_d_attn_out_rms_d16k_top32_slice.npz", tmp / "L46_d_attn_rms.npz"),
        "d_attn_urms": _dl(f"{SAE_L46}/L46_recipe_d_attn_out_unit_rms_d16k_top32_slice.npz", tmp / "L46_d_attn_urms.npz"),
        "d_kvg0_urms": _dl(f"{SAE_L46}/L46_recipe_d_kvg0_h00_03_unit_rms_d4k_top2_slice.npz", tmp / "L46_d_kvg0_urms.npz"),
    }

    # 1. Standalone L46 Recipe (b) unit_rms d=16k & d=32k (F2v2 @p995 gated on L46 input = L45 output)
    for key in ("b16k", "b32k"):
        p: dict[str, Any] = {}
        _add_slice(p, "f1", 46, sl46[key], 12, 1.0, "p99", probes[45], gate_on_input=True)
        _save_hook(
            f"l46-{key}-f2g",
            p,
            {"name": f"l46-{key}-f2g", "f1_layers": [46], "f2_layers": [], "static_layers": []},
            tmp,
            OUT_PREFIX,
        )

    # 2. Standalone L46 Recipe (d) attn_out (rms & unit_rms) and kvg0 (unit_rms)
    for key in ("d_attn_rms", "d_attn_urms"):
        p = {}
        _add_slice(p, "f1_attn", 46, sl46[key], 16, 1.0, "p99", probes[45], gate_on_input=True)
        _save_hook(
            f"l46-{key}-f2g",
            p,
            {"name": f"l46-{key}-f2g", "f1_layers": [], "f1_attn_layers": [46], "f2_layers": [], "static_layers": []},
            tmp,
            OUT_PREFIX,
        )

    p = {}
    _add_slice(p, "f1_kvg0", 46, sl46["d_kvg0_urms"], 2, 1.0, "p99", probes[45], gate_on_input=True)
    _save_hook(
        "l46-d_kvg0_urms-f2g",
        p,
        {"name": "l46-d_kvg0_urms-f2g", "f1_layers": [], "f1_kvg0_layers": [46], "f2_layers": [], "static_layers": []},
        tmp,
        OUT_PREFIX,
    )

    # 3. F1 v3 candidates: F2v2 @p995-gated 5L + L46 (zero head edits!)
    for key, a46 in (("b16k", 6.0), ("b32k", 6.0)):
        p = {}
        f1_ls = _add_5l_f2g(p, s5, probes)
        _add_slice(p, "f1", 46, sl46[key], 12, a46, "p99", probes[45], gate_on_input=True)
        _save_hook(
            f"f1v3-5L-plus-l46-{key}",
            p,
            {"name": f"f1v3-5L-plus-l46-{key}", "f1_layers": f1_ls + [46], "f2_layers": [], "static_layers": []},
            tmp,
            OUT_PREFIX,
        )

    p = {}
    f1_ls = _add_5l_f2g(p, s5, probes)
    _add_slice(p, "f1_attn", 46, sl46["d_attn_rms"], 16, 8.0, "p99", probes[45], gate_on_input=True)
    _save_hook(
        "f1v3-5L-plus-l46-d-attn",
        p,
        {
            "name": "f1v3-5L-plus-l46-d-attn",
            "f1_layers": f1_ls,
            "f1_attn_layers": [46],
            "f2_layers": [],
            "static_layers": [],
        },
        tmp,
        OUT_PREFIX,
    )

    p = {}
    f1_ls = _add_5l_f2g(p, s5, probes)
    _add_slice(p, "f1", 46, sl46["b16k"], 12, 6.0, "p99", probes[45], gate_on_input=True)
    _add_slice(p, "f1_attn", 46, sl46["d_attn_rms"], 16, 6.0, "p99", probes[45], gate_on_input=True)
    _save_hook(
        "f1v3-5L-plus-l46-b-and-d",
        p,
        {
            "name": "f1v3-5L-plus-l46-b-and-d",
            "f1_layers": f1_ls + [46],
            "f1_attn_layers": [46],
            "f2_layers": [],
            "static_layers": [],
        },
        tmp,
        OUT_PREFIX,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
