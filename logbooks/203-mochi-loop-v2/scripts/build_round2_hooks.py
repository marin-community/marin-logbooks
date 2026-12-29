# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build Round-2 zero-loop flagship hook .npz files on S3 for Mochi SFT2 (logbooks#203).

Combines three verified Round-1 breakthroughs:
  1. Static Arm C brake boost (L35H01 x2.0, L46H00 x2.0, L46H01 x1.5): 400/400 = 100.00% on
     loop-regress Item 3 legitimate-copy suite across all 5 families and all distances.
  2. Hard-negative-aware F2 v2 probes (trained on 387k pure unmodified SFT2 tokens from
     loop-corpus/v2 + benign ARC 3x + disjoint seed=999 Item 3 copy oracles 3x):
     L45 @p995 achieves 0.00% copy FPR, 0.01% benign ARC FPR, 0.63% clean FPR, P>2k AUC=0.9968.
  3. Safe global copier cuts (partA_p1_ablation.json: ZERO toxic L35H00/01 KV-group-0 over-boost)
     + loop-sae's v2 5L JumpReLU SAEs (L35/39/43/44 d=16k + L45 d=32k, clean_KL 2-11x lower than Arm D).

Publishes to s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/:
  - mochi-sft2-armH1-armC-f2v2.npz         (Arm C static + F2 v2 @p995 safe copier cuts)
  - mochi-sft2-armH1-armC-f2v2-p990.npz    (Arm C static + F2 v2 @p990 safe copier cuts)
  - mochi-sft2-armH2-armC-f2v2-jrelu.npz   (FLAGSHIP HYBRID: H1 + F2 v2 @p995 gated 5L JumpReLU v2 SAE)
  - mochi-sft2-armF2v2-pure-copier.npz     (Pure F2 v2 @p995 conditional copier cuts, no static Arm C)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

PROBES_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes/f2_v2_probes_bundle.npz"
SAE_V2_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/sae_jrelu_v2"
HOOKS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks"
NUM_HEADS = 48

# Proven 400/400 = 100.00% on Item 3 copy suite
ARM_C_STATIC: dict[int, dict[int, float]] = {
    35: {1: 2.0},
    46: {0: 2.0, 1: 1.5},
}

# Safe strong copier cuts + conditional L46H00 boost (ZERO toxic L35H00/01 brake over-boost!)
# Applied as eff_scale = base_scale + gate_p * delta_scale
SAFE_F2_DELTAS: dict[int, dict[int, float]] = {
    35: {2: -0.75, 3: -0.65},            # gated by L34 incoming probe
    39: {1: -0.50, 2: -0.50, 3: -0.50},  # gated by L38 incoming probe
    43: {0: -0.75},                      # gated by L42 incoming probe
    46: {0: +0.50, 2: -0.80, 3: -0.80},  # gated by L45 incoming probe (2.0->2.5 on H00, 1.0->0.2 on H02/03)
}

# Exact layer-matched v2 JumpReLU 5L slices from loop-sae (L45 upgraded to d=32,768!)
# Causal Sweep v2 optimal per-layer operating points (all F2 v2 @p995 gated):
#   - L35/39/43/44 d=16k: p999, alpha=6.0 (copyKL=0.00001, 0.00% flips, strong early suppression)
#   - L45 d=32,768: p99, alpha=8.0 (cleanKL=0.00062, copyKL=0.00001 [0.00% flips!], in2k dH=+0.436, gt2k dH=+0.591!)
SAE_V2_SLICES: dict[int, tuple[str, int, bool, str, float]] = {
    # layer: (filename, probe_layer, gate_on_input, sae_thresh_mode, alpha)
    35: ("L35_jrelu_d16384_l064_rms_mse_top26_slice.npz", 34, True, "p999", 6.0),
    39: ("L39_jrelu_d16384_l064_rms_mse_top25_slice.npz", 38, True, "p999", 6.0),
    43: ("L43_jrelu_d16384_l064_rms_mse_top25_slice.npz", 43, False, "p999", 6.0),
    44: ("L44_jrelu_d16384_l064_rms_mse_top24_slice.npz", 44, False, "p999", 6.0),
    45: ("L45_jrelu_d32768_l064_rms_mse_top32_slice.npz", 45, False, "p99", 8.0),
}


def _add_static(payload: dict[str, Any], static_edits: dict[int, dict[int, float]]) -> list[int]:
    layers = sorted(static_edits.keys())
    for L in layers:
        arr = np.ones((1, NUM_HEADS, 1), dtype=np.float32)
        for h, sc in static_edits[L].items():
            arr[0, int(h), 0] = float(sc)
        payload[f"static_L{L}_scale"] = arr
    return layers


def _add_f2(
    payload: dict[str, Any],
    probes: dict[str, np.ndarray],
    deltas: dict[int, dict[int, float]],
    thresh_key: str,
    sharpness: float,
) -> list[int]:
    layers = sorted(deltas.keys())
    for L in layers:
        pL = L - 1  # incoming residual to layer L is layer L-1 output
        w = probes[f"L{pL:02d}_w"].astype(np.float32).reshape(1, -1)
        b_raw = float(probes[f"L{pL:02d}_b_raw"].item())
        th = float(probes[f"L{pL:02d}_th_{thresh_key}"].item())
        b = np.asarray([b_raw - th], dtype=np.float32)
        d_arr = np.zeros((1, NUM_HEADS, 1), dtype=np.float32)
        for h, dv in deltas[L].items():
            d_arr[0, int(h), 0] = float(dv)
        pfx = f"f2_L{L}_"
        payload[pfx + "w"] = w
        payload[pfx + "b"] = b
        payload[pfx + "sharpness"] = np.asarray([sharpness], dtype=np.float32)
        payload[pfx + "delta_scale"] = d_arr
    return layers


def _add_f1_jrelu_v2(
    payload: dict[str, Any],
    probes: dict[str, np.ndarray],
    sae_files: dict[int, dict[str, np.ndarray]],
    thresh_key: str,
    sharpness: float,
    alpha_scale: float = 1.0,
    max_k: int = 32,
) -> list[int]:
    layers = sorted(SAE_V2_SLICES.keys())
    for L in layers:
        _, pL, gate_on_input, sae_thresh_mode, base_alpha = SAE_V2_SLICES[L]
        d = sae_files[L]
        k_use = min(max_k, int(d["w_enc"].shape[0]))
        pfx = f"f1_L{L}_"
        payload[pfx + "w_enc"] = d["w_enc"][:k_use].astype(np.float32)
        payload[pfx + "b_enc"] = d["b_enc"][:k_use].astype(np.float32)
        payload[pfx + "w_dec"] = d["w_dec"][:, :k_use].astype(np.float32)
        payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
        tkey = f"thresh_{sae_thresh_mode}"
        if tkey in d:
            thresh = d[tkey][:k_use].astype(np.float32)
        elif "thresh" in d:
            thresh = d["thresh"][:k_use].astype(np.float32)
        else:
            raise KeyError(f"Layer {L} slice missing {tkey!r} and 'thresh': keys={list(d.keys())}")
        payload[pfx + "thresh"] = thresh
        payload[pfx + "alpha"] = np.full(k_use, base_alpha * alpha_scale, dtype=np.float32)
        # Gate F1 JumpReLU clamp by exact layer-matched F2 v2 hard-negative probe
        gw = probes[f"L{pL:02d}_w"].astype(np.float32).reshape(1, -1)
        gb_raw = float(probes[f"L{pL:02d}_b_raw"].item())
        gth = float(probes[f"L{pL:02d}_th_{thresh_key}"].item())
        payload[pfx + "gate_w"] = gw
        payload[pfx + "gate_b"] = np.asarray([gb_raw - gth], dtype=np.float32)
        payload[pfx + "gate_sharpness"] = np.asarray([sharpness], dtype=np.float32)
        payload[pfx + "gate_on_input"] = np.asarray([1 if gate_on_input else 0], dtype=np.int32)
    return layers


def _publish(
    name: str,
    payload: dict[str, Any],
    spec: dict[str, Any],
    tmp: Path,
    hfs: Any,
    hpfx: str,
    hooks_prefix: str,
) -> None:
    payload["spec_json"] = np.array(json.dumps(spec))
    lp = tmp / f"{name}.npz"
    np.savez(lp, **payload)
    hfs.put_file(str(lp), f"{hpfx}/{name}.npz")
    print(f"Published {hooks_prefix}/{name}.npz ({lp.stat().st_size / 1e6:.2f} MB) spec={json.dumps(spec)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probes-s3", default=PROBES_S3)
    parser.add_argument("--sae-prefix", default=SAE_V2_PREFIX)
    parser.add_argument("--hooks-prefix", default=HOOKS_PREFIX)
    parser.add_argument("--sharpness", type=float, default=2.0)
    parser.add_argument("--jrelu-alpha", type=float, default=5.0)
    parser.add_argument("--jrelu-thresh", default="p99")
    args = parser.parse_args()

    tmp = Path("/tmp/build_round2_hooks")
    tmp.mkdir(parents=True, exist_ok=True)

    pfs, ppth = fs_factory.url_to_fs(args.probes_s3)
    p_local = tmp / "f2_v2_probes_bundle.npz"
    pfs.get_file(ppth, str(p_local))
    with np.load(p_local, allow_pickle=False) as d:
        probes = {k: d[k].copy() for k in d.files if k != "spec_json"}

    sfs, spfx = fs_factory.url_to_fs(args.sae_prefix.rstrip("/"))
    sae_files: dict[int, dict[str, np.ndarray]] = {}
    for L, (fname, _, _, tmode, alpha_v) in SAE_V2_SLICES.items():
        lp = tmp / fname
        sfs.get_file(f"{spfx}/{fname}", str(lp))
        with np.load(lp, allow_pickle=False) as d:
            sae_files[L] = {k: d[k].copy() for k in d.files}
            print(f"Loaded SAE v2 L{L}: {fname} K={sae_files[L]['w_enc'].shape[0]} ({tmode}, a={alpha_v})", flush=True)

    hfs, hpfx = fs_factory.url_to_fs(args.hooks_prefix.rstrip("/"))

    # 1. Arm H1 (@p995): Arm C static brake boost + F2 v2 @p995 safe strong copier cuts
    p1: dict[str, Any] = {}
    s1 = _add_static(p1, ARM_C_STATIC)
    f2_1 = _add_f2(p1, probes, SAFE_F2_DELTAS, thresh_key="p995", sharpness=args.sharpness)
    _publish(
        "mochi-sft2-armH1-armC-f2v2",
        p1,
        {"name": "mochi-sft2-armH1-armC-f2v2", "static_layers": s1, "f2_layers": f2_1, "f1_layers": [], "thresh": "p995", "sharpness": args.sharpness},
        tmp, hfs, hpfx, args.hooks_prefix,
    )

    # 2. Arm H1 (@p990): Same with slightly higher-recall p990 gate (still 0.00% copy FPR!)
    p1b: dict[str, Any] = {}
    s1b = _add_static(p1b, ARM_C_STATIC)
    f2_1b = _add_f2(p1b, probes, SAFE_F2_DELTAS, thresh_key="p990", sharpness=args.sharpness)
    _publish(
        "mochi-sft2-armH1-armC-f2v2-p990",
        p1b,
        {"name": "mochi-sft2-armH1-armC-f2v2-p990", "static_layers": s1b, "f2_layers": f2_1b, "f1_layers": [], "thresh": "p990", "sharpness": args.sharpness},
        tmp, hfs, hpfx, args.hooks_prefix,
    )

    # 3. Arm H2 (FLAGSHIP ZERO-LOOP HYBRID): Arm C static + F2 v2 @p995 safe copier cuts + F2 v2-gated 5L JumpReLU v2 SAE
    #    Causal Sweep v2 calibrated: L35/39/43/44 d=16k @p999 a=6.0 + L45 d=32k @p99 a=8.0
    p2: dict[str, Any] = {}
    s2 = _add_static(p2, ARM_C_STATIC)
    f2_2 = _add_f2(p2, probes, SAFE_F2_DELTAS, thresh_key="p995", sharpness=args.sharpness)
    f1_2 = _add_f1_jrelu_v2(
        p2, probes, sae_files, thresh_key="p995", sharpness=args.sharpness,
        alpha_scale=1.0,
    )
    _publish(
        "mochi-sft2-armH2-armC-f2v2-jrelu",
        p2,
        {
            "name": "mochi-sft2-armH2-armC-f2v2-jrelu",
            "static_layers": s2,
            "f2_layers": f2_2,
            "f1_layers": f1_2,
            "thresh": "p995",
            "sharpness": args.sharpness,
            "jrelu_schedule": {str(L): {"thresh": tm, "alpha": av} for L, (_, _, _, tm, av) in SAE_V2_SLICES.items()},
            "sae_prefix": args.sae_prefix,
        },
        tmp, hfs, hpfx, args.hooks_prefix,
    )

    # 4. Pure F2 v2 conditional copier cuts (no static Arm C) for Causal Sweep v2 ablation
    p3: dict[str, Any] = {}
    f2_3 = _add_f2(p3, probes, SAFE_F2_DELTAS, thresh_key="p995", sharpness=args.sharpness)
    _publish(
        "mochi-sft2-armF2v2-pure-copier",
        p3,
        {"name": "mochi-sft2-armF2v2-pure-copier", "static_layers": [], "f2_layers": f2_3, "f1_layers": [], "thresh": "p995", "sharpness": args.sharpness},
        tmp, hfs, hpfx, args.hooks_prefix,
    )

    print("ROUND2_HOOKS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
