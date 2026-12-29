# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build a CUDA-graph-safe Arm F1 hook .npz from JumpReLU SAE slices (with optional F2 gating).

Compatible with `lib/marin/src/marin/inference/mochi_loop_hook.py` (FULL_AND_PIECEWISE CUDA graphs ON).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

DEFAULT_HOOKS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hook-name", required=True, help="e.g. mochi-sft2-armF1-jrelu-v2")
    parser.add_argument(
        "--slices",
        required=True,
        help="Comma-separated layer:slice_s3_or_rel:top_k:alpha:thresh_key (thresh_key in p99,p995,p999,learned)",
    )
    parser.add_argument("--sae-prefix", default="s3://marin-us-east-08a/marin/experiments/loop-sae/sae_jrelu_v2")
    parser.add_argument("--hooks-prefix", default=DEFAULT_HOOKS_PREFIX)
    parser.add_argument("--clamp-mode", choices=("hard", "excess"), default="hard")
    parser.add_argument("--f2-hook-s3", default=None, help="Optional F2 hook .npz on S3 to gate F1")
    parser.add_argument("--gate-f1-with-f2", action="store_true")
    parser.add_argument("--f2-logit-shift", type=float, default=0.0, help="Subtract from gate_b to raise gate threshold")
    parser.add_argument("--static-hook-s3", default=None, help="Optional static head-edit hook .npz to combine with F1")
    args = parser.parse_args()

    tmp = Path("/tmp/loopsae_build_hook")
    tmp.mkdir(parents=True, exist_ok=True)
    hfs, hpfx = fs_factory.url_to_fs(args.hooks_prefix.rstrip("/"))

    payload: dict[str, Any] = {}
    f1_layers: list[int] = []
    f2_layers: list[int] = []
    static_layers: list[int] = []

    f2_arrays: dict[str, np.ndarray] = {}
    if args.f2_hook_s3:
        ffs, fpth = fs_factory.url_to_fs(args.f2_hook_s3)
        lp = tmp / "f2.npz"
        ffs.get_file(fpth, str(lp))
        with np.load(lp, allow_pickle=False) as d:
            f2_spec = json.loads(str(d["spec_json"].item()))
            if not args.gate_f1_with_f2:
                f2_layers = list(f2_spec.get("f2_layers", []))
                for k in d.files:
                    if k != "spec_json":
                        payload[k] = d[k].copy()
            for k in d.files:
                if k != "spec_json":
                    f2_arrays[k] = d[k].copy()

    if args.static_hook_s3:
        stfs, stpth = fs_factory.url_to_fs(args.static_hook_s3)
        lp = tmp / "static.npz"
        stfs.get_file(stpth, str(lp))
        with np.load(lp, allow_pickle=False) as d:
            st_spec = json.loads(str(d["spec_json"].item()))
            static_layers = list(st_spec.get("static_layers", []))
            for k in d.files:
                if k != "spec_json":
                    payload[k] = d[k].copy()

    summary: list[dict[str, Any]] = []
    for item in [x.strip() for x in args.slices.split(",") if x.strip()]:
        parts = item.split(":")
        # Handle s3:// URIs if passed, else relative filename under --sae-prefix
        if len(parts) == 6 and parts[1] == "s3":
            L = int(parts[0])
            uri = f"s3:{parts[2]}"
            top_k = int(parts[3])
            alpha = float(parts[4])
            tmode = parts[5]
        else:
            L = int(parts[0])
            fname = parts[1]
            uri = f"{args.sae_prefix.rstrip('/')}/{fname}"
            top_k = int(parts[2])
            alpha = float(parts[3])
            tmode = parts[4] if len(parts) > 4 else "p99"

        sfs, spth = fs_factory.url_to_fs(uri)
        lp = tmp / f"slice_L{L}.npz"
        sfs.get_file(spth, str(lp))
        with np.load(lp) as d:
            k_use = min(top_k, d["w_enc"].shape[0])
            pfx = f"f1_L{L}_"
            payload[pfx + "w_enc"] = d["w_enc"][:k_use].astype(np.float32)
            payload[pfx + "b_enc"] = d["b_enc"][:k_use].astype(np.float32)
            payload[pfx + "w_dec"] = d["w_dec"][:, :k_use].astype(np.float32)
            payload[pfx + "b_dec"] = d["b_dec"].astype(np.float32)
            tkey = f"thresh_{tmode}"
            if tkey not in d:
                raise KeyError(f"{tkey} not in {uri}; available={d.files}")
            payload[pfx + "thresh"] = d[tkey][:k_use].astype(np.float32)
            payload[pfx + "alpha"] = np.full(k_use, alpha, dtype=np.float32)
            if "input_mode" in d and str(d["input_mode"].item()) == "unit_rms":
                payload[pfx + "unit_rms"] = np.int32(1)
            if "norm_cap" in d and float(d["norm_cap"].item()) > 0.0:
                payload[pfx + "norm_cap"] = np.float32(d["norm_cap"].item())

            if args.gate_f1_with_f2:
                # Match output layer L's probe (f2_L{L+1}_w operates on layer L output residual!),
                # or fall back to incoming layer L's probe (f2_L{L}_w with gate_on_input=1, e.g. L46!).
                if f"f2_L{L + 1}_w" in f2_arrays:
                    payload[pfx + "gate_w"] = f2_arrays[f"f2_L{L + 1}_w"].astype(np.float32)
                    payload[pfx + "gate_b"] = (f2_arrays[f"f2_L{L + 1}_b"] - args.f2_logit_shift).astype(np.float32)
                    payload[pfx + "gate_sharpness"] = f2_arrays[f"f2_L{L + 1}_sharpness"].astype(np.float32)
                    payload[pfx + "gate_on_input"] = np.int32(0)
                elif f"f2_L{L}_w" in f2_arrays:
                    payload[pfx + "gate_w"] = f2_arrays[f"f2_L{L}_w"].astype(np.float32)
                    payload[pfx + "gate_b"] = (f2_arrays[f"f2_L{L}_b"] - args.f2_logit_shift).astype(np.float32)
                    payload[pfx + "gate_sharpness"] = f2_arrays[f"f2_L{L}_sharpness"].astype(np.float32)
                    payload[pfx + "gate_on_input"] = np.int32(1)

            f1_layers.append(L)
            summary.append(
                {
                    "layer": L,
                    "slice_uri": uri,
                    "k_use": k_use,
                    "alpha": alpha,
                    "thresh_mode": tmode,
                    "clamp_mode": args.clamp_mode,
                    "gated": bool(args.gate_f1_with_f2 and (pfx + "gate_w") in payload),
                }
            )

    spec = {
        "name": args.hook_name,
        "f1_clamp_mode": args.clamp_mode,
        "f1_layers": sorted(set(f1_layers)),
        "f2_layers": sorted(set(f2_layers)),
        "static_layers": sorted(set(static_layers)),
        "summary": summary,
    }
    payload["spec_json"] = np.array(json.dumps(spec))
    out_local = tmp / f"{args.hook_name}.npz"
    np.savez(out_local, **payload)
    hfs.put_file(str(out_local), f"{hpfx}/{args.hook_name}.npz")
    print(f"Published {args.hooks_prefix.rstrip('/')}/{args.hook_name}.npz ({out_local.stat().st_size / 1e6:.2f} MB)")
    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
