# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build zero-copy CUDA-graph-safe static head-scaling hook .npz files on S3.

Generates hooks for:
  - mochi-hook-armC.npz (exact #198 Arm C: 3-head brake boost)
  - mochi-hook-armD.npz (exact #198 Arm D: 6-head push-pull)
  - mochi-hook-armE.npz, mochi-hook-armF.npz, mochi-hook-armG.npz (exact #203 static arms)
  - mochi-hook-randC-s0.npz (Item 2c: matched random 3-head control: same layers, count, magnitudes)
  - mochi-hook-randD-s0.npz (Item 2c: matched random 6-head control: same layers, count, magnitudes)
  - mochi-rl200-hook-armC.npz & mochi-rl200-hook-armD.npz (Item 6: locked C/D on Big Mochi RL-200)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

HOOKS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks"
NUM_HEADS = 48

ARM_C: dict[int, dict[int, float]] = {
    35: {1: 2.0},
    46: {0: 2.0, 1: 1.5},
}

ARM_D: dict[int, dict[int, float]] = {
    35: {1: 2.0},
    43: {0: 0.5},
    46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
}


def _matched_random(target: dict[int, dict[int, float]], seed: int) -> dict[int, dict[int, float]]:
    """Sample matched random heads on the EXACT same layers with the EXACT same scale magnitudes."""
    rng = random.Random(seed)
    out: dict[int, dict[int, float]] = {}
    for L, hmap in sorted(target.items()):
        excluded = set(hmap.keys())
        pool = [h for h in range(NUM_HEADS) if h not in excluded]
        chosen = rng.sample(pool, k=len(hmap))
        scales = [hmap[h] for h in sorted(hmap.keys())]
        out[L] = {ch: sc for ch, sc in zip(chosen, scales)}
    return out


def _load_arm_json(path: Path) -> dict[int, dict[int, float]]:
    raw = json.loads(path.read_text())
    edits: dict[int, dict[int, float]] = {}
    for e in raw.get("head_o_proj_scale", []):
        L = int(e["layer"])
        h = int(e["head"])
        sc = float(e["scale"])
        edits.setdefault(L, {})[h] = sc
    return edits


def _write_static_hook(name: str, layer_head_scales: dict[int, dict[int, float]], out_dir: Path, fs: Any, prefix: str) -> dict[str, Any]:
    static_layers = sorted(layer_head_scales.keys())
    spec = {
        "name": name,
        "static_layers": static_layers,
        "f2_layers": [],
        "f1_layers": [],
        "edits": {str(L): {str(h): sc for h, sc in sorted(hm.items())} for L, hm in sorted(layer_head_scales.items())},
    }
    payload: dict[str, Any] = {"spec_json": np.array(json.dumps(spec))}
    for L in static_layers:
        arr = np.ones((1, NUM_HEADS, 1), dtype=np.float32)
        for h, sc in layer_head_scales[L].items():
            arr[0, int(h), 0] = float(sc)
        payload[f"static_L{L}_scale"] = arr
    lp = out_dir / f"{name}.npz"
    np.savez(lp, **payload)
    fs.put_file(str(lp), f"{prefix}/{name}.npz")
    return spec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hooks-prefix", default=HOOKS_PREFIX)
    args = parser.parse_args()

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    hooks: dict[str, dict[int, dict[int, float]]] = {
        "mochi-hook-armC": ARM_C,
        "mochi-hook-armD": ARM_D,
        "mochi-hook-randC-s0": _matched_random(ARM_C, seed=20261229),
        "mochi-hook-randD-s0": _matched_random(ARM_D, seed=20261230),
        "mochi-rl200-hook-armC": ARM_C,
        "mochi-rl200-hook-armD": ARM_D,
    }
    for slug, fname in (
        ("mochi-hook-armE", "edit_armE_global_stack.json"),
        ("mochi-hook-armF", "edit_armF_L46_strong_global.json"),
        ("mochi-hook-armG", "edit_armG_aggressive_pushpull.json"),
    ):
        p = cfg_dir / fname
        if p.exists():
            hooks[slug] = _load_arm_json(p)

    tmp = Path("/tmp/static_hooks")
    tmp.mkdir(parents=True, exist_ok=True)
    fs, pfx = fs_factory.url_to_fs(args.hooks_prefix.rstrip("/"))
    specs = {}
    for name, ed in hooks.items():
        specs[name] = _write_static_hook(name, ed, tmp, fs, pfx)
        print(f"Published {args.hooks_prefix}/{name}.npz edits={specs[name]['edits']}", flush=True)
    print("STATIC_HOOKS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
