# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build Cycle-2 flagship Arm H3 hook .npz by cleanly composing Arm H1 + Arm F1 v3 (L45 d=32k + L46 unit_rms d=16k).

Combines:
  - Arm H1 (mochi-sft2-armH1-armC-f2v2.npz, Item 3 = 99.75%):
      Static Arm C brake boost (L35H01 x2.0, L46H00 x2.0, L46H01 x1.5)
      + F2 v2 @p995 safe global copier cuts (L35/39/43/46, zero toxic L35H00/01 over-boost)
  - Arm F1 v3 (mochi-sft2-armF1-v3-L45-L46-urms.npz, Item 3 = 99.50%, 29/0 loops fixed/new):
      Pre-clamp L45-latched F2 v2 @p995 gate driving L45 d=32,768 (p99, a=8) + L46 unit_rms d=16,384 (p99, a=8).
      Drops L35-44 SAEs (eliminating L35-44 attenuation & GPQA collateral while adding L46 unit_rms to close P<=2048).

Publishes: s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-armC-f2v2-L45-L46-urms.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory

HOOKS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks"
H1_NAME = "mochi-sft2-armH1-armC-f2v2"
F1V3_NAME = "mochi-sft2-armF1-v3-L45-L46-urms"
H3_NAME = "mochi-sft2-armH3-armC-f2v2-L45-L46-urms"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hooks-prefix", default=HOOKS_PREFIX)
    args = parser.parse_args()

    tmp = Path("/tmp/build_armH3")
    tmp.mkdir(parents=True, exist_ok=True)
    fs, pfx = fs_factory.url_to_fs(args.hooks_prefix.rstrip("/"))

    h1_p = tmp / f"{H1_NAME}.npz"
    f1_p = tmp / f"{F1V3_NAME}.npz"
    fs.get_file(f"{pfx}/{H1_NAME}.npz", str(h1_p))
    fs.get_file(f"{pfx}/{F1V3_NAME}.npz", str(f1_p))

    with np.load(h1_p, allow_pickle=False) as d1:
        spec1 = json.loads(str(d1["spec_json"].item()))
        arr1 = {k: d1[k].copy() for k in d1.files if k != "spec_json"}

    with np.load(f1_p, allow_pickle=False) as d2:
        spec2 = json.loads(str(d2["spec_json"].item()))
        arr2 = {k: d2[k].copy() for k in d2.files if k != "spec_json"}

    overlap = set(arr1.keys()) & set(arr2.keys())
    if overlap:
        raise ValueError(f"Unexpected array key overlap between H1 and F1v3: {sorted(overlap)}")

    merged: dict[str, Any] = {**arr1, **arr2}
    spec_out: dict[str, Any] = {
        "name": H3_NAME,
        "static_layers": sorted(set(spec1.get("static_layers", []))),
        "f2_layers": sorted(set(spec1.get("f2_layers", []))),
        "f1_layers": sorted(set(spec2.get("f1_layers", []))),
        "f1_attn_layers": sorted(set(spec2.get("f1_attn_layers", []))),
        "f1_kvg0_layers": sorted(set(spec2.get("f1_kvg0_layers", []))),
        "f1_latch_layer": spec2.get("f1_latch_layer"),
        "f1_latch_on_input": spec2.get("f1_latch_on_input", True),
        "composed_from": [H1_NAME, F1V3_NAME],
        "h1_spec": spec1,
        "f1v3_spec": spec2,
    }
    merged["spec_json"] = np.array(json.dumps(spec_out))

    out_p = tmp / f"{H3_NAME}.npz"
    np.savez(out_p, **merged)
    fs.put_file(str(out_p), f"{pfx}/{H3_NAME}.npz")
    print(f"Published {args.hooks_prefix}/{H3_NAME}.npz ({out_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"Keys ({len(merged)}): {sorted(k for k in merged if k != 'spec_json')}", flush=True)
    print("Spec:", json.dumps({k: v for k, v in spec_out.items() if k not in ("h1_spec", "f1v3_spec")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
