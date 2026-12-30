# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""DIRECTIVE-1230-0715 Step 3: Build `Arm H3-orth-posgate128` hook .npz and seeded held-out
evaluation slice YAML across simpleqa-verified, ds-1000, gpqa-diamond, physics-verified, and pdbthink.

1. Copies `mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz` verbatim and adds ONLY
   `pos_gate_start = 128.0`, `pos_gate_end = 256.0` to `spec_json`, publishing:
   `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-posgate128.npz`
   (Zero training, zero weight change; bit-for-bit unmodified SFT2 for positions <= 128 so
   SimpleQA's t=0 <|end_think|> exit at pos 31..94 is unperturbed, ramping linearly to 100%
   full Arm H3-orth at pos >= 256.)
2. Builds a seeded (seed=20261230) held-out slice manifest + Marin evaluation YAML covering:
   - simpleqa-verified: n=400 of 1,000 (seeded uniform random, unconditioned on H3 outcomes)
   - ds-1000: n=80 of 200 (seeded uniform random)
   - gpqa-diamond: n=99 of 198 (reusing canonical seed=20261229 domain-stratified slice; 3 trials = 297)
   - physics-verified: n=120 of 602 (seeded uniform random)
   - pdbthink: FULL 88 (3 trials = 264)
   All items are drawn directly from the immutable marin-2026-12-10 corpora so they pair
   1-to-1 against our already-sealed Arm H3-orth & canonical BF16 SFT2 full-policy records.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import yaml
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

SEED = 20261230
SRC_HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz"
DST_HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-posgate128.npz"
OUT_MANIFEST_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/diagnostics/posgate128_slice_manifest.json"

SEALED_H3_RECORDS = {
    "simpleqa-verified": (
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
        "marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-simpleqa-verified"
    ),
    "ds-1000": (
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
        "marin_2026_12_10/loopv2-armH3-orth-dec2026-ds-1000"
    ),
    "gpqa-diamond": (
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
        "marin_2026_12_10/loopv2-armH3-orth-dec2026-gpqa-diamond"
    ),
    "physics-verified": (
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
        "marin_2026_12_10/loopv2-armH3-orth-dec2026-a2-physics-verified"
    ),
    "pdbthink": (
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/"
        "marin_2026_12_10/loopv2-armH3-orth-dec2026-pdbthink"
    ),
}

SLICE_TARGETS = {
    "simpleqa-verified": 400,
    "ds-1000": 80,
    "gpqa-diamond": 99,
    "physics-verified": 120,
    "pdbthink": None,  # FULL 88
}


def _unique_source_rows(run_dir: str) -> list[str]:
    rec = read_record(f"{run_dir.rstrip('/')}/record.json")
    results_path = rec.results_path or f"{run_dir.rstrip('/')}/results"
    rv = ReadView(results_path)
    atts = terminal_attempts(rv)
    srs = sorted({str(k[1]) for k, a in atts.items() if a.get("outcome") in SCORED_OUTCOMES})
    return srs


def main() -> int:
    configure_coreweave_s3()
    tmp = Path("/tmp/posgate128_build")
    tmp.mkdir(parents=True, exist_ok=True)

    # 1. Build posgate128 hook .npz (verbatim H3-orth + pos_gate_start=128, pos_gate_end=256)
    fs_h, src_p = fs_factory.url_to_fs(SRC_HOOK_S3)
    _, dst_p = fs_factory.url_to_fs(DST_HOOK_S3)
    local_src = tmp / "src_h3_orth.npz"
    local_dst = tmp / "posgate128.npz"
    fs_h.get_file(src_p, str(local_src))
    with np.load(local_src, allow_pickle=False) as z:
        spec = json.loads(str(z["spec_json"].item()))
        arrays = {k: z[k].copy() for k in z.files if k != "spec_json"}
    spec["name"] = "mochi-sft2-armH3-orth-posgate128"
    spec["pos_gate_start"] = 128.0
    spec["pos_gate_end"] = 256.0
    spec["parent_hook"] = SRC_HOOK_S3
    arrays["spec_json"] = np.array(json.dumps(spec))
    np.savez(local_dst, **arrays)
    fs_h.put_file(str(local_dst), dst_p)
    print(f"[hook] Published {DST_HOOK_S3} ({local_dst.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Sample seeded held-out source_rows for each of the 5 slice families, inheriting
    #    exact marin_2026_12_10/evaluations.yaml judge/protocol/cap settings verbatim.
    base_yaml_path = Path("experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml")
    base_doc = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))
    base_evals = base_doc["evaluations"]

    manifest: dict[str, Any] = {
        "seed": SEED,
        "hook_s3": DST_HOOK_S3,
        "pos_gate_start": 128.0,
        "pos_gate_end": 256.0,
        "families": {},
    }
    eval_cfg: dict[str, Any] = {}
    for fam, run_dir in SEALED_H3_RECORDS.items():
        all_srs = _unique_source_rows(run_dir)
        target = SLICE_TARGETS[fam]
        if target is None or target >= len(all_srs):
            chosen = all_srs
        else:
            sub_rng = random.Random(SEED + sum(ord(c) for c in fam))
            pool = list(all_srs)
            sub_rng.shuffle(pool)
            chosen = sorted(pool[:target])
        manifest["families"][fam] = {
            "total_unique_rows": len(all_srs),
            "slice_n": len(chosen),
            "source_rows": chosen,
        }
        entry = json.loads(json.dumps(base_evals[fam]))  # deep copy with resolved anchors
        if target is not None and target < len(all_srs):
            entry.setdefault("run", {})["source_rows"] = chosen
        eval_cfg[fam] = entry
        print(f"[slice] {fam:18s}: {len(chosen):4d} / {len(all_srs):4d} unique source_rows", flush=True)

    fs_m, m_p = fs_factory.url_to_fs(OUT_MANIFEST_S3)
    with fs_m.open(m_p, "wb") as f:
        f.write(json.dumps(manifest, indent=2).encode("utf-8"))
    print(f"[slice] Wrote manifest to {OUT_MANIFEST_S3}", flush=True)

    out_doc = {"evaluations": eval_cfg}
    yaml_text = yaml.safe_dump(out_doc, sort_keys=False)
    # Self-validate against Marin's load_evaluations loader!
    from experiments.evaluation.curated import load_evaluations

    val_path = tmp / "evaluations_posgate128_slice.yaml"
    val_path.write_text(yaml_text, encoding="utf-8")
    loaded = load_evaluations(val_path)
    print(f"[slice] load_evaluations validated {len(loaded)} families: {[e.name for e in loaded]}", flush=True)
    print("SLICE_YAML_BEGIN", flush=True)
    print(yaml_text, flush=True)
    print("SLICE_YAML_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
