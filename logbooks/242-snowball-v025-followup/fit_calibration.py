# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit the archived Snappy gates and JumpReLU clamps on Snowball activations."""

import argparse
import gzip
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import TOKENIZER, fetch_audit_sources
from rigging.filesystem.storage_path import StoragePath
from token_calibration import PANEL_SOURCES

F2_REV = "c12f5d08a57abb61111d46f8fe56c4ad68cf0ec9/logbooks/203-mochi-loop-v2/scripts"
SAE_REV = "8865eeaf667c93bc7a3b12aac831ff4d4a239c61/logbooks/203-loop-sae/scripts"
F2 = {"f2_v2_train_probes": "dbdbd26b92c56e2b9093b2ab53d4b2625b917b6727341d9792922c018d142591"}
SAE = {
    "train_jumprelu_sae": "3a5b63e9e0c26ece7aed41f95eaa13df181a0662058de9fe3fa54794e3fa8420",
    "l46_diagnose_and_recipes": "06770b6c40e6cd6ce5ee8d098a5f4a482ccd45859c25dca8d5320c67c5c62edc",
}


def fit_probes(directory: Path, base: str) -> int:
    """Keep the archived regression and threshold calibration with Snowball's token schema."""
    fetch_audit_sources(directory, {F2_REV: F2})
    source_file = directory / "f2_v2_train_probes.py"
    source = source_file.read_text()
    old = """    role_id = meta["role_id"]
    win_id = meta["window_id"]
    is_val = meta["is_val"]
    period = meta["period"]
    trace_idx = meta["trace_idx"]
    trace_fams = meta["trace_families"]
    fam_per_tok = trace_fams[trace_idx]
"""
    panel = StoragePath(f"{base}/panel.jsonl.gz")
    trace_fams = [
        item["benchmark"]
        for item in sorted(
            (json.loads(line) for line in gzip.decompress(panel.read_bytes()).splitlines()),
            key=lambda item: item["trace_idx"],
        )
    ]
    replacement = f"""    role_id = meta["role_id"].copy()
    win_id = meta["win_id"]
    is_val = meta["split_id"]
    period = meta["period"]
    trace_idx = meta["trace_idx"]
    trace_fams = np.array({trace_fams!r})
    fam_per_tok = trace_fams[trace_idx]
    role_id[(role_id == 0) & np.char.startswith(fam_per_tok, "arc")] = ROLE_BENIGN_ARC
"""
    if old not in source:
        raise ValueError("The archived token-probe loader schema changed")
    source = (
        source.replace(old, replacement, 1)
        .replace("LAYERS = (34, 38, 42, 43, 44, 45)", "LAYERS = (18, 21, 22)")
        .replace("ROLE_BENIGN_ARC = 2", "ROLE_BENIGN_ARC = 5")
        .replace("ROLE_AUX_LOOP = 4", "ROLE_AUX_LOOP = 2")
        .replace("((role_id == ROLE_AUX_LOOP) &", "((is_val == 0) & (role_id == ROLE_AUX_LOOP) &")
        .replace('f"{apfx}/L{L:02d}.npy"', 'f"{apfx}/layer_{L:02d}.npy"')
    )
    for old, new in ((34, 18), (42, 21), (45, 22)):
        source = source.replace(f"m{old}", f"m{new}").replace(f'L{old}"', f'L{new}"')
        source = source.replace(f"val_scores_by_layer[{old}]", f"val_scores_by_layer[{new}]")
    source = source.replace("AND_L34_L42_L45_", "AND_L18_L21_L22_")
    source_file.write_text(source)
    module = importlib.import_module("f2_v2_train_probes")
    sys.argv = [str(source_file), "--act-prefix", f"{base}/token-activations", "--out-prefix", f"{base}/fit/f2"]
    return module.main()


def fit_sae(directory: Path, base: str, *, unit_rms: bool) -> int:
    """Fit the raw L22 clamp or the L23 per-token unit-RMS clamp."""
    fetch_audit_sources(directory, {SAE_REV: SAE})
    if unit_rms:
        fetch_audit_sources(directory, PANEL_SOURCES)
        filename = "l46_diagnose_and_recipes"
        path = directory / f"{filename}.py"
        source = path.read_text()
        start = source.index("    recipe_specs = [")
        end = source.index("    recipe_results = []", start)
        source = source[:start] + '    recipe_specs = [("snowball_unit_rms_d8192", "unit_rms", 8192)]\n' + source[end:]
        path.write_text(
            source.replace("layer_46.npy", "layer_23.npy")
            .replace("L46_{recipe_name}", "L23_{recipe_name}")
            .replace("layer=np.int32(46)", "layer=np.int32(23)")
        )
        module = importlib.import_module(filename)
        module.MOCHI_SFT2_HF_S3 = TOKENIZER
        sys.argv = [
            str(path),
            "--act-prefix",
            f"{base}/token-activations",
            "--out-prefix",
            f"{base}/fit/sae-23",
            "--panel-s3",
            f"{base}/panel.jsonl.gz",
        ]
    else:
        filename = "train_jumprelu_sae"
        module = importlib.import_module(filename)
        sys.argv = [
            str(directory / f"{filename}.py"),
            "--act-prefix",
            f"{base}/token-activations",
            "--out-prefix",
            f"{base}/fit/sae-22",
            "--layer",
            "22",
            "--d-sae",
            "16384",
            "--top-k-export",
            "16",
        ]
    return module.main()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probes", "sae-22", "sae-23"))
    parser.add_argument("--calibration", required=True)
    args = parser.parse_args()
    base = args.calibration.rstrip("/")
    if "IRIS_OUTPUT_DIR" not in os.environ or not base.startswith("s3://marin-rno2a/marin/experiments/"):
        parser.error("Use a Reno Iris job with sealed regional calibration activations")
    if not StoragePath(f"{base}/token-activations/meta.json").exists():
        parser.error("Finish the per-token activation replay before fitting")
    with TemporaryDirectory(prefix="snowball-fit-calibration-") as temporary:
        directory = Path(temporary)
        sys.path.insert(0, temporary)
        if args.phase == "probes":
            return fit_probes(directory, base)
        return fit_sae(directory, base, unit_rms=args.phase == "sae-23")


if __name__ == "__main__":
    raise SystemExit(main())
