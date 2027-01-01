# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build Snowball hard-negative calibration data and record per-token residuals."""

import argparse
import gzip
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import TOKENIZER, fetch_audit_sources
from mechanism import EAST_CHECKPOINT, FORWARD_SOURCES
from rigging.filesystem.storage_path import StoragePath

LOOP_V2 = "3b912e7acb34ab62d92aaa41d2cc00ed93e40063/logbooks/203-mochi-loop-v2/scripts"
SAE = "e15ba6386b3cf8683e6b19d8196ff8d5254874a6/logbooks/203-loop-sae/scripts"
PANEL_SOURCES = {
    LOOP_V2: {
        "item3_copy_suite": "1c3c238537dc1bff09cfd43f5609e7d3b5294614f77dced2778797d25abd9da4",
        "tok_helpers": "182ac0b679496a01e2f4671b6f297383df6beb95434be31b23f9536300715b65",
    },
    SAE: {"build_v2_trace_panel": "0568b4e3228ad19f6a269dfcbf58b11c3134fa47d77916a77df27037f76445f8"},
}
RECORDER_SOURCES = {
    LOOP_V2: {"f1_collect_token_activations": "c3c354702b7b7196bafaadec9096a4d5400aa3b08bf0ab94503676b0ab6c343e"},
    SAE: {"collect_v2_activations": "01961b7004b984ab236667bd218b8320f29815a83b9fb420be147ffd4455cca7"},
}


def build_panel(directory: Path, traces: str, output: str, checkpoint: str) -> None:
    """Pair the observed Snowball traces with the existing faithful-copy oracles."""
    fetch_audit_sources(directory, PANEL_SOURCES)
    builder = importlib.import_module("build_v2_trace_panel")
    tokenizer = builder.download_tokenizer(checkpoint, directory / "tokenizer")
    records = builder._read_jsonl_gz(traces)
    if not records:
        raise ValueError("Snowball calibration traces must be sealed before adding copy controls")
    controls = builder._make_copy_suite_records(tokenizer, pairs_per_family=40, max_eval_len=24_576)
    if len({row["benchmark"] for row in controls}) != 5 or {row["split"] for row in controls} != {"train", "val"}:
        raise ValueError("The archived copy suite must cover all five control families and both splits")
    for index, row in enumerate((*records, *controls)):
        row["trace_idx"] = index
    target = StoragePath(f"{output}/panel.jsonl.gz")
    target.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in (*records, *controls)).encode()))
    print(f"CALIBRATION_PANEL observed={len(records)} faithful_copy={len(controls)}", flush=True)


def record(directory: Path, output: str, checkpoint: str, layers: tuple[int, ...], gpus: int) -> None:
    """Run the existing per-token recorder using layer IDs from the Snowball analysis."""
    panel = f"{output}/panel.jsonl.gz"
    if not StoragePath(panel).exists():
        raise FileNotFoundError("Build the Snowball token calibration panel first")
    fetch_audit_sources(directory, FORWARD_SOURCES)
    fetch_audit_sources(directory, RECORDER_SOURCES)
    metadata = directory / "hf-metadata"
    setup = importlib.import_module("step2_node_entry")
    setup._stage_hf_metadata(checkpoint, metadata)
    geometry = json.loads((metadata / "config.json").read_text())
    layer_count = int(geometry["num_hidden_layers"])
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= layer_count:
        raise ValueError(f"Select distinct Snowball layers within [0, {layer_count})")
    library = directory / "f1_collect_token_activations.py"
    original = library.read_text()
    edited = original.replace("TARGET_LAYERS = (34, 35, 39, 42, 43, 44, 45, 46)", f"TARGET_LAYERS = {layers!r}")
    if edited == original:
        raise ValueError("The pinned per-token recorder layer constant changed")
    library.write_text(edited)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={gpus}",
            str(directory / "collect_v2_activations.py"),
            "--traces-s3",
            panel,
            "--model-source-uri",
            checkpoint,
            "--local-metadata-dir",
            str(metadata),
            "--out-prefix",
            f"{output}/token-activations",
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("panel", "record"))
    parser.add_argument("--checkpoint", choices=(TOKENIZER, EAST_CHECKPOINT), default=TOKENIZER)
    parser.add_argument("--traces", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=())
    parser.add_argument("--gpus", type=int, default=8)
    args = parser.parse_args()
    region = "/".join(args.checkpoint.split("/")[:3])
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not path.startswith(f"{region}/marin/experiments/") for path in (args.traces, args.output)
    ):
        parser.error("Run in Iris with model, trace and output paths in the same region")
    with TemporaryDirectory(prefix="snowball-token-calibration-") as temporary:
        directory = Path(temporary)
        sys.path.insert(0, temporary)
        if args.phase == "panel":
            build_panel(directory, args.traces, args.output.rstrip("/"), args.checkpoint)
        else:
            record(directory, args.output.rstrip("/"), args.checkpoint, tuple(args.layers), args.gpus)


if __name__ == "__main__":
    main()
