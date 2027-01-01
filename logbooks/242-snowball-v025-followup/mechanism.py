# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the matched Mochi intervention analysis at Snowball's model geometry."""

import argparse
import gzip
import importlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import BUCKET, CHECKPOINT, EVAL_ROOT, RUN_MANIFEST, SNAPPY, TOKENIZER, fetch_audit_sources
from rigging.filesystem.storage_path import StoragePath

MOCHI = "168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/scripts"
TRACE_SOURCES = {
    MOCHI: {"step1_build_trace_set": "b7c0796b4945e4e81282716c242221f17bfdbbcd73a41a38ae4a0345aa5291b2"},
    SNAPPY: {"loop_onset": "88eebdb4a42be9077d0ef65764f180ac6aeb82d5db19a54e5c32a7d67fd30858"},
}
FORWARD_SOURCES = {
    MOCHI: {
        "step2_megatron_forward": "4faf308ce0282bba00b5548067a4ca19ad9e8be079a845605d55f1c79a127e75",
        "step2_node_entry": "3ed9f7b96aaea1b4d8820b33400de02933cc0a65bbeb58d8839ceb77c6c3e605",
    }
}
RANK_SOURCES = {
    MOCHI: {
        "step3_analyze": "7eb523ed18d0318f5766c63226744f82af53b2d3aeca17fa1dbb6dc45b59e82f",
        "step4_scan_ov_24_47": "00e3b8f3b2a9ab2c0a795be05142deea46ce96f47ef292a48eccfc3e94ab72f6",
        "step4_edit_checkpoint": "60606fba949f66a0ddf00f710c8d2056de9fcc9b24f7b8556a73db80fa5c0ab4",
    },
}
HF_MODEL = TOKENIZER
EAST_CHECKPOINT = HF_MODEL.replace("s3://marin-rno2a/", "s3://marin-us-east-08a/", 1)


def traces(tool_dir: Path, output: str, audit_output: str, *, exact_only: bool) -> int:
    """Use the archived matched-pair builder and the frozen judge's rambling labels."""
    verdicts = f"{audit_output}/stage2/verdicts_{CHECKPOINT}.jsonl.gz"
    if exact_only:
        empty_verdicts = tool_dir / "exact-only.jsonl.gz"
        empty_verdicts.write_bytes(gzip.compress(b""))
        verdicts = str(empty_verdicts)
    elif not StoragePath(f"{audit_output}/stage3/final_report_v2.json").exists():
        raise FileNotFoundError("The frozen judge must finish before using its labels in mechanism traces")
    fetch_audit_sources(tool_dir, TRACE_SOURCES)
    source_file = tool_dir / "step1_build_trace_set.py"
    source = source_file.read_text()
    legacy_uid = 'f"mochi_sft2|'
    if source.count(legacy_uid) != 2:
        raise ValueError("The archived trace builder's candidate and verdict key format changed")
    source_file.write_text(source.replace(legacy_uid, f'f"{CHECKPOINT}|'))
    builder = importlib.import_module("step1_build_trace_set")
    run_ids = json.loads(RUN_MANIFEST.read_text())
    builder.SFT2_CHAT_RUNS = {family: run_ids[family] for family in builder.SFT2_CHAT_RUNS}
    builder.EVAL_ROOT = EVAL_ROOT
    builder.MOCHI_SFT2_HF_S3 = TOKENIZER
    builder.STAGE2_VERDICTS_S3 = verdicts
    sys.argv = [str(tool_dir / "step1_build_trace_set.py"), "--out-prefix", f"{output}/traces"]
    return builder.main()


def forward(tool_dir: Path, output: str, trace_uri: str, checkpoint: str, gpus: int, max_traces: int) -> int:
    """Run the original head and residual recorder with Snowball tensor dimensions."""
    if not StoragePath(trace_uri).exists():
        raise FileNotFoundError("The matched trace set must exist before the Megatron forward pass")
    fetch_audit_sources(tool_dir, FORWARD_SOURCES)
    setup = importlib.import_module("step2_node_entry")
    metadata = tool_dir / "hf-metadata"
    setup._stage_hf_metadata(checkpoint, metadata)
    geometry = json.loads((metadata / "config.json").read_text())
    if geometry["model_type"] != "grug_moe":
        raise ValueError("The published recorder requires a Grug MoE checkpoint")
    recorder = tool_dir / "step2_megatron_forward.py"
    original = recorder.read_text()
    layer_count = int(geometry["num_hidden_layers"])
    hidden_size = int(geometry["hidden_size"])
    # Record all 26 layers. Their residual windows still occupy less space than Mochi's 16 wide layers.
    source = original.replace(
        "RESIDUAL_LAYERS = (0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 44, 45, 46, 47)",
        f"RESIDUAL_LAYERS = tuple(range({layer_count}))",
    ).replace("len(RESIDUAL_LAYERS), 6144)", f"len(RESIDUAL_LAYERS), {hidden_size})")
    if source == original or "len(RESIDUAL_LAYERS), 6144)" in source:
        raise ValueError("The pinned forward recorder's tensor geometry could not be adapted")
    recorder.write_text(source)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={gpus}",
            str(recorder),
            "--traces-s3",
            trace_uri,
            "--model-source-uri",
            checkpoint,
            "--local-metadata-dir",
            str(metadata),
            "--out-prefix",
            f"{output}/activations",
            "--max-traces",
            str(max_traces),
        ],
        check=True,
    )
    return 0


def rank(tool_dir: Path, output: str, checkpoint: str) -> int:
    """Rank activation probes and OV signs using the archived statistics."""
    fetch_audit_sources(tool_dir, RANK_SOURCES)
    analyze = importlib.import_module("step3_analyze")
    activations = f"{output}/activations"
    sys.argv = [
        str(tool_dir / "step3_analyze.py"),
        "--in-prefix",
        activations,
        "--out-prefix",
        f"{output}/analysis",
    ]
    if result := analyze.main():
        return result

    # Read the layer roles from the checkpoint geometry instead of using Mochi's last layer index.
    geometry = json.loads(StoragePath(f"{checkpoint}/config.json").read_bytes())
    layer_count, global_every = int(geometry["num_hidden_layers"]), int(geometry["global_every"])
    scanner_path = tool_dir / "step4_scan_ov_24_47.py"
    source = scanner_path.read_text().replace(
        "((L + 1) % 4 == 0) or (L == 47)",
        f"((L + 1) % {global_every} == 0) or (L == {layer_count - 1})",
    )
    source = source.replace("L24..47", f"L0..{layer_count - 1}")
    scanner_path.write_text(source)
    ov = importlib.import_module("step4_scan_ov_24_47")
    ov.SRC_S3, ov.ACT_S3, ov.LAYERS = checkpoint, activations, tuple(range(layer_count))
    log = tool_dir / "ov-scan.log"
    with log.open("w") as stream, redirect_stdout(stream):
        if result := ov.main():
            return result
    payload = log.read_text().split("OV_SCAN_JSON_BEGIN\n", 1)[1].split("\nOV_SCAN_JSON_END", 1)[0]
    json.loads(payload)
    StoragePath(f"{output}/analysis/ov-scan.json").write_text(payload)
    (Path(os.environ["IRIS_OUTPUT_DIR"]) / "ov-scan.json").write_text(payload)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("traces", "forward", "rank"))
    parser.add_argument("--audit-output", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--checkpoint", choices=(HF_MODEL, EAST_CHECKPOINT), default=HF_MODEL)
    parser.add_argument("--trace-set", help="Reuse a frozen trace set from a separately versioned regional run")
    parser.add_argument("--exact-only", action="store_true", help="Build an exact-loop calibration trace set")
    args = parser.parse_args()
    output, audit_output = args.output.rstrip("/"), args.audit_output.rstrip("/")
    trace_set = args.trace_set or f"{output}/traces/trace_set.jsonl.gz"
    regional_bucket = "/".join(args.checkpoint.split("/")[:3])
    if not audit_output.startswith(f"{BUCKET}/marin/experiments/"):
        parser.error("Use the sealed Reno audit output")
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not prefix.startswith(f"{regional_bucket}/marin/experiments/") for prefix in (output, trace_set)
    ):
        parser.error("Run in Iris with trace, model and activation paths in the same region")
    if args.phase == "traces" and args.checkpoint != HF_MODEL:
        parser.error("Build calibration traces in the sealed evaluation archive's Reno region")
    with TemporaryDirectory(prefix="snowball-loop-mechanism-") as tmp:
        sys.path.insert(0, tmp)
        if args.phase == "traces":
            return traces(Path(tmp), output, audit_output, exact_only=args.exact_only)
        if args.phase == "forward":
            return forward(Path(tmp), output, trace_set, args.checkpoint, args.gpus, args.max_traces)
        return rank(Path(tmp), output, args.checkpoint)


if __name__ == "__main__":
    raise SystemExit(main())
