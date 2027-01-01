# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the published Mochi audit on the sealed Snowball v0.25 archives."""

import argparse
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import BUCKET, CHECKPOINT, EVAL_ROOT, RUN_MANIFEST, TOKENIZER, fetch_audit_sources
from evalrecords.records import RunStatus, read_record
from rigging.filesystem.storage_path import StoragePath


def pinned_runs(benchmarks: tuple[str, ...]) -> dict[tuple[str, str], dict[str, str]]:
    """Resolve the exact sealed records listed in the published manifest."""
    manifest = json.loads(RUN_MANIFEST.read_text())
    if set(manifest) != set(benchmarks):
        raise ValueError("Run manifest does not cover the audit benchmark set")
    runs = {}
    for benchmark, run_id in sorted(manifest.items()):
        run_dir = f"{EVAL_ROOT}/{run_id}"
        record = read_record(f"{run_dir}/record.json")
        if record.status != RunStatus.SUCCEEDED or not record.results_path:
            raise ValueError(f"Missing sealed rollouts for {benchmark}")
        if not record.results_path.startswith(f"{BUCKET}/"):
            raise ValueError(f"Rollouts are outside the regional bucket for {benchmark}")
        runs[CHECKPOINT, benchmark] = {
            "checkpoint": CHECKPOINT,
            "benchmark": benchmark,
            "run_id": run_id,
            "results_path": record.results_path,
        }
    return runs


def census(output: str, directory: Path) -> int:
    """Run the cheap-signal census, sample the judge panel, and score exact repetition."""
    audit = importlib.import_module("stage1_cheap_and_sample")
    audit.EVAL_ROOT = EVAL_ROOT
    audit.OUT_S3_PREFIX = f"{output}/stage1"
    audit.CHECKPOINTS = {CHECKPOINT: ("sv02m-m1-d", "together-sv02m-m1-d")}
    runs = pinned_runs(audit.EVALS)

    def discover_runs():
        return runs, []

    audit.discover_canonical_runs = discover_runs
    if result := audit.main():
        return result

    strict = importlib.import_module("audit_strict198_stage")
    tokenizer = strict.download_tokenizer(TOKENIZER, directory / "tokenizer")
    report = {}
    for (_, benchmark), run in runs.items():
        category = "agent" if benchmark in strict.AGENT_6 else "chat"
        family, _ = strict._scan_family(benchmark, f"{EVAL_ROOT}/{run['run_id']}", category, tokenizer)
        if family["n_scored"] <= 0:
            raise ValueError(f"No scored strict-loop traces for {benchmark}")
        report[benchmark] = family
    summary = {"families": report}
    payload = json.dumps(summary, indent=2)
    StoragePath(f"{output}/strict198.json").write_text(payload)
    (Path(os.environ["IRIS_OUTPUT_DIR"]) / "strict198.json").write_text(payload)
    return 0


def judge(output: str, census_output: str) -> int:
    """Run the frozen R9+G1 judge and the original stratified reducer."""
    judge_audit = importlib.import_module("stage2_llm_judge")
    judge_audit.STAGE1_S3_PREFIX = f"{census_output}/stage1"
    judge_audit.STAGE2_S3_PREFIX = f"{output}/stage2"
    if result := asyncio.run(judge_audit.run_checkpoint(CHECKPOINT, 24)):
        return result

    aggregate = importlib.import_module("stage3_aggregate")
    aggregate.CHECKPOINT_ORDER = (CHECKPOINT,)
    aggregate.STAGE1_S3_PREFIX = f"{census_output}/stage1"
    aggregate.STAGE2_S3_PREFIX = f"{output}/stage2"
    aggregate.STAGE3_S3_PREFIX = f"{output}/stage3"
    return aggregate.main()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("census", "judge"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--census-output", help="Reuse the stage-1 panel from a separately versioned run")
    args = parser.parse_args()
    output = args.output.rstrip("/")
    census_output = (args.census_output or output).rstrip("/")
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not prefix.startswith(f"{BUCKET}/marin/experiments/") for prefix in (output, census_output)
    ):
        parser.error("Run in Iris with a Reno experiment output prefix")
    with TemporaryDirectory(prefix="snowball-loop-audit-") as tmp:
        directory = Path(tmp)
        fetch_audit_sources(directory)
        sys.path.insert(0, tmp)
        return census(output, directory) if args.phase == "census" else judge(output, census_output)


if __name__ == "__main__":
    raise SystemExit(main())
