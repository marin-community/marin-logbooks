# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the published Mochi audit on the sealed Snowball v0.25 archives."""

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from evalrecords.records import RunStatus, read_record
from rigging.filesystem.storage_path import StoragePath

CHECKPOINT = "snowball_v025"
BUCKET = "s3://marin-rno2a"
EVAL_ROOT = f"{BUCKET}/marin/experiments/snowball-v02-merge-20261226/m1-d-full-december"
TOKENIZER = f"{BUCKET}/marin/checkpoints/snowball/v02-merge-20261226/m1-d"
RUN_MANIFEST = Path(__file__).with_name("december-m1d-runs.json")
RAW_LOGBOOKS = "https://raw.githubusercontent.com/marin-community/marin-logbooks"
AUDIT_115 = "4d6609db2c6996013ee98d8a1c6c182b8c776a7d/logbooks/115-mochi-loop-audit/scripts"
SNAPPY = "f15e194ad9895aa2b8c7aeb68d8f0c01f8c5d935/logbooks/203-loop-regress/scripts"
ARCHIVED_SCRIPTS = {
    AUDIT_115: {
        "stage1_cheap_and_sample": "71268d8c945dbd6fd923c002aa047a76a4fcc9aa7aa272fb3dd7135249474797",
        "stage2_llm_judge": "9edcb8063059ddb7cf5e2af920f9e3f883e6f9ca1909092e3fb87f040dd8cce2",
        "stage3_aggregate": "6fc8f00e43d1e1e0a43c7cc6537188597499ab38f79c4cdf76eb3c8cc30c6f3f",
    },
    SNAPPY: {
        "audit_strict198_stage": "c923e17df880b5fc7863fa1e1be3a728af2d70af460d5ae7e480ff4158de5bb8",
        "loop_onset": "88eebdb4a42be9077d0ef65764f180ac6aeb82d5db19a54e5c32a7d67fd30858",
        "tok_helpers": "182ac0b679496a01e2f4671b6f297383df6beb95434be31b23f9536300715b65",
        "audit_arms": "3a7be9d6eadb296a8058d99bfda0f8a893c722e990646b4d46de1e37716caf64",
        "audit_mxfp8_23fam": "ff923ec37afed2f965513a78d0617c48d6175bbacefb8d75b063ef83aa778b03",
        "detectors_3way": "4962f42344d9cd99ac40f47a26ffb2ff8e847ab47644d8e0433a72009c245aff",
    },
}


def fetch_audit_sources(directory: Path, sources: dict[str, dict[str, str]] = ARCHIVED_SCRIPTS) -> None:
    """Fetch and verify the small, immutable upstream scripts."""
    for root, scripts in sources.items():
        for script, digest in scripts.items():
            filename = f"{script}.py"
            with urlopen(f"{RAW_LOGBOOKS}/{root}/{filename}", timeout=30) as response:
                source = response.read(128 * 1024)
            if hashlib.sha256(source).hexdigest() != digest:
                raise ValueError(f"Archived script checksum mismatch for {filename}")
            (directory / filename).write_bytes(source)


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
