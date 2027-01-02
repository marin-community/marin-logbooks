# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the published Mochi audit on the sealed Snowball v0.25 archives."""

import argparse
import asyncio
import gzip
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import BUCKET, CHECKPOINT, EVAL_ROOT, RUN_MANIFEST, TOKENIZER, fetch_audit_sources
from evalrecords.records import RunStatus, read_record
from rigging.filesystem.storage_path import StoragePath

CANONICAL_CW_EVAL_ROOT = "s3://marin-us-east-02a/marin/evals"
REGRESSION_PROBES = (
    "arc-agi-2",
    "ds-1000",
    "genomeqa",
    "gpqa-diamond",
    "ifbench",
    "livecodebench",
    "ot-tblite",
    "pdbthink",
    "physics-verified",
    "simpleqa-verified",
)
PROBE_TOKEN_CAPS = {"ds-1000": 32768, "ot-tblite": 32768, "genomeqa": 65536}


def pinned_runs(
    benchmarks: tuple[str, ...], *, manifest: dict[str, str], eval_root: str
) -> dict[tuple[str, str], dict[str, str]]:
    """Resolve the exact sealed records listed in the published manifest."""
    if set(manifest) != set(benchmarks):
        raise ValueError("Run manifest does not cover the audit benchmark set")
    runs = {}
    for benchmark, run_id in sorted(manifest.items()):
        if Path(run_id).name != run_id:
            raise ValueError(f"Run manifest uses an invalid record ID for {benchmark}")
        run_dir = f"{eval_root}/{run_id}"
        record = read_record(f"{run_dir}/record.json")
        if record.status != RunStatus.SUCCEEDED or not record.results_path:
            raise ValueError(f"Missing sealed rollouts for {benchmark}")
        result_scope = f"{BUCKET}/" if eval_root == EVAL_ROOT else f"{run_dir}/"
        if not record.results_path.startswith(result_scope) or "/private/" in record.results_path:
            raise ValueError(f"Rollouts are outside the pinned public evaluation record for {benchmark}")
        runs[CHECKPOINT, benchmark] = {
            "checkpoint": CHECKPOINT,
            "benchmark": benchmark,
            "run_id": run_id,
            "results_path": record.results_path,
        }
    return runs


def prepare_paired_reader(directory: Path, baseline: str) -> None:
    """Bind the archived sampling cell to the baseline's frozen trial IDs and stratum weights."""
    path = StoragePath(f"{baseline}/stage1/judge_inputs_{CHECKPOINT}.jsonl.gz")
    by_family = {}
    for line in gzip.decompress(path.read_bytes()).splitlines():
        row = json.loads(line)
        by_family.setdefault(row["benchmark"], {})[row["uid"]] = (
            row["stratum"],
            row["stratum_N"],
            row["stratum_n"],
            row["task_id"],
        )
    if len(by_family) != 23 or sum(map(len, by_family.values())) != 690:
        raise ValueError("Paired judging requires the original 690-trial, 23-family panel")
    reader = directory / "stage1_cheap_and_sample.py"
    source = reader.read_text()
    marker = "    sampled_judge_records: list[dict[str, Any]] = []\n"
    start = source.index(marker)
    old = source[start : source.index("        for t in chosen:\n", start)]
    patched = """    sampled_judge_records: list[dict[str, Any]] = []
    baseline_pairs = BASELINE_PAIRS[ev]
    aligned = {trial["uid"]: trial for trial in trials if trial["uid"] in baseline_pairs}
    if any(trial["task_id"] != baseline_pairs[uid][3] for uid, trial in aligned.items()):
        raise ValueError(f"{ev}: a frozen judge trial has a different task ID")
    stratum_sizes = dict.fromkeys(("L", "F", "P"), 0)
    quotas = dict.fromkeys(("L", "F", "P"), 0)
    for stratum, size, quota, _ in baseline_pairs.values():
        stratum_sizes[stratum] = size
        quotas[stratum] = quota
    for s in ("L", "F", "P"):
        chosen = [
            aligned[uid] for uid, pair in baseline_pairs.items()
            if pair[0] == s and uid in aligned
        ]
"""
    reader.write_text(source.replace(old, patched, 1) + f"\nBASELINE_PAIRS = {by_family!r}\n")


def census(output: str, directory: Path, *, manifest: dict[str, str], eval_root: str) -> int:
    """Run the cheap-signal census, sample the judge panel, and score exact repetition."""
    audit = importlib.import_module("stage1_cheap_and_sample")
    audit.EVAL_ROOT = eval_root
    audit.OUT_S3_PREFIX = f"{output}/stage1"
    audit.CHECKPOINTS = {CHECKPOINT: ("sv02m-m1-d", "together-sv02m-m1-d")}
    runs = pinned_runs(audit.EVALS, manifest=manifest, eval_root=eval_root)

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
        family, _ = strict._scan_family(benchmark, f"{eval_root}/{run['run_id']}", category, tokenizer)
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


def pair_regression_runs(audit, tokenizer, benchmarks: dict, edited_arms: list[str]) -> dict:
    """Compare exact task IDs and repeat numbers across different run dataset digests."""
    scan_cache = {}
    for benchmark, spec in benchmarks.items():
        for run in spec["runs"].values():
            scan = audit._scan_run(tokenizer, run, benchmark, spec["cap"])
            items = {}
            for key, row in scan["items"].items():
                repeat = key.rsplit("|", 1)[1]
                task_id = row["task_id"]
                pair_key = f"{task_id}|{repeat}"
                if pair_key in items:
                    raise ValueError(f"{benchmark}: duplicate task and repeat in {run}")
                items[pair_key] = {**row, "item_key": pair_key, "cluster_key": task_id}
            scan_cache[run, benchmark] = {**scan, "items": items}
    return audit._compare_group(
        tokenizer,
        {
            "group": "snowball-v025-december-probes",
            "baseline_arm": "baseline",
            "edited_arms": edited_arms,
            "benchmarks": benchmarks,
        },
        scan_cache=scan_cache,
    )["results"]


def regressions(output: str, directory: Path, manifest: dict[str, str], eval_root: str) -> int:
    """Reuse Mochi's paired, question-clustered regression audit on the December probes."""
    audit = importlib.import_module("audit_arms")
    token_tools = importlib.import_module("tok_helpers")
    baseline = json.loads(RUN_MANIFEST.read_text())
    pinned_runs(tuple(baseline), manifest=manifest, eval_root=eval_root)
    tokenizer = token_tools.download_tokenizer(TOKENIZER, directory / "tokenizer")
    comparison = pair_regression_runs(
        audit,
        tokenizer,
        {
            name: {
                "runs": {"baseline": f"{EVAL_ROOT}/{baseline[name]}", "variant": f"{eval_root}/{manifest[name]}"},
                "cap": PROBE_TOKEN_CAPS.get(name, 131072),
            }
            for name in REGRESSION_PROBES
        },
        ["variant"],
    )["variant"]
    probes = comparison["per_benchmark"]
    if set(probes) != set(REGRESSION_PROBES):
        raise ValueError("A Mochi regression probe has no matched December trials")
    summary = {name: {key: probes[name][key] for key in ("n_paired", "primary_boot", "paired_flips")} for name in probes}
    StoragePath(f"{output}/paired-regressions.json").write_text(json.dumps(summary, indent=2))
    print("SNOWBALL_REGRESSION_PROBES", json.dumps(summary, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("census", "judge", "regressions"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--census-output", help="Reuse the stage-1 panel from a separately versioned run")
    parser.add_argument("--variant-runs", help="Explicit public run manifest for all 23 variant benchmarks")
    parser.add_argument("--eval-root", default=EVAL_ROOT)
    parser.add_argument("--paired-baseline", help="Frozen original v0.25 audit used for matched variant judging")
    args = parser.parse_args()
    output = args.output.rstrip("/")
    census_output = (args.census_output or output).rstrip("/")
    eval_root = args.eval_root.rstrip("/")
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not prefix.startswith(f"{BUCKET}/marin/experiments/") or "/private/" in prefix
        for prefix in (
            output,
            census_output,
            *(p for p in (args.variant_runs, args.paired_baseline) if p),
        )
    ):
        parser.error("Run in Iris with public Reno experiment prefixes")
    if args.phase == "census" and bool(args.variant_runs) != bool(args.paired_baseline):
        parser.error("Variant audits require both a public release manifest and the original matched panel")
    if eval_root != EVAL_ROOT and not (args.variant_runs and eval_root == CANONICAL_CW_EVAL_ROOT):
        parser.error("Use the sealed baseline records or the canonical public CoreWeave variant records")
    with TemporaryDirectory(prefix="snowball-loop-audit-") as tmp:
        directory = Path(tmp)
        fetch_audit_sources(directory)
        sys.path.insert(0, tmp)
        if args.phase == "judge":
            return judge(output, census_output)
        manifest_path = StoragePath(args.variant_runs) if args.variant_runs else RUN_MANIFEST
        manifest = json.loads(manifest_path.read_text())
        if args.phase == "regressions":
            if not args.variant_runs:
                parser.error("Regression probes require a sealed variant manifest")
            return regressions(output, directory, manifest, eval_root)
        if args.paired_baseline:
            prepare_paired_reader(directory, args.paired_baseline.rstrip("/"))
        return census(output, directory, manifest=manifest, eval_root=eval_root)


if __name__ == "__main__":
    raise SystemExit(main())
