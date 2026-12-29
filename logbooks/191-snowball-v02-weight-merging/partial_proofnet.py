# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze and score the December 29 ProofNet screen from archived terminal trials."""

import json
import math
from dataclasses import asdict

from evalrecords.rollout_results import benchmark_scores, terminal_attempts
from finestore.layout import FineStoreLayout, HeadMetadata
from finestore.reader import ReadView
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.weight_merging.snowball_v02.followup_report import EXPECTED, PROOFNET_FAMILY, run_index
from experiments.weight_merging.snowball_v02.lean_protocol import RECORDS
from experiments.weight_merging.snowball_v02.report import bootstrap

VARIANTS = (
    "control",
    "lean-025",
    "lean-050",
    "lean-100",
    "lean-ties",
    "lean-routed",
    "lean-adaptive-100",
    "lean-adaptive-125",
    "lean-adaptive-08",
    "lean-serial-iso",
)
SKIPPED = {"lean-ties", "lean-serial-iso"}
OUTPUT = prefix_join(RECORDS, "proofnet-partial-20261229.json")


def main() -> None:
    """Publish the partial scores with the FineStore commit for each stopped run."""
    configure_coreweave_s3()
    output = conditional_object(OUTPUT)
    prior = output.read()
    existing = json.loads(prior.data) if prior is not None else None
    expected = EXPECTED[PROOFNET_FAMILY]
    baseline = None
    protocol = None
    rows = {}
    for variant in VARIANTS:
        prefix, run = run_index(variant)[PROOFNET_FAMILY]
        if prefix != RECORDS:
            raise ValueError(f"Unexpected record prefix for {variant}")
        results = prefix_join(prefix, f"{run}/results")
        if existing is None:
            head = HeadMetadata.model_validate_json(StoragePath(FineStoreLayout(results).head_path).read_bytes())
            commit = head.commit_id
        else:
            previous_row = existing["variants"][variant]
            if previous_row["run_id"] != run or previous_row["archive"] != results:
                raise ValueError(f"Run identity changed for {variant}")
            commit = previous_row["commit"]
        archive = ReadView.at(results, commit)
        (score,) = benchmark_scores(archive, include_trials=True).values()
        trials = score.primary_trials
        if (
            not trials
            or score.coverage.n_benchmark != expected
            or score.coverage.n_scored != len(trials)
            or len(trials) >= expected
        ):
            raise ValueError(f"Unexpected partial coverage for {variant}")
        attempts = terminal_attempts(archive, columns=("dataset", "source_row", "trial", "retry", "phase", "outcome"))
        graded = sum(attempts[key]["outcome"] == "graded" for key in trials)
        absolute = bootstrap(trials, None)
        if not math.isclose(absolute.value, score.metrics[score.protocol.primary_metric], abs_tol=1e-10):
            raise ValueError(f"Partial score disagrees with the archive metric for {variant}")
        if variant == "control":
            baseline = trials
            protocol = score.protocol
            paired = None
        else:
            if baseline is None or score.protocol != protocol:
                raise ValueError(f"Partial run protocol differs for {variant}")
            paired = bootstrap(trials, baseline)
        rows[variant] = {
            "run_id": run,
            "archive": results,
            "commit": commit,
            "graded": graded,
            "scored": len(trials),
            "score": asdict(absolute),
            "paired_vs_control": asdict(paired) if paired is not None else None,
            "previously_skipped": variant in SKIPPED,
        }

    result = {"family": PROOFNET_FAMILY, "expected_trials": expected, "partial": True, "variants": rows}
    if existing is None:
        output.write((json.dumps(result, indent=2) + "\n").encode(), expected_version=None)
    elif existing != result:
        raise ValueError("The pinned partial ProofNet scores differ from the published screen")
    published = output.read()
    if published is None or json.loads(published.data) != result:
        raise RuntimeError("The partial ProofNet result did not round-trip")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
