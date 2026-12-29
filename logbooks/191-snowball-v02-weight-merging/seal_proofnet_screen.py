# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Confirm provisional ProofNet skips against the sealed miniF2F compiler control."""

import json

from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.weight_merging.snowball_v02.followup_report import (
    EXPECTED,
    PROOFNET_SCREEN,
    candidate_score,
    run_index,
    sealed_runs,
)

FAMILY = "minif2f-compiler-avg8"
VARIANTS = ("lean-ties", "lean-serial-iso")


def main() -> None:
    """Publish the final comparison and keep the evidence used for the provisional decision."""
    configure_coreweave_s3()
    screen = conditional_object(PROOFNET_SCREEN)
    previous = screen.read()
    if previous is None:
        raise ValueError("The provisional ProofNet screen is missing")
    record = json.loads(previous.data)
    decisions = record["skips"]
    if set(decisions) != set(VARIANTS):
        raise ValueError("The ProofNet screen contains unexpected variants")

    control = sealed_runs(run_index("control"))[FAMILY]
    changed = False
    for variant in VARIANTS:
        location = sealed_runs(run_index(variant))[FAMILY]
        _, delta = candidate_score(FAMILY, location, control)
        decision = decisions[variant]
        if delta is None or delta.trials != EXPECTED[FAMILY] or delta.low > 0 or decision["one_reply"][1] > 0:
            raise ValueError(f"The sealed comparisons do not support skipping {variant}")
        compiler = [value * 100 for value in (delta.value, delta.low, delta.high)]
        if not decision["provisional"]:
            if decision["compiler"] != compiler or decision["paired_trials"] != delta.trials:
                raise ValueError(f"The sealed ProofNet screen disagrees with the compiler record for {variant}")
            continue
        decision["original_compiler_screen"] = {
            "compiler": decision["compiler"],
            "paired_trials": decision["paired_trials"],
            "provisional": True,
        }
        decision.update(compiler=compiler, paired_trials=delta.trials, provisional=False)
        changed = True

    if changed:
        screen.write((json.dumps(record, indent=2) + "\n").encode(), expected_version=previous.version)
        published = screen.read()
        if published is None or json.loads(published.data) != record:
            raise RuntimeError("The sealed ProofNet screen did not round-trip")
    for variant, decision in decisions.items():
        print(variant, decision["paired_trials"], *(f"{value:+.2f}" for value in decision["compiler"]))


if __name__ == "__main__":
    main()
