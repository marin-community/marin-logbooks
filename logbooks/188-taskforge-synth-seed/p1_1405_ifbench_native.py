# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the two IFBench namespaces whose old direct prompts failed family fit."""

import json
import sys
from hashlib import sha256

from p1_decon import read
from p1_direct_materialization import DirectInput, publish_acceptances, run_materialization
from p1_ifbench_direct import verified_instruction_task
from p1_screened_status import effective_slots
from rigging.filesystem.storage_path import StoragePath
from taskforge.driver import WORKPIECE, input_key


def main():
    root, runtime = StoragePath(sys.argv[1]), sys.argv[2]
    pilot = root / "p1/fresh-v11"
    family = "ifbench"
    base = pilot / "direct-materialization" / family
    prior = read(base / "scale-rno-instruction-reserve/receipt.json")
    effective = effective_slots(pilot / "chat")
    inputs = []
    for row in prior["items"]:
        if row["stratum"] not in {"letters", "new"}:
            continue
        previous = effective.get(row["original_status"], {})
        if previous.get("replacement_status") != row["prior_status"] or previous.get("final_digest"):
            continue
        old = WORKPIECE.validate_json(StoragePath(row["workpiece"]).read_bytes())
        evidence = old.evidence_for(old.submission)
        if (
            not evidence
            or not evidence.quality
            or not any(
                finding.rule == "family_misfit" for check in evidence.quality.checks for finding in check.findings
            )
        ):
            continue
        payload = StoragePath(row["seed_evidence"]).read_bytes()
        if sha256(payload).hexdigest() != row["seed_sha256"]:
            raise ValueError("The screened IFBench namespace seed changed")
        task, controls = verified_instruction_task(input_key(row["proposal"]).name, json.loads(payload))
        inputs.append(
            DirectInput(
                row["key"],
                row["original_status"],
                row["proposal"],
                row["prior_status"],
                row["seed_evidence"],
                row["seed_sha256"],
                row["stratum"],
                task,
                controls,
            )
        )
    if not inputs:
        print("P1_1405_IFBENCH_NO_ELIGIBLE_REPLAY", flush=True)
        return
    output = base / "validity-native-1405"
    run_materialization(
        root,
        output,
        runtime,
        family,
        spare_slots=2,
        resume_held="--resume-held" in sys.argv[3:],
        refill_inputs=tuple(inputs),
    )
    print("P1_1405_IFBENCH_NATIVE_PUBLISHED", publish_acceptances(pilot, output / "receipt.json", runtime), flush=True)


if __name__ == "__main__":
    main()
