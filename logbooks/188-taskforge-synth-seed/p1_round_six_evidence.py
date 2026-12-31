# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind blinded Round 6 findings and controls to the verified V9 bytes."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_round_six import AFFECTED_JUDGES, V8_SHA, probe_passed
from rigging.filesystem.storage_path import StoragePath
from verifyit.spec import Mode, spec_from_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("dispositions", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    audit = args.p1 / "human-audit"
    raw = (audit / "review-bundle-v9.json").read_bytes()
    receipt = read(audit / "review-bundle-v9-receipt.json")
    digest = sha256(raw).hexdigest()
    selection = read(args.dispositions)
    if digest != receipt["sha256"] or selection["packet_sha256"] != V8_SHA:
        raise ValueError("The Round 6 report must match both exact packet versions")
    rows = json.loads(raw)
    by_id = {row["blinded_id"]: row for row in rows}
    if by_id.keys() & selection["item_findings"].keys():
        raise ValueError("A reviewed withdrawal reappeared in V9")
    if len(rows) + len(selection["item_findings"]) != 465:
        raise ValueError("V9 and its withdrawals must exhaust V8")
    controls = Counter()
    displays, refs, workspace = {}, {}, {}
    fit_shipped = Counter()
    for identifier, row in by_id.items():
        family = row["family"]
        grade_summary = row["grader_summary"]
        checker, settings = grade_summary["checker"], grade_summary["settings"]
        bound = row["control_receipt"]
        spec = spec_from_table({"mode": checker, **settings})
        if checker == Mode.MATH:
            probes = {probe["probe"]: probe["reward"] for probe in bound["closed_form_probes"]}
            if probes.get("restated_display") != 1 or probes.get("competing_restated_display") != 0:
                raise ValueError("A strict math item lacks both display controls")
            displays[identifier] = probes
            controls.update(
                key
                for key in probes
                if key in {
                    "restated_display",
                    "competing_restated_display",
                    "equivalent_display",
                    "unicode_degrees",
                    "expanded_power_of_sixteen",
                    "expanded_power_of_four",
                }
            )
        if family in AFFECTED_JUDGES:
            replays = [probe for probe in bound["judge_probes"] if probe["probe"].startswith("two_options_")]
            if len(replays) != 6 or not all(probe_passed(probe) for probe in replays):
                raise ValueError("A shipped judge item lacks six passing option controls")
        if family == "simpleqa-verified":
            answers = settings["references"]
            if tuple(answers) != spec.exact_gate_answers or any(alias.startswith("[") for alias in answers):
                raise ValueError("The runtime specification must carry flat factual references")
            refs[identifier] = {
                "alias_count": len(answers),
                "runtime_matches_visible_aliases": answers == grade_summary["judge_spec"]["reference_answers"],
                "independent_reference_reward": next(
                    (
                        probe["reward"]
                        for probe in bound["judge_probes"]
                        if probe["probe"] == "round_six_independent_reference"
                    ),
                    None,
                ),
            }
        if family in {"tb2", "ot-tblite"}:
            workspace[identifier] = bound["workspace_probes"]
        if row.get("hardening") and not row["hardening"]["reverted"]:
            if row["family_fit"]["status"] != "pass":
                raise ValueError("A hardened V9 item must have a passing fit receipt")
            fit_shipped[family] += 1
    annex = {
        "packet_sha256": digest,
        "items": len(rows),
        "families": receipt["families"],
        "withdrawals": selection["item_findings"],
        "physics_rederivation": selection["physics_rederivation"],
        "two_option_replays": selection["two_option_replays"],
        "strict_math": displays,
        "no_document": selection["no_document"],
        "round_six_family_fit": selection["family_fit"],
        "shipped_hardening": {
            identifier: row["family_fit"]
            for identifier, row in by_id.items()
            if row.get("hardening") and not row["hardening"]["reverted"]
        },
        "simpleqa_runtime_aliases": refs,
        "workspace": workspace,
    }
    if args.output.exists() and read(args.output) != annex:
        raise ValueError("V9 evidence is immutable")
    write(args.output, annex)
    date_id = "977e71aac9754485"
    date = by_id.get(date_id)
    date_example = date["grader_summary"]["settings"]["references"] if date else None
    print(
        "R6_EVIDENCE",
        json.dumps(
            {
                "sha256": digest,
                "items": len(rows),
                "math_controls": controls,
                "judge_repeats": sum(len(item["probes"]) for item in selection["two_option_replays"].values()),
                "fit_all": len(selection["family_fit"]),
                "fit_shipped": dict(fit_shipped),
                "fit_new_shipped": sum(identifier in by_id for identifier in selection["family_fit"]),
                "flat_date_example": date_example,
                "simpleqa": refs,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
