# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write a blinded, per-item Round 7 annex for an exact V10 readback."""

import argparse
import json
from collections import Counter
from hashlib import sha256

from p1_decon import read, write
from p1_longbench_blind import V9_SHA
from p1_round_seven import ORACLE_MINIMUM, blind_admitted
from rigging.filesystem.storage_path import StoragePath
from verifyit.spec import Mode, spec_from_table

MATH_CONTROLS = {
    "derivation_then_final": 1.0,
    "derivation_then_boxed": 1.0,
    "derivation_then_bracket_display": 1.0,
    "restated_in_other_words": 1.0,
    "competing_value_before_conclusion": 0.0,
    "competing_value_after_conclusion": 0.0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("dispositions", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    audit = args.p1 / "human-audit"
    raw = (audit / "review-bundle-v10.json").read_bytes()
    receipt = read(audit / "review-bundle-v10-receipt.json")
    selection = read(args.dispositions)
    digest = sha256(raw).hexdigest()
    if digest != receipt["sha256"] or selection["packet_sha256"] != V9_SHA:
        raise ValueError("Evidence differs from its sealed packet")
    rows = json.loads(raw)
    kept = {row["blinded_id"] for row in rows}
    if kept.intersection(selection["findings"]) or len(kept) + len(selection["findings"]) != 418:
        raise ValueError("V10 and its withdrawals do not partition V9")
    math, ifbench, stdio = {}, {}, {}
    reference_scores, blind_scores, hedge_gates = Counter(), Counter(), Counter()
    for row in rows:
        identifier = row["blinded_id"]
        summary = row["grader_summary"]
        checker = summary["checker"]
        spec_from_table({"mode": checker, **summary["settings"]})
        if checker == Mode.MATH:
            all_probes = {probe["probe"]: probe for probe in row["control_receipt"]["closed_form_probes"]}
            result = {key: all_probes[key] for key in MATH_CONTROLS}
            if any(result[key]["reward"] != reward for key, reward in MATH_CONTROLS.items()):
                raise ValueError("A strict-math control missed its required reward")
            math[identifier] = result
        if checker == Mode.JUDGE:
            exact = row["judge_oracle_replay"]
            if exact["passed"] < ORACLE_MINIMUM or exact != selection["judge_replays"][identifier]["oracle"]:
                raise ValueError("A judge reference misses the accepted replay threshold")
            reference_scores[exact["passed"]] += 1
            for probe in row["control_receipt"]["judge_probes"]:
                if probe["probe"].startswith(("separate_drafts_", "prose_hedge_")):
                    if probe["reward"] != 0:
                        raise ValueError("A retained version credited an unrelated alternative draft")
                    hedge_gates[probe["gate"] or "rubric"] += 1
        if row["family"] == "longbench-v2":
            control = row["no_document_control"]
            if control != selection["no_document"][identifier] or not blind_admitted(control):
                raise ValueError("LongBench retained an item without a passing blind control")
            blind_scores[control["correct"]] += 1
        if evidence := row.get("ifbench_checker_replay"):
            if evidence["reward"] != 1:
                raise ValueError("Revised IFBench checker lacks a passing reference")
            ifbench[identifier] = {**evidence, "constraints": summary["settings"]["constraints"]}
        if evidence := row.get("stdio_input_inventory"):
            stdio[identifier] = evidence
    evidence = {
        "packet_sha256": digest,
        "items": len(rows),
        "withdrawals": selection["findings"],
        "math_controls": math,
        "judge_controls": selection["judge_replays"],
        "no_document_controls": selection["no_document"],
        "ifbench_replays": ifbench,
        "stdio_input_inventory": stdio,
    }
    if args.output.exists() and read(args.output) != evidence:
        raise ValueError("V10 per-item evidence is immutable")
    write(args.output, evidence)
    print(
        "R7_EVIDENCE",
        json.dumps(
            {
                "sha256": digest,
                "items": len(rows),
                "math_items": len(math),
                "math_controls_per_item": len(MATH_CONTROLS),
                "judge_exact_retained": reference_scores,
                "longbench_retained": blind_scores,
                "ifbench_replayed": sorted(ifbench),
                "stdio_inventory_items": len(stdio),
                "retained_hedges": hedge_gates,
                "challenged_multichallenge_oracle": selection["judge_replays"]["262753b096a65042"]["oracle"]["passed"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
