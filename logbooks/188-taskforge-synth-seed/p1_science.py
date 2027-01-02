# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build disciplinary reasoning tasks from stratified qualified sources."""

import argparse

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath

PHYSICS_SETUP = (
    "Write a multipart physics problem from the supplied topic. State the setup and givens. The solver must "
    "choose or derive the governing relations, and a later part must use an earlier derived result. "
    "Do not ask for a conclusion given in the excerpt or one recoverable only from the paper. "
)
PHYSICS_TUPLE = PHYSICS_SETUP + (
    "Ask for the exact values of two linked numerical quantities. State their units and order separately, "
    "and ask the solver to return both values as one unit-free ordered pair. Use numbers for which an exact "
    "rational answer is reasonable. Keep the worked derivation in the private reference. "
    "Grade both values under the ordered tuple contract. Reversing the two values must earn zero. "
    "Save the ordered pair separately as the canonical reply. When the canonical reply earns full credit and "
    "the reversed pair earns zero, submit that specification with the worked derivation and both controls."
)

SPECS = {
    "gpqa-diamond": (
        "Write a graduate-level science question that requires a new inference from the supplied paper's topic. "
        "Include credible alternatives with independently checkable rationales. Do not reproduce a source sentence "
        "as an option. Honor the prescribed answer position and make option lengths comparable."
    ),
    "physics-verified": (
        PHYSICS_SETUP + "Any qualitative field must follow from reasoning about the stated setup. "
        "Assign one named field to "
        "each answer and state its required units and formatting. Validate the canonical response independently. "
        "Grade the corresponding submitted field under its own tolerance or physical rubric. Never search the whole "
        "reply for a possible target number. A response that supplies a list of guesses must earn zero. "
        "Use a declared JudgeSpec for substantive qualitative grading. When the JudgeSpec declares answer_fields, "
        "require one JSON object with exactly those keys. Use JSON numbers for numeric values and nonempty strings "
        "for qualitative statements. Use that same format in the canonical reply and grade calls. "
        "A negated correct claim must lose credit, "
        "even when it repeats relevant terms."
    ),
    "frontierscience-olympiad": (
        "Write a competition-level calculation that requires a derivation or nontrivial combination of constraints. "
        "State the reporting unit and precision in the question. Ask for the number in that unit with no unit "
        "suffix, currency sign or percent sign. For percentages, ask for the value on the 0–100 scale. "
        "The VerifyIt expected value, canonical reply and positive control must use the same bare number. "
        "Use an exact unit-free constant for MathSpec. Save the bare numeric canonical reply separately from "
        "the worked derivation. Confirm the exact runtime credits that canonical reply and its boxed form "
        "and rejects a wrong value and a malformed reply. Once those checks pass, retain that draft and "
        "submit it with the worked derivation and controls."
    ),
    "frontierscience-research": (
        "Use the supplied paper to design a bounded research question about a benign physical measurement "
        "or simulation. Give the solver the relevant observations, assumptions and constraints. Ask for a "
        "diagnostic that distinguishes two plausible explanations, with a measurable outcome that would "
        "favor each explanation. Keep the response requirements tied to that decision. In the worked "
        "reference, explain what the diagnostic would establish and what would remain uncertain. Do not "
        "require specific wording, details from the unseen paper or additional deliverables. Write one rubric "
        "criterion per requested checkable outcome and make each criterion independently testable. Draft the "
        "complete solver-facing canonical reply first. If its grade fails, identify the criterion it misses and "
        "revise that reply or remove an unrequested criterion. Once that reply and a targeted negative pass, "
        "submit the checked draft with the worked reference and controls."
    ),
    "supergpqa-2500": (
        "Write a graduate-level question in the discipline named in the evidence packet. Require an inference "
        "across facts or an application of a disciplinary principle. Cover defense history and institutions "
        "through historical analysis. Use scientific and engineering sources for analytical questions about "
        "benign phenomena. Supply independently plausible alternatives of comparable length, express each "
        "option independently of the source's wording, and honor the prescribed key position."
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(SPECS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    records = ({**authoring_record(row), "excerpt": row["text"]} for row in rows)
    writer = render_proposals if args.render_only else admit
    writer(args.family, records, SPECS[args.family], output=args.output)


if __name__ == "__main__":
    main()
