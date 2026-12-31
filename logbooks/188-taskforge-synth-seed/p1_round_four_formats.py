# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Revalidate machine-free V6 tasks after applying the V7 answer contracts."""

import argparse
from collections import Counter
from hashlib import sha256

from p1_closed_form import CLOSED_FORMS, FINAL_LETTER, FINAL_VALUE, states_closed_form
from p1_decon import exact_review_dispositions, read, write
from p1_driver import validate_prebuilt_inputs
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage, verifyit_spec
from taskcompendium.pipeline.answer_contract import demanded_formats
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.model.controls import CONTROLS
from taskforge.model.workpiece import WORKPIECE
from taskforge.stages.quality_contract import prepare_proof_draft
from taskforge.stages.stdio_samples import samples_in_prompt, samples_match_cases, stdio_case_bytes
from verifyit.spec import McqSpec, StdioSpec

VERIFIED_SOURCE = 6
FAMILIES = frozenset(
    {
        "frontierscience-olympiad",
        "genomeqa",
        "gpqa-diamond",
        "imo-answerbench",
        "imo-proofbench",
        "livecodebench",
        "longbench-v2",
        "supergpqa-2500",
    }
)


class MissingStdioSampleError(ValueError):
    """A frozen stdio item has no test pair that can be shown verbatim."""


def add_solver_instruction(task: TaskSpec, instruction: str) -> TaskSpec:
    """Append a format or example to the final user turn."""
    events = list(task.context.events)
    for index in reversed(range(len(events))):
        event = events[index]
        if isinstance(event, TextMessage) and event.role == "user":
            events[index] = event.model_copy(update={"content": event.content.rstrip() + "\n\n" + instruction})
            return task.model_copy(update={"context": task.context.model_copy(update={"events": tuple(events)})})
    raise ValueError("A reply task needs a final user turn")


def repair_format(task: TaskSpec, family: str) -> TaskSpec:
    if family == "imo-proofbench":
        return prepare_proof_draft(task)
    spec = verifyit_spec(task.grader)
    if isinstance(spec, StdioSpec):
        visible = samples_in_prompt(task)
        if visible and samples_match_cases(task, spec, visible):
            return task
        samples = [
            pair
            for pair in stdio_case_bytes(task, spec)
            if all(part.strip() and part.endswith(b"\n") and b"```" not in part for part in pair)
        ]
        if not samples:
            raise MissingStdioSampleError("The staged stdio tests contain no verbatim sample")
        given, expected = min(samples, key=lambda pair: (sum(map(len, pair)), pair))
        prompt = f"### Sample Input\n```\n{given.decode()}```\n### Sample Output\n```\n{expected.decode()}```"
        return add_solver_instruction(task, prompt)
    if not isinstance(spec, CLOSED_FORMS) or states_closed_form(task, spec):
        return task
    if demanded_formats(task):
        candidate = task.model_copy(update={"answer_format": StatedFormat()})
        if states_closed_form(candidate, spec):
            return candidate
    return add_solver_instruction(task, FINAL_LETTER if isinstance(spec, McqSpec) else FINAL_VALUE)


def stage(
    root: StoragePath, output: StoragePath, families: frozenset[str], limit: int | None, *, only_changed: bool = False
) -> list[dict]:
    p1 = root / "p1"
    audit = p1 / "human-audit"
    packet = audit / f"review-bundle-v{VERIFIED_SOURCE}.json"
    receipt = read(audit / f"review-bundle-v{VERIFIED_SOURCE}-receipt.json")
    if sha256(packet.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("The V6 review packet differs from its seal")
    dropped, _ = exact_review_dispositions(p1, p1 / "r5/round-four-dispositions.json", VERIFIED_SOURCE)
    inputs, counts, withheld = [], Counter(), []
    for entry in read(audit / f"review-unblinding-key-v{VERIFIED_SOURCE}.json").values():
        family = entry["family"]
        if family not in families or entry["final_digest"] in dropped or (limit is not None and counts[family] >= limit):
            continue
        piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
        submission = piece.submission
        if submission is None or submission.digest != entry["final_digest"]:
            raise ValueError("A V6 format repair received the wrong submission version")
        try:
            task = repair_format(submission.task, family)
        except MissingStdioSampleError:
            withheld.append({"family": family, "final_digest": submission.digest, "reason": "no_verbatim_stdio_sample"})
            continue
        if only_changed and task == submission.task:
            continue
        path = output / "inputs" / family / (submission.digest + TASK_SUFFIX)
        path.write_text(task.model_dump_json())
        (path.parent / (submission.digest + CONTROLS_SUFFIX)).write_bytes(CONTROLS.dump_json(submission.controls))
        inputs.append({**entry, "input": str(path), "solver_image": None})
        counts[family] += 1
    write(output / "input-plan.json", inputs)
    write(output / "format-withheld.json", withheld)
    print("TF188_R5_FORMAT_PLAN", dict(counts), flush=True)
    print("TF188_R5_FORMAT_WITHHELD", dict(Counter(row["family"] for row in withheld)), flush=True)
    return inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--hosted-teachers", action="store_true")
    parser.add_argument("--resume-held", action="store_true", help="Resume validation from the same frozen inputs")
    parser.add_argument("--only-changed", action="store_true", help="Revalidate only the tasks needing a format edit")
    args = parser.parse_args()
    families = frozenset(args.family)
    inputs = stage(args.root, args.output, families, args.limit, only_changed=args.only_changed)
    for family in sorted(families):
        selected = [entry for entry in inputs if entry["family"] == family]
        if not selected:
            continue
        accepted, outcomes = validate_prebuilt_inputs(
            args.root,
            args.output,
            "v7-format",
            family,
            selected,
            chat_concurrency=3,
            resume_held=args.resume_held,
            hosted_teachers=args.hosted_teachers,
        )
        write(args.output / "pre-release" / f"{family}.json", [entry for entry, _ in accepted])
        print("TF188_R5_FORMAT_OUTCOMES", family, dict(outcomes), flush=True)


if __name__ == "__main__":
    main()
