# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize LongBench choice tasks from two supported facts in a qualified document."""

import argparse
import asyncio
import re
from hashlib import sha256
from itertools import product

from openai import AsyncOpenAI
from p1_1405_author_publish import document_free_admission, publish_screened_direct
from p1_1405_author_publish import longbench_control as measure_document_free
from p1_1405_writer_reserves import used_sources
from p1_decon import read, write
from p1_direct_materialization import DirectInput, abandoned_slots, run_materialization
from p1_document_registry import CONTACT_EMAIL
from p1_documents import DOCUMENT_INSTRUCTIONS, document_has_visible_cue, document_records
from p1_grader_probes import PACKET_JUDGE_EFFORT, PACKET_JUDGE_MODEL, PACKET_JUDGE_URL
from p1_longbench_contract import longbench_control
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_status import effective_slots
from p1_seeds import qualified_seed_rows
from p1_specialized import render_proposals
from pydantic import BaseModel, ValidationError
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType, ConversationInput, EnvironmentRequirements, PlainText, ResourceGroups, Source, TaskSpec, TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.model.workpiece import Submission
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.spec import McqExtraction, McqSpec

FAMILY = "longbench-v2"
MIN_PASSAGE_DISTANCE = 4096
PASSAGE_TARGET = 1200
LABELS = "ABCD"
INSTRUCTION = (
    "Author a natural question asking which combination describes two observations in the supplied document. "
    "Each observation must require identifying and reasoning about a particular record or event in the document. "
    "Use a passage from the first third for the first observation and a passage from the last third for "
    "the second. For each observation give the supported value, its numeric passage label, a short exact "
    "supporting quote and a sentence explaining the inference. Use a value reported for a different record in "
    "the same document as the alternative. Give that record's passage label and a short exact supporting "
    "quote as well. The alternative should be correct for the other record and incorrect for the target. "
    "Paraphrase the values in the choices. Use exact quotes only for the evidence. "
    "Neither value should be deducible from the question or common "
    "knowledge alone. Write the question and each value on one line. Avoid a false premise. "
    "Do not refer to the generation process or to the answer alternatives in the question."
)


class Observation(BaseModel):
    supported: str
    alternative: str
    passage: int
    support_quote: str
    alternative_passage: int
    alternative_quote: str
    explanation: str


class QuestionDraft(BaseModel):
    question: str
    first: Observation
    second: Observation


class UnusableDraft(ValueError):
    """A measured draft decline that can be logged without source text."""


def passage_spans(document):
    """Index consecutive document spans at nearby word boundaries."""
    starts = [0]
    for offset in range(PASSAGE_TARGET, len(document), PASSAGE_TARGET):
        boundary = re.search(r"\s", document[offset:offset + PASSAGE_TARGET])
        if boundary is not None and offset + boundary.end() < len(document):
            starts.append(offset + boundary.end())
    return tuple(zip(starts, (*starts[1:], len(document)), strict=True))


def choice_task(row, draft, key):
    """Build four crossed choices and keep the original source bytes in context."""
    document = row["text"]
    if document_has_visible_cue(document):
        raise UnusableDraft("visible_source_cue")
    spans = passage_spans(document)
    observations = (draft.first, draft.second)
    indexes = tuple(observation.passage for observation in observations)
    if any(not 1 <= index <= len(spans) for index in indexes):
        raise UnusableDraft("unknown_source_passage")
    passages = tuple(spans[index - 1] for index in indexes)
    first, second = passages
    if second[0] - first[1] < MIN_PASSAGE_DISTANCE:
        raise UnusableDraft("passages_too_close")
    if first[0] >= len(document) // 3 or second[1] <= len(document) * 2 // 3:
        raise UnusableDraft("premise_not_supported_by_both_sections")
    for observation in observations:
        if " ".join(observation.alternative_quote.split()) == " ".join(observation.support_quote.split()):
            raise UnusableDraft("alternative_uses_target_quote")
        citations = (
            (observation.passage, observation.support_quote),
            (observation.alternative_passage, observation.alternative_quote),
        )
        for passage, quote in citations:
            if not 1 <= passage <= len(spans):
                raise UnusableDraft("unknown_source_passage")
            start, end = spans[passage - 1]
            normalized = " ".join(quote.split())
            if not normalized or normalized not in " ".join(document[start:end].split()):
                raise UnusableDraft("source_quote_mismatch")
    values = (
        (draft.first.supported, draft.first.alternative),
        (draft.second.supported, draft.second.alternative),
    )
    if (
        not draft.question.endswith("?")
        or any(not value.strip() or "\n" in value or "\r" in value for value in (draft.question, *values[0], *values[1]))
        or any(left.strip().casefold() == right.strip().casefold() for left, right in values)
        or CONTACT_EMAIL.search(draft.model_dump_json())
        or any(not observation.explanation.strip() for observation in (draft.first, draft.second))
    ):
        raise UnusableDraft("invalid_question_or_observation")
    correct, *distractors = [f"{left.rstrip('.')}. {right.rstrip('.')}." for left, right in product(*values)]
    options = sorted(distractors, key=lambda option: sha256(f"{row['seed_id']}\n{option}".encode()).digest())
    options.insert(LABELS.index(key), correct)
    if len(set(options)) != 4:
        raise UnusableDraft("duplicate_choice")
    lines = "\n".join(f"{label}. {option}" for label, option in zip(LABELS, options, strict=True))
    question = f"{draft.question}\n\n{lines}\n\nReply with exactly one option letter."
    derivation = "\n\n".join(
        f"{observation.explanation}\n\nSource passage: {document[start:end].strip()}\n"
        f"Alternative record evidence: {observation.alternative_quote.strip()}"
        for observation, (start, end) in zip(observations, passages, strict=True)
    )
    task = TaskSpec(
        id=f"native-longbench-{row['seed_id'][:24]}",
        source=Source(
            dataset="taskforge-188/longbench-qualified", row=row["seed_id"],
            revision=row["source_revision"], importer_revision="crossed-choice-v2",
        ),
        context=ConversationInput(events=(
            TextMessage(role="user", content=document),
            TextMessage(role="user", content=question),
        )),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(McqSpec(
            expected=key, options=4, extraction=McqExtraction.FINAL_CHOICE, require_single_answer=True,
        )).grader,
        resources=ResourceGroups(oracle=(
            inline_resource(CANONICAL_REPLY, key.encode()),
            inline_resource("solution/grounded-reference.txt", derivation.encode()),
        )),
    )
    if longbench_control(task)["reward"] != 0:
        raise UnusableDraft("choice_shortcut")
    wrong = next(letter for letter in LABELS if letter != key)
    controls = (
        Control(Candidate(key), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate(wrong), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
        Control(Candidate(rf"\boxed{{{wrong}}} or \boxed{{{key}}}"), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return task, controls


async def draft_question(client, row):
    document = row["text"]
    spans = passage_spans(document)
    split = len(spans) // 3
    numbered = "\n\n".join(
        f"Passage {index}:\n{document[start:end]}"
        for index, (start, end) in enumerate(spans, 1)
    )
    instruction = f"{INSTRUCTION} First third labels: 1–{split}. Last third labels: {len(spans) - split + 1}–{len(spans)}."
    response = await client.chat.completions.create(
        model=PACKET_JUDGE_MODEL,
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": numbered}],
        max_tokens=8192,
        temperature=0.2,
        extra_body={"reasoning_effort": PACKET_JUDGE_EFFORT},
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "document_choice", "schema": QuestionDraft.model_json_schema()},
        },
    )
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        return None
    try:
        return QuestionDraft.model_validate_json(choice.message.content or "")
    except ValidationError:
        return None


async def drafts(rows):
    async with AsyncOpenAI(base_url=PACKET_JUDGE_URL, api_key=require_secret("TOGETHER_API_KEY")) as client:
        return await asyncio.gather(*(draft_question(client, row) for row in rows))


async def document_dependent_inputs(inputs: list[DirectInput], output: StoragePath) -> list[DirectInput]:
    """Run the existing five-solve control before spending counterpart permits."""
    retained = []
    for item in inputs:
        digest = Submission(item.task, item.controls, "").digest
        path = output / "final-digest-screen" / "no-document" / f"{digest}.json"
        receipt = read(path) if path.exists() else None
        if receipt is None or receipt["status"] == "incomplete":
            seed = read(StoragePath(item.source_path))
            receipt = await measure_document_free(item.task, seed["document"], digest)
            write(path, receipt)
        if document_free_admission(receipt, digest):
            retained.append(item)
    return retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("runtime")
    parser.add_argument("manifest", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    pilot = args.root / "p1/fresh-v11"
    if read(pilot / "launch.json")["packet_sha256"] != FINAL_PACKET_SHA:
        raise ValueError("Native LongBench materialization requires the approved packet")
    if args.screen:
        publish_screened_direct(pilot, args.output, args.runtime, FAMILY)
        return
    occupied = effective_slots(pilot / "chat")
    slots = [(key, status) for key, status in abandoned_slots(args.root, FAMILY) if status not in occupied][-2:]
    if not slots:
        return
    used = used_sources(args.root, FAMILY)
    refill = pilot / "reauthor/refill-1405"
    for sample in (refill / f"{FAMILY}*/writer/{FAMILY}/rendered-sample.json").glob():
        used.update(row["seed_id"] for row in read(sample))
    rows = [
        row for row in qualified_seed_rows(args.manifest, FAMILY)
        if row["seed_id"] not in used and row["token_count"] >= 32768
        and not CONTACT_EMAIL.search(row["text"]) and not document_has_visible_cue(row["text"])
    ][:len(slots)]
    proposals = asyncio.run(drafts(rows))
    supported = [(row, draft) for row, draft in zip(rows, proposals, strict=True) if draft is not None]
    print("P1_LONGBENCH_DIRECT_DRAFTS", len(rows), len(supported), flush=True)
    if not supported:
        return
    writer = args.output / "writer"
    records = [row for row, _ in supported]
    rendered, _ = render_proposals(FAMILY, document_records(records, FAMILY), DOCUMENT_INSTRUCTIONS[FAMILY], output=writer)
    inputs = []
    for (row, draft), (key, status), entry in zip(supported, slots[:len(supported)], rendered, strict=True):
        proposal = entry["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        try:
            task = choice_task(row, draft, read(evidence)["mc_key_position"])
        except UnusableDraft as exc:
            print("P1_LONGBENCH_DIRECT_DRAFT_DECLINE", exc, flush=True)
            continue
        inputs.append(DirectInput(
            key, status, proposal, status, str(evidence), sha256(payload).hexdigest(), row["category"], *task,
        ))
    eligible = asyncio.run(document_dependent_inputs(inputs, args.output))
    write(args.output / "draft-receipt.json", {
        "provider": "Together", "model": PACKET_JUDGE_MODEL, "drafted": len(supported), "validated": len(inputs),
        "document_dependent": len(eligible),
    })
    print("P1_LONGBENCH_DIRECT_STAGED", len(rows), len(inputs), len(eligible), flush=True)
    if eligible:
        run_materialization(
            args.root, args.output, args.runtime, FAMILY, spare_slots=len(eligible), refill_inputs=tuple(eligible),
        )


if __name__ == "__main__":
    main()
