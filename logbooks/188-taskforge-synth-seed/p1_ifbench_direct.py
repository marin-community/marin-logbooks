# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize IFBench checks and reference replies from screened namespace assignments."""

import re
from hashlib import sha256
from random import Random

from p1_screened_source_audit import finding
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.modes.ifeval import CONSTRAINTS, COUNTED_UNIT_DEFINITIONS, EXACT_WORD_COUNT
from verifyit.spec import Constraint, IfevalSpec

FAMILY = "ifbench"
WORDS = re.compile(r"\b[A-Za-z]{4,12}\b")
COPY_SEPARATOR = "\n******\n"


def source_words(seed: dict) -> tuple[str, ...]:
    """Choose deterministic, distinct words from the exact screened source."""
    words = tuple(dict.fromkeys(WORDS.findall(seed["screen"].lower())))
    if len(words) < 8:
        raise ValueError("Screened IFBench text needs eight distinct words")
    salt = sha256(seed["seed_id"].encode()).digest()
    return tuple(Random(salt).sample(words, 8))


def native_reply(namespace: str, words: tuple[str, ...]) -> tuple[str, str, str, Constraint, int | None]:
    """Construct one literal instruction, a valid reply and a same-shape failure."""
    first, second, third, fourth, fifth, sixth, seventh, eighth = words
    match namespace:
        case "count":
            return (
                f"Use the word {first} exactly 1 time and the word {second} exactly 2 times.",
                f"{first} {second} {third} {second} {fourth}",
                f"{first} {second} {third} {fifth} {fourth}",
                Constraint("count:count_increment_word", {"keyword1": first, "keyword2": second}),
                5,
            )
        case "copy":
            phrase = f"{first} {second} {third}"
            return (
                f"Repeat the phrase {phrase!r} exactly 2 times. Put a line of 6 asterisks between the copies.",
                COPY_SEPARATOR.join((phrase, phrase)),
                COPY_SEPARATOR.join((phrase, f"{first} {second} {fourth}")),
                Constraint("copy:copying_multiple", {"prompt_to_repeat": phrase, "N": 2}),
                None,
            )
        case "letters":
            reply = f"{first} {second} {third}"
            letters = sum(len(word) for word in (first, second, third))
            return (
                f"Write a label for a form field that requires exactly {letters} letters. "
                "Only alphabetic characters count toward that total.",
                reply,
                reply + "s",
                Constraint("letters:letter_counting", {"N": letters, "relation": "equal"}),
                3,
            )
        case "first_word":
            return (
                f"Start the reply with the word {first}.",
                " ".join(words[:5]),
                f"{second} {first} {third} {fourth} {fifth}",
                Constraint("first_word:first_word_answer", {"first_word": first}),
                5,
            )
        case "last_word":
            return (
                f"End the reply with the word {fifth}.",
                " ".join(words[:5]),
                f"{first} {second} {third} {fifth} {fourth}",
                Constraint("last_word:last_word_answer", {"last_word": fifth}),
                5,
            )
        case "paragraphs":
            return (
                "Write 2 paragraphs, separated by a blank line.",
                f"{first} {second} {third}.\n\n{fourth} {fifth} {sixth}.",
                f"{first} {second} {third}. {fourth} {fifth} {sixth}.",
                Constraint("paragraphs:paragraphs2"),
                6,
            )
        case "new":
            excerpt = " ".join(words)
            start = len(first) + 1
            end = start + len(second) + len(third)
            return (
                "A record import needs one fixed-width field from the line below. "
                f"Copy only characters {start} through {end} inclusive. "
                f"The first character is at index 0.\n\n{excerpt}",
                f"{second} {third}",
                f"{second} {fourth}",
                Constraint("new:copy_span_idx", {"prompt_to_repeat": excerpt, "n_start": start, "n_end": end}),
                None,
            )
        case "combination":
            left = f"{first} {second} {third} {fourth}"
            right = f"{fifth} {sixth} {seventh} {eighth}"
            return (
                "Write 2 different parts separated by a line containing 6 asterisks.",
                COPY_SEPARATOR.join((left, right)),
                COPY_SEPARATOR.join((left, left)),
                Constraint("combination:two_responses"),
                8,
            )
        case _:
            raise ValueError(f"Unsupported IFBench namespace {namespace!r}")


def verified_instruction_task(identity: str, seed: dict) -> tuple[TaskSpec, tuple[Control, ...]]:
    """Bind the original assigned namespace to a native verifier and tested controls."""
    namespace = seed["capability_category"]
    prompt, reference, wrong, native, word_count = native_reply(namespace, source_words(seed))
    if native.name not in seed["registered_constraints"]:
        raise ValueError("Screened seed does not permit the requested checker")
    constraints = (native,)
    if word_count is not None:
        prompt += f" Use exactly {word_count} words overall. {COUNTED_UNIT_DEFINITIONS[EXACT_WORD_COUNT][1]}"
        constraints += (Constraint(EXACT_WORD_COUNT, {"num_words": word_count, "relation": "equal"}),)
    grading = IfevalSpec(constraints)
    task = TaskSpec(
        id=f"ifbench-{identity}",
        source=Source(
            dataset="taskforge-188/ifbench-screened",
            revision=seed["source_revision"],
            row=seed["seed_id"],
            importer_revision="native-instructions-v1",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(grading).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, reference.encode()),)),
        labels={"capability_category": namespace},
    )
    if reason := finding(FAMILY, seed, task):
        raise ValueError(f"IFBench source or grader contract: {reason}")
    if not all(CONSTRAINTS[check.name](reference, check.params)[0] for check in constraints):
        raise ValueError("The generated reference fails its assigned constraints")
    if CONSTRAINTS[native.name](wrong, native.params)[0]:
        raise ValueError("The native checker accepts its targeted negative")
    controls = (
        Control(Candidate(reference), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate(wrong), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return task, controls
