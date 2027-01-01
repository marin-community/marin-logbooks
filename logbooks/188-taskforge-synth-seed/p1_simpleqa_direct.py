# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize unambiguous SimpleQA facts from the qualified world-fact writer."""

from datetime import date, timedelta

from p1_factual_sources import single_valued_relation, uniqueness_receipt
from p1_round_five import ASTRONOMY_PROPERTIES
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
from taskforge.model.quality import QualityProfile
from taskforge.stages.quality import CANONICAL_REPLY
from taskforge.stages.quality_contract import (
    canonical_short_answer_spec,
    grader_contract_findings,
    short_answer_aliases,
)


def question_and_aliases(seed: dict) -> tuple[str, tuple[str, ...]] | None:
    """Ask for exactly the date precision or discoverer the source can support."""
    prop = seed["property"]
    relation = single_valued_relation(seed)
    entity = seed["title"]
    if prop not in ASTRONOMY_PROPERTIES or not relation or relation != seed.get("world_relation"):
        return None
    uniqueness_receipt(seed)
    if not seed.get("reference_urls"):
        return None
    value = seed["answer"]
    if prop == "P61":
        return f"Who discovered the numbered minor planet {entity}?", short_answer_aliases((value,))
    if len(value) == 4 and value.isdecimal():
        return f"In what year was the numbered minor planet {entity} discovered?", (value,)
    if len(value) == 7:
        month = date.fromisoformat(value + "-01").strftime("%B %Y")
        return f"In what month and year was the numbered minor planet {entity} discovered?", (month, value)
    day = date.fromisoformat(value)
    month = day.strftime("%B")
    return (
        f"On what date was the numbered minor planet {entity} discovered?",
        (value, f"{day.day} {month} {day.year}", f"{month} {day.day}, {day.year}"),
    )


def verified_fact_task(identity: str, seed: dict) -> tuple[TaskSpec, tuple[Control, ...]] | None:
    """Bind one supported fact to the pinned short-answer grading contract."""
    if not (built := question_and_aliases(seed)):
        return None
    question, aliases = built
    if not aliases:
        return None
    reference = aliases[0]
    spec = canonical_short_answer_spec(question, aliases)
    task = TaskSpec(
        id=f"simpleqa-{identity}",
        source=Source(
            dataset="taskforge-188/simpleqa-qualified-world-facts",
            revision=seed["source_revision"],
            row=seed["seed_id"],
            importer_revision="short-answer-native-v1",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=question),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(spec).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, reference.encode()),)),
        labels={"capability_category": seed["world_relation"]},
    )
    if grader_contract_findings(task, QualityProfile.SHORT_ANSWER, verifyit_modes=("judge",)):
        return None
    value = seed["answer"]
    if seed["property"] == "P61":
        wrong = "William Herschel" if reference != "William Herschel" else "John Herschel"
    elif len(value) == 4:
        wrong = str(int(value) + 1)
    elif len(value) == 7:
        wrong = (date.fromisoformat(value + "-01") + timedelta(days=367)).strftime("%B %Y")
    else:
        wrong = (date.fromisoformat(value) + timedelta(days=1)).isoformat()
    negatives = ("I don't know.", wrong, f"Either {reference} or {wrong}.")
    controls = (
        Control(Candidate(reference), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        *(
            Control(Candidate(reply), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE)
            for reply in negatives
        ),
    )
    return task, controls
