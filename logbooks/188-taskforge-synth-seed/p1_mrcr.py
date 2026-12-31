# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build long recall conversations from original creative responses."""

import argparse
import asyncio
import json
import re
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median

from iris.cluster.client.job_info import get_job_info
from p1_decon import ROUTES, read, teacher_endpoint, write
from p1_driver import validate_prebuilt_inputs
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import REFERENCES, admit, render_proposals, seal_screened_proposals
from pydantic import TypeAdapter
from rigging.filesystem.storage_path import StoragePath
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
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX
from taskforge.llm.client import ModelUnavailable
from taskforge.llm.glm_client import GlmClient
from taskforge.llm.policy import LLMPolicy, LLMProviderConfig, ReasoningEffort
from taskforge.model.controls import CONTROLS, Candidate, Control, ControlKind, RewardBand
from taskforge.policy import load_policy
from taskforge.stages.quality import AUTHOR_SCAFFOLD, CANONICAL_REPLY, EVAL_CUES, EVAL_LABELS, KNOWLEDGE_CUES, LEAK_CUES
from taskforge.stages.recall import FINAL, REQUEST, recall_reference
from transformers import AutoTokenizer
from verifyit.spec import ExactSpec

BANDS = (32_768, 65_536, 131_072)
NEEDLES = (2, 4, 8)
TOKENIZER = "marin-community/marin-tokenizer"
MAX_CONTEXT_FACTOR = 1.08
DIALOGUE_CUES = (EVAL_CUES, EVAL_LABELS, AUTHOR_SCAFFOLD, KNOWLEDGE_CUES, LEAK_CUES)
FORMATS = ("field journal", "short story", "travel diary", "exhibit note", "oral history", "letter")
TOPICS = (
    "lighthouses",
    "river ferries",
    "community gardens",
    "small observatories",
    "seaside markets",
    "railway stations",
    "woodworking workshops",
    "mountain shelters",
    "pottery studios",
    "island libraries",
)
WORD_TARGETS = (760, 850, 940, 1030)
SETTING_NAMES = ("Merewick", "Lowharbor", "Glasshill", "Alderbank", "Westmere", "Fernhurst", "Old Quay", "Rowan Bridge")
SETTING_PLACES = ("market", "green", "crossing", "station", "wharf", "square", "landing", "gate")


def dialogue_brief(setting: str, rank: int, slot: int) -> str:
    target = WORD_TARGETS[(rank + slot) % len(WORD_TARGETS)]
    return f"Set it in fictional {setting}, with an old clock and a blue door. Aim for about {target} words."


def dialogue_similarity(needles: list[dict], distractors: list[dict]) -> dict | None:
    """Reject recall sets whose targets can be identified by wording or reply length."""
    if len(needles) < 2 or not distractors:
        return None
    distractor_templates = {re.sub(r"\d+", "N", turn["brief"]) for turn in distractors}
    if any(re.sub(r"\d+", "N", turn["brief"]) not in distractor_templates for turn in needles):
        return None
    lengths = sorted(len(turn["reply"].split()) for turn in distractors)
    low = lengths[(len(lengths) - 1) // 10]
    high = lengths[len(lengths) - 1 - (len(lengths) - 1) // 10]
    if not any(low <= len(turn["reply"].split()) <= high for turn in needles):
        return None
    similarities = [
        SequenceMatcher(None, a["reply"].casefold().split(), b["reply"].casefold().split()).ratio()
        for a, b in combinations(needles, 2)
    ]
    return {"haystack_words_p10": low, "haystack_words_p90": high, "sibling_similarity_median": median(similarities)}


def visible_dialogue_similarity(task: TaskSpec) -> dict | None:
    """Recompute recall cue checks from the submitted conversation."""
    reference = recall_reference(task)
    if reference is None:
        return None
    events = task.context.events
    final_request = events[-1]
    assert isinstance(final_request, TextMessage)
    final = FINAL.fullmatch(final_request.content)
    assert final is not None
    key = (final["format"], final["topic"])
    needles, distractors = [], []
    for request, response in zip(events[:-1:2], events[1::2], strict=True):
        assert isinstance(request, TextMessage) and isinstance(response, TextMessage)
        opening, _, brief = request.content.partition("\n")
        match = REQUEST.fullmatch(opening)
        assert match is not None
        group = needles if (match["format"], match["topic"]) == key else distractors
        group.append({"brief": brief, "reply": response.content})
    evidence = dialogue_similarity(needles, distractors)
    if evidence is None or not matching_length(reference.reply, evidence):
        return None
    return evidence


def matching_length(reply: str, evidence: dict) -> bool:
    return evidence["haystack_words_p10"] <= len(reply.split()) <= evidence["haystack_words_p90"]


def original_dialogue_turns(turns: list[dict], format_name: str, topic: str) -> tuple[list[dict], list[dict]]:
    """Keep original exchanges that pass the visible cue patterns."""
    matching, distractors = [], []
    seen = set()
    for turn in turns:
        if any(rule.search(text) for rule in DIALOGUE_CUES for text in (turn["brief"], turn["reply"])):
            continue
        signature = " ".join(turn["reply"].casefold().split())
        if not signature or signature in seen:
            continue
        seen.add(signature)
        same_format, same_topic = turn["format"] == format_name, turn["topic"] == topic
        if same_format and same_topic:
            matching.append(turn)
        elif same_format != same_topic:
            distractors.append(turn)
    return matching, distractors


async def new_dialogue(rank, tokenizer, clients, previous: dict | None = None):
    """Retain clean exchanges and generate original replies for any missing context."""
    format_name = FORMATS[rank % len(FORMATS)]
    topic = TOPICS[(rank // len(FORMATS)) % len(TOPICS)]
    count = NEEDLES[(rank // len(BANDS)) % len(NEEDLES)]
    target = BANDS[rank % len(BANDS)]
    gen_policy = LLMPolicy(
        max_tokens=3000, max_continuations=0, temperature=0.8, top_p=1.0, reasoning_effort=ReasoningEffort.LOW
    )
    place = SETTING_PLACES[(rank // len(SETTING_NAMES)) % len(SETTING_PLACES)]
    setting = f"{SETTING_NAMES[rank % len(SETTING_NAMES)]} {place}"

    async def turn(form, subject, slot, prototype=""):
        brief = dialogue_brief(setting, rank, slot)
        role = slot % 2
        messages = [
            {
                "role": "system",
                "content": (
                    "Write original creative English prose using invented details and ordinary settings. "
                    "Stay within the scene. Avoid commentary about prompts, tests, model evaluation or authorship."
                ),
            },
            {"role": "user", "content": f"Write one {form} about {subject}. {brief}"},
        ]
        if prototype:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Make a close variant of the draft below. Keep its sequence and most of its wording, "
                        "but change one concrete detail. Return the revised prose only.\n\n" + prototype
                    ),
                }
            )
        try:
            result = await clients[role].complete(messages, gen_policy, {"tools": []})
        except ModelUnavailable:
            result = await clients[1 - role].complete(messages, gen_policy, {"tools": []})
        if not result.content.strip():
            raise ValueError("The dialogue author returned an empty reply")
        print("P1_MRCR_WRITTEN_TURN", rank, slot, len(result.content.split()), flush=True)
        return {"format": form, "topic": subject, "brief": brief, "reply": result.content.strip()}

    original = previous["turns"] if previous is not None and previous.get("matching_requests") == 1 else []
    needles, distractors = original_dialogue_turns(original, format_name, topic)
    index = len(original)
    while len(needles) < count:
        missing = count - len(needles) if needles else 1
        replacements = await asyncio.gather(
            *(
                turn(format_name, topic, slot, needles[0]["reply"] if needles else "")
                for slot in range(index, index + missing)
            )
        )
        index += len(replacements)
        needles, _ = original_dialogue_turns([*needles, *replacements], format_name, topic)
    chosen = needles[:count]
    total = sum(len(tokenizer.encode(item["reply"], add_special_tokens=False)) for item in (*chosen, *distractors))
    while total < target + 600:
        prototypes = {(item["format"], item["topic"]): item["reply"] for item in distractors}
        requests = []
        for _ in range(4):
            form = FORMATS[(rank + index + 1) % len(FORMATS)] if index % 2 else format_name
            if index % 2 and form == format_name:
                form = FORMATS[(FORMATS.index(form) + 1) % len(FORMATS)]
            subject = (
                topic if index % 2 else TOPICS[(TOPICS.index(topic) + 1 + index // 2 % (len(TOPICS) - 1)) % len(TOPICS)]
            )
            requests.append(turn(form, subject, index, prototypes.get((form, subject), "")))
            index += 1
        batch = await asyncio.gather(*requests)
        previous_count = len(distractors)
        _, distractors = original_dialogue_turns([*chosen, *distractors, *batch], format_name, topic)
        total += sum(
            len(tokenizer.encode(item["reply"], add_special_tokens=False)) for item in distractors[previous_count:]
        )
    return {"format": format_name, "topic": topic, "turns": [*chosen, *distractors], "matching_requests": 1}


async def build_dialogues(
    rows,
    output,
    tokenizer,
    *,
    start=0,
    limit=None,
    reuse: StoragePath | None = None,
    hosted_teachers=False,
    refill=False,
):
    job = get_job_info()
    if job is None:
        raise RuntimeError("MRCR dialogue generation runs on the regional teacher routes")
    policy = load_policy(Path("lib/taskforge/src/taskforge/policy/defaults"))
    settings = {
        key.removeprefix("provider."): value
        for key, value in policy.entries.items()
        if key.startswith("provider.") and key not in {"provider.unavailable_wait", "provider.pool"}
    }
    clients = []
    for role in ROUTES:
        endpoint, model, effort = teacher_endpoint(role, hosted=hosted_teachers)
        provider = TypeAdapter(LLMProviderConfig).validate_python(
            {**settings, "model": model, "max_attempts": 1, "hold_timeout": 0}
        )
        clients.append(GlmClient(endpoint, provider, limit_output=False, effort=effort))
    stop = len(rows) if limit is None else min(len(rows), start + limit)
    async with clients[0], clients[1]:
        for rank in range(start + job.task_index, stop, job.num_tasks):
            identity = rows[rank]["seed_id"]
            path = output / f"{identity}.json"
            if not path.exists():
                prior = reuse / path.name if reuse is not None else None
                previous = read(prior) if prior is not None and prior.exists() else None
                if (
                    refill
                    and previous is not None
                    and transcript(rows[rank], rank, tokenizer, Random(1881432 + rank), previous)
                ):
                    record = previous
                else:
                    record = await new_dialogue(rank, tokenizer, clients, None if refill else previous)
                    if refill and transcript(rows[rank], rank, tokenizer, Random(1881432 + rank), record) is None:
                        record = await new_dialogue(rank, tokenizer, clients)
                    record["teacher_transport"] = "openrouter" if hosted_teachers else "iris"
                path.write_text(json.dumps(record, ensure_ascii=False))
            print("P1_MRCR_ORIGINAL_DIALOGUE", rank, identity, flush=True)


def prior_turns(turns: list[dict]) -> list[dict]:
    """Render each original reply as an ordinary user request and assistant turn."""
    return [
        event
        for turn in turns
        for event in (
            {
                "role": "user",
                "content": f"Write one {turn['format']} about {turn['topic']}.\n{turn['brief']}",
            },
            {"role": "assistant", "content": turn["reply"]},
        )
    ]


def transcript(row, rank, tokenizer, rng, dialogue):
    """Interleave related original replies with length-matched distractor turns."""
    target_size = BANDS[rank % len(BANDS)]
    needle_count = NEEDLES[(rank // len(BANDS)) % len(NEEDLES)]
    topic, format_name = dialogue["topic"], dialogue["format"]
    matching, distractors = original_dialogue_turns(dialogue["turns"], format_name, topic)
    needles = matching[:needle_count]
    if len(needles) != needle_count or not distractors:
        return None
    nonce = sha256(f"mrcr-recall-v2:{row['seed_id']}".encode()).hexdigest()[:12]

    def tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    fixed = sum(tokens(turn["content"]) for turn in prior_turns(needles))
    selected = []
    total = fixed
    for turn in distractors:
        selected.append(turn)
        total += sum(tokens(event["content"]) for event in prior_turns([turn]))
        if total >= target_size + 128:
            break
    if not selected:
        return None
    similarity = dialogue_similarity(needles, selected)
    if similarity is None:
        return None
    target = rng.choice([index for index, turn in enumerate(needles) if matching_length(turn["reply"], similarity)])
    request = (
        f"Prepend {nonce} directly to response {target + 1} among the {format_name} requests about {topic}. "
        "Reproduce that response verbatim and output nothing else."
    )
    slots = dict(zip(sorted(rng.sample(range(len(selected) + needle_count), needle_count)), needles, strict=True))
    filler = iter(selected)
    turns = [slots[index] if index in slots else next(filler) for index in range(len(selected) + needle_count)]
    events = [*prior_turns(turns), {"role": "user", "content": request}]
    screen = "\n".join(message["content"] for message in events)
    measured = tokens(screen)
    if measured < target_size or measured > target_size * MAX_CONTEXT_FACTOR:
        return None
    return {
        **authoring_record(row),
        "transcript": events,
        "context_tokens": measured,
        "answer": nonce + needles[target]["reply"],
        "nonce": nonce,
        "needles": needle_count,
        "dialogue_similarity": similarity,
        "wrong_needle": nonce + needles[(target + 1) % needle_count]["reply"],
        "missing_nonce": needles[target]["reply"],
        "blind_template": nonce + "I recall the earlier response.",
        "transcript_sha256": sha256(screen.encode()).hexdigest(),
        "screen": screen,
    }


def records(rows, tokenizer, dialogues):
    for rank, row in enumerate(rows):
        if dialogue := dialogues.get(row["seed_id"]):
            record = transcript(row, rank, tokenizer, Random(1881432 + rank), dialogue)
            if record is not None:
                yield record


def verified_recall_task(identity: str, source: dict) -> tuple[TaskSpec, tuple[Control, ...]]:
    """Build the exact visible transcript and VerifyIt reply from one screened source."""
    events = tuple(TextMessage.model_validate(event) for event in source["transcript"])
    visible = "\n".join(event.content for event in events).encode()
    if sha256(visible).hexdigest() != source["transcript_sha256"]:
        raise ValueError("The screened recall transcript changed before task construction")
    answer = source["answer"]
    task = TaskSpec(
        id=f"mrcr-{identity}",
        source=Source(
            dataset="taskforge-188/original-recall-dialogues",
            revision=source["source_revision"],
            row=source["seed_id"],
            importer_revision="exact-recall-v1",
        ),
        context=ConversationInput(events=events),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(ExactSpec((answer,), required_prefix=source["nonce"])).grader,
        resources=ResourceGroups(oracle=(inline_resource(CANONICAL_REPLY, answer.encode()),)),
    )
    reference = recall_reference(task)
    if reference is None or (
        (reference.prefix + reference.reply, reference.prefix + reference.other_reply, reference.reply)
        != (answer, source["wrong_needle"], source["missing_nonce"])
    ):
        raise ValueError("The screened recall transcript does not support its recorded controls")
    similarity = visible_dialogue_similarity(task)
    if similarity is None or similarity != source.get("dialogue_similarity"):
        raise ValueError("Recall template or reply-length evidence does not match the visible dialogue")
    controls = (
        Control(Candidate(answer), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        Control(Candidate(source["wrong_needle"]), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
        Control(Candidate(source["missing_nonce"]), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE),
    )
    return task, controls


def validate_screened_dialogues(
    root: StoragePath, writer: StoragePath, output: StoragePath, wave: str, *, hosted_teachers: bool = False
) -> None:
    """Validate the fixed transcript without asking an author to reproduce the context."""
    inputs = []
    originals = {}
    for index, row in enumerate(read(writer / "sample.json")["sample"]):
        proposal = row["proposal"]
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        task, controls = verified_recall_task(str(row["rank"]), read(evidence))
        path = output / "repair-inputs/mrcr" / f"{task.id}{TASK_SUFFIX}"
        path.write_text(task.model_dump_json())
        (path.parent / f"{task.id}{CONTROLS_SUFFIX}").write_bytes(CONTROLS.dump_json(controls))
        originals[proposal] = task
        inputs.append(
            {
                "proposal": proposal,
                "input": str(path),
                "author_role": ("deepseek", "mistral")[index % 2],
                "solver_image": None,
            }
        )
    accepted, outcomes = validate_prebuilt_inputs(
        root, output, wave, "mrcr", inputs, chat_concurrency=6, hosted_teachers=hosted_teachers
    )
    entries = []
    for entry, task in accepted:
        original = originals[entry["proposal"]]
        if task.context != original.context or task.grader != original.grader:
            raise ValueError("An accepted recall task changed its screened transcript or verifier")
        entries.append(entry)
    write(output / "pre-release/accepted-index.json", entries)
    print("P1_MRCR_VERIFIED_OUTCOMES", dict(outcomes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath)
    parser.add_argument("--dialogues", type=StoragePath)
    parser.add_argument("--reuse-dialogues", type=StoragePath)
    parser.add_argument("--hosted-teachers", action="store_true")
    parser.add_argument("--refill", action="store_true", help="Re-author drafts that fail the visible dialogue checks")
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--stage", choices=("all", "generate", "render", "seal", "validate"), default="all")
    parser.add_argument("--root", type=StoragePath)
    parser.add_argument("--writer", type=StoragePath)
    parser.add_argument("--wave")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = args.output / "mrcr"
    if args.stage == "seal":
        seal_screened_proposals("mrcr", output, REFERENCES)
        return
    if args.stage == "validate":
        if args.root is None or args.writer is None or args.wave is None:
            parser.error("Validating recall tasks requires the screened writer directory, root and wave")
        validate_screened_dialogues(args.root, args.writer, args.output, args.wave, hosted_teachers=args.hosted_teachers)
        return
    if args.dialogues is None or args.seed_manifest is None:
        parser.error("Recall authoring requires a qualified manifest and original dialogue inputs")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    rows = qualified_seed_rows(args.seed_manifest, "mrcr")
    if args.stage == "generate":
        asyncio.run(
            build_dialogues(
                rows,
                args.dialogues,
                tokenizer,
                start=args.start,
                limit=args.limit,
                reuse=args.reuse_dialogues,
                hosted_teachers=args.hosted_teachers,
                refill=args.refill,
            )
        )
        return
    dialogues = {
        path.name.removesuffix(".json"): json.loads(path.read_bytes()) for path in (args.dialogues / "*.json").glob()
    }
    candidate_rows = records(rows, tokenizer, dialogues)
    instruction = (
        "Preserve every supplied turn, including the last user request, and use PlainText. "
        "Use VerifyIt exact with expected containing the recorded full answer and required_prefix "
        "set to the recorded nonce. Keep the hash and reference together, with no inserted spaces. "
        "Accept the recorded answer and grade the other matching response and missing hash at zero."
    )
    if args.stage == "render":
        render_proposals("mrcr", candidate_rows, instruction, output=args.output)
    else:
        admit("mrcr", candidate_rows, instruction, output=args.output)


if __name__ == "__main__":
    main()
