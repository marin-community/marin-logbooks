# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate the first wrong step in a recorded attempt and write the reasoning that repairs it."""

import json
import logging
from dataclasses import dataclass
from typing import Any

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

LOCATE_SYSTEM = """You analyse a recorded attempt by another model on a hard task. You see the task, the \
transcript so far, and the grade the task's own checker gave the attempt. You name the FIRST point where the \
attempt goes off course: the earliest place where a wrong belief, a missed instruction, a skipped check, a \
premature surrender or a wrong method starts to be irrecoverable. A later symptom is not the first point. \
You also state, in general terms, what is wrong and which method, check or instruction fixes it. You never \
state the expected answer, expected values, or the contents of hidden tests.

Rules for the point you name:
- The model always reasons in a private thinking block before it answers; that is normal and is never itself a \
violation of an instruction such as "give your answer as plain text". A request to answer in plain text or in \
a fixed format constrains the VISIBLE answer, not the private reasoning.
- A formatting constraint (paragraph count, highlight count, letter or word count, JSON wrapper, sentence \
count) is never a distractor to be ignored; it is part of the task.
- Quote a sentence from INSIDE the thinking block, the sentence where the wrong direction is first committed \
to. Never quote the visible answer, never quote the end of the thinking, and never quote the first sentence \
unless the very first step is the genuine mistake.
- Prefer the first concrete decision, measurement, formula or count that is wrong over a later consequence."""

LOCATE_USER_STRICT = """TASK AND RECORDED ATTEMPT
{transcript}

CHECKER OUTPUT FOR THIS ATTEMPT
{checker}

WHAT OTHER ANALYSES SAID
{notes}

Return one JSON object and nothing else:
{{"wrong_turn": <1-based index of the assistant turn that goes off course>,
  "quote": "<a short verbatim quote from inside the thinking block: the sentence that first commits to the wrong step>",
  "failure_type": "<one of: missed_instruction, gave_up_early, missing_method, misread_input, unchecked_assumption, wrong_calculation, other>",
  "why_wrong": "<2-4 sentences: what the attempt does wrong here and why it is the first real mistake>",
  "right_approach": "<2-4 sentences: the method, check or instruction that fixes it, named but not carried out>"}}"""

LOCATE_STRICT_APPENDIX = """
A previous analysis named a quote that does not appear in the transcript. Copy the quote character for \
character from the transcript: no paraphrase, no added LaTeX spacing, no ellipsis."""

REWRITE_SYSTEM = """You write the private reasoning of the assistant in a recorded attempt, in its own \
first-person voice and its own tone. The reasoning continues from the text it has written so far: the \
assistant starts down the direction it was about to take, notices from evidence already visible that this \
direction is wrong, says precisely why, and then chooses the right direction and CARRIES THE WORK THROUGH: it \
performs the derivation, the draft, the count or the case check, verifies the result against the task's own \
requirements, and only then states the decision it will act on. The reasoning may only use what the assistant \
could see at that point: the task, its own earlier work and the output it already received. It never mentions \
a checker, a reference answer, hidden tests, an earlier attempt, a correction or a repair, and it never \
states an answer it could not have worked out. Never write phrases such as "wait, let me reconsider" without \
the specific reason on the spot, and never end with a plan such as "next I will ..." instead of doing it."""

REWRITE_USER = """TASK AND ATTEMPT SO FAR
{transcript}

WHERE THE ATTEMPT GOES OFF COURSE
{analysis}

THE CORRECT DIRECTION (do not carry it out and do not state any result)
{steering}

The assistant's reasoning currently ends with the text below. Begin exactly where it stops, without \
quoting or repeating it:
...
{tail}

Write the reasoning that belongs at that point, 200 to 600 words of plain prose. Show the wrong direction it \
is about to take, the specific observation that shows it is wrong, then choose the right direction and carry \
it through to the point where the task's own requirement is met and checked (for a count, count it; for a \
derivation, derive it; for a choice, show the rejected options). End with the decision the assistant has \
settled on, not with a promise to do the work later. No headings, no lists, no meta-commentary."""


@dataclass(frozen=True)
class Cut:
    turn: int
    char_offset: int
    failure_type: str
    analysis: str
    quote: str


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} characters omitted]"


def render_transcript(conversation: list[dict[str, Any]], *, before_turn: int | None = None) -> str:
    """Render the recorded conversation as readable text for the analysis prompts."""
    lines: list[str] = []
    assistant_index = 0
    for entry in conversation:
        role = entry.get("role")
        if role == "assistant":
            assistant_index += 1
            if before_turn is not None and assistant_index >= before_turn:
                return "\n".join(lines)
            lines.append(f"[assistant turn {assistant_index}]")
            thinking = (entry.get("thinking") or "").strip()
            if thinking:
                lines.append("<thinking>")
                lines.append(_truncate(thinking, 12000))
                lines.append("</thinking>")
            content = entry.get("content") or ""
            if content:
                lines.append(_truncate(content, 8000))
            for call in entry.get("tool_calls") or []:
                lines.append(f"<tool_call {call['name']}> {_truncate(call['arguments_json'], 2000)}")
        elif role == "tool":
            lines.append(f"[tool result for {entry.get('tool_call_id')}]")
            lines.append(_truncate(entry.get("content") or "", 4000))
        else:
            lines.append(f"[{role}]")
            lines.append(_truncate(entry.get("content") or entry.get("content_json") or "", 16000))
    return "\n".join(lines)


def checker_report(grades: list[dict[str, Any]]) -> str:
    """The checker's verdict without the reference value or hidden-test evidence.

    A grading detail names the expected value, and the analysis must not see it.
    """
    if not grades:
        return "(no grade recorded)"
    parts = []
    for grade in grades:
        parts.append(
            json.dumps(
                {
                    key: grade.get(key)
                    for key in ("source", "status", "score", "reason")
                    if grade.get(key) not in (None, "")
                },
                indent=1,
            )[:2000]
        )
    return "\n".join(parts)


def parse_json(text: str, required: tuple[str, ...]) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in response: {text[:400]!r}")
    value = json.loads(text[start : end + 1])
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(f"response missing keys {missing}")
    return value


def locate(
    endpoint: common.Endpoint,
    record: dict[str, Any],
    conversation: list[dict[str, Any]],
    steering: str,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    prompt = (LOCATE_USER_STRICT if strict else LOCATE_USER).format(
        transcript=render_transcript(conversation),
        checker=checker_report(record.get("checker") or []),
        notes=steering or "(none)",
    )
    if strict:
        prompt += LOCATE_STRICT_APPENDIX
    response = common.chat_text(
        endpoint,
        [{"role": "system", "content": LOCATE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=2048,
    )
    return parse_json(
        response["content"], required=("wrong_turn", "quote", "failure_type", "why_wrong", "right_approach")
    )


def find_cut(conversation: list[dict[str, Any]], located: dict[str, Any]) -> Cut:
    """Resolve the analysis quote to a position inside the named turn's thinking span.

    The quote must appear in the thinking text, its earliest occurrence wins, and a cut that keeps almost
    nothing of the recording is rejected: a repair that keeps none of the attempt repairs nothing.
    """
    target = int(located["wrong_turn"])
    assistants = [index for index, entry in enumerate(conversation) if entry.get("role") == "assistant"]
    if not 1 <= target <= len(assistants):
        raise ValueError(f"wrong_turn {target} outside 1..{len(assistants)}")
    entry_index = assistants[target - 1]
    served = conversation[entry_index].get("served_text") or ""
    close = served.find(common.END_THINK)
    thinking = served[:close] if close >= 0 else served
    quote = (located.get("quote") or "").strip()
    if not quote:
        raise ValueError("empty quote")
    position = thinking.find(quote)
    if position < 0:
        if served.find(quote) >= 0:
            raise ValueError("quote sits in the visible answer, not in the thinking block")
        raise ValueError("quote not found in the thinking block")
    body_start = thinking.find(common.START_THINK)
    kept = position - (body_start + len(common.START_THINK) if body_start >= 0 else 0)
    if kept < 120:
        raise ValueError(f"quote is only {kept} characters into the thinking; too early to be the first wrong step")
    return Cut(
        turn=entry_index,
        char_offset=position,
        failure_type=str(located["failure_type"]),
        analysis=f"{located['why_wrong']} Correct direction: {located['right_approach']}",
        quote=quote,
    )


def rewrite(
    endpoint: common.Endpoint,
    located: dict[str, Any],
    conversation: list[dict[str, Any]],
    cut: Cut,
    steering: str,
) -> str:
    """Write the repaired reasoning that replaces the cut turn's remainder."""
    ordinal = sum(1 for entry in conversation[: cut.turn + 1] if entry.get("role") == "assistant")
    served = conversation[cut.turn].get("served_text") or ""
    prompt = REWRITE_USER.format(
        transcript=render_transcript(conversation, before_turn=ordinal),
        analysis=f"{located['why_wrong']} ({str(cut.failure_type).replace('_', ' ')})",
        steering=steering or "(none: work it out from the task and the attempt alone)",
        tail=served[max(0, cut.char_offset - 400) : cut.char_offset],
    )
    response = common.chat_text(
        endpoint,
        [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": prompt}],
        temperature=1.0,
        max_tokens=4096,
    )
    text = (response["content"] or "").strip()
    if not text:
        raise ValueError("empty rewrite")
    return text
