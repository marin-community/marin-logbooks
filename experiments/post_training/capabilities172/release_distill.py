# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train on screened direct release solutions and the frozen general examples."""

import ast
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from enum import StrEnum
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path

import click
import pyarrow.parquet as pq
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from verifyit.modes.extract import BOXED, extract_boxed

from experiments.post_training.capabilities172 import (
    compact_sft,
    practice_report,
    release_direct,
    release_practice,
    release_worked,
)
from experiments.sft.launcher import HFModel, SFTPreset, SFTSpec

VERSION = "2026.12.29.3"
SIZE = sum(release_direct.MINIMUM.values()) + 2 * release_worked.GENERAL
PEAK = 1e-6
NGRAM = 12
REPEATS = 5
DISTILL_SHA = "9f0fd352d4a4390f4ec311b4aeed3eb636f0b0b5abc172414abdc8b5b93d2517"
MODES_SHA = "ecc34b13c0c2ee61c5a675dd564df0628abef71a33705d6c1a4d547cbe16ab4a"
TERSE_PAIRS_SHA = "7598821abca72d06ee862e7178589d0bb8536912331bc7bb6d47751f737cb629"
FINAL_CUE = "\nReady to give the final answer."
DIRECT_START = "Solution:\n"
BOX_PERIOD_SHA = "885975a5d65c370d2e1b515373f94734f08f988f3e42086ff6b412474544db3b"
SNOWBALL_025 = "open-athena/Marin-Snowball-67B-A2B-v0.25@e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2"
SINGLE_SHA = "8074099e5e6fede19edccc7244d59477cacfac188c1296030dba295bcac360fc"
SINGLE_COUNTS = {"algebra": 384, "gsm": 160}
MODE_COUNTS = {"algebra": 256, "gsm": 128, "general": 64}


class Arm(StrEnum):
    DISTILL = "distill"
    MODES = "modes"
    MODES_2X = "modes2x"
    MATH_ONLY = "mathonly"
    FINAL_CUE = "finalcue"
    DIRECT_START = "directstart"
    SINGLE_MODE = "singlemode"
    SUBJECT_MODE = "subjectmode"
    DIRECT_ONLY = "directonly"
    QUARTER_BOX = "quarterbox"
    THREE_QUARTER = "threequarter"
    SHORT_REPEAT = "shortrepeat"
    CALC_STEPS = "calcsteps"
    BOX_FOCUS = "boxfocus"
    MASK_MARKERS = "maskmarkers"
    MASK_CLOSE = "maskclose"
    INNER_BOX = "innerbox"
    BOX_PERIOD = "boxperiod"
    MATH_SPAN = "mathspan"
    ANSWER_LINE = "answerline"
    PLAIN_ANSWER = "plainanswer"
    BARE_BOX = "barebox"
    DIRECT_SPACE = "directspace"
    BOX_MID = "boxmid"
    BOX_PEAK = "boxpeak"
    INLINE_BOX = "inlinebox"
    GSM_WORK = "gsmwork"
    SHORT_WORK = "shortwork"
    TERSE_PAIRS = "tersepairs"
    FRAMED = "framed"


BOX_ARMS = (
    Arm.INNER_BOX,
    Arm.BOX_PERIOD,
    Arm.INLINE_BOX,
    Arm.MATH_SPAN,
    Arm.ANSWER_LINE,
    Arm.PLAIN_ANSWER,
    Arm.BARE_BOX,
    Arm.DIRECT_SPACE,
)
MODE_ARMS = (Arm.BOX_FOCUS, Arm.SINGLE_MODE, Arm.SUBJECT_MODE, Arm.DIRECT_ONLY, Arm.QUARTER_BOX, Arm.THREE_QUARTER)
BOX_RATE_ARMS = (Arm.BOX_MID, Arm.BOX_PEAK)
EXCLUDED_MARKERS = {
    Arm.MASK_MARKERS: ("<|start_think|>", "<|end_think|>"),
    Arm.MASK_CLOSE: ("<|end_think|>",),
}
DISTINCT_MATH = (Arm.CALC_STEPS, *EXCLUDED_MARKERS, *MODE_ARMS, *BOX_ARMS, *BOX_RATE_ARMS)
MATH_ARMS = (*DISTINCT_MATH, Arm.SHORT_REPEAT)
RATE_CONTROLS = {
    Arm.MODES_2X: (Arm.MODES, MODES_SHA, 2e-6),
    Arm.BOX_MID: (Arm.BOX_PERIOD, BOX_PERIOD_SHA, 2.5e-6),
    Arm.BOX_PEAK: (Arm.BOX_PERIOD, BOX_PERIOD_SHA, 3e-6),
}
PAIRED_MATH = (Arm.MATH_ONLY, Arm.FINAL_CUE, Arm.DIRECT_START)


def balanced(rows: list[release_direct.Assessment], count: int, seed: str) -> tuple[list[dict], list[int]]:
    """Round-robin among original question length quartiles, skipping exhausted bins."""
    ordered = sorted(rows, key=lambda item: item.question_length)
    size, remainder = divmod(len(ordered), release_direct.GROUPS)
    if remainder or not size:
        raise ValueError("Expected four equal question length groups")
    rng = random.Random(seed)
    bins = []
    for offset in range(0, len(ordered), size):
        usable = [item.row for item in ordered[offset : offset + size] if item.row is not None]
        rng.shuffle(usable)
        bins.append(usable)
    selected = []
    counts = [0] * len(bins)
    for group in zip_longest(*bins):
        for index, row in enumerate(group):
            if row is None:
                continue
            selected.append(row)
            counts[index] += 1
            if len(selected) == count:
                return selected, counts
    raise ValueError("Not enough screened solutions")


def repeated_span(ids: list[int]) -> bool:
    """Apply the same repeated-span diagnostic used on truncated generations."""
    counts = Counter(tuple(ids[i : i + NGRAM]) for i in range(len(ids) - NGRAM + 1))
    return max(counts.values(), default=0) >= REPEATS


def check_terse_coverage(
    baseline: list[release_direct.Assessment], rows: list[release_direct.Assessment], minimum: int
) -> None:
    """Require sufficient coverage and fewer tokens on the same usable questions."""
    paired = release_direct.paired_coverage(baseline, rows)
    if paired["joint"] + paired["gained"] < minimum:
        raise ValueError("Insufficient usable terse solutions")
    if paired["joint_after_tokens"] >= paired["joint_before_tokens"]:
        raise ValueError("No token savings on jointly usable questions")


def mode_counts() -> dict[str, list[int]]:
    return {family: [n // release_direct.GROUPS] * release_direct.GROUPS for family, n in MODE_COUNTS.items()}


def framed_rows(rows: list[dict]) -> list[dict]:
    """Mark the derivation only in the thinking half of each math pair."""
    direct = {
        row["messages"][0]["content"]: row["messages"][1]["content"]
        for row in rows
        if not row["chat_template_kwargs"]["enable_thinking"]
    }
    result = []
    for row in rows:
        question, reply = row["messages"]
        prompt = question["content"]
        if prompt in direct and row["chat_template_kwargs"]["enable_thinking"]:
            work = reply["reasoning_content"]
            if direct.pop(prompt) != work + "\n" + reply["content"]:
                raise ValueError("Mismatched derivations")
            framed = dict(reply, reasoning_content=f"<work>\n{work}\n</work>")
            row = dict(row, messages=[question, framed])
        result.append(row)
    if direct:
        raise ValueError("Missing thinking examples")
    return result


def paired_only(rows: list[dict]) -> list[dict]:
    """Retain each direct example and its thinking counterpart in training order."""
    prompts = {row["messages"][0]["content"] for row in rows if not row["chat_template_kwargs"]["enable_thinking"]}
    return [row for row in rows if row["messages"][0]["content"] in prompts]


def with_final_cue(row: dict, arm: Arm) -> dict:
    """Set the transition from a screened derivation to the final answer in each mode."""
    question, reply = row["messages"]
    if not row["chat_template_kwargs"]["enable_thinking"]:
        if arm not in (Arm.ANSWER_LINE, Arm.PLAIN_ANSWER, Arm.BARE_BOX, Arm.DIRECT_SPACE):
            return row
        work, suffix = reply["content"].rsplit("\n" + BOXED, 1)
        answer = BOXED + suffix
        if arm == Arm.DIRECT_SPACE:
            return dict(row, messages=[question, dict(reply, content=work + " " + answer)])
        if arm == Arm.BARE_BOX:
            return dict(row, messages=[question, dict(reply, content=answer)])
        if arm == Arm.PLAIN_ANSWER:
            value = extract_boxed(answer)
            if not value or answer != BOXED + value + "}":
                raise ValueError("Expected one complete final box")
            answer = value
        return dict(row, messages=[question, dict(reply, content=work + "\nAnswer: " + answer)])
    if arm == Arm.INLINE_BOX:
        cue = " The answer is " + reply["content"] + "."
    elif arm == Arm.MATH_SPAN:
        answer = extract_boxed(reply["content"])
        if not answer:
            raise ValueError("Missing screened answer")
        cue = "\n" + rf"\({answer}\)."
    elif arm in (Arm.BOX_PERIOD, Arm.ANSWER_LINE, Arm.PLAIN_ANSWER, Arm.BARE_BOX, Arm.DIRECT_SPACE):
        cue = "\n" + reply["content"] + "."
    elif arm == Arm.INNER_BOX:
        cue = "\n" + reply["content"]
    elif arm == Arm.FINAL_CUE:
        cue = FINAL_CUE
    else:
        raise ValueError(f"Unexpected reasoning cue for {arm}")
    return dict(row, messages=[question, dict(reply, reasoning_content=reply["reasoning_content"] + cue)])


def with_direct_start(row: dict) -> dict:
    """Mark direct solutions from the first token while preserving their derivation and final box."""
    if row["chat_template_kwargs"]["enable_thinking"]:
        return row
    question, reply = row["messages"]
    return dict(row, messages=[question, dict(reply, content=DIRECT_START + reply["content"])])


def assistant_template_parts() -> tuple[str, str, str]:
    """Split around the assistant generation block through the final message content."""
    start = "{% generation %}"
    end = "{{- text(content) | trim -}}"
    if MARIN_CHAT_TEMPLATE.count(start) != 1 or MARIN_CHAT_TEMPLATE.count(end) != 1:
        raise ValueError("Expected one assistant generation block")
    prefix, assistant = MARIN_CHAT_TEMPLATE.split(start)
    reasoning, suffix = assistant.split(end)
    if "message.reasoning_content" not in reasoning:
        raise ValueError("Expected reasoning before the final answer")
    return prefix, end, suffix


def box_focus_template() -> str:
    """Supervise the opening marker and everything from the first answer box onward."""
    prefix, _, suffix = assistant_template_parts()
    return (
        prefix
        + r"""{%- set reasoning = message.get('reasoning_content') -%}
    {%- if reasoning -%}
      {% generation %}{{- '<|start_think|>' -}}{% endgeneration %}
    {%- endif -%}
    {%- set work, box = (reasoning or text(content)|trim).rsplit('\n', 1) -%}
    {{- work ~ '\n' -}}
    {% generation %}{{- box -}}
    {%- if reasoning -%}
      {{- '<|end_think|>' -}}
      {{- text(content) | trim -}}
    {%- endif -%}"""
        + suffix
    )


def marker_mask_template(arm: Arm) -> str:
    """Place the generation span around the work and any supervised opening marker."""
    prefix, end, suffix = assistant_template_parts()
    start = "{% generation %}"
    opening = "{{- '<|start_think|>' -}}"
    if "<|start_think|>" in EXCLUDED_MARKERS[arm]:
        span_start = opening + "\n      " + start
    else:
        span_start = start + opening
    return (
        prefix
        + """{%- if message.get('reasoning_content') -%}
      """
        + span_start
        + """{{- message.reasoning_content -}}{% endgeneration %}
      {{- '<|end_think|>' -}}
    {%- endif -%}
    {% generation %}"""
        + end
        + suffix
    )


def arithmetic_value(expression: str) -> Fraction:
    """Evaluate calculator literals and the four basic operations with exact decimal inputs."""

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node) or "")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            match node.op:
                case ast.Add():
                    return left + right
                case ast.Sub():
                    return left - right
                case ast.Mult():
                    return left * right
                case ast.Div():
                    return left / right
        raise ValueError("Unsupported calculator expression")

    return visit(ast.parse(expression, mode="eval").body)


def calculator_work(annotation: str, target: str) -> str | None:
    """Keep entire equation sequences only if every step checks and the final value matches."""
    prose, separator, answer = annotation.partition("####")
    if not separator or answer.strip().replace(",", "") != target:
        return None
    steps = re.findall(r"<<([^<>]+)>>", prose)
    if not steps or len(steps) != prose.count("<<") or len(steps) != prose.count(">>"):
        return None
    for step in steps:
        if not re.fullmatch(r"[0-9+*/(). -]+=-?[0-9]+(?:\.[0-9]+)?", step):
            return None
        expression, value = step.split("=")
        try:
            if arithmetic_value(expression.strip()) != Fraction(value):
                return None
        except (SyntaxError, ValueError, ZeroDivisionError):
            return None
    if steps[-1].split("=")[1] != target:
        return None
    return "\n".join(steps)


def calculator_rows(rows: list[dict], annotations: dict[str, str], encode: Callable[[str], list[int]]) -> list[dict]:
    """Shorten screened GSM work in place in the sequence, preserving modes and both boxes."""
    result = []
    for row in rows:
        question, reply = row["messages"]
        annotation = annotations.get(question["content"])
        if annotation is None:
            result.append(row)
            continue
        field = "reasoning_content" if row["chat_template_kwargs"]["enable_thinking"] else "content"
        work, box = reply[field].rsplit("\n", 1)
        target = extract_boxed(reply["content"])
        equations = calculator_work(annotation, target) if target else None
        if equations is None or len(encode(equations)) >= len(encode(work)):
            result.append(row)
            continue
        changed = {**reply, field: equations + "\n" + box}
        result.append(dict(row, messages=[question, changed]))
    return result


def training_rows(directory: Path, tok, arm: Arm) -> tuple[list[dict], dict[str, list[int]]]:
    """Replace only selected math replies and keep the initial shuffled ordering."""
    if arm == Arm.CALC_STEPS:
        raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
        source = directory / "gsm.parquet"
        if (
            hashlib.sha256(raw).hexdigest() != BOX_PERIOD_SHA
            or hashlib.sha256(source.read_bytes()).hexdigest() != release_worked.PINS["gsm"]
        ):
            raise ValueError("Expected the punctuation control and pinned GSM8K training split")
        rows = list(map(json.loads, raw.splitlines()))
        annotations = {
            r["question"].strip(): r["answer"] for r in pq.read_table(source, columns=["question", "answer"]).to_pylist()
        }
        if sum(row["messages"][0]["content"] in annotations for row in rows) != SINGLE_COUNTS["gsm"]:
            raise ValueError("Unexpected GSM8K coverage")
        counts = {
            family: [size // release_direct.GROUPS] * release_direct.GROUPS for family, size in SINGLE_COUNTS.items()
        }
        return calculator_rows(rows, annotations, lambda text: tok.encode(text, add_special_tokens=False)), counts
    if arm in BOX_RATE_ARMS:
        arm = Arm.BOX_PERIOD
    if arm in MODE_ARMS or arm == Arm.SHORT_REPEAT:
        return single_mode_rows(directory, tok, arm)
    if arm in BOX_ARMS or arm in EXCLUDED_MARKERS:
        raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SINGLE_SHA:
            raise ValueError("Expected the frozen single-mode training file")
        counts = {
            family: [size // release_direct.GROUPS] * release_direct.GROUPS for family, size in SINGLE_COUNTS.items()
        }
        cue = Arm.BOX_PERIOD if arm in EXCLUDED_MARKERS else arm
        rows = [with_final_cue(json.loads(line), cue) for line in raw.splitlines()]
        if arm in EXCLUDED_MARKERS:
            # A per-example override leaves the exported tokenizer template unchanged.
            template = marker_mask_template(arm)
            for row in rows:
                row["chat_template_kwargs"]["chat_template"] = template
        return rows, counts
    if arm in (Arm.FRAMED, Arm.MODES_2X, *PAIRED_MATH):
        raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
        expected = TERSE_PAIRS_SHA if arm == Arm.FRAMED else MODES_SHA
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected frozen training data for {arm}")
        rows = [json.loads(line) for line in raw.splitlines()]
        counts = mode_counts()
        if arm in PAIRED_MATH:
            del counts["general"]
            pairs = paired_only(rows)
            if arm == Arm.FINAL_CUE:
                pairs = [with_final_cue(row, arm) for row in pairs]
            elif arm == Arm.DIRECT_START:
                pairs = [with_direct_start(row) for row in pairs]
            return pairs, counts
        return (framed_rows(rows) if arm == Arm.FRAMED else rows), counts
    groups = release_direct.audit(directory, tok, release_direct.Source.GREEDY)
    if arm == Arm.TERSE_PAIRS:
        terse = release_direct.audit(directory, tok, release_direct.Source.TERSE)
        for family, minimum in release_direct.MINIMUM.items():
            check_terse_coverage(groups[family], terse[family], minimum)
        groups = terse
    raw = (directory / compact_sft.TRAIN_FILE).read_bytes()
    math = {item["question"] for item in release_practice.training_questions(raw)}
    selected = {}
    counts = {}
    for family, count in release_direct.MINIMUM.items():
        candidates = []
        for item in groups[family]:
            if item.row is not None:
                reply = item.row["messages"][-1]
                spans = [reply.get("reasoning_content", ""), reply["content"]]
                if arm == Arm.TERSE_PAIRS:
                    pair = mode_pair(item.row)
                    if pair is None:
                        candidates.append(release_direct.Assessment(item.question_length, "missing_work"))
                        continue
                    spans.extend([pair[0]["messages"][-1]["reasoning_content"], pair[1]["messages"][-1]["content"]])
                if any(repeated_span(tok.encode(text, add_special_tokens=False)) for text in spans):
                    item = release_direct.Assessment(item.question_length, "repeated")
            candidates.append(item)
        subset, counts[family] = balanced(candidates, count, f"{VERSION}/{family}")
        selected.update({row["messages"][0]["content"]: row for row in subset})
    rows = []
    for old in map(json.loads, raw.splitlines()):
        question = old["messages"][0]["content"]
        if question not in math:
            rows.append(old)
        elif question in selected:
            rows.append(selected.pop(question))
    held = release_practice.prompts((directory / "practice.jsonl").read_bytes())
    patterns = {release_worked.pattern(row["messages"][0]["content"]) for row in rows}
    if selected or len(rows) != SIZE or len({r["messages"][0]["content"] for r in rows}) != SIZE:
        raise ValueError("Unexpected mixture or duplicate question")
    if any(release_worked.pattern(item["question"]) in patterns for item in held):
        raise ValueError("Held-out question template in training")
    return rows, counts


def mode_pair(row: dict) -> tuple[dict, dict] | None:
    """Put the same derivation inside or outside the reasoning span for a screened math question."""
    question, reply = row["messages"]
    if "reasoning_content" not in reply:
        text = reply["content"]
        answer = extract_boxed(text)
        if not answer:
            raise ValueError("Missing screened answer")
        _, reply = release_direct.split_solution(text, answer, "algebra")
        if reply is None:
            return None
    direct = {"role": "assistant", "content": reply["reasoning_content"] + "\n" + reply["content"]}
    return (
        {"messages": [question, reply], "chat_template_kwargs": {"enable_thinking": True}},
        {"messages": [question, direct], "chat_template_kwargs": {"enable_thinking": False}},
    )


def mode_rows(screened: list[dict], worked: bytes, tok) -> list[dict]:
    """Take the shortest responses within each question length quartile of the frozen training mix."""
    families = {item["question"]: item["family"] for item in release_practice.training_questions(worked)}
    groups: dict[str, list[dict]] = {family: [] for family in MODE_COUNTS}
    for row in screened:
        groups[families.get(row["messages"][0]["content"], "general")].append(row)

    def length(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    rows = []
    for family, count in MODE_COUNTS.items():
        ordered = sorted(groups[family], key=lambda row: length(row["messages"][0]["content"]))
        width, remainder = divmod(len(ordered), release_direct.GROUPS)
        if remainder or not width:
            raise ValueError("Unequal question length groups")
        for start in range(0, len(ordered), width):
            candidates = []
            for row in ordered[start : start + width]:
                examples = (row,) if family == "general" else mode_pair(row)
                if examples is None:
                    continue
                reply = examples[0]["messages"][-1]
                cost = length(reply["reasoning_content"]) + length(reply["content"])
                candidates.append((cost, examples))
            candidates.sort(key=lambda pair: pair[0])
            for _, examples in candidates[: count // release_direct.GROUPS]:
                rows.extend(examples)
    if len(rows) != SIZE:
        raise ValueError("Insufficient complete mode pairs")
    random.Random(f"{VERSION}/modes").shuffle(rows)
    return rows


def direct_gsm_rows(rows: list[dict], references: dict[str, str]) -> list[dict]:
    """Replace only direct GSM8K derivations, retaining the screened final boxes."""
    result = []
    for row in rows:
        question, reply = row["messages"]
        reference = references.get(question["content"])
        if reference is not None and not row["chat_template_kwargs"]["enable_thinking"]:
            target = release_direct.target_for("gsm", reference)
            work = reference.removesuffix(f"\nThe answer is {target}.")
            box = reply["content"].splitlines()[-1]
            if not work.strip() or not box.startswith(release_direct.BOXED) or not extract_boxed(box):
                raise ValueError("Missing reference work or screened final box")
            row = dict(row, messages=[question, dict(reply, content=work + "\n" + box)])
        result.append(row)
    return result


def shorter_thinking_rows(
    rows: list[dict], alternatives: Iterable[dict], encode: Callable[[str], list[int]]
) -> list[dict]:
    """Shorten only paired reasoning with the same question and exact final box."""
    direct = {r["messages"][0]["content"] for r in rows if not r["chat_template_kwargs"]["enable_thinking"]}
    result = rows.copy()
    positions = {
        row["messages"][0]["content"]: i
        for i, row in enumerate(rows)
        if row["chat_template_kwargs"]["enable_thinking"] and row["messages"][0]["content"] in direct
    }
    for candidate in alternatives:
        index = positions.get(candidate["messages"][0]["content"])
        if index is None:
            continue
        pair = mode_pair(candidate)
        if pair is None:
            continue
        question, current = result[index]["messages"]
        reply = pair[0]["messages"][1]
        if reply["content"] != current["content"]:
            continue
        tokens = encode(reply["reasoning_content"])
        if len(tokens) >= len(encode(current["reasoning_content"])) or repeated_span(tokens):
            continue
        result[index] = dict(result[index], messages=[question, reply])
    return result


def alternate_solutions(directory: Path, tok) -> Iterable[dict]:
    """Replay the three other screened training collections in a fixed tie order."""
    for source in (release_direct.Source.TERSE, release_direct.Source.EQUATIONS, release_direct.Source.TEACHER):
        groups = release_direct.audit(directory, tok, source)
        for group in groups.values():
            for item in group:
                if item.row is not None:
                    yield item.row


class ModeAssignment(StrEnum):
    BALANCED = "balanced"
    QUARTER = "quarter"
    THREE_QUARTER = "three_quarter"
    THINKING = "thinking"
    DIRECT = "direct"


def assign_modes(
    candidates: Iterable[release_direct.Assessment],
    count: int,
    encode: Callable[[str], list[int]],
    rng: random.Random,
    assignment: ModeAssignment,
) -> list[dict]:
    """Select short unique solutions within prompt length groups and assign their response modes."""
    quota, remainder = divmod(count, release_direct.GROUPS)
    if remainder or quota % 2:
        raise ValueError("Each question length group needs an even number of solutions")
    mixed = assignment in (ModeAssignment.QUARTER, ModeAssignment.THREE_QUARTER)
    if mixed and quota % 4:
        raise ValueError("Quarter increments require groups divisible by four")
    shortest: dict[str, tuple[int, int, tuple[dict, dict]]] = {}
    for item in candidates:
        if item.row is None:
            continue
        # Match the plain integer GSM8K reference format before converting a screened direct reply.
        reply = item.row["messages"][1]
        if "reasoning_content" not in reply and not re.fullmatch(r"-?\d+", extract_boxed(reply["content"]) or ""):
            continue
        pair = mode_pair(item.row)
        if pair is None:
            continue
        question, reply = pair[1]["messages"]
        prompt = question["content"]
        ids = encode(reply["content"])
        if repeated_span(ids) or (prompt in shortest and len(ids) >= shortest[prompt][1]):
            continue
        shortest[prompt] = (item.question_length, len(ids), pair)
    ordered = sorted(shortest.values(), key=lambda entry: entry[0])
    if len(ordered) < count:
        raise ValueError(f"Only {len(ordered)} unique usable solutions for {count} requested")
    rows = []
    for group in range(release_direct.GROUPS):
        start = group * len(ordered) // release_direct.GROUPS
        end = (group + 1) * len(ordered) // release_direct.GROUPS
        selected = sorted(ordered[start:end], key=lambda entry: entry[1])[:quota]
        for index in range(0, quota, 2):
            # Consume the same draws in each arm to preserve the final shuffle.
            first = rng.randrange(2)
            left, right = selected[index][2], selected[index + 1][2]
            # Both quarter mixes retain the balanced assignment in the first pair of each four.
            if assignment == ModeAssignment.BALANCED or (mixed and index % 4 == 0):
                rows.extend((left[first], right[1 - first]))
            else:
                mode = 0 if assignment in (ModeAssignment.THINKING, ModeAssignment.THREE_QUARTER) else 1
                rows.extend((left[mode], right[mode]))
    return rows


def repeat_short_solutions(rows: list[dict]) -> list[dict]:
    """Replace the longest quarter in each mode with the shortest in one length-sorted group."""
    result = rows.copy()
    for thinking in (True, False):
        indices = [i for i, row in enumerate(rows) if row["chat_template_kwargs"]["enable_thinking"] == thinking]
        count, remainder = divmod(len(indices), 4)
        if not count or remainder:
            raise ValueError("Expected four equal solution groups per mode")
        for source, target in zip(indices[:count], indices[-count:], strict=True):
            result[target] = rows[source]
    return result


def single_mode_rows(directory: Path, tok, arm: Arm) -> tuple[list[dict], dict[str, list[int]]]:
    """Screen distinct prompts before any resampling and preserve the control shuffle."""
    collections = [release_direct.audit(directory, tok, source) for source in release_direct.Source]
    rng = random.Random("singlemode/172")
    rows = []
    counts = {}
    for family, count in SINGLE_COUNTS.items():
        candidates = (item for collection in collections for item in collection[family])
        assignment = {
            Arm.SINGLE_MODE: ModeAssignment.BALANCED,
            Arm.SHORT_REPEAT: ModeAssignment.BALANCED,
            Arm.BOX_FOCUS: ModeAssignment.BALANCED,
            Arm.SUBJECT_MODE: {"algebra": ModeAssignment.THINKING, "gsm": ModeAssignment.DIRECT}[family],
            Arm.DIRECT_ONLY: ModeAssignment.DIRECT,
            Arm.QUARTER_BOX: ModeAssignment.QUARTER,
            Arm.THREE_QUARTER: ModeAssignment.THREE_QUARTER,
        }[arm]
        rows.extend(
            assign_modes(candidates, count, lambda text: tok.encode(text, add_special_tokens=False), rng, assignment)
        )
        counts[family] = [count // release_direct.GROUPS] * release_direct.GROUPS
    prompts = {row["messages"][0]["content"] for row in rows}
    held = release_practice.prompts((directory / "practice.jsonl").read_bytes())
    patterns = {release_worked.pattern(question) for question in prompts}
    if len(prompts) != len(rows) or any(release_worked.pattern(item["question"]) in patterns for item in held):
        raise ValueError("Duplicate question or held-out template in single-mode training")
    if arm == Arm.SHORT_REPEAT:
        # The control sorts by direct solution length within each subject and question quartile.
        offset = 0
        for sizes in counts.values():
            for size in sizes:
                rows[offset : offset + size] = repeat_short_solutions(rows[offset : offset + size])
                offset += size
    if arm in (Arm.QUARTER_BOX, Arm.THREE_QUARTER, Arm.SHORT_REPEAT, Arm.BOX_FOCUS):
        rows = [with_final_cue(row, Arm.BOX_PERIOD) for row in rows]
    if arm == Arm.BOX_FOCUS:
        # Each consecutive pair has one example in each mode. Alternate pairs before shuffling.
        template = box_focus_template()
        for index, row in enumerate(rows):
            if index % 4 >= 2:
                row["chat_template_kwargs"]["chat_template"] = template
    rng.shuffle(rows)
    return rows, counts


def training_size(arm: Arm) -> int:
    if arm in MATH_ARMS:
        return sum(SINGLE_COUNTS.values())
    return SIZE - MODE_COUNTS["general"] if arm in PAIRED_MATH else SIZE


def preset(digest: str, arm: Arm) -> SFTPreset[SFTSpec]:
    if not re.fullmatch("[a-f0-9]{64}", digest) or training_size(arm) % compact_sft.BATCH:
        raise ValueError("Expected a SHA-256 digest and complete batches")
    if arm in RATE_CONTROLS:
        source_arm, expected, learning_rate = RATE_CONTROLS[arm]
        if digest != expected:
            raise ValueError(f"The learning rate comparison requires the frozen {source_arm} examples")
    else:
        source_arm = arm
        learning_rate = 2 * PEAK if arm in (*PAIRED_MATH, *MATH_ARMS, Arm.GSM_WORK, Arm.SHORT_WORK) else PEAK
    name = f"ih172/release28-{arm}/{digest}"
    data_name = f"ih172/release28-{source_arm}/{digest}"
    source = ArtifactStep.adopt(f"inputs/{data_name}", VERSION, source=f"{source_arm}/{digest}", read_only=True)
    data = apply(
        f"documents/{data_name}", release_worked.stage, version=VERSION, source=source, digest=digest, output=OUT
    )
    return compact_sft.training_preset(
        arm.value,
        name,
        data,
        version=VERSION,
        seq_len=release_worked.SEQUENCE_LENGTH,
        updates=training_size(arm) // compact_sft.BATCH,
        learning_rate=learning_rate,
    )


def box025_preset() -> SFTPreset[SFTSpec]:
    """Use the frozen Boxperiod data and training settings with Snowball v0.25 weights."""
    control = preset(BOX_PERIOD_SHA, Arm.BOX_PERIOD)
    model = control.recipe.model
    if not isinstance(model, HFModel):
        raise TypeError("The Boxperiod comparison requires an HF initializer")
    recipe = replace(
        control.recipe,
        name=f"checkpoints/ih172/release28-box025/{BOX_PERIOD_SHA}",
        model=replace(model, model_ref=SNOWBALL_025),
    )
    return replace(control, name="box025", recipe=recipe)


@click.group()
def cli():
    """Build the verified private training file or preview and launch training."""


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", default="scratch/tokenizer")
@click.option("--arm", type=click.Choice([a.value for a in Arm]), default=Arm.DISTILL.value)
def prepare(directory: Path, output: Path, tokenizer: str, arm: str):
    if hashlib.sha256((Path(tokenizer) / "tokenizer.json").read_bytes()).hexdigest() != practice_report.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = load_tokenizer(tokenizer)
    recipe = Arm(arm)
    rows, counts = training_rows(directory, tok, recipe)
    if recipe in (Arm.MODES, Arm.GSM_WORK, Arm.SHORT_WORK):
        screened = "".join(json.dumps(row) + "\n" for row in rows).encode()
        if hashlib.sha256(screened).hexdigest() != DISTILL_SHA:
            raise ValueError("Expected the screened distillation input")
    if recipe in (Arm.MODES, Arm.TERSE_PAIRS, Arm.GSM_WORK, Arm.SHORT_WORK):
        worked = (directory / compact_sft.TRAIN_FILE).read_bytes()
        rows = mode_rows(rows, worked, tok)
        counts = mode_counts()
        if recipe in (Arm.GSM_WORK, Arm.SHORT_WORK):
            paired = "".join(json.dumps(row) + "\n" for row in rows).encode()
            if hashlib.sha256(paired).hexdigest() != MODES_SHA:
                raise ValueError("Expected the original paired training examples")
        if recipe == Arm.SHORT_WORK:
            rows = shorter_thinking_rows(
                rows, alternate_solutions(directory, tok), lambda text: tok.encode(text, add_special_tokens=False)
            )
        if recipe == Arm.GSM_WORK:
            references = {
                row["messages"][0]["content"]: row["messages"][1]["content"]
                for row in map(json.loads, worked.splitlines())
                if not row["chat_template_kwargs"]["enable_thinking"]
            }
            rows = direct_gsm_rows(rows, references)
    if len(rows) != training_size(recipe):
        raise ValueError("Training file does not match the one-pass update count")
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    digest = hashlib.sha256(raw).hexdigest()
    stats = compact_sft.render_stats(
        preset(digest, recipe).recipe,
        rows,
        ".",
        tokenizer,
        tok,
        digest,
        recipe.value,
        excluded_markers=EXCLUDED_MARKERS.get(recipe, ()),
        focus_boxes=recipe == Arm.BOX_FOCUS,
    )
    path = output / compact_sft.TRAIN_FILE
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Existing training file differs")
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    click.echo(json.dumps(dict(stats, quartiles=counts)))


@cli.command()
@click.argument("digest")
@click.option("--run", is_flag=True)
@click.option("--arm", type=click.Choice([a.value for a in Arm]), default=Arm.DISTILL.value)
def train(digest: str, run: bool, arm: str):
    StepRunner().run([preset(digest, Arm(arm)).model().step.lower()], dry_run=not run)


@cli.command("train-box025")
@click.option("--run", is_flag=True)
def train_box025(run: bool):
    """Compare initialization on v0.25 with the original Boxperiod run."""
    StepRunner().run([box025_preset().model().step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
