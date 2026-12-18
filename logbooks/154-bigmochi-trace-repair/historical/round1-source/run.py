# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the trace-repair pipeline for one slice of one family.

Each attempt goes through: locate the first wrong step, rewrite the reasoning at that point, continue
the attempt with the served model, and grade the result with the task's own grader. Results are one JSON
row per attempt, published beside the served model; assembly into training records happens separately.
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from taskcompendium.chat import conversation_event
from taskcompendium.grading import answer_submission, grade_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    ConversationTrace,
    ExitCodeReward,
    FileReward,
    GradingAttempt,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
)
from taskcompendium.runtime.resources import resource_bytes

from experiments.bigmochi_trace_repair import common
from experiments.bigmochi_trace_repair.repair import Cut, find_cut, locate, rewrite

logger = logging.getLogger(__name__)

SCRIPT_LOCK = threading.Lock()
TESTS = Path("/tests")
APP = Path("/app")
VALUE_LIMIT = 6000
CONVERSATION_ANSWERS = frozenset({"text", "number", "json"})
CONTINUE_TURNS = 8
MIN_CONTINUED_REASONING = 400
SPECIAL_TOKEN = re.compile(r"<\|[^|<>\n]{1,40}\|>|<\|?/?(?:start|end)?_?think\|?>", re.IGNORECASE)
HTML_TAG = re.compile(r"</?(?:div|span|p|br|html|body)\b", re.IGNORECASE)
GLUED_PREFIX = re.compile(r"^(?:[._|][a-z]|_ne\b|_output\b|\.home\b)")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LEAK_TERMS = (
    "deepseek",
    "grader",
    "verifier",
    "the repair",
    "this repair",
    "locate step",
    "artifact",
    "reference answer",
    "hidden test",
)
REPAIR_LEAK = re.compile("|".join(re.escape(term) for term in LEAK_TERMS), re.IGNORECASE)
PANIC_TERMS = ("Pause/Reflect:",)


@dataclass
class Repair:
    status: str
    stage: str | None = None
    detail: str | None = None
    cut: dict[str, Any] | None = None
    locate: dict[str, Any] | None = None
    rewrite: str | None = None
    tail: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    replay: dict[str, Any] | None = None
    grade: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def compact_rows(family: str) -> list[dict[str, Any]]:
    names = sorted(str(path) for path in common.StoragePath(f"{common.COMPACT}/{family}/*.jsonl.gz").glob())
    rows: list[dict[str, Any]] = []
    for name in names:
        with common.StoragePath(name).open("rb") as handle:
            rows.extend(json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line)
    return rows


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render the recorded conversation (with the repaired turn substituted) as OpenAI chat messages."""
    wire = []
    for entry in messages:
        role = entry.get("role")
        if role == "assistant":
            message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
            calls = entry.get("tool_calls") or []
            if calls:
                message["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments_json"]},
                    }
                    for call in calls
                ]
            wire.append(message)
        elif role == "tool":
            wire.append({"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content")})
        else:
            wire.append({"role": role or "user", "content": entry.get("content") or entry.get("content_json") or ""})
    return wire


def analysis_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The history the writer sees: every message before the cut, thinking rendered as prose."""
    rendered = []
    for entry in messages:
        if entry.get("role") == "assistant":
            content = (entry.get("thinking") or "").strip()
            if content and entry.get("content"):
                content = f"{content}\n\n{entry['content']}"
            rendered.append({"role": "assistant", "content": content or entry.get("content") or ""})
        elif entry.get("role") == "tool":
            rendered.append({"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content")})
        else:
            rendered.append(
                {"role": entry.get("role") or "user", "content": entry.get("content") or entry.get("content_json") or ""}
            )
    return rendered


def thinking_prefix(entry: dict[str, Any], char_offset: int) -> str:
    """The kept thinking text without the recording's own boundary markers."""
    served = entry.get("served_text") or ""
    kept = served[:char_offset]
    start = kept.find(common.START_THINK)
    if start >= 0:
        kept = kept[start + len(common.START_THINK) :]
    close = kept.find(common.END_THINK)
    if close >= 0:
        kept = kept[:close]
    return kept


def cut_messages(conversation: list[dict[str, Any]], cut: Cut, repaired_thinking: str) -> list[dict[str, Any]]:
    """Chat messages up to and including the prefilled assistant turn of the cut."""
    entry = conversation[cut.turn]
    prefill = thinking_prefix(entry, cut.char_offset) + repaired_thinking
    messages = analysis_messages(conversation[: cut.turn])
    messages.append({"role": "assistant", "content": prefill})
    return messages


def stage_script(spec: TaskSpec) -> None:
    if TESTS.exists():
        shutil.rmtree(TESTS)
    TESTS.mkdir(parents=True)
    for resource in spec.resources.verifier:
        target = TESTS / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resource_bytes(resource))


def run_script(
    grader: ScriptGrader, answer: bytes, messages: list[dict[str, Any]], stop_reason: str | None
) -> GradeResult:
    """Run the task's script grader the way the training path does: staged inputs, then its reward protocol."""
    APP.mkdir(parents=True, exist_ok=True)
    answer_path = Path(grader.answer_path or "/app/answer.txt")
    answer_path.parent.mkdir(parents=True, exist_ok=True)
    answer_path.write_bytes(answer)
    if grader.conversation_path:
        conversation_path = Path(grader.conversation_path)
        conversation_path.parent.mkdir(parents=True, exist_ok=True)
        conversation_path.write_text(json.dumps(messages, allow_nan=False))
    for reward_file in getattr(grader.reward, "files", ()):
        Path(reward_file.path).parent.mkdir(parents=True, exist_ok=True)
        Path(reward_file.path).unlink(missing_ok=True)
    environment = dict(os.environ)
    environment.update(grader.env or {})
    if stop_reason is not None:
        environment["TASKCOMPENDIUM_STOP_REASON"] = stop_reason
    argv = [sys.executable if argument == "python3" else argument for argument in grader.argv]
    try:
        finished = subprocess.run(
            argv, cwd=grader.cwd or "/", env=environment, capture_output=True, text=True, timeout=grader.timeout
        )
    except subprocess.TimeoutExpired:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader timeout")
    detail = {
        "exit_code": finished.returncode,
        "stdout_tail": finished.stdout[-1200:],
        "stderr_tail": finished.stderr[-1200:],
    }
    if isinstance(grader.reward, ExitCodeReward):
        passed = finished.returncode == 0
        return GradeResult(Outcome.GRADED, float(passed), None, detail)
    if isinstance(grader.reward, FileReward):
        for reward_file in grader.reward.files:
            path = Path(reward_file.path)
            if not path.exists():
                continue
            text = path.read_text().strip()
            if not text:
                return GradeResult(Outcome.INFRA_ERROR, None, f"empty reward file {path}", detail)
            if reward_file.format is RewardFileFormat.NUMBER:
                return GradeResult(Outcome.GRADED, float(text), None, detail)
            document = json.loads(text)
            if reward_file.format is RewardFileFormat.VERDICT_JSON:
                return GradeResult(Outcome.GRADED, float(document["reward"]), None, detail)
            metrics = document if reward_file.format is RewardFileFormat.JSON_METRICS else None
            detail = {**detail, **(metrics or document.get("detail") or {})}
            return GradeResult(Outcome.GRADED, float(document[reward_file.key]), None, detail)
        return GradeResult(Outcome.INFRA_ERROR, None, "grader wrote no reward file", detail)
    if finished.returncode != 0:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader exited nonzero", detail)
    lines = [line.strip() for line in finished.stdout.splitlines() if line.strip()]
    try:
        reward = float(lines[-1]) if lines else None
    except ValueError:
        reward = None
    if reward is None:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader printed no reward", detail)
    return GradeResult(Outcome.GRADED, reward, None, detail)


def grade_text(spec: TaskSpec, messages: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
    if isinstance(spec.grader, ScriptGrader):
        # The stage directory is a fixed path that task scripts expect, so script grading runs one at a time.
        with SCRIPT_LOCK:
            return _grade_text_locked(spec, messages, stop_reason)
    return _grade_text_locked(spec, messages, stop_reason)


def _grade_text_locked(spec: TaskSpec, messages: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
    attempt = GradingAttempt(
        ConversationTrace(events=tuple(conversation_event(message) for message in messages)), {}, stop_reason
    )
    try:
        submission = answer_submission(spec, attempt)
        value = getattr(submission, "value", None)
        answer_bytes = value.encode() if isinstance(value, str) else json.dumps(value).encode()
    except Exception as error:
        return {"status": "submission_failure", "reason": f"{type(error).__name__}: {error}", "value": None}
    try:
        if isinstance(spec.grader, ScriptGrader):
            stage_script(spec)
            result = run_script(spec.grader, answer_bytes, messages, stop_reason)
        else:
            result = grade_answer(spec, attempt)
    except Exception as error:
        return {"status": "grading_error", "reason": f"{type(error).__name__}: {error}", "value": value[:VALUE_LIMIT]}
    return {
        "status": result.status.value,
        "reward": result.reward,
        "reason": result.error,
        "value": value[:VALUE_LIMIT] if isinstance(value, str) else value,
        "detail": {key: str(item)[:400] for key, item in (result.detail or {}).items()},
    }


THINKING_TOKENS = 8192


def continue_turn(endpoint: common.Endpoint, messages: list[dict[str, Any]], result: Repair) -> dict[str, Any]:
    """Continue the prefilled assistant turn until the model produces visible content.

    A reasoning model that is handed a partial thinking block keeps reasoning; each turn's reasoning is
    appended to the prefix and the request repeats until the turn ends with visible text.
    """
    prefix = messages[-1]["content"]
    history = messages[:-1]
    reasoning_parts: list[str] = []
    turns: list[dict[str, Any]] = []
    finish = "stop"
    text = ""
    for _turn_index in range(CONTINUE_TURNS):
        response = common.chat_text(
            endpoint,
            [*history, {"role": "assistant", "content": prefix}],
            temperature=1.0,
            max_tokens=THINKING_TOKENS,
            continue_final_message=True,
            enable_thinking=True,
        )
        finish = response["finish_reason"]
        reasoning = sanitize_tail(response["reasoning_content"] or "")
        text = sanitize_tail(response["content"] or "")
        turns.append({"finish_reason": finish, "reasoning_chars": len(reasoning), "content_chars": len(text)})
        if reasoning:
            reasoning_parts.append(reasoning)
            prefix = f"{prefix}\n\n{reasoning}"
        if text:
            break
        if finish == "length":
            break
    result.history.append({"stage": "continue", "turns": turns})
    return {"finish_reason": finish, "text": text, "reasoning": "\n\n".join(reasoning_parts), "turns": turns}


def _cjk_in(text: str) -> bool:
    return bool(CJK.search(text))


def _repeats(text: str, window: int = 200, count: int = 3) -> bool:
    if len(text) < window * count:
        return False
    seen: dict[str, int] = {}
    for index in range(0, len(text) - window, window):
        chunk = text[index : index + window]
        seen[chunk] = seen.get(chunk, 0) + 1
        if seen[chunk] >= count:
            return True
    return False


def validate_repair(task_messages: list[dict[str, Any]], thinking: str, answer: str, family: str) -> list[str]:
    """Output-quality gates from the user's spec; a violation discards the repair and it is retried."""
    issues: list[str] = []
    prompt_text = " ".join(str(message.get("content") or "") for message in task_messages)
    if not answer.strip():
        issues.append("empty answer")
    if SPECIAL_TOKEN.search(answer):
        issues.append("special token in the answer")
    if HTML_TAG.search(answer):
        issues.append("html in the answer")
    if GLUED_PREFIX.search(answer):
        issues.append("glued token at the start of the answer")
    if any(term in answer for term in PANIC_TERMS):
        issues.append("meta commentary in the answer")
    if _cjk_in(answer) and not _cjk_in(prompt_text):
        issues.append("cjk text in a non-cjk task")
    if REPAIR_LEAK.search(answer) or REPAIR_LEAK.search(thinking):
        issues.append("leak of the repair or the model name")
    boxes = re.findall(r"\\boxed\{", answer)
    if len(boxes) > 1:
        issues.append("more than one boxed answer")
    thinking_boxes = re.findall(r"\\boxed\{([^{}]*)\}", thinking)
    answer_boxes = re.findall(r"\\boxed\{([^{}]*)\}", answer)
    if thinking_boxes and answer_boxes and thinking_boxes[-1].strip() != answer_boxes[-1].strip():
        issues.append("answer contradicts the thinking")
    if _repeats(thinking):
        issues.append("repetition loop in the thinking")
    if len(thinking.strip()) < 80:
        issues.append("rewrite too short")
    return issues


def sanitize_tail(text: str) -> str:
    """Drop reasoning markers the model repeats when it restarts the answer."""
    tail = text.strip()
    for marker in (common.END_THINK, common.START_THINK):
        if tail.startswith(marker):
            tail = tail[len(marker) :].lstrip()
    for marker in (common.START_THINK, common.END_THINK, "[[start_think]]", "[[end_think]]"):
        tail = tail.replace(marker, "")
    return tail.strip()


def _notes(row: dict[str, Any], steering: str) -> str:
    """The steering note plus the lane's verdict cause, which carries no reference value."""
    parts = [part for part in (steering, (row.get("verdict") or {}).get("cause") or "") if part]
    return "\n".join(parts)


def repair_with_retries(
    row: dict[str, Any], spec: TaskSpec, endpoint: common.Endpoint, steering: str, retries: int
) -> tuple[Repair, int]:
    repair = repair_row(row, endpoint, spec, steering=steering)
    tries = 0
    while tries < retries and not (repair.status == "running" and (repair.grade or {}).get("reward") == 1.0):
        tries += 1
        logger.info(
            "retry %d for %s (%s/%s)",
            tries,
            row["attempt"]["rollout_id"][:12],
            repair.status,
            (repair.grade or {}).get("reward"),
        )
        repair = repair_row(row, endpoint, spec, steering=steering)
    return repair, tries


def repair_row(
    row: dict[str, Any],
    endpoint: common.Endpoint,
    spec: TaskSpec,
    *,
    steering: str,
) -> Repair:
    conversation = row["messages"]
    result = Repair(status="running")
    located = None
    cut: Cut | None = None
    for attempt_index in range(3):
        try:
            located = locate(endpoint, row, conversation, _notes(row, steering), strict=attempt_index > 0)
        except Exception as error:
            result.history.append({"stage": "locate", "attempt": attempt_index, "error": str(error)[:500]})
            continue
        try:
            cut = find_cut(conversation, located)
            break
        except Exception as error:
            result.history.append({"stage": "cut", "attempt": attempt_index, "error": str(error)[:300]})
            result.locate = located
    if located is None:
        result.status, result.stage = "failed", "locate"
        return result
    result.locate = located
    if cut is None:
        result.status, result.stage, result.detail = "failed", "cut", "the named quote is not in the transcript"
        return result
    served_text = conversation[cut.turn].get("served_text") or ""
    close = served_text.find(common.END_THINK)
    char_offset = close if close >= 0 and cut.char_offset > close else cut.char_offset
    cut = Cut(
        turn=cut.turn,
        char_offset=char_offset,
        failure_type=cut.failure_type,
        analysis=cut.analysis,
        quote=cut.quote,
    )
    result.cut = {
        "turn": cut.turn,
        "char_offset": cut.char_offset,
        "failure_type": cut.failure_type,
        "quote": cut.quote,
        "analysis": cut.analysis,
        "served_text": conversation[cut.turn].get("served_text") or "",
    }
    thinking = None
    for attempt_index in range(2):
        try:
            thinking = rewrite(endpoint, located, conversation, cut, _notes(row, steering))
            break
        except Exception as error:
            result.history.append({"stage": "rewrite", "attempt": attempt_index, "error": str(error)[:500]})
    if thinking is None:
        result.status, result.stage = "failed", "rewrite"
        return result
    result.rewrite = thinking
    if spec.answer_type not in CONVERSATION_ANSWERS:
        from experiments.bigmochi_trace_repair import agentic

        try:
            outcome = asyncio.run(agentic.run_agentic(row, spec, located, cut, thinking, endpoint))
        except Exception as error:
            logger.exception("machine stage failed")
            result.status, result.stage, result.detail = "failed", "machine", f"{type(error).__name__}: {error}"[:500]
            return result
        result.status = str(outcome.get("status"))
        result.stage = outcome.get("stage")
        result.detail = outcome.get("detail")
        result.tail = outcome.get("tail")
        result.messages = outcome.get("messages") or []
        result.grade = outcome.get("grade")
        result.replay = outcome.get("replay")
        return result
    messages = cut_messages(conversation, cut, thinking)
    try:
        continuation = continue_turn(endpoint, messages, result)
    except Exception as error:
        result.status, result.stage, result.detail = "failed", "continue", str(error)[:500]
        return result
    tail = continuation["text"]
    reasoning = continuation["reasoning"]
    result.tail = continuation
    response = {"finish_reason": continuation["finish_reason"]}
    if not tail:
        result.status, result.stage, result.detail = "failed", "continue", "empty continuation"
        return result
    if response["finish_reason"] == "length":
        result.status, result.stage, result.detail = "failed", "continue", "continuation reached the token limit"
        return result
    continued = (continuation.get("reasoning") or "").strip()
    issues = validate_repair(
        analysis_messages(conversation[: cut.turn]),
        f"{thinking}\n\n{continued}" if continued else thinking,
        tail,
        str(row["attempt"].get("family")),
    )
    if continued and len(continued) < 200 and str(row["attempt"].get("family")) != "structural":
        issues.append("almost no continued reasoning after the rewrite")
    if not continued and str(row["attempt"].get("family")) != "structural":
        issues.append("no continued reasoning after the rewrite")
    if issues:
        result.status, result.stage, result.detail = "failed", "validate", "; ".join(issues)
        result.messages = []
        return result
    messages = wire_messages(conversation[: cut.turn])
    messages.append({"role": "assistant", "content": tail})
    result.messages = messages
    try:
        result.grade = grade_text(spec, messages, response["finish_reason"])
    except Exception as error:
        result.grade = {"status": "grading_error", "reason": f"{type(error).__name__}: {error}"}
    return result


def regrade(family: str, version: str) -> None:
    """Re-grade published rows with their stored messages, without generating again."""
    for name in sorted(
        str(path) for path in common.StoragePath(f"{common.OUTPUT}/repaired/{version}/{family}/*.jsonl.gz").glob()
    ):
        with common.StoragePath(name).open("rb") as handle:
            rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line]
        for row in rows:
            if not row.get("messages") or row.get("status") != "running":
                continue
            tail = (row.get("tail") or {}).get("text")
            if tail is not None:
                row["messages"][-1] = {"role": "assistant", "content": tail}
            try:
                spec = TaskSpec.model_validate(common.task_spec_blob(row["task_id"]))
            except Exception as error:
                row["grade"] = {"status": "grading_error", "reason": str(error)[:300]}
                continue
            row["grade"] = grade_text(spec, row["messages"], (row.get("tail") or {}).get("finish_reason") or "stop")
        common.StoragePath(name).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
        passed = sum(1 for row in rows if (row.get("grade") or {}).get("reward") == 1.0)
        logger.info("regraded %s rows=%d full_credit=%d", name, len(rows), passed)


def report(url: str) -> None:
    with common.StoragePath(url).open("rb") as handle:
        rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line]
    for row in rows:
        cut = row.get("cut") or {}
        tail = (row.get("tail") or {}).get("text") or ""
        grade = row.get("grade") or {}
        logger.info(
            "row %s status=%s stage=%s type=%s quote=%r tail=%d finish=%s grade=%s/%s value=%r detail=%r history=%s",
            row.get("rollout_id", "")[:12],
            row.get("status"),
            row.get("stage"),
            cut.get("failure_type"),
            (cut.get("quote") or "")[:160],
            len(tail),
            (row.get("tail") or {}).get("finish_reason"),
            grade.get("status"),
            grade.get("reward"),
            str(grade.get("value"))[:200],
            str(grade.get("reason"))[:200],
            row.get("detail"),
        )
        logger.info("grade detail: %s", json.dumps(grade.get("detail"))[:1200])
        logger.info("tail text: %r", tail[:900])
    logger.info("rows=%d", len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[repair] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--steering", default="")
    parser.add_argument("--report", default="")
    parser.add_argument("--regrade", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.report:
        if args.report == "family":
            for name in sorted(
                str(path)
                for path in common.StoragePath(
                    f"{common.OUTPUT}/repaired/{args.version}/{args.family}/*.jsonl.gz"
                ).glob()
            ):
                report(name)
        else:
            report(args.report)
        return
    if args.regrade:
        regrade(args.family, args.version)
        return
    endpoints = common.read_endpoints()
    rows = compact_rows(args.family)
    rows.sort(key=lambda row: hashlib.sha256(row["attempt"]["rollout_id"].encode()).hexdigest())
    rows = rows[args.offset : args.offset + args.limit]
    logger.info("family=%s rows=%d endpoints=%d workers=%d", args.family, len(rows), len(endpoints), args.workers)
    target = f"{common.OUTPUT}/repaired/{args.version}/{args.family}/part-{args.offset:05d}.jsonl.gz"
    done: dict[str, dict[str, Any]] = {}
    if common.StoragePath(target).isfile():
        with common.StoragePath(target).open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if line.strip():
                    existing = json.loads(line)
                    if (existing.get("grade") or {}).get("reward") == 1.0:
                        done[existing["rollout_id"]] = existing
    results = list(done.values())

    def process(index: int, row: dict[str, Any]) -> dict[str, Any] | None:
        attempt = row["attempt"]
        reference = row.get("reference") or {}
        if reference.get("reference_ok") is False:
            return {
                **attempt,
                "status": "skipped",
                "stage": "reference",
                "detail": "the task reference does not grade to full credit",
            }
        if attempt["rollout_id"] in done:
            return None
        try:
            spec = TaskSpec.model_validate(common.task_spec_blob(attempt["task_id"]))
        except Exception as error:
            return {**attempt, "status": "failed", "stage": "spec", "detail": str(error)[:500]}
        endpoint = endpoints[index % len(endpoints)]
        logger.info("[%d/%d] %s %s", index + 1, len(rows), attempt["task_id"][:48], attempt["rollout_id"][:12])
        repair, tries = repair_with_retries(row, spec, endpoint, args.steering, args.retries)
        record = {
            **attempt,
            "status": repair.status,
            "stage": repair.stage,
            "detail": repair.detail,
            "cut": repair.cut,
            "locate": repair.locate,
            "rewrite": repair.rewrite,
            "tail": repair.tail,
            "messages": repair.messages,
            "replay": repair.replay,
            "grade": repair.grade,
            "history": repair.history,
            "model": endpoint.model,
            "prompt_versions": {"locate": "v1", "rewrite": "v1", "continue": "v1"},
            "steering": args.steering or None,
            "retries_used": tries,
        }
        logger.info(
            "[%d/%d] status=%s reward=%s retries=%d",
            index + 1,
            len(rows),
            record["status"],
            (record["grade"] or {}).get("reward"),
            tries,
        )
        return record

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process, index, row) for index, row in enumerate(rows)]
        for future in futures:
            batch = future.result()
            if batch is not None:
                results.append(batch)
    common.StoragePath(target).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in results).encode()))
    logger.info("wrote %s rows=%d", target, len(results))


if __name__ == "__main__":
    main()
