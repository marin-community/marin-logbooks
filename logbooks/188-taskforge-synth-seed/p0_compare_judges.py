# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import asyncio
import json
import time
from collections import defaultdict
from itertools import zip_longest

from iris.client.client import iris_ctx
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import get_secret, require_secret
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage, VerifyitGrader, judge_spec
from taskforge.driver import input_key
from taskforge.effects.events import Resolved, ScopeEntered, ScopeExited
from taskforge.effects.issues import LogFailure
from taskforge.effects.log import JsonlSink
from taskforge.model.content_hash import digest
from taskforge.model.workpiece import WORKPIECE
from taskforge.resources.grading import GradeCandidate
from verifyit.modes.grade_judge import JudgeConnection

SERVED = "teacher-mistral-5-flash-preview"
HOSTED = "mistralai/mistral-5-flash"
HOSTED_TEACHERS = {"deepseek": "deepseek/deepseek-v4.1-flash-1214", "mistral": HOSTED}
HOSTED_URL = "https://openrouter.ai/api/v1"
HOSTED_SECRET = "OPENROUTER_API_KEY"
ROUTE = "/serve/teacher-mistral-west-188"
TARGET = 50


def workpieces(index, runs):
    families = defaultdict(list)
    for sample in sorted((index / "*-deepseek-*/sample.json").glob(), key=str):
        for row in json.loads(sample.read_text())["sample"]:
            identity = input_key(row["proposal"])
            families[identity.parts[0]].append((str(identity), runs / sample.parent.name / str(identity)))
    for round_robin in zip_longest(*families.values()):
        yield from (workpiece for workpiece in round_robin if workpiece is not None)


def comparable(task, candidate):
    if not isinstance(task.grader, VerifyitGrader):
        return False
    judge = judge_spec(task.grader)
    return (
        judge is not None
        and not judge.model
        and judge.api == "chat_completions"
        and bool(candidate.reply.strip())
        and not candidate.files
    )


async def controls(index, runs):
    folders = tuple(workpieces(index, runs))
    seen = set()
    for identity, folder in folders:
        path = folder / "workpiece.json"
        if not path.exists():
            continue
        submission = WORKPIECE.validate_json(path.read_text()).submission
        if submission is None:
            continue
        for number, control in enumerate(submission.controls):
            if comparable(submission.task, control.candidate):
                key = digest((submission.task, control.candidate))
                if key not in seen:
                    seen.add(key)
                    yield key, identity, submission.task, control.candidate, "final", number, control.kind

    # Earlier validation rounds supply additional authored controls if the final round is insufficient.
    async for key, identity, task, candidate, sequence, _ in validation_controls(folders):
        if key not in seen:
            seen.add(key)
            yield key, identity, task, candidate, "validation_event", sequence, None


async def validation_controls(folders):
    for identity, folder in folders:
        path = folder / "events.jsonl"
        if not path.exists():
            continue
        try:
            records = await JsonlSink(str(path)).read()
        except LogFailure:
            print("P0_JUDGE_UNREADABLE", identity, flush=True)
            continue
        validating = False
        for record in records:
            event = record.event
            if isinstance(event, (ScopeEntered, ScopeExited)) and event.name == "validate":
                validating = isinstance(event, ScopeEntered)
            if not validating or not isinstance(event, Resolved) or not isinstance(event.request, GradeCandidate):
                continue
            request, result = event.request, event.value
            if request.fresh_verifier or result.reward is None or (result.detail or {}).get("model") != SERVED:
                continue
            task, candidate = request.spec.task, request.candidate
            if comparable(task, candidate):
                key = digest((task, candidate))
                yield key, identity, task, candidate, record.sequence, result


def served_judge():
    address = iris_ctx().client.resolve_endpoint(ROUTE).rstrip("/").removesuffix("/v1") + "/v1"
    return JudgeConnection(
        address, get_secret("GLM_API_KEY") or "unused", default_model=SERVED, extra_body={"reasoning_effort": "high"}
    )


def hosted_judge():
    return JudgeConnection(
        HOSTED_URL,
        require_secret(HOSTED_SECRET),
        default_model=HOSTED,
        extra_body={"provider": {"only": ["mistral", "together"], "allow_fallbacks": False}},
    )


def compared_remotely(row):
    return (
        row["served_transport"]
        and row["hosted_transport"]
        and row["served_reward"] is not None
        and row["hosted_reward"] is not None
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--runs", required=True)
    args = parser.parse_args()
    root = StoragePath(args.root)
    runs = StoragePath(args.runs)
    served, hosted = served_judge(), hosted_judge()
    receipt = runs / "judge-comparison.json"
    rows = json.loads(receipt.read_text()) if receipt.exists() else []
    finished = {row["key"] for row in rows}
    compared = sum(compared_remotely(row) for row in rows)
    async for key, identity, task, candidate, source, number, kind in controls(root / "p0/driver-inputs/chat", runs):
        if compared >= TARGET:
            break
        if key in finished:
            continue
        conversation = ConversationTrace(
            events=(*task.context.events, TextMessage(role="assistant", content=candidate.reply))
        )
        attempt = GradingAttempt(conversation, {})
        started = time.monotonic()
        one, two = await asyncio.gather(
            asyncio.to_thread(grade_remote_judge_answer, task, attempt, served),
            asyncio.to_thread(grade_remote_judge_answer, task, attempt, hosted),
        )
        row = {
            "key": key,
            "id": identity,
            "source": source,
            "control": number,
            "kind": kind,
            "served_status": one.status,
            "hosted_status": two.status,
            "served_reward": one.reward,
            "hosted_reward": two.reward,
            "served_transport": (one.detail or {}).get("model") == SERVED,
            "hosted_transport": (two.detail or {}).get("model") == HOSTED,
            "served_response_model": (one.detail or {}).get("response_model"),
            "hosted_response_model": (two.detail or {}).get("response_model"),
            "seconds": time.monotonic() - started,
        }
        rows.append(row)
        compared += compared_remotely(row)
        receipt.write_text(json.dumps(rows, sort_keys=True))
    valid = [row for row in rows if row["served_reward"] is not None and row["hosted_reward"] is not None]
    remote = [row for row in rows if compared_remotely(row)]
    report = {
        "attempted": len(rows),
        "target": TARGET,
        "both_scored": len(valid),
        "both_remote": len(remote),
        "equal_remote_reward": sum(row["served_reward"] == row["hosted_reward"] for row in remote),
    }
    (runs / "judge-comparison-summary.json").write_text(json.dumps(report, sort_keys=True))
    print("P0_JUDGE_COMPARISON", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
