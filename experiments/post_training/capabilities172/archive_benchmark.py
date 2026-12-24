# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure contention and read back every synthetic answer using FineStore's in-memory S3 simulator."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass

import click
from finestore.rl.rollout_commits import GroupedRolloutLog
from finestore.rl.rollouts import (
    ChatMessage,
    GradeStatus,
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutLog,
    RolloutMessage,
    RolloutOutcome,
    RolloutRecord,
    iter_rollouts,
)
from finestore.testing.simulated_s3 import simulated_s3

WRITERS = 4
THREADS_PER_WRITER = 16
ROOT = "s3://finestore-tests/rollout-commit-comparison"


@dataclass(frozen=True)
class Measurement:
    groups: int
    replies: int
    limit: int
    seconds: float
    requests: int
    successes: int
    conflicts: int
    bytes_written: int


def synthetic_record(group: int, copy: int, copies: int) -> RolloutRecord:
    """Make distinguishable rollout and conversation keys with nontrivial token evidence."""
    key = f"rollout-{group:05}-{copy}"
    attempt = RolloutAttempt(
        attempt_id="synthetic",
        rollout_id=key,
        phase="train" if copies > 1 else "eval",
        group_id=f"group-{group:05}",
        repetition_index=copy,
        retry_index=0,
        finished_at_ms=group * copies + copy,
        task_id="archive",
        native_uid=str(group),
        harness="local",
        sampling_json="{}",
        stop_reason="stop",
        outcome=RolloutOutcome(status=GradeStatus.GRADED, reward=float((group + copy) % 2)),
    )
    generation = ModelGeneration(
        prompt_token_ids=[group] * 64,
        response_token_ids=list(range(copy, copy + 256)),
        logprobs=[-0.5] * 256,
        response_policy_steps=[group // 128] * 256,
        request_options_json="{}",
        stop_reason="stop",
    )
    message = RolloutMessage(message=ChatMessage(role="assistant", content=key), generation=generation)
    conversation = RolloutConversation(
        attempt_id=attempt.attempt_id, rollout_id=key, conversation_index=0, messages=[message]
    )
    return RolloutRecord(attempt, (conversation,))


def measure(groups: list[list[RolloutRecord]], limit: int, latency: float, time_scale: float) -> Measurement:
    """Time a burst of ready groups. Exclude log initialization, shutdown and verification from request counts."""
    path = f"{ROOT}/{len(groups)}-{limit}"
    with simulated_s3(latency=latency, time_scale=time_scale) as fs, ExitStack() as stack:
        logs: list[GroupedRolloutLog | RolloutLog] = []
        for _ in range(WRITERS):
            native = RolloutLog(path)
            writer = GroupedRolloutLog(native, max_groups=limit) if limit > 1 else native
            stack.callback(writer.close)
            logs.append(writer)
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=THREADS_PER_WRITER)) for _ in logs]
        before = fs.log.snapshot()
        start = time.monotonic()
        writes = []
        for i, group in enumerate(groups):
            index = i % len(pools)
            writes.append(pools[index].submit(logs[index].write, group, {}))
        for result in writes:
            result.result()
        elapsed = time.monotonic() - start
        delta = fs.log.delta(before)
        stack.close()
        expected = [row for group in groups for row in group]
        if list(iter_rollouts(path, attempt_id="synthetic")) != expected:
            raise ValueError("Round trip changed the synthetic attempts or conversations")
        return Measurement(
            len(groups),
            len(expected),
            limit,
            elapsed,
            delta.total(),
            delta.cas_successes,
            delta.cas_conflicts,
            delta.bytes_written,
        )


@click.command()
@click.option("--latency", default=0.05, type=click.FloatRange(min=0))
@click.option("--time-scale", default=0.1, type=click.FloatRange(min=0))
@click.option("--limits", default="1,16")
def main(latency: float, time_scale: float, limits: str) -> None:
    """Compare a single training batch and a single in-training evaluation burst."""
    for size, copies in ((128, 4), (144, 1)):
        groups = [[synthetic_record(i, j, copies) for j in range(copies)] for i in range(size)]
        for limit in map(int, limits.split(",")):
            if limit < 1:
                raise click.BadParameter("Commit limits must be positive")
            click.echo(json.dumps(asdict(measure(groups, limit, latency, time_scale)), sort_keys=True))


if __name__ == "__main__":
    main()
