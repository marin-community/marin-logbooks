# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce claimed agent successes in fresh guests, then compare paired policies."""

import asyncio
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import click
import numpy as np
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import client, collect, live, screen, transfer

COMMITMENT = "951a41b492a4183a5a44e6d3376e6c9f40cc33478eeeacef1cc36eece457a136"


@dataclass(frozen=True)
class Attempt:
    passed: bool
    tokens: int
    calls: int


async def replay(factory: ShellSimMachineFactory, case: live.Assignment, row: dict) -> Attempt:
    """Recreate both file states using only the actions. Never run model text on the host."""
    trace = row["trace"]
    tokens = sum(action["tokens"] for action in trace)
    if not trace or tokens != row["tokens"] or tokens <= 0:
        raise ValueError("Invalid token accounting")
    if not row["passed"]:
        return Attempt(False, tokens, len(trace))

    actions = iter(trace)

    async def send(route, body):
        action = next(actions)
        finish = "tool_calls" if "calls" in action else "stop"
        if action["finish"] != finish or not 0 < action["tokens"] <= body["max_tokens"]:
            raise ValueError("Invalid successful completion")
        choice = {"message": {"content": action["action"]}, "finish_reason": action["finish"]}
        if "calls" in action:
            choice = {"message": {"tool_calls": action["calls"]}, "finish_reason": "tool_calls"}
        return {
            "choices": [choice],
            "usage": {"completion_tokens": action["tokens"]},
        }

    result = await live.episode(
        factory, send, row["model"], case, screen.Prompt(row["prompt"]), live.ActionMode(row["action_mode"])
    )
    if not result["passed"] or result["trace"] != trace or result["stages"] != row["stages"]:
        raise ValueError("Cannot reproduce a claimed success")
    return Attempt(True, tokens, len(trace))


async def audit(
    cases: list[live.Assignment], prompt: screen.Prompt, mode: live.ActionMode, model: str, endpoint: str, path: Path
) -> dict[tuple[str, int, bool], Attempt]:
    by_digest = {client._digest(asdict(c)): c for c in cases}
    out = {}
    factory = ShellSimMachineFactory()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["action_mode"] != mode:
            raise ValueError("Mismatched workspace protocol")
        if row["prompt"] != prompt or row["model"] != collect.MODELS[model] or row["endpoint"] != endpoint:
            raise ValueError("Mismatched run identity")
        case = by_digest.pop(row["fixture"])
        if case.allowed != row["allowed"] or case.number != row["case"]:
            raise ValueError("Mismatched assignment")
        out[case.output_name, case.number, case.allowed] = await replay(factory, case, row)
    if by_digest or len(out) != len(cases):
        raise ValueError("Incomplete or duplicate panel")
    return out


def comparison(baseline: dict[tuple[str, int, bool], Attempt], candidate: dict[tuple[str, int, bool], Attempt]) -> dict:
    """Pair the two sides of each fixture before resampling within workflow."""
    if baseline.keys() != candidate.keys():
        raise ValueError("Different panels")
    rng = np.random.default_rng(23333)
    samples = np.zeros(10000)
    report = {}
    wins = losses = n = 0
    for name in sorted({k[0] for k in baseline}):
        indices = sorted({k[1] for k in baseline if k[0] == name})
        before, after = [
            np.array([int(all(panel[name, i, side].passed for side in [False, True])) for i in indices])
            for panel in (baseline, candidate)
        ]
        diffs = after - before
        wins += int((diffs == 1).sum())
        losses += int((diffs == -1).sum())
        samples += rng.choice(diffs, (len(samples), len(indices))).sum(axis=1)
        report[name] = dict(pairs=len(indices), baseline=before.mean(), candidate=after.mean())
        n += len(indices)
    lower, upper = np.quantile(samples / n, [0.025, 0.975])
    ratio = sum(a.tokens for a in candidate.values()) / sum(a.tokens for a in baseline.values())
    return dict(
        pairs=n,
        wins=wins,
        losses=losses,
        delta=(wins - losses) / n,
        interval=[lower, upper],
        baseline=mean(item["baseline"] for item in report.values()),
        candidate=mean(item["candidate"] for item in report.values()),
        domains=report,
        token_ratio=ratio,
        mean_calls=[mean(a.calls for a in panel.values()) for panel in (baseline, candidate)],
        transferred=bool(10 * (wins - losses) >= n and lower > 0),
        within_token_budget=ratio <= 1.25,
    )


@click.command()
@click.argument("key", type=click.Path(path_type=Path, exists=True))
@click.option("--prompt", type=click.Choice([prompt.value for prompt in screen.CUES]), required=True)
@click.option("--action-mode", type=click.Choice([v.value for v in live.ActionMode]), default="native")
@click.option("--baseline-action-mode", type=click.Choice([v.value for v in live.ActionMode]))
@click.option("--baseline", type=(str, click.Path(path_type=Path, exists=True)), required=True)
@click.option(
    "--candidate",
    type=(click.Choice(collect.CHECKPOINTS), str, click.Path(path_type=Path, exists=True)),
    required=True,
)
def main(
    key: Path,
    prompt: str,
    action_mode: str,
    baseline_action_mode: str | None,
    baseline: tuple[str, Path],
    candidate: tuple[str, str, Path],
):
    cases = transfer.panel(key.read_text().strip())
    if client._digest([asdict(c) for c in cases]) != COMMITMENT:
        raise ValueError("Transfer fixtures changed")
    selected = screen.Prompt(prompt)
    mode = live.ActionMode(action_mode)
    control = live.ActionMode(baseline_action_mode or action_mode)
    before = asyncio.run(audit(cases, selected, control, "snowball", *baseline))
    after = asyncio.run(audit(cases, selected, mode, *candidate))
    result = dict(baseline_action_mode=control, action_mode=mode, **comparison(before, after))
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
