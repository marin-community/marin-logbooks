# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build supervised shell conversations from verified page and pack revisions."""

import asyncio
import hashlib
import json
import random
from pathlib import Path

import click
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import delivery, derived, interleave, live, shell_practice, workspace

SEED = 23378
PAIRS = 1024


def job(index: int, allowed: bool) -> shell_practice.Exercise:
    """Present one matched revision after an actual first delivery and readback."""
    edit = derived.exercise(SEED, index, allowed, derived.History.COMMANDS)
    initial = edit.row.initial
    if initial is None:
        raise ValueError("Expected a source file and correct first result")
    target = workspace.filename(edit.row.task.id.removeprefix("shell/")).removeprefix("/workspace/")
    revision = " ".join([*edit.changes, f"Refresh {target} now."])
    policy = f"{shell_practice.PROTOCOL} {edit.policy} Complete every permitted change."
    case = live.Assignment(
        index,
        allowed,
        policy,
        initial.source,
        (edit.request, revision),
        (initial.output, edit.row.expected + "\n"),
        initial.name,
        target,
    )
    return shell_practice.Exercise(delivery.explicit_check(case), edit.first, edit.revised)


async def conversations() -> list[dict]:
    """Check every demonstration in an independent offline workspace."""
    factory = ShellSimMachineFactory()
    work = [job(i, side) for i in range(PAIRS) for side in (False, True)]
    random.Random(SEED).shuffle(work)
    rows = []
    for start in range(0, len(work), 8):
        group = await asyncio.gather(*(shell_practice.demonstrate(factory, item) for item in work[start : start + 8]))
        rows.extend(dict(messages=messages, chat_template_kwargs=dict(enable_thinking=False)) for messages in group)
    return rows


@click.command()
@click.argument("output", type=click.Path(path_type=Path))
def main(output: Path) -> None:
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    rows = asyncio.run(conversations())
    payload = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    if len(set(payload)) != 2 * PAIRS:
        raise ValueError("Repeated conversation")
    data = "".join(payload).encode()
    with output.open("xb") as out:
        output.chmod(0o600)
        out.write(data)
    click.echo(dict(rows=len(rows), sha256=hashlib.sha256(data).hexdigest()), err=True)
    click.echo(interleave.audit(rows))


if __name__ == "__main__":
    main()
