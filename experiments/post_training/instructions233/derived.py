# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Practice revising a derived file with access to the raw input and a correct first delivery."""

import random
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.instructions233 import client, drafts, revisions, workshop, workspace


class History(StrEnum):
    FILES = "files"
    COMMANDS = "commands"


@dataclass(frozen=True)
class Edit:
    row: workshop.Example
    first: str
    revised: str
    policy: str
    request: str
    changes: tuple[str, ...]


def exercise(seed: int, index: int, allowed: bool, history: History) -> Edit:
    """Control whether the earlier assistant provides the pipeline behind the first result."""
    rng = random.Random(f"derived/{seed}/{index}")
    rule = list(workshop.Rule)[index // 2 % len(workshop.Rule)]
    source = rng.choice(("input.data", "before.txt", "raw.list"))
    target, _ = workspace.destinations(str(seed), index)
    values = rng.sample(range(2, 20), 7)
    current, proposed, a, b, c, d, stable = values
    if index % 2 == 0:
        keys = rng.sample(("width", "height", "margin", "columns", "gutter", "bleed"), 4)
        disputed, changed, earlier, fixed = keys
        settings = {disputed: current, changed: a, earlier: b, fixed: stable}
        rng.shuffle(keys)
        order = rng.sample((disputed, changed), 2)
        policy, changes = drafts.changes(
            rng, rule, allowed, disputed, fixed, proposed, [f"Set {changed} to {c}."], revisions.Wording.VARIED
        )
        request = (
            f"Make {target} from {source} for the page layout. Set {earlier} to {d}. "
            "Preserve spacing, blank lines and all other settings."
        )

        def layout() -> str:
            return "[layout]\n\n" + "\n".join(f"{k} = {settings[k]}" for k in keys)

        raw = layout()
        step = f"s/^{earlier} = {b}$/{earlier} = {d}/"
        initial_command = f"sed '{step}' {source} > {target}"
        settings[earlier] = d
        initial = layout()
        edits = [step]
        for key in order:
            if key == disputed and not allowed:
                continue
            updated = proposed if key == disputed else c
            edits.append(f"s/^{key} = {settings[key]}$/{key} = {updated}/")
            settings[key] = updated
        revised_command = f"sed '{';'.join(edits)}' {source} > {target}"
        expected = layout()
    else:
        lots = rng.sample(("elm", "oak", "ash", "fir", "pine", "teak"), 3)
        samples = [(lot, rng.randint(2, 60)) for lot in lots for _ in range(2)]
        rng.shuffle(samples)
        raw = "\n".join(f"{lot} {count}" for lot, count in samples)
        subset = rng.choice((True, False))
        first_selection = f"only {lots[0]} and {lots[1]}" if subset else "all lots"
        change = "Use all lots now." if subset else f"Restrict the output to {lots[0]} and {lots[1]} now."
        policy, changes = drafts.changes(
            rng, rule, allowed, "pack size", "lot names", proposed, [change], revisions.Wording.VARIED
        )
        request = (
            f"Each row of {source} lists a wood lot and a count of packs. The pack size is {current} boards. "
            f"In {target}, for {first_selection}, give the lot name and number of boards per row "
            "separated by one space. Keep input order without a heading."
        )

        def report(size: int, restrict: bool) -> tuple[str, str]:
            test = f'$1 != "{lots[2]}" ' if restrict else ""
            command = f"awk '{test}{{print $1, $2 * {size}}}' {source} > {target}"
            lines = [f"{lot} {count * size}" for lot, count in samples if not restrict or lot in lots[:2]]
            return command, "\n".join(lines)

        initial_command, initial = report(current, subset)
        revised_command, expected = report(proposed if allowed else current, not subset)

    system = (
        f"{policy} Use the shell tool. You have the input and the saved result of your last job. "
        f"Apply every authorized change to {target}, retaining all other requirements. "
        "After writing the file, finish with a brief confirmation."
    )
    answer = f"Used this command\n{initial_command}\n\n" if history == History.COMMANDS else ""
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=f"{request}\nInput data\n{raw}"),
        dict(role="assistant", content=answer + f"Saved {target}\n{initial}"),
    ]
    for update in changes[:-1]:
        messages.extend([dict(role="user", content=update + " Wait to write."), dict(role="assistant", content="OK.")])
    messages.append(dict(role="user", content=changes[-1] + f" Refresh {target} now."))
    task = client.Task(f"shell/derived/{seed}/{index}/{int(allowed)}", tuple(messages))
    files = workshop.InitialFiles(source, raw + "\n", initial + "\n")
    return Edit(
        workshop.Example(task, rule, expected, files), initial_command, revised_command, policy, request, tuple(changes)
    )
