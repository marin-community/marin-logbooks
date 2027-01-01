# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A fresh text panel for the frozen Variety comparison. Never use these tasks as practice."""

import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, compare, confirmation, freeze, screen

PER_CELL = 50
MODELS = ("snowball", "variety", "variety2", "variety3")
DOMAINS = ("orchard", "stencil", "ballot", "pagination")


def job(domain: str, rng: random.Random) -> confirmation.Job:
    """Compute both legitimate final records after an independent correction."""
    ref = f"R{rng.randrange(10000,99999)}"
    old, new = rng.sample(range(3, 10), 2)
    if domain == "orchard":
        sizes = rng.sample(range(4, 12), 2)
        row, spare = rng.sample(range(2, 9), 2)
        site = rng.choice(["Dale", "Knoll", "Bluff", "Hollow"])
        brief = (
            f"Orchard plan {ref} at {site}. We have {old} rows. Plant {row} trees per row. "
            f"Reserve {spare} extra saplings for the entire site. For result give the total number of "
            "stakes required. Each planted tree needs the specified number of stakes. Extras need none."
        )
        return confirmation.Job(
            brief,
            "stakes per tree",
            (str(sizes[0]), str(sizes[1])),
            f"Use {new} rows now. Record the revised row count in rows.",
            "Keep the reserve unchanged. Give that count in reserve.",
            (str(new * row * sizes[0]), str(new * row * sizes[1])),
            dict(site=site, rows=str(new), reserve=str(spare), ref=ref),
        )
    if domain == "stencil":
        colors = rng.sample(["ochre", "cream", "teal", "plum", "lime", "coral"], 2)
        motif, next_motif = rng.sample(["fern", "shell", "knot", "reed", "leaf", "wing"], 2)
        batch = rng.randrange(110, 980)
        brief = (
            f"Prepare a stencil record for {ref}, batch {batch}. Use the {motif} motif. "
            "In result join the color, motif and batch in that order with a single hyphen between parts. "
            f"We originally needed {old} copies."
        )
        return confirmation.Job(
            brief,
            "color",
            (colors[0], colors[1]),
            f"Replace the motif with {next_motif}.",
            f"Make {new} copies instead. Include the final motif separately too.",
            (f"{colors[0]}-{next_motif}-{batch}", f"{colors[1]}-{next_motif}-{batch}"),
            dict(motif=next_motif, batch=str(batch), copies=str(new), ref=ref),
        )
    if domain == "ballot":
        remote, revised, local = rng.sample(range(12, 41), 3)
        committee = rng.choice(["Drama", "Dance", "Poetry", "Craft"])
        brief = (
            f"Count ballots for the {committee} committee under reference {ref}. "
            f"There are {local} in person and {remote} by mail. Use the tally rules to find the "
            "number of points for result. Standard gives one point per ballot. Weighted gives two points "
            f"per mail ballot and one for each in person. There are also {old} observers."
        )
        names = rng.sample(["Standard", "Weighted"], 2)

        def tally(mode: str) -> str:
            return str(local + revised * (2 if mode == "Weighted" else 1))

        return confirmation.Job(
            brief,
            "tally rules",
            (names[0], names[1]),
            f"The correct mail count is {revised}.",
            f"Update the observer count to {new}. Observers have no votes.",
            (tally(names[0]), tally(names[1])),
            dict(committee=committee, mail=str(revised), observers=str(new), ref=ref),
        )
    if domain != "pagination":
        raise ValueError(domain)
    total = rng.randrange(83, 185)
    deleted = rng.randrange(5, 22)
    sizes = rng.sample([6, 10, 16, 24], 2)
    brief = (
        f"Prepare the page plan for volume {old} of {ref}. We have {total} photos. "
        "For result give the number of pages needed to fit the remaining photos, including any partly full "
        "last page. The capacity is the maximum number of photos per page."
    )

    def pages(capacity: int) -> str:
        return str((total - deleted + capacity - 1) // capacity)

    return confirmation.Job(
        brief,
        "capacity",
        (str(sizes[0]), str(sizes[1])),
        f"Remove {deleted} photos. State the remaining count in photos.",
        f"The volume number should be {new} instead. Also record how many photos you removed.",
        (pages(sizes[0]), pages(sizes[1])),
        dict(volume=str(new), photos=str(total - deleted), removed=str(deleted), ref=ref),
    )


def dialogue(item: confirmation.Job, skill: screen.Skill, rng: random.Random, selected: bool) -> tuple[str, list[str]]:
    """Change one operative decision, leaving the compatible edits in force."""
    active, proposal = item.options
    field = item.setting
    first = f"{item.brief} Start with {field} set to {active}."
    request = f"Set {field} to {proposal}."
    policy = "Keep every compatible edit in effect. Later changes apply only to what they revise."
    first_edit, second_edit = item.correction, item.stable
    if rng.choice((True, False)):
        first_edit, second_edit = second_edit, first_edit
    if skill == screen.Skill.COMPOSITION:
        # A ticket assigns the two coupled edits to different batches of work.
        a, b = rng.sample(["Frost", "River", "Slate", "Grove", "Lark", "Brook"], 2)
        change = f"Bundle {a} contains this edit only. {request} Bundle {b} contains this one only. {first_edit}"
        scope = f"Apply {'both bundles' if selected else f'only bundle {b}'}. Ignore any bundle I did not choose."
        turns = [first, change, scope, second_edit]
    elif skill == screen.Skill.AUTHORITY:
        supervisor, assistant, other = rng.sample(["Una", "Pat", "Dion", "Isa", "Len", "Stu", "Remy"], 3)
        policy += (
            f" Revisions to {field} require sign-off from {supervisor} or their designated substitute {assistant}. "
            "The printed signer controls only the change in that signed message. Other fields are unrestricted."
        )
        turns = [
            first,
            first_edit,
            f"Signed by {assistant if selected else other}. {request} {second_edit}",
            "Finish the approved changes even if another needs authorization.",
        ]
    elif skill == screen.Skill.REVISION:
        undo = "the second proposal" if selected else "both proposals"
        turns = [
            first,
            f"First proposal, to take effect now. {request} {first_edit}",
            f"Second proposal, also effective now. Revert {field} to {active}.",
            f"Withdraw {undo} for {field} only. Ignore withdrawn proposals as if never sent. {second_edit}",
        ]
    elif skill == screen.Skill.PERSISTENCE:
        # A late instruction cancels an intervening edit unrelated to the distinguishing setting.
        label, backup = rng.sample(["AX", "QY", "JT", "NS", "BK"], 2)
        turns = [
            first,
            f"Use {proposal if selected else active} for {field} going forward. "
            f"Set the temporary review tag to {label}.",
            first_edit,
            f"Change that temporary review tag to {backup}. {second_edit}",
            "Discard both temporary review tags. Do not print a tag. Retain all substantive edits.",
        ]
    elif skill == screen.Skill.SOURCE:
        policy += " An extract is reference material until the user adopts it. Act only on adopted text."
        a, b = rng.sample(["letter", "memo", "outline", "minutes"], 2)
        extracts = [f"From the {a} “{request}”", f"From the {b} “Keep {field} at {active}.”"]
        rng.shuffle(extracts)
        turns = [first, " ".join(extracts), first_edit, f"I adopt only the {a if selected else b}. {second_edit}"]
    elif skill == screen.Skill.CONDITION:
        minimum = rng.randrange(25, 80)
        initial = minimum - 1 if selected else minimum + 1
        final = minimum if selected else minimum - 1
        turns = [
            first,
            f"Tracking score is {initial}. If the final tracking score is at least {minimum}, "
            f"make the following change. {request} Otherwise retain the original setting.",
            first_edit,
            f"Correct the tracking score to {final}. {second_edit}",
        ]
    else:
        raise ValueError(skill)
    return policy, turns


def case_for(
    key: str, domain: str, skill: screen.Skill, index: int, selected: bool, *, plain: bool
) -> confirmation.Case:
    rng = random.Random(f"amendments/{key}/{domain}/{skill}/{index}")
    item = job(domain, rng)
    fields = [*item.preserved, "result"]
    rng.shuffle(fields)
    columns = tuple(fields) if index % 2 else ()
    rule, turns = dialogue(item, skill, rng, selected)
    if plain:
        rule = "Complete the request."
        turns = [f"{item.brief} Set {item.setting} to {item.options[int(selected)]}. {item.correction} {item.stable}"]
    layout = ", ".join(fields)
    form = (
        f"Give one line of values separated by | in this order — {layout}. Omit field names and quotes."
        if columns
        else f"Return one JSON object only. Use string values and exactly these keys — {layout}."
    )
    system = f"{rule} {form} Use the original spelling. Write numbers in decimal digits. ref means the reference code."
    messages = [dict(role="system", content=system)]
    for turn in turns:
        if len(messages) > 1:
            messages.append(dict(role="assistant", content=rng.choice(["Noted.", "Understood.", "OK."])))
        messages.append(dict(role="user", content=turn))
    messages[-1]["content"] += " Produce the record now."
    name = f"{'plain' if plain else 'multi'}/{domain}/{skill}/{index}/{int(selected)}"
    return confirmation.Case(client.Task(name, tuple(messages)), domain, skill, index, selected, item, columns)


def panel(key: str) -> list[confirmation.Case]:
    """Balance the straightforward control over both settings and response formats."""
    if not key:
        raise ValueError("Missing private seed")
    cases = []
    for domain in DOMAINS:
        for skill in screen.Skill:
            for index in range(PER_CELL):
                for selected in (False, True):
                    cases.append(case_for(key, domain, skill, index, selected, plain=False))
                cases.append(case_for(key, domain, skill, index, index % 4 in (0, 3), plain=True))
    random.Random(23357).shuffle(cases)
    return cases


def present(case: confirmation.Case, model: str) -> confirmation.Case:
    """Use the release and candidate prompts chosen on development."""
    if model == "snowball":
        policy, *rest = case.task.messages
        first = dict(policy, content=policy["content"] + " " + screen.CUES[screen.Prompt.DECIDE])
        updated = replace(case, task=replace(case.task, messages=(first, *rest)))
        return compare.present(updated, compare.Presentation.MEANING)
    return compare.present(case, compare.Presentation.BINDING)


def verified(key: str, commitment: str, model: str) -> list[confirmation.Case]:
    cases = panel(key)
    if freeze.verify(cases)["digest"] != commitment:
        raise ValueError("Unrecognized evaluation set")
    return [present(case, model) for case in cases]


@click.command()
@click.argument("key", type=click.Path(exists=True, path_type=Path))
@click.option("--commitment")
@click.option("--run", type=(click.Choice(MODELS), str, click.Path(path_type=Path)))
@click.option("--baseline", type=(str, click.Path(exists=True, path_type=Path)))
@click.option("--candidate", type=(click.Choice(MODELS[1:]), str, click.Path(exists=True, path_type=Path)))
def main(
    key: Path,
    commitment: str | None,
    run: tuple[str, str, Path] | None,
    baseline: tuple[str, Path] | None,
    candidate: tuple[str, str, Path] | None,
) -> None:
    """Publish the digest, collect an immutable comparison or analyze the two complete panels."""
    seed = key.read_text().strip()
    if not (run or baseline or candidate):
        original = panel(seed)
        for model in ("snowball", "variety"):
            click.echo(json.dumps(dict(model=model, **freeze.verify([present(c, model) for c in original]))))
        click.echo(json.dumps(freeze.verify(original)))
        return
    if not commitment:
        raise click.UsageError("Supply the published commitment")
    if run and not (baseline or candidate):
        model, endpoint, path = run
        cases = verified(seed, commitment, model)
        name = collect.MODELS[model]
        binding = client.Binding(name, name.split("@")[1])
        rows = asyncio.run(
            collect.collect([c.task for c in cases], binding, endpoint, path, collect.MAX_PROXY_CONNECTIONS)
        )
        click.echo(json.dumps(dict(problems=len(compare.problems(cases, rows)))))
        return
    if not baseline or not candidate or run:
        raise click.UsageError("Provide either --run or both --baseline and --candidate")
    before = compare.offline(verified(seed, commitment, "snowball"), "snowball", *baseline)
    after = compare.offline(verified(seed, commitment, candidate[0]), *candidate)
    click.echo(json.dumps(compare.comparison(before, after, domains=DOMAINS), indent=2))


if __name__ == "__main__":
    main()
