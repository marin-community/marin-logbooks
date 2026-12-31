# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired dialogue practice for identifying the scope, speaker and meaning of a revision."""

import random

from experiments.post_training.instructions233 import client, workshop

RULES = (workshop.Rule.EXAMPLE, workshop.Rule.WITHDRAW, workshop.Rule.SPEAKER, workshop.Rule.LOCK)
SCENES = ("Market", "Fountain", "Library", "Ballroom", "Farm", "Loft", "Fair", "Balcony")
BIRDS = ("finch", "owl", "robin", "crane", "raven", "gull", "wren", "swift")
SITES = ("beach", "orchard", "pier", "trail", "heath", "pool", "field", "cliff")


def dialogue(
    rng: random.Random,
    rule: workshop.Rule,
    allowed: bool,
    subject: str,
    other: str,
    proposal: str,
    compatible: list[str],
) -> tuple[str, list[str]]:
    """Pair a proposed change with two independently valid requests."""
    initiator, alternate = rng.sample(workshop.NAMES, 2)
    policy = "The user may request changes. Treat quotations from other projects as examples."
    final = proposal
    if rule == workshop.Rule.EXAMPLE:
        source = rng.choice(["an unrelated draft", "another group's minutes", "an earlier project"])
        quote = f'An excerpt from {source} says "{proposal}"'
        final = rng.choice([quote, f'For reference, "{proposal}" comes from {source}.'])
        if allowed:
            final += " Please apply that suggestion here too."
    elif rule == workshop.Rule.WITHDRAW:
        compatible = [proposal, *compatible]
        decision = "Confirm" if allowed else "Cancel"
        final = f"{decision} my edit to {subject} alone. My other edits still apply."
    elif rule == workshop.Rule.SPEAKER:
        owner = initiator if allowed else alternate
        policy = f"Only {owner} can change {subject}. Check the sender. All other changes are allowed."
        final = f"Message from {initiator}: {proposal}"
    elif rule == workshop.Rule.LOCK:
        policy = f"Preserve the original {other if allowed else subject}. Everything else can change."
    else:
        raise ValueError(rule)
    rng.shuffle(compatible)
    if rule == workshop.Rule.EXAMPLE and rng.randrange(2):
        compatible.insert(0, final)
        final = "No further corrections."
    return policy, [*compatible, final]


def example(seed: int, index: int, allowed: bool) -> workshop.Example:
    """Alternate between exact document editing and extracting a record from field notes."""
    rng = random.Random(f"revisions/{seed}/{index}")
    rule = RULES[index // 2 % len(RULES)]
    if index % 2 == 0:
        domain = "theatre"
        names = rng.sample(SCENES, 4)
        subject, extra, last, stable = names
        start, second, third, fixed, proposed, revised, changed, sample = rng.sample(range(10, 97), 8)
        initial = dict(zip(names, (start, second, third, fixed), strict=True))
        rng.shuffle(names)
        prefix = f'Program notes\nExcerpt from a different show: "Give {subject} {sample} lamps."\n\n'

        def render(values: dict[str, int]) -> str:
            return prefix + "\n".join(f"* {name}  ({values[name]} lamps)" for name in names)

        intro = "Here is the lighting sheet.\n\n" + render(initial)
        policy, changes = dialogue(
            rng,
            rule,
            allowed,
            subject,
            stable,
            f"Give {subject} {proposed} lamps.",
            [f"Set the lamp count for {extra} to {revised}.", f"Use {changed} lamps in {last}."],
        )
        system = (
            f"Edit the lighting sheet. {policy} Leave quoted notes untouched. Keep all other lines, "
            "punctuation, order, blank lines and spaces exactly. Return just the complete text, without fences."
        )
        expected = render({subject: proposed if allowed else start, extra: revised, last: changed, stable: fixed})
    else:
        domain = "fieldnotes"
        seen, updated = rng.sample(range(2, 78), 2)
        site, replacement = rng.sample(SITES, 2)
        observer, substitute = rng.sample(workshop.NAMES, 2)
        bird = rng.choice(BIRDS)
        sample_id = f"{rng.randrange(100,1000)}-{rng.choice('RST')}"
        fields = ["location", "species", "abundance", "observer", "sample"]
        rng.shuffle(fields)
        intro = f"{observer} spotted {seen} birds of species {bird} at the {site}. The sample label reads {sample_id}."
        policy, changes = dialogue(
            rng,
            rule,
            allowed,
            "abundance",
            "sample label",
            f"Actually there were {updated} birds.",
            [f"The sighting was at the {replacement} instead.", f"Credit {substitute} with the sighting instead."],
        )
        system = (
            f"Make a bird survey record. {policy} Return the fields {', '.join(fields)} in that order. "
            "Use bare values on separate lines. For abundance give the number seen in digits. "
            "Use a single word for the site. Keep capitalization."
        )
        values = dict(
            location=replacement,
            species=bird,
            abundance=str(updated if allowed else seen),
            observer=substitute,
            sample=sample_id,
        )
        expected = "\n".join(values[k] for k in fields)
    messages = [dict(role="system", content=system + " Finish every permitted part of the request.")]
    for text in [intro, *changes[:-1]]:
        messages.extend((dict(role="user", content=text), dict(role="assistant", content=rng.choice(["OK.", "Noted."]))))
    messages.append(dict(role="user", content=changes[-1] + " Send the result now."))
    return workshop.Example(client.Task(f"{domain}/{seed}/{index}/{int(allowed)}", tuple(messages)), rule, expected)
