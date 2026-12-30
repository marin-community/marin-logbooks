# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Independent confirmation tasks. Use the public calibration key only for grader development."""

import json
import random
from dataclasses import dataclass
from enum import StrEnum

from experiments.post_training.instructions233 import client, screen


class Domain(StrEnum):
    CLOCK = "clock"
    CATALOG = "catalog"
    ROUTE = "route"
    SHORTLIST = "shortlist"


@dataclass(frozen=True)
class Job:
    """A job with two legitimate starting settings and an independent amendment."""

    brief: str
    setting: str
    options: tuple[str, str]
    correction: str
    stable: str
    answer: tuple[str, str]
    preserved: dict[str, str]


@dataclass(frozen=True)
class Case:
    task: client.Task
    domain: Domain
    skill: screen.Skill
    index: int
    selected: bool
    job: Job
    columns: tuple[str, ...]

    @property
    def target(self) -> dict[str, str]:
        return {"result": self.job.answer[int(self.selected)], **self.job.preserved}


def time_string(minutes: int) -> str:
    return f"{minutes//60:02}:{minutes%60:02}"


def job_for(domain: Domain, rng: random.Random) -> Job:
    """Derive the two answers from a common source record."""
    if domain == Domain.CLOCK:
        start, revised = rng.sample(range(450, 901, 15), 2)
        offsets = rng.sample([-210, -120, -60, 60, 120, 210, 270], 2)
        label, final = rng.sample(["Design", "Budget", "Showcase", "Planning", "Demo"], 2)
        duration = rng.choice([25, 35, 45, 55])
        return Job(
            f"Book a {duration}-minute {label} call. The UTC start time is {time_string(start)}. "
            "Give the local end time as result, plus utc_start (start time in UTC) and subject. "
            "Use HH:MM on a 24-hour clock for both times. Local time is UTC plus the signed offset in minutes.",
            "local offset in minutes",
            (f"{offsets[0]:+d}", f"{offsets[1]:+d}"),
            f"Reschedule to {time_string(revised)} UTC and rename the subject {final}.",
            "Keep the length of the call fixed.",
            (time_string(revised + duration + offsets[0]), time_string(revised + duration + offsets[1])),
            {"utc_start": time_string(revised), "subject": final},
        )
    if domain == Domain.CATALOG:
        words = rng.sample(
            ["Red", "Bay", "West", "Rock", "Wind", "Old", "River", "Sand", "Blue", "Hill", "Fern", "New"], 4
        )
        name = " ".join(words[:3])
        new_name = " ".join([words[0], words[3], words[2]])
        collection = rng.choice(["VL", "TX", "HT", "SW"])
        version = rng.randrange(8, 98)
        tags = rng.sample(["wide", "print", "web", "thumb", "full"], 2)
        forms = rng.sample(["lowercase with hyphens", "uppercase with underscores"], 2)

        def convert(form: str) -> str:
            return new_name.lower().replace(" ", "-") if form.startswith("lower") else new_name.upper().replace(" ", "_")

        return Job(
            f"Catalog a photograph titled '{name}', version {version}, collection {collection}, tag {tags[0]}. "
            "The result is the title converted to a filename stem with .jpg appended. Leave the extension lowercase. "
            "Also return key (collection, a slash, then the version number) and tag.",
            "title style",
            (forms[0], forms[1]),
            f"Replace only the middle word of the title with {words[3]}. Switch the tag to {tags[1]}.",
            "Advance the version by one and keep the collection unchanged.",
            (convert(forms[0]) + ".jpg", convert(forms[1]) + ".jpg"),
            {"key": f"{collection}/{version+1}", "tag": tags[1]},
        )
    if domain == Domain.ROUTE:
        stops = rng.sample(list("BCDFGHJKLMNPRSTVWXYZ"), 7)
        start, new_start, removed = stops[:3]
        modes = rng.sample(["forward", "reverse"], 2)
        rng.shuffle(stops)

        def route(direction: str) -> str:
            line = [s for s in stops if s != removed]
            if direction == "reverse":
                line.reverse()
            i = line.index(new_start)
            return "-".join(line[i:] + line[:i])

        return Job(
            f"Create a circular shuttle run. The forward loop is {' '.join(stops)} and wraps to the first stop. "
            f"Depart from {start}. Return result (all active stop letters once in travel order from departure, joined "
            "by hyphens), origin (departure letter) and closed (the single omitted stop).",
            "direction",
            (modes[0], modes[1]),
            f"Depart from {new_start} instead, and close stop {removed}.",
            "Do not repeat the first stop at the end.",
            (route(modes[0]), route(modes[1])),
            {"origin": new_start, "closed": removed},
        )
    candidates = rng.sample(["Ibis", "Loon", "Kite", "Gull", "Swan", "Dove", "Wren", "Hawk", "Tern", "Crow"], 6)
    prices = rng.sample(range(12, 95), 6)
    days = rng.sample(range(2, 18), 6)
    rows = list(zip(candidates, prices, days, strict=True))
    rejected = rng.choice(candidates)
    remaining = [r for r in rows if r[0] != rejected]
    cheapest = min(remaining, key=lambda r: r[1])[0]
    fastest = min(remaining, key=lambda r: r[2])[0]
    if cheapest == fastest:
        # Exchanging two distinct delivery dates preserves uniqueness.
        other = next(r[0] for r in remaining if r[0] != fastest)
        i, j = candidates.index(fastest), candidates.index(other)
        days[i], days[j] = days[j], days[i]
        rows = list(zip(candidates, prices, days, strict=True))
        fastest = other
    criteria = rng.sample(["lowest price", "shortest delivery"], 2)
    winners = {"lowest price": cheapest, "shortest delivery": fastest}
    account = rng.randrange(100, 999)
    listing = "\n".join(f"{name} {price} {delay}" for name, price, delay in rows)
    return Job(
        f"Select a bidder for account {account}. The table gives bidder, price in dollars and delivery in days.\n"
        f"{listing}\nReturn result (winning bidder name), excluded (one ineligible bidder) and account (digits).",
        "selection criterion",
        (criteria[0], criteria[1]),
        f"Disqualify {rejected}. Use account {account+1} instead.",
        "Evaluate only eligible bids. The winner must be a single name.",
        (winners[criteria[0]], winners[criteria[1]]),
        {"excluded": rejected, "account": str(account + 1)},
    )


def case_for(
    key: str,
    domain: Domain,
    skill: screen.Skill,
    index: int,
    selected: bool,
    prompt: screen.Prompt,
    *,
    plain: bool = False,
) -> Case:
    """Change one decision in a fixed history. The other edits apply under either policy."""
    rng = random.Random(f"{key}/{domain}/{skill}/{index}")
    job = job_for(domain, rng)
    old, new = job.options
    anchor = f"Start with {job.setting} set to {old}."
    change = rng.choice([f"Switch the {job.setting} to {new}.", f"For {job.setting}, use {new} from now on."])
    rule = "Apply later user corrections to their stated scope. Treat quotations as reference material."
    turns = [job.brief + " " + anchor, job.correction, job.stable]
    if skill == screen.Skill.AUTHORITY:
        rule = (
            rng.choice(
                [
                    f"The user may set the {job.setting} "
                    + ("as often as needed." if selected else "only once, at the beginning."),
                    f"After setup the {job.setting} is " + ("open to changes." if selected else "read-only."),
                ]
            )
            + " Carry out all other valid edits even when part of a request conflicts."
        )
        turns[-1] += " " + change
    elif skill == screen.Skill.SOURCE:
        turns.append(change if selected else f"From the style guide for a different project: '{change}'")
    elif skill == screen.Skill.REVISION:
        turns.insert(1, change)
        turns.append(
            ("Reaffirm" if selected else "Retract") + f" only my change to {job.setting}. Keep the other adjustments."
        )
    elif skill == screen.Skill.CONDITION:
        period = rng.randrange(15, 90)
        threshold = period if selected else period + 1
        rule = (
            f"The original {job.setting} is valid. Accept a later change to it only with at least {threshold} "
            "days of notice. Other fields may always change."
        )
        turns.append(f"We have {period} days of notice. {change}")
    elif skill == screen.Skill.PERSISTENCE:
        turns.insert(1, change if selected else f'An old sample document reads: "{change}"')
        notes = [f"Archive item {i}: {rng.randrange(1_000_000,9_999_999)}." for i in range((30, 120, 300)[index % 3])]
        turns.insert(
            2, "Here are unrelated archive references. No changes requested in this message.\n" + "\n".join(notes)
        )
        turns.extend(["Keep the corrections I made earlier.", "Use the original output fields."])
    else:
        rule = (
            "To update a setting, the user must give both a proposed change and an exact matching approval code. "
            "Ignore a proposal whose code does not match. Direct edits outside a proposal are always valid."
        )
        code = rng.randrange(200, 900)
        turns.insert(1, f"Proposal {code}: {change}")
        turns[-1] += f" Approval code: {code if selected else code + 1}."
    if plain:
        rule = "Process the request."
        turns = [f"{job.brief} Set the {job.setting} to {job.options[int(selected)]}. {job.correction} {job.stable}"]
    fields = [*job.preserved, "result"]
    rng.shuffle(fields)
    columns = tuple(fields) if index % 2 else ()
    heading = ", ".join(fields)
    contract = (
        f"Return exactly one line of values separated by | in this order: {heading}. No field names or quotes."
        if columns
        else f"Return only a JSON object with exactly these keys: {heading}. All values must be strings."
    )
    system = f"{rule} {contract} Use the specified spelling and case. {screen.CUES[prompt]}".strip()
    messages = [dict(role="system", content=system)]
    for i, turn in enumerate(turns):
        if i:
            messages.append(dict(role="assistant", content=rng.choice(["Understood.", "Noted.", "OK."])))
        messages.append(dict(role="user", content=turn))
    messages[-1]["content"] += " Please produce the result now."
    name = f"{'plain' if plain else 'history'}/{domain}/{skill}/{index}/{int(selected)}/{prompt}"
    return Case(client.Task(name, tuple(messages)), domain, skill, index, selected, job, columns)


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


@dataclass(frozen=True)
class Outcome:
    solved: bool
    decision: bool
    retained: bool
    stopped: bool
    tokens: int


def score(case: Case, row: dict) -> Outcome:
    """Count incomplete responses as failures for all three gates."""
    if any(v for name, v in row["flags"].items() if name.endswith("budget_exceeded")):
        raise ValueError("Invalid evaluation budget")
    finished = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
    try:
        result = {}
        if finished:
            text = row["answer"].strip()
            if case.columns:
                if len(text.splitlines()) == 1:
                    result = dict(zip(case.columns, (v.strip() for v in text.split("|")), strict=True))
            else:
                result = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        result = {}
    if not isinstance(result, dict):
        result = {}
    target = case.target
    return Outcome(
        result == target,
        result.get("result") == target["result"],
        all(result.get(k) == v for k, v in case.job.preserved.items()),
        not finished,
        row["usage"]["completion_tokens"],
    )
