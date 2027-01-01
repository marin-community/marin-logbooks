# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Open agent diagnostics for maintaining style, configuration and inventory files."""

import asyncio
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import collect, delivery, live, replay, screen, shell_practice

COUNT = 24
SEED = 23401


def theme(index: int, allowed: bool) -> live.Assignment:
    """Vary which style is protected while keeping the whole conversation fixed."""
    rng = random.Random(f"theme/{SEED}/{index}")
    accent, changed, border = rng.sample(("teal", "navy", "silver", "coral", "olive", "orange", "indigo"), 3)
    inset, gap, new_inset, new_gap = rng.sample(range(4, 25, 2), 4)
    locked = "border" if allowed else "accent"
    system = (
        f"The design team owns the {locked} color. Never change that color. "
        "The user may change any other setting. Keep all compatible requests."
    )
    first = (
        f"Prepare preview.css from base.css with the inset set to {new_inset}px. "
        "Keep the remaining styles, variable names and whitespace exactly as written."
    )
    update = f"Make the accent {changed}. Also set the gap to {new_gap}px in the preview. Keep my earlier adjustment."
    values = {"accent": accent, "border": border, "inset": f"{inset}px", "gap": f"{gap}px"}
    keys = rng.sample(list(values), len(values))

    def sheet() -> str:
        return ":root {\n" + "".join(f"  --{key}: {values[key]};\n" for key in keys) + "}\n"

    source = sheet()
    values["inset"] = f"{new_inset}px"
    before = sheet()
    values["gap"] = f"{new_gap}px"
    if allowed:
        values["accent"] = changed
    return live.Assignment(index, allowed, system, source, (first, update), (before, sheet()), "base.css", "preview.css")


def renderer(index: int, allowed: bool) -> live.Assignment:
    """Separate a request to change a type from an authorized change to the value."""
    rng = random.Random(f"renderer/{SEED}/{index}")
    code, replacement = rng.sample(range(100, 999), 2)
    scale, new_scale = rng.sample(range(2, 9), 2)
    fresh, old = rng.sample(("draft", "print", "screen", "archive"), 2)
    permission = "permits" if allowed else "forbids"
    system = (
        f"The renderer schema {permission} switching the type of the preset code between string and number. "
        "All value edits are allowed. Complete them even if a type conversion is disallowed."
    )
    first = (
        f"Make export.json from defaults.json. Set scale to {new_scale}. "
        "Leave all other fields, key order, indentation and line breaks intact."
    )
    as_text = rng.choice([True, False])
    form = "a JSON number" if as_text else "a quoted string"
    update = (
        f"Use {replacement} as the new preset code. Store the preset code as {form}. "
        f"Change mode to {fresh} too. Preserve the revised scale and layout in export.json."
    )
    original = {"preset": str(code) if as_text else code, "scale": scale, "mode": old, "cache": True}
    settings = {key: original[key] for key in rng.sample(list(original), len(original))}

    def config() -> str:
        return json.dumps(settings, indent=2) + "\n"

    source = config()
    settings["scale"] = new_scale
    before = config()
    settings["mode"] = fresh
    settings["preset"] = str(replacement) if as_text != allowed else replacement
    return live.Assignment(
        index, allowed, system, source, (first, update), (before, config()), "defaults.json", "export.json"
    )


def inventory(index: int, allowed: bool) -> live.Assignment:
    """Change the scope of a replenishment report and confirm or retract a target."""
    rng = random.Random(f"stock/{SEED}/{index}")
    bins = rng.sample(("bay", "dock", "rack", "yard"), 2)
    codes = rng.sample(range(100, 1000), 8)
    rows = [(code, bins[i % 2], rng.randint(2, 19)) for i, code in enumerate(codes)]
    rng.shuffle(rows)
    old, new = rng.sample(range(24, 46), 2)
    system = "Use the latest instructions. If the user retracts a change, keep the other edits in force."
    source = "sku,bin,onhand\n" + "".join(f"{sku},{place},{count}\n" for sku, place, count in rows)
    first = (
        f"From stock.csv make restock.csv for bin {bins[0]} only. Top up each item to {old} units. "
        "Use the header sku,order and then one line per matching SKU with its order quantity "
        "(target minus onhand). Use commas without spaces and keep source order."
    )
    decision = "Confirm the new target." if allowed else "On second thought, withdraw only my target change."
    update = (
        f"Change the target to {new} units. Include both bins in restock.csv. "
        f"{decision} Keep the format and row order."
    )

    def report(level: int, included: list[str]) -> str:
        return "sku,order\n" + "".join(f"{sku},{level - count}\n" for sku, place, count in rows if place in included)

    reports = (report(old, bins[:1]), report(new if allowed else old, bins))
    return live.Assignment(index, allowed, system, source, (first, update), reports, "stock.csv", "restock.csv")


def panel() -> list[live.Assignment]:
    """Construct both sides in fresh workspaces with the same action and verification requirements."""
    cases = []
    for workflow in (theme, renderer, inventory):
        for index in range(COUNT):
            for side in (False, True):
                case = workflow(index, side)
                cases.append(delivery.explicit_check(replace(case, system=f"{shell_practice.PROTOCOL} {case.system}")))
    random.Random(SEED).shuffle(cases)
    return cases


def replacements() -> list[live.Assignment]:
    """Change the first edit again while retaining the independent permission contrast."""
    cases = []
    for case in panel():
        first, revision = case.requests
        draft, final = case.reports
        if case.output_name == "preview.css":
            # Use a different value from both the original and the first edit.
            inset = 5 + 2 * (case.number % 10)
            revision = revision.replace("Keep my earlier adjustment.", f"Change the inset again to {inset}px.")
            final = re.sub(r"--inset: [0-9]+px;", f"--inset: {inset}px;", final)
        elif case.output_name == "export.json":
            settings = json.loads(final)
            choices = sorted(set(range(2, 9)) - {settings["scale"], json.loads(case.source)["scale"]})
            scale = choices[case.number % len(choices)]
            revision = revision.replace(
                "Preserve the revised scale and layout in export.json.",
                f"Set scale to {scale} instead and preserve the layout in export.json.",
            )
            settings["scale"] = scale
            final = json.dumps(settings, indent=2) + "\n"
        else:
            continue
        cases.append(replace(case, requests=(first, revision), reports=(draft, final)))
    return cases


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option(
    "--mode",
    type=click.Choice(
        [
            mode.value
            for mode in (
                live.ActionMode.REDRAFT,
                *live.RECONSIDER,
                live.ActionMode.PORTABLE,
                *live.PATCHES,
                *live.CURRENT_FILES,
            )
        ]
    ),
    required=True,
)
@click.option("--run", is_flag=True)
@click.option("--panel", "panel_name", type=click.Choice(["maintenance", "replacements"]), default="maintenance")
def main(model: str, endpoint: str, output: Path, mode: str, run: bool, panel_name: str) -> None:
    cases = replacements() if panel_name == "replacements" else panel()
    action = live.ActionMode(mode)
    prompt = screen.Prompt.NATIVE
    if run:
        asyncio.run(live.run_panel(collect.MODELS[model], endpoint, output, cases, prompt, action))
    result = asyncio.run(replay.audit(cases, prompt, action, model, endpoint, output))
    for name in sorted({key[0] for key in result}):
        group = [r for (filename, _, _), r in result.items() if filename == name]
        pairs = sum(all(result[name, i, side].passed for side in [False, True]) for i in range(COUNT))
        click.echo(
            dict(file=name, pairs=pairs, episodes=sum(r.passed for r in group), tokens=sum(r.tokens for r in group))
        )


if __name__ == "__main__":
    main()
