# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Counterfactual CSS with an important preview, competing layer and inherited variable."""
import json
import logging
import random
import subprocess
from pathlib import Path

from sources import PROPS

IMAGE = "mcr.microsoft.com/playwright/python@sha256:3de745b23fc4b33fccbcb3f592ee52dd5c80ce79f19f839c825ce23364e403c1"


def replay(cases, deps):
    attempt = 0
    while True:
        run = container_run(cases, deps)
        if not run.returncode:
            return [json.loads(line) for line in run.stdout.splitlines()]
        if attempt == 2 or "BrowserType.launch" not in run.stderr or "SIGSEGV" not in run.stderr:
            raise RuntimeError(run.stderr)
        logging.warning("Browser crashed on launch before replay. Retrying batch.")
        attempt += 1


def container_run(cases, deps):
    browser = Path(__file__).resolve().with_name("browser.py")
    return subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=200",
            "--cpus=2",
            "--memory=2g",
            "--shm-size=256m",
            "--tmpfs",
            "/tmp:rw,size=512m",
            "--user",
            "1000:1000",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{deps.resolve()}:/deps:ro",
            "-e",
            "PYTHONPATH=/deps",
            "-v",
            f"{browser}:/browser.py:ro",
            "-v",
            f"{browser.with_name('web_replay.js')}:/web_replay.js:ro",
            IMAGE,
            "python",
            "/browser.py",
        ],
        input="\n".join(map(json.dumps, cases)),
        text=True,
        capture_output=True,
    )


def candidate(row):
    rng = random.Random(row["classes"])
    groups = row["groups"]
    prop = max(rng.sample(list(groups), len(groups)), key=lambda p: len(groups[p]))
    rendered = []
    for name, decls in groups.items():
        for sel, v, imp, i, j in decls:
            suffix = "!important" if imp else ""
            rendered.append((i, j, f"{sel}{{{name}:{v}{suffix}}}"))
    base = "\n".join(css for _, _, css in sorted(rendered))
    tag = row["tag"]
    markup = f'<{tag} id="probe" class="{row["classes"]}"><span></span></{tag}>'
    raw = markup + "\n" + base
    declarations = groups[prop]
    values = [v for v in PROPS[prop] if v not in {d[1] for d in declarations}]
    preview, change = rng.sample(values if len(values) >= 2 else PROPS[prop], 2)
    old, new = rng.sample(range(1, 15), 2)
    factor = rng.randint(2, 5)
    layers = rng.sample(["layout", "theme", "content", "vendor", "tools", "fixes"], 3)
    order = ", ".join(layers)
    css = (
        f"@layer top, {order};\n@layer {layers[1]}{{{base}}}\n"
        f"#probe{{--gap:{old}px}} #probe>span{{padding-left:calc(var(--gap)*{factor})}}"
    )
    temp = f"@layer top{{#probe.preview{{{prop}:{preview}!important}}}}"
    important = any(d[2] for d in declarations)
    suffix = "!important" if important else ""
    weak, strong = (layers[2], layers[0]) if important else (layers[0], layers[2])
    edits = [f"@layer {layer}{{#probe{{{prop}:{change}{suffix}}}}} #probe{{--gap:{new}px}}" for layer in (weak, strong)]
    return dict(
        tag=tag,
        classes=row["classes"],
        prop=prop,
        css=css,
        temp=temp,
        edits=edits,
        disable=rng.choice([True, False]),
        markup=markup,
        raw=raw,
        gap=f"{new*factor}px",
        preview=preview,
        change=change,
    )


def episodes(root, source, counts, limit, deps):
    split = "diagnostic" if source == "bulma" else "train"
    rows = []
    for line in (root / f"{source}.jsonl").read_text().splitlines():
        row = json.loads(line)
        counts["documents"] += 1
        if not row["groups"]:
            counts["no_literal"] += 1
            continue
        rows.append(row)
        if len(rows) >= limit:
            break
    cases = list(map(candidate, rows))
    chrome, firefox = replay(cases, deps)
    print(source, chrome[:2], firefox[:2])
    for row, c, a, b in zip(rows, cases, chrome[2], firefox[2], strict=True):
        if a != b:
            if not counts["disagreement"]:
                print("First disagreement", c["raw"], a, b)
            counts["disagreement"] += 1
            continue
        initial = a["initial"]
        if initial[0] == a["empty"]:
            counts["default_equivalent"] += 1
            continue
        branches = []
        prop = c["prop"]
        for idx, (during, changed, final, restored) in enumerate(a["branches"]):
            assert restored == initial
            if (
                during[0] == initial[0]
                or changed[0] != during[0]
                or changed[1] != c["gap"]
                or changed[1] == initial[1]
                or final[1] != changed[1]
                or final[0] == during[0]
                or (final[0] == initial[0]) != (idx == 0)
            ):
                break
            end = "Disable the preview sheet." if c["disable"] else "Remove the preview class."
            fields = f"probe {prop}, child padding-left"
            start = f'{c["markup"]}\n{c["css"]}\n/* preview sheet */\n{c["temp"]}'
            prompt = (
                f"{start}\n// {fields} = {initial}\nAdd class preview to probe. {during}\n"
                f'Append stylesheet:\n{c["edits"][idx]}\n// End preview\n{end} {fields} ='
            )
            prose = (
                f"{start}\nPreview the element by adding the class preview. Install this additional sheet "
                f'and keep it active.\n{c["edits"][idx]}\n{end} List the resolved {fields}, in that order.'
            )
            branches.append(
                dict(
                    prompt=prompt,
                    answer=final,
                    projection=prose,
                    projected=", ".join(final),
                    restore=not idx,
                    survive=1,
                    distance=1,
                    ignored=not idx,
                )
            )
        if len(branches) != 2:
            counts["ambiguous"] += 1
            continue
        strong = branches[1]["answer"]
        weak = branches[0]["answer"]
        random.Random(c["classes"]).shuffle(branches)
        yield dict(
            split=split,
            source=source,
            doc=row["path"],
            offset=row["offset"],
            group=source,
            raw=c["raw"],
            observed={prop: initial[0]},
            branches=branches,
            guesses=dict(
                first=initial,
                copy=initial,
                ignore=initial,
                last=[c["change"], c["gap"]],
                nearest=during,
                apply=strong,
                keep=weak,
            ),
            features=dict(
                assignments=len(row["groups"][prop]) + 3,
                bindings=len(row["groups"]) + 1,
                depth=1,
                updates=2,
                authority=3,
                dependency=2,
                distractors=len(row["groups"]) - 1,
                conflicts=2,
            ),
        )
