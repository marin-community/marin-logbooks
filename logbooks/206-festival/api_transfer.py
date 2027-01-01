# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the two frozen policies on the six unseen service APIs."""

import argparse
import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath
from rolloutengine.harness.office.ecosystems import SERVICES

from experiments.post_training.festival.browser import desk_catalog

from .desk_matched import compare, verify
from .desk_sample import CHECKPOINTS, History, Panel, score

DRAWS = 4
SIZE = 40
POLICIES = {
    "release": CHECKPOINTS["release"],
    "step32": "500cacdbe27ac09fa28c1ff344565b73583613e08be7c7a59866bedea67ba75d",
}


async def analyze(root: Path, digest: str) -> None:
    tasks = desk_catalog(root / "held.parquet", digest)
    groups = {key: task.labels["service"] for key, task in tasks.items()}
    assert Counter(groups.values()) == {service: SIZE for service in SERVICES}
    ids = sorted(tasks)
    outcomes = {}
    for label, checkpoint in POLICIES.items():
        report = json.loads((root / f"{label}.json").read_text())
        outcomes[label] = await verify(tasks, report, label, History.INTERLEAVED, Panel(digest, checkpoint, DRAWS))
        costs = [
            (rec["result"]["reward"], sum(t["usage"]["completion_tokens"] for t in rec["result"]["turns"]))
            for rec in report["rows"]
        ]
        print(label, "tokens", sum(n for _, n in costs), "passes within 8192", sum(r for r, n in costs if n <= 8192))
    release, step = outcomes.values()
    for service in SERVICES:
        keys = [k for k in ids if groups[k] == service]
        print(
            service,
            *[(sum(out[k].passes for k in keys), sum(out[k].passes > 0 for k in keys)) for out in outcomes.values()],
        )
    compare(ids, groups, release, step, ("release", "step32"), DRAWS, SIZE)
    scores = {key: {label: data[key].passes for label, data in outcomes.items()} for key in ids}
    (root / "verified_scores.json").write_text(json.dumps(dict(archive=digest, scores=scores)))
    print(
        "task gains", Counter((step[k].passes > release[k].passes) - (step[k].passes < release[k].passes) for k in ids)
    )
    print("any success pairs", Counter((bool(release[k].passes), bool(step[k].passes)) for k in ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digest", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    submit = commands.add_parser("evaluate")
    submit.add_argument("label", choices=POLICIES)
    for field in ("archive", "weights", "output"):
        submit.add_argument(field, type=StoragePath)
    commands.add_parser("verify").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        asyncio.run(analyze(args.root, args.digest))
        return
    panel = Panel(args.digest, POLICIES[args.label], DRAWS)
    score(args.label, args.archive, args.weights, args.output, History.INTERLEAVED, panel, chunk_size=60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
