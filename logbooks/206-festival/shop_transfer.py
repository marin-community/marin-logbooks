# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched transfer evaluation on the fully held-out company."""

import argparse
import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.festival.browser import desk_catalog

from .api_transfer import DRAWS, POLICIES
from .desk_matched import compare, verify
from .desk_sample import History, Panel, score


async def analyze(root: Path, digest: str) -> None:
    tasks = desk_catalog(root / "shop2.parquet", digest)
    assert {t.labels["company"] for t in tasks.values()} == {"2"}
    assert {t.labels["split"] for t in tasks.values()} == {"held"}
    assert Counter(t.labels["month"] for t in tasks.values()) == {str(i): 20 for i in range(1, 7)}
    groups = {key: task.labels["family"] for key, task in tasks.items()}
    assert len(set(groups.values())) == 8 and len(tasks) == 120
    outcomes = {}
    for label, checkpoint in POLICIES.items():
        report = json.loads((root / f"{label}.json").read_text())
        outcomes[label] = await verify(tasks, report, label, History.INTERLEAVED, Panel(digest, checkpoint, DRAWS))
    release, step = outcomes.values()
    ids = sorted(tasks)
    for family in sorted(set(groups.values())):
        keys = [key for key in ids if groups[key] == family]
        print(family, *[sum(out[k].passes for k in keys) for out in outcomes.values()])
    compare(ids, groups, release, step, ("release", "step32"), DRAWS, 15)
    scores = {key: {label: data[key].passes for label, data in outcomes.items()} for key in ids}
    (root / "verified_scores.json").write_text(json.dumps(dict(archive=digest, scores=scores)))
    print("paired coverage", Counter((bool(release[k].passes), bool(step[k].passes)) for k in ids))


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
    score(args.label, args.archive, args.weights, args.output, History.INTERLEAVED, panel, chunk_size=40)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
