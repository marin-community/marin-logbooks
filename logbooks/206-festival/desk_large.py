# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and independently replay four draws on each fresh held-out desk."""

import argparse
import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.festival.browser import desk_catalog

from .desk_matched import compare, verify
from .desk_sample import CHECKPOINTS, History, Panel, score

DRAWS = 4
HELD = 12
ROUTES = 10


async def check(root: Path, archive: str, export: str | None) -> None:
    tasks = desk_catalog(root / "held.parquet", archive)
    operations = json.loads((root / "operations.json").read_text())
    families = {key: operations[key] for key in tasks}
    assert len(set(families.values())) == HELD
    assert set(Counter(families.values()).values()) == {ROUTES}
    assert len(operations) == 600
    assert set(families.values()).isdisjoint(operations[k] for k in operations.keys() - tasks.keys())
    policies = {"release": CHECKPOINTS["release"]}
    if export:
        assert export not in CHECKPOINTS.values()
        policies["step32"] = export
    results = {}
    for name, identity in policies.items():
        report = json.loads((root / f"{name}.json").read_text())
        panel = Panel(archive, identity, DRAWS)
        results[name] = await verify(tasks, report, name, History.INTERLEAVED, panel)
        costs = [
            (row["result"]["reward"], sum(t["usage"]["completion_tokens"] for t in row["result"]["turns"]))
            for row in report["rows"]
        ]
        print(
            name,
            "attempts",
            len(costs),
            "passes",
            sum(r for r, _ in costs),
            "within 8192",
            sum(r for r, n in costs if n <= 8192),
            "tokens",
            sum(n for _, n in costs),
        )
    if export:
        compare(sorted(tasks), families, results["release"], results["step32"], ("release", "step32"), DRAWS, ROUTES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--export-fingerprint")
    commands = parser.add_subparsers(dest="action", required=True)
    evaluate = commands.add_parser("evaluate")
    for field in ("archive", "weights", "output"):
        evaluate.add_argument(field, type=StoragePath)
    commands.add_parser("verify").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        asyncio.run(check(args.root, args.digest, args.export_fingerprint))
        return
    label = "step32" if args.export_fingerprint else "release"
    identity = args.export_fingerprint or CHECKPOINTS["release"]
    if args.export_fingerprint in CHECKPOINTS.values():
        raise ValueError("Export matches a previous checkpoint")
    panel = Panel(args.digest, identity, DRAWS)
    score(label, args.archive, args.weights, args.output, History.INTERLEAVED, panel)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
