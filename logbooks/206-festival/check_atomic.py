# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay private probes and six frozen desk arms on the atomic release."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from desk_recheck import REPORTS, fingerprint, variants
from desk_stress import WRITES, probes, run

from experiments.post_training.festival.browser import FRESH_DIGEST, desk_catalog
from experiments.post_training.office.desk_atomic import atomic_task
from experiments.post_training.office.desk_replay import replay

ARM_DIGESTS = {
    **REPORTS,
    "blind-run/a.json": "f40de7d8bf85534bcb6e86236fd5748ca02f653699aca54aaf043c2fe6e7cbb6",
    "blind-run/c.json": "2703c882795257d4c873ea9d1a25e8456f4433afaaa9f10ce92c2635ea168dc1",
    "second-audit/replay.json": "f81eb1fb9beb2513995fe3e031d7940e17a59082451aeda2c236fb2bbc055431",
}


async def verify(root: Path):
    source = desk_catalog(root / "desk-fresh-v1.parquet", FRESH_DIGEST)
    archive = root / "desk-fresh-atomic-v1.parquet"
    tasks = desk_catalog(archive, fingerprint(archive))
    assert list(tasks) == list(source) and len(tasks) == 60
    refs = json.loads((root / "desk-fresh-v1.references.json").read_text())
    counts = Counter()
    for key, task in tasks.items():
        original = source[key]
        assert atomic_task(original) == task
        writes = [(a["name"], a["arguments"]) for a in refs[key] if a["name"] in WRITES]
        for kind, actions, expected in probes(original, writes):
            result = await run(task, [actions] if actions else [])
            if kind == "repeat_payment":
                expected = any("error" in json.loads(obs["content"]) for obs in result["observations"])
            assert result["reward"] == float(expected and not kind.startswith("restored_")), (key, kind)
            counts[kind, int(result["reward"])] += 1
        for kind, actions in variants(original, writes):
            result = await run(task, [actions])
            assert len(result["observations"]) == len(actions)
            assert not any("error" in json.loads(obs["content"]) for obs in result["observations"])
            assert result["reward"] == float(kind == "unrelated_read"), (key, kind)
            counts[kind, int(result["reward"])] += 1
    print(counts.total(), counts, flush=True)
    for name, digest in ARM_DIGESTS.items():
        path = root / name
        assert fingerprint(path) == digest
        report = json.loads(path.read_text())
        assert report["archive"] == FRESH_DIGEST
        scores = Counter()
        for task, row in zip(tasks.values(), report["rows"], strict=True):
            assert task.id == row["id"]
            updated = await replay(task, row)
            assert all(updated[k] == row[k] for k in ("turns", "observations", "stop"))
            assert updated["reward"] == (0 if name == "blind-run/c.json" else row["reward"]), (name, task.id)
            scores[int(row["reward"]), int(updated["reward"])] += 1
        print(name, scores, flush=True)


if __name__ == "__main__":
    asyncio.run(verify(Path(sys.argv[1])))
