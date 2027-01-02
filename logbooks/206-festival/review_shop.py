# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the exact calls on the original and the reviewed shop panels."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from taskcompendium.identity import canonical_sha256

from experiments.post_training.festival.browser import desk_catalog
from experiments.post_training.office.desk_replay import replay
from experiments.post_training.office.shop_reward import Check, reviewed_task

from .interrupt import CONDITIONS, panel
from .resume import ARMS, CUT, DRAWS, OPTIONS, POLICIES, case_for, seed_for

DIGESTS = {
    "resume": "6845e2982ce5c050e120c5e3951b3148034eeeba393ad4d8e6ed6d8ca59e392c",
    "interrupt": "ea9c112ec7aa0dcb287ddca2ca073211f5a733732c2adc13307e54582f526f91",
}


def event(name):
    if name in ("update", "conflict"):
        return {Check.COMMENTS: CUT}
    if name == "partial":
        return {Check.NOTES: CUT}
    return {}


def groups_for(directory, experiment):
    digest = DIGESTS[experiment]
    if experiment == "interrupt":
        cases = panel(directory / "cases.parquet", digest)
        return {k: {name: c.initial for name, c in group.items()} for k, group in cases.items()}
    tasks = desk_catalog(directory / "shop2.parquet", digest)
    groups = {}
    for key, task in tasks.items():
        c = case_for(task)
        groups[key] = {name: c.early if name == "early" else c.initial for name in ARMS}
    return groups


async def compare(directory, experiment, label, dest):
    groups = groups_for(directory, experiment)
    data = (directory / f"{label}.json").read_bytes()
    report = json.loads(data)
    assert report["archive"] == DIGESTS[experiment] and report["policy"] == POLICIES[label]
    assert report["sampling"] == OPTIONS and report["cut"] == CUT
    expected = {(k, d) for k in groups for d in range(DRAWS)}
    counts = Counter()
    results = []
    for row in sorted(report["rows"], key=lambda r: r["id"]):
        key, draw = row["id"], row["draw"]
        expected.remove((key, draw))
        assert seed_for(key, draw) == row["seed"]
        if not row["arms"]:
            assert experiment == "interrupt"
            counts["excluded"] += 1
            continue
        assert set(row["arms"]) == set(CONDITIONS if experiment == "interrupt" else ARMS)
        for name, out in row["arms"].items():
            old = groups[key][name]
            new = reviewed_task(old, invalid_through=event(name))
            assert new.context == old.context and new.interaction_tools == old.interaction_tools
            original = await replay(old, out)
            revised = await replay(new, out)
            if experiment == "interrupt" and name != "control":
                n = sum(len(t["calls"]) for t in out["turns"][:CUT])
                for trial in (original, revised):
                    trial["observations"][:n] = row["arms"]["control"]["observations"][:n]
            assert original == out
            assert revised == dict(out, reward=revised["reward"], digest=canonical_sha256(new.model_dump(mode="json")))
            before, after = int(out["reward"]), int(revised["reward"])
            counts[(name, before, after)] += 1
            results.append(
                dict(
                    key=key,
                    draw=draw,
                    arm=name,
                    old=before,
                    new=after,
                    original=out["digest"],
                    revised=revised["digest"],
                )
            )
    assert not expected
    saved = dict(source=sha256(data).hexdigest(), archive=DIGESTS[experiment], results=results)
    dest.write_text(json.dumps(saved))
    print(experiment, label, len(results), dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("experiment", choices=DIGESTS)
    parser.add_argument("label", choices=POLICIES)
    parser.add_argument("dest", type=Path)
    asyncio.run(compare(**vars(parser.parse_args())))
