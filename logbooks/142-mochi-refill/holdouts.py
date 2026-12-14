# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the v2 task exclusions against immutable inputs and consumed rollout groups. Emit counts only."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_sets import canonical_sha256

V2_SHA256 = "cfbd84e0ce70db9fae29123886f0560842d0f322f6ff4ee585156ab76ccea117"


def counts(groups, records, mapping, excluded):
    """Count each consumed prompt once. Check that all eight responses tie to one task and family."""
    repetitions = set()
    ids = {}
    for row in records:
        key = row["group_id"]
        if key not in groups:
            continue
        task = row["task_id"]
        assert mapping[task] == groups[key]
        assert ids.setdefault(key, task) == task
        repetitions.add((key, row["repetition_index"]))
    assert repetitions == {(key, i) for key in groups for i in range(8)}
    hits = [task for task in ids.values() if task in excluded]
    return dict(consumed=len(ids), hits=len(hits), unique=len(set(hits)), by_family=Counter(mapping[t] for t in hits))


def manifest(root, expected):
    with (StoragePath(root) / "task_manifest.parquet").open("rb") as f:
        records = pq.ParquetFile(f).read().to_pylist()
    assert canonical_sha256({"tasks": sorted(records, key=lambda r: r["task_id"])}) == expected
    mapping = {r["task_id"]: r["family"] for r in records}
    assert len(mapping) == len(records)
    return mapping


def consumption(directory, mapping, drops, cfg):
    attempt = cfg["run"]["attempt_id"]
    trainer = cfg["skyrl"]["trainer"]
    quotas = trainer["rollout_buffer"]["groups_per_family"]
    leased = {}
    used = {}
    for i in range(1, trainer["max_steps"] + 1):
        step = directory / "trace" / f"train-{i}.json"
        drain = directory / "trace" / f"drain-{i}.json"
        for path in [step, drain] if drain.is_file() else [step]:
            for event in json.loads(path.read_bytes())["events"]:
                if event[0] == "lease":
                    leased[event[3]] = event[4]
                if event[0] == "dispose" and event[4] == "consumed":
                    assert event[3] not in used
                    used[event[3]] = leased[event[3]]
    assert Counter(used.values()) == {k: v * trainer["max_steps"] for k, v in quotas.items()}
    commit = json.loads((directory / f"proofs-{trainer['max_steps']}.json").read_bytes())["commit"]
    view = ReadView.at(cfg["artifacts"]["export_root"] + "/run-records", commit, cache_bytes=0)
    records = view.scan(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=["group_id", "task_id", "repetition_index"],
        where=[("attempt_id", "==", attempt), ("phase", "==", "train")],
    ).to_pylist()
    return dict(commit=commit, **counts(used, records, mapping, drops))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv")
    parser.add_argument("--pool", nargs=3, action="append", metavar=("LABEL", "URI", "SHA256"), required=True)
    parser.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIRECTORY"), default=[])
    args = parser.parse_args()
    configure_coreweave_s3()
    raw = StoragePath(args.tsv).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == V2_SHA256
    drops = {r["task_id"] for r in csv.DictReader(io.StringIO(raw.decode()), delimiter="\t")}
    pools = {}
    runs = {}
    sources = {}
    for label, root, sha in args.pool:
        data = sources[root] = manifest(root, sha)
        hits = drops.intersection(data)
        pools[label] = dict(
            sha256=sha, families=Counter(data.values()), excluded=Counter(data[t] for t in hits), rows=len(data)
        )
    for label, path in args.run:
        cfg = json.loads((Path(path) / "resolved.yaml").read_bytes())["config"]
        (train,) = cfg["inputs"]["train_data"]
        runs[label] = consumption(Path(path), sources[train["uri"]], drops, cfg)
    print(json.dumps(dict(sha256=V2_SHA256, unique=len(drops), pools=pools, runs=runs), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
