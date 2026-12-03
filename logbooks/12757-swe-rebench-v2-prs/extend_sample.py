# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze and retrieve the two additional repository samples using the original selection rule."""

import hashlib
import json

import requests
from huggingface_hub import HfFileSystem
from inventory import HERE, OUT, SEED, SUPPLEMENT, batches

REPOS = ("astropy/specutils", "pysal/libpysal")
MANIFEST = HERE / "three-repo-extension.json"


def freeze():
    populations = {repo: {} for repo in REPOS}
    offset_all = 0
    cols = ["repo", "instance_id", "base_commit", "install_config.base_image_name", "install_config.log_parser"]
    for shard, offset, batch in batches(HfFileSystem(), "SWE-rebench-V2-PRs", SUPPLEMENT, 3, cols):
        for i, row in enumerate(batch.to_pylist()):
            repo = row["repo"].casefold()
            if repo in populations:
                key = row["instance_id"]
                populations[repo].setdefault(
                    key.casefold(),
                    dict(
                        repository=repo,
                        instance_id=key,
                        base_commit=row["base_commit"],
                        base=row["install_config"]["base_image_name"],
                        parser=row["install_config"]["log_parser"],
                        shard=shard,
                        row=offset + i,
                        split_row=offset_all + i,
                    ),
                )
        offset_all += batch.num_rows
    assert offset_all == 126300
    selected = {}
    for repo, entries in populations.items():
        assert len(entries) >= 10
        selected[repo] = sorted(
            entries.values(), key=lambda r: hashlib.sha256((SEED + "/" + r["instance_id"].casefold()).encode()).digest()
        )[:10]
    data = dict(revision=SUPPLEMENT, seed=SEED, populations={k: len(v) for k, v in populations.items()}, sample=selected)
    body = json.dumps(data, indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text() != body:
        raise ValueError("Frozen selection changed")
    MANIFEST.write_text(body)


def fetch():
    rows = OUT / "rows"
    with requests.Session() as http:
        for sample in json.loads(MANIFEST.read_text())["sample"].values():
            for r in sample:
                key = r["instance_id"]
                target = rows / f"{key}.json"
                resp = http.get(
                    "https://datasets-server.huggingface.co/rows",
                    params=dict(
                        dataset="nebius/SWE-rebench-V2-PRs",
                        config="default",
                        split="train",
                        offset=r["split_row"],
                        length=1,
                    ),
                    timeout=45,
                )
                resp.raise_for_status()
                (entry,) = resp.json()["rows"]
                row = entry["row"]
                assert resp.headers["x-revision"] == SUPPLEMENT and not entry["truncated_cells"]
                assert (
                    entry["row_idx"] == r["split_row"]
                    and row["instance_id"] == key
                    and row["base_commit"] == r["base_commit"]
                )
                target.write_text(json.dumps(row, sort_keys=True, ensure_ascii=False))
    print({k: [r["instance_id"] for r in v] for k, v in json.loads(MANIFEST.read_text())["sample"].items()})


if __name__ == "__main__":
    freeze()
    fetch()
