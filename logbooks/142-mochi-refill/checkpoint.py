# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a scheduled native save in place. Read only the marker, metadata, array manifest and object sizes."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import yaml
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def inspect_save(meta: bytes, manifest: bytes, step: int):
    """Check the writer contract. Only a real restore recomputes the learner state digest from bytes."""
    data = json.loads(meta)
    assert data["step"] == step and data["is_temporary"] is False
    contract = data["learner"]
    assert contract["format"] == "mochi-learner-v1"
    assert contract["processes"] == math.prod(contract["mesh"].values()) == 64
    assert contract["mesh"]["expert"] == 4 and contract["mesh"]["context"] == 16
    assert set(contract["provenance"]) == {"algorithm", "sampling", "data", "buffer"}
    for value in [data["state_sha256"], *contract["provenance"].values()]:
        assert re.fullmatch(r"[0-9a-f]{64}", value)
    layout = json.loads(manifest)
    assert layout["format_version"] == 1
    assert (layout["array_driver"], layout["kvstore_driver"]) == ("zarr3", "ocdbt")
    arrays = layout["arrays"]
    assert len({item["path"] for item in arrays}) == len(arrays) > 0
    counts = Counter(a["path"].split("/")[0] for a in arrays)
    assert counts["step"] == 1 and counts["params"] > 0 and counts["opt_state"] > 0
    for entry in arrays:
        assert len(entry["shape"]) == len(entry["chunk_shape"])
        assert all(n > 0 for n in entry["chunk_shape"])
    return dict(
        step=step,
        learner=contract,
        writer_state_sha256=data["state_sha256"],
        metadata_sha256=hashlib.sha256(meta).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        arrays=counts,
    )


def assert_scheduled(trainer, step):
    assert trainer["ckpt_interval"] == 0 and trainer["hf_save_interval"] == -1
    saves = [c["save_steps"] for c in trainer["callbacks"] if c["type"] == "checkpoint"]
    assert saves == [trainer["max_steps"] // 2] and step in (saves[0], trainer["max_steps"])
    assert {c["type"] for c in trainer["callbacks"]} == {"evaluation", "checkpoint"}


def check(launch: Path, step: int):
    config = yaml.safe_load(launch.read_bytes())["config"]
    trainer = config["skyrl"]["trainer"]
    attempt = config["run"]["attempt_id"]
    uri = config["artifacts"]["checkpoint_root"]
    assert trainer["ckpt_path"] == uri
    assert_scheduled(trainer, step)
    root = StoragePath(uri)
    marker = root / "latest_ckpt_global_step.txt"
    assert int(marker.read_bytes()) == step
    saved = root / f"global_step_{step}"
    learner = saved / "policy" / f"attempt-{quote(attempt, safe='')}" / f"step-{step}"
    sizes = {name: (saved / name).size() for name in ["trainer_state.pt", "data.pt"]}
    sizes["manifest.ocdbt"] = (learner / "manifest.ocdbt").size()
    assert min(sizes.values()) > 0
    summary = inspect_save((learner / "metadata.json").read_bytes(), (learner / "manifest.json").read_bytes(), step)
    assert int(marker.read_bytes()) == step
    return dict(attempt=attempt, control_bytes=sizes, **summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", type=Path)
    parser.add_argument("step", type=int)
    configure_coreweave_s3()
    print(json.dumps(check(**vars(parser.parse_args())), sort_keys=True, indent=2))
