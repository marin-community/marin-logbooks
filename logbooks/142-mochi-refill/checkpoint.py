# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check a scheduled native save in place. Read control metadata, array headers and the scalar step."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import draccus
import tensorstore as ts
import yaml
from levanter.tensorstore_serialization import _array_kvstore, _create_ocdbt_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_levanter.initialization import MOCHI_METADATA_DIGEST, MOCHI_MODEL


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


def verify_store(entry, store):
    """Validate storage dimensions, type and chunk grid without materializing any tensor."""
    assert tuple(entry["shape"]) == tuple(store.shape), entry["path"]
    assert entry["dtype"] == store.dtype.name, entry["path"]
    assert tuple(entry["chunk_shape"]) == tuple(store.chunk_layout.write_chunk.shape or ()), entry["path"]


def read_headers(learner, manifest, step):
    """Use Levanter's OCDBT reader against the existing store. Only the scalar step has its value read."""
    layout = json.loads(manifest)
    assert layout["format_version"] == 1
    assert (layout["array_driver"], layout["kvstore_driver"]) == ("zarr3", "ocdbt")
    base = ts.KvStore.open(_create_ocdbt_spec(str(learner), None)["kvstore"]).result()
    counts = Counter()
    observed = None
    for entry in layout["arrays"]:
        name = entry["path"]
        store = ts.open(
            {"driver": "zarr3"}, kvstore=_array_kvstore(base, name), open=True, read=True, write=False
        ).result()
        verify_store(entry, store)
        counts[name.split("/")[0]] += 1
        if name == "step":
            assert store.shape == () and observed is None
            observed = int(store.read().result().item())
    assert observed == step
    return dict(entries=counts, scalar_step=observed)


def provenance_checks(config, provenance):
    """Compare the recorded writer against the four sections hashed by MochiExperiment.start_policy."""
    skyrl = config["skyrl"]
    inputs = dict(
        algorithm=skyrl["trainer"]["algorithm"],
        sampling=skyrl["generator"]["sampling_params"],
        buffer=skyrl["trainer"]["rollout_buffer"],
        data=skyrl["data"]["train_data"],
    )
    assert set(provenance) == set(inputs)
    return {key: digest(value) == provenance[key] for key, value in inputs.items()}


def check_sft(path):
    root = StoragePath(path)
    raw = (root / "metadata.json").read_bytes()
    manifest = (root / "manifest.json").read_bytes()
    assert digest(json.loads(raw)) == MOCHI_METADATA_DIGEST
    return dict(
        canonical_metadata_sha256=MOCHI_METADATA_DIGEST,
        metadata_sha256=hashlib.sha256(raw).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        headers=read_headers(root, manifest, 400407),
    )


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
    manifest = (learner / "manifest.json").read_bytes()
    summary = inspect_save((learner / "metadata.json").read_bytes(), manifest, step)
    headers = read_headers(learner, manifest, step)
    assert headers["entries"] == summary["arrays"]
    matches = provenance_checks(config, summary["learner"]["provenance"])
    assert summary["learner"]["model"] == digest(draccus.encode(MOCHI_MODEL))
    assert int(marker.read_bytes()) == step
    return dict(attempt=attempt, control_bytes=sizes, headers=headers, provenance_matches_launch=matches, **summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", nargs="?", type=Path)
    parser.add_argument("step", nargs="?", type=int)
    parser.add_argument("--sft", help="Check the pinned SFT checkpoint directory instead of an RL publication")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.sft and not args.launch and args.step is None:
        result = check_sft(args.sft)
    elif not args.sft and args.launch and args.step:
        result = check(args.launch, args.step)
    else:
        parser.error("Specify either --sft with its URI or a resolved launch and checkpoint step")
    print(json.dumps(result, sort_keys=True, indent=2))
