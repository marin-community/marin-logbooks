# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Take a validated V2-PRs wrapper through the same conversion as the 100-task panel."""

import base64
import hashlib
import os
import subprocess
from collections import Counter
from pathlib import Path

from common import ROOT, manifest, read, save
from shellbox.machine import MachineCapability
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source, TaskSpec, grades_in_agent_machine
from taskcompendium.pipeline.controls import control_machine_spec
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.swe_rebench_v2 import supplement
from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import ensure_base_only_setup
from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_warmup import DELIMITER

REVISION = "c983cc2e029c1c5f0a681345492653ae70f5c00c"
GROUPS = read(
    Path(os.environ["A"])
    / "experiments/post_training/task_curation/datasets/swe_rebench_v2/inputs/base-image-bindings.json"
)["images"]


def lower(item):
    key = item["instance_id"]
    data = (ROOT / "specs" / "one" / f"{key}.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == item["taskspec_sha256"]
    wrapper = supplement.ArchivedPackage.model_validate_json(data)
    assert wrapper.id == item["task_id"] and wrapper.source.dataset == supplement.DATASET
    assert wrapper.source.revision == supplement.REVISION
    assert wrapper.source.row == f"{item['shard']}:{item['row']}"
    source = Source(
        dataset=wrapper.source.dataset,
        revision=wrapper.source.revision,
        row=wrapper.source.row,
        importer_revision="sha256:" + hashlib.sha256((REVISION + item["taskspec_sha256"]).encode()).hexdigest(),
    )
    row = RawRow(
        "swe-rebench-v2-prs-check-" + canonical_sha256(source.model_dump()),
        source,
        {"task_id": wrapper.id, "task_spec": data.decode()},
    )
    spec = supplement.lower_repaired_package(row, wrapper).task
    text = spec.model_dump_json()
    assert TaskSpec.model_validate_json(text) == spec
    assert spec.labels["source_task_id"] == wrapper.id and spec.labels["upstream_id"] == key
    assert spec.resources.oracle and spec.resources.verifier and grades_in_agent_machine(spec.grader)
    env = spec.environment_requirements
    assert env.offline_after_setup and env.network == "allow"
    req = control_machine_spec(env, 4096)
    assert MachineCapability.NETWORK_CUTOFF in req.capabilities and req.offline_after_setup
    assert req.cpus == 1 and req.memory_mb == 4096 and req.storage_mb == 10240 and req.gpus == 0
    command = env.setup_commands[-1]
    assert ensure_base_only_setup(command) == command and DELIMITER in command
    assert item["base_commit"] + ":refs/heads/base" in command
    assert "git clone -o origin" not in command
    image = item["base_image"].replace("ghcr.io/marin-community", "cr.hf.co/open-athena")
    dockerfile = next(i for i in req.source.files if i.path == "Dockerfile")
    assert base64.b64decode(dockerfile.source.content_base64).decode().splitlines()[0] == "FROM " + image
    out = ROOT / "converted" / f"{key}.json"
    if out.exists():
        assert out.read_text() == text
    else:
        tmp = out.with_suffix(".part")
        tmp.write_text(text)
        tmp.replace(out)
    (group,) = [name for name, original in GROUPS.items() if original == item["base_image"]]
    return dict(
        key=key,
        task_id=spec.id,
        base=item["base_commit"],
        image=image,
        group=group,
        spec_sha=hashlib.sha256(text.encode()).hexdigest(),
        repo=item["repo"],
        arm=item["arm"],
        rank=item.get("rank"),
        recipe=item["base_image_name"],
        parser=item["log_parser"],
        f2p_count=item["fail_to_pass"],
        p2p_count=item["pass_to_pass"],
        order_key=item["order_key"],
    )


def convert(sample):
    q = Path(os.environ["Q"])
    assert subprocess.check_output(["git", "-C", str(q), "rev-parse", "HEAD"], text=True).strip() == REVISION
    assert Path(supplement.__file__).is_relative_to(q)
    lower_rows(sample)


def lower_rows(sample):
    (ROOT / "converted").mkdir(exist_ok=True)
    items = read(ROOT / "packaging.json")
    assert [r["instance_id"] for r in items] == [r["instance_id"] for r in sample]
    entries = []
    holds = []
    for item in items:
        if "hold" in item:
            holds.append(dict(key=item["instance_id"], arm=item["arm"], reason=item["hold"]))
            continue
        try:
            result = lower(item)
        except ValueError as e:
            holds.append(dict(key=item["instance_id"], arm=item["arm"], reason="conversion", detail=str(e)[:140]))
            continue
        entries.append(result)
    assert len(set(r["task_id"] for r in entries)) == len(entries)
    assert len(entries) + len(holds) == len(sample)
    save(ROOT / "converted.json", entries)
    save(ROOT / "holds.json", holds)
    print("converted", len(entries), Counter(r["group"] for r in entries), "held", Counter(r["reason"] for r in holds))


if __name__ == "__main__":
    rows = manifest()["sample"]
    assert len(rows) == 213
    convert(rows)
