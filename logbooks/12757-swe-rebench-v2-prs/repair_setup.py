# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive xgcm#456's native task with a pinned SciPy wheel while preserving the original trial."""

import base64
import hashlib
from pathlib import Path

import tomlkit
from inventory import OUT
from taskcompendium.harbor.native_package import validate_native_package
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.native_harbor import native_task

KEY = "xgcm__xgcm-456"
WHEEL = (
    "https://files.pythonhosted.org/packages/8e/6d/41991e503e51fc1134502694c5fa7a1671501a17ffa12716a4a9151af3df/"
    "scipy-1.15.3-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    "#sha256=9e2abc762b0811e09a0d3258abee2d98e0c703eee49464ce0069590846f31d40"
)


def repair():
    parent = TaskSpec.model_validate_json((OUT / "specs" / f"{KEY}.json").read_bytes())
    resources = (*parent.resources.verifier, *parent.resources.oracle)
    files = {f.path: f.source.content_base64 for f in resources}
    doc = tomlkit.parse(base64.b64decode(files["task.toml"]).decode())
    setup = doc["environment"]["setup"]
    before = '\ncontrol_python=""'
    assert setup["command"].count(before) == 1
    install = f"\npython -m pip install --no-deps '{WHEEL}'\npython -c 'import scipy.interpolate'\n"
    setup["command"] = setup["command"].replace(before, install + before)
    files["task.toml"] = base64.b64encode(tomlkit.dumps(doc).encode()).decode()
    source = Source.model_validate(
        {
            **parent.source.model_dump(),
            "importer_revision": canonical_sha256(
                {
                    "parent": parent.source.importer_revision,
                    "setup_recipe": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                }
            ),
        }
    )
    task_id = "swe-rebench-v2-prs-" + canonical_sha256(source.model_dump())
    data = {
        "files": files,
        "file_metadata": {f.path: {"mode": f.mode, "mtime_ns": f.mtime_ns} for f in resources},
        "directory_metadata": {},
        "archive_links": {},
        "archive_sha256": canonical_sha256(files),
    }
    task = native_task(RawRow(task_id, source, data), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    task = task.model_copy(
        update={
            "integrity_contract": parent.integrity_contract,
            "labels": {**parent.labels, **task.labels, "parent_task_id": parent.id, "scipy_wheel": WHEEL},
        }
    )
    task = TaskSpec.model_validate_json(task.model_dump_json())
    validate_native_package(task)
    assert task.context == parent.context and task.resources.oracle == parent.resources.oracle
    assert {f.path: f.source for f in task.resources.verifier if f.path != "task.toml"} == {
        f.path: f.source for f in parent.resources.verifier if f.path != "task.toml"
    }
    dest = OUT / "scipy-repair" / "specs"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{KEY}.json").write_text(task.model_dump_json())


if __name__ == "__main__":
    repair()
