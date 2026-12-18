# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a guest bundle from two immutable Marin revisions and the published conversion scripts."""

import ast
import subprocess
import tarfile
import tempfile
from pathlib import Path

from common import CODE, ROOT
from queue_plan import digest

ADAPTER = "5c189924504d39376e0618936885d49dcaf84bab"
IMPORTER = "c983cc2e029c1c5f0a681345492653ae70f5c00c"
DATA = "experiments/post_training/task_curation/datasets"
SWE = f"{DATA}/swe_rebench_v2"
LIBRARIES = [f"lib/{lib}/src" for lib in ("rigging", "finestore", "verifyit", "shellbox", "taskcompendium")]
LEGACY = [
    "experiments/__init__.py",
    f"{DATA}/native_harbor.py",
    f"{DATA}/tasktrove/conversion/archive.py",
    *(
        f"{SWE}/{name}"
        for name in ("convert.py", "groups.py", "workspace.py", "upstream", "inputs/base-image-bindings.json")
    ),
    "experiments/post_training/task_curation/environment.py",
    "experiments/post_training/task_curation/environment_fidelity.py",
    "vendor/harbor/src/harbor",
    "vendor/harbor/src/harbor_config",
    *LIBRARIES,
]
CURRENT = [
    *LIBRARIES,
    "experiments/__init__.py",
    *(f"{SWE}/{n}.py" for n in ("supplement", "checkout", "grader_warmup")),
]
FILES = ("common.py", "pack.py", "convert_fresh.py", "reviewed-inputs.json", "prep_guest.py", "prep-requirements.txt")
PARENT = (
    "inventory.py",
    "fetch_exact_a.py",
    "freeze_atlas_sample.py",
    "package_pilot.py",
    "package_exact_a.py",
    "package_atlas_sample.py",
)


def archive(pin, paths, dest):
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git", "archive", pin, *paths], stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as source:
            source.extractall(dest, filter="data")


def conversion_only(path):
    # The data-source registry imports the full training stack. Copy the exact classes and functions
    # used for lowering from the pinned module and leave out registry declarations.
    source = path.read_text()
    lines = source.splitlines(keepends=True)
    keep = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.module in (
            "experiments.post_training.task_curation.pipeline",
            "experiments.post_training.task_curation.source",
        ):
            continue
        if isinstance(node, ast.Assign) and node.targets[0].id == "PANEL":
            continue
        keep.extend(lines[node.lineno - 1 : node.end_lineno])
        if isinstance(node, ast.FunctionDef) and node.name == "lower_repaired_package":
            break
    else:
        raise RuntimeError("Missing pinned importer")
    path.write_text("".join(keep))


def build(folder):
    archive(ADAPTER, LEGACY, folder / "legacy")
    archive(IMPORTER, CURRENT, folder / "current")
    conversion_only(folder / "current" / SWE / "supplement.py")
    (folder / "book/preflight").mkdir(parents=True)
    for name in FILES:
        (folder / "book/preflight" / name).write_bytes((CODE / name).read_bytes())
    for name in PARENT:
        (folder / "book" / name).write_bytes((CODE.parent / name).read_bytes())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        work = Path(temporary)
        build(work)
        dest = ROOT / "prep.tar.gz"
        with tarfile.open(dest.with_suffix(".part"), "w:gz", compresslevel=3) as bundle:
            for child in work.iterdir():
                bundle.add(child, arcname=child.name)
        dest.with_suffix(".part").replace(dest)
        print("Public source bundle", dest.stat().st_size, digest(dest))
