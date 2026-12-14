# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild and check the CP4 pair in a fresh directory. No job submission."""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = {"control": "control.patch", "candidate": "shared.patch"}
CLI_SHA256 = "cb26d34205fc7905216daa048e3ea1beaa6db958961b836527915d524f50fbe0"


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def inventory(folder: Path) -> dict[str, str]:
    records = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            value = "link:" + str(path.readlink())
        elif path.is_file():
            value = ("exec:" if path.stat().st_mode & 0o111 else "file:") + sha(path.read_bytes())
        else:
            continue
        records[str(path.relative_to(folder))] = value
    return records


def apply_patch(work: Path, patch: bytes) -> None:
    subprocess.run(["git", "apply", "--no-index", "--whitespace=error", "-"], input=patch, cwd=work, check=True)


def stage(root: Path, manifest: dict, variant: str) -> None:
    """Read the pinned commit from the current repository and apply each patch separately."""
    root.mkdir()
    tar = subprocess.check_output(["git", "archive", "--format=tar", manifest["base"]])
    if sha(tar) != manifest["archive_sha256"]:
        raise ValueError("Git archive differs from the source freeze")
    base = root / "base"
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as archive:
        archive.extractall(base, filter="tar")
    for arm, name in PATCH.items():
        patch = (HERE / name).read_bytes()
        if sha(patch) != manifest[arm + "_patch"]:
            raise ValueError(f"{arm} patch changed")
        shutil.copytree(base, root / arm, symlinks=True)
        apply_patch(root / arm, patch)

    if variant != "shared":
        extra = (HERE / f"{variant}.patch").read_bytes()
        if sha(extra) != manifest["variants"][variant]["patch_sha256"]:
            raise ValueError(f"{variant} patch changed")
        apply_patch(root / "candidate", extra)

    # Only the submitting CLI overrides preemption retries. Neither GPU workspace includes this edit.
    shutil.copytree(base / "lib/iris/src/iris", root / "submitter/iris", symlinks=True)
    apply_patch(root / "submitter", (HERE / "submitter.patch").read_bytes())


def verify(root: Path, manifest: dict) -> None:
    """Check every path, file identity, executable bit and symbolic link against the original freeze."""
    trees = {}
    for arm, expected in manifest["trees"].items():
        records = inventory(root / arm)
        digest = sha(json.dumps(records, sort_keys=True, separators=(",", ":")).encode())
        if digest != expected:
            raise ValueError(f"{arm} source differs from the pinned tree")
        trees[arm] = records
        print(arm, digest)
    a, b = trees["control"], trees["candidate"]
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if changed != sorted(manifest["differing_files"]):
        raise ValueError("Unexpected difference between control and candidate")
    cli = inventory(root / "base/lib/iris/src/iris")
    cli["cli/job.py"] = "file:" + CLI_SHA256
    if inventory(root / "submitter/iris") != cli:
        raise ValueError("Unexpected Iris submitter code")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    parser.add_argument("root", type=Path)
    sources = json.loads((HERE / "sources.json").read_bytes())
    parser.add_argument("--variant", choices=["shared", *sources["variants"]], default="shared")
    args = parser.parse_args()
    if args.variant != "shared":
        variant = sources["variants"][args.variant]
        sources["trees"]["candidate"] = variant["candidate_tree"]
        sources["differing_files"].extend(variant.get("additional_differences", []))
    if args.action == "stage":
        stage(args.root.resolve(), sources, args.variant)
    verify(args.root.resolve(), sources)
