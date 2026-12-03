# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check patch applicability on the exact touched upstream files without executing repository code."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

import requests
from inventory import HERE, OUT, REPO


def patch_headers(patch):
    paths = set()
    for line in patch.splitlines():
        if not line.startswith(("--- ", "+++ ")):
            continue
        name = line[4:].split("\t")[0]
        if name == "/dev/null":
            continue
        prefix, sep, relative = name.partition("/")
        p = Path(relative)
        if prefix not in ("a", "b") or not sep or p.is_absolute() or ".." in p.parts or ".git" in p.parts:
            raise ValueError(name)
        paths.add(relative)
    return paths


def git(directory, *args, data=None):
    return subprocess.run(["git", *args], cwd=directory, input=data, text=True, capture_output=True)


def main(extension=False):
    if extension:
        samples = json.loads((HERE / "three-repo-extension.json").read_text())["sample"]
        items = [r for sample in samples.values() for r in sample]
        results = OUT / "extension" / "patch-checks.json"
    else:
        items = json.loads((HERE / "pilot.json").read_text())["sample"]
        results = HERE / "patch-checks.json"
    records = []
    with requests.Session() as http:
        for item in items:
            key = item["instance_id"]
            row = json.loads((OUT / "rows" / f"{key}.json").read_text())
            repo = item.get("repository", REPO)
            patches = [row["patch"], row["test_patch"]]
            paths = set.union(*(patch_headers(p) for p in patches))
            with tempfile.TemporaryDirectory(dir=OUT) as temp:
                root = Path(temp)
                git(root, "init", "-q").check_returncode()
                for name in sorted(paths):
                    url = f"https://raw.githubusercontent.com/{repo}/{row['base_commit']}/{quote(name)}"
                    resp = http.get(url, timeout=30)
                    if resp.status_code == 404:
                        continue
                    resp.raise_for_status()
                    dest = root / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(resp.content)
                checks = {}
                for label, cmd, patch in [
                    ("test_at_base", ["apply", "--check"], patches[1]),
                    ("reference_at_base", ["apply"], patches[0]),
                    ("test_after_reference", ["apply", "--check"], patches[1]),
                ]:
                    if label == "test_after_reference" and not checks["reference_at_base"]["applies"]:
                        continue
                    result = git(root, *cmd, data=patch)
                    checks[label] = {"applies": result.returncode == 0, "stderr": result.stderr.strip()[:1500]}
                records.append(dict(instance_id=key, fetched_commit=row["base_commit"], checks=checks))
    results.write_text(json.dumps(records, indent=2) + "\n")
    print([(r["instance_id"], [c["applies"] for c in r["checks"].values()]) for r in records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", action="store_true")
    main(parser.parse_args().extension)
