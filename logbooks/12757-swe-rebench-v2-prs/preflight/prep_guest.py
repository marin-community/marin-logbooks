# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run inside a disposable CPU guest. Never install or execute anything from a task repository."""

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path.cwd()
BOOK = WORK / "book"
CODE = BOOK / "preflight"


def read(path):
    return json.loads(path.read_bytes())


def invoke(tree, source, root):
    folder = WORK / tree
    paths = [CODE, BOOK, folder, folder / "vendor/harbor/src", *sorted(folder.glob("lib/*/src"))]
    env = dict(os.environ, A=str(WORK / "legacy"), ROOT=str(root), PYTHONPATH=os.pathsep.join(map(str, paths)))
    subprocess.run([sys.executable, "-P", "-B", "-c", source], check=True, env=env)


def package(root):
    invoke(
        "legacy",
        "from pack import package_rows; from common import ROOT,read; "
        'package_rows(read(ROOT/"manifest.json")["sample"])',
        root,
    )
    invoke(
        "current",
        "from convert_fresh import lower_rows; from common import ROOT,read; "
        'lower_rows(read(ROOT/"manifest.json")["sample"])',
        root,
    )
    rows = read(root / "converted.json")
    dest = WORK / f"{root.name}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for name in ("converted.json", "holds.json", "packaging.json", "manifest.json"):
            z.write(root / name, name)
        for row in rows:
            key = row["key"]
            raw = read(root / "rows" / f"{key}.json")
            checks = {f: raw[f] for f in ("FAIL_TO_PASS", "PASS_TO_PASS")}
            checks["install_config"] = {k: raw["install_config"][k] for k in ("test_cmd", "install")}
            z.writestr(f"rows/{key}.json", json.dumps(checks))
            z.write(root / "converted" / f"{key}.json", f"converted/{key}.json")
    with dest.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(sha=sha, size=dest.stat().st_size, converted=len(rows))


def main():
    plan = read(WORK / "assignment.json")
    (WORK / "artifacts/issue-12757").mkdir(parents=True, exist_ok=True)
    source = WORK / "source"
    (source / "rows").mkdir(parents=True, exist_ok=True)
    items = [r for part in plan for r in part["sample"]]
    (source / "manifest.json").write_text(json.dumps(dict(plan[0], sample=items)))
    invoke("legacy", "from fetch_exact_a import fetch; from common import ROOT; fetch(ROOT)", source)
    results = {}
    for part in plan:
        root = WORK / str(part["sample"][0]["queue_position"])
        (root / "rows").mkdir(parents=True)
        (root / "manifest.json").write_text(json.dumps(part))
        for row in part["sample"]:
            path = source / "rows" / (row["instance_id"] + ".json")
            path.rename(root / "rows" / path.name)
        start = time.time()
        results[root.name] = dict(package(root), elapsed=round(time.time() - start, 2))
        print("complete", root.name, results[root.name]["converted"], flush=True)
    (WORK / "index.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
