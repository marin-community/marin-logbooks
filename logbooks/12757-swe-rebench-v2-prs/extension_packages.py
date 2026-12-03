# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the unchanged-source packages for the two additional repositories."""

import json
from pathlib import Path

from extend_sample import MANIFEST
from inventory import OUT
from package_pilot import package, sha


def build():
    base = OUT / "extension"
    specs = base / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    digest = "sha256:" + sha(Path(__file__).with_name("package_pilot.py").read_bytes())
    records = []
    for sample in json.loads(MANIFEST.read_text())["sample"].values():
        for item in sample:
            key = item["instance_id"]
            row = json.loads((OUT / "rows" / f"{key}.json").read_text())
            encoded, record = package(item, row, digest)
            (specs / f"{key}.json").write_text(encoded)
            records.append(record)
    (base / "packaging.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Round-tripped", len(records), "packages")


if __name__ == "__main__":
    build()
