# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Package the frozen population without replacing failed or unavailable rows."""

import json
from collections import Counter
from pathlib import Path

from fetch_exact_a import PANEL, check_row
from inventory import HERE
from package_pilot import convert, package, sha

PROFILES = {"standard": (4, 8192), "small": (2, 4096)}


def runtime_language(base, parser):
    if base == "c" and "cpp" in parser:
        return "cpp"
    if base.startswith("node"):
        return "javascript"
    return base.split("_")[0].split("-")[0].split(":")[0]


def build():
    manifest = json.loads((PANEL / "manifest.json").read_text())
    records = []
    for profile, (cpus, memory_mb) in PROFILES.items():
        specs = PANEL / "specs" / profile
        specs.mkdir(parents=True, exist_ok=True)
        importer = "sha256:" + sha(
            Path(__file__).read_bytes() + (HERE / "package_pilot.py").read_bytes() + profile.encode()
        )
        for item in manifest["sample"]:
            key = item["instance_id"]
            if profile == "small" and key not in manifest["audit_and_resource_subset"]:
                continue
            record = {"instance_id": key, "profile": profile}
            path = PANEL / "rows" / (key + ".json")
            if key == "redis__redis-12056":
                records.append({**record, "state": "held", "reason": "Live vulnerability reproduction in requested verification"})
                continue
            row = json.loads(path.read_bytes())
            assert check_row(row, item)
            # The converter holds several copies of the encoded grading configuration.
            # Defer this 245,821-test row to a machine sized for its native round trip.
            if len(row["PASS_TO_PASS"]) > 200000:
                records.append({**record, "state": "held", "reason": "Oversize grading configuration on shared packaging host"})
                continue
            try:
                convert.task_files.grader_source(item["log_parser"])
                if not any(name.strip() for name in row["FAIL_TO_PASS"] or []):
                    raise ValueError("No named FAIL_TO_PASS test")
                encoded, details = package(
                    item, row, importer, language=runtime_language(item["base_image_name"], item["log_parser"]),
                    cpus=cpus, memory_mb=memory_mb,
                )
            except ValueError as exc:
                record.update(state="held", reason=str(exc)[:600])
            else:
                (specs / (key + ".json")).write_text(encoded)
                record.update(state="packaged", task_id=details["task_id"], taskspec_sha256=details["taskspec_sha256"])
            records.append(record)
    (PANEL / "packaging.json").write_text(json.dumps(records, indent=2) + "\n")
    print(Counter((r["profile"], r["state"]) for r in records), flush=True)


if __name__ == "__main__":
    build()
