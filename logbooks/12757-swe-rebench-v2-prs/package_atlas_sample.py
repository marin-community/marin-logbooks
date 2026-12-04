# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Package the frozen extension on the one-core qualification profile."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from fetch_exact_a import check_row
from freeze_atlas_sample import DEST
from package_exact_a import runtime_language
from package_pilot import convert, package, sha

REVIEW = re.compile(
    r"\b(?:exploit(?:s|ed|able|ation)?|vulnerabilit(?:y|ies)|bypass(?:es|ed)?|fuzz(?:er|ing)?|"
    r"payload injection|injection attack|XSS|SSRF|CSRF|RCE|CVE-\d+|directory traversal|path traversal|"
    r"privilege escalation|denial.of.service|buffer overflow|use.after.free|double.free|shellcode|"
    r"malware|penetration test|credential theft|arbitrary code execution|weaponiz\w*|bioweapon\w*|"
    r"viral vector|pathogenicity|virulence)\b",
    re.I,
)


def build():
    manifest = json.loads((DEST / "manifest.json").read_bytes())
    specs = DEST / "specs" / "one"
    specs.mkdir(parents=True, exist_ok=True)
    # Eligibility decisions are independent of the frozen format of the 230 existing packages.
    assert (
        sha(Path(__file__).with_name("package_pilot.py").read_bytes())
        == "ba150fbadd208ab9ba62991c93ae5ff23ea25046e750d4bf45b4b2688227409e"
    )
    importer = "sha256:695d3366b754099ae695b63afe0c5b2a56dc20dfc7a5ed5406bdca5bf87e8312"
    reviewed = json.loads(Path(__file__).with_name("atlas-reviewed-rows.json").read_text())
    receipt = DEST / "packaging.json"
    previous = {r["instance_id"]: r for r in json.loads(receipt.read_bytes())} if receipt.exists() else {}
    records = []
    for i, item in enumerate(manifest["sample"]):
        key = item["instance_id"]
        f = DEST / "rows" / (key + ".json")
        prior = previous.get(key, {})
        if prior.get("importer") == importer and prior.get("state") == "packaged":
            assert sha((specs / (key + ".json")).read_bytes()) == prior["taskspec_sha256"]
            records.append(prior)
            continue
        rec = dict(index=i, instance_id=key, profile="one", importer=importer)
        records.append(rec)
        if not f.is_file():
            rec.update(state="held", reason="source row unavailable")
            continue
        if f.stat().st_size > 2_000_000:
            rec.update(state="held", reason="large package requires larger packaging worker")
            continue
        row = json.loads(f.read_bytes())
        assert check_row(row, item)
        if key in reviewed:
            assert sha(f.read_bytes()) == reviewed[key]["sha256"], key
        elif REVIEW.search("\n".join(row[k] for k in ("problem_statement", "patch", "test_patch"))):
            rec.update(state="held", reason="content requires separate review")
            continue
        try:
            convert.task_files.grader_source(item["log_parser"])
            if not any(x.strip() for x in row["FAIL_TO_PASS"] or []):
                raise ValueError("missing named regression")
            encoded, details = package(
                item,
                row,
                importer,
                language=runtime_language(item["base_image_name"], item["log_parser"]),
                cpus=1,
                memory_mb=4096,
            )
        except (ValueError, KeyError) as e:
            rec.update(state="held", reason=str(e)[:350])
            continue
        target = specs / (key + ".json")
        target.with_suffix(".tmp").write_text(encoded)
        target.with_suffix(".tmp").replace(target)
        recipe = {k: row["install_config"][k] for k in ("base_image_name", "install", "log_parser")}
        rec.update(
            state="packaged",
            task_id=details["task_id"],
            taskspec_sha256=details["taskspec_sha256"],
            recipe=hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
        )
    path = DEST / "packaging.json"
    path.with_suffix(".tmp").write_text(json.dumps(records, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    print(Counter(r["state"] for r in records), flush=True)


if __name__ == "__main__":
    build()
