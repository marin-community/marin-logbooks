# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build native Harbor wrappers with the pinned V2 converter and no runtime repairs."""

import hashlib
import re
from collections import Counter

from common import CODE, MISSING, ROOT, manifest, read, save
from fetch_exact_a import check_row
from package_atlas_sample import REVIEW
from package_exact_a import runtime_language
from package_pilot import package

RESTRICTED = re.compile(
    r"\b(?:remote code|arbitrary code|command injection|privilege escalation|credential attack|"
    r"reverse shell|authentication bypass|backdoor|cryptanalysis|pathogen|virus engineering|"
    r"oligonucleotide synthesis|phishing|malicious|offensive security|SQL injection|password crack|"
    r"deserialization attack|arbitrary file read|code injection|denial of service|hacking|"
    r"security flaw|XXE|DoS attack|ransomware|brute force attack)\b",
    re.I,
)
LIMIT = 2_000_000


def build(item, importer):
    key = item["instance_id"]
    parser = item["log_parser"]
    row_path = ROOT / "rows" / f"{key}.json"
    if parser in MISSING:
        return {"hold": "missing_parser"}
    if not row_path.exists():
        return {"hold": "staging"}
    if row_path.stat().st_size > LIMIT:
        return {"hold": "large_record"}
    row = read(row_path)
    if not check_row(row, item):
        raise ValueError(f"Identity mismatch {key}")
    combined = "\n".join(row[k] for k in ("problem_statement", "patch", "test_patch"))
    reviewed = read(CODE / "reviewed-inputs.json")
    if key in reviewed:
        assert reviewed[key] == hashlib.sha256(row_path.read_bytes()).hexdigest()
    elif REVIEW.search(combined) or RESTRICTED.search(combined):
        return {"hold": "content_review"}
    if not any(t.strip() for t in row["FAIL_TO_PASS"] or []):
        return {"hold": "missing_named_regression"}
    destination = ROOT / "specs" / "one" / f"{key}.json"
    try:
        encoded, info = package(
            item, row, importer, language=runtime_language(item["base_image_name"], parser), cpus=1, memory_mb=4096
        )
    except (ValueError, KeyError, AssertionError) as exc:
        return {"hold": "packaging", "reason": type(exc).__name__, "message": str(exc)[:120]}
    if destination.exists():
        old = read(destination)
        if old["source"]["importer_revision"] != importer:
            raise RuntimeError("incompatible outputs")
        assert destination.read_text() == encoded
    else:
        tmp = destination.with_suffix(".part")
        tmp.write_text(encoded)
        tmp.replace(destination)
    return {"state": "wrapped", **info}


def package_rows(sample):
    (ROOT / "specs" / "one").mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256()
    for path in [CODE.parent / "package_pilot.py", CODE.parent / "package_exact_a.py"]:
        fingerprint.update(path.read_bytes())
    importer = "sha256:" + fingerprint.hexdigest()
    records = []
    for item in sample:
        rec = build(item, importer)
        records.append(dict(item, **rec))
        if len(records) % 50 == 0:
            print("wrapped or held", len(records))
    save(ROOT / "packaging.json", records)
    print(Counter(r.get("hold", "wrapped") for r in records))


if __name__ == "__main__":
    package_rows(manifest()["sample"])
