# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Reconcile control pairs under issue 12757's reference-solution acceptance rule."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path("artifacts/issue-12757")
EXPANSION = ROOT / "atlas-sample"


def qualify(nop_dir, oracle_dir):
    a, b = (json.loads((p / "record.json").read_bytes()) for p in (nop_dir, oracle_dir))
    assert a["agent"] == "nop" and b["agent"] == "oracle" and a["instance_id"] == b["instance_id"]
    if not a["graded"] or not b["graded"] or a["exception"] or b["exception"]:
        return "ungraded"
    if a["command_exit"] in (None, 124, 137, 143) or b["command_exit"] in (None, 124, 137, 143):
        return "command_incomplete"
    if a["reward"] != 0 or b["reward"] != 1:
        return "unexpected_rewards"
    if not (a["passed"] and b["reported"] and b["f2p"][0] == b["f2p"][1] > 0 and b["p2p"][0] == b["p2p"][1]):
        return "missing_named_evidence"
    if b["command_exit"] == 0:
        return "qualified_clean"

    def parsed(directory):
        f = directory / "results" / directory.name / "verifier" / "test_results.json"
        data = json.loads(f.read_bytes())
        return set(data.get("PASSED", ())), set(data.get("FAILED", ())) | set(data.get("ERROR", ()))

    old_pass, old_fail = parsed(nop_dir)
    new_pass, new_fail = parsed(oracle_dir)
    if b["command_exit"] == 1 and new_fail and new_fail <= old_fail and old_pass <= new_pass:
        return "qualified_persistent_failures"
    return "review_nonzero_reference"


def report(base):
    pilot = base.name == "exact-a-pilot"
    m = json.loads((base / "manifest.json").read_bytes())
    records = []
    for index, item in enumerate(m["sample"]):
        key = item["instance_id"]
        prefix = f"p12757a{index:03}st" if pilot else f"p12757b{index:03}"
        control_dirs = [base / "replay" / f"{prefix}-{key.rsplit('-',1)[1]}-{agent}-1" for agent in ("nop", "oracle")]
        status = (
            qualify(*control_dirs) if all((p / "record.json").exists() for p in control_dirs) else "no_complete_pair"
        )
        records.append({"instance_id": key, "status": status, "source": base.name})
    return records


def main():
    pilot = report(ROOT / "exact-a-pilot")
    assert sum(r["status"].startswith("qualified_") for r in pilot) == 31
    ext = report(EXPANSION)
    data = {
        "counts": {name: Counter(r["status"] for r in rows) for name, rows in (("pilot", pilot), ("expansion", ext))},
        "candidates": [r for r in pilot + ext if r["status"].startswith("qualified_")],
        "expansion": ext,
    }
    output = EXPANSION / "qualification.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(output)
    print(json.dumps(data["counts"]), flush=True)


if __name__ == "__main__":
    main()
