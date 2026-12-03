# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the packaged Harbor reward and the underlying named-test observations."""

import argparse
import json
from pathlib import Path

from inventory import OUT


def evidence(directory, instance, agent):
    row = json.loads((OUT / "rows" / f"{instance}.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    verifier = result.get("verifier_result") or {}
    reward = (verifier.get("rewards") or {}).get("reward")
    exception = result.get("exception_info") or {}
    summary = {"instance": instance, "control": agent, "reward": reward, "exception": exception.get("exception_type")}
    report_dir = directory / "verifier"
    if not (report_dir / "test_results.json").is_file():
        return {**summary, "outcome": "missing_test_results"}
    statuses = json.loads((report_dir / "test_results.json").read_text())
    observations = {name: status for status, names in statuses.items() for name in names}
    f2p = {k: observations.get(k, "MISSING") for k in row["FAIL_TO_PASS"]}
    p2p = {k: observations.get(k, "MISSING") for k in row["PASS_TO_PASS"]}
    existing_pass = all(v == "PASSED" for v in p2p.values())
    oracle_ok = reward == 1 and all(v == "PASSED" for v in f2p.values())
    base_ok = reward == 0 and "FAILED" in f2p.values()
    ok = not exception and existing_pass and (oracle_ok if agent == "oracle" else base_ok)
    outcome = "pass" if ok else "control_mismatch"
    log_path = report_dir / "test_output.log"
    if not ok and log_path.is_file():
        log = log_path.read_text(errors="replace")
        if "ERROR collecting " in log and not any(v in ("PASSED", "FAILED") for v in f2p.values()):
            outcome = "collection_error"
        elif "MISSING" in (*f2p.values(), *p2p.values()):
            outcome = "missing_named_results"
    unexpected = sorted(set(statuses.get("FAILED", [])) - (f2p.keys() | p2p.keys()))
    return {**summary, "outcome": outcome, "f2p": f2p, "p2p": p2p, "other_failures": unexpected}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("instance")
    p.add_argument("agent", choices=["nop", "oracle"])
    args = p.parse_args()
    print(json.dumps(evidence(args.directory, args.instance, args.agent), indent=2))
