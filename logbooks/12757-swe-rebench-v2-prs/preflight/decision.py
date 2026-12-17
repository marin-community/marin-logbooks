# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify complete controls using the previously published acceptance rule."""

import re

from common import ROOT, read

NEXT = {"reference_clean", "reference_needs_baseline"}
QUALIFIED = {"qualified_clean", "qualified_persistent"}
UNCERTAIN = {
    "timeout",
    "disconnected",
    "provider_error",
    "incomplete",
    "no_grade",
    "missing_report",
    "invalid_report",
    "interrupted",
}


def failures(results):
    return set(results.get("FAILED", [])) | set(results.get("ERROR", []))


def classify(out, rec, ref):
    if not rec.get("cutoff") or rec.get("reward") is None:
        return "no_grade"
    if rec.get("truncated") or not all(
        (out / name).is_file() for name in ("report.json", "test_results.json", "test_output.log")
    ):
        return "missing_report"
    report = read(out / "report.json")
    raw = read(out / "test_results.json")
    source = read(ROOT / "rows" / (rec["key"] + ".json"))
    f2p = report.get("fail_to_pass", {})
    p2p = report.get("pass_to_pass", {})
    if set(f2p) != set(source["FAIL_TO_PASS"]) or set(p2p) != set(source["PASS_TO_PASS"]):
        return "invalid_report"
    counts = report.get("parsed_counts", {})
    if any(len(raw.get(k, [])) != counts.get(k, 0) for k in ("PASSED", "FAILED", "ERROR", "SKIPPED")):
        return "invalid_report"
    rec["counts"] = counts
    rec["f2p"] = [sum(f2p.values()), len(f2p)]
    rec["p2p"] = [sum(p2p.values()), len(p2p)]
    rec["named_failed"] = len(set(f2p) & set(raw.get("FAILED", [])))
    log = (out / "test_output.log").read_bytes()
    exits = re.findall(rb"^test_cmd exit code: (\d+)\s*$", log, re.M)
    rc = int(exits[-1]) if exits else None
    rec["command_exit"] = rc
    if rc in (None, 124, 137, 143):
        return "incomplete"
    if report.get("unscorable") or not any(counts.get(k, 0) for k in ("PASSED", "FAILED", "ERROR")):
        return "no_test_evidence"
    if rec["control"] == "reference":
        if rec["reward"] != 1 or not f2p or not all(f2p.values()) or not all(p2p.values()):
            return "reference_named_failure"
        if rc == 0:
            return "reference_clean"
        if rc == 1 and failures(raw):
            return "reference_needs_baseline"
        return "reference_command_failure"
    if rec["reward"] != 0 or not rec["named_failed"] or not all(p2p.values()):
        return "base_not_discriminating"
    gold_rec = read(ref / "receipt.json")
    if gold_rec["status"] not in NEXT or gold_rec["key"] != rec["key"] or gold_rec["spec_sha"] != rec["spec_sha"]:
        raise ValueError("invalid reference pairing")
    if gold_rec["status"] == "reference_clean":
        return "qualified_clean"
    gold = read(ref / "test_results.json")
    if failures(gold) and failures(gold) <= failures(raw) and set(raw["PASSED"]) <= set(gold["PASSED"]):
        return "qualified_persistent"
    return "new_failure"
