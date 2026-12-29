# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and replay-verify a private blinded packet for the completed P1 repairs."""

import argparse
import json
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from math import isfinite

from p1_decon import CONTROL_COUNT, L1_RECEIPT, read, task_text, write
from p1_grader_probes import checked_controls, judge_review_probes
from p1_quality import VERIFYIT_MODES, WITHIN_FAMILY_FAMILIES, quality_profile
from p1_review_bundle import IDENTITY, MAX_BUNDLE_BYTES, MAX_ENTRY_BYTES, SECRET, clip, encoded, review_entry, scrub
from p1_review_bundle_v2 import FILE_LIMIT, QUOTED_SECRET, resource_contents, resource_maps
from p1_verify_review_bundle import FORBIDDEN_KEYS, nested_keys
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskforge.lowering import SCRIPT_JUSTIFICATION
from taskforge.model.workpiece import WORKPIECE
from taskforge.stages.quality_contract import grader_contract_findings
from taskforge.stages.quality_replay import JUDGE_RETRACTION, NONZERO_TOLERANCE, GraderProbe, ProbeExpectation
from verifyit.spec import MODE_DESCRIPTORS, Mode, spec_from_table

RUBRIC_FIELDS = (
    "well_posed",
    "reference_correct",
    "grader_robust",
    "no_answer_leak",
    "capability_fit",
    "difficulty_guess",
    "verdict",
    "reason",
)
EXPECTED = {
    "frontierscience-olympiad": 3,
    "ifbench": 2,
    "imo-answerbench": 48,
    "imo-proofbench": 46,
    "livecodebench": 3,
    "ot-tblite": 3,
    "physics-verified": 48,
    "tb2": 2,
}


def checked_cohort(prefix: StoragePath):
    decon = prefix / "decon"
    files = {
        "seed_input": decon / "seed-screen-input.json",
        "l1": decon / L1_RECEIPT,
        "l2": decon / "l2-receipt.json",
        "l2_verdicts": decon / "l2-verdicts.json",
    }
    if (decon / "projection.json").exists():
        files["projection"] = decon / "projection.json"
    raw = {label: path.read_bytes() for label, path in files.items()}
    from_json = {label: json.loads(blob) for label, blob in raw.items()}
    seeds = {row["id"]: row for row in from_json["seed_input"]}
    l1 = from_json["l1"]
    l2 = from_json["l2"]
    verdicts = from_json["l2_verdicts"]
    flags = set(l1["flagged_seed_ids"])
    if (
        seeds.keys() != verdicts.keys()
        or len(seeds) != len(from_json["seed_input"])
        or not flags <= seeds.keys()
        or sum(group["submitted"] for group in l1["families"].values()) != len(seeds)
        or any(
            l2[field] != CONTROL_COUNT for field in ("known_positives", "screen_positive_hits", "verified_positive_hits")
        )
    ):
        raise ValueError(f"Incomplete holdout coverage in {prefix.parent.name}")
    hashes = {name: sha256(blob).hexdigest() for name, blob in raw.items()}
    return seeds, flags, verdicts, l2, hashes


def checked_judge_probes(
    receipt: dict, final_digest: str, author_role: str, expected: tuple[GraderProbe, ...]
) -> list[dict]:
    """Require scored, exact-reply evidence for each offline judge control."""
    rows = receipt["probes"]
    if (receipt["submission_sha256"], receipt["author_role"], len(rows)) != (final_digest, author_role, len(expected)):
        raise ValueError("Judge control evidence is for a different submission or probe set")
    for row, probe in zip(rows, expected, strict=True):
        if (
            row["probe"] != probe.name
            or row["expected"] != probe.expectation.value
            or row["reply_sha256"] != sha256(probe.reply.encode()).hexdigest()
            or row["status"] != Outcome.GRADED
            or not isinstance(row["reward"], (int, float))
            or not isfinite(row["reward"])
        ):
            raise ValueError(f"Missing matching measured judge control: {probe.name}")
        if probe.expectation is ProbeExpectation.STRICT_ZERO and row["reward"] > 0.0:
            raise ValueError(f"Judge credited a rejected control: {probe.name}")
        if probe.expectation is ProbeExpectation.ZERO and row["reward"] > NONZERO_TOLERANCE:
            raise ValueError(f"Judge credited a rejected control: {probe.name}")
        if probe.expectation is ProbeExpectation.LESS_THAN_FULL and row["reward"] >= 1.0 - NONZERO_TOLERANCE:
            raise ValueError(f"Judge gave full credit to a negative control: {probe.name}")
        if probe.expectation is ProbeExpectation.FULL and row["reward"] < 1.0 - NONZERO_TOLERANCE:
            raise ValueError(f"Judge did not award full credit to the reference control: {probe.name}")
    return rows


def bound_controls(final_digest: str, controls: list[dict], judge_probes: list[dict] | None = None) -> dict:
    payload = [final_digest, controls]
    result = {"submission_sha256": final_digest, "digest_verified": True, "controls": controls}
    if judge_probes is not None:
        payload.append(judge_probes)
        result["judge_probes"] = judge_probes
    return {"sha256": sha256(encoded(payload)).hexdigest(), **result}


def verify_file_contents(contents: str | dict) -> None:
    if isinstance(contents, str):
        return
    if (
        not isinstance(contents, dict)
        or contents.get("encoding") != "base64"
        or contents.keys() != {"encoding", "data", "bytes", "sha256"}
        or not isinstance(contents["data"], str)
    ):
        raise ValueError("A binary review file requires a base64 payload and digest")
    raw = b64decode(contents["data"], validate=True)
    if (len(raw), sha256(raw).hexdigest()) != (contents["bytes"], contents["sha256"]):
        raise ValueError("A binary review file changed after encoding")


def verify_presentation(rows: list[dict], *, require_judge_probes: bool = False) -> None:
    control_digests = {}
    for row in rows:
        if set(row["solver_visible_resources"]) != row["solver_files"].keys():
            raise ValueError("An entry's solver files differ from its visible resource list")
        difficulty = row["difficulty"]
        if difficulty != {"missing": True} and not {"counterpart_pass_rate", "trials", "band"} <= difficulty.keys():
            raise ValueError("An entry lacks its measured difficulty")
        receipt = row["control_receipt"]
        digest = receipt["submission_sha256"]
        probes = receipt.get("judge_probes")
        if require_judge_probes and row["grader_summary"]["checker"] == Mode.JUDGE:
            measured = {probe["probe"] for probe in probes or () if probe["status"] == Outcome.GRADED}
            if not {"blind_template", "judge_hedge", "judge_negation", JUDGE_RETRACTION} <= measured:
                raise ValueError("A judge item lacks measured blind, hedge, negation or retraction controls")
        expected = bound_controls(digest, receipt["controls"], probes)
        if receipt != expected or control_digests.setdefault(receipt["sha256"], digest) != digest:
            raise ValueError("A control receipt is not bound to its task version")
        for field in ("solver_files", "verifier_files", "oracle_files", "reference_files"):
            for contents in row.get(field, {}).values():
                verify_file_contents(contents)
        for path, contents in row["verifier_files"].items():
            if path.endswith(".py"):
                if not isinstance(contents, str):
                    raise ValueError("A Python verifier requires text source")
                try:
                    compile(contents, path, "exec")
                except SyntaxError as error:
                    raise ValueError("A scrubbed Python verifier is not compilable") from error


def reproducible_verifier(summary: dict, grader: VerifyitGrader) -> None:
    """Expose exactly the settings the regional reviewer will reconstruct."""
    summary["checker"] = grader.mode
    summary["settings"] = grader.parameters
    if spec_from_table({"mode": summary["checker"], **summary["settings"]}) != verifyit_spec(grader):
        raise ValueError("The blinded verifier settings do not rebuild the task's declared grading contract")
    if grader.mode == Mode.JUDGE and "judge_spec" not in summary:
        raise ValueError("A packet judge requires its VerifyIt judge rubric")


def selections(p1: StoragePath, additional: list[StoragePath], replacement_families: frozenset[str]):
    physics = p1 / "physics-repair-v1/pre-release"
    physics_rows = [
        {**row, "family": "physics-verified"}
        for row in read(physics / "final-review-index.json")["rows"]
        if row["disposition"].lower() == "accepted"
    ]
    math = p1 / "math-canonical-final-v1/pre-release"
    unchanged = read(math / "canonical-repair-audit.json")["unchanged_with_prior_screen"]
    single = p1 / "math-proofbench-judge-verdict-v1/pre-release"
    minor = p1 / "review-refresh-minor-v1/pre-release"
    explicit = [
        (physics, physics_rows, "physics", 48),
        (p1 / "math-repair-v1/pre-release", unchanged, "math_unchanged", 41),
        (math, read(math / "accepted-index.json"), "math_revised", 52),
        (single, read(single / "accepted-index.json"), "math_revised", 1),
        (minor, read(minor / "accepted-index.json"), "minor", 13),
    ]
    selected = []
    for prefix, rows, cohort, count in explicit:
        if len(rows) != count:
            raise ValueError(f"Unexpected selected count for {cohort}")
        retained = [row for row in rows if row["family"] not in replacement_families]
        if retained:
            selected.append((prefix, retained, cohort, len(retained)))

    covered = set()
    for prefix in additional:
        rows = read(prefix / "accepted-index.json")
        if any(row["family"] in WITHIN_FAMILY_FAMILIES for row in rows):
            seal = prefix / "within-family-receipt.json"
            if not seal.exists():
                raise ValueError("Math and Physics candidates require a within-family overlap receipt")
            within = read(seal)
            rows = [
                row
                for row in rows
                if row["family"] not in WITHIN_FAMILY_FAMILIES
                or within["retained"].get(row["workpiece"]) == row["final_digest"]
            ]
        covered.update(row["family"] for row in rows)
        selected.append((prefix, rows, "additional", len(rows)))
    if replacement_families - covered:
        raise ValueError("Missing verified replacement cohorts")
    return selected


def render(args):
    rows = []
    key = {}
    dispositions = Counter()
    holdout_exclusions = Counter()
    used_workpieces = set()
    full_evidence = args.version >= 4
    file_limit = None if full_evidence else FILE_LIMIT
    for prefix, entries, cohort, count in selections(args.p1, args.additional, args.replacement_families):
        if len(entries) != count:
            raise ValueError(f"Unexpected selected count for {cohort}")
        seeds, flags, verdicts, l2, hashes = checked_cohort(prefix)
        for entry in entries:
            path = entry["workpiece"]
            if path in used_workpieces:
                raise ValueError("Duplicate workpiece in selected versions")
            used_workpieces.add(path)
            family = entry["family"]
            holdout_verdict = verdicts[path]["verdict"]
            if full_evidence and holdout_verdict != "INDEPENDENT":
                holdout_exclusions[family] += 1
                continue
            piece = WORKPIECE.validate_json(StoragePath(path).read_bytes())
            controls, reference = checked_controls(piece, entry)
            if args.version >= 4 and (
                findings := grader_contract_findings(
                    piece.submission.task,
                    quality_profile(family),
                    enforce_scripts=True,
                    verifyit_modes=VERIFYIT_MODES[family],
                )
            ):
                raise ValueError(f"Packet contains an invalid VerifyIt contract in {family}: {findings}")
            if seeds[path]["family"] != entry["family"] or seeds[path]["text"] != task_text(piece.submission.task):
                raise ValueError("Holdout evidence is for a different task version")
            blinded_id = sha256(encoded(["p1-repair-review", path, entry["final_digest"]])).hexdigest()[:16]
            row, cut = review_entry(blinded_id, entry, args.pins, max_bytes=None if full_evidence else MAX_ENTRY_BYTES)
            if args.version >= 4:
                grader = piece.submission.task.grader
                if not isinstance(grader, VerifyitGrader) or grader.mode not in MODE_DESCRIPTORS:
                    raise ValueError("The packet requires a registered VerifyIt grader")
                reproducible_verifier(row["grader_summary"], grader)
                if grader.mode == Mode.SCRIPT:
                    row["grader_summary"]["script_justification"] = json.loads(
                        piece.submission.task.labels[SCRIPT_JUSTIFICATION]
                    )
            files = resource_maps(piece, row, entry, args.pins, include_binary=full_evidence)
            for field, values in files.items():
                row[field] = {}
                for name, text in values.items():
                    limit = None if field == "verifier_files" and name.endswith(".py") else file_limit
                    value, file_cut = clip(text, limit)
                    row[field][name] = value
                    cut |= file_cut
            row["reference_basis"] = "recorded_oracle_or_grader_reference"
            if row["reference_answer"] is None:
                row["reference_answer"], reference_cut = clip(scrub(reference.reply), file_limit)
                cut |= reference_cut
                row["reference_basis"] = "passing_positive_control"
            if reference.files:
                row["reference_files"] = {}
                for resource in reference.files:
                    value, file_cut = clip(resource_contents(resource, include_binary=full_evidence), file_limit)
                    row["reference_files"][scrub(resource.path)] = value
                    cut |= file_cut
            judge_probes = None
            task: TaskSpec = piece.submission.task
            if args.version >= 4 and isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.JUDGE:
                if args.judge_receipts is None:
                    raise ValueError("The packet requires measured JudgeSpec receipts")
                digest = entry["final_digest"]
                expected_probes = judge_review_probes(task, reference.reply, quality_profile(family))
                role = entry["author_role"]
                judge_probes = checked_judge_probes(
                    read(args.judge_receipts / role / f"{digest}.json"), digest, role, expected_probes
                )
            row["control_receipt"] = bound_controls(entry["final_digest"], controls, judge_probes)
            difficulty = piece.difficulty
            if not full_evidence and difficulty is None:
                difficulty = piece.evidence[-1].difficulty
            row["difficulty"] = (
                {"missing": True}
                if difficulty is None
                else {
                    "counterpart_pass_rate": difficulty.counterpart_pass_rate,
                    "trials": difficulty.measured_trials,
                    "band": difficulty.band.name,
                }
            )
            row["solver_files"] = {}
            resources = piece.submission.task.resources
            for resource in (*resources.all, *resources.worker):
                value, file_cut = clip(resource_contents(resource, include_binary=full_evidence), file_limit)
                row["solver_files"][scrub(resource.path)] = value
                cut |= file_cut
            row["evidence_truncated"] = cut
            row["holdout_receipt"] = {
                "l1_flag": path in flags,
                "l2_verdict": holdout_verdict,
                "l2_calibration": {
                    field: l2[field]
                    for field in (
                        "known_positives",
                        "screen_positive_hits",
                        "verified_positive_hits",
                    )
                },
                "receipt_sha256": hashes,
            }
            row["review"] = dict.fromkeys(RUBRIC_FIELDS)
            key[blinded_id] = {**entry, "holdout_root": str(prefix / "decon"), "cohort": cohort}
            rows.append(row)
            dispositions[cohort] += 1
    rows.sort(key=lambda row: (row["family"], row["blinded_id"]))
    verify_presentation(rows, require_judge_probes=args.version >= 4)
    payload = encoded(rows)
    counts = Counter(row["family"] for row in rows)
    if any(counts[family] < count for family, count in EXPECTED.items() if family not in args.replacement_families) or (
        not args.additional and counts != EXPECTED
    ):
        raise ValueError(f"Refreshed packet family coverage changed: {dict(counts)}")
    if args.replacement_families - counts.keys():
        raise ValueError("No holdout-qualified items for a requested replacement family")
    if len(rows) != len(key) or (not full_evidence and len(payload) > MAX_BUNDLE_BYTES):
        raise ValueError("Duplicate blinded IDs or packet too large")
    text = payload.decode()
    if (
        IDENTITY.search(text)
        or SECRET.search(text)
        or QUOTED_SECRET.search(text)
        or set(nested_keys(rows)) & FORBIDDEN_KEYS
    ):
        raise ValueError("Packet failed the blinding or credential screen")
    if any(not row["solver_prompt"] or not row["answer_format"] or not row["grader_summary"] for row in rows):
        raise ValueError("An entry is missing its solver prompt, answer format or grader")
    return (
        payload,
        key,
        {
            "items": len(rows),
            "families": counts,
            "cohorts": dispositions,
            "bytes": len(payload),
            "sha256": sha256(payload).hexdigest(),
            "truncated": sum(row["evidence_truncated"] for row in rows),
            "l1_flags": sum(row["holdout_receipt"]["l1_flag"] for row in rows),
            "l2": Counter(row["holdout_receipt"]["l2_verdict"] for row in rows),
            **({"holdout_exclusions_by_family": holdout_exclusions} if full_evidence else {}),
            **(
                {
                    "binary_solver_files_by_family": {
                        family: sum(
                            isinstance(contents, dict)
                            for row in rows
                            if row["family"] == family
                            for contents in row["solver_files"].values()
                        )
                        for family in counts
                    }
                }
                if full_evidence
                else {}
            ),
            "difficulty_by_family": {
                family: Counter(row["difficulty"].get("band", "UNMEASURED") for row in rows if row["family"] == family)
                for family in counts
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("p1", type=StoragePath)
    parser.add_argument("pins", type=StoragePath)
    parser.add_argument("version", type=int)
    parser.add_argument("--additional", nargs="*", type=StoragePath, default=[])
    parser.add_argument("--replace-family", action="append", default=[])
    parser.add_argument("--judge-receipts", type=StoragePath)
    args = parser.parse_args()
    args.pins = read(args.pins)
    args.replacement_families = frozenset(args.replace_family)
    target = args.p1 / "human-audit"
    bundle = target / f"review-bundle-v{args.version}.json"
    index = target / f"review-unblinding-key-v{args.version}.json"
    summary = target / f"review-bundle-v{args.version}-receipt.json"
    payload, key, receipt = render(args)
    if args.action == "build":
        if bundle.exists() and bundle.read_bytes() != payload:
            raise ValueError("An existing packet version differs from the new payload")
        write(index, key)
        bundle.write_bytes(payload)
        write(summary, receipt)
    if bundle.read_bytes() != payload or read(index) != key or read(summary) != receipt:
        raise ValueError("The stored packet does not match verified inputs")
    print("P1_REFRESH_PACKET", args.action, str(bundle), encoded(receipt).decode(), flush=True)


if __name__ == "__main__":
    main()
