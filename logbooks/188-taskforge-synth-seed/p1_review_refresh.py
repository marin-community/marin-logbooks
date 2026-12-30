# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and replay-verify a private blinded packet for the completed P1 repairs."""

import argparse
import json
from base64 import b64decode
from collections import Counter
from hashlib import sha256
from pathlib import PurePosixPath

from p1_closed_form import packet_closed_form_controls
from p1_decon import CONTROL_COUNT, L1_RECEIPT, exact_review_dispositions, read, task_text, write
from p1_difficulty import reconcile_replays
from p1_document_registry import LONG_CONTEXT_FAMILIES, PacketDocuments, document_fingerprint, shares_document
from p1_factual_sources import uniqueness_receipt
from p1_grader_probes import (
    checked_controls,
    checked_judge_probes,
    checked_workspace_probes,
    judge_review_probes,
    packet_judge_pin,
)
from p1_quality import (
    LEGACY_WITHIN_FAMILY,
    ROUND_TWO_TEMPLATE_SHARES,
    VERIFYIT_MODES,
    WITHIN_FAMILY_FAMILIES,
    quality_profile,
)
from p1_reference_verification import checked_reference_receipt, closed_form_spec
from p1_review_bundle import IDENTITY, MAX_BUNDLE_BYTES, MAX_ENTRY_BYTES, SECRET, clip, encoded, review_entry, scrub
from p1_review_bundle_v2 import FILE_LIMIT, QUOTED_SECRET, resource_contents, resource_maps
from p1_verify_review_bundle import FORBIDDEN_KEYS, nested_keys
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.grading_result import Outcome
from taskcompendium.models import GraderMachine, TaskSpec, VerifyitGrader, judge_spec, verifyit_spec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.lowering import SCRIPT_JUSTIFICATION
from taskforge.model.quality import QualityCheck, QualityProfile, QualityStatus
from taskforge.model.review import Accept, Difficulty
from taskforge.model.workpiece import WORKPIECE, Workpiece
from taskforge.stages.quality import canonical_reply, visible_text
from taskforge.stages.quality_contract import grader_contract_findings
from taskforge.stages.quality_replay import JUDGE_RETRACTION, RECALL_PROBES
from verifyit.grade import numeric_tolerance
from verifyit.numeric import numeric_literal
from verifyit.spec import MODE_DESCRIPTORS, JudgeSpec, Mode, NumericSpec, WorkspaceStateSpec, spec_from_table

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
WORKSPACE_FAMILIES = ("tb2", "ot-tblite")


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


def bound_controls(
    final_digest: str,
    controls: list[dict],
    judge_probes: list[dict] | None = None,
    closed_form_probes: list[dict] | None = None,
    workspace_probes: list[dict] | None = None,
    judge_connection: dict[str, str] | None = None,
) -> dict:
    payload = [final_digest, controls]
    result = {"submission_sha256": final_digest, "digest_verified": True, "controls": controls}
    if judge_probes is not None:
        payload.append(judge_probes)
        result["judge_probes"] = judge_probes
    if closed_form_probes is not None:
        payload.append(closed_form_probes)
        result["closed_form_probes"] = closed_form_probes
    if workspace_probes is not None:
        payload.append(workspace_probes)
        result["workspace_probes"] = workspace_probes
    if judge_connection is not None:
        payload.append(judge_connection)
        result["judge_connection"] = judge_connection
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


def verify_presentation(
    rows: list[dict], *, require_judge_probes: bool = False, require_judge_pin: bool = False
) -> None:
    control_digests = {}
    for row in rows:
        if set(row["solver_visible_resources"]) != row["solver_files"].keys():
            raise ValueError("An entry's solver files differ from its visible resource list")
        difficulty = row["difficulty"]
        if difficulty != {"missing": True} and not {"counterpart_pass_rate", "trials", "band"} <= difficulty.keys():
            raise ValueError("An entry lacks its measured difficulty")
        if hardening := row.get("hardening"):
            before = hardening["before"]
            if (
                before.get("band") != "TOO_EASY"
                or not {"counterpart_pass_rate", "trials"} <= before.keys()
                or hardening["rounds"] < 1
                or (hardening["reverted"] and difficulty.get("band") != "TOO_EASY")
            ):
                raise ValueError("An entry's hardening receipt does not match its difficulty")
        receipt = row["control_receipt"]
        digest = receipt["submission_sha256"]
        probes = receipt.get("judge_probes")
        connection = receipt.get("judge_connection")
        if require_judge_probes and row["grader_summary"]["checker"] == Mode.JUDGE:
            measured = {probe["probe"] for probe in probes or () if probe["status"] == Outcome.GRADED}
            if not {"blind_template", "judge_hedge", "judge_negation", JUDGE_RETRACTION} <= measured:
                raise ValueError("A judge item lacks measured blind, hedge, negation or retraction controls")
            if require_judge_pin and connection != packet_judge_pin():
                raise ValueError("A judge item's measured controls lack the packet's verifier pin")
        expected = bound_controls(
            digest,
            receipt["controls"],
            probes,
            receipt.get("closed_form_probes"),
            receipt.get("workspace_probes"),
            connection,
        )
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


def checked_structure_evidence(task: TaskSpec, source: dict) -> dict:
    """Bind the solver's staged structure and integer verifier to the pinned query result."""
    mounted = [
        resource for resource in (*task.resources.all, *task.resources.worker)
        if PurePosixPath(resource.path).suffix.lower() in {".cif", ".mmcif", ".pdb"}
    ]
    if len(mounted) != 1 or sha256(resource_bytes(mounted[0])).hexdigest() != source["structure_sha256"]:
        raise ValueError("PDBThink structure file is missing or changed")
    path = "/" + mounted[0].path
    if not any(path in text for _, text in visible_text(task)):
        raise ValueError("PDBThink solver request does not name the staged structure")
    spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
    if (
        not isinstance(spec, NumericSpec)
        or numeric_literal(spec.expected) != numeric_literal(source["reference_value"])
        or numeric_tolerance(spec) >= 1
        or spec.sech_scale is not None
    ):
        raise ValueError("PDBThink verifier does not match the staged query's exact integer answer")
    return {
        "solver_file": mounted[0].path,
        "structure_sha256": source["structure_sha256"],
        "query_type": source["capability_category"],
        "tool": source["structure_tool"],
        "cutoff_angstroms": source["cutoff_angstroms"],
        "deciding_distance_margin_angstroms": 0.1,
    }


def workspace_replay_layout(task: TaskSpec, solver_files: dict) -> dict:
    """Describe the exact worker staging and artifact transfer for an offline review."""
    grader = task.grader
    if not isinstance(grader, VerifyitGrader) or not isinstance(grader.placement, GraderMachine):
        raise ValueError("A workspace review needs a fresh grader placement")
    placement = grader.placement
    spec = verifyit_spec(grader)
    environment = task.environment_requirements
    if not isinstance(spec, WorkspaceStateSpec) or not environment.working_directory:
        raise ValueError("A workspace review needs an explicit worker directory")
    if (
        environment.environment_variables
        or placement.environment.environment_variables
        or any(command.env for command in placement.collect)
    ):
        raise ValueError("A workspace review cannot include environment variables")
    resources = (*task.resources.all, *task.resources.worker)
    staged = {}
    for resource in resources:
        name = scrub(resource.path)
        content = solver_files.get(name)
        if content is None or content == "[credential file omitted]":
            raise ValueError("A workspace review is missing a staged solver input")
        original = resource_bytes(resource)
        retained = b64decode(content["data"], validate=True) if isinstance(content, dict) else content.encode()
        if retained != original:
            raise ValueError("A workspace input was changed during packet rendering")
        staged[name] = {
            "mounted_at": str(PurePosixPath("/") / resource.path),
            "mode": resource.mode,
            "sha256": sha256(original).hexdigest(),
        }
    if not placement.artifacts:
        raise ValueError("A workspace review needs its artifact transfer")
    return {
        "worker_working_directory": environment.working_directory,
        "worker_image": environment.docker_image,
        "worker_setup": list(environment.setup_commands),
        "staged_inputs": staged,
        "grader_workspace": spec.workspace,
        "collect": [command.model_dump(mode="json", exclude={"env"}) for command in placement.collect],
        "artifacts": [artifact.model_dump(mode="json") for artifact in placement.artifacts],
    }


def additional_cohorts(
    additional: list[StoragePath], family_cohorts: dict[str, StoragePath], *, round_two: bool = False
):
    """Choose exact inputs where a reviewed slice is superseded by the full family."""
    if set(family_cohorts.values()) - set(additional):
        raise ValueError("An authoritative family cohort must be among the additional inputs")
    screened_families = WITHIN_FAMILY_FAMILIES if round_two else LEGACY_WITHIN_FAMILY
    covered = set()
    for prefix in additional:
        rows = [
            row for row in read(prefix / "accepted-index.json") if family_cohorts.get(row["family"], prefix) == prefix
        ]
        if any(row["family"] in screened_families for row in rows):
            seal = prefix / "within-family-receipt.json"
            if not seal.exists():
                raise ValueError("Selected candidates require a within-family overlap receipt")
            within = read(seal)
            rows = [
                row
                for row in rows
                if row["family"] not in screened_families
                or within["retained"].get(row["workpiece"]) == row["final_digest"]
            ]
        covered.update(row["family"] for row in rows)
        if rows:
            yield prefix, rows, "additional", len(rows)
    if family_cohorts.keys() - covered:
        raise ValueError("An authoritative family cohort has no selected tasks")


def selections(
    p1: StoragePath,
    additional: list[StoragePath],
    replacement_families: frozenset[str],
    family_cohorts: dict[str, StoragePath],
    *,
    round_two: bool = False,
):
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

    current = list(additional_cohorts(additional, family_cohorts, round_two=round_two))
    covered = {row["family"] for _, rows, _, _ in current for row in rows}
    if replacement_families - covered:
        raise ValueError("Missing verified replacement cohorts")
    selected.extend(current)
    return selected


def difficulty_replay_selections(selected, run: StoragePath):
    """Apply optional revisions after their own independent holdout screen completes."""
    prefix = run / "pre-release"
    sources = read(run / "reexport-receipt.json")["sources"]
    controls = {row["workpiece"]: row for row in read(prefix / "judge-screened-index.json")}
    originals = [row for _, rows, _, _ in selected for row in rows]
    original_paths = {row["workpiece"] for row in originals}
    _, _, verdicts, _, _ = checked_cohort(prefix)
    replays = [
        row
        for _, rows, _, _ in additional_cohorts([prefix], {}, round_two=True)
        for row in rows
        if sources[row["proposal"]]["workpiece"] in original_paths
        and controls.get(row["workpiece"]) == row
        and verdicts[row["workpiece"]]["verdict"] == "INDEPENDENT"
    ]
    reconciled = reconcile_replays(originals, replays, sources)
    replacements = {
        original["workpiece"]: row
        for original, row in zip(originals, reconciled, strict=True)
        if row["workpiece"] != original["workpiece"]
    }
    for source, rows, label, _ in selected:
        retained = [row for row in rows if row["workpiece"] not in replacements]
        if retained:
            yield source, retained, label, len(retained)
    if replacements:
        yield prefix, list(replacements.values()), "difficulty_replay", len(replacements)


def checked_checklist_alignment(piece: Workpiece, final_digest: str) -> dict:
    """Require an exact-version authoring review of every criterion in the visible task."""
    submission = piece.submission
    if submission is None or submission.digest != final_digest:
        raise ValueError("Checklist alignment requires the exact final submission")
    spec = judge_spec(submission.task.grader)
    evidence = piece.evidence_for(submission)
    quality = evidence.quality if evidence is not None else None
    if (
        spec is None
        or not spec.criteria
        or quality is None
        or quality.profile is not QualityProfile.RESEARCH_CHECKLIST
        or not any(
            check.check is QualityCheck.SEMANTIC_CUES and check.status is QualityStatus.PASS for check in quality.checks
        )
    ):
        raise ValueError("Research checklist is missing its passing prompt-alignment review")
    return {"submission_sha256": final_digest, "reviewed_criteria": len(spec.criteria), "status": "pass"}


def checked_template_coverage(rows: list[dict]) -> dict:
    """Measure capability and template shares on the actual packet survivors."""
    result = {}
    for family, limit in ROUND_TWO_TEMPLATE_SHARES.items():
        members = [row["capability_coverage"] for row in rows if row["family"] == family]
        if not members:
            continue
        categories = Counter(member["category"] for member in members)
        clusters = Counter(member["cluster"] for member in members)
        largest = max(clusters.values()) / len(members)
        if len(categories) < 2 or largest > limit:
            raise ValueError(f"{family} capability or template coverage is insufficient: {categories}, {largest:.3f}")
        result[family] = {
            "categories": categories,
            "largest_template_share": largest,
            "maximum_template_share": limit,
        }
    return result


def workspace_spread(rows: list[dict]) -> dict:
    """Summarize the worker images and assigned task types that survived into the packet."""
    result = {}
    for family in WORKSPACE_FAMILIES:
        members = [row for row in rows if row["family"] == family]
        if not members:
            continue
        images = Counter(row["worker_image"] for row in members)
        task_types = Counter(row["capability_coverage"]["category"] for row in members)
        result[family] = {
            "images": images,
            "task_types": task_types,
            "task_types_by_image": {
                image: Counter(
                    row["capability_coverage"]["category"] for row in members if row["worker_image"] == image
                )
                for image in images
            },
        }
    return result


def difficulty_observation(difficulty: Difficulty | None) -> dict:
    if difficulty is None:
        return {"missing": True}
    return {
        "counterpart_pass_rate": difficulty.counterpart_pass_rate,
        "trials": difficulty.measured_trials,
        "band": difficulty.band.name,
    }


def difficulty_yield(rows: list[dict], qualified: set[str], key: dict) -> dict:
    """Account for every candidate after the independent content and holdout screens."""
    if set(key) != {row["blinded_id"] for row in rows} or {entry["workpiece"] for entry in key.values()} != qualified:
        raise ValueError("The packet must include every independently qualified task regardless of band")
    results = {}
    for row in rows:
        report = results.setdefault(
            row["family"], {"before": Counter(), "shipped": Counter(), "hardened": 0, "rounds": 0, "reverted": 0}
        )
        hardening = row.get("hardening")
        after = row["difficulty"].get("band", "UNMEASURED")
        report["before"][hardening["before"]["band"] if hardening else after] += 1
        report["shipped"][after] += 1
        if hardening:
            report["hardened"] += 1
            report["rounds"] += hardening["rounds"]
            report["reverted"] += hardening["reverted"]
    return results


def render(args, difficulty_replay: StoragePath | None = None):
    rows = []
    packet_documents = PacketDocuments()
    key = {}
    dispositions = Counter()
    holdout_exclusions = Counter()
    review_exclusions = Counter()
    withheld_digests, withheld_proposals = (
        exact_review_dispositions(args.p1, args.review_dispositions) if args.version >= 5 else (set(), set())
    )
    if args.version >= 6:
        prior_digests, prior_proposals = exact_review_dispositions(args.p1, args.round_three_dispositions, 5)
        withheld_digests.update(prior_digests)
        withheld_proposals.update(prior_proposals)
    used_workpieces = set()
    qualified_workpieces = set()
    full_evidence = args.version >= 4
    file_limit = None if full_evidence else FILE_LIMIT
    selected = selections(
        args.p1, args.additional, args.replacement_families, args.family_cohorts, round_two=args.version >= 5
    )
    if difficulty_replay is not None:
        selected = list(difficulty_replay_selections(selected, difficulty_replay))
    for prefix, entries, cohort, count in selected:
        if len(entries) != count:
            raise ValueError(f"Unexpected selected count for {cohort}")
        seeds, flags, verdicts, l2, hashes = checked_cohort(prefix)
        templates = (
            read(prefix / "within-family-receipt.json")["members"]
            if args.version >= 5 and any(row["family"] in ROUND_TWO_TEMPLATE_SHARES for row in entries)
            else {}
        )
        for entry in entries:
            path = entry["workpiece"]
            if path in used_workpieces:
                raise ValueError("Duplicate workpiece in selected versions")
            used_workpieces.add(path)
            family = entry["family"]
            if entry["final_digest"] in withheld_digests or entry["proposal"] in withheld_proposals:
                review_exclusions[family] += 1
                continue
            holdout_verdict = verdicts[path]["verdict"]
            if full_evidence and holdout_verdict != "INDEPENDENT":
                holdout_exclusions[family] += 1
                continue
            qualified_workpieces.add(path)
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
            if args.version >= 5 and family in ROUND_TWO_TEMPLATE_SHARES:
                member = templates[path]
                row["capability_coverage"] = {"category": member["capability"], "cluster": member["cluster"]}
            if args.version >= 5 and family in WORKSPACE_FAMILIES:
                row["worker_image"] = piece.submission.task.environment_requirements.docker_image or "unrecorded"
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
            if args.version >= 5 and family == "frontierscience-research":
                row["checklist_alignment"] = checked_checklist_alignment(piece, entry["final_digest"])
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
            judge_connection = None
            task: TaskSpec = piece.submission.task
            if args.version >= 6 and family == "mrcr":
                evidence = piece.evidence_for(piece.submission)
                if evidence is None or evidence.quality is None:
                    raise ValueError(f"MRCR needs exact submission replay evidence for {blinded_id}")
                replay = {observation.probe: observation for observation in evidence.quality.replay}
                rewards = (1.0, 0.0, 0.0)
                measured = []
                for name, reward in zip(RECALL_PROBES, rewards, strict=True):
                    observation = replay.get(name)
                    if observation is None or observation.status is not QualityStatus.PASS or observation.reward != reward:
                        raise ValueError(f"MRCR control did not score {reward}: {blinded_id}/{name}")
                    measured.append({"probe": name, "reward": reward})
                row["recall_controls"] = measured
            if args.version >= 6 and closed_form_spec(task) is not None:
                difficulty = piece.difficulty
                if difficulty is not None and difficulty.counterpart_pass_rate == 0:
                    if args.reference_receipts is None:
                        raise ValueError("The packet requires independent zero-pass reference receipts")
                    digest = entry["final_digest"]
                    reference_receipt = read(args.reference_receipts / entry["author_role"] / f"{digest}.json")
                    if isinstance(verifyit_spec(task.grader), JudgeSpec) and (
                        reference_receipt.get("judge_connection") != packet_judge_pin()
                    ):
                        raise ValueError("A zero-pass judge reference lacks the packet's verifier pin")
                    verification = checked_reference_receipt(
                        reference_receipt, digest, difficulty.measured_trials
                    )
                    verification["counterpart_answers"] = [scrub(answer) for answer in verification["counterpart_answers"]]
                    verification["independent_answer"] = scrub(verification["independent_answer"])
                    row["reference_verification"] = verification
            if args.version >= 6 and family == "simpleqa-verified":
                seed_resource = entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json"
                row["source_uniqueness"] = uniqueness_receipt(read(StoragePath(seed_resource)))
            if args.version >= 6 and family == "pdbthink":
                seed_resource = entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json"
                row["structure_replay"] = checked_structure_evidence(task, read(StoragePath(seed_resource)))
            if args.version >= 6 and family in LONG_CONTEXT_FAMILIES:
                solver_context = "\n".join(value for _, value in visible_text(task))
                source, domain = "", ""
                if family != "mrcr":
                    seed_path = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json")
                    source_record = read(seed_path)
                    fingerprint = document_fingerprint(source_record["document"])
                    if source_record["document_sha256"] != fingerprint.digest or not shares_document(
                        fingerprint, document_fingerprint(solver_context)
                    ):
                        raise ValueError(f"Packet context does not match the licensed document for {blinded_id}")
                    source = source_record["ref"]
                    domain = source_record["document_domain"]
                    if notice := source_record.get("document_license_text"):
                        row["source_license_notice"] = notice
                row["document_provenance"] = packet_documents.add(family, blinded_id, source, solver_context, domain)
            if args.version >= 4 and isinstance(task.grader, VerifyitGrader) and task.grader.mode == Mode.JUDGE:
                if args.judge_receipts is None:
                    raise ValueError("The packet requires measured JudgeSpec receipts")
                digest = entry["final_digest"]
                expected_probes = judge_review_probes(task, reference.reply, quality_profile(family))
                role = entry["author_role"]
                judge_probes = checked_judge_probes(
                    read(args.judge_receipts / role / f"{digest}.json"),
                    digest,
                    role,
                    expected_probes,
                    require_pin=args.version >= 6,
                )
                if args.version >= 6:
                    judge_connection = packet_judge_pin()
            closed_form_probes = (
                packet_closed_form_controls(task, row["grader_summary"], canonical_reply(task) or reference.reply)
                if args.version >= 5 and task.grader.mode in {Mode.MATH, Mode.NUMERIC, Mode.MCQ}
                else None
            )
            workspace_probes = None
            if args.version >= 5 and task.grader.mode == Mode.WORKSPACE_STATE:
                if args.workspace_receipts is None:
                    raise ValueError("The packet requires measured workspace oracle and no-op receipts")
                role, digest = entry["author_role"], entry["final_digest"]
                workspace_probes = checked_workspace_probes(
                    read(args.workspace_receipts / role / f"{digest}.json"), digest, role
                )
            row["control_receipt"] = bound_controls(
                entry["final_digest"], controls, judge_probes, closed_form_probes, workspace_probes, judge_connection
            )
            difficulty = piece.difficulty
            if not full_evidence and difficulty is None:
                difficulty = piece.evidence[-1].difficulty
            row["difficulty"] = difficulty_observation(difficulty)
            if args.version >= 5 and piece.pre_hardening_difficulty is not None:
                final_decision = piece.decisions[-1]
                row["hardening"] = {
                    "before": difficulty_observation(piece.pre_hardening_difficulty),
                    "rounds": piece.hardening_rounds,
                    "reverted": isinstance(final_decision, Accept) and final_decision.revert,
                }
            row["solver_files"] = {}
            resources = piece.submission.task.resources
            for resource in (*resources.all, *resources.worker):
                value, file_cut = clip(resource_contents(resource, include_binary=full_evidence), file_limit)
                row["solver_files"][scrub(resource.path)] = value
                cut |= file_cut
            if args.version >= 5 and row["grader_summary"]["checker"] == Mode.WORKSPACE_STATE:
                row["workspace_replay"] = workspace_replay_layout(task, row["solver_files"])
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
    verify_presentation(rows, require_judge_probes=args.version >= 4, require_judge_pin=args.version >= 6)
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
    yield_by_family = difficulty_yield(rows, qualified_workpieces, key)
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
            **({"review_exclusions_by_family": review_exclusions} if args.version >= 5 else {}),
            **({"capability_coverage": checked_template_coverage(rows)} if args.version >= 5 else {}),
            **({"workspace_spread_by_family": workspace_spread(rows)} if args.version >= 5 else {}),
            **({"difficulty_hardening_by_family": yield_by_family} if args.version >= 5 else {}),
            **({"document_source_domains": dict(packet_documents.domains)} if args.version >= 6 else {}),
            **(
                {"pdbthink_structure_query_types": dict(Counter(
                    row["structure_replay"]["query_type"] for row in rows if "structure_replay" in row
                ))}
                if args.version >= 6 else {}
            ),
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
    parser.add_argument("--reference-receipts", type=StoragePath)
    parser.add_argument("--workspace-receipts", type=StoragePath)
    parser.add_argument("--review-dispositions", type=StoragePath)
    parser.add_argument("--round-three-dispositions", type=StoragePath)
    parser.add_argument("--difficulty-replay", type=StoragePath, help="Apply the independently screened TARGET replay")
    parser.add_argument(
        "--family-cohort",
        action="append",
        nargs=2,
        default=[],
        metavar=("FAMILY", "COHORT"),
        help="Select this family only from the given additional screening cohort",
    )
    args = parser.parse_args()
    if args.version >= 5 and args.review_dispositions is None:
        parser.error("V5 and later require exact V4 reviewer dispositions")
    if args.version >= 6 and args.round_three_dispositions is None:
        parser.error("V6 and later require exact V5 reviewer dispositions")
    args.pins = read(args.pins)
    args.replacement_families = frozenset(args.replace_family)
    args.family_cohorts = {family: StoragePath(prefix) for family, prefix in args.family_cohort}
    if len(args.family_cohorts) != len(args.family_cohort):
        parser.error("An authoritative cohort may be selected once per family")
    target = args.p1 / "human-audit"
    bundle = target / f"review-bundle-v{args.version}.json"
    index = target / f"review-unblinding-key-v{args.version}.json"
    summary = target / f"review-bundle-v{args.version}-receipt.json"
    payload, key, receipt = render(args, args.difficulty_replay)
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
