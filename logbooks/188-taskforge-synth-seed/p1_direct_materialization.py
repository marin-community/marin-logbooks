# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage qualified native tasks and validate an isolated P1 canary."""

import argparse
import json
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256

from p1_arc_direct import verified_grid_task
from p1_decon import read, write
from p1_driver import AGENTIC, CHAT, validate_prebuilt_inputs
from p1_final_packet import AMBIGUOUS_ARC, FINAL_RUNTIME
from p1_grader_probes import PACKET_JUDGE_MODEL, packet_judge_pin
from p1_ifbench_direct import verified_instruction_task
from p1_pdbthink_verified import STRUCTURE_FILENAME, verified_task as verified_structure_task
from p1_review_refresh import checked_structure_evidence
from p1_reviewed_native import reviewed_native_tasks, solver_identity
from p1_round_five import REVIEWED_FACT_DROPS
from p1_round_seven import blind_admitted
from p1_resume_final_ifbench import FINAL_PACKET_SHA
from p1_screened_source_recovery import screened_manifest
from p1_screened_status import effective_slots
from p1_seeds import family_quality_inputs, qualified_seed_rows
from p1_simpleqa_direct import verified_fact_task
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.driver import CONTROLS_SUFFIX, TASK_SUFFIX, difficulty_receipt, input_key
from taskforge.model.controls import CONTROLS, Control
from taskforge.model.workpiece import WORKPIECE, Terminal
from taskforge.stages.quality_contract import IFBENCH_NAMESPACES

IFBENCH = "ifbench"
PDBTHINK = "pdbthink"
ARC = "arc-agi-2"
SIMPLEQA = "simpleqa-verified"
CANARY_SLOTS = 4
RETRYABLE = frozenset({Terminal.ABANDONED, Terminal.REJECTED})
SPECIALIZED = frozenset({IFBENCH, PDBTHINK, ARC, SIMPLEQA, "mrcr"})


@dataclass(frozen=True)
class DirectInput:
    key: str
    original_status: str
    proposal: str
    prior_status: str
    source_path: str
    source_sha256: str
    stratum: str
    task: TaskSpec
    controls: tuple[Control, ...]
    solver_image: str | None = None
    reviewed_digest: str | None = None


def available_instructions(pilot: StoragePath) -> list[tuple[dict, dict]]:
    """Read screened inputs whose current effective checkpoint is unaccepted."""
    plan = read(pilot / "protocol/screened-source-recovery.json")
    if plan["packet_sha256"] != FINAL_PACKET_SHA or plan["reviewed_runtime"] != FINAL_RUNTIME:
        raise ValueError("Screened source plan does not match V11")
    result = []
    for slot in plan["slots"]:
        if slot["family"] != IFBENCH:
            continue
        status = StoragePath(slot["replacement_status"])
        if not status.exists() or read(status)["terminal"] not in RETRYABLE:
            continue
        payload = StoragePath(slot["replacement_seed_evidence"]).read_bytes()
        if sha256(payload).hexdigest() != slot["replacement_seed_sha256"]:
            raise ValueError("The qualified IFBench input changed")
        result.append((slot, json.loads(payload)))
    return result


def instructions_canary(pilot: StoragePath) -> list[tuple[dict, dict]]:
    """Take one failed slot from each of the eight screened constraint namespaces."""
    selected = {}
    for slot, seed in available_instructions(pilot):
        selected.setdefault(seed["capability_category"], (slot, seed))
    if set(IFBENCH_NAMESPACES) - selected.keys():
        raise ValueError("The IFBench canary needs one available seed from each namespace")
    return [selected[name] for name in IFBENCH_NAMESPACES]


def instruction_inputs(
    pilot: StoragePath, *, canary: bool, exclude: set[str], used: set[str] | None = None
) -> list[DirectInput]:
    """Materialize one qualified slot in each of the eight instruction namespaces."""
    rows = []
    selected = instructions_canary(pilot) if canary else available_instructions(pilot)
    for slot, seed in selected:
        if slot["original_status"] in exclude or slot["replacement_proposal"] in (used or ()):
            continue
        proposal = slot["replacement_proposal"]
        task, controls = verified_instruction_task(input_key(proposal).name, seed)
        rows.append(
            DirectInput(
                slot["key"], slot["original_status"], proposal, slot["replacement_status"], slot["replacement_seed_evidence"],
                slot["replacement_seed_sha256"], seed["capability_category"], task, controls,
            )
        )
    return rows


def instruction_reserve_inputs(root: StoragePath, *, exclude: set[str], used: set[str]) -> list[DirectInput]:
    """Fill remaining screened slots with unused qualified seeds from the assigned namespace."""
    pilot = root / "p1/fresh-v11"
    audit = root / "p1/human-audit"
    packet = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(packet).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("Instruction reserve requires the exact V11 packet")
    manifest, primary = screened_manifest(
        root, IFBENCH, json.loads(packet), read(audit / "review-unblinding-key-v11.json"),
    )
    reserve = read(manifest)["reserve"]
    family_quality_inputs(IFBENCH, [*primary, *reserve])
    slots: dict[str, list[dict]] = {}
    for slot, seed in available_instructions(pilot):
        if slot["original_status"] not in exclude and slot["replacement_proposal"] in used:
            slots.setdefault(seed["capability_category"], []).append(slot)
    chosen = []
    for entry in reserve:
        proposal = entry["proposal"]
        if proposal in used:
            continue
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        namespace = seed["capability_category"]
        pending = slots.get(namespace)
        if not pending or seed["seed_qualification"] != entry["seed_qualification"]:
            continue
        original = pending.pop(0)
        task, controls = verified_instruction_task(input_key(proposal).name, seed)
        chosen.append(DirectInput(
            original["key"], original["original_status"], proposal, original["replacement_status"],
            str(evidence), sha256(payload).hexdigest(), namespace, task, controls,
        ))
    return chosen


def abandoned_slots(root: StoragePath, family: str, phase: str = "chat") -> Iterator[tuple[str, str]]:
    """Yield exact pilots slots that can be filled without replacing approved work."""
    manifest_pattern = root / f"p1/driver-inputs/{phase}/v11-fresh-{family}-*/sample.json"
    for manifest in sorted(manifest_pattern.glob(), key=str):
        base = root / "p1/fresh-v11" / phase / manifest.parent.name
        for item in read(manifest)["sample"]:
            key = str(input_key(item["proposal"]))
            status = base / key / "status.json"
            if status.exists() and read(status).get("terminal") in RETRYABLE:
                yield key, str(status)


def structure_inputs(
    root: StoragePath, *, canary: bool = True, exclude: set[str] | None = None,
    used: set[str] | None = None, include_primary: bool = False, refill_receipt: StoragePath | None = None,
) -> list[DirectInput]:
    """Choose checked reserve structures across all three PDBThink capabilities."""
    audit = root / "p1/human-audit"
    payload = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(payload).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("Structure canary requires the V11 packet")
    key = read(audit / "review-unblinding-key-v11.json")
    if refill_receipt is None:
        manifest, primary = screened_manifest(root, PDBTHINK, json.loads(payload), key)
        reserve = read(manifest)["reserve"]
    else:
        receipt = read(refill_receipt)
        manifest = StoragePath(receipt["sample"])
        manifest_bytes = manifest.read_bytes()
        if (
            receipt["packet_sha256"] != FINAL_PACKET_SHA
            or sha256(manifest_bytes).hexdigest() != receipt["sample_sha256"]
        ):
            raise ValueError("Structure refill qualification does not bind the approved packet and proposals")
        refill = json.loads(manifest_bytes)
        primary, reserve = refill["sample"], refill["reserve"]
        if any(
            row["seed_qualification"]["sha256"] != receipt["qualified_seed_manifest_sha256"]
            for row in (*primary, *reserve)
        ):
            raise ValueError("Structure refill contains a proposal outside its qualified seed manifest")
        include_primary = True
    proposal_rows = [*primary, *reserve]
    family_quality_inputs(PDBTHINK, proposal_rows)
    staged_digests = set()
    if include_primary:
        runs = root / "p1/fresh-v11/chat"
        previous = effective_slots(runs)
        for status in (runs / "v11-fresh-pdbthink-*/*/*/status.json").glob():
            replacement = previous.get(str(status))
            effective = StoragePath(replacement["replacement_status"]) if replacement else status
            if read(effective)["terminal"] != Terminal.ACCEPTED:
                continue
            path = StoragePath(replacement["replacement_workpiece"]) if replacement else status.parent / "workpiece.json"
            piece = WORKPIECE.validate_json(path.read_bytes())
            if piece.submission is None:
                raise ValueError("An accepted structure checkpoint lacks its submission")
            staged_digests.update(
                sha256(resource_bytes(resource)).hexdigest()
                for resource in piece.submission.task.resources.worker if resource.path.endswith(".cif")
            )
    slots = iter([(key, path) for key, path in abandoned_slots(root, PDBTHINK) if path not in (exclude or ())])
    categories = set()
    answers = Counter()
    possible = len(reserve)
    cap = 1 if canary or refill_receipt else max(2, possible // 6)
    selected = []
    for row in proposal_rows if include_primary else reserve:
        proposal = row["proposal"]
        if proposal in (used or ()):
            continue
        directory = StoragePath(proposal.removesuffix(".proposal.json") + ".resources") / "seed"
        source_path = directory / "evidence.json"
        data = source_path.read_bytes()
        source = json.loads(data)
        category = source["capability_category"]
        answer = source["reference_value"]
        if (canary and category in categories) or answers[answer] >= cap or answer == "1":
            continue
        cif = (directory / STRUCTURE_FILENAME).read_text()
        structure_digest = sha256(cif.encode()).hexdigest()
        if structure_digest in staged_digests:
            continue
        source["staged_files"] = {f"seed/{STRUCTURE_FILENAME}": cif}
        if (slot := next(slots, None)) is None:
            break
        key, prior = slot
        identity = f"refill-{sha256(data).hexdigest()[:24]}" if refill_receipt else input_key(proposal).name
        task, controls = verified_structure_task(identity, source)
        checked_structure_evidence(task, source, require_whole_chains=True, recompute=True)
        selected.append(
            DirectInput(key, prior, proposal, prior, str(source_path), sha256(data).hexdigest(), category,
                        task, controls, source["solver_image"])
        )
        categories.add(category)
        answers[answer] += 1
        staged_digests.add(structure_digest)
    if canary and len(selected) != 3:
        raise ValueError("The structural canary needs a distinct verified answer for every category")
    return selected


def grid_inputs(
    root: StoragePath, *, canary: bool, exclude: set[str], used: set[str] | None = None
) -> list[DirectInput]:
    """Use only unaccepted ARC slots with a matching, unambiguous certified witness."""
    audit = root / "p1/human-audit"
    payload = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(payload).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("Grid canary requires the V11 packet")
    _, qualified = screened_manifest(root, ARC, json.loads(payload), read(audit / "review-unblinding-key-v11.json"))
    family_quality_inputs(ARC, qualified)
    by_key = {str(input_key(row["proposal"])): row["proposal"] for row in qualified}
    withdrawn = read(audit / "review-unblinding-key-v10.json")[AMBIGUOUS_ARC]["proposal"]
    rows = []
    counts: Counter[str] = Counter()
    for key, status in abandoned_slots(root, ARC):
        proposal = by_key.get(key)
        if not proposal or proposal == withdrawn or status in exclude or proposal in (used or ()):
            continue
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        built = verified_grid_task(input_key(proposal).name, seed)
        if built is None:
            counts["no_unique_witness"] += 1
            continue
        task, controls = built
        rows.append(
            DirectInput(key, status, proposal, status, str(evidence), sha256(payload).hexdigest(),
                        seed["rule_class"], task, controls)
        )
        if canary and len(rows) == 4:
            break
    print("P1_DIRECT_ARC_ELIGIBILITY", len(rows), dict(counts), flush=True)
    return rows


def factual_inputs(root: StoragePath, *, canary: bool, exclude: set[str], used: set[str]) -> list[DirectInput]:
    """Pair abandoned slots with scoped facts from the independently screened reserve."""
    audit = root / "p1/human-audit"
    payload = (audit / "review-bundle-v11.json").read_bytes()
    if sha256(payload).hexdigest() != FINAL_PACKET_SHA:
        raise ValueError("Factual canary requires the V11 packet")
    manifests = read(audit / "review-unblinding-key-v11.json")
    manifest, primary = screened_manifest(root, SIMPLEQA, json.loads(payload), manifests)
    reserve = read(manifest)["reserve"]
    family_quality_inputs(SIMPLEQA, [*primary, *reserve])
    source_manifest = StoragePath(primary[0]["seed_qualification"]["manifest"])
    sources = {row["seed_id"]: row for row in qualified_seed_rows(source_manifest, SIMPLEQA)}
    old_review = read(audit / "review-unblinding-key-v7.json")
    withdrawn = {old_review[identifier]["proposal"] for identifier in REVIEWED_FACT_DROPS if identifier in old_review}
    slots = ((key, path) for key, path in abandoned_slots(root, SIMPLEQA) if path not in exclude)
    selected = []
    for row in reserve:
        proposal = row["proposal"]
        if proposal in withdrawn or proposal in used:
            continue
        evidence = StoragePath(proposal.removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        payload = evidence.read_bytes()
        seed = json.loads(payload)
        source = sources[seed["seed_id"]]
        if source["seed_qualification"] != seed["seed_qualification"]:
            raise ValueError("The screened fact differs from the pinned source manifest")
        seed.update(answer=source["answer"], reference_urls=source.get("reference_urls", ()))
        if not (built := verified_fact_task(input_key(proposal).name, seed)):
            continue
        if (slot := next(slots, None)) is None:
            break
        key, prior = slot
        task, controls = built
        selected.append(
            DirectInput(key, prior, proposal, prior, str(evidence), sha256(payload).hexdigest(),
                        seed["world_relation"], task, controls)
        )
        if canary and len(selected) == 4:
            break
    return selected


def reviewed_inputs(
    root: StoragePath, family: str, phase: str, *, canary: bool, exclude: set[str], used: set[str]
) -> list[DirectInput]:
    """Select seed-bound V11 sources without repeating any accepted solver input."""
    runs = root / "p1/fresh-v11" / phase
    previous = effective_slots(runs)
    identities = set()
    recipe_uris = set(used)
    for status in (runs / f"v11-fresh-{family}-*/*/*/status.json").glob():
        replacement = previous.get(str(status))
        path = StoragePath(replacement["replacement_workpiece"]) if replacement else status.parent / "workpiece.json"
        if not path.exists():
            continue
        piece = WORKPIECE.validate_json(path.read_bytes())
        if piece.terminal is Terminal.ACCEPTED and piece.submission:
            identities.add(solver_identity(piece.submission.task))
            if replacement:
                recipe_uris.add(replacement["replacement_proposal"])
    slots = ((key, path) for key, path in abandoned_slots(root, family, phase) if path not in exclude and path not in previous)
    selected = []
    for checked in reviewed_native_tasks(root, family):
        fingerprint = solver_identity(checked.task)
        if checked.proposal in recipe_uris or fingerprint in identities:
            continue
        slot = next(slots, None)
        if slot is None:
            break
        key, prior = slot
        selected.append(
            DirectInput(key, prior, checked.proposal, prior, str(checked.evidence), checked.evidence_sha256,
                        checked.task.grader.mode, checked.task, checked.controls,
                        checked.task.environment_requirements.docker_image, checked.reviewed_digest)
        )
        identities.add(fingerprint)
        if canary and len(selected) == 2:
            break
    return selected


def require_same_task(final: TaskSpec, original: TaskSpec) -> None:
    """Reject a materialized acceptance if its visible prompt or grader was rewritten."""
    fields = ("context", "grader", "answer_format", "resources", "environment_requirements")
    if any(getattr(final, field) != getattr(original, field) for field in fields):
        raise ValueError("A direct acceptance changed its source-bound task")


def stage_native_input(directory: StoragePath, task: TaskSpec, controls: tuple[Control, ...]) -> StoragePath:
    """Stage paired task and control files beside each other for driver recovery."""
    path = directory / f"{task.id}{TASK_SUFFIX}"
    controls_path = path.parent / f"{path.name.removesuffix(TASK_SUFFIX)}{CONTROLS_SUFFIX}"
    payload = task.model_dump_json()
    control_payload = CONTROLS.dump_json(controls)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Direct task differs from its checkpointed input")
    if controls_path.exists() and controls_path.read_bytes() != control_payload:
        raise ValueError("Direct controls differ from the checkpointed input")
    path.write_text(payload)
    controls_path.write_bytes(control_payload)
    return path


def run_materialization(
    root: StoragePath,
    output: StoragePath,
    runtime: str,
    family: str,
    *,
    canary_receipt: StoragePath | None = None,
    spare_slots: int = CANARY_SLOTS,
    teacher_routes: tuple[str, str] | None = None,
    daytona_api_key_env: str | None = None,
    canary_runtime: str | None = None,
    teacher_tasks: tuple[str, str] | None = None,
    excluded_slots: frozenset[str] = frozenset(),
    attempted_proposals: frozenset[str] = frozenset(),
    include_primary_structures: bool = False,
    include_instruction_reserves: bool = False,
    structure_refill_receipt: StoragePath | None = None,
    preserve_driver_index: bool = False,
    resume_held: bool = False,
    refill_inputs: tuple[DirectInput, ...] = (),
) -> None:
    """Run normal P1 controls and measure yield without touching production checkpoints."""
    start = time.monotonic()
    canary = canary_receipt is None
    phase = "agentic" if family in AGENTIC else "chat"
    pilot = root / "p1/fresh-v11"
    wave = f"v11-direct-{family}-{'canary' if canary else 'scale'}"
    retained = []
    attempted = []
    if canary_receipt:
        measured = read(canary_receipt)
        if (
            measured["family"] != family or measured["runtime"] != (canary_runtime or runtime)
            or measured["packet_sha256"] != FINAL_PACKET_SHA or not measured["accepted"]
        ):
            raise ValueError("Scale requires an accepted canary on identical pins")
        attempted = measured["items"]
        if measured["runtime"] == runtime:
            retained = [row for row in attempted if row["digest"]]
    # A qualified refill can pair a different proposal with a slot the canary failed.
    retry_failed = structure_refill_receipt is not None or (
        family in {IFBENCH, "arc-agi-2", "livecodebench", "longbench-v2"} and bool(refill_inputs)
    )
    exclude = set(excluded_slots) | {
        row["original_status"] for row in attempted if row["digest"] or not retry_failed
    }
    used = set(attempted_proposals) | {row["proposal"] for row in attempted}
    match family:
        case "ifbench" | "simpleqa-verified" | "genomeqa" | "arc-agi-2" | "livecodebench" | "longbench-v2" if refill_inputs:
            selection = [
                item for item in refill_inputs
                if item.original_status not in exclude and item.proposal not in used
            ]
        case "ifbench":
            selection = (
                instruction_reserve_inputs(root, exclude=exclude, used=used)
                if include_instruction_reserves
                else instruction_inputs(pilot, canary=canary, exclude=exclude, used=used)
            )
        case "pdbthink":
            selection = structure_inputs(
                root, canary=canary, exclude=exclude, used=used, include_primary=include_primary_structures,
                refill_receipt=structure_refill_receipt,
            )
        case "arc-agi-2":
            selection = grid_inputs(root, canary=canary, exclude=exclude, used=used)
        case "simpleqa-verified":
            selection = factual_inputs(root, canary=canary, exclude=exclude, used=used)
        case _:
            if family in SPECIALIZED or family not in (*AGENTIC, *CHAT):
                raise ValueError("Unsupported direct materialization family")
            selection = reviewed_inputs(root, family, phase, canary=canary, exclude=exclude, used=used)
    if not selection:
        raise ValueError("There are no additional qualified unaccepted slots in this family")
    inputs = []
    cohorts = {}
    for index, item in enumerate(selection):
        role = ("deepseek", "mistral")[index % 2]
        cohorts.setdefault((role, item.solver_image), len(cohorts) + 1)
        path = stage_native_input(output / "inputs" / family, item.task, item.controls)
        inputs.append({"proposal": item.proposal, "input": str(path), "author_role": role, "solver_image": item.solver_image})
    print("P1_DIRECT_START", family, "canary" if canary else "scale", len(inputs), flush=True)
    limit = (16 if phase == "agentic" else 24) if teacher_routes else (2 if phase == "agentic" else CANARY_SLOTS)
    if not 1 <= spare_slots <= limit:
        raise ValueError(f"Requested workpiece permits must be in 1..{limit}")
    slots = min(spare_slots, len(selection))
    accepted, outcomes = validate_prebuilt_inputs(
        root, output, wave, family, inputs, chat_concurrency=slots, shared_phase_slots=slots, phase=phase,
        shared_teacher_routes=teacher_routes,
        daytona_api_key_env=daytona_api_key_env,
        shared_teacher_tasks=teacher_tasks,
        preserve_driver_index=preserve_driver_index,
        resume_held=resume_held,
    )
    submissions = {entry["proposal"]: (entry, task) for entry, task in accepted}
    bands: Counter[str] = Counter()
    evidence = []
    for row, item in zip(inputs, selection, strict=True):
        role = row["author_role"]
        cohort = cohorts[role, item.solver_image]
        path = output / f"{wave}-{family}-{role}-{cohort:02d}" / str(input_key(row["input"])) / "workpiece.json"
        piece = WORKPIECE.validate_json(path.read_bytes())
        verified = submissions.get(item.proposal)
        difficulty = difficulty_receipt(piece.difficulty)
        digest = None
        if verified:
            entry, final = verified
            require_same_task(final, item.task)
            if difficulty is None:
                raise ValueError("Every accepted direct task needs measured counterpart trials")
            bands[difficulty["band"]] += 1
            digest = entry["final_digest"]
        evidence.append(
            {
                "key": item.key,
                "original_status": item.original_status,
                "stratum": item.stratum,
                "prior_status": item.prior_status,
                "seed_evidence": item.source_path,
                "seed_sha256": item.source_sha256,
                "reviewed_digest": item.reviewed_digest,
                "proposal": item.proposal,
                "input": row["input"],
                "workpiece": str(path),
                "status": str(path.parent / "status.json"),
                "terminal": str(piece.terminal),
                "difficulty": difficulty,
                "digest": digest,
            }
        )
    summary = {
        "family": family, "packet_sha256": FINAL_PACKET_SHA, "runtime": runtime,
        "attempted": len(selection), "accepted": len(submissions), "outcomes": dict(outcomes),
        "bands": dict(bands), "seconds": round(time.monotonic() - start, 2),
        "mode": "canary" if canary else "scale", "canary_accepts_reused": len(retained),
        "canary_runtime": measured["runtime"] if canary_receipt else runtime,
        "sandbox_provider": "daytona_rl_declarative" if daytona_api_key_env else "iris",
        "teacher_routes": list(teacher_routes or ()), "workpiece_permits": slots,
    }
    write(output / "receipt.json", {**summary, "items": evidence, "retained_canary": retained})
    print("P1_DIRECT_RESULT", json.dumps(summary, sort_keys=True), flush=True)


def publish_acceptances(pilot: StoragePath, receipt_path: StoragePath, runtime: str) -> int:
    """Bind validated direct outputs to terminal unaccepted slots in the published P1 roster."""
    receipt = read(receipt_path)
    if receipt["packet_sha256"] != FINAL_PACKET_SHA or receipt["runtime"] != runtime:
        raise ValueError("Cannot publish a direct acceptance on different runtime or packet pins")
    family = receipt["family"]
    if family not in (*AGENTIC, *CHAT):
        raise ValueError("Unknown direct materialization family")
    phase = "agentic" if family in AGENTIC else "chat"
    runs = pilot / phase
    destination = pilot / f"protocol/direct-materialization/accepted-{phase}-{family}.json"
    accepted = [row for row in (*receipt.get("retained_canary", ()), *receipt["items"]) if row["digest"]]
    if not accepted:
        return 0
    if len({item["original_status"] for item in accepted}) != len(accepted):
        raise ValueError("Several direct tasks target the same pilot slot")

    previous = effective_slots(runs)
    target = conditional_object(str(destination))
    baseline = target.read()
    published = json.loads(baseline.data) if baseline is not None else {"slots": []}
    indexed = {
        row["original_status"]: {"runtime": published["runtime"], "receipt": published["receipt"], **row}
        for row in published["slots"]
    }
    for row in accepted:
        original = row["original_status"]
        if not original.startswith(str(runs) + f"/v11-fresh-{family}-"):
            raise ValueError("Direct result is outside its scheduled P1 cohort")
        if original in indexed:
            if indexed[original]["final_digest"] != row["digest"]:
                raise ValueError("Attempt to replace an accepted direct result")
            continue
        prior = previous.get(original, {}).get("replacement_status", original)
        if prior != row["prior_status"] or read(StoragePath(prior))["terminal"] not in RETRYABLE:
            raise ValueError("The pilot slot is no longer an eligible unaccepted checkpoint")
        if sha256(StoragePath(row["seed_evidence"]).read_bytes()).hexdigest() != row["seed_sha256"]:
            raise ValueError("Direct acceptance seed changed before publication")
        path = StoragePath(row["workpiece"])
        piece = WORKPIECE.validate_json(path.read_bytes())
        status = read(path.parent / "status.json")
        task = TaskSpec.model_validate_json(StoragePath(row["input"]).read_bytes())
        if (
            piece.terminal is not Terminal.ACCEPTED or piece.submission is None
            or piece.submission.digest != row["digest"]
            or status["terminal"] != Terminal.ACCEPTED
            or difficulty_receipt(piece.difficulty) != row["difficulty"]
        ):
            raise ValueError("Direct acceptance does not match its recorded validity evidence")
        require_same_task(piece.submission.task, task)
        if family == "longbench-v2":
            control = read(StoragePath(row["no_document_control"]))
            if (
                control["submission_sha256"] != row["digest"]
                or control["provider"] != "Together"
                or control["model"] != PACKET_JUDGE_MODEL
                or not blind_admitted(control)
            ):
                raise ValueError("LongBench publication needs five valid document-free solves for the exact digest")
        if family == SIMPLEQA and row["difficulty"]["counterpart_pass_rate"] == 0:
            proof = pilot / "direct-materialization" / family / "reference-evidence" / f"{row['digest']}.json"
            if not proof.exists():
                continue
            check = read(proof)
            if check["submission_sha256"] != row["digest"] or check["judge"] != packet_judge_pin():
                raise ValueError("The independent fact check has different pins")
            if check["verdict"] != "SUPPORTED":
                continue
        verification = {
            "terminal": Terminal.ACCEPTED.value,
            "difficulty": row["difficulty"],
            "final_digest": row["digest"],
            "source_finding": None,
        }
        checked = pilot / "direct-materialization" / family / "checked" / str(piece.submission.digest) / "status.json"
        write(checked, verification)
        indexed[original] = {
            "original_status": original,
            "previous_effective_status": prior,
            "replacement_status": str(checked),
            "replacement_workpiece": str(path),
            "replacement_event_log": str(path.parent / "events.jsonl"),
            "replacement_proposal": row["proposal"],
            "replacement_seed_evidence": row["seed_evidence"],
            "replacement_seed_sha256": row["seed_sha256"],
            "final_digest": row["digest"],
            "family": family,
            "runtime": runtime,
            "receipt": str(receipt_path),
        }
    registry = {
        "packet_sha256": FINAL_PACKET_SHA,
        "runtime": runtime,
        "receipt": str(receipt_path),
        "slots": list(indexed.values()),
    }
    target.write(
        json.dumps(registry, sort_keys=True).encode(),
        expected_version=baseline.version if baseline is not None else None,
    )
    return len(indexed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--spare-slots", type=int, choices=range(1, CANARY_SLOTS + 1), default=CANARY_SLOTS)
    parser.add_argument("--family", choices=(*AGENTIC, *CHAT), default=IFBENCH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--canary-receipt", type=StoragePath, help="Scale after reporting this exact canary")
    mode.add_argument("--publish-receipt", type=StoragePath, help="Attach the measured accepted tasks to the pilot roster")
    args = parser.parse_args()
    if not str(args.output).startswith(str(args.root / "p1/fresh-v11/direct-materialization") + "/"):
        parser.error("The direct canary must write to its isolated pilot prefix")
    if args.publish_receipt:
        count = publish_acceptances(args.root / "p1/fresh-v11", args.publish_receipt, args.runtime)
        print("P1_DIRECT_PUBLISHED", count, flush=True)
    else:
        run_materialization(args.root, args.output, args.runtime, args.family, canary_receipt=args.canary_receipt, spare_slots=args.spare_slots)


if __name__ == "__main__":
    main()
