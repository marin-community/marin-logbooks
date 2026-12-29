# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Soft seed steering for Taskforge proposals with measured counterpart feedback."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from random import Random

from rigging.filesystem.storage_path import StoragePath
from taskforge.model.workpiece import WORKPIECE, Terminal

BAND_WEIGHTS = {"TOO_EASY": 0.5, "IN_BAND": 2.0, "TOO_HARD": 0.8}

HARDER_BRIEFS = {
    "ifbench": (
        "Compose interacting registered instructions, including the assigned namespace. Make a correct response "
        "depend on applying one instruction to material selected or transformed by another. Give an unambiguous "
        "resolution for boundary cases and use targeted negative controls for each interaction."
    ),
    "pdbthink": (
        "Require reasoning across several residues or multiple logical steps in the assigned structural capability. "
        "Use a path constraint, an interface comparison or a change between matched conformers. Avoid single-distance "
        "substitution. Keep every input coordinate and the precise contact rule available to the solver."
    ),
    "tb2": (
        "Use two or more dependent offline workspace operations in the assigned task type. Include realistic input "
        "edge cases that affect the final artifact. Check the composed result from a fresh workspace. Preserve the "
        "pinned image, available tools and explicit file paths."
    ),
    "genomeqa": (
        "Compose two or more fixed-reference annotation operations, such as converting coordinates then comparing "
        "overlap across strands or isoforms. Make close alternatives reflect distinct plausible calculation errors. "
        "Keep the task within benign analysis of supplied reference annotations."
    ),
    "frontierscience-olympiad": (
        "Require deriving a governing relation and combining it with a distinct constraint or limiting case. "
        "Supply necessary constants and measurement conventions. Verify the unique scalar independently."
    ),
    "imo-answerbench": "Compose independent deductions or use a nontrivial invariant before evaluating the final form.",
    "gpqa-diamond": "Require a prediction from two interacting principles and rule out realistic alternatives.",
    "supergpqa-2500": "Require applying a disciplinary principle to a second constraint with realistic alternatives.",
    "livecodebench": "Combine meaningful algorithmic constraints and test cases where simpler approaches fail.",
}


@dataclass
class DifficultyFeedback:
    bands: Counter[str] = field(default_factory=Counter)
    seed_bands: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    cell_bands: dict[tuple[str, str], Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    counterpart_passes: int = 0
    counterpart_trials: int = 0


def seed_evidence(proposal: str) -> dict:
    seed = StoragePath(proposal.removesuffix(".proposal.json") + ".resources") / "seed"
    evidence_path = seed / "evidence.json"
    if not evidence_path.exists():
        return {}
    evidence = json.loads(evidence_path.read_bytes())
    if (environment := seed / "env.json").exists():
        knobs = json.loads(environment.read_bytes()).get("knobs", {})
        if knobs:
            evidence["difficulty_cell"] = json.dumps(knobs, sort_keys=True)
    return evidence


def seed_cell(seed: dict, row: dict) -> tuple[str, str]:
    category = seed.get("category", "")
    stratum = row.get("capability_category") or seed.get("capability_category") or category
    cell = seed.get("difficulty_cell") or seed.get("template_key") or seed.get("source_tier") or category
    return stratum, cell


def difficulty_feedback(indices: list[StoragePath]) -> dict[str, DifficultyFeedback]:
    """Read each accepted digest once and associate its measured band with the screened seed and cell."""
    feedback = defaultdict(DifficultyFeedback)
    seen = set()
    for index in indices:
        for entry in json.loads(index.read_bytes()):
            identity = entry["workpiece"], entry["final_digest"]
            if identity in seen:
                continue
            seen.add(identity)
            piece = WORKPIECE.validate_json(StoragePath(entry["workpiece"]).read_bytes())
            if piece.terminal is not Terminal.ACCEPTED or piece.submission is None or piece.submission.digest != identity[1]:
                raise ValueError("Difficulty feedback requires an exact accepted submission")
            if piece.difficulty is None:
                continue
            result = feedback[entry["family"]]
            band = piece.difficulty.band.name
            result.bands[band] += 1
            trials = piece.difficulty.measured_trials
            result.counterpart_trials += trials
            result.counterpart_passes += round(piece.difficulty.counterpart_pass_rate * trials)
            seed = seed_evidence(entry["proposal"])
            if seed_id := seed.get("seed_id"):
                result.seed_bands[seed_id][band] += 1
                result.cell_bands[seed_cell(seed, entry)][band] += 1
    return dict(feedback)


def weight(bands: Counter[str]) -> float:
    # The prior leaves unmeasured and sparsely measured cells eligible.
    return (1 + sum(count * BAND_WEIGHTS[band] for band, count in bands.items())) / (1 + bands.total())


def target_rows(
    family: str, primary: list[dict], admitted: list[dict], feedback: DifficultyFeedback
) -> list[dict]:
    """Rank within the existing capability and source strata using positive sampling weights."""
    rng = Random(f"188:target:{family}")
    groups = defaultdict(list)
    cells = {}
    for row in admitted:
        proposal = row["proposal"]
        seed = seed_evidence(proposal)
        cell = seed_cell(seed, row)
        cells[proposal] = cell[0]
        seed_weight = weight(feedback.seed_bands.get(row["seed_id"], Counter()))
        cell_weight = weight(feedback.cell_bands.get(cell, Counter()))
        groups[cell[0]].append((rng.expovariate(seed_weight * cell_weight), row))
    for group in groups.values():
        group.sort(reverse=True, key=lambda item: item[0])
    return [groups[cells[row["proposal"]]].pop()[1] for row in primary]


def author_difficulty_brief(family: str, feedback: DifficultyFeedback | None = None) -> str:
    brief = (
        "Aim for a well-prepared counterpart solver to solve this about half the time. Increase meaningful "
        "reasoning or workflow composition while preserving a clear request, complete inputs and reliable grading."
    )
    if feedback and feedback.counterpart_trials:
        pass_rate = feedback.counterpart_passes / feedback.counterpart_trials
        brief += (
            f" In the measured cohort, the counterpart solved {feedback.counterpart_passes} of "
            f"{feedback.counterpart_trials} trials ({pass_rate:.0%})."
        )
    return " ".join(item for item in (brief, HARDER_BRIEFS.get(family, "")) if item)


def reconcile_replays(originals: list[dict], replays: list[dict], sources: dict) -> list[dict]:
    """Use accepted revisions from the replay while keeping every original without one."""
    original_by_path = {row["workpiece"]: row for row in originals}
    if len(original_by_path) != len(originals):
        raise ValueError("The original difficulty cohort has duplicate workpieces")
    replacements = {}
    for replay in replays:
        source = sources[replay["proposal"]]
        path = source["workpiece"]
        original = original_by_path[path]
        if (
            path in replacements
            or source["final_digest"] != original["final_digest"]
            or (replay["family"], replay["author_role"]) != (original["family"], original["author_role"])
        ):
            raise ValueError("A difficulty replay does not match its original accepted slot")
        replacements[path] = {
            **original,
            "workpiece": replay["workpiece"],
            "final_digest": replay["final_digest"],
            "original_workpiece": original.get("original_workpiece") or path,
        }
    return [replacements.get(row["workpiece"], row) for row in originals]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile difficulty replays with an exact accepted index.")
    parser.add_argument("original", type=StoragePath)
    parser.add_argument("run", type=StoragePath)
    parser.add_argument("destination", type=StoragePath)
    args = parser.parse_args()
    originals = json.loads(args.original.read_bytes())
    replays = json.loads((args.run / "pre-release/accepted-index.json").read_bytes())
    sources = json.loads((args.run / "reexport-receipt.json").read_bytes())["sources"]
    merged = reconcile_replays(originals, replays, sources)
    if args.destination.exists() and json.loads(args.destination.read_bytes()) != merged:
        raise ValueError("The reconciled difficulty index is immutable")
    args.destination.write_text(json.dumps(merged, sort_keys=True))
    print("P1_TARGET_RECONCILED", len(originals), len(sources), len(replays), flush=True)


if __name__ == "__main__":
    main()
