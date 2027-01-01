# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve the reported status for a slot with a quarantined original source."""

import json
from collections.abc import Iterator, Sequence
from pathlib import PurePosixPath

from rigging.filesystem.storage_path import StoragePath


def screened_slots(runs: StoragePath) -> dict[str, dict]:
    """Load the affected original slots and their checked replacement receipts."""
    protocol = runs.parent / "protocol"
    quarantine = protocol / "screened-source-quarantine.json"
    if runs.name != "chat" or not quarantine.exists():
        return {}
    affected = {row["original_status"]: {} for row in json.loads(quarantine.read_text())["slots"]}
    plan = protocol / "screened-source-recovery.json"
    if plan.exists():
        for row in json.loads(plan.read_text())["slots"]:
            original = row["original_status"]
            if original not in affected or affected[original]:
                raise ValueError("Replacement must match one quarantined original slot")
            affected[original] = row
    return affected


def effective_slots(runs: StoragePath) -> dict[str, dict]:
    """Resolve source repairs and checked direct acceptances onto the original roster."""
    replacements = screened_slots(runs)
    if runs.name not in {"agentic", "chat"}:
        return replacements
    protocol = runs.parent / "protocol"
    direct = protocol / f"direct-materialization/accepted-{runs.name}-*.json"
    reauthored = protocol / f"slot-retries/accepted-{runs.name}-*.json"
    manifests = (*sorted(direct.glob(), key=str), *sorted(reauthored.glob(), key=str))
    for manifest in manifests:
        for row in json.loads(manifest.read_text())["slots"]:
            original = row["original_status"]
            previous = replacements.get(original, {})
            expected_previous = previous.get("replacement_status", original)
            if (
                not original.startswith(str(runs) + "/")
                or row["previous_effective_status"] != expected_previous
                or not row.get("final_digest")
            ):
                raise ValueError("A recovery publication must replace one unaccepted pilot checkpoint")
            replacements[original] = row
    return replacements


def slot_status_paths(
    runs: StoragePath, replacements: dict[str, dict]
) -> Iterator[tuple[str, StoragePath]]:
    """Yield original slot keys and effective status paths."""
    for path in (runs / "*/*/*/status.json").glob():
        if str(path) not in replacements:
            yield str(path), path
    for key, row in replacements.items():
        if row:
            yield key, StoragePath(row["replacement_status"])


def screened_cohort_runs(
    cohort: StoragePath, keys: Sequence[PurePosixPath], replacements: dict[str, dict]
) -> tuple[StoragePath, ...] | None:
    """Find the actual run directories for a quarantined cohort, when staged."""
    paths = [str(cohort / str(key) / "status.json") for key in keys]
    slots = [replacements[path] for path in paths if path in replacements]
    if not slots:
        return None
    if len(slots) != len(keys):
        raise ValueError("Screened replacement must cover the complete original cohort")
    if any(not row for row in slots):
        return ()
    unique = dict.fromkeys(str(StoragePath(row["replacement_workpiece"]).parent.parent.parent) for row in slots)
    return tuple(StoragePath(path) for path in unique)
