# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve the reported status for a slot with a quarantined original source."""

import json
from collections.abc import Iterator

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
