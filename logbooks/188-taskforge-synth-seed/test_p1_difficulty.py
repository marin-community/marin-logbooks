# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from pathlib import Path

import pytest
from p1_difficulty import DifficultyFeedback, author_difficulty_brief, reconcile_replays, target_rows
from rigging.filesystem.storage_path import StoragePath


def test_feedback_prioritizes_productive_cells_without_excluding_qualified_seeds(tmp_path: Path) -> None:
    groups = {}
    feedback = DifficultyFeedback()
    for capability in ("contact-graph", "chain-interface"):
        rows = []
        for cell, band in (("seen-easy", "TOO_EASY"), ("seen-in-band", "IN_BAND")):
            feedback.cell_bands[capability, cell] = Counter({band: 40})
            for index in range(50):
                seed_id = f"{capability}-{cell}-{index}"
                proposal = tmp_path / f"{seed_id}.proposal.json"
                evidence = StoragePath(str(tmp_path / f"{seed_id}.resources/seed/evidence.json"))
                evidence.parent.mkdirs()
                evidence.write_text(f'{{"category":"{capability}","template_key":"{cell}"}}')
                rows.append({"proposal": str(proposal), "seed_id": seed_id, "capability_category": capability})
        groups[capability] = rows
    primary = [row for rows in groups.values() for row in rows[:40]]
    admitted = [row for rows in groups.values() for row in rows]
    selected = target_rows("pdbthink", primary, admitted, feedback)
    assert [row["capability_category"] for row in selected] == [row["capability_category"] for row in primary]
    assert len({row["proposal"] for row in selected}) == len(primary)
    productive = sum("seen-in-band" in row["seed_id"] for row in selected)
    assert len(selected) / 2 < productive < len(selected)


def test_author_brief_distinguishes_observed_rate_from_the_target() -> None:
    feedback = DifficultyFeedback(bands=Counter({"TOO_EASY": 2, "IN_BAND": 1}))
    feedback.counterpart_passes, feedback.counterpart_trials = 7, 9
    brief = author_difficulty_brief("pdbthink", feedback)
    assert "about half the time" in brief
    assert "7 of 9 trials (78%)" in brief


def test_target_replay_keeps_originals_without_a_passing_revision() -> None:
    original = {
        "workpiece": "before.json",
        "final_digest": "before",
        "proposal": "seed.proposal.json",
        "family": "genomeqa",
        "author_role": "deepseek",
    }
    other = {**original, "workpiece": "held.json", "proposal": "other.proposal.json"}
    replay = {**original, "workpiece": "after.json", "final_digest": "after", "proposal": "replay.task.json"}
    sources = {replay["proposal"]: original, "held.task.json": other}
    assert reconcile_replays([original, other], [replay], sources) == [
        {**original, "workpiece": "after.json", "final_digest": "after", "original_workpiece": "before.json"},
        other,
    ]
    with pytest.raises(ValueError, match="original accepted slot"):
        reconcile_replays([original, other], [replay], {replay["proposal"]: {**original, "final_digest": "stale"}})
