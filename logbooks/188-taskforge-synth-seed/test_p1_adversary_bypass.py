# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from families import ADVERSARY_BYPASS_FAMILIES
from p0_driver import drive
from p1_driver import COUNT, groups, write_adversary_policy
from rigging.filesystem.storage_path import StoragePath


async def test_family_scoring_selects_the_adversary_roster(tmp_path: Path) -> None:
    root = StoragePath(str(tmp_path))
    families = ("mrcr", "simpleqa-verified", "imo-answerbench", "ifbench")
    for family in families:
        folder = root / "p1/chat-briefs-v1" / family
        paths = [{"proposal": str(folder / f"slot-{rank:03d}.proposal.json")} for rank in range(1, COUNT + 1)]
        (folder / "sample.json").write_text(json.dumps({"sample": paths}))

    work = tmp_path / "policy"
    work.mkdir()
    write_adversary_policy(root)
    cohorts, _ = groups(root, "chat", families)
    await drive(
        root,
        root / "pilot",
        cohorts,
        work,
        "chat",
        True,
        False,
        None,
        False,
        stage="p1",
        adversary_bypass_families=ADVERSARY_BYPASS_FAMILIES,
    )

    overlays = {folder.name: json.loads((folder / "overlay.json").read_text()) for folder in work.iterdir()}
    for family in ("mrcr", "simpleqa-verified", "imo-answerbench"):
        family_overlays = [overlay for name, overlay in overlays.items() if name.startswith(f"{family}-")]
        assert len(family_overlays) == 2
        assert all(overlay["adversary.roster"] == [] for overlay in family_overlays)
    binary_overlays = [overlay for name, overlay in overlays.items() if name.startswith("ifbench-")]
    assert len(binary_overlays) == 2
    assert all(overlay["adversary.roster"] == ["false_accept", "false_reject"] for overlay in binary_overlays)
    assert all(overlay["band.use"] == "target" for overlay in overlays.values())
    receipt = json.loads((root / "p1/adversary-policy-v1.json").read_text())
    assert set(receipt["bypass_families"]) >= {"mrcr", "simpleqa-verified", "imo-answerbench"}
    assert "ifbench" not in receipt["bypass_families"]
