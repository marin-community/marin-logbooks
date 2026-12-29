# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from pdbthink_briefs import CAPABILITIES, screened_windows, structural_measurement


def residue(number: int, chain: str, x: float, y: float = 0) -> dict:
    return {"name": f"{chain}:{number}", "chain": chain, "angstroms": [x, y, 0]}


def test_contact_path_requires_multiple_residues() -> None:
    atoms = [residue(i, "A", i) for i in range(12)]
    annotations = {"contact_cutoff_angstroms": 1.01, "endpoints": ["A:1", "A:8"]}
    assert structural_measurement("contact-graph", atoms, annotations) == 7
    with pytest.raises(ValueError, match="too few mapped residues"):
        structural_measurement("contact-graph", atoms[:4], annotations)


def test_interface_counts_unique_residues_across_chains() -> None:
    atoms = [residue(i, "A", i * 3) for i in range(6)] + [residue(i, "B", i * 3, 1) for i in range(6)]
    annotations = {"contact_cutoff_angstroms": 1.01}
    assert structural_measurement("chain-interface", atoms, annotations) == 12
    with pytest.raises(ValueError, match="requires two chains"):
        structural_measurement("chain-interface", [residue(i, "A", i) for i in range(12)], annotations)


def test_conformer_comparison_requires_matched_residues_and_real_contact_changes() -> None:
    atoms = [residue(i, "A", i) for i in range(12)]
    comparison = atoms.copy()
    comparison[3] = residue(3, "A", 20)
    annotations = {"contact_cutoff_angstroms": 1.01, "comparison_coordinate_records": comparison}
    assert structural_measurement("conformation-change", atoms, annotations) == 2
    comparison[3] = residue(12, "A", 20)
    with pytest.raises(ValueError, match="same residue and chain mapping"):
        structural_measurement("conformation-change", atoms, annotations)


def test_screened_windows_cover_all_capabilities_in_the_primary_wave() -> None:
    rows = [
        {"category": capability, "text_sha256": f"{capability}-{index}"}
        for capability in CAPABILITIES
        for index in range(51)
    ]
    eligible = {row["text_sha256"] for row in rows if not row["text_sha256"].endswith("-0")}
    selected = screened_windows(rows, eligible)
    assert [row["category"] for row in selected[:50]] == [CAPABILITIES[index % 3] for index in range(50)]
    assert {row["text_sha256"] for row in selected} == eligible
