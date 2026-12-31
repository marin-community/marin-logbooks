# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256

import gemmi
import pytest
from p1_round_five import (
    judge_withdrawals,
    recompute_structure_reference,
    select_simpleqa_templates,
    select_structures,
    simpleqa_carry_reason,
)


def test_simpleqa_date_needs_independent_support_and_matching_precision() -> None:
    source = {"property": "P575", "title": "4321 Fixture"}
    proof = {"verdict": "SUPPORTED", "independent_reward": 1}
    prompt = "On what date was minor planet 4321 Fixture discovered?"
    assert simpleqa_carry_reason(prompt, source, ("2 August 2011",), 0, proof) is None
    assert simpleqa_carry_reason(prompt, source, ("August 2011",), 0, proof)
    assert simpleqa_carry_reason(prompt, source, ("2 August 2011",), 0, {"verdict": "NO_CONSENSUS"})
    assert simpleqa_carry_reason(prompt, {**source, "property": "P569"}, ("2 August 2011",), 1, {})
    assert simpleqa_carry_reason("Which year was 4321 Fixture discovered?", source, ("2011",), 1 / 3, {}) is None


def test_reduced_structure_set_preserves_three_capabilities_and_distinct_answers() -> None:
    categories = ["chain-interface", "contact-graph", "contact-graph", "contact-graph", "conformation-change"]
    evidence = {
        str(i): {"category": category, "query": f"query-{i}", "answer": i} for i, category in enumerate(categories)
    }
    evidence["a"] = {**evidence["0"], "answer": 4}
    assert select_structures(evidence) == frozenset("01234")


def test_judge_withdrawal_requires_the_exact_screened_version() -> None:
    failed = {"family": "multichallenge", "probe": "broken_retained_constraint", "reward": 1.0}
    entry = {"proposal": "fixture", "final_digest": "original", "family": failed["family"]}
    prior = {"0123456789abcdef": entry}
    assert judge_withdrawals(prior, {"withheld": [{**entry, **failed}]}) == {"0123456789abcdef": failed}
    with pytest.raises(ValueError, match="unique prior packet version"):
        judge_withdrawals(prior, {"withheld": [{**entry, **failed, "final_digest": "stale"}]})


def test_simpleqa_template_selection_prefers_supported_facts_and_keeps_both_relations() -> None:
    facts = {
        "a": {"relation": "discoverer", "reference_support": "SUPPORTED", "withdrawal": None},
        "b": {"relation": "date", "reference_support": "blind counterpart", "withdrawal": None},
        "c": {"relation": "date", "reference_support": "SUPPORTED", "withdrawal": None},
        "d": {"relation": "date", "reference_support": "SUPPORTED", "withdrawal": "missing scope"},
    }
    assert select_simpleqa_templates(facts, {"a": "discoverer", "b": "date", "c": "date", "d": "other"}) == {"a", "c"}
    assert select_simpleqa_templates(facts, {"a": "shared", "b": "shared", "c": "date", "d": "other"}) == {"a", "c"}


def test_structure_reference_is_recomputed_from_deposited_coordinates() -> None:
    pdb = """\
ATOM      1  CA  PHE A   1       0.000   0.000   0.000  1.00 10.00           C
ATOM      2  CA  PHE A   5       4.000   0.000   0.000  1.00 10.00           C
ATOM      3  CA  PHE A   9       9.000   0.000   0.000  1.00 10.00           C
END
"""
    cif = gemmi.read_pdb_string(pdb).make_mmcif_document().as_string()
    source = {
        "structure_sha256": sha256(cif.encode()).hexdigest(),
        "capability_category": "contact-graph",
        "cutoff_angstroms": 8.0,
        "task_template_key": "contact-graph/largest-component",
        "query": "How many residues are in the largest connected group of aromatic residues linked by contacts?",
        "reference_value": "3",
    }
    assert recompute_structure_reference(cif, source)["answer"] == 3
    with pytest.raises(ValueError, match="reproduce"):
        recompute_structure_reference(cif, {**source, "reference_value": "2"})
