# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256

from p1_pdbthink_verified import verified_task
from p1_review_refresh import checked_structure_evidence
from pdbthink_briefs import largest_component, queries
from taskcompendium.grader import verifyit_package
from taskcompendium.models import verifyit_spec
from taskforge.policy import GRADER_BASE_IMAGE
from verifyit.candidate import grade_candidate
from verifyit.spec import NumericSpec


def test_conformation_queries_distinguish_gained_and_lost_contacts() -> None:
    a, b, c = ("A", 1), ("A", 5), ("A", 9)
    variants = queries([{}, {}], "conformation-change", [{(a, b), (b, c)}, {(a, c)}])
    assert {variant.name: variant.answer for variant in variants} == {
        "gained-contacts": 1,
        "lost-contacts": 2,
        "changed-residues": 3,
        "largest-degree-change": 2,
    }


def test_structural_writer_embeds_the_pinned_file_and_checks_the_whole_reply() -> None:
    cif = "data_fixture\n_entry.id fixture\n"
    source = {
        "capability_category": "contact-graph",
        "cutoff_angstroms": 8.0,
        "query": "How many aromatic contact pairs are present?",
        "reference_value": "3",
        "structure_sha256": sha256(cif.encode()).hexdigest(),
        "structure_tool": "gemmi==0.7.5",
        "source_revision": "fixture",
        "seed_id": "example",
        "solver_image": GRADER_BASE_IMAGE,
        "oracle_positions": 20,
        "oracle_contact_counts": [3],
        "staged_files": {"seed/structure.cif": cif},
    }
    task, controls = verified_task("1", source)
    assert checked_structure_evidence(task, source)["structure_sha256"] == source["structure_sha256"]
    spec = verifyit_spec(task.grader)
    assert [grade_candidate(spec, control.candidate.reply, {}).reward for control in controls] == [1.0, 0.0, 0.0, 0.0]
    for reply in ("4\n3", "3\n3", "3 or 4", "3 Å", "3.0", "Three contact pairs.\n3"):
        assert grade_candidate(spec, reply, {}).reward == 0.0
    assert grade_candidate(spec, " 3\n", {}).reward == 1.0

    historical = task.model_copy(update={"grader": verifyit_package(NumericSpec("3", 0.0, 0.0)).grader})
    assert checked_structure_evidence(historical, source)["structure_sha256"] == source["structure_sha256"]


def test_contact_query_spread_includes_nonlocal_connected_components() -> None:
    a, b, c, d, e = (("A", index) for index in (1, 6, 15, 25, 42))
    f, g = ("B", 1), ("B", 6)
    edges = {(a, b), (b, c), (c, d), (d, e), (f, g)}
    assert largest_component(edges) == 5
    report = {query.name: query.answer for query in queries([{}], "contact-graph", [edges])}
    assert report["largest-component"] == 5
    assert report["participants"] == 7
