# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from p1_audit import too_easy_signal
from p1_decon import read, write
from p1_quality import verify_export_entries
from p1_seeds import authoring_record, family_quality_inputs, qualified_seed_rows
from p1_specialized import render_proposals, seal_proposals
from p1_within_family import answer_key, comparable_pairs, normalize_problem, qualify, select
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.test_support import arithmetic_task
from taskforge.model.workpiece import WORKPIECE, Repaired, Submission, Terminal, Workpiece


def test_same_208_problem_is_withheld_and_template_refills_are_capped() -> None:
    rows = [
        {
            "family": "imo-answerbench",
            "prompt": "How many subsets of 1 to 10 have sum divisible by 5?",
            "answer": answer_key(r"\boxed{208}"),
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of {1,…,10} whose elements sum to a multiple of five.",
            "answer": answer_key("208"),
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of 1 to 12 modulo 3.",
            "answer": "128",
            "template": "subset-sum",
        },
        {
            "family": "imo-answerbench",
            "prompt": "Count subsets of 1 to 15 modulo 5.",
            "answer": "460",
            "template": "subset-sum",
        },
    ]
    vectors = np.asarray([[1.0, 0.0], [0.99, 0.141067], [0.8, 0.6], [0.8, 0.6]])
    pairs = comparable_pairs(rows, vectors)
    pair = next(item for item in pairs if (item["left"], item["right"]) == (0, 1))
    assert pair["answer_overlap"]
    accepted, withheld = select(rows, [{**pair, "verdict": "DUPLICATE"}])
    assert accepted == [0, 2]
    assert withheld == {1: "duplicate", 3: "template_cap"}
    screened = {"retained": {"first": "v1", "third": "v1"}}
    verify_export_entries([{"family": "imo-answerbench", "workpiece": "first", "final_digest": "v1"}], screened)
    with pytest.raises(ValueError, match="duplicate"):
        verify_export_entries([{"family": "imo-answerbench", "workpiece": "second", "final_digest": "v1"}], screened)


def test_family_difficulty_alarm_excludes_unmeasured_trials() -> None:
    assert too_easy_signal({"TOO_EASY": 3, "IN_BAND": 2, "UNMEASURED": 8})
    assert not too_easy_signal({"TOO_EASY": 3, "IN_BAND": 2, "TOO_HARD": 1})
    assert not too_easy_signal({"UNMEASURED": 8})


def test_structural_overlap_uses_staged_data_and_preserves_the_query_cap() -> None:
    rows = [
        {
            "family": "pdbthink",
            "prompt": "How many aromatic contact pairs are present in the staged file?",
            "answer": "8",
            "template": "contact-graph/contact-pairs",
            "pinned_structure": digest,
        }
        for digest in ("structure-a", "structure-b", "structure-a", "structure-c")
    ]
    pairs = comparable_pairs(rows, np.ones((len(rows), 1)))
    assert pairs == []
    assert select(rows, pairs) == ([0, 1], {2: "duplicate", 3: "template_cap"})


def test_structural_receipt_can_be_sealed_without_claiming_model_comparisons(tmp_path: Path) -> None:
    output = StoragePath(str(tmp_path))
    index = output / "accepted-index.json"
    entries = [{"workpiece": "structure", "final_digest": "checked"}]
    write(index, entries)
    write(
        output / "within-family-input.json",
        {
            "source": str(index),
            "source_sha256": sha256(index.read_bytes()).hexdigest(),
            "rows": [{"family": "pdbthink", "template": "contact", "pinned_structure": "frozen"}],
            "pairs": [],
            "entries": entries,
            "embedding_revision": None,
        },
    )
    asyncio.run(qualify(output, hosted=True))
    receipt = read(output / "within-family-receipt.json")
    assert receipt["retained"] == {"structure": "checked"}
    assert receipt["comparison_models"] == {}


def test_factual_overlap_uses_the_qualified_seed_category(tmp_path: Path) -> None:
    proposal = tmp_path / "slot.proposal.json"
    source = tmp_path / "slot.resources/seed/evidence.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"category": "science-technology"}))
    submission = Submission(arithmetic_task(), (), "")
    workpiece = Workpiece("factual", Repaired(submission), submission=submission, terminal=Terminal.ACCEPTED)
    path = tmp_path / "workpiece.json"
    path.write_bytes(WORKPIECE.dump_json(workpiece))
    member = normalize_problem(
        {
            "proposal": str(proposal),
            "workpiece": str(path),
            "final_digest": submission.digest,
            "family": "simpleqa-verified",
        }
    )
    assert member["capability"] == "science-technology"


def test_refill_uses_screened_reserve_under_the_same_template_cap(tmp_path) -> None:
    root = StoragePath(str(tmp_path))
    ranks = range(60)
    samples = [
        {"rank": rank, "template_key": "repeat" if rank in {0, 51, 52} else str(rank), "source_tier": "national"}
        for rank in ranks
    ]
    seeds = [{"id": str(rank)} for rank in ranks]

    seal_proposals("imo-answerbench", root, samples, seeds, {"53"})
    selection = json.loads((root / "sample.json").read_text())
    assert [row["rank"] for row in selection["sample"]] == list(range(50))
    assert [row["rank"] for row in selection["reserve"]] == [50, 51, 54, 55, 56, 57, 58, 59]
    assert selection["template_counts"]["repeat"] == 2
    assert selection["reserve_source_tier_counts"] == {"national": 8}


def test_writer_canary_admits_the_requested_count_after_screening(tmp_path: Path) -> None:
    root = StoragePath(str(tmp_path))
    samples = [{"rank": rank} for rank in range(5)]
    seeds = [{"id": str(rank)} for rank in range(5)]
    with pytest.raises(ValueError, match="need 50"):
        seal_proposals("mrcr", root, samples, seeds, {"1"})
    assert not (root / "sample.json").exists()

    seal_proposals("mrcr", root, samples, seeds, {"1"}, primary_count=3)
    assert json.loads((root / "sample.json").read_text())["sample"] == [samples[0], samples[2], samples[3]]


def test_family_census_preserves_eligible_strata_without_selected_rows(tmp_path: Path) -> None:
    root = StoragePath(str(tmp_path))
    text = "The input contains the intervals [1, 3] and [2, 5]."
    manifest = root / "seeds.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "seed_id": "example-1",
                        "source_url": "https://example.org/example-1",
                        "source_revision": "a1",
                        "license": "CC0-1.0",
                        "license_receipt": "licensed release",
                        "title": "Intervals",
                        "text": text,
                        "text_sha256": sha256(text.encode()).hexdigest(),
                        "category": "selected",
                    }
                ],
                "qualification": {
                    "family": "livecodebench",
                    "distinct_eligible_seeds": 60_000,
                    "near_duplicate": {"measured": 1000, "flags": 0, "ngrams": 13, "similarity_threshold": 0.8},
                    "eval_decontamination_receipt": "fixture decontamination",
                    "category_quotas": {"selected": 1},
                    "eligible_by_category": {"selected": 50_000, "unselected": 10_000},
                },
            }
        )
    )
    records = [authoring_record(row) for row in qualified_seed_rows(manifest, "livecodebench")]
    samples, _ = render_proposals("livecodebench", records, "Design an interval task.", output=root)

    policy = family_quality_inputs("livecodebench", samples)

    assert policy.category_quota == {"selected": 1, "unselected": 0}
    assert policy.seed_pool.eligible_by_category == {"selected": 50_000, "unselected": 10_000}
