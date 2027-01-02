# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256

import pytest
from p1_decon import CONTROL_COUNT, L1_RECEIPT, read, write
from p1_document_registry import (
    DENO_DOC_BASE,
    DENO_DOC_REVISION,
    FACTS_OFFICIAL_RIGHTS,
    FACTS_SOURCE_HOSTS,
    GOVINFO_LICENSE_RECEIPT,
    PacketDocuments,
    balanced_facts_documents,
    document_assignments,
    facts_publisher,
    licensed_govinfo_document,
    licensed_official_facts_document,
)
from p1_long_seed_shortlist import LENGTHS, shortlist
from p1_modern_documents import combine, longbench_reserve_rows
from p1_seeds import qualified_seed_rows
from rigging.filesystem.storage_path import StoragePath


def test_shared_document_fails_even_when_the_question_and_title_differ() -> None:
    document = " ".join(
        f"paragraph {number} records the shelter inventory in a coastal district." for number in range(100)
    )
    packet = PacketDocuments()
    packet.add("facts-grounding-v2", "one", "https://example.com/report", f"{document}\nList the changes.")
    with pytest.raises(ValueError, match="Shared document"):
        packet.add("longbench-v2", "two", "https://example.org/reprint", f"Read the excerpt.\n{document}")


def test_shared_seed_is_assigned_to_one_family() -> None:
    original = {"source_url": "https://example.com/report", "text": "an original report. " * 40}
    reprint = {**original, "source_url": "https://example.org/reprint"}
    assigned = document_assignments({"longbench-v2": [reprint], "facts-grounding-v2": [original]})
    assert list(assigned) == ["facts-grounding-v2"]


def test_refill_preserves_a_document_assigned_to_a_completed_family() -> None:
    reserved = {"source_url": "https://example.com/report", "text": "an assigned report. " * 40}
    reprint = {**reserved, "source_url": "https://example.org/reprint"}
    new_document = {"source_url": "https://example.org/manual", "text": "an unrelated manual. " * 40}

    assigned = document_assignments({"longbench-v2": [reprint, new_document]}, [reserved])

    assert [row["source_url"] for row in assigned["longbench-v2"]] == [new_document["source_url"]]


def test_long_document_shortlist_draws_new_census_rows_at_the_requested_length(tmp_path, monkeypatch) -> None:
    census = StoragePath(str(tmp_path))
    minimum = LENGTHS[0]
    rows = [
        {"seed_id": "previous", "tokens": minimum, "source": "one"},
        {"seed_id": "new-one", "tokens": minimum, "source": "one"},
        {"seed_id": "new-two", "tokens": minimum + 200, "source": "two"},
    ]
    write(census / "receipt.json", {"distinct_at_length": {str(minimum): len(rows)}})
    write(census / "parts/00.json", {"eligible": rows})
    monkeypatch.setattr("p1_long_seed_shortlist.sample_text", list)

    selected = shortlist(
        census, per_source=1, target_lengths=(minimum,), excluded_ids=frozenset({"previous"})
    )

    assert [(row["seed_id"], row["target_tokens"]) for row in selected] == [
        ("new-one", minimum),
        ("new-two", minimum),
    ]


def test_longbench_refill_preserves_the_published_facts_manifest(tmp_path) -> None:
    def row(identity: str, text: str) -> dict:
        return {
            "seed_id": identity,
            "source_url": f"https://example.org/{identity}",
            "source_revision": "v1",
            "license": "cc0-1.0",
            "license_receipt": "https://example.org/license",
            "category": "single-document QA",
            "text": text,
            "text_sha256": sha256(text.encode()).hexdigest(),
        }

    def manifest(family: str, seed: dict) -> dict:
        return {
            "qualification": {
                "family": family,
                "distinct_eligible_seeds": 100_000,
                "near_duplicate": {"measured": 1000},
                "eval_decontamination_receipt": "receipt.json",
                "category_quotas": {"single-document QA": 1},
            },
            "rows": [seed],
        }

    root = StoragePath(str(tmp_path))
    legacy = root / "legacy"
    destination = root / "published"
    modern = root / "modern"
    facts = destination / "facts-grounding-v2/seeds.json"
    reserved = row("facts", "an already published FACTS document. " * 40)
    duplicate = row("reprint", reserved["text"])
    fresh = row("fresh", "a separate technical reference. " * 40)
    write(facts, manifest("facts-grounding-v2", reserved))
    before = facts.read_bytes()
    write(legacy / "longbench-v2/seeds.json", manifest("longbench-v2", duplicate))
    write(modern / "longbench-v2.json", [duplicate, fresh])
    write(
        modern / "comparison/screened-seeds.json",
        {
            "rows": [
                {"excerpt_sha256": seed["text_sha256"], "l1_flag": False, "l2_verdict": "INDEPENDENT"}
                for seed in (duplicate, fresh)
            ]
        },
    )

    combine(modern, legacy, [], destination, modern_canary=True, reserved_facts_manifest=facts)

    assert facts.read_bytes() == before
    result = read(destination / "longbench-v2/seeds.json")
    assert [seed["seed_id"] for seed in result["rows"]] == ["fresh"]


def test_document_reserve_requires_current_holdout_and_exact_licensed_snapshot(tmp_path) -> None:
    root = StoragePath(str(tmp_path))
    references = root / "references"
    lexical = root / "lexical"
    comparison = root / "comparison"
    snapshot = "s3://example/normalized/collection_1234"
    original = {
        "source_revision": f"v1 ({snapshot}/.artifact.json)",
        "license": "cc0-1.0",
        "license_receipt": "https://example.org/license",
    }
    seeds = [
        {
            "id": key,
            "seed_id": key,
            "text": f"A different source excerpt for {key}.",
            "source_parquet": f"{prefix}/outputs/main/0.parquet",
            "source_row": 4,
            "source": "archive",
            "token_count": 32_768,
        }
        for key, prefix in (("licensed", snapshot), ("unknown", snapshot + "changed"), ("variant", snapshot))
    ]
    write(references / "_manifest.json", {"benchmarks": [{"name": "fixture", "expected_records": 20}]})
    write(lexical / "seed-screen-input.json", seeds)
    write(comparison / "seed-screen-input.json", seeds)
    write(
        lexical / L1_RECEIPT,
        {
            "references": {"fixture": 20},
            "flagged_seed_ids": [],
            "families": {"long-document": {"submitted": 3}},
        },
    )
    write(
        comparison / "l2-receipt.json",
        dict.fromkeys(("known_positives", "screen_positive_hits", "verified_positive_hits"), CONTROL_COUNT),
    )
    write(
        comparison / "l2-verdicts.json",
        {row["id"]: {"verdict": "VARIANT" if row["id"] == "variant" else "INDEPENDENT"} for row in seeds},
    )

    rows = longbench_reserve_rows([original], [(lexical, comparison)], references)

    assert [row["seed_id"] for row in rows] == ["licensed"]
    assert rows[0]["source_url"] == f"{snapshot}/outputs/main/0.parquet#row=4"
    assert rows[0]["source_revision"] == original["source_revision"]
    assert rows[0]["license"] == original["license"]


def test_public_domain_source_license_requires_pinned_government_provenance() -> None:
    row = {
        "license": "public-domain",
        "source_revision": "common-pile/usgpo_filtered@b150cc2",
        "license_receipt": GOVINFO_LICENSE_RECEIPT,
        "source_url": "https://www.govinfo.gov/content/pkg/report/html/report.htm",
    }
    assert licensed_govinfo_document(row)
    assert not licensed_govinfo_document({**row, "source_url": "https://example.com/content/pkg/report"})
    assert not licensed_govinfo_document({**row, "source_revision": "common-pile/usgpo_filtered@main"})


@pytest.mark.parametrize(
    ("changed", "admitted"),
    (
        ({}, True),
        ({"source_revision": "current"}, False),
        ({"license_receipt": "https://example.org/rights"}, False),
        ({"source_url": "https://www.consumerfinance.gov/external/guide.pdf"}, False),
        ({"text": "Reprinted with permission from an outside publisher."}, False),
        ({"license": "psf-2.0"}, False),
        ({"license": "mit", "source_url": "https://docs.deno.com/runtime/reference/cli/doc/"}, False),
        (
            {
                "license": "mit",
                "source_url": "https://docs.deno.com/runtime/reference/cli/doc/",
                "source_revision": f"denoland/docs@{DENO_DOC_REVISION}",
                "license_receipt": f"{DENO_DOC_BASE}/LICENSE",
                "document_domain": "technical documentation",
            },
            True,
        ),
    ),
)
def test_facts_writer_uses_source_rights_from_the_frozen_manifest(tmp_path, changed, admitted) -> None:
    family = "facts-grounding-v2"
    row = {
        "seed_id": "report",
        "source_url": "https://files.consumerfinance.gov/f/documents/report.pdf",
        "source_revision": "sha256:" + "a" * 64,
        "license": "public-domain",
        "license_receipt": FACTS_OFFICIAL_RIGHTS["finance"][1],
        "document_domain": "finance",
        "category": "comparison",
        "text": "An official report with a single publisher.",
        **changed,
    }
    row["text_sha256"] = sha256(row["text"].encode()).hexdigest()
    manifest = StoragePath(str(tmp_path / "seeds.json"))
    write(
        manifest,
        {
            "qualification": {
                "family": family,
                "distinct_eligible_seeds": 55_000,
                "near_duplicate": {"measured": 1000, "flags": 0},
                "category_quotas": {"comparison": 1},
                "eval_decontamination_receipt": "sealed-screen.json",
            },
            "rows": [row],
        },
    )
    if admitted:
        assert [item["seed_id"] for item in qualified_seed_rows(manifest, family)] == ["report"]
    else:
        with pytest.raises(ValueError, match="Seed license is not admissible"):
            qualified_seed_rows(manifest, family)


def test_facts_legal_opinions_admit_reviewed_publisher_terms_only() -> None:
    row = {
        "source_revision": "sha256:" + "a" * 64,
        "license": "public-domain",
        "license_receipt": FACTS_OFFICIAL_RIGHTS["legal"][1],
        "document_domain": "legal",
        "text": "An official opinion with a single publisher.",
    }
    for term in ("22", "23", "24"):
        row["source_url"] = f"https://www.supremecourt.gov/opinions/{term}pdf/report.pdf"
        assert licensed_official_facts_document(row)
    row["source_url"] = "https://www.supremecourt.gov/opinions/20pdf/report.pdf"
    assert not licensed_official_facts_document(row)
    row["source_url"] = "https://www.supremecourt.gov/filings/22pdf/report.pdf"
    assert not licensed_official_facts_document(row)


def test_facts_documents_interleave_real_publisher_domains() -> None:
    rows = [
        {"source_url": f"https://{host}/source-{index}", "document_domain": domain}
        for host, (domain, _) in FACTS_SOURCE_HOSTS.items()
        for index in range(2)
    ]
    ordered = balanced_facts_documents(rows)
    assert len({row["document_domain"] for row in ordered[:5]}) == 5
    with pytest.raises(ValueError, match="does not support"):
        facts_publisher("https://www.supremecourt.gov/opinions/fixture", "healthcare")
    with pytest.raises(ValueError, match="cover only"):
        balanced_facts_documents(rows[:2])
