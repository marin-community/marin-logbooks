# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_document_registry import GOVINFO_LICENSE_RECEIPT, PacketDocuments, document_assignments, licensed_govinfo_document


def test_shared_document_fails_even_when_the_question_and_title_differ() -> None:
    document = " ".join(f"paragraph {number} records the shelter inventory in a coastal district." for number in range(100))
    packet = PacketDocuments()
    packet.add("facts-grounding-v2", "one", "https://example.com/report", f"{document}\nList the changes.")
    with pytest.raises(ValueError, match="Shared document"):
        packet.add("longbench-v2", "two", "https://example.org/reprint", f"Read the excerpt.\n{document}")


def test_shared_seed_is_assigned_to_one_family() -> None:
    original = {"source_url": "https://example.com/report", "text": "an original report. " * 40}
    reprint = {**original, "source_url": "https://example.org/reprint"}
    assigned = document_assignments({"longbench-v2": [reprint], "facts-grounding-v2": [original]})
    assert list(assigned) == ["facts-grounding-v2"]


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
