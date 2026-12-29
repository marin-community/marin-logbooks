# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_review_bundle_v2 import resource_text
from p1_review_refresh import bound_controls, reproducible_verifier, verify_presentation
from p1_seed_tiers import source_tier
from taskcompendium.grader import verifyit_package
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import JudgeSpec, MathSpec, spec_from_table


def packet_row(digest: str) -> dict:
    return {
        "solver_visible_resources": ["README.md"],
        "solver_files": {"README.md": "Write the answer to the declared file."},
        "difficulty": {"counterpart_pass_rate": 1.0, "trials": 3, "band": "TOO_EASY"},
        "control_receipt": bound_controls(digest, [{"met": True, "reward": 1.0}]),
        "verifier_files": {"check.py": "print(1)"},
    }


def test_review_normalization_retains_valid_python_and_binds_distinct_control_receipts() -> None:
    first, second = packet_row("first"), packet_row("second")
    assert first["control_receipt"]["sha256"] != second["control_receipt"]["sha256"]
    source = b'api_key = _first_env("SVC_API_KEY")\napi_key = "fixture-only-credential"\n'
    normalized = resource_text(inline_resource("check.py", source))
    assert '_first_env("SVC_API_KEY")' in normalized
    assert '"[credential removed]"' in normalized
    assert "fixture-only-credential" not in normalized
    first["verifier_files"] = {"check.py": normalized}
    verify_presentation([first, second])


@pytest.mark.parametrize("field", ["solver_files", "difficulty", "control_receipt", "verifier_files"])
def test_packet_rejects_incomplete_evidence(field: str) -> None:
    row = packet_row("first")
    replacements = {
        "solver_files": {},
        "difficulty": {},
        "control_receipt": {**row["control_receipt"], "submission_sha256": "stale"},
        "verifier_files": {"check.py": "[credential removed]("},
    }
    row[field] = replacements[field]
    with pytest.raises(ValueError):
        verify_presentation([row])


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("imo_shortlist", "shortlist"),
        ("olympiads_ref", "shortlist"),
        ("national_olympiad", "national"),
        ("olympiads", "olympiad"),
        ("amc12", None),
        ("textbook_olympiad_exercises", None),
        ("cn_k12", None),
        ("gsm8k", None),
    ],
)
def test_math_selection_uses_pinned_source_tier(source: str, expected: str | None) -> None:
    assert source_tier(source) == expected


@pytest.mark.parametrize(
    "spec",
    [
        MathSpec("208", reject_conflicting_boxes=True),
        JudgeSpec(references=("A complete proof.",), question="Prove the claim.", exact_gate=False),
    ],
)
def test_reviewer_rebuilds_exact_verifyit_spec_from_packet_settings(spec) -> None:
    summary = {"judge_spec": {}} if isinstance(spec, JudgeSpec) else {}
    grader = verifyit_package(spec).grader
    reproducible_verifier(summary, grader)
    assert spec_from_table({"mode": summary["checker"], **summary["settings"]}) == spec
