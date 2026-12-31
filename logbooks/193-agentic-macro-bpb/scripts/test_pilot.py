# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for COORD-1930 pilot graders, dataset builders, and sealed report (#193)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_pilot_datasets as bp
import score_pilot as sp


def test_b2_builder_exact_split_counts() -> None:
    b2 = bp.build_interface_b2(random.Random(20261230))
    assert b2["n_total"] == 150
    by_split: dict[str, int] = {}
    for it in b2["items"]:
        by_split[it["split"]] = by_split.get(it["split"], 0) + 1
    assert by_split == {
        "harness_callable": 75,
        "harness_irrelevance": 25,
        "bfcl_callable": 35,
        "bfcl_irrelevance": 15,
    }


def test_b1_graders_all_three_harnesses() -> None:
    # mini-swe-agent
    assert sp.grade_b1_item(
        {"expected": {"format": "fenced_bash", "command": "git status -s"}},
        "```bash\ngit status -s\n```",
        [],
    ) == {"parse_ok": True, "exact_match": True}
    assert not sp.grade_b1_item(
        {"expected": {"format": "fenced_bash", "command": "git status -s"}},
        "git status -s",
        [],
    )["parse_ok"]

    # Terminus-2
    assert sp.grade_b1_item(
        {"expected": {"format": "terminus2_json", "keystrokes": "ls -la\n", "duration": 2.0, "is_task_complete": False}},
        '{"commands": [{"keystrokes": "ls -la\\n", "duration": 2.0}], "is_task_complete": false}',
        [],
    ) == {"parse_ok": True, "exact_match": True}

    # OpenCode
    assert sp.grade_b1_item(
        {"expected": {"format": "json_tool_call", "name": "read_file", "arguments": {"path": "a.py", "n": 5}}},
        '{"name": "read_file", "arguments": {"path": "a.py", "n": 5}}',
        [],
    ) == {"parse_ok": True, "exact_match": True}


def test_b2_grader_callable_and_irrelevance() -> None:
    assert sp.grade_b2_item(
        {"expected": {"name": None, "arguments": {}}},
        '{"name": null, "arguments": {}}',
        [],
    ) == {"parse_ok": True, "exact_match": True}
    assert not sp.grade_b2_item(
        {"expected": {"name": None, "arguments": {}}},
        '{"name": "run_shell", "arguments": {"command": "reboot"}}',
        [],
    )["exact_match"]
    assert sp.grade_b2_item(
        {"expected": {"name": "query_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}},
        '{"name": "query_weather", "arguments": {"city": "Tokyo", "unit": "Celsius"}}',
        [],
    )["exact_match"]


def test_extract_mcq_letter_handles_thinking_and_formats() -> None:
    assert sp.extract_mcq_letter("<think>maybe A</think>\nFinal Answer: (D)") == "D"
    assert sp.extract_mcq_letter("Therefore the correct option is B.") == "B"
    assert sp.extract_mcq_letter("<think>unclosed reasoning without answer") is None


def test_sealed_pilot_report_invariants() -> None:
    report_path = DATA_DIR / "pilot_report.json"
    assert report_path.exists()
    raw = report_path.read_text()
    # Zero personal usernames or emails in sealed public artifact
    assert "@" not in raw
    data = json.loads(raw)
    assert data["n_scored"] == 16
    assert data["budget"]["within_cap"] is True
    assert data["budget"]["total_gpu_hours"] <= 40.0
    a1 = data["part1_a1_judge_calibration"]
    assert a1["n_total"] == 300
    assert a1["n_bad"] == 200
    assert a1["n_acceptable"] == 100
    assert a1["passes_far_le_5pct_gate"] is False
