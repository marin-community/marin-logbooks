# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the 3-detector suite and 56-ARC-grid calibrated benign-vs-runaway classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier import classify_benign_vs_runaway, period_bucket
from detectors_3way import detect_jais_4copy_char, detect_skyrl_suffix, run_all_detectors
from loop_onset import detect_strict_loop


def _brute_jais_has_4copy(text: str, max_p: int = 1024, min_short: int = 32) -> bool:
    n = len(text)
    for p in range(1, min(max_p, n // 4) + 1):
        req = max(min_short, 4 * p)
        if req > n:
            continue
        for i in range(0, n - req + 1):
            unit = text[i : i + p]
            if all(text[i + k] == unit[k % p] for k in range(req)):
                return True
    return False


@pytest.mark.parametrize("period", [1, 3, 7, 8, 9, 10, 11, 13, 17, 25, 63, 64, 65, 97, 333, 1023, 1024])
def test_jais_4copy_detects_all_periods_including_non_multiples_of_4(period: int) -> None:
    # Build a primitive block of exact length `period` (guaranteed non-periodic for any length).
    alphabet = "abcdefghijkmnpqrstuvwxyz23456789"
    unit = "".join(alphabet[(i * 7 + (i // 3)) % len(alphabet)] for i in range(period))
    if period > 1:
        unit = unit[:-1] + "!"  # unique terminator forces primitive period == period
    copies = max(4, (32 + period - 1) // period)
    prefix = "Lead-in context with unique digits 0192837465 and offset X. "
    suffix = " Trailing text after the repeat."
    text = prefix + (unit * copies) + suffix

    hit = detect_jais_4copy_char(text)
    assert hit.hit is True, f"Missed period={period}"
    assert hit.period == period, f"Expected period={period}, got {hit.period}"
    assert hit.proto_start == len(prefix)
    assert hit.onset == len(prefix) + period
    assert hit.copies is not None and hit.copies >= copies


def test_jais_4copy_ignores_short_whitespace_and_punctuation_runs() -> None:
    text = "Here is a normal markdown block:\n    indented line\n----\n0000\nNo repetition here at all."
    hit = detect_jais_4copy_char(text)
    assert hit.hit is False
    assert _brute_jais_has_4copy(text) is False


def test_jais_4copy_matches_bruteforce_oracle_on_mixed_cases() -> None:
    cases = [
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
        "prefix " + ("9charUnit!" * 4) + " tail",
        "prefix " + ("9charUnit!" * 3) + " tail",  # only 3 copies -> negative
        "x" * 10 + "y" * 31 + "z" * 10,  # 31 < 32 short-period guard -> negative
        "x" * 10 + "y" * 32 + "z" * 10,  # 32 >= 32 -> positive
        "start " + ("0123456789abcde" * 4),  # period 15 at tail
    ]
    for text in cases:
        hit = detect_jais_4copy_char(text)
        expected = _brute_jais_has_4copy(text)
        assert hit.hit == expected, f"Mismatch on {text[:40]!r}: got {hit}, expected {expected}"


def test_skyrl_suffix_exact_tail_semantics() -> None:
    prefix = list(range(1000, 1050))
    unit = [42, 43, 44, 45, 46, 47, 48]
    seq = prefix + unit * 9

    hit8 = detect_skyrl_suffix(seq, max_period_tokens=512, tail_tokens=4096, minimum_occurrences=8)
    assert hit8.hit is True
    assert hit8.period == 7
    assert hit8.proto_start == 50
    assert hit8.onset == 57
    assert hit8.copies == 9
    assert hit8.reaches_end is True

    # Mid-sequence repeat not reaching the tail must NOT trigger SkyRL suffix detector
    non_tail = prefix + unit * 9 + list(range(2000, 2040))
    assert detect_skyrl_suffix(non_tail, minimum_occurrences=8).hit is False
    assert detect_skyrl_suffix(non_tail, minimum_occurrences=4).hit is False

    # 5 copies triggers min_occurrences=4 but not min_occurrences=8
    five_copies = prefix + unit * 5
    assert detect_skyrl_suffix(five_copies, minimum_occurrences=8).hit is False
    hit4 = detect_skyrl_suffix(five_copies, minimum_occurrences=4)
    assert hit4.hit is True and hit4.period == 7 and hit4.copies == 5 and hit4.onset == 57


def test_pre_onset_window_at_least_256_tokens_and_bounded_replay() -> None:
    from tok_helpers import build_pre_onset_and_replay

    class _DummyTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(str(x) for x in ids)

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [i for i, _ in enumerate(text.split())]}

    tok = _DummyTok()
    # Early onset (<256 response tokens) borrows from prompt_ids to guarantee >=256 pre-onset tokens
    prompt_ids = list(range(10_000, 10_400))
    resp_ids = list(range(1, 500))
    out = build_pre_onset_and_replay(tok, prompt_ids, resp_ids, " ".join(map(str, resp_ids)), onset_tok=40, period_tok=10, jais_hit={"hit": False})
    assert out["pre_onset_n_tokens"] == 256
    assert len(out["pre_onset_token_ids"]) == 256
    assert out["pre_onset_token_ids"][-40:] == resp_ids[:40]
    assert out["pre_onset_token_ids"][:216] == prompt_ids[-216:]

    # Very long response (>24,576 tokens) trims from oldest response so onset stays inside replay_token_ids
    long_resp = list(range(1, 40_000))
    out_long = build_pre_onset_and_replay(tok, prompt_ids, long_resp, "", onset_tok=35_000, period_tok=100, jais_hit={"hit": False}, max_replay_tokens=24576)
    assert len(out_long["replay_token_ids"]) == 24576
    onset_pos = out_long["replay_prompt_len"] + out_long["replay_onset_resp_offset"]
    assert out_long["replay_token_ids"][onset_pos] == long_resp[35_000]


def test_exact_198_covers_all_three_period_buckets() -> None:
    # Short <= 64
    short_seq = list(range(100, 130)) + [1, 2, 3, 4, 5] * 20
    m_short = detect_strict_loop(short_seq)
    assert m_short is not None and period_bucket(m_short.period) == "le_64"

    # Medium 65..2048
    med_unit = list(range(500, 620))  # period 120
    med_seq = list(range(10, 80)) + med_unit * 5
    m_med = detect_strict_loop(med_seq)
    assert m_med is not None and m_med.period == 120 and period_bucket(m_med.period) == "65_2048"

    # Long > 2048 (global attention)
    long_unit = list(range(10_000, 12_200))  # period 2200
    long_seq = list(range(1, 50)) + long_unit * 4
    m_long = detect_strict_loop(long_seq)
    assert m_long is not None and m_long.period == 2200 and period_bucket(m_long.period) == "gt_2048"


def test_classifier_calibrated_on_phase1c_finished_arc_grids() -> None:
    # Verify all 10 ARC-AGI-2 medium non-runaway examples from Phase 1C (including 16-copy rows and
    # even when the grid sits at the end of a clean-stopped answer triggering skyrl_suffix_8).
    phase1c_path = (
        Path("/Users/benfeuer/Documents/marin-worktrees/mochi-loop-v2/logbooks/203-mochi-loop-v2/phase1c_gold_summary.json")
    )
    if phase1c_path.exists():
        data = json.loads(phase1c_path.read_text())
        examples = data["armD_arc_medium_nonrunaway_examples"]
        for ex in examples:
            det = {
                "skyrl_suffix_8": {"hit": True, "onset": 1000, "period": ex["period"], "copies": max(8, ex["run_len"] // ex["period"]), "reaches_end": True},
                "skyrl_suffix_4": {"hit": True, "onset": 1000, "period": ex["period"], "copies": max(8, ex["run_len"] // ex["period"]), "reaches_end": True},
                "exact_198": {"hit": True, "onset": 1000, "period": ex["period"], "copies": 1 + ex["run_len"] // ex["period"], "reaches_end": False},
                "jais_4copy_char": {"hit": True, "onset": 4000, "period": len(ex["unit"]), "copies": 10, "reaches_end": False},
            }
            label, reason = classify_benign_vs_runaway(
                family="arc-agi-2",
                is_length_stop=False,
                cheap_115=False,
                detectors=det,
                unit_text=ex["unit"],
            )
            assert label == "benign_legitimate_repeat", f"Misclassified finished ARC grid {ex['key']}: {label}/{reason}"

    # Verify real runaways are NEVER marked benign
    prose_unit = "Wait, let me double check the equation for the steady-state concentration."
    det_long = {
        "skyrl_suffix_8": {"hit": False, "onset": None, "period": None, "copies": None, "reaches_end": False},
        "skyrl_suffix_4": {"hit": False, "onset": None, "period": None, "copies": None, "reaches_end": False},
        "exact_198": {"hit": True, "onset": 5000, "period": 2580, "copies": 4, "reaches_end": True},
        "jais_4copy_char": {"hit": False, "onset": None, "period": None, "copies": None, "reaches_end": False},
    }
    assert classify_benign_vs_runaway(family="arc-agi-2", is_length_stop=False, cheap_115=False, detectors=det_long, unit_text="[0, 0, 0]")[0] == "real_runaway_loop"
    assert classify_benign_vs_runaway(family="arc-agi-2", is_length_stop=True, cheap_115=False, detectors=det_long, unit_text="[0, 0, 0]")[0] == "real_runaway_loop"

    det_sky8_prose = {
        "skyrl_suffix_8": {"hit": True, "onset": 3000, "period": 25, "copies": 12, "reaches_end": True},
        "skyrl_suffix_4": {"hit": True, "onset": 3000, "period": 25, "copies": 12, "reaches_end": True},
        "exact_198": {"hit": True, "onset": 3000, "period": 25, "copies": 12, "reaches_end": True},
        "jais_4copy_char": {"hit": True, "onset": 9000, "period": 80, "copies": 12, "reaches_end": True},
    }
    assert classify_benign_vs_runaway(family="gpqa-diamond", is_length_stop=False, cheap_115=False, detectors=det_sky8_prose, unit_text=prose_unit)[0] == "real_runaway_loop"


def test_run_all_detectors_agreement_smoke() -> None:
    unit_text = "What about 1,2,3,4,5,6? -4. "
    resp_text = "Let's analyze the cases. " + unit_text * 12
    unit_ids = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    resp_ids = [1, 2, 3, 4, 5] + unit_ids * 12
    det = run_all_detectors(resp_ids, resp_text)
    assert det["skyrl_suffix_8"]["hit"] is True
    assert det["skyrl_suffix_4"]["hit"] is True
    assert det["exact_198"]["hit"] is True
    assert det["jais_4copy_char"]["hit"] is True
    assert det["skyrl_suffix_8"]["onset"] == det["exact_198"]["onset"] == 5 + 9
