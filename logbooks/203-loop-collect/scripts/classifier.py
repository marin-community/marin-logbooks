# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Benign legitimate repetition vs. real runaway loop classifier, calibrated on the 56 finished ARC grids.

Calibration reference: #203 Phase 1C (phase1c_gold_summary.json / phase1b_summary.json):
- In Arm D across 560 paired trials, 56/171 exact-repeat hits were benign finished ARC-AGI-2 grids:
  * 42 short (P <= 64) finished cleanly (!length_stop, !cheap_115), 29/42 in gold >= 2x;
  * 14 medium (P = 67..90, 3 tok/cell * 24..30 cols) finished cleanly (!length_stop, !cheap_115),
    with up to 16 repeated rows (run_len up to 1,356 tokens);
- All 58 long-period (P > 2,048) hits and all 25 ARC runaway hits (6 short + 19 medium) hit
  length_stop or cheap_115 and had 0/19 gold matches on medium runaways.
"""

from __future__ import annotations

from typing import Any

GRID_CHARS = frozenset("0123456789[],. \n\t|:-")
TABLE_BOILERPLATE_CHARS = frozenset("-|+=_*:~`# \n\t")


def period_bucket(period_tok: int | None) -> str:
    """Bucket canonical token period into <=64, 65..2048, >2048, or char_only."""
    if period_tok is None or period_tok <= 0:
        return "char_only"
    if period_tok <= 64:
        return "le_64"
    if period_tok <= 2048:
        return "65_2048"
    return "gt_2048"


def _char_fraction(text: str, charset: frozenset[str]) -> float:
    if not text:
        return 0.0
    return sum(1 for c in text if c in charset) / len(text)


def is_finished_grid_or_matrix(
    family: str,
    is_length_stop: bool,
    cheap_115: bool,
    unit_text: str,
    period_tok: int | None,
    copies: int | None,
) -> bool:
    """Whether a clean-finishing repeat matches the 56 finished ARC-AGI-2 grid profile."""
    if is_length_stop or cheap_115:
        return False
    if period_tok is not None and period_tok > 256:
        return False
    if copies is not None and copies > 35:
        return False
    grid_frac = _char_fraction(unit_text, GRID_CHARS)
    if "arc" in family.lower() and grid_frac >= 0.70:
        return True
    return grid_frac >= 0.88 and any(ch.isdigit() for ch in unit_text)


def classify_benign_vs_runaway(
    *,
    family: str,
    is_length_stop: bool,
    cheap_115: bool,
    detectors: dict[str, Any],
    unit_text: str,
) -> tuple[str, str]:
    """Classify a detector hit as ('real_runaway_loop' | 'benign_legitimate_repeat', reason)."""
    sky8 = detectors["skyrl_suffix_8"]
    e198 = detectors["exact_198"]
    jais = detectors["jais_4copy_char"]

    period_tok: int | None = None
    copies: int | None = None
    if e198["hit"]:
        period_tok = int(e198["period"])
        copies = int(e198["copies"] or 0)
    elif sky8["hit"]:
        period_tok = int(sky8["period"])
        copies = int(sky8["copies"] or 0)

    # 1. Any hit accompanied by length-cap truncation is a real runaway loop.
    if is_length_stop:
        return "real_runaway_loop", "length_stop_with_repeat"

    # 2. Any >2,048-token exact period is always a real global-attention runaway.
    if e198["hit"] and (e198["period"] or 0) > 2048:
        return "real_runaway_loop", "long_period_gt2048"

    # 3. Deterministic #115 lexical strict loop (tail zlib < 0.12 / 8-gram distinct < 0.45 / >=120-word periodic run).
    if cheap_115:
        return "real_runaway_loop", "cheap_115_strict"

    # 4. Calibrated benign grid/matrix outputs (56 finished ARC-AGI-2 grids: <=30x30 rows,
    #    clean stop, not cheap_115; checked BEFORE sky8/copies>=5 because a finished ARC grid
    #    printed as the final answer can legitimately end on 8..30 repeated rows).
    if is_finished_grid_or_matrix(family, is_length_stop, cheap_115, unit_text, period_tok, copies):
        return "benign_legitimate_repeat", "finished_grid_or_matrix"

    # 5. Pure markdown/ASCII rule dividers or table borders on cleanly finished outputs.
    if not is_length_stop and _char_fraction(unit_text, TABLE_BOILERPLATE_CHARS) >= 0.90:
        if not sky8["hit"] or (sky8["period"] or 0) <= 8:
            return "benign_legitimate_repeat", "finished_markdown_or_table_border"

    # 6. Sustained 8-copy periodic suffix at the tail on non-grid text -> real runaway.
    if sky8["hit"]:
        return "real_runaway_loop", "skyrl_8copy_tail"

    # 7. Exact token repeat reaching the end of generation on non-grid text -> real runaway.
    if e198["hit"] and e198.get("reaches_end"):
        return "real_runaway_loop", "tail_exact_repeat"

    # 8. Sustained mid-trace exact repeat (>=5 total copies of >=8 tokens) -> escaped real loop.
    if e198["hit"] and (e198["copies"] or 0) >= 5 and (e198["period"] or 0) >= 8:
        return "real_runaway_loop", "sustained_exact_repeat_5x"

    # 9. Character-only 4-copy repeat or low-copy finished repeat -> benign structured repetition.
    if jais["hit"] and not e198["hit"]:
        return "benign_legitimate_repeat", "finished_char_repeat_only"
    return "benign_legitimate_repeat", "finished_low_copy_repeat"
