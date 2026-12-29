# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Side-by-side 3-detector suite for Item 7 (DIRECTIVE-1229-1000 / #208 Comment 5):

1. SkyRL suffix detector (`detect_tail_loop` from vendor/skyrl/.../loop_detection.py):
   Exact periodic suffix at the tail of response_ids (min_occurrences=8 or configurable 4,
   max_period_tokens=512, tail_tokens=4096).
2. #198 exact-period detector (`detect_strict_loop` from loop_onset.py):
   Exact repeating token block anywhere in response_ids spanning periods 1..4,096+ tokens
   (including >2,048 global-attention periods).
3. Jais-3 4-copy character detector (arXiv:2611.10224 §5.3):
   Exact 4 consecutive copies of any substring of character period P in [1, 1024]
   anywhere in the response text (fast O(N) rolling-check / suffix-scan implementation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from loop_onset import detect_strict_loop


@dataclass(frozen=True)
class DetectorHit:
    hit: bool
    onset: int | None
    period: int | None
    copies: int | None = None


def detect_skyrl_suffix(
    response_ids: Sequence[int],
    *,
    max_period_tokens: int = 512,
    tail_tokens: int = 4096,
    minimum_occurrences: int = 8,
) -> DetectorHit:
    """Exact port of SkyRL's detect_tail_loop (all response tokens trainable)."""
    if not response_ids:
        return DetectorHit(False, None, None)
    tail = response_ids[-tail_tokens:]
    max_period = min(max_period_tokens, len(tail) // minimum_occurrences)
    period = next(
        (
            cand
            for cand in range(1, max_period + 1)
            if all(
                tail[-off] == tail[-off - cand]
                for off in range(1, cand * (minimum_occurrences - 1) + 1)
            )
        ),
        None,
    )
    if period is None:
        return DetectorHit(False, None, None)
    periodic_start = len(response_ids) - period * minimum_occurrences
    while periodic_start > 0 and response_ids[periodic_start - 1] == response_ids[periodic_start - 1 + period]:
        periodic_start -= 1
    copies = (len(response_ids) - periodic_start) // period
    return DetectorHit(True, periodic_start, period, copies)


def detect_jais_4copy_char(
    text: str,
    *,
    min_period_chars: int = 8,
    max_period_chars: int = 1024,
    min_copies: int = 4,
) -> DetectorHit:
    """Jais-3 style 4-copy character-period detector (periods 1..1,024 chars, fast anchor scan).

    Also checks ultra-short periods (1..7 chars) requiring at least 32 repeated chars so single
    punctuation runs like '....' don't trigger false positives.
    """
    n = len(text)
    if n < 32:
        return DetectorHit(False, None, None)

    # Fast check for periods 1..7 chars (require >= 32 consecutive repeated chars)
    for p in range(1, min(min_period_chars, max_period_chars + 1)):
        req = max(32, p * min_copies)
        run = 0
        for i in range(p, n):
            if text[i] == text[i - p]:
                run += 1
                if run >= req - p:
                    start = i - run
                    return DetectorHit(True, start, p, (run + p) // p)
            else:
                run = 0

    # Anchor-based exact scan for periods 8..1024 chars using 8-char anchors
    k = 8
    last_seen: dict[str, int] = {}
    # Store recent positions per 8-gram; any 4-copy repeat of period p in [8, 1024]
    # MUST repeat the same 8-gram at distance p, 2p, 3p!
    for i in range(0, n - k + 1, 4):
        gram = text[i : i + k]
        prev = last_seen.get(gram)
        last_seen[gram] = i
        if prev is None:
            continue
        p = i - prev
        if not (min_period_chars <= p <= max_period_chars):
            continue
        # Check if 4 consecutive copies of period p exist around prev
        if prev + p * min_copies > n:
            continue
        unit = text[prev : prev + p]
        if text[prev : prev + p * min_copies] == unit * min_copies:
            # Backtrack start
            start = prev
            while start > 0 and text[start - 1] == text[start - 1 + p]:
                start -= 1
            # Count total copies
            end = start + p * min_copies
            while end < n and text[end] == text[end - p]:
                end += 1
            return DetectorHit(True, start, p, (end - start) // p)
    return DetectorHit(False, None, None)


def run_all_detectors(response_ids: Sequence[int], response_text: str) -> dict[str, dict[str, int | bool | None]]:
    """Run all three detectors side by side on one generation."""
    sky8 = detect_skyrl_suffix(response_ids, minimum_occurrences=8)
    sky4 = detect_skyrl_suffix(response_ids, minimum_occurrences=4)
    m198 = detect_strict_loop(list(response_ids))
    jais = detect_jais_4copy_char(response_text)
    return {
        "skyrl_suffix_8": {"hit": sky8.hit, "onset": sky8.onset, "period": sky8.period, "copies": sky8.copies},
        "skyrl_suffix_4": {"hit": sky4.hit, "onset": sky4.onset, "period": sky4.period, "copies": sky4.copies},
        "exact_198": {
            "hit": m198 is not None,
            "onset": int(m198.onset_resp) if m198 is not None else None,
            "period": int(m198.period) if m198 is not None else None,
            "copies": int(m198.run_len // max(1, m198.period)) if m198 is not None else None,
        },
        "jais_4copy_char": {"hit": jais.hit, "onset": jais.onset, "period": jais.period, "copies": jais.copies},
    }
