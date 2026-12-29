# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Side-by-side 3-detector suite for #203 loop corpus collection:

1. SkyRL suffix detector (exact port of
   vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/loop_detection.py::detect_tail_loop):
   Exact periodic suffix at the tail of response_ids (min_occurrences=8 strict and 4 default,
   max_period_tokens=512, tail_tokens=4096). Emits both proto_start (copy 0) and onset (copy 1).
2. #198 exact-period detector (loop_onset.py::detect_strict_loop):
   Exact repeating token block anywhere in response_ids spanning primitive periods 1..8,192 tokens
   (covering <=64, 65..2,048, and >2,048 global-attention periods).
3. Jais-3 4-copy character detector (1..1,024-char primitive periods):
   Exact 4 consecutive copies of any character period P in [1, 1024] anywhere in response text.
   Uses direct vectorized NumPy scan for P in [1, 64] and stride-1 16-gram 64-bit hashing
   for P in [65, 1024] so ZERO periods are missed (fixing the stride-4 bug in v0).
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from loop_onset import _maximal_true_runs, _primitive_period, detect_strict_loop


@dataclass(frozen=True)
class DetectorHit:
    hit: bool
    onset: int | None  # start of copy 1 (first repeated element); equals proto_start + period
    proto_start: int | None  # start of copy 0 (prototype block)
    period: int | None
    copies: int | None = None
    reaches_end: bool = False


def detect_skyrl_suffix(
    response_ids: Sequence[int],
    *,
    max_period_tokens: int = 512,
    tail_tokens: int = 4096,
    minimum_occurrences: int = 8,
) -> DetectorHit:
    """Exact port of SkyRL's detect_tail_loop on a single response_ids sequence."""
    n = len(response_ids)
    if n < minimum_occurrences:
        return DetectorHit(False, None, None, None)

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
        return DetectorHit(False, None, None, None)

    periodic_start = n - period * minimum_occurrences
    while periodic_start > 0 and response_ids[periodic_start - 1] == response_ids[periodic_start - 1 + period]:
        periodic_start -= 1
    copies = (n - periodic_start) // period
    return DetectorHit(
        hit=True,
        onset=periodic_start + period,
        proto_start=periodic_start,
        period=period,
        copies=copies,
        reaches_end=True,
    )


def _candidate_char_periods_via_hash(
    arr: np.ndarray,
    *,
    min_period: int,
    max_period: int,
    anchor_gram: int = 16,
    min_hits: int = 8,
) -> list[int]:
    """Find all candidate character periods in [min_period, max_period] via stride-1 64-bit hashing."""
    n = int(arr.size)
    m = n - anchor_gram + 1
    if m < 2:
        return []
    with np.errstate(over="ignore"):
        h = np.zeros(m, dtype=np.uint64)
        mult = np.uint64(1_000_003)
        bias = np.uint64(17)
        for offset in range(anchor_gram):
            h = h * mult + (arr[offset : offset + m].astype(np.uint64) + bias)
    order = np.argsort(h, kind="mergesort")
    sh = h[order]

    # Check both lag-1 and lag-2 equal-hash gaps so even adversarial internal duplicate 16-grams
    # inside a primitive period cannot hide the true period P.
    candidates: set[int] = set()
    for lag in (1, 2):
        if m <= lag:
            continue
        same = sh[lag:] == sh[:-lag]
        if not same.any():
            continue
        diffs = order[lag:][same] - order[:-lag][same]
        in_range = diffs[(diffs >= min_period) & (diffs <= max_period)]
        if in_range.size == 0:
            continue
        uniq, counts = np.unique(in_range, return_counts=True)
        candidates.update(uniq[counts >= min_hits].tolist())
    return sorted(candidates)


def detect_jais_4copy_char(
    text: str,
    *,
    max_period_chars: int = 1024,
    min_copies: int = 4,
    min_short_run_chars: int = 32,
    direct_max_period: int = 64,
) -> DetectorHit:
    """Exact Jais-3 style 4-copy character-period detector over all periods 1..1,024 chars.

    For every period P in [1, max_period_chars], checks for at least `min_copies` consecutive
    copies of a primitive P-char substring (`(min_copies - 1) * P` consecutive matches after the
    prototype). Short periods P <= 10 additionally require `min_short_run_chars` total repeated
    characters (default 32) so trivial punctuation/indent runs like `'    '` or `'----'` do not
    trigger false positives.
    """
    n = len(text)
    if n < min_short_run_chars:
        return DetectorHit(False, None, None, None)

    # Exact Unicode codepoint array (1 codepoint == 1 Python str index).
    arr = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    eff_max_p = min(max_period_chars, n // min_copies)
    if eff_max_p < 1:
        return DetectorHit(False, None, None, None)

    candidates: list[int] = list(range(1, min(direct_max_period, eff_max_p) + 1))
    if eff_max_p > direct_max_period:
        candidates.extend(
            _candidate_char_periods_via_hash(
                arr,
                min_period=direct_max_period + 1,
                max_period=eff_max_p,
                anchor_gram=16,
                min_hits=8,
            )
        )

    best: tuple[bool, int, int, int, int] | None = None  # (reaches_end, run_len, -period, -onset, proto_start)
    for p in candidates:
        min_total = max(min_short_run_chars, p * min_copies)
        needed_match = min_total - p
        if n < min_total:
            continue
        eq = arr[p:] == arr[:-p]
        for a, b in _maximal_true_runs(eq):
            run_len = b - a
            if run_len < needed_match:
                continue
            onset = a + p
            prim = _primitive_period(arr[onset : onset + p])
            if prim < p:
                t = onset
                while t > prim and arr[t - 1] == arr[t - 1 - prim]:
                    t -= 1
                end = onset + run_len
                while end < n and arr[end] == arr[end - prim]:
                    end += 1
                p_use = prim
                onset_use = t
                run_len_use = end - t
            else:
                p_use = p
                onset_use = onset
                run_len_use = run_len

            total_span = run_len_use + p_use
            if total_span < max(min_short_run_chars, p_use * min_copies):
                continue
            reaches_end = (onset_use + run_len_use) >= (n - 64)
            proto_start = onset_use - p_use
            key = (reaches_end, total_span, -p_use, -onset_use, proto_start)
            if best is None or key > best:
                best = key

    if best is None:
        return DetectorHit(False, None, None, None)

    reaches_end, total_span, neg_p, neg_onset, proto_start = best
    p_use = -neg_p
    onset_use = -neg_onset
    copies = total_span // p_use
    return DetectorHit(
        hit=True,
        onset=onset_use,
        proto_start=proto_start,
        period=p_use,
        copies=copies,
        reaches_end=reaches_end,
    )


def cheap_115_strict(text: str) -> bool:
    """Deterministic #115 lexical strict-loop signal (zlib tail, 8-gram distinct ratio, periodic words)."""
    raw_bytes = text.encode("utf-8", errors="replace")
    words = text.lower().split()
    n_words = len(words)
    if len(raw_bytes) >= 2048:
        tail = raw_bytes[-8192:]
        if len(zlib.compress(tail, level=6)) / len(tail) < 0.12:
            return True
    n = 8
    if n_words >= n:
        total_grams = n_words - n + 1
        seen: set[tuple[str, ...]] = set()
        last_pos: dict[tuple[str, ...], int] = {}
        active: dict[int, tuple[int, int]] = {}
        pstart = max(0, n_words - 12_000)
        max_consec = 0
        for i in range(total_grams):
            g = tuple(words[i : i + n])
            seen.add(g)
            if i >= pstart:
                prev = last_pos.get(g)
                last_pos[g] = i
                if prev is not None:
                    per = i - prev
                    if 1 <= per <= 512:
                        pi, st = active.get(per, (-2, 0))
                        st = st + 1 if pi == i - 1 else 1
                        active[per] = (i, st)
                        if st >= 3 * per:
                            rw = st + n - 1 + per
                            if rw > max_consec:
                                max_consec = rw
        if (n_words >= 64 and len(seen) / total_grams < 0.45) or max_consec >= 120:
            return True
    return False


def run_all_detectors(
    response_ids: Sequence[int],
    response_text: str,
) -> dict[str, dict[str, int | bool | None]]:
    """Run all three detectors side by side on one assistant generation."""
    sky8 = detect_skyrl_suffix(response_ids, minimum_occurrences=8)
    sky4 = detect_skyrl_suffix(response_ids, minimum_occurrences=4)
    m198 = detect_strict_loop(list(response_ids))
    jais = detect_jais_4copy_char(response_text)
    return {
        "skyrl_suffix_8": {
            "hit": sky8.hit,
            "onset": sky8.onset,
            "proto_start": sky8.proto_start,
            "period": sky8.period,
            "copies": sky8.copies,
            "reaches_end": sky8.reaches_end,
        },
        "skyrl_suffix_4": {
            "hit": sky4.hit,
            "onset": sky4.onset,
            "proto_start": sky4.proto_start,
            "period": sky4.period,
            "copies": sky4.copies,
            "reaches_end": sky4.reaches_end,
        },
        "exact_198": {
            "hit": m198 is not None,
            "onset": int(m198.onset_resp) if m198 is not None else None,
            "proto_start": int(m198.proto_start_resp) if m198 is not None else None,
            "period": int(m198.period) if m198 is not None else None,
            "copies": int(1 + m198.run_len // max(1, m198.period)) if m198 is not None else None,
            "reaches_end": bool(m198.reaches_end) if m198 is not None else False,
        },
        "jais_4copy_char": {
            "hit": jais.hit,
            "onset": jais.onset,
            "proto_start": jais.proto_start,
            "period": jais.period,
            "copies": jais.copies,
            "reaches_end": jais.reaches_end,
        },
    }
