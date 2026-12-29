# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Exact token-level strict-loop onset and primitive-period detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class StrictLoopMatch:
    """Exact verbatim periodic loop inside a response token sequence."""

    onset_resp: int  # index in response_ids where the first repeat begins: ids[t] == ids[t - period]
    period: int  # primitive period in tokens (>= 1)
    run_len: int  # consecutive exact-matching tokens starting at onset_resp
    n_repeats: float  # run_len / period (repeats AFTER the initial prototype block; total copies = 1 + n_repeats)
    reaches_end: bool  # whether onset_resp + run_len reaches within 32 tokens of sequence end
    proto_start_resp: int  # onset_resp - period (start of the 0th prototype block)

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def _maximal_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return all maximal [start, end) spans of True in a 1D boolean array."""
    if mask.size == 0 or not mask.any():
        return []
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _primitive_period(unit: np.ndarray) -> int:
    """Smallest positive period p dividing `unit` exactly (KMP prefix function)."""
    n = int(unit.size)
    if n <= 1:
        return n
    pi = [0] * n
    k = 0
    for i in range(1, n):
        while k > 0 and int(unit[i]) != int(unit[k]):
            k = pi[k - 1]
        if int(unit[i]) == int(unit[k]):
            k += 1
        pi[i] = k
    p = n - pi[-1]
    return p if (p > 0 and n % p == 0) else n


def _candidate_periods_via_hash(
    arr: np.ndarray,
    *,
    min_period: int,
    max_period: int,
    anchor_gram: int = 8,
    min_hits: int = 8,
) -> list[int]:
    """Find all candidate periods in [min_period, max_period] via stride-1 64-bit n-gram hashing."""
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
    # mergesort preserves original position order among equal hashes, so adjacent equal hashes
    # give the exact consecutive-occurrence gap (= primitive period inside a repeat run).
    order = np.argsort(h, kind="mergesort")
    sh = h[order]
    same = sh[1:] == sh[:-1]
    if not same.any():
        return []
    diffs = order[1:][same] - order[:-1][same]
    in_range = diffs[(diffs >= min_period) & (diffs <= max_period)]
    if in_range.size == 0:
        return []
    uniq, counts = np.unique(in_range, return_counts=True)
    return uniq[counts >= min_hits].tolist()


def detect_strict_loop(
    response_ids: list[int] | np.ndarray,
    *,
    max_period: int = 4096,
    min_repeats: float = 3.0,
    min_run_tokens: int = 64,
    direct_max_period: int = 64,
    anchor_gram: int = 8,
) -> StrictLoopMatch | None:
    """Find the primary exact verbatim strict loop in `response_ids`.

    A valid loop at period P and onset `onset_resp` satisfies:
      response_ids[t] == response_ids[t - P]  for all t in [onset_resp, onset_resp + run_len)
    with `run_len >= max(min_repeats * P, min_run_tokens)` and `P` reduced to its
    primitive period.
    """
    arr = np.asarray(response_ids, dtype=np.int64)
    n = int(arr.size)
    if n < min_run_tokens + 1:
        return None

    eff_max_p = min(max_period, max(1, (n - min_run_tokens) // 2))
    candidates: set[int] = set(range(1, min(direct_max_period, eff_max_p) + 1))

    if eff_max_p > direct_max_period and n >= anchor_gram * 2:
        min_hits = max(4, min(16, min_run_tokens - anchor_gram + 1))
        candidates.update(
            _candidate_periods_via_hash(
                arr,
                min_period=direct_max_period + 1,
                max_period=eff_max_p,
                anchor_gram=anchor_gram,
                min_hits=min_hits,
            )
        )

    valid_runs: list[StrictLoopMatch] = []
    for p in sorted(candidates):
        needed = max(int(np.ceil(min_repeats * p)), min_run_tokens)
        if n <= p + needed - 1:
            continue
        eq = arr[p:] == arr[:-p]
        for a, b in _maximal_true_runs(eq):
            run_len = b - a
            if run_len < needed:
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

            if run_len_use < max(int(np.ceil(min_repeats * p_use)), min_run_tokens):
                continue
            valid_runs.append(
                StrictLoopMatch(
                    onset_resp=onset_use,
                    period=p_use,
                    run_len=run_len_use,
                    n_repeats=round(run_len_use / p_use, 3),
                    reaches_end=(onset_use + run_len_use >= n - 32),
                    proto_start_resp=onset_use - p_use,
                )
            )

    if not valid_runs:
        return None

    dedup = {(m.onset_resp, m.period, m.run_len): m for m in valid_runs}
    runs = list(dedup.values())

    tail_runs = [r for r in runs if r.reaches_end]
    pool = tail_runs if tail_runs else runs
    max_len = max(r.run_len for r in pool)
    dominant = [r for r in pool if r.run_len >= 0.85 * max_len]
    dominant.sort(key=lambda r: (r.period, r.onset_resp, -r.run_len))
    return dominant[0]


def max_exact_periodic_run(
    response_ids: list[int] | np.ndarray,
    *,
    max_period: int = 1024,
) -> int:
    """Upper-bound check for clean controls: length of longest exact periodic repeat (>= 16 tokens)."""
    match = detect_strict_loop(
        response_ids,
        max_period=max_period,
        min_repeats=2.0,
        min_run_tokens=16,
    )
    return 0 if match is None else match.run_len
