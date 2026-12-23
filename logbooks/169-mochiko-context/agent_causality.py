# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded suffix-perturbation diagnostic for the AgenticBPB adaptation.

Like SWE-PreTrain's no-added-BOS check, change four suffixes each on full
and half-plus-one windows. Sample prefix positions including every cut and
compare their complete FP32 logit vectors. This uses NumPy's random stream
and covers fewer positions than the official all-prefix check.
"""

from typing import Protocol

import numpy as np

_TOLERANCE = 1e-3
_MAX_WINDOW = 65536
_CUTS = 4
_ROWS_PER_CUT = 8


class CausalScorer(Protocol):
    def causal_logits(self, tokens: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Return [batch, positions, vocab] logits after processing the entire input."""
        ...


def check_causality(scorer: CausalScorer, ids: np.ndarray, cap: int, devices: int) -> dict:
    """Probe the longest tokenized session at this cap. Use the mesh size for Mochiko and 1 for Qwen."""
    ids = np.asarray(ids, dtype=np.int32)
    length = min(cap, ids.size, _MAX_WINDOW)
    if ids.ndim != 1 or length < 4 or devices < 1:
        raise ValueError("Expected one session, a window of at least four tokens and a positive batch size")
    rng = np.random.default_rng(0)
    checks = []
    for size in sorted({length, max(4, length // 2 + 1)}, reverse=True):
        start = int(rng.integers(len(ids) - size + 1))
        window = ids[start : start + size]
        cuts = rng.integers(size - 1, size=_CUTS)
        # Share the union of sampled positions so one reference forward serves all four cuts.
        positions = np.linspace(0, cuts, _ROWS_PER_CUT, dtype=np.int32).ravel()
        indices = np.tile(positions, (devices, 1))
        inputs = np.tile(window, (devices, 1))
        reference = scorer.causal_logits(inputs, indices)
        if reference.ndim != 3 or reference.shape[:2] != indices.shape or not np.isfinite(reference).all():
            raise ValueError("Expected finite vocabulary logits at every probe position")
        for offset in range(0, _CUTS, devices):
            batch = cuts[offset : offset + devices]
            inputs[:] = window
            for row, cut in enumerate(batch):
                tail = inputs[row, cut + 1 :]
                tail[:] = rng.choice(ids, size=len(tail))
                # Force a change immediately after the cut to expose one-token lookahead.
                if tail[0] == window[cut + 1]:
                    alternatives = ids[ids != tail[0]]
                    tail[0] = alternatives[0] if len(alternatives) else int(tail[0] == 0)
            changed = scorer.causal_logits(inputs, indices)
            if changed.shape != reference.shape or not np.isfinite(changed).all():
                raise ValueError("Invalid perturbed vocabulary logits")
            for row, cut in enumerate(batch):
                prefix = positions <= cut
                diff = float(np.max(np.abs(reference[row, prefix] - changed[row, prefix])))
                rows = len(np.unique(positions[prefix]))
                checks.append(dict(T=size, start=start, p=int(cut), rows=rows, max_diff=diff))
    worst = max(check["max_diff"] for check in checks)
    return {"ok": worst <= _TOLERANCE, "max_diff": worst, "tol": _TOLERANCE, "checks": checks}
