# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate repeated-prefix controls on already collected first tokens. No request changes."""

import math
from statistics import mean

import numpy as np

from .val_checks import GATES, overlap, plan, regime, summary


def paired(trajectories, gaps, arm, indices, other_arm, peers):
    """Hold the focal draw's selected token and teacher anchor fixed across four score tables."""
    rows = []
    for i, j in zip(indices, peers, strict=True):
        a, b = trajectories[arm][i], trajectories[other_arm][j]
        ref, peer = gaps[arm][i][0].first, gaps[other_arm][j][0].first
        token, alt = a.tokens[0], ref.anchor
        tables = a.scores[0], ref.scores, b.scores[0], peer.scores
        if any(token not in scores or alt not in scores for scores in tables):
            continue
        g, t, h, u = [scores[token] - scores[alt] for scores in tables]
        # Same temperature and stop filter by construction. Compare in raw-logit units.
        g *= ref.temperature
        h *= peer.temperature
        rows.append(
            dict(
                generation_teacher=abs(g - t),
                generation_repeat=abs(g - h),
                teacher_repeat=abs(t - u),
                generation_route_overlap=overlap(a.routes[0], b.routes[0]),
                teacher_route_overlap=overlap(ref.route, peer.route),
            )
        )
    if not rows:
        return dict(n=0, missing=len(indices))
    averages = {k: mean(r[k] for r in rows) for k in rows[0]}
    return dict(n=len(rows), missing=len(indices) - len(rows), **averages)


def prefill_diagnostic(trajectories, gaps):
    """Report aggregate-only descriptive controls, separate from the original gates."""
    draws = plan()
    result = {}
    for arm, other in (("tp1", "tp1ds4"), ("tp1ds4", "tp1")):
        seqs = trajectories[arm]
        points = [row[0] for row in gaps[arm]]
        regimes = {}
        for name in ("train", "eval", "unit_temperature"):
            by_group = [[d.ordinal for d in draws if d.group == group and regime(d) == name] for group in range(16)]
            indices = [i for group in by_group for i in group]
            # A cyclic neighbor has the same prompt and sampler settings but a different seed.
            peers = [j for group in by_group for j in group[1:] + group[:1]]
            unscaled, pair_changes = [], []
            for i in indices:
                ref = points[i].first
                token = seqs[i].tokens[0]
                scores = seqs[i].scores[0]
                g = scores[token] - scores[ref.anchor]
                t = ref.scores[token] - ref.scores[ref.anchor]
                unscaled.append(abs(g - t))
                # Conditional on this two-token set only. No tail-mass reconstruction.
                pair_changes.append(abs(0.5 * (math.tanh(g / 2) - math.tanh(t / (2 * ref.temperature)))))
            regimes[name] = dict(
                original=summary([points[i] for i in indices]),
                mean_odds_without_teacher_temperature=mean(unscaled),
                mean_pair_probability_change=mean(pair_changes),
                repeat=paired(trajectories, gaps, arm, indices, arm, peers),
                cross_arm=paired(trajectories, gaps, arm, indices, other, indices),
            )
        group_means = [mean(points[d.ordinal].odds for d in draws if d.group == group) for group in range(16)]
        overlap_by_layer = np.mean(
            [
                (seq.routes[0, :, :, None] == point.first.route[:, None, :]).any(axis=-1)
                for seq, point in zip(seqs, points, strict=True)
            ],
            axis=(0, 2),
        )
        result[arm] = dict(
            regimes=regimes,
            contexts_over_mean_gate=sum(1 for value in group_means if value > GATES["mean_odds"]),
            smallest_mean_after_one_context_removed=(sum(group_means) - max(group_means)) / (len(group_means) - 1),
            route_overlap_by_layer=overlap_by_layer.tolist(),
        )
    return result
