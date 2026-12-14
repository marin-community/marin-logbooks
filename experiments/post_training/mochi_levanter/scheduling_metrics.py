# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Loss-token counts and drift in the optimizer's original response coordinates."""

import math

import numpy as np

from experiments.post_training.mochi_levanter.replay_online import OnlineBatch


def response_statistics(batch: OnlineBatch, actions: np.ndarray, uids: tuple[str, ...]) -> list[dict]:
    """Keep separate counts for the PPO surrogate and the capped behavior correction."""
    offset = 0
    rows = []
    for uid, row, ages in zip(uids, batch.rows, batch.staleness, strict=True):
        valid = row.loss_mask > 0
        n = int(valid.sum())
        current = actions[offset : offset + n].astype(np.float64)
        offset += n
        assert row.rollout_logprobs is not None and row.advantages is not None
        behavior = row.rollout_logprobs[valid].astype(np.float64)
        old = current if row.old_logprobs is None else row.old_logprobs[valid]
        delta = current - behavior
        adv = row.advantages[valid]
        ppo = ((current - old > math.log(1.2)) & (adv > 0)) | ((current - old < math.log(0.8)) & (adv < 0))
        capped = old - behavior > math.log(2)
        loss_age = ages[valid]
        bins = {}
        for age in np.unique(loss_age):
            subset = loss_age == age
            bins[int(age)] = [
                int(subset.sum()),
                int(capped[subset].sum()),
                int(ppo[subset].sum()),
                float(delta[subset].sum()),
                float(np.abs(delta[subset]).sum()),
                int(np.count_nonzero(adv[subset])),
            ]
        rows.append(dict(uid=uid, length=len(ages), bins=bins))
    if offset != len(actions):
        raise ValueError("learner scores do not match the loss mask")
    return rows
