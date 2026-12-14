# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report aggregate selected-action score agreement at matching histories. Requires private study access."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations, product

import numpy as np
from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import run_records_root
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3


def read(name: str, path: str, uid: str):
    """Group eight policy-step-one generations per matching prompt and request configuration."""
    a = read_stored_skyrl_attempt(path)
    assert a.attempt_id == uid and a.config["skyrl"]["trainer"]["strategy"] == "levanter"
    groups = defaultdict(list)
    for rec in iter_rollouts(run_records_root(a.config["artifacts"]["export_root"]), attempt_id=uid):
        item = rec.attempt
        if item.phase != "train" or item.policy_step != 1:
            continue
        (c,) = [m.generation for conv in rec.conversations for m in conv.messages if m.generation is not None]
        assert c.prompt_token_ids and c.response_token_ids and c.logprobs and set(c.response_policy_steps) == {1}
        assert len(c.logprobs) == len(c.response_token_ids) and np.isfinite(c.logprobs).all() and max(c.logprobs) < 1e-5
        assert not item.retry_index
        key = hashlib.sha256(
            json.dumps(
                (item.task_id, c.prompt_token_ids, json.loads(item.sampling_json), json.loads(c.request_options_json)),
                sort_keys=True,
            ).encode()
        ).digest()
        groups[key].append((np.asarray(c.response_token_ids), np.asarray(c.logprobs, dtype=np.float64)))
    print("GROUPS", name, len(groups), sum(map(len, groups.values())), flush=True)
    assert len(groups) == 32 and all(len(v) == 8 for v in groups.values())
    return groups


def pair(a, b):
    x, p = a
    y, q = b
    n = min(len(x), len(y))
    mismatch = np.flatnonzero(x[:n] != y[:n])
    k = int(mismatch[0]) if len(mismatch) else n
    reach = min(k + 1, n)
    # Include the first disagreement in the denominator. For independent actions under
    # two correct probability laws, agreement minus mean selected probability has
    # expectation -0.5 times the squared L2 distance between the laws at this history.
    return k, np.abs(p[:k] - q[:k]), np.exp(p[:reach]), np.exp(q[:reach]), int(k == len(x) == len(y))


def compare(left, right):
    assert left.keys() == right.keys()
    by_prompt = []
    gaps = []
    prefixes = []
    exact = 0
    for key in sorted(left):
        pairs = combinations(left[key], 2) if left is right else product(left[key], right[key])
        rows = np.zeros((3, 4))
        for a, b in pairs:
            k, g, p, q, match = pair(a, b)
            exact += match
            prefixes.append(k)
            gaps.extend(g)
            for index, (lo, hi) in enumerate(((0, 1), (1, 5), (5, None))):
                u, v = p[lo:hi], q[lo:hi]
                rows[index] += np.array([len(u), len(g[lo:hi]), u.sum(), v.sum()])
        by_prompt.append(rows)
    totals = np.sum(by_prompt, axis=0)
    rng = np.random.default_rng(1918)
    boot = np.asarray(by_prompt)[rng.integers(len(by_prompt), size=(4000, len(by_prompt)))].sum(axis=1)
    diagnostic = []
    for i, (n, m, u, v) in enumerate(totals):
        r, s, t, w = boot[:, i, :].T
        assert n > 0
        ci = np.percentile(((s - 0.5 * (t + w)) / np.maximum(1, r))[r > 0], [2.5, 97.5])
        diagnostic.append([int(n), *[round(z, 5) for z in (m / n, u / n, v / n, (m - 0.5 * (u + v)) / n, *ci)]])
    return dict(
        pairs=len(prefixes),
        exact=exact,
        common=len(gaps),
        prefix=np.percentile(prefixes, [50, 95, 99]).tolist(),
        logp_gap=np.percentile(gaps, [50, 95, 99]).tolist(),
        calibration=diagnostic,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arms = ("pilot", "plain", "ds4")
    for arm in arms:
        parser.add_argument("--" + arm, nargs=2, metavar=("RUN_ROOT", "ATTEMPT_ID"), required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    groups = {name: read(name, *getattr(args, name)) for name in arms}
    for name, data in groups.items():
        print("WITHIN", name, json.dumps(compare(data, data)), flush=True)
    for left, right in combinations(groups, 2):
        print("BETWEEN", left, right, json.dumps(compare(groups[left], groups[right])), flush=True)
