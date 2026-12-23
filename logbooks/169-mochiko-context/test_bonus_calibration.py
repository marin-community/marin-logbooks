# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
from dataclasses import asdict

import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from . import bonus_features
from .bonus_calibration import FEATURES, Gate, calibrate, combine, extract, fit, replay
from .bonus_features import Evidence
from .bonus_model import initial
from .calibrated_bonus import RECIPE, load, predict
from .native import TOKENIZER_REVISION
from .sparse_bonus import save_head
from .testing_native import TinyScorer


def test_replay_aligns_continuation_without_counting_its_grams():
    ids = np.array([[9, 9, 9, 1, 2, 3, 1, 2, 3, 1, 22, 23, 24, 25]], np.int32)
    positions = np.array([[9, 10, 11, 12, 0]], np.int32)
    recent, at, rate = replay(ids, positions, offset=6)
    np.testing.assert_array_equal(recent, [[1, 2, 3, 1, 2, 3, 1, 22, 23, 24, 0]])
    np.testing.assert_array_equal(at, [[6, 7, 8, 9, 0]])
    np.testing.assert_allclose(rate, [2 / 5])
    ids[:, 10:] = 3
    np.testing.assert_array_equal(replay(ids, positions, offset=6)[2], rate)
    with pytest.raises(ValueError, match="contiguous"):
        replay(ids, np.array([[9, 11, 0]]), offset=6)


def test_calibration_removes_only_the_harmful_head_in_each_bin():
    # Targets in the lower bin favor contrast. In the higher bin they favor control.
    lp = np.log(np.array([[0.5, 0.9, 0.1], [0.5, 0.1, 0.9]]))
    logps = np.repeat(lp[:, None, :], 12, axis=1)
    rate = np.array([0.1, 0.8])
    gate = calibrate(0.3, rate, logps, np.ones((2, 12)))
    assert gate.low == (1.0, 0.0)
    assert gate.high == (0.0, 1.0)
    mixed, _ = combine(gate, rate, logps, None)
    np.testing.assert_array_equal(mixed[0, :, 4], logps[0, :, 0])
    np.testing.assert_array_equal(mixed[1, :, 3], logps[1, :, 0])
    np.testing.assert_allclose(mixed[0, :, 3], logps[0, :, 1])
    np.testing.assert_allclose(mixed[1, :, 4], logps[1, :, 2])


def test_mixtures_normalize_every_policy_on_all_labels():
    rng = np.random.default_rng(19)
    lp = log_softmax(rng.normal(size=(2, 13, 4)), axis=1)
    conditional = log_softmax(rng.normal(size=(2, 13, 4, 6)), axis=1)
    rate = np.array([0.1, 0.9])
    gate = Gate(0.5, (0.25, 0.8), (0.75, 0.02))
    scores, changes = combine(gate, rate, lp, lp[..., None] - conditional)
    assert changes is not None
    posterior = np.exp(scores[..., None] - changes)
    np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1, atol=1e-12, rtol=1e-12)
    want = 0.75 * np.exp(conditional[0, :, 0]) + 0.25 * np.exp(conditional[0, :, 1])
    np.testing.assert_allclose(posterior[0, :, 3], want, atol=1e-12, rtol=1e-12)


def test_diagnostics_do_not_affect_heads_or_gate():
    n, length = 24, 512
    native = np.full((n, length), -np.log(2))
    hit = np.zeros((n, length, 2, 1), bool)
    hit[:, ::2] = True
    features = np.zeros((*hit.shape, FEATURES), np.float32)
    features[:, :, 0, 0, 10] = np.where(hit[:, :, 0, 0], 1, -1)
    evidence = Evidence(features, np.full(hit.shape, 0.5, np.float32), hit)
    rate = np.tile([0.05, 0.8], n // 2)
    weights = np.ones_like(native, dtype=np.float32)
    params, gate, report = fit(native, evidence, rate, weights)
    assert report["all_rows"]["nats_change"]["calibrated"] < -0.05
    assert report["all_rows"]["nats_change"]["calibrated_control"] >= -1e-6
    hit[-3:] = ~hit[-3:]
    alternative, revised, other = fit(native, evidence, rate, weights)
    assert other["all_rows"]["nats_change"]["calibrated"] > 0
    assert revised == gate
    for a, b in zip(params, alternative, strict=True):
        np.testing.assert_array_equal(a, b)

    metadata = dict(recipe=RECIPE, gate=asdict(gate), model={"tokenizer_revision": TOKENIZER_REVISION})
    blob = save_head(params, metadata)
    digest = hashlib.sha256(blob).hexdigest()
    _, stored, _ = load(blob, digest)
    assert stored == gate
    with pytest.raises(ValueError, match="archive changed"):
        load(blob + b"changed", digest)


@pytest.mark.timeout(180)
def test_native_calibration_preserves_candidate_support_and_causal_prefix():
    scorer = TinyScorer()
    tokens = np.array([[1, 2, 2, 3, 4, 5, 8, 7, 2, 3, 1, 9, 4, 3, 7, 6]] * scorer.mesh.size, np.int32)
    pos = np.array([[8, 9, 10, 0]] * len(tokens), np.int32)
    labels = np.take_along_axis(tokens, pos + 1, axis=1)
    inputs = (tokens, pos, labels)
    kwargs = dict(offset=4, guard=3, policy=True)
    native, x, policy, rate = extract(scorer, *inputs, **kwargs)
    ref, old, original = bonus_features.extract(scorer, *inputs, guard=3, policy=True)
    assert policy is not None and original is not None
    np.testing.assert_array_equal(native, ref)
    for arm in range(2):
        np.testing.assert_array_equal(x.hit[:, :, arm], old.hit[:, :, 0])
        np.testing.assert_array_equal(x.probability[:, :, arm], old.probability[:, :, 0])
        np.testing.assert_allclose(x.features[:, :, arm, :, :10], old.features[:, :, 0], atol=1e-6)
        np.testing.assert_array_equal(policy.probability[..., arm, :], original.probability[..., 0, :])
    np.testing.assert_array_equal(x.features[:, :, 1, :, 10:], 0)

    local, at, _ = replay(tokens, pos, offset=4)
    short = scorer.score(local, at, labels)
    p = softmax(scorer.causal_logits(tokens, pos).astype(np.float64), axis=-1)
    q = softmax(scorer.causal_logits(local, at).astype(np.float64), axis=-1)
    hit = x.hit[0, 0, 0]
    assert hit.sum() == 1
    extra = x.features[0, 0, 0, hit, 10:][0]
    np.testing.assert_allclose(extra[0], 0.5 * (native[0, 0] - short[0, 0]), atol=2e-6)
    np.testing.assert_allclose(extra[-1], 0.5 * np.abs(p[0, 0] - q[0, 0]).sum(), atol=2e-6)

    changed = tokens.copy()
    changed[:, 9:] += 17
    _, other, later, new_rate = extract(scorer, changed, pos, labels + 17, **kwargs)
    assert later is not None
    np.testing.assert_array_equal(rate, new_rate)
    np.testing.assert_array_equal(x.features[:, 0], other.features[:, 0])
    np.testing.assert_array_equal(policy.probability[:, 0], later.probability[:, 0])
    assert not other.hit[:, 0].any()

    active = initial(FEATURES)._replace(intercept=np.ones((2, 1), np.float32))
    scores, _ = predict(scorer, active, Gate(0.5, (1, 1), (1, 1)), inputs, policy=False)
    np.testing.assert_array_equal(scores, np.repeat(native[..., None], 5, axis=-1))
