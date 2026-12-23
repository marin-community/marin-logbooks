# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from . import conditional_bias
from .bonus_features import GUARD, NEIGHBORS, SUFFIX, Evidence, Policy, candidates, extract
from .bonus_model import BINDINGS, bonuses, fit_head, initial, predictions
from .native import TOKENIZER_REVISION
from .sparse_bonus import RECIPE, _batch, load_head, sample_positions, save_head, training_evidence
from .testing_native import TinyScorer


def _prefix_candidates(tokens, unit, pos, guard, rotate):
    pairs = []
    for key in range(pos - guard):
        length = 0
        while length <= key and length < SUFFIX and tokens[key - length] == tokens[pos - length]:
            length += 1
        pairs.append((key, length, unit[pos] @ unit[key]))
    semantic = sorted(pairs, key=lambda r: -r[2])[:NEIGHBORS]
    exact = sorted((r for r in pairs if r[1]), key=lambda r: (-r[1], -r[2]))[:NEIGHBORS]
    labels = {}
    for key, length, cos in dict.fromkeys(semantic + exact):
        bound_key = (key + len(pairs) // 2) % len(pairs) if rotate else key
        labels.setdefault(tokens[bound_key + 1], []).append((key, length, cos))
    return labels


def test_lexical_and_cosine_keys_count_each_binding_once():
    rng = np.random.default_rng(13)
    tokens = rng.integers(0, 11, size=(2, 64), dtype=np.int32)
    tokens[:, 34:54] = tokens[:, :20]
    states = rng.normal(size=(2, 64, 12)).astype(np.float32)
    unit = states / np.linalg.norm(states, axis=-1, keepdims=True)
    positions = np.array([[0, 5, 6, 34, 53], [0, 5, 9, 52, 63]], np.int32)
    p = softmax(rng.normal(size=(2, 5, 11)), axis=-1)
    values = candidates(*map(jnp.asarray, (tokens, unit, positions, p)), guard=5)
    ids, mass, features = map(np.asarray, values)
    for row, q, binding in np.ndindex(*ids.shape[:3]):
        pos = positions[row, q]
        want = _prefix_candidates(tokens[row], unit[row], pos, 5, binding)
        key = (row, q, binding)
        keep = ids[key] >= 0
        np.testing.assert_array_equal(ids[key][keep], list(want))
        np.testing.assert_allclose(mass[key][keep], p[row, q, list(want)], rtol=1e-6)
        np.testing.assert_array_equal(mass[key][~keep], 0)
        np.testing.assert_array_equal(features[key][~keep], 0)
        for feature, (label, matches) in zip(features[key][keep], want.items(), strict=True):
            recent = np.sum(tokens[row, : pos + 1] == label)
            np.testing.assert_allclose(
                feature[[5, 7, 8]], np.log1p([max(item[1] for item in matches), len(matches), recent]), atol=1e-6
            )


def test_all_labels_match_dense_softmax_including_misses_and_policy():
    rng = np.random.default_rng(11)
    vocab = 13
    logits = rng.normal(size=vocab)
    conditional = logits + rng.normal(size=(6, vocab))
    ids = np.array([[3, 7, 10], [0, 3, 4]])
    features = np.broadcast_to(rng.normal(size=(2, 3, 10)).astype(np.float32), (1, vocab, 2, 3, 10))
    mass = np.broadcast_to(softmax(logits)[ids], features.shape[:-1])
    hit = np.arange(vocab)[None, :, None, None] == ids
    evidence = Evidence(features, mass, hit)
    native = log_softmax(logits)[None, :]
    corrected = log_softmax(conditional, axis=-1)
    posterior = np.broadcast_to(np.exp(corrected[:, ids]), (1, vocab, 6, 2, 3))
    policy = Policy(native[..., None] - corrected.T, posterior)
    zero = initial(10)
    baseline, controls = predictions(zero, native, evidence, policy)
    np.testing.assert_array_equal(baseline, np.repeat(native[..., None], 4, axis=-1))
    np.testing.assert_array_equal(controls, np.repeat(policy.change[..., None, :], 4, axis=-2))

    params = zero._replace(up=rng.normal(size=zero.up.shape).astype(np.float32), constant=np.float32(1.5))
    logps, changes = predictions(params, native, evidence, policy)
    assert changes is not None
    bonus = np.asarray(bonuses(params, features))[0, 0]
    for j, k in enumerate(BINDINGS):
        adjustment = np.zeros(vocab)
        adjustment[ids[k]] = bonus[j]
        want = log_softmax(logits + adjustment)
        actual = logps[0, :, j + 1]
        np.testing.assert_allclose(actual, want, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(
            actual[:, None] - changes[0, :, j + 1], log_softmax(conditional + adjustment, axis=-1).T, atol=1e-12
        )
    # Label 12 never occurs in either binding. A positive constant must penalize its probability.
    assert logps[0, 12, -1] < native[0, 12]


def test_sampling_respects_supervision_and_guard():
    weight = np.ones((2, GUARD + 20), np.float32)
    weight[1, GUARD + 1 :: 2] = 0
    weight[:, -1] = 100
    positions, sampled = sample_positions(weight, 6)
    assert np.all((positions > GUARD) & (positions < weight.shape[1] - 1))
    assert np.all(np.diff(positions, axis=1) > 0)
    assert not ((positions[1] - GUARD) % 2).any()
    np.testing.assert_allclose(sampled.sum(axis=1), [18, 9])


def test_fit_uses_prefix_rows_and_learns_when_to_discount():
    rows, queries = 16, 512
    hit = np.zeros((rows, queries, 2, 1), bool)
    hit[:, ::2] = True
    probability = np.full(hit.shape, 0.5, np.float32)
    features = np.zeros((*hit.shape, 10), np.float32)
    features[:, :, 0, 0, 0] = np.where(hit[:, :, 0, 0], 1, -1)
    features[:, :, 1, 0, 0] = np.tile([1, 1, -1, -1], queries // 4)
    weights = np.ones((rows, queries), np.float32)
    evidence = Evidence(features, probability, hit)
    params, report = fit_head(evidence, weights, train_rows=14)
    assert report["learned"]["nats_change"] < -0.05
    assert report["constant"]["nats_change"] >= 0
    assert report["placebo"]["nats_change"] >= -1e-6
    hit[14:] = ~hit[14:]
    reversed_fit, other = fit_head(evidence, weights, train_rows=14)
    assert other["learned"]["nats_change"] > 0
    for a, b in zip(params, reversed_fit, strict=True):
        np.testing.assert_array_equal(a, b)

    meta = dict(recipe=RECIPE, model={"tokenizer_revision": TOKENIZER_REVISION})
    blob = save_head(params, meta)
    digest = hashlib.sha256(blob).hexdigest()
    restored, info = load_head(blob, digest)
    assert info == meta
    for a, b in zip(params, restored, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="archive changed"):
        load_head(blob + b"corrupt", digest)


@pytest.mark.timeout(180)
def test_frozen_model_preserves_prefix_and_short_controls():
    scorer = TinyScorer()
    tokens = np.array([[1, 2, 2, 3, 4, 5, 8, 7, 2, 3, 1, 9, 4, 3, 7, 6]] * scorer.mesh.size, np.int32)
    # Exercise an incomplete second query block, a guard-boundary prediction and padding.
    positions = np.array([[3, 8, 12] * 11 + [9, 0]] * len(tokens), np.int32)
    labels = np.take_along_axis(tokens, positions + 1, axis=1)
    inputs = tokens, positions, labels
    params = initial(10)._replace(constant=np.float32(1.25))
    baseline, reference = conditional_bias.predict(scorer, *inputs, guard=0)
    short, short_delta = _batch(scorer, params, inputs, policy=True)
    np.testing.assert_array_equal(short, np.repeat(baseline[..., None], 4, axis=-1))
    np.testing.assert_array_equal(short_delta, np.repeat(reference[..., None, :], 4, axis=-2))

    native, evidence, policy = extract(scorer, *inputs, guard=3, policy=True)
    assert policy is not None
    np.testing.assert_array_equal(native, baseline)
    np.testing.assert_allclose(policy.change / np.log(2), reference, atol=2e-6)
    fitted = training_evidence(scorer, tokens, positions, guard=3)
    for a, b in zip(fitted, evidence, strict=True):
        np.testing.assert_array_equal(a, b)
    logps, changes = predictions(params, native, evidence, policy)
    assert changes is not None
    for index in (0, -1):
        np.testing.assert_array_equal(logps[0, index], baseline[0, index])
        np.testing.assert_array_equal(changes[0, index], np.tile(policy.change[0, index], (4, 1)))
    # At predictor 8, exactly keys 0..4 are eligible. Even overlapping channels
    # and both copies of id 2 add the scalar bonus only once per vocabulary entry.
    dense = scorer.causal_logits(tokens, positions)[0, 1].astype(np.float64)
    dense[[2, 3, 4, 5]] += 3 * np.tanh(1.25 / 3)
    np.testing.assert_allclose(logps[0, 1, -1], log_softmax(dense)[3], atol=5e-6)

    changed = tokens.copy()
    changed[:, 9:] += 17
    other, future, later = extract(scorer, changed, positions, labels + 17, guard=3, policy=True)
    assert later is not None
    prefix = positions <= 8
    for orig, altered in [
        (evidence.features, future.features),
        (evidence.probability, future.probability),
        (policy.probability, later.probability),
    ]:
        np.testing.assert_array_equal(orig[prefix], altered[prefix])
    assert evidence.hit[0, 1].any() and not future.hit[0, 1].any()
    assert not np.array_equal(native, other)
