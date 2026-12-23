# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import gzip
import hashlib
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask

from experiments.grug.moe_hero_ep.model import Transformer

from .conditional_bias import predict
from .conditional_bias import score as frozen_score
from .conditional_ensemble import RULE
from .conditional_report import TEMPERATURE
from .corpus import Example
from .history_ensemble import causal_bits
from .measure import Trial
from .native import COMPUTE_POLICY, TOKENIZER_REVISION, target_logprobs
from .policy_comparison import compare
from .prompt_mlp import PromptStep, adapt, score
from .testing_native import TinyScorer, small_model


def test_spread_and_recent_use_matched_disjoint_prompt_spans():
    short = list(range(64, 88))
    long = list(range(88))
    spread = PromptStep("spread", 0.004, span=4)
    recent = PromptStep("recent", 0.004, span=4)
    np.testing.assert_array_equal(spread.sample(short), np.r_[64:68, 70:74, 77:81, 84:88])
    np.testing.assert_array_equal(spread.sample(long), np.r_[0:4, 28:32, 56:60, 84:88])
    np.testing.assert_array_equal(recent.sample(short), recent.sample(long))
    np.testing.assert_array_equal(recent.sample(long), np.arange(72, 88))


@pytest.fixture(scope="module")
def scorer():
    native = TinyScorer()
    config = dataclasses.replace(
        small_model(), num_layers=3, num_shared_experts=2, max_seq_len=32, local_kv_heads=2, global_kv_heads=1
    )
    with jax.set_mesh(native.mesh):
        native.model = Transformer.init(config, key=jax.random.key(169))
    return native


def _batch(scorer):
    tokens = np.random.default_rng(70).integers(64, size=(2 * scorer.mesh.size, 32), dtype=np.int32)
    positions = np.tile(np.array([23, 24, 25, 26, 0, 0, 0, 0], np.int32), (len(tokens), 1))
    labels = np.take_along_axis(tokens, positions + 1, axis=1)
    return tokens, positions, labels


@eqx.filter_jit
def _reference_step(model, tokens):
    """Differentiate ordinary vocabulary CE through the full native scan for one document."""
    shared = model.stacked_blocks.stacked.shared
    weights = tuple(layer.w_down[-1] for layer in shared)
    segments = jnp.broadcast_to(jnp.repeat(jnp.arange(4), 4), tokens.shape)
    mask = AttentionMask.causal().with_segment_ids(segments)

    def replaced(params):
        return eqx.tree_at(
            lambda m: tuple(layer.w_down for layer in m.stacked_blocks.stacked.shared),
            model,
            tuple(layer.w_down.at[-1].set(value) for layer, value in zip(shared, params, strict=True)),
        )

    def loss(params):
        hidden, _ = replaced(params)(tokens, mask)
        logits = hidden @ model.output_proj
        indices = jnp.array([1, 2, 5, 6, 9, 10, 13, 14])
        logp = jax.nn.log_softmax(logits, axis=-1)
        labels = tokens.at[0, indices + 1].get(out_sharding=P())
        return -logp.at[0, indices, labels].get(out_sharding=P()).mean()

    grads = jax.grad(loss)(weights)
    norm = jnp.linalg.norm(jnp.concatenate(grads))
    scale = 0.016 * jnp.linalg.norm(jnp.concatenate(weights)) / norm
    return replaced(tuple(w - scale * g for w, g in zip(weights, grads, strict=True))), norm


@pytest.mark.timeout(180)
def test_per_document_gradient_matches_editing_only_native_final_down_matrices(scorer):
    tokens, positions, labels = _batch(scorer)
    step = PromptStep("spread", 0.016, span=4)
    view, norms = adapt(scorer, tokens[:, :24], len(tokens), step)
    with jax.set_mesh(scorer.mesh):
        # Prefix windows [0,4), [6,10), [13,17), [20,24), each with two labels.
        selected = tokens[:, np.r_[0:4, 6:10, 13:17, 20:24]]
        explicit, norm = _reference_step(scorer.model, jax.device_put(selected, scorer.sharding))
        expected = target_logprobs(explicit, *scorer._inputs(tokens, positions, labels))
    actual = view.score(tokens, positions, labels)
    assert norms[0] == pytest.approx(float(norm), rel=1e-5)
    np.testing.assert_allclose(actual[0], expected[0], atol=3e-6, rtol=0)
    assert np.max(np.abs(actual[0] - scorer.score(tokens, positions, labels)[0])) > 1e-4


@pytest.mark.timeout(180)
def test_bfloat16_zero_parity_and_independent_prompt_only_updates(scorer):
    native = TinyScorer()
    with jax.set_mesh(scorer.mesh):
        native.model = COMPUTE_POLICY.cast_to_compute(scorer.model)
    tokens, positions, labels = _batch(native)
    prompts = tokens[:, :24]
    batch = len(tokens)
    step = PromptStep("recent", 0.016, span=4)

    def scores(view, sequence=tokens):
        return predict(view, sequence, positions, labels, guard=0)

    base = scores(native)
    off, _ = adapt(native, prompts, batch, dataclasses.replace(step, rate=0))
    for expected, actual in zip(base, scores(off), strict=True):
        np.testing.assert_array_equal(actual, expected)
    adapted, norms = adapt(native, prompts, batch, step)
    result = scores(adapted)
    assert np.all(norms > 0)
    assert np.any(result[0] != base[0])
    assert np.any(result[1] != base[1])
    # The next token and arbitrary later teacher-forced IDs are outside the prompt fit.
    changed = tokens.copy()
    changed[:, 24:] = (changed[:, 24:] + 11) % 64
    for before, after in zip(result, scores(adapted, changed), strict=True):
        np.testing.assert_array_equal(before[:, 0], after[:, 0])

    # Reverse prompt ownership while holding each scored token sequence fixed.
    swapped, _ = adapt(native, prompts[::-1], batch, step)
    swapped_losses = predict(swapped, tokens[::-1], positions[::-1], labels[::-1], guard=0)
    padded, padded_norms = adapt(native, prompts[:1], batch, step)
    np.testing.assert_array_equal(padded_norms[1:], 0)
    for original, moved, partial, unmodified, reset in zip(
        result, swapped_losses, scores(padded), base, scores(native), strict=True
    ):
        np.testing.assert_array_equal(moved[::-1], original)
        np.testing.assert_array_equal(partial[0], original[0])
        np.testing.assert_array_equal(partial[1:], unmodified[1:])
        np.testing.assert_array_equal(reset, unmodified)


class _SmallTrial(Trial):
    @property
    def shape(self):
        return 32, 8


@pytest.mark.timeout(180)
def test_paired_report_rebuilds_fixed_corrected_views_after_recent_fit(scorer, tmp_path):
    # One document per device, the full-view batch shape used on the larger checkpoint.
    tokens = _batch(scorer)[0][0]
    prompts = {cap: tokens[start:24].tolist() for cap, start in (("4k", 8), ("16k", 6), ("32k", 3), ("full", 0))}
    example = Example("book", "one", {cap: str(ids) for cap, ids in prompts.items()}, "body")
    trials = [_SmallTrial(example, cap, ids, tokens[24:28].tolist()) for cap, ids in prompts.items()]
    groups = {(32, 8): trials}
    base = frozen_score(scorer, groups, 32, guard=0, temperature=TEMPERATURE, token_losses=True)
    fitted = score(scorer, groups, 32, PromptStep("recent", 0.016, span=4))
    # The four views end with identical evidence, despite distinct scoring context lengths.
    np.testing.assert_array_equal([row["prompt_gradient_norm"] for row in fitted], fitted[0]["prompt_gradient_norm"])

    corpus = tmp_path / "corpus.gz"
    raw = json.dumps(dataclasses.asdict(example)).encode()
    corpus.write_bytes(gzip.compress(raw))
    paths = (tmp_path / "frozen.jsonl", tmp_path / "adapted.jsonl")
    for path, rows in zip(paths, (base, fitted), strict=True):
        with path.open("w") as stream:
            for row in rows:
                row.update(
                    dataset_hash=hashlib.sha256(raw).hexdigest(),
                    checkpoint="synthetic",
                    size="d32",
                    stage="ctx65k",
                    tokenizer_revision=TOKENIZER_REVISION,
                )
                stream.write(json.dumps(row) + "\n")
    results = compare([(corpus, *paths)], 0.125)
    direct = next(r for r in results if r.candidate == "joint_native" and r.reference == "standard_native")
    both = next(r for r in results if r.candidate == "joint_both" and r.reference == "standard_both")
    assert direct.bpb_full.value == pytest.approx((fitted[-1]["bits"] - base[-1]["bits"]) / 4)

    def pair_loss(rows):
        views = []
        for row in (rows[0], rows[-1]):
            data = row["conditional"]
            arm = list(data["arms"]).index("blend_0125")
            views.append(np.asarray(row["token_bits"]) + np.asarray(data["token_delta_bits"])[:, arm])
        return causal_bits(np.stack(views), RULE)[1].sum() / 4

    assert both.bpb_full.value == pytest.approx(pair_loss(fitted) - pair_loss(base))
    assert both.bpb_full.value != pytest.approx(direct.bpb_full.value)
