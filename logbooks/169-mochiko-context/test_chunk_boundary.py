# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.model import Transformer, _global_query_scale
from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import direct_262, train
from .chunk_boundary import split_history
from .testing_native import small_model


def _pilot(size, history, *, saves=None, after=()):
    saves = saves or direct_262.SAVES[size]
    step = train.pilot(
        size,
        phase="262k",
        updates=saves[-1],
        at_update=saves[:-1],
        continue_after=after,
        mix=train.LongMix(16.0),
        from_direct_65k=True,
        attention=train.Attention.INHERIT,
        history=history,
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
        version="2026.12.23",
        wandb_mode="offline",
    )
    return step, step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))


@pytest.mark.parametrize("size", direct_262.PILOTS)
def test_chunk_pilot_keeps_published_recipe_and_restore_point(size):
    base, regular = _pilot(size, train.History.DOCUMENT)
    trial, masked = _pilot(size, train.History.CHUNKS_65K)
    assert base.name == f"grug/{direct_262.PILOTS[size]}"
    assert trial.name != base.name
    assert [dep.adopt_source for dep in trial.deps] == [dep.adopt_source for dep in base.deps]
    assert masked.trainer.trainer.load_checkpoint_path[-1] == regular.trainer.trainer.load_checkpoint_path[-1]
    assert masked.model == regular.model and masked.optimizer == regular.optimizer
    assert masked.stop_step == regular.stop_step
    assert masked.trainer.data_seed == regular.trainer.data_seed == 262_144
    assert masked.trainer.trainer.batch_schedule.segments == regular.trainer.trainer.batch_schedule.segments
    for field in dataclasses.fields(regular.data):
        assert getattr(masked.data, field.name) == getattr(regular.data, field.name)


def test_mask_bounds_on_real_width_preserve_every_shifted_target_and_loss_weight():
    size = 262_144
    ids = np.zeros(size, dtype=np.int32)
    ids[10_000:140_000] = 1
    ids[243_000:] = -1
    row = GrugLmExample.causal(
        jnp.arange(size) % 64, segment_ids=jnp.asarray(ids), loss_weight=jnp.linspace(0.1, 2, size)
    )
    masked = split_history(row, width=65_536)
    # Rebuilding the causal example from the new segments would incorrectly drop three labels.
    assert masked.tokens is row.tokens and masked.loss_weight is row.loss_weight
    assert np.all(np.asarray(masked.loss_weight)[65_535:-1:65_536] > 0)
    assert masked.loss_weight[9_999] == 0
    _, config = _pilot("d768", train.History.CHUNKS_65K)

    @jax.jit
    def bounds(mask):
        lower, valid = fa4_cute_segment_bounds(mask, batch_size=1, seq_len=size, sliding_window=None)
        local, _ = fa4_cute_segment_bounds(mask, batch_size=1, seq_len=size, sliding_window=config.model.sliding_window)
        return lower, local, valid, _global_query_scale(config.model, lower, valid)

    with jax.set_mesh(compact_grug_mesh()):
        lower, local, valid, scale = (np.asarray(a[0]) for a in bounds(masked.attn_mask))
    np.testing.assert_array_equal(valid, ids >= 0)
    positions = np.arange(243_000)
    starts = np.maximum.accumulate(
        np.where(np.isin(positions, [10_000, 65_536, 131_072, 140_000, 196_608]), positions, 0)
    )
    np.testing.assert_array_equal(lower[valid], starts)
    np.testing.assert_array_equal(local[valid], np.maximum(starts, positions - 2047))
    expected = 1.0 + 0.2 * np.log(np.maximum(1, (positions - starts + 1) / 16_384))
    np.testing.assert_allclose(scale[valid], expected, rtol=2e-7)
    np.testing.assert_array_equal(scale[~valid], 1)


def _rows(config, step):
    length = config.model.max_seq_len
    samples = ListAsyncDataset([{"input_ids": np.full(length, i, np.int32)} for i in range(1, 12)])
    dataset = CausalLmDataset(samples, Axis("position", length), eos_id=0)
    data = dataclasses.replace(
        config.data,
        tokenizer="passthrough",
        vocab_size=64,
        components={"docs": DirectDatasetComponent(datasets={"train": dataset})},
        train_weights=[(0, {"docs": 1.0})],
        mixture_block_size=8,
        shuffle=True,
        experiment_budget=None,
        target_budget=None,
    )
    schedule = config.trainer.trainer.batch_schedule
    mixture = build_train_dataset(
        data, max_seq_len=length, batch_schedule=schedule, key=jax.random.PRNGKey(config.trainer.data_seed)
    )
    offset = schedule.global_data_offset_by_step(step)
    return mixture.as_sync_dataset().get_batch(range(offset, offset + 3))


def _ids(row: GrugLmExample) -> jax.Array:
    segments = row.attn_mask.segment_ids
    assert segments is not None
    return segments[0]


def test_resumed_rows_match_uninterrupted_mixture_on_both_arms():
    _, regular = _pilot("d768", train.History.DOCUMENT)
    _, masked = _pilot("d768", train.History.CHUNKS_65K)
    prior, first = _pilot("d768", train.History.CHUNKS_65K, saves=(1, 2, 4, 8))
    resumed, child = _pilot("d768", train.History.CHUNKS_65K, after=(8,))
    assert resumed.deps[0].name == prior.name
    assert child.trainer.trainer.load_checkpoint_path[-1].endswith(f"/checkpoints/step-{first.stop_step}")
    assert child.data == masked.data and child.optimizer == masked.optimizer
    rows = [_rows(config, first.stop_step) for config in (regular, masked, child)]
    for base, trial, restored in zip(*rows, strict=True):
        np.testing.assert_array_equal(_ids(base), 0)
        for row in (trial, restored):
            np.testing.assert_array_equal(row.tokens, base.tokens)
            np.testing.assert_array_equal(row.loss_weight, base.loss_weight)
            np.testing.assert_array_equal(_ids(row), np.repeat(np.arange(4), 65_536))


@pytest.mark.timeout(180)
def test_delayed_switch_same_rows_and_targets_but_only_full_history_carries_gradients_past_cut():
    def build(history):
        step = train.pilot(
            "d768",
            phase="262k",
            updates=8,
            mix=train.LongMix(16.0),
            from_fractional_65k=True,
            attention=train.Attention.INHERIT,
            history=history,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))

    full, cut = build(train.History.DOCUMENT), build(train.History.CHUNKS_65K)
    for step in (full.data.mixture_start_step, full.stop_step - 1):
        full_rows, cut_rows = _rows(full, step), _rows(cut, step)
        for a, b in zip(full_rows, cut_rows, strict=True):
            np.testing.assert_array_equal(a.tokens, b.tokens)
            np.testing.assert_array_equal(a.loss_weight, b.loss_weight)
            assert np.all(np.asarray(b.loss_weight)[65_535:-1:65_536] > 0)
            np.testing.assert_array_equal(_ids(a), 0)
            np.testing.assert_array_equal(_ids(b), np.repeat(np.arange(4), 65_536))

    # Compress the real segment masks to the toy model's 16 positions and
    # assign unique input IDs. Embedding gradients then identify each input.
    with jax.set_mesh(compact_grug_mesh()):
        cfg = dataclasses.replace(small_model(), log_scaling_n_floor=3, log_scaling_alpha=0.2, log_scaling_power=1.0)
        model = Transformer.init(cfg, key=jax.random.key(63))
        tokens = jnp.arange(16)[None, :]

        def loss(embedding, ids):
            network = eqx.tree_at(lambda m: m.token_embed, model, embedding)
            mask = AttentionMask.causal().with_segment_ids(ids[None, :])
            # Score only the first predictor after the boundary.
            return network.next_token_loss(tokens, (tokens == 4).astype(jnp.float32), mask=mask)

        grad = jax.jit(jax.grad(loss))
        original = grad(model.token_embed, _ids(full_rows[0])[::16_384])
        masked = grad(model.token_embed, _ids(cut_rows[0])[::16_384])
    assert np.linalg.norm(original[:4]) > 0 and np.linalg.norm(masked[4]) > 0
    np.testing.assert_array_equal(masked[:4], 0)
    np.testing.assert_array_equal(original[5:], 0)
    np.testing.assert_array_equal(masked[5:], 0)


@pytest.mark.multidevice
@pytest.mark.timeout(180)
def test_four_context_shards_cannot_carry_perturbed_tokens_past_cut():
    # Exercise local and global layers with non-identity convolution taps at all three sites.
    cfg = dataclasses.replace(small_model(), log_scaling_n_floor=3, log_scaling_alpha=0.2, log_scaling_power=1.0)
    with use_cpu_devices(4), jax.set_mesh(compact_grug_mesh(context_axis_size=4)):
        model = Transformer.init(cfg, key=jax.random.key(63))

        def taps(m):
            block = m.stacked_blocks.stacked
            return block.attn.sconv_k.weight, block.sconv_attn.weight, block.sconv_mlp.weight

        model = eqx.tree_at(taps, model, tuple(w + 0.25 for w in taps(model)))
        tokens = jnp.arange(16)
        changed = tokens.at[:4].add(17)
        row = GrugLmExample.causal(tokens, segment_ids=jnp.zeros_like(tokens))
        split = split_history(row, width=4)
        full_ids, cut_ids = _ids(row), _ids(split)
        mask = AttentionMask.causal().with_segment_ids(jnp.stack((full_ids, full_ids, cut_ids, cut_ids)))
        batch = jnp.stack((tokens, changed, tokens, changed))
        logits = np.asarray(jax.jit(Transformer.logits)(model, batch, mask))
    assert np.isfinite(logits).all()
    assert np.any(logits[0, 4:] != logits[1, 4:])
    np.testing.assert_array_equal(logits[2, 4:], logits[3, 4:])
