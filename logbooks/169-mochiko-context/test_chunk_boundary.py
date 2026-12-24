# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from contextlib import closing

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
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.model import Transformer, _global_query_scale
from experiments.grug.moe_hero_ep.train import build_train_dataset, build_train_loader

from . import direct_262, train
from .chunk_boundary import (
    ADAPTIVE_PILOTS,
    CUT_PERIODIC_PILOTS,
    HALF_CUT_PILOTS,
    LONG_CUT_PILOTS,
    PERIODIC_PILOTS,
    TERMINAL_CUT_PILOTS,
    long_cut_saves,
    split_history,
)
from .repeat_pilots import ORIGINAL_SEED, REPEAT_SEEDS, interleave_pilot
from .testing_native import small_model


def _pilot(size, history, *, saves=None, after=(), period=None, cut_period=None, width=None, seed=None):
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
        full_history_period=period,
        cut_history_period=cut_period,
        cut_history_width=width,
        data_seed=seed,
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


@pytest.mark.parametrize("width,cuts", [(65_536, [65_536, 131_072, 196_608]), (131_072, [131_072])])
def test_mask_bounds_on_real_width_preserve_every_shifted_target_and_loss_weight(width, cuts):
    size = 262_144
    ids = np.zeros(size, dtype=np.int32)
    ids[10_000:140_000] = 1
    ids[243_000:] = -1
    row = GrugLmExample.causal(
        jnp.arange(size) % 64, segment_ids=jnp.asarray(ids), loss_weight=jnp.linspace(0.1, 2, size)
    )
    masked = split_history(row, width=width)
    # Rebuilding the causal example from the new segments would incorrectly drop boundary labels.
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
    starts = np.maximum.accumulate(np.where(np.isin(positions, [10_000, *cuts, 140_000]), positions, 0))
    np.testing.assert_array_equal(lower[valid], starts)
    np.testing.assert_array_equal(local[valid], np.maximum(starts, positions - 2047))
    expected = 1.0 + 0.2 * np.log(np.maximum(1, (positions - starts + 1) / 16_384))
    np.testing.assert_allclose(scale[valid], expected, rtol=2e-7)
    np.testing.assert_array_equal(scale[~valid], 1)


def _mixture(config, length, *, packed=False):
    def source(start):
        samples = [{"input_ids": np.full(length, i, np.int32)} for i in range(start, start + 11)]
        if packed:
            for row in samples:
                row["input_ids"][5] = 0
        dataset = CausalLmDataset(ListAsyncDataset(samples), Axis("position", length), eos_id=0)
        return DirectDatasetComponent(datasets={"train": dataset})

    components = {"docs": source(1)}
    if packed:
        components["code"] = source(20)
    data = dataclasses.replace(
        config.data,
        tokenizer="passthrough",
        vocab_size=64,
        components=components,
        train_weights=[(0, {key: 1.0 for key in components})],
        mixture_block_size=8,
        shuffle=True,
        experiment_budget=None,
        target_budget=None,
    )
    if packed:
        data = dataclasses.replace(data, history_width=length // 4)
    schedule = config.trainer.trainer.batch_schedule
    return build_train_dataset(
        data, max_seq_len=length, batch_schedule=schedule, key=jax.random.PRNGKey(config.trainer.data_seed)
    )


def _rows(config, step):
    mixture = _mixture(config, config.model.max_seq_len)
    schedule = config.trainer.trainer.batch_schedule
    offset = schedule.global_data_offset_by_step(step)
    return mixture.as_sync_dataset().get_batch(range(offset, offset + 3))


def _ids(row: GrugLmExample) -> jax.Array:
    segments = row.attn_mask.segment_ids
    assert segments is not None
    return segments[0]


@pytest.mark.parametrize("size", direct_262.PILOTS)
@pytest.mark.parametrize("period,cut_period", [(2, None), (4, None), (None, 4)])
def test_periodic_recipe_keeps_direct_parent_and_ordinary_schedule(size, period, cut_period):
    step, trial = _pilot(size, train.History.DOCUMENT, saves=(8, 16, 32, 64), period=period, cut_period=cut_period)
    control, ordinary = _pilot(size, train.History.DOCUMENT, saves=(8, 16, 32, 64))
    expected = PERIODIC_PILOTS[size, period] if period else CUT_PERIODIC_PILOTS[size, cut_period]
    assert step.name == f"grug/{expected}"
    if period:
        assert "cut_history_period" not in canonical_json(trial.data)
    assert [dep.adopt_source for dep in step.deps] == [dep.adopt_source for dep in control.deps]
    assert trial.trainer.trainer.load_checkpoint_path[-1] == ordinary.trainer.trainer.load_checkpoint_path[-1]
    assert trial.model == ordinary.model and trial.optimizer == ordinary.optimizer
    assert trial.stop_step == ordinary.stop_step
    assert trial.trainer.data_seed == ordinary.trainer.data_seed
    assert not trial.trainer.balance_attention_rows
    assert trial.trainer.trainer.batch_schedule.segments == ordinary.trainer.trainer.batch_schedule.segments
    for field in dataclasses.fields(ordinary.data):
        assert getattr(trial.data, field.name) == getattr(ordinary.data, field.name)


@pytest.mark.parametrize(
    "size,period,width,registered",
    [
        *((size, 4, None, LONG_CUT_PILOTS[size]) for size in direct_262.PILOTS),
        *((size, p, None, ADAPTIVE_PILOTS[size, p]) for size in direct_262.PILOTS for p in range(5, 11)),
        *((size, 4, 131_072, HALF_CUT_PILOTS[size]) for size in direct_262.PILOTS),
        *(("d2048", p, 131_072 if p == 4 else None, TERMINAL_CUT_PILOTS[p]) for p in range(4, 11)),
    ],
)
def test_long_cut_runs_restart_from_direct_parent_with_unchanged_schedule_and_all_saves(size, period, width, registered):
    offsets = direct_262.SAVES[size]
    if size == "d2048":
        later = direct_262.LONG_TARGETS if registered in TERMINAL_CUT_PILOTS.values() else (256,)
        offsets = (*offsets, *later)
    initial, pilot = _pilot(size, train.History.DOCUMENT, saves=(8, 16, 32, 64), cut_period=4)
    step, trial = _pilot(size, train.History.DOCUMENT, saves=offsets, cut_period=period, width=width)
    assert step.name == f"grug/{registered}"
    assert [dep.adopt_source for dep in step.deps] == [dep.adopt_source for dep in initial.deps]
    assert trial.data == dataclasses.replace(pilot.data, cut_history_period=period, history_width=width or 65_536)
    assert trial.model == pilot.model and trial.optimizer == pilot.optimizer
    assert trial.trainer.data_seed == pilot.trainer.data_seed == 262144
    trainer = trial.trainer.trainer
    assert trainer.load_checkpoint_path[-1] == pilot.trainer.trainer.load_checkpoint_path[-1]
    assert step.path("root") != initial.path("root")
    origin = train.DIRECT_65K[size][1]
    assert trial.stop_step == origin + offsets[-1]
    assert trainer.checkpointer.keep == [{"every": origin + t, "until": origin + t} for t in offsets[:-1]]

    # Cross the pilot boundary and the final incomplete cycle at arbitrary read offsets.
    updates = (1, period, period + 1, 64, 65, 66, 68, 69, offsets[-1] - 1, offsets[-1])
    indices = [16 * (origin + u - 1) + 7 for u in updates]
    examples = _mixture(trial, 262_144).as_sync_dataset().get_batch(indices)
    for u, example in zip(updates, examples, strict=True):
        expected = np.arange(262_144) // (width or 65_536) if u % period == 1 else np.zeros(262_144)
        np.testing.assert_array_equal(_ids(example), expected)


def test_d1024_interleave_repeats_change_only_the_shuffle_and_selected_masks():
    saves = long_cut_saves("d1024")
    start = train.DIRECT_65K["d1024"][1]
    _, original = _pilot("d1024", train.History.DOCUMENT)
    parent = original.trainer.trainer
    # Alternate ends of each optimizer batch, including the last incomplete cycle.
    indices = [(start + i) * 16 + 15 * (i % 2) for i in range(saves[-1])]
    orders = set()
    for seed in (ORIGINAL_SEED, *REPEAT_SEEDS):
        ordinary, full = _pilot("d1024", train.History.DOCUMENT, seed=seed)
        treatment, cut = _pilot("d1024", train.History.DOCUMENT, seed=seed, cut_period=7)
        assert ordinary.name == f"grug/{interleave_pilot(seed, 'full')}"
        assert treatment.name == f"grug/{interleave_pilot(seed, 'cut7')}"
        for config in (full, cut):
            trainer = config.trainer.trainer
            assert config.trainer.data_seed == seed and trainer.seed == parent.seed
            assert trainer.load_checkpoint_path[-1] == parent.load_checkpoint_path[-1]
            assert config.model == original.model and config.optimizer == original.optimizer
            assert trainer.batch_schedule.segments == parent.batch_schedule.segments
            assert config.stop_step == start + saves[-1]
            assert trainer.checkpointer.keep == [{"every": start + t, "until": start + t} for t in saves[:-1]]
            for field in dataclasses.fields(original.data):
                assert getattr(config.data, field.name) == getattr(original.data, field.name)
        # Exercise the actual seeded mixture at a miniature 1:4 boundary ratio.
        cut = dataclasses.replace(cut, data=dataclasses.replace(cut.data, history_width=4))
        plain, mixed = (_mixture(c, 16).as_sync_dataset().get_batch(indices) for c in (full, cut))
        orders.add(tuple(int(row.tokens[0]) for row in plain))
        for i, (baseline, row) in enumerate(zip(plain, mixed, strict=True)):
            np.testing.assert_array_equal(row.tokens, baseline.tokens)
            np.testing.assert_array_equal(row.loss_weight, baseline.loss_weight)
            np.testing.assert_array_equal(_ids(row), np.arange(16) // 4 if i % 7 == 0 else _ids(baseline))
    assert len(orders) == 3


def test_long_shuffle_pair_requires_the_standalone_d1024_grid_and_registered_rule():
    for size, history, options in (
        ("d768", train.History.DOCUMENT, dict(cut_period=7)),
        ("d1024", train.History.CHUNKS_65K, {}),
        ("d1024", train.History.DOCUMENT, dict(cut_period=6)),
        ("d1024", train.History.DOCUMENT, dict(saves=(32, 64, 128, 254))),
        ("d1024", train.History.DOCUMENT, dict(after=(64,))),
    ):
        with pytest.raises(ValueError, match="--data-seed"):
            _pilot(size, history, seed=262145, **options)


def test_long_cut_rejects_partial_grids_pilot_handoffs_and_other_patterns():
    grid = long_cut_saves("d768")
    for options in (
        dict(cut_period=4, saves=grid[1:]),
        dict(cut_period=4, saves=grid, after=(64,)),
        dict(cut_period=5, saves=(8, 16, 32, 64)),
        dict(cut_period=10, saves=grid, after=(64,)),
        dict(cut_period=11, saves=grid),
        dict(period=2, saves=grid),
        dict(period=4, saves=grid),
    ):
        with pytest.raises(ValueError, match="history-period"):
            _pilot("d768", train.History.DOCUMENT, **options)
    with pytest.raises(ValueError, match="history-period"):
        _pilot("d2048", train.History.DOCUMENT, cut_period=4, saves=direct_262.SAVES["d2048"])


def test_midpoint_and_terminal_cuts_are_standalone_registered_treatments():
    grid = (*direct_262.SAVES["d2048"], *direct_262.LONG_TARGETS)
    for options in (
        dict(width=131_072),  # Never silently run the full-history control.
        dict(width=131_072, period=4),
        dict(width=131_072, cut_period=4, saves=(8, 16, 32, 64)),
        dict(width=131_072, cut_period=4, saves=grid, after=(256,)),
        dict(width=131_072, cut_period=4, saves=grid, seed=262_145),
        dict(width=131_072, cut_period=7, saves=grid),
        dict(cut_period=4, saves=grid),
        dict(cut_period=7, saves=grid[1:]),
    ):
        with pytest.raises(ValueError, match=r"history-|data-seed"):
            _pilot("d2048", train.History.DOCUMENT, **options)


@pytest.mark.parametrize("period,cut_period,full", [(2, None, (2, 4)), (4, None, (4,)), (None, 4, (2, 3, 4))])
def test_periodic_history_follows_absolute_mixture_slots_across_fetches_and_restart(period, cut_period, full):
    # d1536 hands off at an odd step. Global update numbers would shift the treatment by one.
    _, trial = _pilot("d1536", train.History.DOCUMENT, saves=(8, 16, 32, 64), period=period, cut_period=cut_period)
    _, control = _pilot("d1536", train.History.CHUNKS_65K)
    mix, short = (_mixture(c, 16, packed=True) for c in (trial, control))
    start = trial.trainer.trainer.batch_schedule.global_data_offset_by_step(trial.stop_step - 64)
    # Interleave arbitrary rank slices, out-of-order fetches and duplicate slots
    # across all updates, including both ends of the 16-row full batches.
    offsets = [*range(16 * 64), 47, 48]
    indices = [start + i for i in np.random.default_rng(0).permutation(offsets)]
    mixed = mix.as_sync_dataset().get_batch(indices)
    cut = short.as_sync_dataset().get_batch(indices)
    for idx, actual, expected in zip(indices, mixed, cut, strict=True):
        np.testing.assert_array_equal(actual.tokens, expected.tokens)
        np.testing.assert_array_equal(actual.loss_weight, expected.loss_weight)
        if 1 + ((idx - start) // 16) % 4 in full:
            np.testing.assert_array_equal(_ids(actual), np.arange(16) >= 6)
        else:
            np.testing.assert_array_equal(_ids(actual), _ids(expected))

    replay = _mixture(trial, 16, packed=True)
    restarted = replay.as_sync_dataset()
    for i in (16 * 32, 16 * 36 - 1, 16 * 64 - 1):
        resumed = restarted[start + i]
        original = mixed[indices.index(start + i)]
        np.testing.assert_array_equal(resumed.tokens, original.tokens)
        np.testing.assert_array_equal(resumed.loss_weight, original.loss_weight)
        np.testing.assert_array_equal(_ids(resumed), _ids(original))

    # Resume through Grug's actual prefetch path across a cut/full/cut transition.
    loader = build_train_loader(replay, batch_schedule=trial.trainer.trainer.batch_schedule, mesh=compact_grug_mesh())
    with closing(loader.iter_from_step(trial.stop_step - 5)) as batches:
        for i in range(59, 64):
            batch = next(batches)
            expected_ids = _ids(mixed[indices.index(start + i * 16)])
            np.testing.assert_array_equal(_ids(batch), np.broadcast_to(expected_ids, (16, 16)))


@pytest.mark.parametrize("width,saves", [(None, (8, 16, 32, 64)), (131_072, direct_262.SAVES["d768"])])
def test_cut_first_real_length_rows_keep_shifted_targets_and_full_batches(width, saves):
    _, trial = _pilot("d768", train.History.DOCUMENT, saves=saves, cut_period=4, width=width)
    _, ordinary = _pilot("d768", train.History.DOCUMENT, saves=saves)
    updates = (1, 2, 3, 4, 5, 8, 16, 32, 33, 61, 64)
    indices = [16 * (trial.stop_step - saves[-1] + n - 1) for n in updates]
    base, changed = (_mixture(c, 262_144).as_sync_dataset().get_batch(indices) for c in (ordinary, trial))
    for n, before, after in zip(updates, base, changed, strict=True):
        np.testing.assert_array_equal(after.tokens, before.tokens)
        np.testing.assert_array_equal(after.loss_weight, before.loss_weight)
        assert np.all(np.asarray(after.loss_weight)[65_535:-1:65_536] > 0)
        expected = np.arange(262_144) // (width or 65_536) if n in (1, 5, 33, 61) else _ids(before)
        np.testing.assert_array_equal(_ids(after), expected)


@pytest.mark.parametrize(
    "options", [dict(period=2, after=(32,)), dict(cut_period=4, after=(32,)), dict(period=4, cut_period=4)]
)
def test_periodic_schedule_rejects_cross_segment_continuation_and_conflicting_periods(options):
    with pytest.raises(ValueError, match="history-period"):
        _pilot("d768", train.History.DOCUMENT, saves=(8, 16, 32, 64), **options)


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
@pytest.mark.parametrize("width", (4, 8))
def test_four_context_shards_cannot_carry_perturbed_tokens_past_cut(width):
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
        split = split_history(row, width=width)
        full_ids, cut_ids = _ids(row), _ids(split)
        mask = AttentionMask.causal().with_segment_ids(jnp.stack((full_ids, full_ids, cut_ids, cut_ids)))
        batch = jnp.stack((tokens, changed, tokens, changed))
        logits = np.asarray(jax.jit(Transformer.logits)(model, batch, mask))
    assert np.isfinite(logits).all()
    assert np.any(logits[0, width:] != logits[1, width:])
    if width == 8:
        assert np.any(logits[2, 4:8] != logits[3, 4:8])
    np.testing.assert_array_equal(logits[2, width:], logits[3, width:])
