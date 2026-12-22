# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import math

import draccus
import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import pytest
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, reshard, use_abstract_mesh
from jax.sharding import PartitionSpec as P
from levanter.callbacks.watch import WatchConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.grug.grug_moe import (
    MOE_DROPPED_ASSIGNMENTS_METRIC,
    MOE_RECEIVER_DROPPED_ASSIGNMENTS_METRIC,
    MOE_SENDER_DROPPED_ASSIGNMENTS_METRIC,
    MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC,
    MOE_VALID_ASSIGNMENTS_METRIC,
)
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_test_devices
from marin.execution.artifact import Artifact
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import ArtifactStep, StepContext

from experiments.grug.moe_hero_ep import model
from experiments.grug.moe_hero_ep.expert_placement import (
    ExpertPlacement,
    balanced_expert_order,
    projected_drop_fraction,
    source_order_loads,
)
from experiments.grug.moe_hero_ep.hero_recipe import validate_model_split
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    SFT_COMPONENT_PREFIX,
    SFT_POOLED_COMPONENT,
    SftStore,
    _prepared_data_config,
    one_epoch_weight_stages,
    plan_sft_mixture,
    sft_components,
)
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import (
    MasterParamMode,
    RouterBiasMode,
    SpecialTokenInit,
    _compute_flops,
    _drop_metrics,
    _edit_routed_units,
    _make_train_step,
    _move_tree_to_eval_mesh,
    _place_restored_experts,
    _proxy_evaluate,
    _proxy_score,
    _to_dropless_local,
    expert_collapsed_eval_mesh,
    initial_state,
    permute_experts,
    reseed_special_token_columns,
    scale_special_token_updates,
)
from experiments.sft.launcher import PreparedData

_FP32 = jmp.get_policy("params=float32,compute=float32,output=float32")


def _store(packed_sequences: int) -> SftStore:
    return SftStore(cache_path="s3://bucket/store", tokenizer="tok", max_length=8, packed_sequences=packed_sequences)


def _tiny_config():
    return model.GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=2,
        head_dim=8,
        max_seq_len=8,
        sliding_window=4,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.5 / math.sqrt(32),
        qk_mult=1.3,
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
    )


def _one_device_mesh():
    return Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1, 1),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


def _optimizer():
    return GrugMoeMuonHConfig(learning_rate=1e-2, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)


def test_one_epoch_stages_read_every_sft_store_exactly_once():
    stores = {"a": _store(600_000), "b": _store(200_000), "c": _store(50)}
    plan = plan_sft_mixture(stores, batch_size=16, replay_fraction=0.2)
    assert plan.num_blocks > 1
    _, sft_counts = sft_components(stores, plan)
    stages = one_epoch_weight_stages(sft_counts, {"replay/x": 3.0, "replay/y": 1.0}, plan)

    assert len(stages) == plan.num_blocks
    assert [step for step, _ in stages] == [block * plan.block_size // 16 for block in range(plan.num_blocks)]
    draws: dict[str, int] = {}
    for _, weights in stages:
        counts = {name: round(weight * plan.block_size) for name, weight in weights.items()}
        assert sum(counts.values()) == plan.block_size
        assert counts["replay/x"] >= 1 and counts["replay/y"] >= 1
        for name, count in counts.items():
            draws[name] = draws.get(name, 0) + count
    assert {name: draws[name] for name in sft_counts} == sft_counts
    assert draws["replay/x"] + draws["replay/y"] == plan.run_sequences - plan.sft_sequences


def test_stores_smaller_than_the_block_count_share_one_component():
    stores = {"big": _store(1_000_000), "tiny1": _store(9), "tiny2": _store(15)}
    plan = plan_sft_mixture(stores, batch_size=16, replay_fraction=0.2)
    assert 15 < plan.num_blocks <= 24

    components, counts = sft_components(stores, plan)

    assert set(components) == {SFT_COMPONENT_PREFIX + "big", SFT_POOLED_COMPONENT}
    assert counts[SFT_POOLED_COMPONENT] == 24


def test_sft_stores_offer_no_validation_split():
    # Evaluation asks every component for a validation split; the SFT stores hold only train.
    stores = {"a": _store(600_000), "tiny": _store(14)}
    plan = plan_sft_mixture(stores, batch_size=16, replay_fraction=0.2)
    components, _ = sft_components(stores, plan)
    config = LmDataConfig(tokenizer="gpt2", cache_dir=None, components=components)

    assert config.build_caches("validation") == {}


def test_special_token_updates_scale_only_the_listed_rows():
    with jax.set_mesh(_one_device_mesh()):
        updates = jax.tree.map(jnp.ones_like, model.Transformer.init(_tiny_config(), key=jax.random.key(0)))
        scaled = scale_special_token_updates(updates, (3, 9), 4.0)

    embed_scale = np.asarray(scaled.token_embed)[:, 0]
    head_scale = np.asarray(scaled.output_proj)[0, :]
    expected = np.ones(64)
    expected[[3, 9]] = 4.0
    np.testing.assert_array_equal(embed_scale, expected)
    np.testing.assert_array_equal(head_scale, expected)
    np.testing.assert_array_equal(np.asarray(scaled.stacked_blocks.stacked.mlp.router_bias), 1.0)


def test_reseed_copies_anchor_columns_and_zeros_only_their_moments():
    special = SpecialTokenInit(token_ids=(5, 7), anchor_ids=(1, 2), start_step=0, lr_multiplier=2.0)
    with jax.set_mesh(_one_device_mesh()):
        state = initial_state(_tiny_config(), optimizer=_optimizer(), mp=_FP32, key=jax.random.key(0), ema_beta=None)
        # A resumed optimizer has nonzero moments everywhere.
        trained_moments = jax.tree.map(
            lambda x: jnp.ones_like(x) if jnp.issubdtype(x.dtype, jnp.floating) else x, state.opt_state
        )
        state = state.__class__(**{**vars(state), "opt_state": trained_moments})
        before = np.asarray(state.params.output_proj)
        embed_before = np.asarray(state.params.token_embed)
        reseeded = reseed_special_token_columns(state, special, offload_opt_state=False)

    head = np.asarray(reseeded.params.output_proj)
    np.testing.assert_array_equal(head[:, [5, 7]], before[:, [1, 2]])
    others = [i for i in range(64) if i not in (5, 7)]
    np.testing.assert_array_equal(head[:, others], before[:, others])
    np.testing.assert_array_equal(np.asarray(reseeded.params.token_embed), embed_before)

    head_moments = 0
    for path, leaf in jax.tree_util.tree_leaves_with_path(reseeded.opt_state):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            continue
        values = np.asarray(leaf)
        if str(path[-1]) == ".output_proj":
            head_moments += 1
            np.testing.assert_array_equal(values[:, [5, 7]], 0.0)
            np.testing.assert_array_equal(values[:, others], 1.0)
        else:
            np.testing.assert_array_equal(values, 1.0)
    assert head_moments >= 2  # AdamH keeps a first and a second moment for the LM head


@pytest.mark.parametrize("mode", [RouterBiasMode.FROZEN, RouterBiasMode.UPDATE])
def test_frozen_router_bias_keeps_the_restored_betas(mode):
    config = _tiny_config()
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, config.vocab_size, size=(2, 8), dtype=np.int32))
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((2, 8), jnp.float32).at[:, -1].set(0.0))
    # Adam keeps momentum on the router bias, which a frozen bias must not follow.
    optimizer = optax.adam(1e-2)
    with jax.set_mesh(_one_device_mesh()):
        state = initial_state(config, optimizer=optimizer, mp=_FP32, key=jax.random.key(0), ema_beta=None)
        restored_betas = jax.random.normal(jax.random.key(1), state.pending_qb_betas.shape)
        state = state.__class__(**{**vars(state), "pending_qb_betas": restored_betas})
        # The step donates its state, so keep host copies of what it restores.
        restored_betas = np.asarray(restored_betas)
        expected_bias = np.asarray(
            model.apply_qb_betas(state.params, restored_betas).stacked_blocks.stacked.mlp.router_bias
        )
        step = _make_train_step(optimizer, _FP32, z_loss_weight=1e-4, ema_beta=None, router_bias_mode=mode)
        for _ in range(2):
            state, _, _ = step(state, batch)

    betas = np.asarray(state.pending_qb_betas)
    bias = np.asarray(state.params.stacked_blocks.stacked.mlp.router_bias)
    if mode == RouterBiasMode.FROZEN:
        np.testing.assert_array_equal(betas, restored_betas)
        np.testing.assert_allclose(bias, expected_bias, rtol=0, atol=0)
    else:
        assert not np.array_equal(betas, restored_betas)


def _placement(order) -> ExpertPlacement:
    return ExpertPlacement(
        source_checkpoint="s3://bucket/step-0",
        expert_axis_size=1,
        block_experts=len(order[0]),
        order=tuple(tuple(layer) for layer in order),
        loads_from="test",
    )


def test_balanced_order_spreads_hot_experts_so_capacity_stops_dropping():
    # Two hot experts share the first block in expert-id order and overflow it.
    loads = np.array([[10.0, 9.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5]])
    identity = np.arange(8)[None, :]

    order = balanced_expert_order(loads, block_experts=4)

    assert sorted(order[0]) == list(range(8))
    assert projected_drop_fraction(loads, identity, block_experts=4, capacity_factor=1.5) > 0.1
    assert projected_drop_fraction(loads, order, block_experts=4, capacity_factor=1.5) == 0.0


def test_loads_logged_by_a_placed_run_map_back_to_source_order():
    placement = _placement([[2, 0, 3, 1], [1, 3, 0, 2]])
    source_loads = np.array([[4.0, 3.0, 2.0, 1.0], [8.0, 6.0, 7.0, 5.0]])
    # A placed run logs slot i for the source expert order[layer][i].
    logged = np.take_along_axis(source_loads, np.asarray(placement.order), axis=1)

    np.testing.assert_array_equal(
        source_order_loads(logged, placement, source_checkpoint=placement.source_checkpoint), source_loads
    )
    with pytest.raises(ValueError, match="placed relative to"):
        source_order_loads(logged, placement, source_checkpoint="s3://bucket/other")


def _trained_state(config, optimizer, mesh):
    """A restored-looking state: nonzero optimizer moments and QB betas, as an SFT start checkpoint has."""
    with jax.set_mesh(mesh):
        state = initial_state(config, optimizer=optimizer, mp=_FP32, key=jax.random.key(0), ema_beta=None)
        keys = iter(jax.random.split(jax.random.key(1), len(jax.tree.leaves(state.opt_state)) + 1))

        def noise_like(x):
            # Positive, so Adam's second moment stays valid.
            noise = jax.random.uniform(next(keys), x.shape, x.dtype, minval=0.5, maxval=1.5)
            return reshard(noise, jax.typeof(x).sharding.spec)

        moments = jax.tree.map(lambda x: noise_like(x) if jnp.issubdtype(x.dtype, jnp.floating) else x, state.opt_state)
        betas = noise_like(state.pending_qb_betas)
        return state.__class__(**{**vars(state), "opt_state": moments, "pending_qb_betas": betas})


def _assert_trees_close(a, b):
    for (path, x), y in zip(jax.tree_util.tree_leaves_with_path(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(
            np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-6, err_msg=jax.tree_util.keystr(path)
        )


def _expert_sharded_mesh(devices):
    return Mesh(
        np.asarray(devices).reshape(1, 2, 2, 1, 1),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


@pytest.mark.multidevice
# Compiling the expert-parallel training step can exceed 60 seconds on CI workers.
@pytest.mark.timeout(120)
def test_expert_placement_commutes_with_a_training_step():
    # Placing then stepping equals stepping then placing only if every expert-indexed parameter and
    # optimizer moment moved together; a missed leaf pairs an expert with another expert's state.
    config = _tiny_config()
    placement = _placement([[2, 0, 3, 1], [1, 3, 0, 2]])
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, config.vocab_size, size=(4, 8), dtype=np.int32))
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0))
    optimizer = _optimizer()
    step = _make_train_step(optimizer, _FP32, z_loss_weight=1e-4, ema_beta=None, router_bias_mode=RouterBiasMode.FROZEN)

    with use_test_devices(4) as devices:
        mesh = _expert_sharded_mesh(devices)
        with jax.set_mesh(mesh):
            placed_first, placed_metrics, _ = step(
                permute_experts(_trained_state(config, optimizer, mesh), placement), batch
            )
            stepped, metrics, _ = step(_trained_state(config, optimizer, mesh), batch)
            stepped_then_placed = permute_experts(stepped, placement)
        np.testing.assert_allclose(float(placed_metrics["train/loss"]), float(metrics["train/loss"]), rtol=1e-6)
        _assert_trees_close(placed_first.params, stepped_then_placed.params)
        _assert_trees_close(placed_first.opt_state, stepped_then_placed.opt_state)
        np.testing.assert_array_equal(
            np.asarray(placed_first.pending_qb_betas), np.asarray(stepped_then_placed.pending_qb_betas)
        )


@pytest.mark.multidevice
def test_expert_placement_moves_expert_sharded_leaves():
    config = _tiny_config()
    placement = _placement([[3, 2, 1, 0], [1, 0, 3, 2]])
    order = np.asarray(placement.order)
    with use_test_devices(4) as devices:
        mesh = _expert_sharded_mesh(devices)
        state = _trained_state(config, _optimizer(), mesh)
        mlp = state.params.stacked_blocks.stacked.mlp
        before = {
            "w_gate": np.asarray(mlp.expert_mlp.w_gate),
            "router": np.asarray(mlp.router),
            "bias": np.asarray(mlp.router_bias),
        }
        with jax.set_mesh(mesh):
            placed = permute_experts(state, placement).params.stacked_blocks.stacked.mlp
        after = {
            "w_gate": np.asarray(placed.expert_mlp.w_gate),
            "router": np.asarray(placed.router),
            "bias": np.asarray(placed.router_bias),
        }

    layers = np.arange(order.shape[0])[:, None]
    np.testing.assert_array_equal(after["w_gate"], before["w_gate"][layers, order])
    np.testing.assert_array_equal(after["bias"], before["bias"][layers, order])
    expected_router = np.stack([router[:, o] for router, o in zip(before["router"], order, strict=True)])
    np.testing.assert_array_equal(after["router"], expected_router)


def test_expert_placement_round_trips_through_its_inverse():
    config = _tiny_config()
    placement = _placement([[2, 0, 3, 1], [1, 3, 0, 2]])
    mesh = _one_device_mesh()
    original = _trained_state(config, optax.adam(1e-2), mesh)
    # Placement donates the leaves it moves, so compare against host copies.
    expected = jax.tree.map(np.asarray, original)
    with jax.set_mesh(mesh):
        placed = permute_experts(original, placement)
        moved = np.asarray(placed.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate)
        restored = permute_experts(placed, placement.inverse())

    assert not np.array_equal(moved, expected.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate)
    for (path, want), have in zip(jax.tree_util.tree_leaves_with_path(expected), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(np.asarray(have), want, err_msg=jax.tree_util.keystr(path))


def test_expert_placement_moves_host_offloaded_optimizer_state():
    # The hero offloads optimizer state to pinned host memory; placement must move those leaves too.
    config = _tiny_config()
    placement = _placement([[2, 0, 3, 1], [1, 3, 0, 2]])
    order = np.asarray(placement.order)
    mesh = _one_device_mesh()
    with jax.set_mesh(mesh):
        # The trainer builds its state under jit, where the offload's memory-kind moves can trace.
        state = jax.jit(
            lambda key: initial_state(
                config, optimizer=_optimizer(), mp=_FP32, key=key, ema_beta=None, offload_opt_state=True
            )
        )(jax.random.key(0))
        # Fresh moments are zero, and permuted zeros equal zeros, so give the host leaves distinct values.
        rng = np.random.default_rng(1)

        def nonzero_on_host(leaf):
            if not (eqx.is_array(leaf) and leaf.sharding.memory_kind == "pinned_host"):
                return leaf
            return jax.device_put(rng.uniform(0.5, 1.5, leaf.shape).astype(leaf.dtype), leaf.sharding)

        state = eqx.tree_at(lambda s: s.opt_state, state, jax.tree.map(nonzero_on_host, state.opt_state))
        host_leaves = {
            jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_leaves_with_path(state.opt_state)
            if eqx.is_array(leaf) and leaf.sharding.memory_kind == "pinned_host"
        }
        placed = permute_experts(state, placement)

    gate_moments = 0
    layers = np.arange(order.shape[0])[:, None]
    for path, leaf in jax.tree_util.tree_leaves_with_path(placed.opt_state):
        key = jax.tree_util.keystr(path)
        if key not in host_leaves:
            continue
        assert leaf.sharding.memory_kind == "pinned_host"
        if key.endswith(".expert_mlp.w_gate"):
            gate_moments += 1
            np.testing.assert_array_equal(np.asarray(leaf), host_leaves[key][layers, order])
    assert gate_moments >= 1


def _write_checkpoint_metadata(path, placement: ExpertPlacement | None) -> str:
    path.mkdir(parents=True)
    recorded = {} if placement is None else placement.checkpoint_metadata()
    (path / "metadata.json").write_text(json.dumps({"step": 0, "timestamp": "2026-11-09T00:00:00", **recorded}))
    return str(path)


def test_restore_places_only_the_source_and_trusts_only_a_matching_record(tmp_path):
    config = _tiny_config()
    mesh = _one_device_mesh()
    source = str(tmp_path / "source")
    placement = dataclasses.replace(_placement([[2, 0, 3, 1], [1, 3, 0, 2]]), source_checkpoint=source)
    other = dataclasses.replace(placement, order=((0, 1, 2, 3), (0, 1, 2, 3)))
    _write_checkpoint_metadata(tmp_path / "source", None)
    placed_save = _write_checkpoint_metadata(tmp_path / "placed" / "step-5", placement)
    unrecorded_save = _write_checkpoint_metadata(tmp_path / "unrecorded" / "step-5", None)
    other_save = _write_checkpoint_metadata(tmp_path / "other" / "step-5", other)

    def gate(state):
        return np.asarray(state.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate)

    with jax.set_mesh(mesh):
        state = _trained_state(config, _optimizer(), mesh)
        before = gate(state)
        layers = np.arange(2)[:, None]
        np.testing.assert_array_equal(
            gate(_place_restored_experts(state, placement, loaded_checkpoint=source)),
            before[layers, np.asarray(placement.order)],
        )
        state = _trained_state(config, _optimizer(), mesh)
        np.testing.assert_array_equal(
            gate(_place_restored_experts(state, placement, loaded_checkpoint=placed_save)), before
        )
        np.testing.assert_array_equal(gate(_place_restored_experts(state, None, loaded_checkpoint=source)), before)
        with pytest.raises(ValueError, match="records no expert placement"):
            _place_restored_experts(state, placement, loaded_checkpoint=unrecorded_save)
        with pytest.raises(ValueError, match=f"this run uses expert placement {placement.fingerprint}"):
            _place_restored_experts(state, placement, loaded_checkpoint=other_save)
        with pytest.raises(ValueError, match="this run uses no expert placement"):
            _place_restored_experts(state, None, loaded_checkpoint=placed_save)


def _mochi_prepared_data(tmp_path, train_weights):
    names = {name for _, weights in train_weights for name in weights}
    components = {name: DatasetComponent(source=UrlDatasetSourceConfig(train_urls=[])) for name in names}
    manifest = LmDataConfig(
        tokenizer="tokenizer", auto_build_caches=False, components=components, train_weights=train_weights
    )
    (tmp_path / "data.json").write_text(json.dumps(draccus.encode(manifest)))
    step = ArtifactStep.adopt("documents/sft-mixes/fixture", "2026.01.01", str(tmp_path), kind=Artifact, read_only=True)
    ctx = StepContext.for_run(str(tmp_path / "out"), str(tmp_path), deps=(step,))
    return _prepared_data_config(ctx, PreparedData(step, "data.json", "tokenizer"), 393491)


def test_mochi_prepared_data_collapses_identical_weight_stages(tmp_path):
    # The stage steps are counted at the manifest's batch size, which is not Mochi's.
    weights = {"sft/a": 0.9, "pretrain/b": 0.1}
    config = _mochi_prepared_data(tmp_path, [(0, weights), (250, weights), (500, weights)])

    assert config.train_weights == weights
    assert config.mixture_start_step == 393491


def test_mochi_prepared_data_rejects_differing_weight_stages(tmp_path):
    with pytest.raises(ValueError, match="stages differ"):
        _mochi_prepared_data(tmp_path, [(0, {"sft/a": 0.9, "pretrain/b": 0.1}), (250, {"sft/a": 1.0})])


def test_proxy_gain_constraint_preserves_adam_direction_and_deeper_layers():
    config = dataclasses.replace(_tiny_config(), num_layers=4, latent_dim=16)
    tokens = jax.random.randint(jax.random.key(1), (2, 8), 0, config.vocab_size)
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((2, 8), jnp.float32).at[:, -1].set(0.0))
    optimizer = optax.adam(1e-2)

    def train(layers):
        cfg = dataclasses.replace(config, unit_gain_layers=layers)
        state = initial_state(cfg, optimizer=optimizer, mp=_FP32, key=jax.random.key(0), ema_beta=None)
        step = _make_train_step(optimizer, _FP32, z_loss_weight=1e-4, ema_beta=None)
        state, _, _ = step(state, batch)
        return np.asarray(state.params.stacked_blocks.stacked.mlp.latent_norm.weight)

    with jax.set_mesh(_one_device_mesh()):
        raw, projected = train(0), train(3)
    rms = np.sqrt(np.mean(raw[:3] ** 2, axis=-1, keepdims=True))
    assert np.max(np.abs(rms - 1)) > 1e-5
    np.testing.assert_allclose(projected[:3], raw[:3] / rms, atol=2e-6)
    np.testing.assert_allclose(projected[3], raw[3], atol=2e-6)


def test_proxy_pinned_gain_step_lowers_with_fp32_master():
    # CPU backends cannot execute the pinned-host transfer. Trace the same path as GPU training.
    mode = MasterParamMode.FP32_PINNED_HOST
    mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    cfg = dataclasses.replace(_tiny_config(), num_layers=4, latent_dim=16, unit_gain_layers=3)
    batch = GrugLmExample(tokens=jnp.ones((2, 8), jnp.int32), loss_weight=jnp.ones((2, 8), jnp.float32))
    optimizer = optax.adam(0.01)
    with jax.set_mesh(_one_device_mesh()):
        state = jax.eval_shape(
            lambda key: initial_state(cfg, optimizer=optimizer, mp=mp, key=key, ema_beta=None, master_param_mode=mode),
            jax.random.key(0),
        )
        step = _make_train_step(optimizer, mp, z_loss_weight=1e-4, ema_beta=None, master_param_mode=mode)
        updated, _, _ = step.lower(state, batch).out_info
    assert updated.params.stacked_blocks.stacked.mlp.latent_norm.weight.dtype == jnp.bfloat16
    assert updated.master_params.stacked_blocks.stacked.mlp.latent_norm.weight.dtype == jnp.float32


def test_proxy_shallow_loss_expires_and_only_updates_first_attention():
    cfg = dataclasses.replace(_tiny_config(), latent_dim=16, shallow_loss_steps=256)
    tokens = jax.random.randint(jax.random.key(1), (2, 8), 0, cfg.vocab_size)
    weights = jnp.ones_like(tokens, dtype=jnp.float32).at[:, -1].set(0)

    def loss(params, step):
        return params.next_token_loss(tokens, weights, completed_steps=step, reduction="mean")

    with jax.set_mesh(_one_device_mesh()):
        params = initial_state(cfg, optimizer=optax.adam(0.01), mp=_FP32, key=jax.random.key(0), ema_beta=None).params
        evaluate = jax.jit(jax.value_and_grad(loss))
        active, a = evaluate(params, jnp.array(255))
        expired, b = evaluate(params, jnp.array(256))
        normal = jax.jit(loss)(params, None)
    assert active > expired
    np.testing.assert_allclose(expired, normal, rtol=1e-5)
    np.testing.assert_array_equal(a.token_embed, b.token_embed)
    np.testing.assert_array_equal(a.output_proj, b.output_proj)
    first, second = a.stacked_blocks.stacked, b.stacked_blocks.stacked
    np.testing.assert_array_equal(first.mlp.router, second.mlp.router)
    np.testing.assert_array_equal(first.attn.w_q[1], second.attn.w_q[1])
    assert np.linalg.norm(first.attn.w_q[0] - second.attn.w_q[0]) > 0


def test_proxy_llal_loss_schedule_gradient_coverage_and_eval_absence():
    base_cfg = dataclasses.replace(_tiny_config(), num_layers=3, latent_dim=16)
    llal_cfg = dataclasses.replace(base_cfg, llal_steps=512)
    assert canonical_json(base_cfg) != canonical_json(llal_cfg)
    assert "llal_steps" not in canonical_json(base_cfg)

    tokens = jax.random.randint(jax.random.key(1), (2, 8), 0, base_cfg.vocab_size)
    # Packed two-document sequences with document boundary and trailing padding zeroed in loss_weight.
    segment_ids = jnp.array([[0, 0, 0, 1, 1, 1, 1, -1], [0, 0, 0, 0, 1, 1, -1, -1]], dtype=jnp.int32)
    mask = AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids))
    weights = jnp.array([[1, 1, 0, 1, 1, 1, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0]], dtype=jnp.float32)

    def loss_fn(params, step):
        return params.next_token_loss(tokens, weights, mask=mask, completed_steps=step, reduction="mean")

    with jax.set_mesh(_one_device_mesh()):
        base_params = model.Transformer.init(base_cfg, key=jax.random.key(0))
        llal_params = model.Transformer.init(llal_cfg, key=jax.random.key(0))
        assert base_params.llal_norm is None
        assert llal_params.llal_norm is not None
        np.testing.assert_array_equal(np.asarray(llal_params.llal_norm.weight), np.ones((base_cfg.hidden_dim,)))
        # Every shared parameter keeps bitwise-identical initialization under the same PRNG key.
        base_without_cfg = eqx.tree_at(lambda m: m.llal_norm, llal_params, None)
        for actual, expected in zip(
            jax.tree.leaves(eqx.filter(base_without_cfg, eqx.is_array)),
            jax.tree.leaves(eqx.filter(base_params, eqx.is_array)),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

        # Independent reference for block-0 hidden state and LLAL cross-entropy loss.
        h_embed = llal_params.embed_gated_norm(llal_params.embed_norm(llal_params.token_embed[tokens]))
        block0 = llal_params.stacked_blocks.get_layer(0)
        block0_mask = AttentionMask(
            is_causal=True, sliding_window=llal_cfg.sliding_window, segment_ids=(segment_ids, segment_ids)
        )
        h_block0, _ = block0(h_embed, block0_mask, disable_rope=False, is_global=False, layer_index=0)
        ref_logits = np.asarray(
            jnp.einsum("bsh,hv->bsv", llal_params.llal_norm(h_block0), llal_params.output_proj, out_sharding=P()).astype(
                jnp.float32
            )
        )
        labels_np = np.pad(np.asarray(tokens)[:, 1:], ((0, 0), (0, 1)))
        shifted = ref_logits - ref_logits.max(axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
        ref_per_tok = -np.take_along_axis(log_probs, labels_np[..., None], axis=-1)[..., 0]
        weights_np = np.asarray(weights)
        ref_aux_ce = float(np.sum(ref_per_tok * weights_np) / np.sum(weights_np))

        val_and_grad = jax.jit(jax.value_and_grad(loss_fn))
        base_val, base_grad = val_and_grad(base_params, jnp.array(0, dtype=jnp.int32))
        for step in (0, 128, 256, 511, 512, 600):
            val, _ = val_and_grad(llal_params, jnp.array(step, dtype=jnp.int32))
            expected_weight = 0.1 * max(1.0 - step / 512.0, 0.0)
            np.testing.assert_allclose(float(val), float(base_val) + expected_weight * ref_aux_ce, rtol=1e-5, atol=1e-5)

        _, active_grad = val_and_grad(llal_params, jnp.array(0, dtype=jnp.int32))
        expired_val, expired_grad = val_and_grad(llal_params, jnp.array(512, dtype=jnp.int32))
        # Eval (completed_steps=None) must ignore llal_norm even after llal_norm has been trained.
        mutated = eqx.tree_at(lambda m: m.llal_norm.weight, llal_params, jnp.full((base_cfg.hidden_dim,), 3.5))
        eval_val = jax.jit(loss_fn)(mutated, None)
        np.testing.assert_allclose(float(expired_val), float(base_val), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(float(eval_val), float(base_val), rtol=1e-6, atol=1e-6)

        # Inference export omits the temporary llal_norm.
        base_export = model.grugmoe_inference_state_dict(base_params)
        llal_export = model.grugmoe_inference_state_dict(mutated)
        assert set(llal_export) == set(base_export)

    # Expired gradients: zero on llal_norm and identical to base everywhere else.
    np.testing.assert_array_equal(np.asarray(expired_grad.llal_norm.weight), 0.0)
    expired_shared = eqx.tree_at(lambda m: m.llal_norm, expired_grad, None)
    for actual, expected in zip(
        jax.tree.leaves(eqx.filter(expired_shared, eqx.is_array)),
        jax.tree.leaves(eqx.filter(base_grad, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-6)

    # Active gradients: llal_norm and entire shallow trunk (embed + layer 0 attn, routed, shared) receive aux grad.
    assert np.linalg.norm(np.asarray(active_grad.llal_norm.weight)) > 0
    for leaf_a, leaf_b in (
        (active_grad.token_embed, base_grad.token_embed),
        (active_grad.embed_norm.weight, base_grad.embed_norm.weight),
        (active_grad.embed_gated_norm.w_down, base_grad.embed_gated_norm.w_down),
        (active_grad.embed_gated_norm.w_up, base_grad.embed_gated_norm.w_up),
    ):
        assert np.linalg.norm(np.asarray(leaf_a) - np.asarray(leaf_b)) > 0

    a_blocks, b_blocks = active_grad.stacked_blocks.stacked, base_grad.stacked_blocks.stacked
    layer0_targets = (
        a_blocks.rms_attn.weight,
        a_blocks.attn_gated_norm.w_down,
        a_blocks.attn_gated_norm.w_up,
        a_blocks.attn.w_q,
        a_blocks.attn.w_k,
        a_blocks.attn.w_v,
        a_blocks.attn.w_o,
        a_blocks.attn.attn_gate,
        a_blocks.rms_mlp.weight,
        a_blocks.mlp_gated_norm.w_down,
        a_blocks.mlp_gated_norm.w_up,
        a_blocks.mlp.router,
        a_blocks.mlp.w_latent_down,
        a_blocks.mlp.latent_norm.weight,
        a_blocks.mlp.expert_mlp.w_gate,
        a_blocks.mlp.expert_mlp.w_up,
        a_blocks.mlp.expert_mlp.w_down,
        a_blocks.mlp.w_latent_up,
        a_blocks.shared[0].w_gate,
        a_blocks.shared[0].w_up,
        a_blocks.shared[0].w_down,
    )
    base_targets = (
        b_blocks.rms_attn.weight,
        b_blocks.attn_gated_norm.w_down,
        b_blocks.attn_gated_norm.w_up,
        b_blocks.attn.w_q,
        b_blocks.attn.w_k,
        b_blocks.attn.w_v,
        b_blocks.attn.w_o,
        b_blocks.attn.attn_gate,
        b_blocks.rms_mlp.weight,
        b_blocks.mlp_gated_norm.w_down,
        b_blocks.mlp_gated_norm.w_up,
        b_blocks.mlp.router,
        b_blocks.mlp.w_latent_down,
        b_blocks.mlp.latent_norm.weight,
        b_blocks.mlp.expert_mlp.w_gate,
        b_blocks.mlp.expert_mlp.w_up,
        b_blocks.mlp.expert_mlp.w_down,
        b_blocks.mlp.w_latent_up,
        b_blocks.shared[0].w_gate,
        b_blocks.shared[0].w_up,
        b_blocks.shared[0].w_down,
    )
    for actual, expected in zip(layer0_targets, base_targets, strict=True):
        assert np.linalg.norm(np.asarray(actual[0]) - np.asarray(expected[0])) > 0
        # Deeper blocks (layers 1..L-1) receive zero auxiliary gradient.
        np.testing.assert_allclose(np.asarray(actual[1:]), np.asarray(expected[1:]), rtol=1e-5, atol=1e-6)

    # Shared LM head and final norms receive zero auxiliary gradient.
    np.testing.assert_allclose(
        np.asarray(active_grad.output_proj), np.asarray(base_grad.output_proj), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(active_grad.final_norm.weight), np.asarray(base_grad.final_norm.weight), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(active_grad.final_gated_norm.w_down),
        np.asarray(base_grad.final_gated_norm.w_down),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(active_grad.final_gated_norm.w_up),
        np.asarray(base_grad.final_gated_norm.w_up),
        rtol=1e-5,
        atol=1e-6,
    )


def test_proxy_llal_optimizer_routing_and_pinned_host_lowering():
    opt_cfg = GrugMoeMuonHConfig(learning_rate=1e-2, adam_lr=1e-2, warmup=0, use_syrk=False)
    adam_opt = optax.adam(1e-2)
    cfg = dataclasses.replace(_tiny_config(), num_layers=3, latent_dim=16, llal_steps=2)
    tokens = jax.random.randint(jax.random.key(2), (2, 8), 0, cfg.vocab_size)
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((2, 8), jnp.float32).at[:, -1].set(0.0))

    with jax.set_mesh(_one_device_mesh()):
        state = initial_state(cfg, optimizer=adam_opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
        mask = opt_cfg.create_mask(state.params)
        assert mask.llal_norm.weight == "adam"
        step = _make_train_step(adam_opt, _FP32, z_loss_weight=1e-4, ema_beta=None)
        before_norm = np.asarray(state.params.llal_norm.weight)
        state, m0, _ = step(state, batch)
        after_s0 = np.asarray(state.params.llal_norm.weight)
        state, m1, _ = step(state, batch)
        state, m2, _ = step(state, batch)
        assert np.linalg.norm(after_s0 - before_norm) > 0
        # During active steps train/loss exceeds train/cross_entropy_loss; past step 2 they match exactly.
        assert float(m0["train/loss"]) > float(m0["train/cross_entropy_loss"])
        assert float(m1["train/loss"]) > float(m1["train/cross_entropy_loss"])
        np.testing.assert_allclose(float(m2["train/loss"]), float(m2["train/cross_entropy_loss"]), rtol=1e-6, atol=1e-6)

        # Verify FP32 pinned-host master + offload_carry remat lowering and conditional CE skip in HLO.
        pinned_mode = MasterParamMode.FP32_PINNED_HOST
        bf16_mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
        pinned_cfg = dataclasses.replace(cfg, llal_steps=512, remat_mode=model.OFFLOAD_CARRY_REMAT_MODE)
        pinned_state = jax.eval_shape(
            lambda key: initial_state(
                pinned_cfg, optimizer=adam_opt, mp=bf16_mp, key=key, ema_beta=None, master_param_mode=pinned_mode
            ),
            jax.random.key(0),
        )
        pinned_step = _make_train_step(
            adam_opt, bf16_mp, z_loss_weight=1e-4, ema_beta=None, master_param_mode=pinned_mode
        )
        lowered = pinned_step.lower(pinned_state, batch)
        updated, _, _ = lowered.out_info
        assert updated.params.llal_norm.weight.dtype == jnp.bfloat16
        assert updated.master_params.llal_norm.weight.dtype == jnp.float32
        assert "conditional(" in lowered.as_text("hlo")


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_proxy_llal_sharding_and_proxy_eval_on_ep4_mesh():
    base_cfg = dataclasses.replace(
        _tiny_config(), num_layers=3, latent_dim=16, num_experts=8, moe_implementation="ring_gather_combine"
    )
    llal_cfg = dataclasses.replace(base_cfg, llal_steps=2)
    tokens = jnp.asarray(np.random.default_rng(7).integers(0, base_cfg.vocab_size, size=(4, 8), dtype=np.int32))
    segment_ids = jnp.array(
        [[0, 0, 0, 1, 1, 1, 1, -1], [0, 0, 0, 0, 1, 1, -1, -1], [0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, -1]],
        dtype=jnp.int32,
    )
    batch = GrugLmExample(
        tokens=tokens,
        loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0),
        attn_mask=AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids)),
    )
    optimizer = _optimizer()
    step = _make_train_step(optimizer, _FP32, z_loss_weight=1e-4, ema_beta=None)

    with use_test_devices(4) as devices:
        mesh = Mesh(
            np.asarray(devices, dtype=object).reshape(1, 1, 4, 1, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            state = initial_state(llal_cfg, optimizer=optimizer, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            before_norm = np.asarray(state.params.llal_norm.weight)
            state, m0, _ = step(state, batch)
            assert np.linalg.norm(np.asarray(state.params.llal_norm.weight) - before_norm) > 0
            state, m1, _ = step(state, batch)
            state, m2, _ = step(state, batch)
            assert float(m0["train/loss"]) > float(m0["train/cross_entropy_loss"])
            assert float(m1["train/loss"]) > float(m1["train/cross_entropy_loss"])
            np.testing.assert_allclose(
                float(m2["train/loss"]), float(m2["train/cross_entropy_loss"]), rtol=1e-6, atol=1e-6
            )
            # Also verify MuonH + FP32 pinned-host master lowers cleanly on EP4.
            pinned_mode = MasterParamMode.FP32_PINNED_HOST
            bf16_mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
            pinned_cfg = dataclasses.replace(llal_cfg, llal_steps=512, remat_mode=model.OFFLOAD_CARRY_REMAT_MODE)
            pinned_state = jax.eval_shape(
                lambda key: initial_state(
                    pinned_cfg, optimizer=optimizer, mp=bf16_mp, key=key, ema_beta=None, master_param_mode=pinned_mode
                ),
                jax.random.key(0),
            )
            pinned_step = _make_train_step(
                optimizer, bf16_mp, z_loss_weight=1e-4, ema_beta=None, master_param_mode=pinned_mode
            )
            lowered = pinned_step.lower(pinned_state, batch)
            updated, _, _ = lowered.out_info
            assert updated.params.llal_norm.weight.dtype == jnp.bfloat16
            assert updated.master_params.llal_norm.weight.dtype == jnp.float32
            assert "conditional(" in lowered.as_text("hlo")

        # Verify _proxy_score on expert-collapsed eval mesh ignores llal_norm and matches base.
        eval_mesh = expert_collapsed_eval_mesh(mesh)
        with jax.set_mesh(eval_mesh):
            moved = _move_tree_to_eval_mesh(state.params, mesh)
            eval_model = _to_dropless_local(moved, implementation="scatter")
            mutated_eval = eqx.tree_at(lambda m: m.llal_norm.weight, eval_model, jnp.full((base_cfg.hidden_dim,), 5.0))
            eval_tokens = jax.device_put(tokens, NamedSharding(eval_mesh, P(("replica_dcn", "data", "expert"), None)))
            keep_all = jax.device_put(jnp.ones((base_cfg.num_layers,), dtype=jnp.bool_), NamedSharding(eval_mesh, P()))
            keep_no_l0 = keep_all.at[0].set(False)
            loss_a = _proxy_score(eval_model, eval_tokens, keep_all, keep_all)
            loss_b = _proxy_score(mutated_eval, eval_tokens, keep_all, keep_all)
            loss_muted = _proxy_score(eval_model, eval_tokens, keep_no_l0, keep_all)
            np.testing.assert_array_equal(np.asarray(loss_a), np.asarray(loss_b))
            assert not np.array_equal(np.asarray(loss_a), np.asarray(loss_muted))


def test_proxy_bias_only_halves_centered_early_offsets():
    cfg = dataclasses.replace(_tiny_config(), num_layers=4, half_bias_layers=3)
    with jax.set_mesh(_one_device_mesh()):
        params = initial_state(cfg, optimizer=optax.adam(0.01), mp=_FP32, key=jax.random.key(0), ema_beta=None).params
        beta = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
        adjusted = model.apply_qb_betas(params, beta)
    bias = adjusted.stacked_blocks.stacked.mlp.router_bias
    centered = beta.mean(axis=-1, keepdims=True) - beta
    np.testing.assert_array_equal(bias[:3], 0.5 * centered[:3])
    np.testing.assert_array_equal(bias[3], centered[3])


@pytest.mark.parametrize("arm", [model.NeuronTreatment.SHRINK, model.NeuronTreatment.FLOOR, model.NeuronTreatment.SPLIT])
def test_proxy_cohorts(arm):
    cfg = dataclasses.replace(_tiny_config(), num_layers=4, latent_dim=16, neuron_treatment=arm)

    def weights(m):
        e = m.stacked_blocks.stacked.mlp.expert_mlp
        return e.w_gate, e.w_up, e.w_down

    with jax.set_mesh(_one_device_mesh()):
        net = model.Transformer.init(cfg, key=jax.random.key(1))
        gate, up, down = weights(net)
        # Ensure the first slot can donate to the second.
        net = eqx.tree_at(
            weights,
            net,
            (
                gate.at[..., 0].set(0.11, out_sharding=gate.sharding).at[..., 1].set(0, out_sharding=gate.sharding),
                up.at[..., 0].set(0.11, out_sharding=up.sharding).at[..., 1].set(0, out_sharding=up.sharding),
                down.at[..., 0, :]
                .set(0.11, out_sharding=down.sharding)
                .at[..., 1, :]
                .set(0, out_sharding=down.sharding),
            ),
        )
        new = jax.jit(_edit_routed_units)(net)
        if arm == model.NeuronTreatment.FLOOR:
            new = jax.jit(lambda x: _edit_routed_units(x, floor_only=True))(new)
    for initial, after in zip(weights(net), weights(new), strict=True):
        np.testing.assert_array_equal(np.asarray(initial)[1::2], np.asarray(after)[1::2])
    g, u, d = map(np.asarray, weights(new))
    if arm == model.NeuronTreatment.SPLIT:
        np.testing.assert_array_equal(g[::2, :, :, 0], g[::2, :, :, 1])
        np.testing.assert_array_equal(u[::2, :, :, 0], u[::2, :, :, 1])
        np.testing.assert_allclose(d[::2, :, 0, :] + d[::2, :, 1, :], 0.11, rtol=1e-6)
    else:
        expected = 0.011 if arm == model.NeuronTreatment.SHRINK else 0.3 / math.sqrt(48)
        np.testing.assert_allclose(g[::2, :, :, 0], expected, rtol=1e-6)
        np.testing.assert_allclose(d[::2, :, 0, :], expected, rtol=1e-6)
        np.testing.assert_array_equal(g[::2, :, :, 2:], np.asarray(gate)[::2, :, :, 2:])


def test_shift128_matches_base_physical_params_flops_and_ep4_sharding():
    base_cfg = model.GrugModelConfig(
        vocab_size=128_256,
        hidden_dim=512,
        intermediate_dim=256,
        shared_expert_intermediate_dim=256,
        num_shared_experts=2,
        num_experts=384,
        num_experts_per_token=8,
        latent_dim=256,
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=10_000,
        num_layers=24,
        num_heads=4,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=128,
        max_seq_len=4096,
        sliding_window=2048,
        global_every=4,
        capacity_factor=None,
        sconv=True,
        moe_implementation="ragged_all_to_all",
        report_capacity_overflow=True,
        proxy_activations=True,
        rope_fused=True,
    )
    shift_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="shift128",
        num_experts=512,
        early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=128),
    )

    assert "early_layer_experts" not in canonical_json(base_cfg)
    assert shift_cfg.experts_per_layer() == (128,) * 8 + (512,) * 16
    assert sum(shift_cfg.experts_per_layer()) == 24 * 384 == 9216
    validate_model_split(shift_cfg, context_axis_size=1, expert_axis_size=4)
    validate_model_split(shift_cfg, context_axis_size=1, expert_axis_size=8)
    with pytest.raises(ValueError, match="must be divisible"):
        validate_model_split(
            dataclasses.replace(shift_cfg, early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=126)),
            context_axis_size=1,
            expert_axis_size=4,
        )

    axis_names = ("replica_dcn", "data", "expert", "context", "model")
    ep4_mesh = AbstractMesh((1, 1, 4, 1, 1), axis_names, axis_types=(AxisType.Explicit,) * 5)
    with use_abstract_mesh(ep4_mesh):
        base_tree = eqx.filter_eval_shape(lambda: model.Transformer.init(base_cfg, key=jax.random.PRNGKey(0)))
        shift_tree = eqx.filter_eval_shape(lambda: model.Transformer.init(shift_cfg, key=jax.random.PRNGKey(0)))

    def total_params(tree):
        return sum(int(math.prod(leaf.shape)) for leaf in jax.tree.leaves(tree) if hasattr(leaf, "shape"))

    assert base_tree.early_blocks is None
    assert shift_tree.early_blocks is not None
    assert shift_tree.early_blocks.stacked.mlp.expert_mlp.w_gate.shape == (8, 128, 256, 256)
    assert shift_tree.stacked_blocks.stacked.mlp.expert_mlp.w_gate.shape == (16, 512, 256, 256)
    assert shift_tree.early_blocks.stacked.mlp.router.shape == (8, 512, 128)
    assert shift_tree.stacked_blocks.stacked.mlp.router.shape == (16, 512, 512)
    assert shift_tree.early_blocks.stacked.mlp.expert_mlp.w_gate.sharding.spec == P(
        None, ("expert", "context"), "data", "model"
    )
    assert shift_tree.stacked_blocks.stacked.mlp.expert_mlp.w_gate.sharding.spec == P(
        None, ("expert", "context"), "data", "model"
    )
    assert total_params(shift_tree) == total_params(base_tree)
    assert _compute_flops(model_config=shift_cfg)[0] == _compute_flops(model_config=base_cfg)[0]


@pytest.mark.multidevice
@pytest.mark.timeout(120)
@pytest.mark.parametrize("qb_estimator", [model.QbEstimator.HIST, model.QbEstimator.TOPK])
def test_two_group_train_step_preserves_muonh_bank_norms_and_qb_routing(qb_estimator):
    cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=4,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=16,
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=8),
        qb_estimator=qb_estimator,
        qb_hist_bins=64,
        capacity_factor=None,
        moe_implementation="ring_gather_combine",
        report_capacity_overflow=True,
        proxy_activations=True,
        proxy_architecture="shift128",
    )
    tokens = jax.random.randint(jax.random.key(3), (4, 8), 0, cfg.vocab_size)
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0))
    opt = GrugMoeMuonHConfig(learning_rate=0.05, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)
    watch_cfg = WatchConfig(interval=1, split_scan_layers=True)

    def bank_norms(tree):
        early = np.sqrt(
            np.sum(
                np.square(np.asarray(tree.early_blocks.stacked.mlp.expert_mlp.w_gate, dtype=np.float64)),
                axis=(1, 2, 3),
            )
        )
        late = np.sqrt(
            np.sum(
                np.square(np.asarray(tree.stacked_blocks.stacked.mlp.expert_mlp.w_gate, dtype=np.float64)),
                axis=(1, 2, 3),
            )
        )
        return early, late

    with use_test_devices(4):
        if len(jax.devices()) != 4:
            pytest.skip("requires 4 logical devices")
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=4, context_axis_size=1)
        with jax.set_mesh(mesh):
            state0 = initial_state(cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            early_init_norm, late_init_norm = bank_norms(state0.params)
            early_init_w = np.asarray(state0.params.early_blocks.stacked.mlp.expert_mlp.w_gate)
            late_init_w = np.asarray(state0.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate)

            step = _make_train_step(
                opt, _FP32, z_loss_weight=1e-4, ema_beta=None, watch_config=watch_cfg, proxy_metrics=True
            )
            state1, metrics1, watch1 = step(state0, batch)
            state2, metrics2, _ = step(state1, batch)

    assert np.isfinite(float(metrics1["train/loss"]))
    assert np.isfinite(float(metrics2["train/loss"]))
    assert isinstance(state1.pending_qb_betas, tuple)
    assert (state1.pending_qb_betas[0].shape, state1.pending_qb_betas[1].shape) == ((2, 8), (2, 16))

    # Each group's router_bias is centered over its own expert count after applying pending QB betas.
    early_bias = np.asarray(state2.params.early_blocks.stacked.mlp.router_bias)
    late_bias = np.asarray(state2.params.stacked_blocks.stacked.mlp.router_bias)
    assert early_bias.shape == (2, 8)
    assert late_bias.shape == (2, 16)
    np.testing.assert_allclose(early_bias.mean(axis=-1), 0.0, atol=1e-5)
    np.testing.assert_allclose(late_bias.mean(axis=-1), 0.0, atol=1e-5)

    # MuonH preserves per-layer bank Frobenius norm separately in early (8E) and late (16E) groups while moving weights.
    early_after_norm, late_after_norm = bank_norms(state2.params)
    np.testing.assert_allclose(early_after_norm, early_init_norm, rtol=1e-5)
    np.testing.assert_allclose(late_after_norm, late_init_norm, rtol=1e-5)
    assert np.linalg.norm(np.asarray(state2.params.early_blocks.stacked.mlp.expert_mlp.w_gate) - early_init_w) > 1e-3
    assert np.linalg.norm(np.asarray(state2.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate) - late_init_w) > 1e-3

    # Routing counts, proxy gradient/activation diagnostics, drop accounting, and split watch stats all match 4 layers.
    counts = metrics1["train/router/routing_counts_per_layer"]
    assert isinstance(counts, tuple)
    assert (counts[0].shape, counts[1].shape) == ((2, 8), (2, 16))
    np.testing.assert_array_equal(np.asarray(counts[0]).sum(axis=-1), [64, 64])
    np.testing.assert_array_equal(np.asarray(counts[1]).sum(axis=-1), [64, 64])
    assert metrics1["mdp/grad_down"].shape == (4,)
    assert metrics1["mdp/shared_grad"].shape == (4,)
    assert metrics1["mdp/routed_rms"].shape == (4,)
    drop_summary = _drop_metrics(
        metrics1[MOE_DROPPED_ASSIGNMENTS_METRIC],
        metrics1[MOE_SENDER_DROPPED_ASSIGNMENTS_METRIC],
        metrics1[MOE_RECEIVER_DROPPED_ASSIGNMENTS_METRIC],
        metrics1[MOE_SKIPPED_PADDING_ASSIGNMENTS_METRIC],
        metrics1[MOE_VALID_ASSIGNMENTS_METRIC],
        batch_size=4,
        sequence_length=8,
        top_k=cfg.num_experts_per_token,
        num_layers=cfg.num_layers,
    )
    assert drop_summary[MOE_DROPPED_ASSIGNMENTS_METRIC] == 0
    assert drop_summary[MOE_VALID_ASSIGNMENTS_METRIC] == 4 * 8 * 2 * 4
    assert watch1 is not None and "params/norm/total" in watch1


@pytest.mark.multidevice
@pytest.mark.parametrize("moe_implementation", ["ragged_all_to_all", "ring_gather_combine"])
def test_two_group_ep4_pinned_host_step_lowers_for_pooled_and_ring(moe_implementation):
    mode = MasterParamMode.FP32_PINNED_HOST
    mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=4,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=16,
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=8),
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=64,
        capacity_factor=None,
        moe_implementation=moe_implementation,
        report_capacity_overflow=True,
        proxy_activations=True,
        proxy_architecture="shift128",
    )
    opt = GrugMoeMuonHConfig(learning_rate=1e-2, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)
    with use_test_devices(4):
        if len(jax.devices()) != 4:
            pytest.skip("requires 4 logical devices")
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=4, context_axis_size=1)
        token_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        batch = GrugLmExample(
            tokens=jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=token_sharding),
            loss_weight=jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=token_sharding),
        )
        with jax.set_mesh(mesh):
            state = jax.eval_shape(
                lambda key: initial_state(cfg, optimizer=opt, mp=mp, key=key, ema_beta=None, master_param_mode=mode),
                jax.random.key(0),
            )
            step = _make_train_step(
                opt, mp, z_loss_weight=1e-4, ema_beta=None, master_param_mode=mode, proxy_metrics=True
            )
            updated, metrics, _ = step.lower(state, batch).out_info
    assert updated.params.early_blocks.stacked.mlp.expert_mlp.w_gate.shape == (2, 8, 16, 16)
    assert updated.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate.shape == (2, 16, 16, 16)
    assert updated.params.early_blocks.stacked.mlp.expert_mlp.w_gate.dtype == jnp.bfloat16
    assert updated.master_params.early_blocks.stacked.mlp.expert_mlp.w_gate.dtype == jnp.float32
    assert updated.pending_qb_betas[0].shape == (2, 8)
    assert updated.pending_qb_betas[1].shape == (2, 16)
    assert metrics["mdp/grad_down"].shape == (4,)


def test_two_group_proxy_score_masking_and_evaluate_denominators(tmp_path, monkeypatch):
    cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=6,
        intermediate_dim=8,
        shared_expert_intermediate_dim=8,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=8,
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=4),
        capacity_factor=None,
        moe_implementation="scatter",
        report_capacity_overflow=True,
        proxy_activations=True,
        proxy_architecture="shift128",
    )
    mesh = _one_device_mesh()
    eval_mesh = expert_collapsed_eval_mesh(mesh)
    tokens = jax.random.randint(jax.random.key(7), (2, 8), 0, cfg.vocab_size)
    with jax.set_mesh(mesh):
        net = model.Transformer.init(cfg, key=jax.random.key(1))
        # Set all expert weights above 0.5 joint norm, then zero 1 early expert (8 neurons) at L0 and
        # 2 late experts (16 neurons) at L3 (late index 1) to verify exact per-group norm counts & denominators.
        early_bank = net.early_blocks.stacked.mlp.expert_mlp
        late_bank = net.stacked_blocks.stacked.mlp.expert_mlp
        early_ones = jax.sharding.reshard(jnp.full_like(early_bank.w_gate, 0.25), early_bank.w_gate.sharding)
        early_down = jax.sharding.reshard(jnp.full_like(early_bank.w_down, 0.25), early_bank.w_down.sharding)
        late_ones = jax.sharding.reshard(jnp.full_like(late_bank.w_gate, 0.25), late_bank.w_gate.sharding)
        late_down = jax.sharding.reshard(jnp.full_like(late_bank.w_down, 0.25), late_bank.w_down.sharding)
        early_ones = early_ones.at[0, 0].set(0.0, out_sharding=early_bank.w_gate.sharding)
        early_down = early_down.at[0, 0].set(0.0, out_sharding=early_bank.w_down.sharding)
        late_ones = late_ones.at[1, :2].set(0.0, out_sharding=late_bank.w_gate.sharding)
        late_down = late_down.at[1, :2].set(0.0, out_sharding=late_bank.w_down.sharding)
        net = eqx.tree_at(
            lambda m: (
                m.early_blocks.stacked.mlp.expert_mlp.w_gate,
                m.early_blocks.stacked.mlp.expert_mlp.w_up,
                m.early_blocks.stacked.mlp.expert_mlp.w_down,
                m.stacked_blocks.stacked.mlp.expert_mlp.w_gate,
                m.stacked_blocks.stacked.mlp.expert_mlp.w_up,
                m.stacked_blocks.stacked.mlp.expert_mlp.w_down,
            ),
            net,
            (early_ones, early_ones, early_down, late_ones, late_ones, late_down),
        )
        # Verify _proxy_score masking across early-only, boundary-crossing (L1..L3), and late-only windows.
        with jax.set_mesh(eval_mesh):
            eval_net = _to_dropless_local(_move_tree_to_eval_mesh(net, mesh), implementation="scatter")
            assert eval_net.early_blocks is not None
            early_up = eval_net.early_blocks.stacked.mlp.w_latent_up
            late_up = eval_net.stacked_blocks.stacked.mlp.w_latent_up
            early_shared = eval_net.early_blocks.stacked.shared
            late_shared = eval_net.stacked_blocks.stacked.shared
            assert early_up is not None and late_up is not None
            assert early_shared is not None and late_shared is not None
            intact = jnp.ones((6,), dtype=jnp.bool_)
            intact_loss = np.asarray(_proxy_score(eval_net, tokens, intact, intact))
            for routed_mask, shared_mask in [
                (jnp.array([False, True, True, True, True, True]), intact),  # early routed
                (jnp.array([True, False, False, False, True, True]), intact),  # crosses L1|L2 boundary
                (intact, jnp.array([True, False, False, False, True, True])),  # crosses boundary shared
                (
                    jnp.array([False, False, False, True, True, True]),
                    jnp.array([False, False, False, True, True, True]),
                ),  # both prefix crossing boundary
            ]:
                got = np.asarray(_proxy_score(eval_net, tokens, routed_mask, shared_mask))
                # Independent reference: zero the masked projections directly before calling next_token_loss.
                ref = eqx.tree_at(
                    lambda m: (
                        m.early_blocks.stacked.mlp.w_latent_up,
                        m.stacked_blocks.stacked.mlp.w_latent_up,
                        m.early_blocks.stacked.shared[0].w_down,
                        m.early_blocks.stacked.shared[1].w_down,
                        m.stacked_blocks.stacked.shared[0].w_down,
                        m.stacked_blocks.stacked.shared[1].w_down,
                    ),
                    eval_net,
                    (
                        early_up * routed_mask[:2, None, None],
                        late_up * routed_mask[2:, None, None],
                        early_shared[0].w_down * shared_mask[:2, None, None],
                        early_shared[1].w_down * shared_mask[:2, None, None],
                        late_shared[0].w_down * shared_mask[2:, None, None],
                        late_shared[1].w_down * shared_mask[2:, None, None],
                    ),
                )
                expected = np.asarray(ref.next_token_loss(tokens, loss_weight=None, reduction="none")[:, :-1].mean(1))
                np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
                assert np.max(np.abs(got - intact_loss)) > 1e-5

        # End-to-end _proxy_evaluate JSON check with tiny synthetic docs.
        fake_docs = np.asarray(jax.random.randint(jax.random.key(9), (16, 1024), 0, cfg.vocab_size), dtype=np.int32)
        monkeypatch.setattr("experiments.grug.moe_hero_ep.train._proxy_documents", lambda root: fake_docs)
        fake_metrics = {
            MOE_DROPPED_ASSIGNMENTS_METRIC: jnp.zeros((6,), dtype=jnp.int32),
            "train/router/routing_counts_per_layer": (
                jnp.full((2, 4), 10, dtype=jnp.int32),
                jnp.full((4, 8), 5, dtype=jnp.int32),
            ),
            "mdp/grad_down": jnp.ones((6,), dtype=jnp.float32),
            "mdp/shared_grad": jnp.ones((6,), dtype=jnp.float32),
            "mdp/routed_rms": jnp.ones((6,), dtype=jnp.float32),
        }
        _proxy_evaluate(net, mesh, _FP32, fake_metrics, str(tmp_path), "mdu-shift128-test", 512)

    out_path = tmp_path / "users/marin/grug/mdu-shift128-test/dev/ablation-512.json"
    payload = json.loads(out_path.read_text())
    assert payload["stats"]["experts"] == [4, 4, 8, 8, 8, 8]
    assert payload["stats"]["intermediate_dim"] == [8, 8, 8, 8, 8, 8]
    assert payload["stats"]["neurons"] == [32, 32, 64, 64, 64, 64]
    assert payload["stats"]["below03"] == [8, 0, 0, 16, 0, 0]
    assert payload["stats"]["strict"] == [8, 0, 0, 16, 0, 0]
    assert [len(row) for row in payload["stats"]["counts"]] == [4, 4, 8, 8, 8, 8]
    for key in ("0:0", "0:2", "0:6", "1:4", "shared_1", "both_1", "shared_prefix_6", "both_prefix_6"):
        assert key in payload["losses"] and len(payload["losses"][key]) == 16
        assert np.all(np.isfinite(payload["losses"][key]))


def test_width256_and_width128_match_base_params_flops_and_ep4_sharding():
    base_cfg = model.GrugModelConfig(
        vocab_size=128_256,
        hidden_dim=512,
        intermediate_dim=256,
        shared_expert_intermediate_dim=256,
        num_shared_experts=2,
        num_experts=384,
        num_experts_per_token=8,
        latent_dim=256,
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=10_000,
        num_layers=24,
        num_heads=4,
        num_kv_heads=1,
        local_kv_heads=1,
        global_kv_heads=1,
        head_dim=128,
        max_seq_len=4096,
        sliding_window=2048,
        global_every=4,
        capacity_factor=None,
        sconv=True,
        moe_implementation="ragged_all_to_all",
        report_capacity_overflow=True,
        proxy_activations=True,
        rope_fused=True,
    )
    shift_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="shift128",
        num_experts=512,
        early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=128),
    )
    width256_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="width256",
        early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=384, intermediate_dim=256),
    )
    width128_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="width128",
        intermediate_dim=320,
        early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=384, intermediate_dim=128),
    )

    # Fingerprints for base and shift128 must stay unchanged.
    assert "early_layer_experts" not in canonical_json(base_cfg)
    assert '"intermediate_dim":null' not in canonical_json(shift_cfg)
    assert width256_cfg.intermediate_dims_per_layer() == (256,) * 24
    assert width128_cfg.intermediate_dims_per_layer() == (128,) * 8 + (320,) * 16
    assert (
        sum(
            e * w
            for e, w in zip(width128_cfg.experts_per_layer(), width128_cfg.intermediate_dims_per_layer(), strict=True)
        )
        == 24 * 384 * 256
    )

    for cfg in (width256_cfg, width128_cfg):
        for moe_impl in ("ragged_all_to_all", "ring_gather_combine"):
            validate_model_split(
                dataclasses.replace(cfg, moe_implementation=moe_impl), context_axis_size=1, expert_axis_size=4
            )

    axis_names = ("replica_dcn", "data", "expert", "context", "model")
    ep4_mesh = AbstractMesh((1, 1, 4, 1, 1), axis_names, axis_types=(AxisType.Explicit,) * 5)
    with use_abstract_mesh(ep4_mesh):
        base_tree = eqx.filter_eval_shape(lambda: model.Transformer.init(base_cfg, key=jax.random.PRNGKey(0)))
        w256_tree = eqx.filter_eval_shape(lambda: model.Transformer.init(width256_cfg, key=jax.random.PRNGKey(0)))
        w128_tree = eqx.filter_eval_shape(lambda: model.Transformer.init(width128_cfg, key=jax.random.PRNGKey(0)))

    def total_params(tree):
        return sum(int(math.prod(leaf.shape)) for leaf in jax.tree.leaves(tree) if hasattr(leaf, "shape"))

    assert w256_tree.early_blocks is not None and w128_tree.early_blocks is not None
    assert w256_tree.early_blocks.stacked.mlp.expert_mlp.w_gate.shape == (8, 384, 256, 256)
    assert w256_tree.stacked_blocks.stacked.mlp.expert_mlp.w_gate.shape == (16, 384, 256, 256)
    assert w128_tree.early_blocks.stacked.mlp.expert_mlp.w_gate.shape == (8, 384, 256, 128)
    assert w128_tree.early_blocks.stacked.mlp.expert_mlp.w_down.shape == (8, 384, 128, 256)
    assert w128_tree.stacked_blocks.stacked.mlp.expert_mlp.w_gate.shape == (16, 384, 256, 320)
    assert w128_tree.stacked_blocks.stacked.mlp.expert_mlp.w_down.shape == (16, 384, 320, 256)
    for tree in (w256_tree, w128_tree):
        assert tree.early_blocks.stacked.mlp.router.shape == (8, 512, 384)
        assert tree.stacked_blocks.stacked.mlp.router.shape == (16, 512, 384)
        assert tree.early_blocks.stacked.shared[0].w_gate.shape == (8, 512, 256)
        for group in (tree.early_blocks, tree.stacked_blocks):
            bank = group.stacked.mlp.expert_mlp
            assert bank.w_gate.sharding.spec == P(None, ("expert", "context"), "data", "model")
            assert bank.w_up.sharding.spec == P(None, ("expert", "context"), "data", "model")
            assert bank.w_down.sharding.spec == P(None, ("expert", "context"), "model", "data")
            # QuACK grouped GEMM / SYRK feature alignment requires trailing matrix dims divisible by 8.
            for w in (bank.w_gate, bank.w_up, bank.w_down):
                assert w.shape[-2] % 8 == 0 and w.shape[-1] % 8 == 0

    assert total_params(w256_tree) == total_params(base_tree)
    assert total_params(w128_tree) == total_params(base_tree)
    base_flops, base_summary = _compute_flops(model_config=base_cfg)
    assert _compute_flops(model_config=width256_cfg) == (base_flops, base_summary)
    assert _compute_flops(model_config=width128_cfg) == (base_flops, base_summary)
    unbalanced_cfg = dataclasses.replace(
        width256_cfg,
        early_layer_experts=model.EarlyLayerExperts(num_layers=8, num_experts=384, intermediate_dim=128),
    )
    _, unbalanced_summary = _compute_flops(model_config=unbalanced_cfg)
    assert unbalanced_summary["throughput/flops_per_token_analytic"] - base_summary[
        "throughput/flops_per_token_analytic"
    ] == 2 * 3 * 256 * 8 * 8 * (128 - 256)


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_width256_control_parity_with_base_and_width128_non_expert_rng():
    base_cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=6,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=8,
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=64,
        capacity_factor=None,
        moe_implementation="ring_gather_combine",
        report_capacity_overflow=True,
        proxy_activations=True,
    )
    w256_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="width256",
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=8, intermediate_dim=16),
    )
    w128_cfg = dataclasses.replace(
        base_cfg,
        proxy_architecture="width128",
        intermediate_dim=20,
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=8, intermediate_dim=8),
    )
    tokens = jax.random.randint(jax.random.key(5), (4, 8), 0, base_cfg.vocab_size)
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0))
    opt = GrugMoeMuonHConfig(learning_rate=0.05, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)

    def assert_group_matches_base(two_group_tree, base_tree, *, check_expert_banks: bool, atol: float = 0.0):
        np.testing.assert_allclose(np.asarray(two_group_tree.token_embed), np.asarray(base_tree.token_embed), atol=atol)
        np.testing.assert_allclose(np.asarray(two_group_tree.output_proj), np.asarray(base_tree.output_proj), atol=atol)
        early_leaves = jax.tree_util.tree_flatten_with_path(two_group_tree.early_blocks.stacked)[0]
        late_leaves = jax.tree_util.tree_flatten_with_path(two_group_tree.stacked_blocks.stacked)[0]
        base_leaves = jax.tree_util.tree_flatten_with_path(base_tree.stacked_blocks.stacked)[0]
        for (p_e, v_e), (p_l, v_l), (p_b, v_b) in zip(early_leaves, late_leaves, base_leaves, strict=True):
            assert p_e == p_l == p_b
            if not hasattr(v_b, "shape") or (not check_expert_banks and ".expert_mlp." in jax.tree_util.keystr(p_b)):
                continue
            combined = np.concatenate([np.asarray(v_e), np.asarray(v_l)], axis=0)
            np.testing.assert_allclose(combined, np.asarray(v_b), rtol=1e-5 if atol else 0.0, atol=atol)

    with use_test_devices(4):
        if len(jax.devices()) != 4:
            pytest.skip("requires 4 logical devices")
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=4, context_axis_size=1)
        with jax.set_mesh(mesh):
            base_s0 = initial_state(base_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            w256_s0 = initial_state(w256_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            w128_s0 = initial_state(w128_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)

            # Bitwise-identical init: width256 matches base on all leaves; width128 matches non-bank leaves.
            assert_group_matches_base(w256_s0.params, base_s0.params, check_expert_banks=True, atol=0.0)
            assert_group_matches_base(w128_s0.params, base_s0.params, check_expert_banks=False, atol=0.0)

            step = _make_train_step(opt, _FP32, z_loss_weight=1e-4, ema_beta=None, proxy_metrics=True)
            base_s1, base_m1, _ = step(base_s0, batch)
            w256_s1, w256_m1, _ = step(w256_s0, batch)

            np.testing.assert_allclose(float(w256_m1["train/loss"]), float(base_m1["train/loss"]), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(
                np.asarray(w256_m1["mdp/grad_down"]), np.asarray(base_m1["mdp/grad_down"]), rtol=1e-5, atol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(w256_m1["mdp/shared_grad"]), np.asarray(base_m1["mdp/shared_grad"]), rtol=1e-5, atol=1e-6
            )
            w256_counts = np.concatenate([np.asarray(c) for c in w256_m1["train/router/routing_counts_per_layer"]])
            np.testing.assert_array_equal(w256_counts, np.asarray(base_m1["train/router/routing_counts_per_layer"]))
            w256_betas = np.concatenate([np.asarray(b) for b in w256_s1.pending_qb_betas])
            np.testing.assert_allclose(w256_betas, np.asarray(base_s1.pending_qb_betas), rtol=1e-6, atol=1e-6)
            assert_group_matches_base(w256_s1.params, base_s1.params, check_expert_banks=True, atol=1e-6)

            eval_mesh = expert_collapsed_eval_mesh(mesh)
            with jax.set_mesh(eval_mesh):
                base_eval = _to_dropless_local(_move_tree_to_eval_mesh(base_s1.params, mesh), implementation="scatter")
                w256_eval = _to_dropless_local(_move_tree_to_eval_mesh(w256_s1.params, mesh), implementation="scatter")
                eval_tokens = jax.device_put(
                    tokens, NamedSharding(eval_mesh, P(("replica_dcn", "data", "expert"), None))
                )
                intact = jax.device_put(jnp.ones((6,), dtype=jnp.bool_), NamedSharding(eval_mesh, P()))
                cross = jax.device_put(jnp.array([True, False, False, False, True, True]), NamedSharding(eval_mesh, P()))
                for routed_mask, shared_mask in [(intact, intact), (cross, intact), (intact, cross), (cross, cross)]:
                    np.testing.assert_allclose(
                        np.asarray(_proxy_score(w256_eval, eval_tokens, routed_mask, shared_mask)),
                        np.asarray(_proxy_score(base_eval, eval_tokens, routed_mask, shared_mask)),
                        rtol=1e-5,
                        atol=1e-5,
                    )


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_width128_ep4_muonh_step_lowering_and_proxy_evaluate(tmp_path, monkeypatch):
    cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=6,
        intermediate_dim=20,
        shared_expert_intermediate_dim=16,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=8,
        early_layer_experts=model.EarlyLayerExperts(num_layers=2, num_experts=8, intermediate_dim=8),
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=64,
        capacity_factor=None,
        moe_implementation="ring_gather_combine",
        report_capacity_overflow=True,
        proxy_activations=True,
        proxy_architecture="width128",
    )
    tokens = jax.random.randint(jax.random.key(11), (4, 8), 0, cfg.vocab_size)
    batch = GrugLmExample(tokens=tokens, loss_weight=jnp.ones((4, 8), jnp.float32).at[:, -1].set(0.0))
    opt = GrugMoeMuonHConfig(learning_rate=0.05, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)

    def all_bank_norms(tree):
        return {
            (group_name, w_name): np.sqrt(
                np.sum(
                    np.square(np.asarray(getattr(group.stacked.mlp.expert_mlp, w_name), dtype=np.float64)),
                    axis=(1, 2, 3),
                )
            )
            for group_name, group in (("early", tree.early_blocks), ("late", tree.stacked_blocks))
            for w_name in ("w_gate", "w_up", "w_down")
        }

    with use_test_devices(4):
        if len(jax.devices()) != 4:
            pytest.skip("requires 4 logical devices")
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=4, context_axis_size=1)
        with jax.set_mesh(mesh):
            state0 = initial_state(cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            init_norms = all_bank_norms(state0.params)
            early_w0 = np.asarray(state0.params.early_blocks.stacked.mlp.expert_mlp.w_gate)
            late_w0 = np.asarray(state0.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate)

            step = _make_train_step(
                opt,
                _FP32,
                z_loss_weight=1e-4,
                ema_beta=None,
                watch_config=WatchConfig(interval=1, split_scan_layers=True),
                proxy_metrics=True,
            )
            state1, metrics1, watch1 = step(state0, batch)
            state2, metrics2, _ = step(state1, batch)

            # Verify FP32_PINNED_HOST lowering for both pooled (GB200) and ring (H100) on width128.
            bf16_mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
            token_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
            abstract_batch = GrugLmExample(
                tokens=jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=token_sharding),
                loss_weight=jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=token_sharding),
            )
            for moe_impl in ("ragged_all_to_all", "ring_gather_combine"):
                impl_cfg = dataclasses.replace(cfg, moe_implementation=moe_impl)
                pinned_state = jax.eval_shape(
                    lambda key, c=impl_cfg: initial_state(
                        c,
                        optimizer=opt,
                        mp=bf16_mp,
                        key=key,
                        ema_beta=None,
                        master_param_mode=MasterParamMode.FP32_PINNED_HOST,
                    ),
                    jax.random.key(0),
                )
                pinned_step = _make_train_step(
                    opt,
                    bf16_mp,
                    z_loss_weight=1e-4,
                    ema_beta=None,
                    master_param_mode=MasterParamMode.FP32_PINNED_HOST,
                    proxy_metrics=True,
                )
                updated, lowered_metrics, _ = pinned_step.lower(pinned_state, abstract_batch).out_info
                assert updated.params.early_blocks.stacked.mlp.expert_mlp.w_gate.shape == (2, 8, 16, 8)
                assert updated.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate.shape == (4, 8, 16, 20)
                assert updated.params.early_blocks.stacked.mlp.expert_mlp.w_gate.dtype == jnp.bfloat16
                assert updated.master_params.early_blocks.stacked.mlp.expert_mlp.w_gate.dtype == jnp.float32
                assert lowered_metrics["mdp/grad_down"].shape == (6,)

            # Verify _proxy_evaluate JSON denominators and exact per-group dead-neuron counts.
            net = state2.params
            early_bank = net.early_blocks.stacked.mlp.expert_mlp
            late_bank = net.stacked_blocks.stacked.mlp.expert_mlp
            early_g = jax.sharding.reshard(jnp.full_like(early_bank.w_gate, 0.25), early_bank.w_gate.sharding)
            early_d = jax.sharding.reshard(jnp.full_like(early_bank.w_down, 0.25), early_bank.w_down.sharding)
            late_g = jax.sharding.reshard(jnp.full_like(late_bank.w_gate, 0.25), late_bank.w_gate.sharding)
            late_d = jax.sharding.reshard(jnp.full_like(late_bank.w_down, 0.25), late_bank.w_down.sharding)
            # Zero 3 neurons in L0 (of 8*8=64) and 5 neurons in L3 (late idx 1, of 8*20=160).
            early_g = early_g.at[0, 0, :, :3].set(0.0, out_sharding=early_bank.w_gate.sharding)
            early_d = early_d.at[0, 0, :3, :].set(0.0, out_sharding=early_bank.w_down.sharding)
            late_g = late_g.at[1, 2, :, :5].set(0.0, out_sharding=late_bank.w_gate.sharding)
            late_d = late_d.at[1, 2, :5, :].set(0.0, out_sharding=late_bank.w_down.sharding)
            probe_net = eqx.tree_at(
                lambda m: (
                    m.early_blocks.stacked.mlp.expert_mlp.w_gate,
                    m.early_blocks.stacked.mlp.expert_mlp.w_up,
                    m.early_blocks.stacked.mlp.expert_mlp.w_down,
                    m.stacked_blocks.stacked.mlp.expert_mlp.w_gate,
                    m.stacked_blocks.stacked.mlp.expert_mlp.w_up,
                    m.stacked_blocks.stacked.mlp.expert_mlp.w_down,
                ),
                net,
                (early_g, early_g, early_d, late_g, late_g, late_d),
            )
            fake_docs = np.asarray(jax.random.randint(jax.random.key(13), (16, 1024), 0, cfg.vocab_size), dtype=np.int32)
            monkeypatch.setattr("experiments.grug.moe_hero_ep.train._proxy_documents", lambda root: fake_docs)
            _proxy_evaluate(probe_net, mesh, _FP32, metrics2, str(tmp_path), "mdu-width128-test", 512)

    assert np.isfinite(float(metrics1["train/loss"])) and np.isfinite(float(metrics2["train/loss"]))
    after_norms = all_bank_norms(state2.params)
    for key, before in init_norms.items():
        np.testing.assert_allclose(after_norms[key], before, rtol=1e-5)
    assert np.linalg.norm(np.asarray(state2.params.early_blocks.stacked.mlp.expert_mlp.w_gate) - early_w0) > 1e-3
    assert np.linalg.norm(np.asarray(state2.params.stacked_blocks.stacked.mlp.expert_mlp.w_gate) - late_w0) > 1e-3
    np.testing.assert_allclose(
        np.asarray(state2.params.early_blocks.stacked.mlp.router_bias).mean(axis=-1), 0.0, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(state2.params.stacked_blocks.stacked.mlp.router_bias).mean(axis=-1), 0.0, atol=1e-5
    )
    assert watch1 is not None and "params/norm/total" in watch1

    payload = json.loads((tmp_path / "users/marin/grug/mdu-width128-test/dev/ablation-512.json").read_text())
    assert payload["stats"]["experts"] == [8, 8, 8, 8, 8, 8]
    assert payload["stats"]["intermediate_dim"] == [8, 8, 20, 20, 20, 20]
    assert payload["stats"]["neurons"] == [64, 64, 160, 160, 160, 160]
    assert payload["stats"]["below03"] == [3, 0, 0, 5, 0, 0]
    assert payload["stats"]["strict"] == [3, 0, 0, 5, 0, 0]
    assert [len(row) for row in payload["stats"]["counts"]] == [8, 8, 8, 8, 8, 8]
    for key in ("0:0", "0:2", "0:6", "1:4", "shared_0", "both_0", "shared_prefix_6", "both_prefix_6"):
        assert key in payload["losses"] and len(payload["losses"][key]) == 16
        assert np.all(np.isfinite(payload["losses"][key]))


def test_residual_warmup_schedule_boundaries_values_withheld_mass_and_fingerprint():
    base_cfg = _tiny_config()
    base_json = canonical_json(base_cfg)
    assert "residual_warmup" not in base_json
    arm_jsons = {canonical_json(dataclasses.replace(base_cfg, residual_warmup=arm)) for arm in model.ResidualWarmup}
    assert len(arm_jsons) == len(model.ResidualWarmup) and base_json not in arm_jsons

    num_layers = 24
    j = np.arange(1, num_layers + 1, dtype=np.float32)

    # Check exact values at t=1 (completed_steps=0) and key intermediate boundaries.
    for arm, step, expected in [
        (model.ResidualWarmup.LINEAR, 0, np.minimum(1.0, 1.0 / (40.0 * j))),
        (model.ResidualWarmup.REVERSE, 0, np.minimum(1.0, 1.0 / (40.0 * (25.0 - j)))),
        (model.ResidualWarmup.EQUAL, 0, np.full(num_layers, 1.0 / 500.0, dtype=np.float32)),
        (model.ResidualWarmup.SIGMOID, 0, 1.0 / (1.0 + np.exp(-(1.0 - 20.0 * j) / 30.0))),
        (model.ResidualWarmup.FLOOR, 0, 0.1 + 0.9 / (1.0 + np.exp(-(1.0 - 20.0 * j) / 30.0))),
        (model.ResidualWarmup.LINEAR, 39, np.minimum(1.0, 40.0 / (40.0 * j))),
        (model.ResidualWarmup.EQUAL, 498, np.full(num_layers, 499.0 / 500.0, dtype=np.float32)),
        (model.ResidualWarmup.EQUAL, 499, np.ones(num_layers, dtype=np.float32)),
        (model.ResidualWarmup.LINEAR, 958, np.minimum(1.0, 959.0 / (40.0 * j))),
        (model.ResidualWarmup.REVERSE, 958, np.minimum(1.0, 959.0 / (40.0 * (25.0 - j)))),
    ]:
        gates = model.residual_warmup_gates(arm, step, num_layers)
        assert gates.dtype == jnp.float32 and gates.shape == (num_layers,)
        np.testing.assert_allclose(np.asarray(gates), expected.astype(np.float32), rtol=1e-6, atol=1e-6)

    # Layer-order reversal and sigmoid midpoint invariants.
    for step in (0, 239, 479, 958):
        lin = np.asarray(model.residual_warmup_gates(model.ResidualWarmup.LINEAR, step, num_layers))
        rev = np.asarray(model.residual_warmup_gates(model.ResidualWarmup.REVERSE, step, num_layers))
        np.testing.assert_array_equal(rev, lin[::-1])
    sig_mid = np.asarray(model.residual_warmup_gates(model.ResidualWarmup.SIGMOID, 479, num_layers))
    flr_mid = np.asarray(model.residual_warmup_gates(model.ResidualWarmup.FLOOR, 479, num_layers))
    np.testing.assert_allclose(sig_mid[23], 0.5, rtol=0, atol=1e-6)
    np.testing.assert_allclose(flr_mid[23], 0.55, rtol=0, atol=1e-6)
    assert float(model.residual_warmup_gates(model.ResidualWarmup.SIGMOID, 958, num_layers)[23]) < 1.0
    assert float(model.residual_warmup_gates(model.ResidualWarmup.FLOOR, 958, num_layers)[23]) < 1.0

    # Exact 1.0 from t >= 960 (completed_steps >= 959) in every schedule.
    for arm in model.ResidualWarmup:
        for step in (959, 960, 5120):
            gates = model.residual_warmup_gates(arm, step, num_layers)
            assert gates.dtype == jnp.float32
            np.testing.assert_array_equal(np.asarray(gates), np.ones(num_layers, dtype=np.float32))

    # Aggregate withheld contribution over t=1..960 matches across linear/reverse/uniform, with sigmoid close.
    steps = jnp.arange(960, dtype=jnp.int32)
    withheld = {
        arm: float(jnp.sum(1.0 - jax.vmap(lambda s, a=arm: model.residual_warmup_gates(a, s, num_layers))(steps)))
        for arm in model.ResidualWarmup
    }
    for arm in (model.ResidualWarmup.LINEAR, model.ResidualWarmup.REVERSE, model.ResidualWarmup.EQUAL):
        np.testing.assert_allclose(withheld[arm], 5988.0, rtol=1e-5, atol=1e-3)
    assert abs(withheld[model.ResidualWarmup.SIGMOID] - withheld[model.ResidualWarmup.LINEAR]) / 5988.0 < 0.02
    np.testing.assert_allclose(
        withheld[model.ResidualWarmup.FLOOR], 0.9 * withheld[model.ResidualWarmup.SIGMOID], rtol=1e-5, atol=1e-3
    )


def test_residual_warmup_branch_placement_dtype_eval_and_replay():
    base_cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=3,
        num_shared_experts=2,
        latent_dim=16,
        sconv=True,
        proxy_activations=True,
    )
    tokens = jax.random.randint(jax.random.key(3), (2, 8), 0, base_cfg.vocab_size)
    segment_ids = jnp.array([[0, 0, 0, 1, 1, 1, 1, -1], [0, 0, 0, 0, 1, 1, -1, -1]], dtype=jnp.int32)
    mask = AttentionMask(is_causal=True, segment_ids=(segment_ids, segment_ids))
    weights = jnp.array([[1, 1, 0, 1, 1, 1, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0]], dtype=jnp.float32)
    replay_experts = jnp.broadcast_to(
        jnp.array([1, 3], dtype=jnp.int32), (*tokens.shape, base_cfg.num_layers, base_cfg.num_experts_per_token)
    )

    bf16_mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
    with jax.set_mesh(_one_device_mesh()):
        base_net = model.Transformer.init(base_cfg, key=jax.random.key(0))
        # Give SConv non-identity causal taps so branch-output ordering is genuinely exercised.
        sconv_w = jnp.broadcast_to(jnp.array([0.7, 0.2, 0.1, 0.0], dtype=jnp.float32)[None, :, None], (3, 4, 32))
        base_net = eqx.tree_at(
            lambda m: (m.stacked_blocks.stacked.sconv_attn.weight, m.stacked_blocks.stacked.sconv_mlp.weight),
            base_net,
            (
                reshard(sconv_w, jax.typeof(base_net.stacked_blocks.stacked.sconv_attn.weight).sharding.spec),
                reshard(sconv_w, jax.typeof(base_net.stacked_blocks.stacked.sconv_mlp.weight).sharding.spec),
            ),
        )

        # Zero residual gate preserves exact identity while still computing unscaled routed_rms.
        block0 = base_net.stacked_blocks.get_layer(0)
        h_in = base_net.embed_gated_norm(base_net.embed_norm(base_net.token_embed[tokens]))
        block0_mask = AttentionMask(
            is_causal=True, sliding_window=base_cfg.sliding_window, segment_ids=(segment_ids, segment_ids)
        )
        h_zero, stats_zero = block0(h_in, block0_mask, residual_gate=jnp.float32(0.0))
        np.testing.assert_array_equal(np.asarray(h_zero), np.asarray(h_in))
        assert float(stats_zero["routed_rms"]) > 0.0

        # Independent forward reference verifies gate placement after sconv & shared, plus bf16 dtype preservation.
        lin_cfg = dataclasses.replace(base_cfg, residual_warmup=model.ResidualWarmup.LINEAR)
        lin_net = dataclasses.replace(base_net, config=lin_cfg)
        actual_hidden, actual_metrics = lin_net(tokens, mask=mask, completed_steps=jnp.array(0, dtype=jnp.int32))
        assert actual_hidden.dtype == jnp.float32

        gates = model.residual_warmup_gates(model.ResidualWarmup.LINEAR, 0, base_cfg.num_layers)
        long_flags = [False, True, True]
        h_ref = lin_net.embed_gated_norm(lin_net.embed_norm(lin_net.token_embed[tokens]))
        ref_routed_rms = []
        for idx in range(base_cfg.num_layers):
            blk = lin_net.stacked_blocks.get_layer(idx)
            is_global = long_flags[idx]
            layer_mask = AttentionMask(
                is_causal=True,
                sliding_window=None if is_global else base_cfg.sliding_window,
                segment_ids=(segment_ids, segment_ids),
            )
            g = gates[idx].astype(h_ref.dtype)
            attn_out = blk.attn(
                blk.attn_gated_norm(blk.rms_attn(h_ref)), layer_mask, disable_rope=is_global, is_global=is_global
            )
            attn_out = blk.sconv_attn(attn_out, segment_ids)
            h_ref = h_ref + attn_out * g
            mlp_in = blk.mlp_gated_norm(blk.rms_mlp(h_ref))
            valid = segment_ids >= 0
            mlp_out, rstats = blk.mlp(mlp_in, valid)
            ref_routed_rms.append(rstats["routed_rms"])
            for shared in blk.shared:
                mlp_out = mlp_out + shared(mlp_in)
            mlp_out = blk.sconv_mlp(mlp_out, segment_ids)
            h_ref = h_ref + mlp_out * g
        h_ref = lin_net.final_gated_norm(lin_net.final_norm(h_ref))
        np.testing.assert_allclose(np.asarray(actual_hidden), np.asarray(h_ref), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            np.asarray(actual_metrics["routed_rms"]), np.asarray(jnp.stack(ref_routed_rms)), rtol=1e-5, atol=1e-5
        )

        # Casting float32 gates to branch dtype at multiply preserves bfloat16 activations end-to-end.
        lin_bf16 = bf16_mp.cast_to_compute(lin_net)
        bf16_hidden, _ = lin_bf16(tokens, mask=mask, completed_steps=jnp.array(0, dtype=jnp.int32))
        assert bf16_hidden.dtype == jnp.bfloat16
        np.testing.assert_allclose(np.asarray(bf16_hidden, np.float32), np.asarray(h_ref), rtol=2e-2, atol=2e-2)

        # Eval (completed_steps=None), logits, _proxy_score, and route replay are bitwise unaffected.
        base_eval_h, _ = base_net(tokens, mask=mask)
        base_eval_loss = base_net.next_token_loss(tokens, weights, mask=mask)
        base_logits = base_net.logits(tokens, mask=mask)
        base_replay_h, _ = base_net(tokens, mask=mask, replay_experts=replay_experts)
        base_step0_h, _ = base_net(tokens, mask=mask, completed_steps=jnp.array(0, dtype=jnp.int32))
        np.testing.assert_array_equal(np.asarray(base_step0_h), np.asarray(base_eval_h))

        intact = jnp.ones((base_cfg.num_layers,), dtype=jnp.bool_)
        base_probe = _proxy_score(base_net, tokens, intact, intact)

        for arm in model.ResidualWarmup:
            arm_net = dataclasses.replace(base_net, config=dataclasses.replace(base_cfg, residual_warmup=arm))
            arm_eval_h, _ = arm_net(tokens, mask=mask)
            arm_replay_h, _ = arm_net(tokens, mask=mask, replay_experts=replay_experts)
            np.testing.assert_array_equal(np.asarray(arm_eval_h), np.asarray(base_eval_h))
            np.testing.assert_array_equal(np.asarray(arm_net.logits(tokens, mask=mask)), np.asarray(base_logits))
            np.testing.assert_array_equal(np.asarray(arm_replay_h), np.asarray(base_replay_h))
            np.testing.assert_array_equal(
                np.asarray(_proxy_score(arm_net, tokens, intact, intact)), np.asarray(base_probe)
            )
            # Active at step 0 (t=1), exact full strength at step 959 (t=960).
            step0_loss = arm_net.next_token_loss(
                tokens, weights, mask=mask, completed_steps=jnp.array(0, dtype=jnp.int32)
            )
            step959_loss = arm_net.next_token_loss(
                tokens, weights, mask=mask, completed_steps=jnp.array(959, dtype=jnp.int32)
            )
            assert abs(float(step0_loss) - float(base_eval_loss)) > 1e-4
            np.testing.assert_allclose(float(step959_loss), float(base_eval_loss), rtol=1e-6, atol=1e-6)


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_residual_warmup_ep4_train_step_with_masks_and_pinned_lowering():
    base_cfg = dataclasses.replace(
        _tiny_config(),
        num_layers=4,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=2,
        latent_dim=16,
        num_experts=8,
        qb_estimator=model.QbEstimator.HIST,
        qb_hist_bins=64,
        capacity_factor=None,
        sconv=True,
        moe_implementation="ring_gather_combine",
        report_capacity_overflow=True,
        proxy_activations=True,
    )
    lin_cfg = dataclasses.replace(base_cfg, residual_warmup=model.ResidualWarmup.LINEAR)
    sig_cfg = dataclasses.replace(base_cfg, residual_warmup=model.ResidualWarmup.SIGMOID)

    tokens = jax.random.randint(jax.random.key(17), (4, 8), 0, base_cfg.vocab_size)
    segment_ids = jnp.array(
        [
            [0, 0, 0, 1, 1, 1, 1, -1],
            [0, 0, 0, 0, 1, 1, -1, -1],
            [0, 0, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 1, 1, -1],
        ],
        dtype=jnp.int32,
    )
    loss_weight = jnp.where(segment_ids >= 0, 1.0, 0.0).astype(jnp.float32).at[:, -1].set(0.0)
    opt = GrugMoeMuonHConfig(learning_rate=0.05, adam_lr=1e-2, warmup=0, backend_steps=5, use_syrk=False).build(100)

    with use_test_devices(4):
        if len(jax.devices()) != 4:
            pytest.skip("requires 4 logical devices")
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=4, context_axis_size=1)
        token_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        with jax.set_mesh(mesh):
            sharded_seg = jax.device_put(segment_ids, token_sharding)
            batch = GrugLmExample(
                tokens=jax.device_put(tokens, token_sharding),
                loss_weight=jax.device_put(loss_weight, token_sharding),
                attn_mask=AttentionMask(is_causal=True, segment_ids=(sharded_seg, sharded_seg)),
            )
            step = _make_train_step(opt, _FP32, z_loss_weight=1e-4, ema_beta=None, proxy_metrics=True)

            # Step 0 (t=1): warmup changes loss & parameter updates without drops or optimizer/router breakage.
            base_s0 = initial_state(base_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            lin_s0 = initial_state(lin_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None)
            base_s1, base_m1, _ = step(base_s0, batch)
            lin_s1, lin_m1, _ = step(lin_s0, batch)
            assert np.isfinite(float(lin_m1["train/loss"]))
            assert abs(float(lin_m1["train/loss"]) - float(base_m1["train/loss"])) > 1e-4
            assert int(np.asarray(lin_m1[MOE_DROPPED_ASSIGNMENTS_METRIC]).sum()) == 0
            assert (
                np.linalg.norm(
                    np.asarray(lin_s1.params.stacked_blocks.stacked.attn.w_o)
                    - np.asarray(base_s1.params.stacked_blocks.stacked.attn.w_o)
                )
                > 1e-4
            )
            np.testing.assert_allclose(
                np.asarray(lin_s1.params.stacked_blocks.stacked.mlp.router_bias).mean(axis=-1), 0.0, atol=1e-5
            )

            # Step 959 (t=960): exact 1.0 gate matches base across both linear and sigmoid schedules.
            base_959_in = dataclasses.replace(
                initial_state(base_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None),
                step=jax.device_put(jnp.array(959, dtype=jnp.int32), NamedSharding(mesh, P())),
            )
            sig_959_in = dataclasses.replace(
                initial_state(sig_cfg, optimizer=opt, mp=_FP32, key=jax.random.key(0), ema_beta=None),
                step=jax.device_put(jnp.array(959, dtype=jnp.int32), NamedSharding(mesh, P())),
            )
            base_960, base_m960, _ = step(base_959_in, batch)
            sig_960, sig_m960, _ = step(sig_959_in, batch)
            np.testing.assert_allclose(
                float(sig_m960["train/loss"]), float(base_m960["train/loss"]), rtol=1e-6, atol=1e-6
            )
            np.testing.assert_array_equal(
                np.asarray(sig_m960["train/router/routing_counts_per_layer"]),
                np.asarray(base_m960["train/router/routing_counts_per_layer"]),
            )
            _assert_trees_close(sig_960.params, base_960.params)

            # Lower FP32_PINNED_HOST + bf16 + offload_carry for both pooled (GB200) and ring (H100).
            bf16_mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=bfloat16")
            abstract_seg = jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=token_sharding)
            abstract_batch = GrugLmExample(
                tokens=jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=token_sharding),
                loss_weight=jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=token_sharding),
                attn_mask=AttentionMask(is_causal=True, segment_ids=(abstract_seg, abstract_seg)),
            )
            for moe_impl in ("ragged_all_to_all", "ring_gather_combine"):
                impl_cfg = dataclasses.replace(
                    lin_cfg, moe_implementation=moe_impl, remat_mode=model.OFFLOAD_CARRY_REMAT_MODE
                )
                pinned_state = jax.eval_shape(
                    lambda key, c=impl_cfg: initial_state(
                        c,
                        optimizer=opt,
                        mp=bf16_mp,
                        key=key,
                        ema_beta=None,
                        master_param_mode=MasterParamMode.FP32_PINNED_HOST,
                    ),
                    jax.random.key(0),
                )
                pinned_step = _make_train_step(
                    opt,
                    bf16_mp,
                    z_loss_weight=1e-4,
                    ema_beta=None,
                    master_param_mode=MasterParamMode.FP32_PINNED_HOST,
                    proxy_metrics=True,
                )
                updated, lowered_metrics, _ = pinned_step.lower(pinned_state, abstract_batch).out_info
                assert updated.params.stacked_blocks.stacked.attn.w_o.dtype == jnp.bfloat16
                assert updated.master_params.stacked_blocks.stacked.attn.w_o.dtype == jnp.float32
                assert lowered_metrics["mdp/routed_rms"].shape == (4,)
