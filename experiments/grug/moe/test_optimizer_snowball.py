# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for GrugMoeMuonHConfig on SnowballLMHeadModel."""

import math

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis
from jax.sharding import AxisType, Mesh
from levanter.models.lm_model import LmExample
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.trainer import Trainer, TrainerConfig
from levanter.utils.mesh import MeshConfig

from experiments.grug.moe.optimizer import GrugMoeMuonHConfig, ParameterGrouping


def _tiny_snowball() -> tuple[SnowballLMHeadModel, Mesh]:
    cfg = SnowballConfig(
        num_layers=2,
        hidden_dim=64,
        intermediate_dim=32,
        shared_expert_intermediate_dim=64,
        num_experts=4,
        num_experts_per_token=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=32,
        vocab_size=256,
        max_seq_len=128,
    )
    mesh = Mesh(
        np.array(jax.devices()[:1]).reshape(1, 1),
        ("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    with jax.set_mesh(mesh):
        return SnowballLMHeadModel.init(Axis("vocab", 256), cfg, key=jax.random.key(0)), mesh


def test_grug_moe_muonh_routes_snowball_parameters() -> None:
    model, _ = _tiny_snowball()
    mask = GrugMoeMuonHConfig().create_mask(model)
    counts: dict[str, int] = {}
    for leaf, label in zip(jax.tree.leaves(model), jax.tree.leaves(mask), strict=True):
        counts[label] = counts.get(label, 0) + leaf.size
    assert counts["muonh"] > counts["adam"] + counts["adamh"]
    assert mask.transformer.token_embed == "adam"
    assert mask.transformer.output_proj == "adamh"
    assert mask.transformer.blocks[0].mlp.router == "adam"
    assert mask.transformer.blocks[0].mlp.router_bias == "adam"


def test_grug_moe_muonh_special_token_lr_multiplier_scales_only_selected_ids() -> None:
    model, mesh = _tiny_snowball()
    special_ids = (3, 7, 15)
    mult = math.sqrt(32)
    base_cfg = GrugMoeMuonHConfig(
        learning_rate=5e-5,
        adam_lr=5e-5,
        momentum=0.95,
        nesterov=True,
        backend_steps=5,
        beta1=0.9062,
        beta2=0.95,
        epsilon=3.8339433005718795e-15,
        muon_epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=None,
        coefficient_type="quintic",
        use_syrk=False,
        lr_schedule="constant",
        warmup=0.0,
        min_lr_ratio=1.0,
    )
    scaled_cfg = GrugMoeMuonHConfig(
        **{**base_cfg.__dict__, "special_token_ids": special_ids, "special_token_lr_multiplier": mult}
    )

    with jax.set_mesh(mesh):
        grads = jax.tree.map(lambda x: jnp.ones_like(x, dtype=jnp.float32) * 0.01, model)
        base_tx = base_cfg.build(50)
        scaled_tx = scaled_cfg.build(50)
        base_updates, _ = base_tx.update(grads, base_tx.init(model), model, obj_fn=lambda _: jnp.array(0.0))
        scaled_updates, _ = scaled_tx.update(grads, scaled_tx.init(model), model, obj_fn=lambda _: jnp.array(0.0))

    idx = np.array(special_ids)
    other = np.array([i for i in range(256) if i not in special_ids])

    np.testing.assert_allclose(
        np.asarray(scaled_updates.transformer.token_embed)[idx],
        np.asarray(base_updates.transformer.token_embed)[idx] * mult,
        rtol=1e-5,
    )
    np.testing.assert_array_equal(
        np.asarray(scaled_updates.transformer.token_embed)[other],
        np.asarray(base_updates.transformer.token_embed)[other],
    )
    np.testing.assert_allclose(
        np.asarray(scaled_updates.transformer.output_proj)[:, idx],
        np.asarray(base_updates.transformer.output_proj)[:, idx] * mult,
        rtol=1e-5,
    )
    np.testing.assert_array_equal(
        np.asarray(scaled_updates.transformer.output_proj)[:, other],
        np.asarray(base_updates.transformer.output_proj)[:, other],
    )
    np.testing.assert_array_equal(
        np.asarray(scaled_updates.transformer.blocks[0].mlp.router),
        np.asarray(base_updates.transformer.blocks[0].mlp.router),
    )


def test_grug_moe_muonh_exp1_historical_grouping_routes_experts_to_adam_and_block_norms_to_muonh() -> None:
    model, mesh = _tiny_snowball()
    cfg = GrugMoeMuonHConfig(
        learning_rate=5e-5,
        adam_lr=5e-5,
        momentum=0.95,
        nesterov=True,
        backend_steps=5,
        beta1=0.9062,
        beta2=0.95,
        epsilon=3.8339433005718795e-15,
        muon_epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=None,
        coefficient_type="quintic",
        use_syrk=False,
        lr_schedule="constant",
        warmup=0.0,
        min_lr_ratio=1.0,
        parameter_grouping=ParameterGrouping.EXP1_HISTORICAL,
    )
    mask = cfg.create_mask(model)
    assert mask.transformer.blocks[0].mlp.expert_mlp.w_gate == "adam"
    assert mask.transformer.blocks[0].mlp.expert_mlp.w_up == "adam"
    assert mask.transformer.blocks[0].mlp.expert_mlp.w_down == "adam"
    assert mask.transformer.blocks[0].rms_attn.weight == "muonh"
    assert mask.transformer.blocks[0].rms_mlp.weight == "muonh"
    assert mask.transformer.embed_norm.weight == "adam"
    assert mask.transformer.final_norm.weight == "adam"
    assert mask.transformer.blocks[0].attn.w_q == "muonh"
    assert mask.transformer.blocks[0].shared.w_gate == "muonh"
    assert mask.transformer.output_proj == "adamh"

    with jax.set_mesh(mesh):
        leaves, treedef = jax.tree.flatten(model)
        keys = jax.random.split(jax.random.key(1), len(leaves))
        grads = jax.tree.unflatten(
            treedef,
            [jax.random.normal(k, x.shape, dtype=jnp.float32) * 1e-3 for k, x in zip(keys, leaves, strict=True)],
        )
        tx = cfg.build(50)
        updates, _ = tx.update(grads, tx.init(model), model, obj_fn=lambda _: jnp.array(0.0))
    # Verify 1-D block RMSNorm weight gets a finite hyperball tangent update (non-zero, bounded by lr).
    rms_w = np.asarray(model.transformer.blocks[0].rms_attn.weight, dtype=np.float32)
    rms_u = np.asarray(updates.transformer.blocks[0].rms_attn.weight, dtype=np.float32)
    assert np.all(np.isfinite(rms_u))
    rms_ratio = float(np.linalg.norm(rms_u) / np.linalg.norm(rms_w))
    assert 1e-5 < rms_ratio <= 5.5e-5
    # Verify expert_mlp gets Adam (~5e-3 relative step on ~0.01-std weights) vs MuonH (~5e-5).
    exp_w = np.asarray(model.transformer.blocks[0].mlp.expert_mlp.w_gate, dtype=np.float32)
    exp_u = np.asarray(updates.transformer.blocks[0].mlp.expert_mlp.w_gate, dtype=np.float32)
    exp_ratio = float(np.linalg.norm(exp_u) / np.linalg.norm(exp_w))
    assert exp_ratio > 1e-3


def test_trainer_offload_opt_state_matches_device_updates_exactly() -> None:
    """Offloading opt_state to pinned_host preserves bit-exact losses, weights, and opt_state across steps."""
    cfg = SnowballConfig(
        num_layers=2,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=32,
        num_experts=4,
        num_experts_per_token=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=16,
        vocab_size=64,
        max_seq_len=16,
        sliding_window=8,
        moe_implementation="scatter",
        moe_capacity_factor=None,
    )
    opt_cfg = GrugMoeMuonHConfig(
        learning_rate=5e-5,
        adam_lr=5e-5,
        momentum=0.95,
        nesterov=True,
        backend_steps=5,
        beta1=0.9062,
        beta2=0.95,
        epsilon=3.8339433005718795e-15,
        muon_epsilon=1e-8,
        weight_decay=0.0,
        max_grad_norm=None,
        coefficient_type="quintic",
        use_syrk=False,
        lr_schedule="constant",
        warmup=0.0,
        min_lr_ratio=1.0,
        parameter_grouping=ParameterGrouping.EXP1_HISTORICAL,
    )
    mesh_cfg = MeshConfig(
        axes={"context": 1, "replica": 1, "model": 1, "expert": 1, "data": 1},
        dcn_axes={"replica_dcn": 1},
        compute_mapping={"batch": ["replica_dcn", "data", "expert"], "position": "context", "vocab": "model"},
    )

    def loss_fn(model: SnowballLMHeadModel, example: LmExample, *, key=None):
        return model.next_token_loss_and_metrics(example, key=key, logsumexp_weight=1e-4)

    def run_steps(offload: bool):
        tcfg = TrainerConfig(
            id=f"test-offload-{offload}",
            train_batch_size=2,
            num_train_steps=3,
            use_explicit_mesh_axes=True,
            offload_opt_state=offload,
            mesh=mesh_cfg,
            tracker=(),
            load_checkpoint=False,
            require_accelerator=False,
        )
        tx = opt_cfg.build(3)
        with Trainer(tcfg, tx, loss_fn, add_default_hooks=False) as trainer:
            model = SnowballLMHeadModel.init(Axis("vocab", 64), cfg, key=jax.random.key(0))
            state = trainer.initial_state(jax.random.key(1), model=model)
            if offload:
                assert all(
                    leaf.sharding.memory_kind == "pinned_host"
                    for leaf in jax.tree.leaves(state.opt_state)
                    if isinstance(leaf, jax.Array)
                )
            losses = []
            Batch, Pos = Axis("batch", 2), Axis("position", 16)
            for i in range(3):
                tokens = hax.shard(
                    hax.named(
                        jax.random.randint(jax.random.key(10 + i), (2, 16), 0, 64, dtype=jnp.int32),
                        (Batch, Pos),
                    )
                )
                ex = LmExample(tokens=tokens, loss_weight=None)
                info = trainer.train_step(state, ex)
                state = info.state
                losses.append(float(info.loss))
            if offload:
                assert all(
                    leaf.sharding.memory_kind == "pinned_host"
                    for leaf in jax.tree.leaves(state.opt_state)
                    if isinstance(leaf, jax.Array)
                )
                assert all(
                    leaf.sharding.memory_kind == "device"
                    for leaf in jax.tree.leaves(state.model)
                    if isinstance(leaf, jax.Array)
                )
            model_arrays = [np.asarray(x) for x in jax.tree.leaves(state.model) if isinstance(x, jax.Array)]
            opt_arrays = [np.asarray(x) for x in jax.tree.leaves(state.opt_state) if isinstance(x, jax.Array)]
            return losses, model_arrays, opt_arrays

    dev_losses, dev_model, dev_opt = run_steps(False)
    off_losses, off_model, off_opt = run_steps(True)
    assert dev_losses == off_losses
    for a, b in zip(dev_model, off_model, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(dev_opt, off_opt, strict=True):
        np.testing.assert_array_equal(a, b)
