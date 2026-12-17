# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for GrugMoeMuonHConfig on SnowballLMHeadModel."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis
from jax.sharding import AxisType, Mesh
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel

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
