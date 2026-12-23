# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import jax.numpy as jnp
import jmp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint_metadata, save_checkpoint
from levanter.data.text.examples import GrugLmExample
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.checkpointing import restore_grug_state_and_source
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import (
    GrugTrainerConfig,
    MasterParamMode,
    _make_train_step,
    _prepare_restored_state,
    initial_state,
    restore_template_from,
    template_for_candidate_layout,
)

from .kv_expansion import GlobalKVExpansion
from .native import BATCH_AXES, _compute_weights, _restore_global_kv


def _tiny(heads):
    # Layer 1 is scheduled global and layer 2 is a final, incomplete group.
    return GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=1,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=3,
        num_heads=4,
        num_kv_heads=heads,
        local_kv_heads=heads,
        global_kv_heads=heads // 2,
        head_dim=8,
        max_seq_len=8,
        sliding_window=4,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.08,
        qk_mult=1.48,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
        attention_implementation="reference",
        moe_implementation="fixed_all_to_all",
        sconv=True,
    )


def _batch(mesh):
    shape = (max(2, mesh.size), 8)
    tokens = np.random.default_rng(0).integers(0, 64, size=shape, dtype=np.int32)
    weights = np.ones(shape, dtype=np.float32)
    weights[:, -1] = 0
    layout = NamedSharding(mesh, P(BATCH_AXES, None))
    return GrugLmExample(tokens=jax.device_put(tokens, layout), loss_weight=jax.device_put(weights, layout))


@jax.jit
def _logits(model, tokens):
    segments = jnp.broadcast_to(jnp.array([0, 0, 1, 1, 1, 1, 1, 1]), tokens.shape)
    return model.logits(tokens, mask=AttentionMask.causal().with_segment_ids(segments))


def _assert_handoff(parent, split):
    # Check the entire state, including all local layers, optimizer clocks, and pending router bias.
    for (path, original), actual in zip(
        jax.tree_util.tree_leaves_with_path(parent), jax.tree.leaves(split), strict=True
    ):
        name = jax.tree_util.keystr(path)
        assert original.sharding == actual.sharding, name
        expected = np.array(original)
        if name.endswith((".attn.w_k", ".attn.w_v", ".attn.sconv_k.weight")):
            copied = np.take(expected[1:], np.r_[0:8, 0:8, 8:16, 8:16], axis=-1)
            if name.startswith(".opt_state."):
                assert np.any(copied != 0), name
                copied = copied / (4 if ".nu." in name else 2)
            expected[1:] = copied
        np.testing.assert_array_equal(actual, expected, err_msg=name)


@pytest.fixture
def sharded_mesh():
    # Follow MuonH's sharded stack path and exercise the channel-sharded convolution.
    with use_cpu_devices(2):
        yield compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_real_muonh_handoff_clones_once_and_resumes_the_exact_next_update(tmp_path, sharded_mesh):
    mesh = sharded_mesh
    config = _tiny(4)
    expanded = replace(config, global_kv_heads=4)
    optimizer = GrugMoeMuonHConfig(learning_rate=1e-2, adam_lr=1e-2, warmup=0, use_syrk=False).build(100)
    mp = jmp.get_policy("params=bfloat16,compute=bfloat16,output=float32")
    mode = MasterParamMode.FP32_PINNED_HOST
    options = dict(ema_beta=0.9, offload_opt_state=True, master_param_mode=mode)
    step = _make_train_step(optimizer, mp, z_loss_weight=1e-4, **options)
    source = str(tmp_path / "parent" / "step-1")
    root = str(tmp_path / "run")
    handoff = GlobalKVExpansion.for_model(source, 1, "tiny", config)

    def init(cfg):
        return jax.jit(lambda key: initial_state(cfg, optimizer=optimizer, mp=mp, key=key, **options))(jax.random.key(0))

    def restore():
        state, path = restore_grug_state_and_source(
            template,
            checkpoint_search_paths=[root, source],
            load_checkpoint_setting=True,
            mesh=mesh,
            allow_partial=False,
            template_for_candidate=lambda candidate: template_for_candidate_layout(template, candidate, mode),
        )
        assert path is not None
        return _prepare_restored_state(state, None, loaded_checkpoint=path, handoff=handoff)

    with jax.set_mesh(mesh):
        batch = _batch(mesh)
        parent, _, _ = step(init(config), batch)
        save_checkpoint(parent, 1, source, is_temporary=False)
        template = restore_template_from(init(expanded))
        split = restore()
        _assert_handoff(parent, split)
        with pytest.raises(ValueError, match="permanent global KV parent"):
            handoff.restore(split, "different", load_checkpoint_metadata(source))
        for before, after in ((parent.params, split.params), (parent.ema_params, split.ema_params)):
            np.testing.assert_array_equal(_logits(after, batch.tokens), _logits(before, batch.tokens))

        trained, metrics, _ = step(split, batch)
        assert np.isfinite(float(metrics["train/loss"]))
        attention = trained.master_params.stacked_blocks.stacked.attn
        for weights in (attention.w_k, attention.w_v, attention.sconv_k.weight):
            assert np.all(np.any(np.asarray(weights)[1:, :, :8] != np.asarray(weights)[1:, :, 8:16], axis=(1, 2)))

        path = f"{root}/step-2"
        extra = GrugTrainerConfig(checkpoint_handoff=handoff).checkpoint_metadata()
        save_checkpoint(trained, 2, path, metadata=extra, is_temporary=True)
        resumed = restore()
        assert int(resumed.step) == 2
        with pytest.raises(ValueError, match="matching checkpoint handoff"):
            _prepare_restored_state(resumed, None, loaded_checkpoint=path)
        with pytest.raises(ValueError, match="mismatched"):
            replace(handoff, source_checkpoint="other").restore(resumed, path, load_checkpoint_metadata(path))
        continuous, _, _ = step(trained, batch)
        restarted, _, _ = step(resumed, batch)
        for a, b in zip(jax.tree.leaves(continuous), jax.tree.leaves(restarted), strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.timeout(120)
def test_single_parent_head_and_checkpoint_modes(tmp_path):
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    cfg = _tiny(2)
    source = str(tmp_path / "original")
    trained = str(tmp_path / "expanded")
    handoff = GlobalKVExpansion.for_model(source, 9, "tiny", cfg)
    with jax.set_mesh(mesh):
        tokens = _batch(mesh).tokens
        model = Transformer.init(cfg, key=jax.random.key(813))
        pending = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
        save_checkpoint({"params": model, "pending_qb_betas": pending}, 9, source, is_temporary=False)
        before = _compute_weights(source, cfg, mesh)
        clone, _, parent_info = _restore_global_kv(source, cfg, size="tiny", mode="clone", expert_shards=1)
        np.testing.assert_array_equal(_logits(before, tokens), _logits(clone, tokens))
        independent = Transformer.init(replace(cfg, global_kv_heads=2), key=jax.random.key(0))
        extra = GrugTrainerConfig(checkpoint_handoff=handoff).checkpoint_metadata()
        save_checkpoint(
            {"params": independent, "pending_qb_betas": pending}, 10, trained, metadata=extra, is_temporary=False
        )
        with pytest.raises(ValueError, match="explicit handoff"):
            _compute_weights(trained, cfg, mesh)
        loaded, _, info = _restore_global_kv(trained, cfg, size="tiny", mode="expanded", expert_shards=1)
        actual = loaded.stacked_blocks.stacked.attn.w_v
        np.testing.assert_array_equal(actual, independent.stacked_blocks.stacked.attn.w_v.astype(actual.dtype))
        assert parent_info["adapter_sha256"] != info["adapter_sha256"]
        assert info["kv_handoff"] == parent_info["kv_handoff"] == handoff.checkpoint_metadata()
    metadata = load_checkpoint_metadata(source)
    saved = load_checkpoint_metadata(trained)
    assert GlobalKVExpansion.for_inference("expanded", trained, "tiny", cfg, saved) == handoff
    with pytest.raises(ValueError, match="mode"):
        GlobalKVExpansion.for_inference("clone", trained, "tiny", cfg, saved)
    with pytest.raises(ValueError, match="mode"):
        GlobalKVExpansion.for_inference("expanded", source, "tiny", cfg, metadata)
    with pytest.raises(ValueError, match="different expansion layout"):
        GlobalKVExpansion.for_inference("expanded", trained, "tiny", _tiny(4), saved)
