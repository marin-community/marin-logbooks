# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.model import Transformer

from .analysis import read_scores
from .bias_transplant import BiasTransplant, parse_args
from .interpolate import Endpoint
from .native import BATCH_AXES, _restore, target_logprobs
from .testing_native import small_model


def _save(tmp_path, model, step, pending, placement=None):
    path = str(tmp_path / f"step-{step}")
    state = dict(
        master_params=model,
        params=jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.bfloat16), model),
        pending_qb_betas=jnp.asarray(pending, dtype=jnp.float32),
    )
    save_checkpoint(
        state,
        step=step,
        checkpoint_path=path,
        is_temporary=False,
        metadata=placement.checkpoint_metadata() if placement else {},
    )
    return Endpoint.open(path)


def _bias(model):
    return model.stacked_blocks.stacked.mlp.router_bias


@pytest.mark.multidevice
@pytest.mark.timeout(180)
def test_transplant_changes_only_the_effective_routing_bias_on_sharded_weights(tmp_path):
    cfg = small_model()
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
            # The raw biases are zero. The pending values select disjoint top-two experts.
            a = _save(tmp_path, Transformer.init(cfg, key=jax.random.key(1)), 1, [[-2, -4, 5, 7]] * 2)
            b = _save(tmp_path, Transformer.init(cfg, key=jax.random.key(2)), 2, [[8.2, 7.4, -4, -2.3]] * 2)
        recipient, _ = _restore(a.path, cfg, expert_shards=4)
        donor, _ = _restore(b.path, cfg, expert_shards=4)
        control, _ = _restore(a.path, cfg, expert_shards=4, load_weights=BiasTransplant(a, a).load)
        hybrid, mesh = _restore(a.path, cfg, expert_shards=4, load_weights=BiasTransplant(a, b).load)
        with jax.set_mesh(mesh):
            jax.tree.map(np.testing.assert_array_equal, control, recipient)
            assert not np.array_equal(_bias(recipient), _bias(donor))
            expected = eqx.tree_at(_bias, recipient, _bias(donor))
            jax.tree.map(np.testing.assert_array_equal, hybrid, expected)
            assert _bias(hybrid).dtype == jnp.bfloat16
            for leaf in jax.tree.leaves(hybrid.stacked_blocks.stacked.mlp.expert_mlp):
                assert sum(shard.data.nbytes for shard in leaf.addressable_shards) == leaf.nbytes
            layout = NamedSharding(mesh, P(BATCH_AXES, None))
            ids = np.random.default_rng(389).integers(cfg.vocab_size, size=(4, 16), dtype=np.int32)
            positions = np.tile(np.array([2, 8, 14], dtype=np.int32), (4, 1))
            targets = np.take_along_axis(ids, positions + 1, axis=1)
            inputs = [jax.device_put(x, layout) for x in (ids, positions, targets)]
            actual = np.asarray(target_logprobs(hybrid, *inputs))
            assert np.isfinite(actual).all()
            assert np.max(np.abs(actual - target_logprobs(recipient, *inputs))) > 1e-4


def test_donor_manifest_and_expert_order_must_match_even_when_beta_shape_matches(tmp_path):
    cfg = small_model()
    pending = np.zeros((2, 4), dtype=np.float32)
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)):
        model = Transformer.init(cfg, key=jax.random.key(123))
        recipient = _save(tmp_path, model, 1, pending)
        placement = ExpertPlacement(recipient.path, 1, 1, ((1, 0, 2, 3), (0, 2, 1, 3)), "fixture")
        permuted = _save(tmp_path, model, 2, pending, placement)
        wrong = Transformer.init(dataclasses.replace(cfg, vocab_size=128), key=jax.random.key(3))
        incompatible = _save(tmp_path, wrong, 3, pending)
    with pytest.raises(ValueError, match="expert orders"):
        BiasTransplant(recipient, permuted)
    with pytest.raises(ValueError, match="token_embed"):
        _restore(recipient.path, cfg, expert_shards=1, load_weights=BiasTransplant(recipient, incompatible).load)


def test_cli_matches_the_stage_even_when_parameter_shapes_are_unchanged():
    path = "root/grug/cg169-d768-65k-x16-128-direct4k-growing-frozenqb-9a2b82ff/2026.12.23/checkpoints/step-11548"
    args = f"--corpus data --out out --size d768 --stage ctx65k --checkpoint {path} --donor-checkpoint".split()
    donor = "root/grug/mochiko-d768-ctx65k/2026.12.11/checkpoints/step-15303"
    assert parse_args([*args, donor + "/"]).donor_checkpoint == donor
    for wrong in (path.replace("-65k-", "-16k-"), donor.replace("ctx65k", "ctx16k"), path.replace("d768", "d1024")):
        with pytest.raises(SystemExit):
            parse_args([*args, wrong])


def test_scores_reject_mixed_bias_donors_and_swapped_directions(tmp_path):
    a = Endpoint("a", "aaa", "master_params")
    b = Endpoint("b", "bbb", "params")
    first = BiasTransplant(a, b)
    row = dict(
        source="book",
        uid="one",
        bits=1.0,
        n_bytes=1,
        n_tokens=1,
        dataset_hash="data",
        target_hash="target",
        prompt_hash="prompt",
        distance=None,
        needles=None,
        greedy_exact=None,
    )
    path = tmp_path / "scores.jsonl"
    for other in (first, BiasTransplant(a, a), BiasTransplant(b, a)):
        path.write_text(
            json.dumps(dict(**row, **first.metadata(), condition="4k"))
            + "\n"
            + json.dumps(dict(**row, **other.metadata(), condition="full"))
            + "\n"
        )
        if first == other:
            assert len(read_scores(path)) == 2
        else:
            with pytest.raises(ValueError, match="Mixed checkpoint"):
                read_scores(path)
