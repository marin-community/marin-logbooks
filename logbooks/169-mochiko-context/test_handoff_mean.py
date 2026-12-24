# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices
from levanter.utils.jax_utils import leaf_key_paths

from experiments.grug.moe_hero_ep.model import Transformer, apply_qb_betas

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .handoff_mean import HandoffMean, Scope, checkpoint_id, parse_args
from .interpolate import Endpoint
from .matched_continuation import DIRECT_65K
from .native import _restore
from .prefix_swap import _model
from .temporal_mean import TemporalMean
from .testing_native import small_model


def _args(root, size, offsets, scope="all"):
    name, start = DIRECT_65K[size]
    last = DIRECT_END if size == "d2048" and offsets[-1] > 128 else PILOTS[size]
    return [
        *f"--stage ctx262k --size {size} --corpus data --out output --checkpoint".split(),
        f"{root}/grug/{last}/2026.12.23/checkpoints/step-{start + offsets[-1]}",
        "--parent-checkpoint",
        f"{root}/{name}/2026.12.23/checkpoints/step-{start}",
        *f"--scope {scope} --qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *(str(start + t) for t in offsets),
    ]


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_sharded_handoff_blend_matches_corrected_fp64_reference_and_changes_only_global_projections(tmp_path):
    args = parse_args(_args(tmp_path, "d2048", (64, 128, 256, 512)))
    # Layer 2 is periodic and layer 3 is also global because it is last.
    cfg = replace(small_model(), num_layers=3)
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4)):
            base = Transformer.init(cfg, key=jax.random.key(169))
            base = jax.tree.map(lambda x: jnp.round(x * 4096) / 4096, base)
            corrected = []
            paths = (args.parent_checkpoint, *args.source_paths)
            for path, delta in zip(paths, (0, 7, 9, 11, 13), strict=True):
                weights = jax.tree.map(lambda x, d=delta: x + d / 2048, base)
                betas = (jnp.arange(12, dtype=jnp.float32).reshape(3, 4) - 4) * (delta + 1) / 1024
                state = dict(
                    params=jax.tree.map(lambda x: jnp.zeros_like(x, jnp.bfloat16), weights),
                    master_params=weights,
                    pending_qb_betas=betas,
                )
                save_checkpoint(state, step=int(path.rsplit("-", 1)[1]), checkpoint_path=path, is_temporary=False)
                corrected.append(jax.tree.map(np.asarray, apply_qb_betas(weights, betas)))
            parent, *saves = corrected
            mean = jax.tree.map(lambda *xs: np.mean(xs, axis=0, dtype=np.float64), *saves)
            expected = jax.tree.map(lambda p, m: 0.25 * p + 0.75 * m, parent, mean)

        uniform = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
        for scope in Scope:
            blend = HandoffMean(Endpoint.open(args.parent_checkpoint), uniform, scope)
            model, _ = _restore(args.checkpoint, cfg, expert_shards=4, load_weights=blend.load)
            # Casting the mean to BF16 before mixing instead yields 1.0078125.
            assert model.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1
            for tensor in jax.tree.leaves(model.stacked_blocks.stacked.mlp.expert_mlp):
                assert sum(s.data.nbytes for s in tensor.addressable_shards) == tensor.nbytes
            names = jax.tree.leaves(leaf_key_paths(model))
            for name, actual, mixed, avg, initial in zip(
                names,
                jax.tree.leaves(model),
                jax.tree.leaves(expected),
                jax.tree.leaves(mean),
                jax.tree.leaves(parent),
                strict=True,
            ):
                ref = mixed.copy()
                if name.startswith("stacked_blocks.stacked.attn.w_"):
                    if scope == Scope.PRESERVE_GLOBAL:
                        ref[1:] = avg[1:]
                    elif scope == Scope.BOOST_GLOBAL:
                        ref[1:] = 1.5 * avg[1:] - 0.5 * initial[1:]
                assert actual.dtype == jnp.bfloat16
                np.testing.assert_array_equal(actual, ref.astype(jnp.bfloat16), err_msg=name)


@pytest.mark.parametrize(
    "size,offsets",
    [
        *((size, (8, 16, 32, 64)) for size in PILOTS),
        ("d768", (16, 32, 64, 95)),
        ("d1024", (32, 64, 128, 254)),
        ("d1536", (128, 256, 512, 754)),
        ("d2048", (64, 128, 256, 512)),
        ("d2048", (128, 256, 512, 1024)),
        ("d2048", (256, 512, 1024, 1833)),
    ],
)
def test_handoff_source_manifests_include_original_segments_and_scope(size, offsets):
    args = parse_args(_args("root", size, offsets, "preserve-global"))
    for path, t in zip(args.source_paths, offsets, strict=True):
        owner = DIRECT_END if size == "d2048" and t > 128 else PILOTS[size]
        assert path == f"root/grug/{owner}/2026.12.23/checkpoints/step-{DIRECT_65K[size][1] + t}"
    mean = TemporalMean(tuple(Endpoint(p, f"hash{i}", "master_params") for i, p in enumerate(args.source_paths)))
    model = HandoffMean(Endpoint(args.parent_checkpoint, "pinned", "master_params"), mean, args.scope)
    row = json.loads(json.dumps(model.metadata()))
    assert checkpoint_id(row) == row["checkpoint"]
    assert row["parent_weight"] == 0.25 and row["temporal_weights"] == [0.1875] * 4
    assert replace(model, scope=Scope.ALL).metadata()["checkpoint"] != row["checkpoint"]
    for changed in (
        dict(row, parent_source=dict(row["parent_source"], metadata_digest="different")),
        dict(row, temporal_sources=[dict(s, weights="params") for s in row["temporal_sources"]]),
        dict(row, temporal_weights=[0.25] * 4),
        dict(row, scope="all"),
    ):
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(changed)
    with pytest.raises(ValueError, match="expert orders"):
        replace(model, parent=replace(model.parent, placement="other"))


def test_boost_manifest_binds_global_displacement_and_distinguishes_scope():
    args = parse_args(_args("root", "d768", (8, 16, 32, 64), "boost-global"))
    mean = TemporalMean(tuple(Endpoint(p, f"hash{i}", "master_params") for i, p in enumerate(args.source_paths)))
    model = HandoffMean(Endpoint(args.parent_checkpoint, "pinned", "master_params"), mean, args.scope)
    row = model.metadata()
    preserved = replace(model, scope=Scope.PRESERVE_GLOBAL).metadata()
    assert checkpoint_id(row) != checkpoint_id(preserved)
    assert row["global_displacement"] == 1.5
    assert "global_displacement" not in preserved
    settings = dict(size="d768", stage="ctx262k", qk=1.48)
    assert _model(row | settings).endpoints == (model.parent, *mean.sources)
    for changed in (dict(row, global_displacement=1.0), dict(row, scope="preserve-global")):
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(changed)
        with pytest.raises(ValueError, match="Inconsistent"):
            _model(changed | settings)


def test_rejects_cross_branch_handoff_wrong_windows_and_additional_corrections():
    valid = _args("root", "d2048", (64, 128, 256, 512))
    for invalid in (
        [arg.replace(DIRECT_END, STAGED_END) for arg in valid],
        [arg.replace("step-224884", "step-224883") for arg in valid],
        [arg.replace(DIRECT_65K["d2048"][0], DIRECT_65K["d1536"][0]) for arg in valid],
        _args("root", "d2048", (32, 64, 128, 256)),
        _args("root", "d768", (8, 32, 64, 95)),
        [*valid, "--history-guard", "0", "--similarity-scale", "16", "--token-losses"],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)
