# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import Transformer, apply_qb_betas

from .direct_262 import PILOTS
from .history_transfer import HistoryTransfer, checkpoint_id, parse_args
from .interpolate import Endpoint
from .matched_continuation import MATCHED_PILOTS
from .native import _restore
from .temporal_mean import TemporalMean
from .testing_native import small_model


def _args(root, size="d768", steps=(11684, 11692, 11708, 11740), anchor="cut"):
    return [
        *f"--stage ctx262k --size {size} --corpus data --out output --checkpoint".split(),
        f"{root}/grug/{PILOTS[size]}/2026.12.23/checkpoints/step-{steps[-1]}",
        *f"--anchor {anchor} --strength .5 --qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *map(str, steps),
    ]


def _save(paths, base, shift):
    sources, values = [], []
    for path, delta in zip(paths, (-3, -2, 1, 4), strict=True):
        scale = shift + delta
        weights = jax.tree.map(lambda x, s=scale: x + s / 2048, base)
        betas = jnp.asarray([[1, -3, 0, 2], [7, 0, 3, -2]], dtype=jnp.float32) * scale / 1024
        state = dict(
            params=jax.tree.map(lambda x: jnp.zeros_like(x, jnp.bfloat16), weights),
            master_params=weights,
            pending_qb_betas=betas,
        )
        save_checkpoint(state, step=int(path.rsplit("-", 1)[1]), checkpoint_path=path, is_temporary=False)
        sources.append(Endpoint.open(path))
        values.append(apply_qb_betas(weights, betas))
    reference = jax.tree.map(lambda *xs: np.mean(xs, axis=0, dtype=np.float64), *values)
    return TemporalMean(tuple(sources)), reference


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_sharded_transfer_both_anchors_match_explicit_fp64_reference_after_one_cast(tmp_path):
    args = parse_args(_args(tmp_path))
    cfg = small_model()
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4)):
            # Dyadic values make the FP64 reference exact. Premature BF16 rounding
            # would change the first cut transfer's norm from 1.0078125 to 1.
            initial = Transformer.init(cfg, key=jax.random.key(111))
            base = jax.tree.map(lambda x: jnp.round(x * 4096) / 4096, initial)
            full, f = _save(args.source_paths, base, 9)
            matched, m = _save(args.matched_paths, base, 5)
            cut, c = _save(args.cut_paths, base, 1)

        for control, gamma in ((cut, 0.5), (cut, 1.5), (None, 0.5), (None, 1.0), (None, 1.5)):
            model = HistoryTransfer(full, matched, control, gamma)
            weights, _ = _restore(args.checkpoint, cfg, expert_shards=4, load_weights=model.load)
            if control and gamma == 0.5:
                assert weights.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1.0078125
            for tensor in jax.tree.leaves(weights.stacked_blocks.stacked.mlp.expert_mlp):
                assert sum(s.data.nbytes for s in tensor.addressable_shards) == tensor.nbytes
            reference = jax.tree.map(lambda x, y, z, g=gamma: x + g * (y - z), m, f, c if control else m)
            for actual, expected in zip(jax.tree.leaves(weights), jax.tree.leaves(reference), strict=True):
                assert actual.dtype == jnp.bfloat16
                np.testing.assert_array_equal(actual, expected.astype(jnp.bfloat16))


def _mean(paths):
    return TemporalMean(tuple(Endpoint(path, f"digest{i}", "params") for i, path in enumerate(paths)))


@pytest.mark.parametrize(
    "size,steps,matched",
    [
        ("d768", (11684, 11692, 11708, 11740), (11697, 11718, 11759, 11842)),
        ("d1024", (31072, 31080, 31096, 31128), (31085, 31106, 31149, 31234)),
        ("d1536", (92439, 92447, 92463, 92495), (92451, 92472, 92513, 92595)),
        ("d1536", (92447, 92463, 92495, 92559), (92472, 92513, 92595, 92758)),
    ],
)
def test_matched_anchor_uses_rounded_flop_saves_and_excludes_cut(size, steps, matched):
    args = parse_args(_args("root", size, steps, "matched"))
    directory = f"root/grug/{MATCHED_PILOTS[size]}/2026.12.23/checkpoints"
    assert args.matched_paths == tuple(f"{directory}/step-{s}" for s in matched)
    assert not args.cut_paths
    transfer = HistoryTransfer(_mean(args.source_paths), _mean(args.matched_paths), None, 1.5)
    row = transfer.metadata()
    assert row["matched_weights"] == [-0.125] * 4
    assert row["cut_sources"] == row["cut_weights"] == []
    assert checkpoint_id(json.loads(json.dumps(row))) == row["checkpoint"]
    with pytest.raises(ValueError, match="Inconsistent"):
        checkpoint_id(dict(row, anchor="cut"))


def test_transfer_rejects_cross_window_and_wrong_arm_even_if_individually_valid():
    early = parse_args(_args("root", "d1536", (92439, 92447, 92463, 92495)))
    later = parse_args(_args("root", "d1536", (92447, 92463, 92495, 92559)))
    transfer = HistoryTransfer(_mean(early.source_paths), _mean(early.matched_paths), _mean(early.cut_paths), 0.75)
    row = transfer.metadata()
    assert row["matched_weights"] == [0.25] * 4 and row["cut_weights"] == [-0.1875] * 4
    assert checkpoint_id(json.loads(json.dumps(row))) == row["checkpoint"]
    for other in (_mean(later.matched_paths), transfer.full):
        with pytest.raises(ValueError, match="matched"):
            dataclasses.replace(transfer, matched=other)
    with pytest.raises(ValueError, match="cut"):
        dataclasses.replace(transfer, cut=_mean(later.cut_paths))
    for key in ("matched_sources", "cut_sources", "full_sources"):
        edited = transfer.metadata()
        edited[key][-1]["metadata_digest"] = "changed"
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(edited)
    with pytest.raises(ValueError, match="Inconsistent"):
        checkpoint_id(dict(row, matched_weights=[0.0625] * 4))
