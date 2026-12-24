# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import shlex

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import Transformer, apply_qb_betas

from .direct_262 import PILOTS
from .fractional_split import mean_command
from .interpolate import Endpoint
from .matched_continuation import MATCHED_PILOTS
from .native import _restore
from .split_plan import REVERSE_PILOTS, SPLIT_PILOTS
from .switch_weight import SwitchWeight, checkpoint_id, parse_args
from .temporal_mean import TemporalMean
from .temporal_mean import parse_args as parse_mean_args
from .testing_native import small_model


def _args(size, pilot, steps, root="root"):
    return [
        *f"--size {size} --stage ctx262k --corpus data --out out --checkpoint".split(),
        f"{root}/grug/{pilot}/2026.12.23/checkpoints/step-{steps[-1]}",
        *"--qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *map(str, steps),
    ]


def _mean(paths):
    return TemporalMean(tuple(Endpoint(p, str(i), "master_params") for i, p in enumerate(paths)))


@pytest.mark.parametrize(
    ("size", "budget", "shared", "matched", "split"),
    [
        ("d768", 64, (11697, 11718, 11759), 11842, 11791),
        ("d1024", 64, (31085, 31106, 31149), 31234, 31181),
        ("d1536", 64, (92451, 92472, 92513), 92595, 92545),
        ("d2048", 64, (224903, 224922, 224960), 225037, 224992),
        ("d1536", 128, (92472, 92513, 92595), 92758, 92659),
        ("d2048", 128, (224922, 224960, 225037), 225189, 225101),
    ],
)
def test_switch_and_control_keep_equal_means_exact_source_manifests(size, budget, shared, matched, split):
    control = _args(size, MATCHED_PILOTS[size], (*shared, matched))
    switched = _args(size, SPLIT_PILOTS[size, budget], (*shared, split))
    paths = []
    for args in (control, switched):
        mean = _mean(parse_mean_args(args).source_paths)
        weighted = SwitchWeight(_mean(parse_args(args).source_paths))
        row = weighted.metadata()
        assert row["temporal_sources"] == mean.metadata()["temporal_sources"]
        assert row["temporal_weights"] == [0.25, 0.25, 0.375, 0.125]
        assert checkpoint_id(json.loads(json.dumps(row))) == row["checkpoint"] != mean.metadata()["checkpoint"]
        paths.append(row["temporal_sources"])
    assert paths[0][:-1] == paths[1][:-1] and paths[0][-1] != paths[1][-1]


@pytest.mark.parametrize("size", ["d768", "d1024", "d1536", "d2048"])
def test_fractional_windows_keep_their_own_parents_and_bind_the_weighted_digest(size):
    for split in (False, True):
        argv = shlex.split(mean_command(size, split=split))[5:]
        weighted = SwitchWeight(_mean(parse_args(argv).source_paths))
        row = weighted.metadata()
        assert checkpoint_id(row) == row["checkpoint"]
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(dict(row, temporal_weights=[0.25] * 4))
        row["temporal_sources"][2]["metadata_digest"] = "changed"
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(row)


def test_rejects_valid_but_unaligned_means_at_cli_and_offline():
    for pilot, steps in (
        (SPLIT_PILOTS["d1536", 128], (92603, 92611, 92627, 92659)),
        (PILOTS["d1536"], (92439, 92447, 92463, 92495)),
        (REVERSE_PILOTS["d1536"], (92439, 92447, 92463, 92545)),
    ):
        args = _args("d1536", pilot, steps)
        mean = _mean(parse_mean_args(args).source_paths)
        with pytest.raises(ValueError, match="aligned"):
            checkpoint_id(mean.metadata())
        with pytest.raises(SystemExit):
            parse_args(args)


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_sharded_weighted_model_corrects_pending_bias_and_matches_one_cast_fp64_reference(tmp_path):
    args = parse_args(_args("d1536", SPLIT_PILOTS["d1536", 128], (92472, 92513, 92595, 92659), tmp_path))
    cfg = small_model()
    sources, corrected = [], []
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4)):
            model = Transformer.init(cfg, key=jax.random.key(37))
            base = jax.tree.map(lambda x: jnp.round(x * 4096) / 4096, model)
            # The weighted norm rounds up at 1 + 8.25/2048. Uniform weights or
            # BF16-rounded donors would each round it down to 1.
            for path, step, shift in zip(args.source_paths, args.steps, (7, 7, 11, 5), strict=True):
                weights = jax.tree.map(lambda x, s=shift: x + s / 2048, base)
                pending = jnp.asarray([[1, 2, 5, 0], [-2, 6, 1, 3]], dtype=jnp.float32) * shift / 4096
                state = dict(
                    params=jax.tree.map(lambda x: jnp.zeros_like(x, jnp.bfloat16), weights),
                    master_params=weights,
                    pending_qb_betas=pending,
                )
                save_checkpoint(state, step=step, checkpoint_path=path, is_temporary=False)
                sources.append(Endpoint.open(path))
                corrected.append(apply_qb_betas(weights, pending))
            expected = jax.tree.map(lambda *xs: np.average(xs, axis=0, weights=[2, 2, 3, 1]), *corrected)
        weighted = SwitchWeight(TemporalMean(tuple(sources)))
        actual, _ = _restore(args.checkpoint, cfg, expert_shards=4, load_weights=weighted.load)
        assert actual.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1.0078125
        for weight in jax.tree.leaves(actual.stacked_blocks.stacked.mlp.expert_mlp):
            assert sum(s.data.nbytes for s in weight.addressable_shards) == weight.nbytes
        for value, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            assert value.dtype == jnp.bfloat16
            np.testing.assert_array_equal(value, reference.astype(jnp.bfloat16))
