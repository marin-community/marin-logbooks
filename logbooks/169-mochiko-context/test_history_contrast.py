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

from .analysis import read_scores
from .chunk_boundary import CUT_PILOTS
from .direct_262 import PILOTS
from .history_contrast import HistoryContrast, checkpoint_id, parse_args
from .interpolate import Endpoint
from .native import COMPUTE_POLICY, _restore
from .paired_effect import effects
from .temporal_mean import TemporalMean
from .testing_native import small_model
from .testing_policy import ordinary_panel


def _args(root, size="d768", steps=(11684, 11692, 11708, 11740), strength=1.5):
    return [
        *f"--stage ctx262k --size {size} --corpus data --out output --checkpoint".split(),
        f"{root}/grug/{PILOTS[size]}/2026.12.23/checkpoints/step-{steps[-1]}",
        *f"--strength {strength} --qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *map(str, steps),
    ]


def _save_group(paths, base, shifts, *, use_master):
    endpoints, corrected = [], []
    for path, shift in zip(paths, shifts, strict=True):
        weights = jax.tree.map(lambda x, delta=shift: x + delta / 2048, base)
        pending = jnp.asarray([[1, 2, 5, 0], [-2, 6, 1, 3]], dtype=jnp.float32) * shift / 4096
        state = dict(params=weights, pending_qb_betas=pending)
        if use_master:
            state.update(master_params=weights, params=jax.tree.map(lambda x: jnp.zeros_like(x, jnp.bfloat16), weights))
        save_checkpoint(state, step=int(path.rsplit("-", 1)[1]), checkpoint_path=path, is_temporary=False)
        endpoints.append(Endpoint.open(path))
        corrected.append(apply_qb_betas(weights, pending))
    mean = jax.tree.map(lambda a, b, c, d: (a + b + c + d) / 4, *corrected)
    return TemporalMean(tuple(endpoints)), mean


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_sharded_contrast_combines_corrected_fp32_means_before_the_only_compute_cast(tmp_path):
    args = parse_args(_args(tmp_path))
    cfg = small_model()
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4)):
            initial = Transformer.init(cfg, key=jax.random.key(81))
            # Dyadic shifts put the final norm on opposite sides of a BF16 midpoint
            # depending on whether the two means were cast before extrapolation.
            base = jax.tree.map(lambda x: jnp.round(x * 4096) / 4096, initial)
            full, a = _save_group(args.source_paths, base, (7, 9, 11, 13), use_master=True)
            cut, b = _save_group(args.cut_paths, base, (0, 1, 3, 4), use_master=False)
            expected = {}
            for gamma in (0.0, 1.0, 0.5, 1.25, 1.5, 2.0):
                mixed = jax.tree.map(lambda x, y, g=gamma: g * x + (1 - g) * y, a, b)
                expected[gamma] = jax.tree.map(np.asarray, COMPUTE_POLICY.cast_to_compute(mixed))

        for gamma, reference in expected.items():
            weights = HistoryContrast(full, cut, gamma)
            model, _ = _restore(args.checkpoint, cfg, expert_shards=4, load_weights=weights.load)
            for weight in jax.tree.leaves(model.stacked_blocks.stacked.mlp.expert_mlp):
                assert sum(shard.data.nbytes for shard in weight.addressable_shards) == weight.nbytes
            if gamma == 1.5:
                assert model.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1.0078125
            if gamma in (0, 1):
                endpoint = full if gamma else cut
                plain, _ = _restore(endpoint.sources[-1].path, cfg, expert_shards=4, load_weights=endpoint.load)
                for actual, baseline in zip(jax.tree.leaves(model), jax.tree.leaves(plain), strict=True):
                    np.testing.assert_array_equal(actual, baseline)
            for actual, wanted in zip(jax.tree.leaves(model), jax.tree.leaves(reference), strict=True):
                np.testing.assert_array_equal(actual, wanted)

        with pytest.raises(ValueError, match="token_embed"):
            _restore(
                args.checkpoint, dataclasses.replace(cfg, vocab_size=128), expert_shards=4, load_weights=weights.load
            )


def _mean(paths, placement=None):
    return TemporalMean(tuple(Endpoint(path, f"digest{i}", "params", placement) for i, path in enumerate(paths)))


def test_later_window_requires_same_origin_steps_and_expert_placement():
    steps = (92447, 92463, 92495, 92559)
    args = parse_args(_args("root", "d1536", steps))
    expected = tuple(f"root/grug/{CUT_PILOTS['d1536']}/2026.12.23/checkpoints/step-{t}" for t in steps)
    assert args.cut_paths == expected
    full = _mean(args.source_paths)
    early = parse_args(_args("root", "d1536", (92439, 92447, 92463, 92495)))
    other = parse_args(_args("root", "d1024", (31072, 31080, 31096, 31128)))
    for wrong in (full, _mean(early.cut_paths), _mean(other.cut_paths), _mean(args.cut_paths, "changed")):
        with pytest.raises(ValueError, match=r"Cut saves|expert orders"):
            HistoryContrast(full, wrong, 1.5)

    for invalid in (
        _args("root", steps=(11680, 11692, 11708, 11740)),
        _args("root", strength=3),
        _args("root", "d1024", (31080, 31096, 31128, 31192)),  # No 128-update cut control.
        [s.replace(PILOTS["d768"], CUT_PILOTS["d768"]) for s in _args("root")],
        [*_args("root"), "--depth-ramp", "0.1"],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


def test_identity_protects_both_signed_windows_and_yields_paired_scores(tmp_path):
    args = parse_args(_args("root"))
    full, cut = _mean(args.source_paths), _mean(args.cut_paths)
    contrast = HistoryContrast(full, cut, 1.5)
    metadata = contrast.metadata()
    assert metadata["cut_weights"] == [-0.125] * 4 and metadata["full_weights"] == [0.375] * 4
    assert checkpoint_id(json.loads(json.dumps(metadata))) == metadata["checkpoint"]
    for branch in ("cut_sources", "full_sources"):
        changed = contrast.metadata()
        changed[branch][1]["metadata_digest"] = "other"
        with pytest.raises(ValueError, match="Inconsistent"):
            checkpoint_id(changed)
    with pytest.raises(ValueError, match="Inconsistent"):
        checkpoint_id(dict(metadata, strength=1.25))

    path, corpus = ordinary_panel(tmp_path, [("book", "a", "word", {"4k": [4], "64k": [3], "full": [2]})])
    before, after = tmp_path / "before", tmp_path / "after"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    before.write_text("".join(json.dumps(row | full.metadata()) + "\n" for row in rows))
    scored = [row | metadata for row in rows]
    scored[-1]["bits"] -= 1
    after.write_text("".join(json.dumps(row) + "\n" for row in scored))
    by_name = {e.metric: e.change.value for e in effects([(before, after)], corpus, ["book"], ["4k", "64k"])}
    assert by_name == {"full": -0.25, "4k": 0, "64k": 0, "gain_4k": 0.25, "gain_64k": 0.25}
    scored[0].update(dataclasses.replace(contrast, strength=2.0).metadata())
    after.write_text("".join(json.dumps(row) + "\n" for row in scored))
    with pytest.raises(ValueError, match="Mixed checkpoint"):
        read_scores(after)
