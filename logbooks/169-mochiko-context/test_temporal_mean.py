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
from .chunk_boundary import (
    ADAPTIVE_PILOTS,
    CUT_PERIODIC_PILOTS,
    CUT_PILOTS,
    HALF_CUT_PILOTS,
    LONG_CUT_PILOTS,
    PERIODIC_PILOTS,
    TERMINAL_CUT_PILOTS,
    TERMINAL_CUT_SAVES,
    long_cut_saves,
)
from .cue_training import CUE_PILOTS
from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .history_view import HISTORY_PILOTS
from .interpolate import Endpoint
from .matched_continuation import MATCHED_PILOTS
from .matched_exposure import CONTINUATION, DEFAULT, QUARTER
from .native import COMPUTE_POLICY, _restore
from .policy_comparison import compare
from .progress_recipes import PILOTS as PROGRESS_PILOTS
from .repeat_pilots import INTERLEAVE_REPEATS, REPEAT_SEEDS, repeat_pilot
from .split_plan import REVERSE_PILOTS, SPLIT_PILOTS
from .temporal_mean import (
    DELTA_PILOTS,
    DENSITY_PILOTS,
    EVIDENCE_PILOTS,
    GLOBAL_PILOTS,
    MOVE_PILOTS,
    POOL_PILOTS,
    RATE_PILOTS,
    SHORTER_CONTROLS,
    TEACHER_PILOTS,
    TILE_PILOTS,
    TemporalMean,
    parse_args,
)
from .testing_native import small_model
from .testing_policy import conditional_panel


def _long_args(size, run, steps, root="root"):
    last = f"{root}/grug/{run}/2026.12.23/checkpoints/step-{steps[-1]}"
    return [
        *f"--stage ctx262k --size {size} --corpus data --out out --checkpoint".split(),
        last,
        *"--qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *map(str, steps),
    ]


@pytest.mark.multidevice
@pytest.mark.timeout(240)
def test_streamed_mean_preserves_shards_and_casts_only_after_combining_corrected_masters(tmp_path):
    config = small_model()
    steps = (224900, 224916, 224948, 225012)
    paths = parse_args(_long_args("d2048", CONTINUATION, steps, tmp_path)).source_paths
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
            base = Transformer.init(config, key=jax.random.key(102))
            endpoints, corrected = [], []
            # Averaging the four BF16-rounded norm weights gives 1.0. The FP32 mean rounds up.
            for i, (step, path, delta) in enumerate(zip(steps, paths, (0.002, 0.002, 0.007, 0.007), strict=True), 1):
                model = jax.tree.map(lambda x, d=delta: x + d, base)
                pending = jnp.array([[1, 0, -2, 2], [-2, 3, 1, 1]], dtype=jnp.float32) * i
                state = dict(
                    master_params=model,
                    params=jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.bfloat16), model),
                    pending_qb_betas=pending,
                )
                save_checkpoint(state, step=step, checkpoint_path=path, is_temporary=False)
                endpoints.append(Endpoint.open(path))
                corrected.append(apply_qb_betas(model, pending))
            expected = jax.tree.map(lambda a, b, c, d: (a + b + c + d) / 4, *corrected)
            expected = jax.tree.map(np.asarray, COMPUTE_POLICY.cast_to_compute(expected))

        mean = TemporalMean(tuple(endpoints))
        model, _ = _restore(endpoints[-1].path, config, expert_shards=4, load_weights=mean.load)
        for weight in jax.tree.leaves(model.stacked_blocks.stacked.mlp.expert_mlp):
            assert sum(shard.data.nbytes for shard in weight.addressable_shards) == weight.nbytes
        assert model.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1.0078125
        for actual, reference in zip(jax.tree.leaves(model), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(actual, reference)

        wrong = dataclasses.replace(config, vocab_size=128)
        with pytest.raises(ValueError, match="token_embed"):
            _restore(endpoints[-1].path, wrong, expert_shards=4, load_weights=mean.load)


def test_four_steps_are_confined_to_the_requested_65k_segment_and_policy():
    run = "root/grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148/v1/checkpoints"
    args = f"--stage ctx65k --size d2048 --corpus data --out out --checkpoint {run}/step-224884".split()
    steps = "--steps 223860 224372 224756 224884".split()
    policy = "--qk 1.48 --log-scale 5632 .113 1".split()
    parsed = parse_args([*args, *steps, *policy])
    assert parsed.log_scale.n_floor == 5632
    assert parsed.steps == [223860, 224372, 224756, 224884]
    assert parsed.counts is None
    counts = parse_args([*args, *steps, *policy, "--history-guard", "0", "--similarity-scale", "16", "--token-losses"])
    assert counts.conditions == ["4k", "16k", "32k", "full"]
    assert counts.counts.guard == 0 and counts.counts.temperature == 16
    direct = [arg.replace("p2048", "direct4k").replace("224884", "222836") for arg in args]
    parse_args([*direct, *"--steps 221812 222324 222708 222836".split(), *policy])
    for invalid in (
        [*args, *steps],  # Would silently load the staged model with standard attention.
        [*args, *steps, *policy, "--continuous-cache", "--sources", "book"],
        [*args, *steps, *policy, "--query-adapter", "adapter"],
        [*args, "--steps", "223348", *steps[2:], *policy],  # Belongs to the preceding pilot.
        [*args, "--steps", "224372", "223860", *steps[3:], *policy],
        [*args, *steps[:-1], "224883", *policy],
        [*direct, *steps, *policy],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


def test_matched_65k_windows_use_only_their_own_four_saves_at_262k():
    run = MATCHED_PILOTS["d1536"]
    steps = [92451, 92472, 92513, 92595, 92758]
    for window in (steps[:-1], steps[1:]):
        args = parse_args(_long_args("d1536", run, window))
        assert args.source_paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{s}" for s in window)
    for invalid in (
        _long_args("d1536", run, [steps[0], *steps[2:]]),
        _long_args("d1536", run.replace("-matched", ""), steps[:4]),
        _long_args("d1536", run.replace("36cfc5ce", "01234567"), steps[:4]),
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


@pytest.mark.parametrize(
    "size,budget,handoff",
    [
        ("d768", 64, 11759),
        ("d1024", 64, 31149),
        ("d1536", 64, 92513),
        ("d1536", 128, 92595),
        ("d2048", 64, 224960),
        ("d2048", 128, 225037),
    ],
)
def test_delayed_switch_uses_only_saves_after_the_budget_matched_handoff(size, budget, handoff):
    pilot = SPLIT_PILOTS[size, budget]
    steps = [handoff + i * (budget // 16) for i in (1, 2, 4, 8)]
    paths = parse_args(_long_args(size, pilot, steps)).source_paths
    assert paths == tuple(f"root/grug/{pilot}/2026.12.23/checkpoints/step-{s}" for s in steps)
    for invalid in ([handoff, *steps[1:]], [steps[0] + 1, *steps[1:]], [s - 1 for s in steps]):
        with pytest.raises(SystemExit):
            parse_args(_long_args(size, pilot, invalid))


@pytest.mark.parametrize(
    "size,budget,steps",
    [
        ("d768", 64, (11697, 11718, 11759, 11791)),
        ("d1024", 64, (31085, 31106, 31149, 31181)),
        ("d1536", 64, (92451, 92472, 92513, 92545)),
        ("d1536", 128, (92472, 92513, 92595, 92659)),
        ("d2048", 64, (224903, 224922, 224960, 224992)),
        ("d2048", 128, (224922, 224960, 225037, 225101)),
    ],
)
def test_aligned_split_resolves_the_65k_handoff_and_262k_endpoint_to_their_owners(size, budget, steps):
    split, matched = SPLIT_PILOTS[size, budget], MATCHED_PILOTS[size]
    paths = parse_args(_long_args(size, split, steps)).source_paths
    assert paths == tuple(
        f"root/grug/{run}/2026.12.23/checkpoints/step-{step}"
        for run, step in zip((matched, matched, matched, split), steps, strict=True)
    )
    saves = tuple(Endpoint(path, f"h{i}", "master_params") for i, path in enumerate(paths))
    assert TemporalMean(saves).metadata()["temporal_steps"] == list(steps)
    # A save on the split branch cannot stand in for the matched handoff.
    wrong = dataclasses.replace(saves[2], path=paths[2].replace(matched, split))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((*saves[:2], wrong, saves[-1]))
    for invalid in ((*steps[:2], steps[2] + budget // 16, steps[-1]), (*steps[:3], steps[-1] - 1)):
        with pytest.raises(SystemExit):
            parse_args(_long_args(size, split, invalid))


@pytest.mark.parametrize(
    "size,start,late",
    [
        ("d768", 11676, (11718, 11729, 11750, 11791)),
        ("d1024", 31064, (31107, 31117, 31138, 31181)),
        ("d1536", 92431, (92473, 92483, 92504, 92545)),
        ("d2048", 224884, (224926, 224935, 224954, 224992)),
    ],
)
def test_reverse_65k_endpoint_selects_direct_262k_prefix_only_for_aligned_mean(size, start, late):
    run = REVERSE_PILOTS[size]
    aligned = (start + 8, start + 16, start + 32, late[-1])
    paths = parse_args(_long_args(size, run, late)).source_paths
    assert paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{t}" for t in late)
    args = _long_args(size, run, aligned)
    donors = parse_args(args).source_paths
    assert donors[:-1] == tuple(f"root/grug/{PILOTS[size]}/2026.12.23/checkpoints/step-{t}" for t in aligned[:3])
    assert donors[-1] == paths[-1]
    sources = tuple(Endpoint(path, "digest", "master_params") for path in donors)
    wrong = dataclasses.replace(sources[2], path=donors[2].replace(PILOTS[size], run))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((*sources[:2], wrong, sources[-1]))
    for invalid in (
        _long_args(size, run, [late[0] + 1, *late[1:]]),
        _long_args(size, run, [*aligned[:3], aligned[-1] - 1]),
        _long_args(size, run[:-8] + "ffffffff", aligned),
        _long_args(size, SPLIT_PILOTS[size, 64], aligned),
        [arg.replace("2026.12.23", "2026.12.24") for arg in args],
        [arg.replace("1.48", "1.49") for arg in args],
        [arg.replace("ctx262k", "ctx65k") for arg in args],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
def test_boundary_control_never_pulls_an_unmasked_save_at_the_same_step(size, start):
    steps = [start + t for t in (8, 16, 32, 64)]
    args = parse_args(_long_args(size, CUT_PILOTS[size], steps))
    saves = tuple(Endpoint(path, f"h{i}", "master_params") for i, path in enumerate(args.source_paths))
    assert [s.path for s in saves] == [f"root/grug/{CUT_PILOTS[size]}/2026.12.23/checkpoints/step-{t}" for t in steps]
    other = dataclasses.replace(saves[0], path=saves[0].path.replace(CUT_PILOTS[size], PILOTS[size]))
    with pytest.raises(ValueError, match="one run"):
        TemporalMean((other, *saves[1:]))


@pytest.mark.parametrize("size,start", [("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
@pytest.mark.parametrize(
    "pilots,arms",
    [
        (RATE_PILOTS, ("half", "focus")),
        (EVIDENCE_PILOTS, ("current", "delayed")),
        (TEACHER_PILOTS, ("aligned", "randomized")),
        (HISTORY_PILOTS, ("far", "near")),
        (CUE_PILOTS, ("aligned", "shifted")),
        (DELTA_PILOTS, ("differential", "late")),
        (GLOBAL_PILOTS, ("fixed", "scaled")),
        (DENSITY_PILOTS, ("placebo", "return")),
        (PERIODIC_PILOTS, (2, 4)),
        (MOVE_PILOTS, ("far", "near")),
    ],
)
def test_pilot_mean_cannot_mix_arms_with_identical_step_numbers(size, start, pilots, arms):
    steps = [start + t for t in (8, 16, 32, 64)]
    control, treatment = [parse_args(_long_args(size, pilots[size, arm], steps)) for arm in arms]
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(treatment.source_paths))
    assert TemporalMean(saves).steps == steps
    switched = dataclasses.replace(saves[1], path=control.source_paths[1])
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((saves[0], switched, *saves[2:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, pilots[size, arms[1]], [start + 4, *steps[1:]]))


@pytest.mark.parametrize("size,start", [("d1536", 92431), ("d2048", 224884)])
def test_tile_mean_requires_same_registered_rotation_at_every_save(size, start):
    steps = [start + t for t in (8, 16, 32, 64)]
    run = TILE_PILOTS[size, "far"]
    args = parse_args(_long_args(size, run, steps))
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(args.source_paths))
    assert TemporalMean(saves).steps == steps
    for other in (PILOTS[size], MOVE_PILOTS[size, "far"], TILE_PILOTS[size, "near"]):
        donor = parse_args(_long_args(size, other, steps))
        switched = dataclasses.replace(saves[1], path=donor.source_paths[1])
        with pytest.raises(ValueError, match="original segments"):
            TemporalMean((saves[0], switched, *saves[2:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, [start + 4, *steps[1:]]))


@pytest.mark.parametrize(
    "size,arm,steps",
    [
        ("d768", "half4", [11689, 11702, 11729, 11761]),
        ("d1024", "cut7", [31093, 31122, 31180, 31294]),
    ],
)
def test_shorter_ordinary_control_requires_its_exact_rounded_window(size, arm, steps):
    run, _ = SHORTER_CONTROLS[size, arm]
    paths = parse_args(_long_args(size, run, steps)).source_paths
    assert paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{t}" for t in steps)
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, [steps[0] - 1, *steps[1:]]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run[:-8] + "00000000", steps))


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
@pytest.mark.parametrize("period", range(4, 11))
def test_long_cut_mean_uses_consecutive_saves_from_the_standalone_run(size, start, period):
    run = LONG_CUT_PILOTS[size] if period == 4 else ADAPTIVE_PILOTS[size, period]
    other = CUT_PERIODIC_PILOTS[size, 4] if period == 4 else LONG_CUT_PILOTS[size]
    _check_standalone(size, start, run, other, long_cut_saves(size))


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
def test_half_cut_mean_rejects_the_65k_boundary_schedule(size, start):
    _check_standalone(size, start, HALF_CUT_PILOTS[size], LONG_CUT_PILOTS[size], long_cut_saves(size))


@pytest.mark.parametrize("period", range(4, 11))
def test_terminal_cut_mean_rejects_the_256_update_run_of_the_same_period(period):
    other = HALF_CUT_PILOTS["d2048"] if period == 4 else ADAPTIVE_PILOTS["d2048", period]
    _check_standalone("d2048", 224884, TERMINAL_CUT_PILOTS[period], other, TERMINAL_CUT_SAVES)


def _check_standalone(size, start, run, other, offsets):
    saves = [start + t for t in offsets]
    for i in range(3, len(saves)):
        steps = saves[i - 3 : i + 1]
        args = parse_args(_long_args(size, run, steps))
        assert args.source_paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{t}" for t in steps)
    window = [start + u for u in (8, 16, 32, 64)]
    args = parse_args(_long_args(size, run, window))
    sources = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(args.source_paths))
    assert TemporalMean(sources).steps == window
    old = dataclasses.replace(sources[0], path=sources[0].path.replace(run, other))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((old, *sources[1:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, [saves[-5], *saves[-3:]]))


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
def test_first_cut_mean_rejects_other_period_four_trajectory(size, start):
    steps = [start + t for t in (8, 16, 32, 64)]
    run = CUT_PERIODIC_PILOTS[size, 4]
    args = parse_args(_long_args(size, run, steps))
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(args.source_paths))
    assert TemporalMean(saves).steps == steps
    other = dataclasses.replace(saves[0], path=saves[0].path.replace(run, PERIODIC_PILOTS[size, 4]))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((other, *saves[1:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, [start + 4, *steps[1:]]))


@pytest.mark.parametrize("run", INTERLEAVE_REPEATS.values())
def test_interleave_repeat_mean_rejects_cross_seed_and_cross_arm_saves(run):
    steps = [31096, 31128, 31192, 31318]
    args = parse_args(_long_args("d1024", run, steps))
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(args.source_paths))
    assert TemporalMean(saves).steps == steps
    for other in INTERLEAVE_REPEATS.values():
        if other != run:
            switched = dataclasses.replace(saves[0], path=saves[0].path.replace(run, other))
            with pytest.raises(ValueError, match="original segments"):
                TemporalMean((switched, *saves[1:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args("d1024", run, [31080, *steps[1:]]))


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
@pytest.mark.parametrize("arm", ["full", "cut"])
def test_repeat_mean_keeps_all_four_saves_on_one_data_seed(size, start, arm):
    steps = [start + t for t in (8, 16, 32, 64)]
    runs = [repeat_pilot(size, seed, arm) for seed in REPEAT_SEEDS]
    first, second = [parse_args(_long_args(size, pilot, steps)).source_paths for pilot in runs]
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(first))
    assert TemporalMean(saves).steps == steps
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((saves[0], dataclasses.replace(saves[1], path=second[1]), *saves[2:]))
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, runs[0], [start + 4, *steps[1:]]))


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
@pytest.mark.parametrize("arm", [None, "far", "near"])
def test_four_save_mean_rejects_direct_saves_at_identical_steps(size, start, arm):
    steps = [start + t for t in (8, 16, 32, 64)]
    run = POOL_PILOTS[size] if arm is None else MOVE_PILOTS[size, arm]
    args = parse_args(_long_args(size, run, steps))
    assert args.source_paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{step}" for step in steps)
    saves = tuple(Endpoint(path, str(i), "master_params") for i, path in enumerate(args.source_paths))
    control = repeat_pilot(size, 262145, "full") if size == "d1024" and arm else PILOTS[size]
    direct = dataclasses.replace(saves[0], path=saves[0].path.replace(run, control))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((direct, *saves[1:]))
    for invalid in (
        _long_args(size, run, [start + 1, *steps[1:]]),
        _long_args(size, run.replace("pool262144", "pool131072").replace("move-", "density-"), steps),
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


@pytest.mark.parametrize("size,start", [("d768", 11676), ("d1024", 31064), ("d1536", 92431), ("d2048", 224884)])
def test_direct_262k_uses_the_real_parent_and_keeps_all_saves_in_the_direct_segment(size, start):
    steps = [start + t for t in (8, 16, 32, 64)]
    run = PILOTS[size]
    args = _long_args(size, run, steps)
    native = parse_args([*args, "--conditions", "4k", "64k", "full"])
    assert native.source_paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{t}" for t in steps)
    policy = "--history-guard 0 --similarity-scale 16 --token-losses".split()
    counts = parse_args([*args, *policy])
    assert counts.source_paths == native.source_paths
    assert counts.conditions == ["4k", "16k", "32k", "64k", "128k", "full"]
    assert counts.counts.guard == 0 and counts.counts.temperature == 16
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, [start, *steps[1:]]))


@pytest.mark.parametrize(
    "steps,runs",
    [
        ((224900, 224916, 224948, 225012), (DEFAULT, DEFAULT, CONTINUATION, CONTINUATION)),
        ((225140, 225396, 225908, 226717), (STAGED_END,) * 4),
        ((224900, 224916, 225012, 225140), (DEFAULT, DEFAULT, CONTINUATION, STAGED_END)),
    ],
)
def test_staged_262k_uses_the_original_owner_of_each_save_and_pins_it_in_scores(steps, runs):
    args = parse_args(_long_args("d2048", runs[-1], steps))
    saves = tuple(Endpoint(path, f"h{i}", "master_params") for i, path in enumerate(args.source_paths))
    metadata = TemporalMean(saves).metadata()
    assert [source["path"] for source in metadata["temporal_sources"]] == [
        f"root/grug/{run}/2026.12.23/checkpoints/step-{step}" for run, step in zip(runs, steps, strict=True)
    ]
    # A matching absolute step cannot certify membership in the same training branch.
    other = dataclasses.replace(saves[0], path=saves[0].path.replace(runs[0], PILOTS["d2048"]))
    with pytest.raises(ValueError, match="one run"):
        TemporalMean((other, *saves[1:]))


def test_staged_262k_rejects_unknown_branches_wrong_terminal_segments_and_inference_settings():
    steps = (224900, 224916, 224948, 225012)
    args = _long_args("d2048", CONTINUATION, steps)
    for invalid in (
        _long_args("d2048", QUARTER, steps),
        _long_args("d2048", STAGED_END, steps),
        _long_args("d2048", DEFAULT, steps),
        [s.replace("2026.12.23", "2026.12.22") for s in args],
        [s.replace("1.48", "1.66") for s in args],
        [*args, "--depth-ramp", "0.1"],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


@pytest.mark.parametrize(
    "steps,direct,staged",
    [
        ((224916, 224948, 225012, 225140), (PILOTS["d2048"],) * 3, (DEFAULT, CONTINUATION, CONTINUATION)),
        ((224948, 225012, 225140, 225396), (PILOTS["d2048"],) * 2, (CONTINUATION,) * 2),
        ((225012, 225140, 225396, 225908), (PILOTS["d2048"],), (CONTINUATION,)),
    ],
)
def test_rolling_d2048_means_resolve_prefix_and_suffix_owners_and_reject_branch_swaps(steps, direct, staged):
    averages = []
    for end, prefix in ((DIRECT_END, direct), (STAGED_END, staged)):
        paths = parse_args(_long_args("d2048", end, steps)).source_paths
        owners = prefix + (end,) * (4 - len(prefix))
        assert paths == tuple(
            f"root/grug/{run}/2026.12.23/checkpoints/step-{step}" for run, step in zip(owners, steps, strict=True)
        )
        averages.append(TemporalMean(tuple(Endpoint(p, f"m{i}", "master_params") for i, p in enumerate(paths))))
        with pytest.raises(SystemExit):
            parse_args(_long_args("d2048", end, [steps[0] + 1, *steps[1:]]))
    first, second = averages
    assert first.metadata()["checkpoint"] != second.metadata()["checkpoint"]
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((first.sources[0], *second.sources[1:]))


def test_direct_1833_uses_the_verified_direct_parent_and_child_at_the_128_boundary():
    pilot = PILOTS["d2048"]
    steps = (224948, 225012, 225140, 226717)
    paths = parse_args(_long_args("d2048", DIRECT_END, steps)).source_paths
    assert paths == tuple(
        f"root/grug/{run}/2026.12.23/checkpoints/step-{step}"
        for run, step in zip((pilot, pilot, DIRECT_END, DIRECT_END), steps, strict=True)
    )
    saves = tuple(Endpoint(path, f"h{i}", "master_params") for i, path in enumerate(paths))
    wrong = dataclasses.replace(saves[1], path=paths[1].replace(pilot, CONTINUATION))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((saves[0], wrong, *saves[2:]))

    late = (225140, 225396, 225908, 226717)
    final = parse_args(_long_args("d2048", DIRECT_END, late))
    assert final.source_paths == tuple(f"root/grug/{DIRECT_END}/2026.12.23/checkpoints/step-{s}" for s in late)
    for invalid in (
        _long_args("d2048", pilot, late),
        _long_args("d2048", DIRECT_END, (225013, *late[1:])),
        _long_args("d2048", DIRECT_END.replace("04f6569a", "00000000"), late),
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


def test_mixed_version_and_expert_permutation_are_rejected():
    saves = tuple(Endpoint(f"run/v1/checkpoints/step-{s}", f"h{s}", "master_params") for s in range(1, 5))
    for replacement, message in (
        (dataclasses.replace(saves[1], path="run/v2/checkpoints/step-2"), "one run"),
        (dataclasses.replace(saves[1], placement="permuted"), "expert orders"),
        (saves[2], "increase strictly"),
    ):
        with pytest.raises(ValueError, match=message):
            TemporalMean((saves[0], replacement, *saves[2:]))


def test_analysis_keeps_uid_and_rejects_changed_donor_or_inference_policy(tmp_path):
    saves = tuple(Endpoint(f"run/v1/checkpoints/step-{s}", f"h{s}", "master_params") for s in range(1, 5))
    mean = TemporalMean(saves)
    changed = TemporalMean((saves[0], dataclasses.replace(saves[1], metadata_digest="new"), *saves[2:]))
    row = dict(
        source="book",
        uid="doc",
        bits=2.5,
        n_bytes=2,
        n_tokens=1,
        dataset_hash="dataset",
        target_hash="target",
        prompt_hash="prompt",
        distance=None,
        needles=None,
        greedy_exact=None,
        stage="ctx65k",
        size="d2048",
        qk=1.48,
    )
    path = tmp_path / "scores.jsonl"
    short = dict(**row, **mean.metadata(), condition="4k")
    full = dict(**row, **mean.metadata(), condition="full")
    path.write_text(json.dumps(short) + "\n" + json.dumps(full) + "\n")
    assert set(read_scores(path)) == {("book", "doc", "4k"), ("book", "doc", "full")}
    for other in ({**full, **changed.metadata()}, dict(full, qk=1.66)):
        path.write_text(json.dumps(short) + "\n" + json.dumps(other) + "\n")
        with pytest.raises(ValueError, match="Mixed checkpoint"):
            read_scores(path)


@pytest.mark.parametrize("stage", ["ctx65k", "ctx262k"])
def test_count_policy_validates_all_temporal_donors(tmp_path, stage):
    panel = conditional_panel(tmp_path, "book", "code", stage=stage)
    path = panel[-1]
    paths = [f"run/v1/checkpoints/step-{s}" for s in range(1, 5)]
    if stage == "ctx262k":
        paths = parse_args(_long_args("d2048", CONTINUATION, (224900, 224916, 224948, 225012))).source_paths
    saves = tuple(Endpoint(p, f"h{i}", "master_params") for i, p in enumerate(paths))
    metadata = TemporalMean(saves).metadata()
    rows = [dict(r, **metadata) for r in map(json.loads, path.read_text().splitlines())]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    results = compare([panel], 0.125, stage=stage)
    assert any(r.source == "book_code" and r.candidate == "joint_both" for r in results)
    path.write_text(path.read_text().replace(paths[1], paths[0], 1))
    with pytest.raises(ValueError, match="Inconsistent temporal_mean"):
        compare([panel], 0.125, stage=stage)


@pytest.mark.parametrize(
    "size,arm,steps",
    [
        ("d768", "odds8", (11677, 11678, 11680, 11683)),
        ("d1024", "ordinary", (31066, 31068, 31073, 31082)),
        ("d1536", "odds32", (92438, 92444, 92457, 92484)),
        ("d2048", "global20", (224900, 224916, 224948, 225012)),
    ],
)
def test_equal_progress_mean_preserves_training_branch(size, arm, steps):
    run = PROGRESS_PILOTS[size, arm]
    args = parse_args(_long_args(size, run, steps))
    assert args.source_paths == tuple(f"root/grug/{run}/2026.12.23/checkpoints/step-{s}" for s in steps)
    with pytest.raises(SystemExit):
        parse_args(_long_args(size, run, (steps[0] - 1, *steps[1:])))
