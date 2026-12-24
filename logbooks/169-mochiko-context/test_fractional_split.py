# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import shlex
from fractions import Fraction

import pytest
from click.testing import CliRunner
from marin.execution.lazy import StepContext

from . import train
from .direct_262 import BUDGETS
from .fractional_split import mean_command, training_commands
from .interpolate import Endpoint
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS
from .opportunity_262 import _flops_per_update
from .split_plan import FRACTIONAL_MATCHED, FRACTIONAL_SPLIT, SPLIT_PILOTS
from .temporal_mean import TemporalMean, parse_args


@pytest.mark.parametrize("size", DIRECT_65K)
def test_training_commands_and_four_save_means_agree_with_exact_flop_fractions(size):
    total = 2 * round(Fraction(128 * BUDGETS[size], 2 * 754))
    ratio = Fraction(_flops_per_update(size, train.LCE_262K), _flops_per_update(size, train.LCE_65K))
    direct, start = DIRECT_65K[size]
    saves = tuple(start + round(total * ratio / k) for k in (8, 4, 2, 1))
    last = saves[-2] + total // 2
    matched, split = FRACTIONAL_MATCHED[size], FRACTIONAL_SPLIT[size]
    if size == "d1536":
        assert (matched, split) == (MATCHED_PILOTS[size], SPLIT_PILOTS[size, 128])

    def path(run, step):
        return f"{train.PUBLISHED_PREFIX}/grug/{run}/2026.12.23/checkpoints/step-{step}"

    first, second = training_commands(size)
    for command, parent, pilot in (
        (first, path(direct.removeprefix("grug/"), start), matched),
        (second, path(matched, saves[-2]), split),
    ):
        result = CliRunner().invoke(train.main, shlex.split(command)[5:], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert f"Start at {parent}\n" in result.output
        assert f"grug/{pilot}@2026.12.23" in result.output
    for switched, run, end in ((False, matched, saves[-1]), (True, split, last)):
        args = parse_args(shlex.split(mean_command(size, split=switched))[5:])
        paths = (*(path(matched, n) for n in saves[:-1]), path(run, end))
        assert args.source_paths == paths
        mean = TemporalMean(tuple(Endpoint(p, str(i), "master_params") for i, p in enumerate(paths)))
        assert mean.steps == [*saves[:-1], end]


@pytest.mark.parametrize(
    ("size", "updates", "restore"), [("d768", 8, 11697), ("d1024", 22, 31122), ("d2048", 156, 225256)]
)
def test_delayed_restore_preserves_optimizer_and_restarts_the_direct_262k_stream(size, updates, restore):
    def config(**parent):
        step = train.pilot(
            size,
            phase="262k",
            attention=train.Attention.INHERIT,
            mix=train.LongMix(16.0),
            accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
            updates=updates,
            version="2026.12.23",
            wandb_mode="offline",
            **parent,
        )
        assert step.deps[0].read_only
        return step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))

    direct = config(from_direct_65k=True)
    split = config(from_fractional_65k=True)
    trainer = split.trainer.trainer
    assert trainer.id == FRACTIONAL_SPLIT[size]
    assert trainer.load_checkpoint_path[-1] == f"grug/{FRACTIONAL_MATCHED[size]}@2026.12.23/checkpoints/step-{restore}"
    assert split.stop_step == restore + updates and not trainer.checkpointer.keep
    assert split.model == direct.model and split.optimizer == direct.optimizer
    assert split.trainer.data_seed == direct.trainer.data_seed == 262_144
    assert split.data == dataclasses.replace(direct.data, mixture_start_step=restore)


def test_eight_update_switch_binds_to_new_control_even_at_identical_absolute_step():
    # The old matched pilot also saved step 11697. Its earlier saves differ.
    first = FRACTIONAL_MATCHED["d768"]
    args = parse_args(shlex.split(mean_command("d768", split=True))[5:])
    sources = tuple(Endpoint(p, str(i), "master_params") for i, p in enumerate(args.source_paths))
    wrong = dataclasses.replace(sources[2], path=sources[2].path.replace(first, MATCHED_PILOTS["d768"]))
    with pytest.raises(ValueError, match="original segments"):
        TemporalMean((*sources[:2], wrong, sources[3]))
    for split in (False, True):
        flags = shlex.split(mean_command("d768", split=split))[5:]
        flags[-4] = "11682"
        with pytest.raises(SystemExit):
            parse_args(flags)
    switch = shlex.split(training_commands("d768")[1])[5:]
    for other in ("--from-matched-65k 8", "--from-direct-65k", "--lr-multiplier .5", "--at-update 4"):
        with pytest.raises(ValueError, match="fractional-65k"):
            CliRunner().invoke(train.main, switch + other.split(), catch_exceptions=False)
