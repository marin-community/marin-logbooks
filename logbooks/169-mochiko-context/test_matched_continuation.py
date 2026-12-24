# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from click.testing import CliRunner
from haliax import Axis
from levanter.checkpoint import save_checkpoint
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent
from marin.execution.lazy import materialized_config

from experiments.grug.checkpointing import restore_grug_state_from_checkpoint
from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import train
from .matched_continuation import MATCHED_PILOTS, offsets
from .temporal_mean import parse_args


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path))
    # Supply metadata for the Harrier cells without opening any store.
    lengths = {cell: (10**10, 10**10) for cell in train._COOLDOWN_WEIGHTS}
    monkeypatch.setattr(train, "read_length_tokens", lambda _: lengths)
    return tmp_path


def _recipe(size):
    return dict(
        phase="65k",
        direct_from_4k=True,
        attention=train.Attention.GROWING,
        mix=train.LongMix(16.0),
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
        mesh=train.Layout(4, 4) if size == "d1536" else None,
        wandb_mode="offline",
        version="2026.12.23",
    )


def _original(size):
    saves = (8, 32, 64, 128, 256, 384, 512)
    endpoints = ()
    updates = 768
    if size == "d1536":
        saves += (1024, 1280, 1536, 1664, 1792, 2048, 2304)
        endpoints = (768,)
        updates = 2560
    elif size == "d2048":
        saves += (768, 1024, 1466, 1536, 1594, 1850, 2176, 2304, 2362, 2560, 3072, 3386, 3584)
        endpoints = (2048,)
        updates = 4096
    return train.pilot(size, updates=updates, at_update=saves, continue_after=endpoints, **_recipe(size))


def _matched(size, saves, **overrides):
    recipe = _recipe(size) | overrides
    return train.pilot(size, updates=saves[-1], at_update=saves[:-1], resume_control=True, **recipe)


@pytest.mark.parametrize(
    ("size", "start", "relative"),
    [
        ("d768", 11_420, (21, 42, 83, 166)),
        ("d1024", 30_552, (21, 42, 85, 170)),
        ("d1536", 90_767, (20, 41, 82, 164, 327)),
        ("d2048", 220_788, (19, 38, 76, 153, 305)),
    ],
)
def test_flop_matched_windows_keep_original_schedule_and_use_relative_saves(archive, size, start, relative):
    parent_name, restore = train.DIRECT_65K[size]
    original = _original(size)
    step = _matched(size, offsets(size))
    assert original.name == parent_name == step.deps[0].name and step.deps[0].read_only
    assert step.name == f"grug/{MATCHED_PILOTS[size]}" and step.name != original.name
    base, control = (materialized_config(p, str(archive)) for p in (original, step))
    trainer = control.trainer.trainer
    expected = f"{base.trainer.trainer.checkpointer.base_path}/step-{restore}"
    assert trainer.load_checkpoint_path[-1] == expected
    assert control.optimizer == base.optimizer and control.model == base.model
    assert control.trainer.data_seed == base.trainer.data_seed == 65_536
    assert control.data == base.data and control.data.mixture_start_step == trainer.num_train_steps == start
    assert trainer.batch_schedule.segments == base.trainer.trainer.batch_schedule.segments
    # Same invariant as the training verifier, including the permanent final checkpoint.
    saves = [restore + n for n in relative]
    assert trainer.checkpointer.keep == [{"every": n, "until": n} for n in saves[:-1]]
    assert control.stop_step == saves[-1]
    for i in range(len(saves) - 3):
        window = saves[i : i + 4]
        directory = trainer.checkpointer.base_path
        parsed = parse_args(
            [
                *f"--size {size} --stage ctx65k --corpus input --out output --checkpoint".split(),
                f"{directory}/step-{window[-1]}",
                *"--qk 1.48 --log-scale 16384 .2 1 --steps".split(),
                *map(str, window),
            ]
        )
        assert parsed.source_paths == tuple(f"{directory}/step-{n}" for n in window)


def _rows(config, step):
    length = config.model.max_seq_len
    documents = ListAsyncDataset([{"input_ids": np.full(length, i, np.int32)} for i in range(1, 12)])
    rows = CausalLmDataset(documents, Axis("position", length), eos_id=0)
    data = dataclasses.replace(
        config.data,
        tokenizer="passthrough",
        vocab_size=64,
        components={"docs": DirectDatasetComponent(datasets={"train": rows})},
        train_weights=[(0, {"docs": 1.0})],
        mixture_block_size=64,
        shuffle=True,
        target_budget=None,
        experiment_budget=None,
    )
    schedule = config.trainer.trainer.batch_schedule
    mixture = build_train_dataset(
        data, max_seq_len=length, batch_schedule=schedule, key=jax.random.PRNGKey(config.trainer.data_seed)
    )
    offset = schedule.global_data_offset_by_step(step)
    return [int(row.tokens[0]) for row in mixture.as_sync_dataset().get_batch(range(offset, offset + 4))]


def test_exact_restore_and_retry_preserve_optimizer_and_uninterrupted_row_offsets(archive):
    original = materialized_config(_original("d768"), str(archive))
    control = materialized_config(_matched("d768", offsets("d768")), str(archive))
    trainer = control.trainer.trainer
    fork = 11_676

    def state(step):
        return dict(step=jnp.array(step), opt_state={"count": jnp.array(step), "moment": jnp.array(step * 0.25)})

    def resume():
        return restore_grug_state_from_checkpoint(
            state(0),
            checkpoint_search_paths=trainer.checkpoint_search_paths(trainer.id),
            load_checkpoint_setting=trainer.load_checkpoint,
            mesh=None,
            allow_partial=trainer.allow_partial_checkpoint,
        )

    # A later save exists in the same parent. It must never become the restore.
    directory = original.trainer.trainer.checkpointer.base_path
    save_checkpoint(state(original.stop_step), original.stop_step, f"{directory}/step-{original.stop_step}")
    save_checkpoint(state(fork), fork, f"{directory}/step-{fork}")
    for step in (fork, fork + 21):
        if step > fork:
            save_checkpoint(state(step), step, f"{trainer.checkpointer.temporary_base_path}/step-{step}")
        restored = resume()
        assert restored["opt_state"] == state(step)["opt_state"]
        current = _rows(control, int(restored["step"]))
        assert current == _rows(original, step)
        assert current != _rows(original, original.data.mixture_start_step)


def test_cli_rejects_mixed_trajectories_and_identifies_different_save_plans():
    flags = (
        "--size d1536 --mesh 4 4 --version 2026.12.23 --wandb-mode offline --phase 65k "
        "--direct-from-4k --long-weight 16 --attention growing --resume-control "
        "--at-update 20 --at-update 41 --at-update 82 --at-update 164 --updates 327"
    ).split()
    cli = CliRunner()
    result = cli.invoke(train.main, flags, catch_exceptions=False)
    assert result.exit_code == 0 and f"{MATCHED_PILOTS['d1536']}@2026.12.23" in result.output
    alternate = _matched("d1536", (20, 41, 82, 165, 327))
    assert alternate.name != f"grug/{MATCHED_PILOTS['d1536']}"
    for other in ("--data-seed 262144", "--continue-after 20", "--lr-multiplier 2", "--mesh 4 1"):
        with pytest.raises(ValueError, match="--resume-control"):
            cli.invoke(train.main, [*flags, *other.split()], catch_exceptions=False)
