# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from collections import Counter
from pathlib import Path

import jax
import numpy as np
import pytest
from levanter.checkpoint import discover_checkpoint_candidates
from levanter.data.text.formats import TextLmDatasetFormat, preprocessor_for_format
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats
from levanter.grug.sharding import compact_grug_mesh_shape
from levanter.store.cache import write_levanter_cache
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import materialized_config

from experiments.grug.checkpointing import restore_grug_state_from_checkpoint
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling
from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import train
from .native import inference_attention, stage_model_and_checkpoint


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Two local cells, one with too few long documents to survive simulated epoch slicing."""
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    stage_gpt2_tokenizer(Path(__file__).parents[2] / "lib/levanter/tests", tokenizer)
    metadata = preprocessor_for_format(
        TextLmDatasetFormat(), load_tokenizer(str(tokenizer)), enforce_bos=True, enforce_eos=True
    ).metadata
    rows = {}
    for cluster, long_docs in [(0, 8), (1, 1)]:
        short = np.full(65_536, 10 if cluster == 0 else 30, dtype=np.int32)
        long = np.full(131_072, 20 if cluster == 0 else 30, dtype=np.int32)
        docs = [{"input_ids": short}] * 16 + [{"input_ids": long}] * long_docs
        cache = tmp_path / f"cluster={cluster}/quality=3"
        write_levanter_cache(docs, str(cache), metadata=metadata)
        long_tokens = long_docs * long.size
        total = long_tokens + 16 * short.size
        rows[cluster] = DocumentLengthStats(
            num_documents=len(docs),
            total_tokens=total,
            tokens_above={65_536: long_tokens},
            chunk_total_tokens=[total],
            chunk_tokens_above={65_536: [long_tokens]},
        )
    stats = BucketLengthStats(
        chunk_rows=65_536,
        buckets={f"c{i:02d}q{j}": rows[int(i == 1)] for i in range(40) for j in range(5)},
    )
    (tmp_path / "length-stats").mkdir()
    (tmp_path / "length-stats/length_stats.json").write_text(stats.model_dump_json())
    monkeypatch.setattr(train, "SAMPLE", dataclasses.replace(train.SAMPLE, adopt_source=str(tmp_path)))
    return str(tokenizer)


def test_skew_redistributes_within_cell_and_keeps_tiny_cell_readable(sample, tmp_path):
    observed = []
    for multiplier in [1, 4]:
        step = train.pilot(
            "d512", phase="16k", updates=8, mix=train.LongMix(multiplier), version="dev", wandb_mode="offline"
        )
        config = materialized_config(step, str(tmp_path))
        weights = {"c00q3": 0.5, "c01q3": 0.5}
        data = dataclasses.replace(
            config.data,
            tokenizer=sample,
            components={cell: config.data.components[cell] for cell in weights},
            train_weights=[(0, weights)],
            mixture_block_size=20,
        )
        schedule = config.trainer.trainer.batch_schedule
        mixture = build_train_dataset(
            data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(0)
        )
        start = schedule.global_data_offset_by_step(config.stop_step - 8)
        examples = mixture.as_sync_dataset().get_batch(list(range(start, start + 20)))
        observed.append(Counter(int(ex.tokens[0]) for ex in examples))
    assert observed == [{10: 5, 20: 5, 30: 10}, {10: 2, 20: 8, 30: 10}]


@pytest.mark.parametrize("phase", ["16k", "65k"])
def test_checkpoint_slices_follow_phase_handoff(phase, tmp_path, sample):
    step = train.pilot(
        "d512", phase=phase, updates=10, at_update=(7, 3), mix=train.LongMix(4), version="dev", wandb_mode="offline"
    )
    config = materialized_config(step, str(tmp_path))
    trainer = config.trainer.trainer
    source = trainer.load_checkpoint_path[-1]
    start = int(source.rsplit("step-", 1)[1])
    checkpointer = trainer.checkpointer.create(trainer.id)
    tree = {"x": jax.numpy.zeros(2)}
    for current in range(start + 1, config.stop_step + 1):
        checkpointer.on_step(tree=tree, step=current)
    checkpointer.save_final_checkpoint(tree=tree, step=config.stop_step)
    checkpoints = discover_checkpoint_candidates(str(Path(step.path(str(tmp_path))) / "checkpoints"))
    assert sorted(c.step - start for c in checkpoints) == [3, 7, 10]


@pytest.mark.parametrize(("phase", "qk", "floor"), [("16k", 1.30, 4_608), ("65k", 1.48, 16_384)])
def test_growing_attention_matches_evaluator_and_resumes_its_own_arm(phase, qk, floor, tmp_path, sample, monkeypatch):
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path / "published"))
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))

    def config_for(attention):
        step = train.pilot(
            "d512",
            phase=phase,
            updates=8,
            mix=train.LongMix(4),
            attention=attention,
            data_seed=17,
            version="dev",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control = config_for(train.Attention.STANDARD)
    growing = config_for(train.Attention.GROWING)
    assert growing.model == inference_attention(control.model, qk_mult=qk, log_scale=LogScaling(floor, 0.2, 1.0))
    assert growing.optimizer == control.optimizer
    assert growing.data == control.data
    assert growing.trainer.data_seed == control.trainer.data_seed
    assert growing.trainer.trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]

    # A newer control checkpoint must never supersede an interrupted growing run.
    start = growing.data.mixture_start_step
    for config, offset in [(growing, 3), (control, 8)]:
        trainer = config.trainer.trainer
        checkpointer = trainer.checkpointer.create(trainer.id)
        tree = {"step": jax.numpy.asarray(start + offset)}
        checkpointer.save_final_checkpoint(tree=tree, step=start + offset)
    retry = config_for(train.Attention.GROWING).trainer.trainer
    restored = restore_grug_state_from_checkpoint(
        {"step": jax.numpy.asarray(0)},
        checkpoint_search_paths=retry.load_checkpoint_path,
        load_checkpoint_setting=retry.load_checkpoint,
        mesh=None,
        allow_partial=False,
    )
    assert int(restored["step"]) == start + 3


@pytest.mark.parametrize(("gpu", "nodes", "devices"), [(train.Accelerator.H100, 8, 8), (train.Accelerator.GB200, 16, 4)])
def test_d2048_short_pilot_keeps_published_mesh_and_full_decay(gpu, nodes, devices, tmp_path, sample):
    step = train.pilot(
        "d2048", phase="16k", updates=128, mix=train.LongMix(16), accelerator=gpu, version="dev", wandb_mode="offline"
    )
    config = materialized_config(step, str(tmp_path))
    grug = config.trainer
    trainer = grug.trainer
    _, checkpoint = stage_model_and_checkpoint("d2048", "ctx4k")
    model, _ = stage_model_and_checkpoint("d2048", "ctx16k")
    assert trainer.load_checkpoint_path[-1] == checkpoint
    assert config.model == model
    assert config.data.mixture_start_step == trainer.num_train_steps == 220_788
    assert config.stop_step == 220_916
    assert config.data.experiment_budget == 926_051_991_552
    assert config.data.target_budget == 976_562_500_000
    # A prefix must retain the original decay through the end of 65K, even for the last pilot update.
    rate = config.optimizer.lr_scheduler(trainer.num_train_steps)
    assert float(rate(config.stop_step)) / config.optimizer.learning_rate == pytest.approx(0.0499318, abs=1e-7)
    assert float(rate(295_863)) / config.optimizer.learning_rate == pytest.approx(0.01)

    resources = config.resources
    assert resources.device.variant == gpu.value
    assert resources.replicas == nodes
    assert resources.device.count == config.processes_per_task == devices
    mesh = compact_grug_mesh_shape(
        process_count=resources.replicas * config.processes_per_task,
        local_device_count=1,
        expert_axis_size=grug.expert_axis_size,
        replica_axis_size=grug.replica_axis_size,
        context_axis_size=grug.context_axis_size,
        model_axis_size=1,
    )
    assert mesh == (8, 1, 8, 1, 1)
    assert trainer.train_batch_size * config.model.max_seq_len == 4_194_304


@pytest.mark.parametrize(("size", "nodes", "shards"), [("d1536", 4, 1), ("d1536", 8, 2), ("d2048", 8, 2)])
def test_alternate_mesh_has_eight_sequences_per_shard_at_the_same_budget(size, nodes, shards, tmp_path, sample):
    def build(mesh):
        step = train.pilot(
            size, phase="16k", updates=8, mix=train.LongMix(16), mesh=mesh, version="dev", wandb_mode="offline"
        )
        return materialized_config(step, str(tmp_path))

    original = build(None)
    alternate = build(train.Layout(nodes, shards))
    assert alternate.optimizer == original.optimizer
    assert alternate.data == original.data
    assert alternate.model == original.model
    assert alternate.stop_step == original.stop_step
    grug = alternate.trainer
    assert grug.trainer.load_checkpoint_path[-1] == original.trainer.trainer.load_checkpoint_path[-1]
    assert grug.trainer.checkpointer.base_path != original.trainer.trainer.checkpointer.base_path
    assert grug.trainer.train_batch_size * alternate.model.max_seq_len == 4_194_304
    assert grug.trainer.train_batch_size // (grug.replica_axis_size * grug.expert_axis_size) == 8
    assert grug.expert_axis_size * grug.context_axis_size == alternate.processes_per_task
