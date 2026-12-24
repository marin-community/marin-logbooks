# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from click.testing import CliRunner
from haliax import Axis
from levanter.checkpoint import discover_checkpoint_candidates, save_checkpoint
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent
from levanter.data.text.formats import TextLmDatasetFormat, preprocessor_for_format
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats
from levanter.grug.sharding import compact_grug_mesh, compact_grug_mesh_shape
from levanter.store.cache import write_levanter_cache
from levanter.testing.devices import use_cpu_devices
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.execution.fingerprint import canonical_json
from marin.execution.lazy import StepContext, materialized_config

from experiments.grug.checkpointing import restore_grug_state_from_checkpoint
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling
from experiments.grug.moe_hero_ep.mochiko import mochiko_stages
from experiments.grug.moe_hero_ep.model import Transformer, log_scaling_factor
from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig
from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import direct_262, horizon, long_transfer, matched_exposure, normalized_transfer, train
from .analysis import attention_settings
from .cooldown import Cooldown
from .cue_training import CUE_AUDIT, CUE_PILOTS
from .displacement import NearWindow
from .displacement_audit import control_pilot
from .distant import audit_prefix_mixture
from .history_view import HISTORY_PILOTS, HISTORY_SMOKES
from .long_pool import LongPoolDataConfig
from .matched_continuation import MATCHED_PILOTS, offsets
from .measure import parse_measure_args
from .native import inference_attention, query_gate_metadata, stage_model_and_checkpoint
from .opportunity_262 import _flops_per_update
from .repeat_pilots import ORIGINAL_SEED, REPEAT_SEEDS, repeat_pilot
from .split_plan import REVERSE_PILOTS, SPLIT_PILOTS, reverse_offsets, reverse_steps
from .tail import LossMass, audit_mixture, mixture_rows
from .temporal_mean import DENSITY_PILOTS, EVIDENCE_PILOTS, GLOBAL_PILOTS, MOVE_PILOTS, TEACHER_PILOTS, TILE_PILOTS
from .testing_native import small_model


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Two local cells, one with too few long documents to survive simulated epoch slicing."""
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    stage_gpt2_tokenizer(Path(__file__).parents[2] / "lib/levanter/tests", tokenizer)
    tokenizer_instance = load_tokenizer(str(tokenizer))
    metadata = preprocessor_for_format(
        TextLmDatasetFormat(), tokenizer_instance, enforce_bos=True, enforce_eos=True
    ).metadata
    eos = tokenizer_instance.eos_token_id
    assert isinstance(eos, int)
    rows = {}
    for cluster, long_docs in [(0, 8), (1, 1)]:
        short = np.full(65_536, 10 if cluster == 0 else 30, dtype=np.int32)
        short[8192] = eos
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


def _sample_tokens(config, tokenizer, step, key):
    weights = {"c00q3": 0.5, "c01q3": 0.5}
    data = dataclasses.replace(
        config.data,
        tokenizer=tokenizer,
        components={cell: config.data.components[cell] for cell in weights},
        train_weights=[(0, weights)],
        mixture_block_size=20,
    )
    schedule = config.trainer.trainer.batch_schedule
    mixture = build_train_dataset(data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=key)
    offset = schedule.global_data_offset_by_step(step)
    examples = mixture.as_sync_dataset().get_batch(list(range(offset, offset + 20)))
    return [int(ex.tokens[0]) for ex in examples]


def _initial_rows(config, tokenizer, *, step=None):
    # The tiny local cells have fewer rows than the production simulated-epoch divisor.
    data = dataclasses.replace(config.data, target_budget=None, experiment_budget=None)
    key = jax.random.PRNGKey(config.trainer.data_seed)
    start = data.mixture_start_step if step is None else step
    return _sample_tokens(dataclasses.replace(config, data=data), tokenizer, start, key)


@pytest.mark.parametrize(("size", "phase"), [("d512", "16k"), ("d1536", "262k")])
def test_skew_redistributes_within_cell_and_keeps_tiny_cell_readable(size, phase, sample, tmp_path):
    observed = []
    for multiplier in [1, 4]:
        step = train.pilot(
            size, phase=phase, updates=8, mix=train.LongMix(multiplier), version="dev", wandb_mode="offline"
        )
        config = materialized_config(step, str(tmp_path))
        observed.append(Counter(_sample_tokens(config, sample, config.stop_step - 8, jax.random.PRNGKey(0))))
    assert observed == [{10: 5, 20: 5, 30: 10}, {10: 2, 20: 8, 30: 10}]


def test_replay_pilot_keeps_sampling_and_continues_its_own_artifact(sample, tmp_path):
    def build(fraction, *, after=(), distant_factor=1.0):
        step = train.pilot(
            "d512",
            phase="16k",
            updates=512 if after else 256,
            at_update=(8, 32, 128),
            continue_after=after,
            mix=train.LongMix(16.0),
            replay_fraction=fraction,
            distant_factor=distant_factor,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control = build(0.0)
    replay = build(0.02)
    longer = build(0.02, after=(256,))
    assert "cg169-d512-16k-x16-256-f49dfb37/" in control.trainer.trainer.checkpointer.base_path
    trainer = replay.trainer.trainer
    assert trainer.checkpointer.base_path != control.trainer.trainer.checkpointer.base_path
    assert trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
    assert longer.trainer.trainer.load_checkpoint_path[-1] == f"{trainer.checkpointer.base_path}/step-4186"
    assert replay.data == longer.data
    assert replay.data.components == control.data.components
    assert replay.data.train_weights == control.data.train_weights
    assert control.optimizer == replay.optimizer == longer.optimizer
    with pytest.raises(ValueError, match="mutually exclusive"):
        build(0.02, distant_factor=4)


@pytest.mark.usefixtures("sample")
def test_relabel_cli_and_continuation_keep_three_distinct_direct_artifacts(tmp_path):
    recipe = dict(
        phase="65k",
        direct_from_4k=True,
        mix=train.LongMix(4.0),
        attention=train.Attention.GROWING,
        at_update=(8, 32, 64),
        version="2026.12.23",
        wandb_mode="offline",
    )
    flags = (
        "--size d768 --version 2026.12.23 --phase 65k --direct-from-4k --attention growing "
        "--long-weight 4 --updates 128 --at-update 8 --at-update 32 --at-update 64 --wandb-mode offline"
    ).split()
    runner = CliRunner()
    configs = []
    for mode in (None, train.Relabel.WEIGHT, train.Relabel.SWAP):
        step = train.pilot("d768", **recipe, updates=128, relabel=mode)
        plan = runner.invoke(train.main, flags + (["--relabel", mode.value] if mode else []), catch_exceptions=False)
        assert plan.exit_code == 0 and f"{step.name}@2026.12.23" in plan.output
        first = materialized_config(step, str(tmp_path))
        configs.append(first)
        resumed = materialized_config(
            train.pilot("d768", **recipe, updates=384, continue_after=(128,), relabel=mode), str(tmp_path)
        )
        assert resumed.data == first.data
        assert resumed.trainer.trainer.load_checkpoint_path[-1] == (
            f"{first.trainer.trainer.checkpointer.base_path}/step-{first.stop_step}"
        )
    plain, weight, swap = configs
    assert "cg169-d768-65k-x4-128-direct4k-growing-455bba8d/" in plain.trainer.trainer.checkpointer.base_path
    assert len({config.trainer.trainer.checkpointer.base_path for config in configs}) == 3
    assert len({canonical_json(config.data) for config in configs}) == 3
    assert weight.data.relabel == train.Relabel.WEIGHT and swap.data.relabel == train.Relabel.SWAP
    for config in (weight, swap):
        assert config.trainer.trainer.load_checkpoint_path[-1] == plain.trainer.trainer.load_checkpoint_path[-1]
        assert config.model == plain.model and config.optimizer == plain.optimizer
        assert config.data.components == plain.data.components and config.data.train_weights == plain.data.train_weights

    for conflict in (
        {"phase": "16k"},
        {"direct_from_4k": False},
        {"attention": train.Attention.STANDARD},
        {"history": train.History.ROW},
        {"prefix_factor": 4},
        {"distant_factor": 4},
        {"replay_fraction": 0.02},
        {"tail_factor": 3},
        {"long_pool_min": 80_000},
        {"distill": train.DistillObjective(train.Distill.CE)},
    ):
        with pytest.raises(ValueError, match="--relabel"):
            train.pilot("d768", **(recipe | conflict), updates=128, relabel=train.Relabel.SWAP)


def test_65k_tail_audit_matches_training_loader_at_phase_start_and_keeps_resume_paths(sample, tmp_path):
    def build(factor, *, after=()):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=384 if after else 128,
            at_update=(8, 32, 64, 256) if after else (8, 32, 64),
            continue_after=after,
            mix=train.LongMix(4.0),
            attention=train.Attention.GROWING,
            tail_factor=factor,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control, tail, longer = build(1), build(3), build(3, after=(128,))
    trainer = tail.trainer.trainer
    base = control.trainer.trainer
    assert "cg169-d768-65k-x4-128-growing-d1f511ff/" in base.checkpointer.base_path
    assert trainer.checkpointer.base_path != base.checkpointer.base_path
    assert trainer.load_checkpoint_path[-1] == base.load_checkpoint_path[-1]
    assert longer.trainer.trainer.load_checkpoint_path[-1] == f"{trainer.checkpointer.base_path}/step-14897"
    assert tail.data == longer.data
    assert control.model == tail.model and control.optimizer == tail.optimizer

    # Limit the local cache to its two fixture cells. The actual batch size is 64 at 65K.
    weights = {"c00q3": 0.5, "c01q3": 0.5}
    data = dataclasses.replace(
        tail.data,
        tokenizer=sample,
        components={cell: tail.data.components[cell] for cell in weights},
        train_weights=[(0, weights)],
        mixture_block_size=64,
        target_budget=None,
        experiment_budget=None,
    )
    report = audit_mixture(dataclasses.replace(tail, data=data), rows=65)
    schedule = trainer.batch_schedule
    mixture = build_train_dataset(
        data,
        max_seq_len=tail.model.max_seq_len,
        batch_schedule=schedule,
        key=jax.random.split(jax.random.PRNGKey(trainer.seed))[0],
    )
    offset = schedule.global_data_offset_by_step(14_769)
    actual = LossMass()
    for row in mixture.as_sync_dataset().get_batch(range(offset, offset + 65)):
        actual.add(row)
    assert report.rows == report.changed_rows == 65
    assert report.after == actual
    assert report.after.through_16k == report.before.through_16k
    assert report.after.over_48k > report.before.over_48k


def test_prefix_pilot_audits_loader_weights_and_resumes_its_own_artifact(sample, tmp_path):
    def build(*, phase="65k", after=(), **treatment):
        step = train.pilot(
            "d768",
            phase=phase,
            updates=384 if after else 128,
            at_update=(8, 32, 64, 256) if after else (8, 32, 64),
            continue_after=after,
            mix=train.LongMix(4.0),
            attention=train.Attention.GROWING,
            version="2026.12.23",
            wandb_mode="offline",
            **treatment,
        )
        return materialized_config(step, str(tmp_path))

    archived = build(distant_factor=4.0)
    pilot = build(prefix_factor=4.0)
    resumed = build(prefix_factor=4.0, after=(128,))
    base = archived.trainer.trainer
    trial = pilot.trainer.trainer
    assert "cg169-d768-65k-x4-128-growing-distant4-c868aeed/" in base.checkpointer.base_path
    assert trial.checkpointer.base_path != base.checkpointer.base_path
    assert trial.load_checkpoint_path[-1] == base.load_checkpoint_path[-1]
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{trial.checkpointer.base_path}/step-{pilot.stop_step}"
    assert pilot.data == resumed.data
    assert archived.optimizer == pilot.optimizer == resumed.optimizer

    tokens = np.arange(65_536, dtype=np.int32) + 100
    tokens[:5] = [1, 2, 3, 4, 5]
    tokens[19_000:19_005] = [1, 2, 3, 4, 6]
    tokens[20:25] = tokens[-5:] = [11, 12, 13, 14, 15]
    rows = ListAsyncDataset([{"input_ids": tokens}] * 4)
    dataset = CausalLmDataset(rows, Axis("position", len(tokens)), eos_id=99)
    data = dataclasses.replace(
        pilot.data,
        tokenizer=sample,
        components={"fixture": DirectDatasetComponent(datasets={"train": dataset})},
        train_weights=[(0, {"fixture": 1.0})],
        mixture_block_size=64,
        shuffle=False,
        target_budget=None,
        experiment_budget=None,
    )
    config = dataclasses.replace(pilot, data=data)
    report = audit_prefix_mixture(config, rows=3)
    actual = [np.asarray(row.loss_weight) for row in mixture_rows(config, rows=3)]
    assert report.rows == report.changed_rows == report.matched_successors == report.conflicting_successors == 3
    assert report.selected == report.selected_weight_before == 6
    assert report.selected_weight_after == sum(w[[19_003, -2]].sum(dtype=np.float64) for w in actual)
    for weights in actual:
        np.testing.assert_allclose(weights[[19_003, -2]], 4 * weights[0])

    for conflict in (
        {"phase": "16k"},
        {"distant_factor": 4},
        {"tail_factor": 3},
        {"replay_fraction": 0.02},
        {"history": train.History.ROW},
        {"long_pool_min": 80_000},
    ):
        with pytest.raises(ValueError, match="--prefix-factor"):
            build(prefix_factor=4, **conflict)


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


@pytest.mark.usefixtures("sample")
def test_direct_attention_preserves_short_queries_and_matches_the_long_endpoint(tmp_path):
    def build(mode):
        step = train.pilot(
            "d768",
            phase="65k",
            direct_from_4k=True,
            attention=mode,
            updates=128,
            mix=train.LongMix(16),
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    def scales(model):
        keys = jnp.array([1, 4096, 4608, 16_384, 65_536])
        return model.qk_mult * log_scaling_factor(
            keys, model.log_scaling_n_floor, model.log_scaling_alpha, model.log_scaling_power
        )

    anchored = build(train.Attention.ANCHORED)
    growing = build(train.Attention.GROWING)
    assert anchored.data == growing.data
    assert anchored.optimizer == growing.optimizer
    assert anchored.trainer.trainer.load_checkpoint_path[-1] == growing.trainer.trainer.load_checkpoint_path[-1]
    assert anchored.trainer.trainer.checkpointer.base_path != growing.trainer.trainer.checkpointer.base_path
    early, late = scales(anchored.model), scales(growing.model)
    np.testing.assert_array_equal(early[:3], jnp.full(3, 1.30))
    assert early[2] < late[3] < early[3] < early[4]
    np.testing.assert_allclose(early[4], late[4], rtol=2e-7)


@pytest.mark.parametrize(
    ("phase", "mode", "qk", "floor", "alpha"),
    [
        ("16k", train.Attention.GROWING, 1.30, 4_608, 0.2),
        ("65k", train.Attention.GROWING, 1.48, 16_384, 0.2),
        ("65k", train.Attention.EARLY, 1.48, 5_632, 0.113),
    ],
)
def test_growing_attention_matches_evaluator_and_resumes_its_own_arm(
    phase, mode, qk, floor, alpha, tmp_path, sample, monkeypatch
):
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
    growing = config_for(mode)
    assert growing.model == inference_attention(control.model, qk_mult=qk, log_scale=LogScaling(floor, alpha, 1.0))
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
    retry = config_for(mode).trainer.trainer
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


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize(
    ("size", "start", "end", "nodes", "cp"),
    [
        ("d512", 5_267, 5_300, 1, 4),
        ("d768", 15_303, 15_398, 2, 8),
        ("d1024", 40_941, 41_195, 2, 8),
        ("d1536", 121_631, 122_385, 4, 4),
    ],
)
def test_262k_pilot_keeps_published_layout_and_schedule_through_resume(size, start, end, nodes, cp, tmp_path):
    def build(updates, attention, *, after=(), seed=None):
        step = train.pilot(
            size,
            phase="262k",
            updates=updates,
            at_update=(8, 16),
            continue_after=after,
            attention=attention,
            mix=train.LongMix(4.0),
            data_seed=seed,
            version="2026.12.23",
            wandb_mode="offline",
        )
        assert step.deps[0].read_only
        return materialized_config(step, str(tmp_path))

    published = mochiko_stages(size, stop_after="ctx262k")[-1]
    reference = published.build_config(StepContext.for_fingerprint(published.runtime_args.keys(), published.deps))
    model, final = stage_model_and_checkpoint(size, "ctx262k")
    assert final.endswith(f"/grug/mochiko-{size}-ctx262k/2026.12.11/checkpoints/step-{end}")
    standard = build(end - start, train.Attention.STANDARD)
    growing = build(32, train.Attention.GROWING, seed=17)
    resumed = build(end - start, train.Attention.GROWING, after=(32,), seed=17)
    grug = standard.trainer
    trainer = grug.trainer
    parent = stage_model_and_checkpoint(size, "ctx65k")[1]
    assert parent.endswith(f"/grug/mochiko-{size}-ctx65k/2026.12.11/checkpoints/step-{start}")
    assert trainer.load_checkpoint_path[-1] == growing.trainer.trainer.load_checkpoint_path[-1] == parent
    assert standard.model == reference.model == model
    assert (
        growing.model
        == resumed.model
        == inference_attention(model, qk_mult=1.66, log_scale=LogScaling(65_536, 0.20, 1.0))
    )
    assert standard.optimizer == growing.optimizer == resumed.optimizer == reference.optimizer
    assert trainer.num_train_steps == reference.trainer.trainer.num_train_steps
    assert standard.stop_step == resumed.stop_step == reference.stop_step == end
    assert grug.data_seed == reference.trainer.data_seed
    assert growing.trainer.data_seed == resumed.trainer.data_seed == 17
    assert standard.data.mixture_start_step == start
    assert growing.data == resumed.data == standard.data
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == (
        f"{growing.trainer.trainer.checkpointer.base_path}/step-{start + 32}"
    )
    assert trainer.train_batch_size == reference.trainer.trainer.train_batch_size == 16
    assert standard.resources.replicas == nodes and standard.processes_per_task == 8
    assert trainer.mesh == reference.trainer.trainer.mesh
    mesh = compact_grug_mesh_shape(
        process_count=nodes,
        local_device_count=8,
        replica_axis_size=grug.replica_axis_size,
        expert_axis_size=grug.expert_axis_size,
        context_axis_size=grug.context_axis_size,
        model_axis_size=1,
    )
    assert mesh == (nodes, 1, 8 // cp, cp, 1)
    with pytest.raises(ValueError, match=f"1 to {end - start} updates"):
        build(end - start + 1, train.Attention.STANDARD)


def test_262k_rejects_unsupported_parent_and_65k_only_treatments():
    def build(size, **options):
        return train.pilot(size, phase="262k", updates=8, mix=train.LongMix(4.0), version="dev", **options)

    with pytest.raises(ValueError, match="published 65K parent"):
        build("d2048")
    with pytest.raises(ValueError, match="--from-65k-16g"):
        build("d768", from_65k_16g=True)
    with pytest.raises(ValueError, match="--from-direct-65k"):
        build("d512", from_direct_65k=True)
    with pytest.raises(ValueError, match="--from-direct-65k"):
        build("d2048", from_direct_65k=True, from_65k_16g=True)
    with pytest.raises(ValueError, match="--attention inherit"):
        build("d768", attention=train.Attention.INHERIT)
    with pytest.raises(ValueError, match="--from-16k"):
        build("d2048", from_65k_16g=True, from_16k=train.Handoff16K(4.0, 2048))
    with pytest.raises(ValueError, match="--from-16k"):
        build("d768", from_16k=train.Handoff16K(4.0, 128))
    with pytest.raises(ValueError, match="--direct-from-4k"):
        build("d768", direct_from_4k=True)
    with pytest.raises(ValueError, match="early ramp"):
        build("d512", attention=train.Attention.EARLY)
    with pytest.raises(ValueError, match="--tail-factor"):
        build("d512", tail_factor=3)


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize(
    ("size", "parent", "base", "updates", "cap", "nominal_end"),
    [
        ("d768", normalized_transfer.RUNS["d768"], 11_420, 256, 95, 15_398),
        ("d1024", normalized_transfer.RUNS["d1024"], 30_552, 512, 254, 41_195),
        ("d1536", long_transfer.EXTENSIONS["d1536"], 90_767, 1664, 754, 122_385),
        ("d2048", normalized_transfer.CHILD, 220_788, 4096, 1833, 297_696),
    ],
)
def test_direct_65k_parent_continues_at_its_actual_clock_with_only_the_262k_budget(
    tmp_path, size, parent, base, updates, cap, nominal_end
):
    def build(count, prior=()):
        return train.pilot(
            size,
            phase="262k",
            updates=count,
            at_update=(8, 16),
            continue_after=prior,
            from_direct_65k=True,
            accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
            mix=train.LongMix(16.0),
            attention=train.Attention.INHERIT,
            version="2026.12.23",
            wandb_mode="offline",
        )

    start = base + updates
    step = build(32)
    child = materialized_config(step, str(tmp_path))
    resumed = materialized_config(build(cap, (32,)), str(tmp_path))
    trainer = child.trainer.trainer
    assert step.deps[0].read_only
    assert (
        trainer.load_checkpoint_path[-1] == f"{train.PUBLISHED_PREFIX}/grug/{parent}/2026.12.23/checkpoints/step-{start}"
    )
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{trainer.checkpointer.base_path}/step-{start + 32}"
    assert trainer.num_train_steps == base and child.stop_step == start + 32 and resumed.stop_step == start + cap
    assert child.data.mixture_start_step == start and resumed.data == child.data
    assert child.trainer.data_seed == resumed.trainer.data_seed == 262_144
    model, _ = stage_model_and_checkpoint(size, "ctx262k")
    assert (
        child.model == resumed.model == inference_attention(model, qk_mult=1.48, log_scale=LogScaling(16_384, 0.20, 1.0))
    )
    assert child.optimizer == resumed.optimizer
    rate = child.optimizer.lr_scheduler(base)
    for count in (start, start + 32, start + cap):
        assert float(rate(count)) / child.optimizer.learning_rate == pytest.approx(
            0.05 - 0.04 * (count - base) / (nominal_end - base)
        )
    with pytest.raises(ValueError, match=f"1 to {cap} updates"):
        build(cap + 1)


@pytest.mark.parametrize("size,control_id", [("d1024", "8c0763b3"), ("d1536", "2aecacff"), ("d2048", "gb200-aaad7f8f")])
def test_density_arms_keep_the_original_direct_run_data_schedule_and_checkpoint(size, control_id):
    def build(**options):
        step = train.pilot(
            size,
            phase="262k",
            updates=64,
            at_update=(8, 16, 32),
            from_direct_65k=True,
            accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
            mix=train.LongMix(16.0),
            attention=train.Attention.INHERIT,
            version="2026.12.23",
            wandb_mode="offline",
            **options,
        )
        return step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))

    direct = build()
    assert direct.trainer.trainer.id == f"cg169-{size}-262k-x16-64-direct65-inherit-{control_id}"
    for arm in train.ReturnArm:
        run = build(return_density=arm)
        assert run.trainer.trainer.id == DENSITY_PILOTS[size, arm]
        assert run.trainer.trainer.load_checkpoint_path[-1] == direct.trainer.trainer.load_checkpoint_path[-1]
        assert run.trainer.data_seed == direct.trainer.data_seed == 262144
        assert run.model == direct.model and run.optimizer == direct.optimizer and run.stop_step == direct.stop_step
        assert run.data == train.with_passage_return(direct.data, arm=arm, match=train.ReturnMatch.DENSITY)

    for conflict in (
        dict(data_seed=17),
        dict(long_pool_min=262144),
        dict(history=train.History.CHUNKS_65K),
        dict(continue_after=(32,)),
        dict(lr_multiplier=0.5),
    ):
        with pytest.raises(ValueError, match="--return-density"):
            build(return_density=train.ReturnArm.RETURN, **conflict)


def _repeat_step(size, arm, seed=None, *, saves=(8, 16, 32, 64), **overrides):
    step = train.pilot(
        size,
        phase="262k",
        updates=saves[-1],
        at_update=saves[:-1],
        from_direct_65k=True,
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
        mix=train.LongMix(16.0),
        attention=train.Attention.INHERIT,
        history={"full": train.History.DOCUMENT, "cut": train.History.CHUNKS_65K}[arm],
        version="2026.12.23",
        wandb_mode="offline",
        data_seed=seed,
        **overrides,
    )
    assert step.deps[0].read_only
    return step


def _repeat_config(*args, **kwargs):
    step = _repeat_step(*args, **kwargs)
    return step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))


@pytest.mark.parametrize("size", direct_262.PILOTS)
@pytest.mark.parametrize("arm", ["full", "cut"])
def test_repeat_uses_original_parent_schedule_and_model_seed(size, arm):
    saves = direct_262.SAVES[size]
    if arm == "cut":
        last = 128 if size in ("d1536", "d2048") else 64
        saves = tuple(t for t in saves if t <= last)
    original = _repeat_config(size, arm, saves=saves)
    base = original.trainer.trainer
    assert base.id == repeat_pilot(size, ORIGINAL_SEED, arm)
    assert original.trainer.data_seed == ORIGINAL_SEED
    start = train.DIRECT_65K[size][1]
    for seed in REPEAT_SEEDS:
        run = _repeat_config(size, arm, seed)
        trainer = run.trainer.trainer
        assert trainer.id == repeat_pilot(size, seed, arm)
        assert trainer.load_checkpoint_path[-1] == base.load_checkpoint_path[-1]
        assert run.model == original.model and run.optimizer == original.optimizer
        assert run.data == original.data and run.trainer.data_seed == seed
        assert trainer.seed == base.seed and trainer.batch_schedule.segments == base.batch_schedule.segments
        assert run.stop_step == start + 64
        assert trainer.checkpointer.keep == [{"every": start + u, "until": start + u} for u in (8, 16, 32)]


def test_repeat_changes_shuffled_examples_between_seeds_and_only_mask_between_arms():
    length = 262_144
    samples = [{"input_ids": np.full(length, i, np.int32)} for i in range(1, 12)]
    source = CausalLmDataset(ListAsyncDataset(samples), Axis("position", length), eos_id=0)

    def rows(seed, arm):
        config = _repeat_config("d768", arm, seed)
        data = dataclasses.replace(
            config.data,
            tokenizer="passthrough",
            vocab_size=64,
            components={"doc": DirectDatasetComponent(datasets={"train": source})},
            train_weights=[(0, {"doc": 1.0})],
            mixture_block_size=8,
            shuffle=True,
            experiment_budget=None,
            target_budget=None,
        )
        return mixture_rows(dataclasses.replace(config, data=data), rows=8)

    orders = set()
    for seed in (ORIGINAL_SEED, *REPEAT_SEEDS):
        order = []
        for full, cut in zip(rows(seed, "full"), rows(seed, "cut"), strict=True):
            np.testing.assert_array_equal(full.tokens, cut.tokens)
            np.testing.assert_array_equal(full.loss_weight, cut.loss_weight)
            first, second = full.attn_mask.segment_ids, cut.attn_mask.segment_ids
            assert first is not None and second is not None
            np.testing.assert_array_equal(first[0], 0)
            np.testing.assert_array_equal(second[0], np.repeat(np.arange(4), 65_536))
            order.append(int(full.tokens[0]))
        orders.add(tuple(order))
    assert len(orders) == 3


def test_repeat_cannot_change_budget_or_optimizer_or_mix_in_other_arms():
    for options in (
        dict(saves=(8, 16, 32, 128)),
        dict(continue_after=(32,)),
        dict(lr_multiplier=0.5),
        dict(full_history_period=2),
        dict(cut_history_period=4),
        dict(long_pool_min=262144),
    ):
        with pytest.raises(ValueError, match="--data-seed"):
            _repeat_config("d1024", "full", 262145, **options)
    with pytest.raises(ValueError, match="chunks65k"):
        _repeat_config("d1024", "cut", 262147)


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize("size,seed", [("d768", 262144), ("d1024", 262145), ("d1536", 262144), ("d2048", 262144)])
def test_move_mention_matches_its_preflight_stream_parent_and_schedule(tmp_path, size, seed):
    original = materialized_config(control_pilot(size, seed), str(tmp_path))
    trainer = original.trainer.trainer
    start = train.DIRECT_65K[size][1]
    if size == "d1024":
        assert trainer.id == repeat_pilot(size, seed, "full")
        old = materialized_config(control_pilot(size, ORIGINAL_SEED), str(tmp_path))
        assert old.trainer.trainer.id == "cg169-d1024-262k-x16-64-direct65-inherit-8c0763b3"
    for arm in train.MoveArm:
        handle = train.pilot(
            size,
            phase="262k",
            updates=64,
            at_update=(8, 16, 32),
            from_direct_65k=True,
            accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
            mix=train.LongMix(16.0),
            attention=train.Attention.INHERIT,
            version="2026.12.23",
            wandb_mode="offline",
            data_seed=seed if size == "d1024" else None,
            move_mention=arm,
        )
        run = materialized_config(handle, str(tmp_path))
        selected = run.trainer.trainer
        assert selected.id == MOVE_PILOTS[size, arm]
        assert selected.load_checkpoint_path[-1] == trainer.load_checkpoint_path[-1]
        assert selected.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (8, 16, 32)]
        assert selected.checkpointer.base_path != trainer.checkpointer.base_path
        assert run.stop_step == start + 64 and selected.seed == trainer.seed
        assert run.trainer.data_seed == original.trainer.data_seed == seed
        assert run.model == original.model and run.optimizer == original.optimizer
        assert run.data == train.with_displacement(original.data, arm=arm, near_window=NearWindow.RECENT64)


def test_move_mention_rejects_failed_and_unregistered_streams_or_coupled_treatments():
    for size, seed in (("d1024", None), ("d1024", 262144), ("d1024", 262146), ("d1536", 262145)):
        with pytest.raises(ValueError, match="--move-mention"):
            _repeat_config(size, "full", seed, move_mention=train.MoveArm.FAR)
    for options in (
        dict(saves=(8, 16, 32, 128)),
        dict(continue_after=(32,)),
        dict(lr_multiplier=0.5),
        dict(full_history_period=2),
        dict(cut_history_period=4),
        dict(return_density=train.ReturnArm.RETURN),
        dict(long_pool_min=262144),
    ):
        with pytest.raises(ValueError, match="--move-mention"):
            _repeat_config("d1536", "full", move_mention=train.MoveArm.NEAR, **options)
    with pytest.raises(ValueError, match="--move-mention"):
        _repeat_config("d1024", "cut", 262145, move_mention=train.MoveArm.FAR)


@pytest.mark.parametrize("size,seed", [("d1024", 262145), ("d1536", 262144), ("d2048", 262144)])
@pytest.mark.parametrize(
    "option,arms,pilots",
    [
        (
            "evidence_loss",
            [train.EvidenceObjective(m) for m in (train.Evidence.CURRENT, train.Evidence.DELAYED)],
            EVIDENCE_PILOTS,
        ),
        (
            "teacher_loss",
            [train.TeacherObjective(m) for m in (train.Teacher.ALIGNED, train.Teacher.RANDOMIZED)],
            TEACHER_PILOTS,
        ),
    ],
)
def test_evidence_training_changes_only_auxiliary_objective_on_matched_stream(size, seed, option, arms, pilots):
    saves = train.PILOT_WINDOW if size == "d1024" else direct_262.SAVES[size]
    original = _repeat_config(size, "full", seed, saves=saves)
    base = original.trainer.trainer
    assert base.id == repeat_pilot(size, seed, "full")
    start = train.DIRECT_65K[size][1]
    for loss in arms:
        run = _repeat_config(size, "full", seed, **{option: loss})
        trainer = run.trainer.trainer
        assert trainer.id == pilots[size, loss.mode]
        assert trainer.load_checkpoint_path[-1] == base.load_checkpoint_path[-1]
        assert trainer.seed == base.seed and run.trainer.data_seed == seed
        assert run.model == original.model and run.optimizer == original.optimizer
        assert run.data == original.data and run.trainer.auxiliary_loss == loss
        assert run.model.report_capacity_overflow and not run.trainer.balance_attention_rows
        assert run.stop_step == start + 64
        assert trainer.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (8, 16, 32)]


@pytest.mark.parametrize(
    "name,audit,digest",
    [
        ("evidence", train.EvidenceObjective(train.Evidence.AUDIT), "19475ed3"),
        ("teacher", train.TeacherObjective(train.Teacher.AUDIT), "f5bd04c3"),
    ],
)
def test_evidence_audit_has_fresh_shuffle_ordinary_optimizer_and_no_intermediate_saves(name, audit, digest):
    run = _repeat_config("d1024", "full", 262147, saves=(8,), **{f"{name}_loss": audit})
    ordinary = _repeat_config("d1024", "full", 262147, saves=(8,))
    assert run.model == ordinary.model and run.data == ordinary.data and run.optimizer == ordinary.optimizer
    assert run.trainer.auxiliary_loss == audit and run.trainer.data_seed == 262147
    assert run.trainer.trainer.id == f"cg169-d1024-262k-x16-8-direct65-inherit-{name}-audit-{digest}"
    assert not run.trainer.trainer.checkpointer.keep
    assert run.stop_step == train.DIRECT_65K["d1024"][1] + 8
    flags = (
        f"--size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --{name}-loss audit "
        "--version 2026.12.23 --wandb-mode offline --data-seed 262147 --updates 8"
    ).split()
    result = CliRunner().invoke(train.main, flags, catch_exceptions=False)
    assert result.exit_code == 0 and f"grug/{run.trainer.trainer.id}@2026.12.23" in result.output


@pytest.mark.parametrize("size,seed,layer", [("d1024", 262145, 8), ("d1536", 262144, 12), ("d2048", 262144, 16)])
def test_history_view_preserves_training_stream_and_native_checkpoint_config(size, seed, layer):
    saves = train.PILOT_WINDOW if size == "d1024" else direct_262.SAVES[size]
    original = _repeat_config(size, "full", seed, saves=saves)
    for mode in train.View:
        run = _repeat_config(size, "full", seed, history_view=mode)
        trainer = run.trainer.trainer
        assert trainer.id == HISTORY_PILOTS[size, mode]
        assert run.trainer.auxiliary_loss == train.HistoryView(mode, layer)
        assert trainer.load_checkpoint_path[-1] == original.trainer.trainer.load_checkpoint_path[-1]
        assert run.trainer.data_seed == seed and trainer.seed == original.trainer.trainer.seed
        assert run.model == original.model and run.data == original.data and run.optimizer == original.optimizer
        assert run.model.report_capacity_overflow and not run.trainer.balance_attention_rows
        start = train.DIRECT_65K[size][1]
        assert run.stop_step == start + 64
        assert trainer.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (8, 16, 32)]


@pytest.mark.parametrize("size,seed,layer", [("d1024", 262145, 8), ("d1536", 262144, 12), ("d2048", 262144, 16)])
def test_data_matched_cue_supervision_uses_the_same_handoff_and_model(size, seed, layer):
    saves = train.PILOT_WINDOW if size == "d1024" else direct_262.SAVES[size]
    ordinary = _repeat_config(size, "full", seed, saves=saves)
    for arm in (train.Cue.ALIGNED, train.Cue.SHIFTED):
        run = _repeat_config(size, "full", seed, cue_loss=arm)
        assert run.trainer.trainer.id == CUE_PILOTS[size, arm]
        assert run.trainer.auxiliary_loss == train.CueTraining(arm, layer)
        assert run.trainer.trainer.load_checkpoint_path[-1] == ordinary.trainer.trainer.load_checkpoint_path[-1]
        assert run.model == ordinary.model and run.data == ordinary.data and run.optimizer == ordinary.optimizer
        assert run.trainer.data_seed == seed and not run.trainer.balance_attention_rows
    if size == "d1024":
        audit = _repeat_config(size, "full", 262147, saves=(8,), cue_loss=train.Cue.AUDIT)
        assert audit.trainer.trainer.id == CUE_AUDIT
        assert audit.stop_step == train.DIRECT_65K[size][1] + 8


@pytest.mark.parametrize("size,seed", [("d1024", 262145), ("d1536", 262144), ("d2048", 262144)])
def test_delta_gradient_runs_native_pilot_with_transient_worker_patch(size, seed):
    control = _repeat_config(size, "full", seed)
    for mode in (train.DeltaMode.DIFFERENTIAL, train.DeltaMode.LATE):
        step = _repeat_step(size, "full", seed, delta_gradient=mode)
        assert step.run is train.run_attention_training
        run = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
        trainer = run.trainer.trainer
        assert trainer.id == train.DELTA_PILOTS[size, mode]
        assert run.trainer.auxiliary_loss == train.DeltaGradient(mode)
        assert trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
        assert run.model == control.model and run.optimizer == control.optimizer and run.data == control.data
        assert run.model.report_capacity_overflow and not run.trainer.balance_attention_rows
        assert run.trainer.data_seed == seed and trainer.seed == control.trainer.trainer.seed
        assert trainer.checkpointer.keep == control.trainer.trainer.checkpointer.keep
        assert run.stop_step == control.stop_step


def test_delta_gradient_audit_cli_is_disjoint_from_paired_runs():
    flags = (
        "--size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --delta-gradient audit "
        "--version 2026.12.23 --wandb-mode offline --data-seed 262147 --updates 8"
    ).split()
    result = CliRunner().invoke(train.main, flags, catch_exceptions=False)
    assert result.exit_code == 0 and f"grug/{train.DELTA_AUDIT}@2026.12.23" in result.output
    for seed, options in (
        (262147, dict(saves=(8,))),
        (262145, dict(continue_after=(32,))),
        (262145, dict(cue_loss=train.Cue.ALIGNED)),
        (262145, dict(global_attention_lr_multiplier=1.5)),
        (262145, dict(cut_history_period=4)),
    ):
        with pytest.raises(ValueError, match="--delta-gradient"):
            _repeat_config("d1024", "full", seed, delta_gradient=train.DeltaMode.DIFFERENTIAL, **options)
    with pytest.raises(ValueError, match="--delta-gradient"):
        _repeat_config("d1024", "full", 262145, delta_gradient=train.DeltaMode.AUDIT)


def test_history_view_smoke_is_disjoint_and_cannot_be_mixed_with_other_treatments():
    for mode in train.View:
        flags = (
            f"--size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --history-view {mode} "
            "--version 2026.12.23 --wandb-mode offline --data-seed 262147 --updates 8"
        ).split()
        result = CliRunner().invoke(train.main, flags, catch_exceptions=False)
        assert result.exit_code == 0 and f"grug/{HISTORY_SMOKES[mode]}@2026.12.23" in result.output
    for seed, options in (
        (262145, dict(saves=(8,))),
        (262147, {}),
        (262144, {}),
        (262145, dict(full_history_period=2)),
        (262145, dict(teacher_loss=train.TeacherObjective(train.Teacher.ALIGNED))),
    ):
        with pytest.raises(ValueError, match="--history-view"):
            _repeat_config("d1024", "full", seed, history_view=train.View.FAR, **options)


def test_teacher_excludes_evidence_weighting_and_unaudited_seeds():
    aligned = train.TeacherObjective(train.Teacher.ALIGNED)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _repeat_config(
            "d1024", "full", 262145, teacher_loss=aligned, evidence_loss=train.EvidenceObjective(train.Evidence.CURRENT)
        )
    with pytest.raises(ValueError, match="--teacher-loss"):
        _repeat_config("d1024", "full", 262144, teacher_loss=aligned)
    with pytest.raises(ValueError, match="--teacher-loss"):
        _repeat_config("d1536", "full", teacher_loss=aligned, full_history_period=2)


def test_evidence_rejects_mismatched_audit_and_treatment_or_other_modifiers():
    audit = train.EvidenceObjective(train.Evidence.AUDIT)
    treatment = train.EvidenceObjective(train.Evidence.CURRENT)
    for size, seed, saves in (
        ("d1024", 262145, (8,)),
        ("d1024", 262147, (4, 8)),
        ("d1024", 262147, (8, 16, 32, 64)),
        ("d1536", 262147, (8,)),
    ):
        with pytest.raises(ValueError, match="--evidence-loss"):
            _repeat_config(size, "full", seed, saves=saves, evidence_loss=audit)
    for size, seed in (("d768", 262144), ("d1024", 262144), ("d1024", 262147), ("d2048", 262145)):
        with pytest.raises(ValueError, match="--evidence-loss"):
            _repeat_config(size, "full", seed, evidence_loss=treatment)
    for options in (
        dict(saves=(8, 16, 64)),
        dict(continue_after=(32,)),
        dict(global_attention_lr_multiplier=1.5),
        dict(full_history_period=2),
        dict(return_density=train.ReturnArm.RETURN),
        dict(tile=train.TileArm.FAR),
        dict(move_mention=train.MoveArm.NEAR),
        dict(long_pool_min=262144),
        dict(choice=train.ChoiceObjective(train.Choice.RESTRICTED)),
    ):
        with pytest.raises(ValueError, match="--evidence-loss"):
            _repeat_config("d1536", "full", evidence_loss=treatment, **options)
    with pytest.raises(ValueError, match="--evidence-loss"):
        _repeat_config("d1024", "cut", 262145, evidence_loss=treatment)


@pytest.mark.parametrize("size,scaled", [("d1024", 1.235), ("d1536", 1.601), ("d2048", 1.962)])
def test_global_pilots_change_only_global_attention_rate_from_direct_recipe(size, scaled):
    control = _repeat_config(size, "full", saves=direct_262.SAVES[size])
    start = train.DIRECT_65K[size][1]
    for arm, multiplier in (("scaled", scaled), ("fixed", 1.5)):
        run = _repeat_config(size, "full", global_attention_lr_multiplier=multiplier)
        trainer = run.trainer.trainer
        assert trainer.id == GLOBAL_PILOTS[size, arm]
        assert trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
        assert run.trainer.data_seed == control.trainer.data_seed == ORIGINAL_SEED
        assert run.data == control.data and run.model == control.model
        assert run.optimizer == dataclasses.replace(control.optimizer, global_attention_lr_multiplier=multiplier)
        assert run.stop_step == start + 64
        assert trainer.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (8, 16, 32)]


@pytest.mark.parametrize("size,seed", [("d768", 262145), ("d1024", 262145), ("d1536", 262144), ("d2048", 262144)])
def test_verbatim_replay_keeps_the_matched_stream_and_optimizer(size, seed):
    baseline = _repeat_config(size, "full", seed)
    arms = [_repeat_config(size, "full", seed, replay_span=arm) for arm in train.ReplayArm]
    assert len({run.trainer.trainer.id for run in [baseline, *arms]}) == 3
    for arm, run in zip(train.ReplayArm, arms, strict=True):
        assert run.trainer.trainer.id == train.REPLAY_PILOTS[size, arm]
        assert run.trainer.trainer.load_checkpoint_path == baseline.trainer.trainer.load_checkpoint_path
        assert run.trainer.trainer.checkpointer.keep == baseline.trainer.trainer.checkpointer.keep
        assert run.trainer.data_seed == baseline.trainer.data_seed == seed
        assert run.model == baseline.model and run.optimizer == baseline.optimizer
        assert run.data == train.with_replay_spans(baseline.data, arm=arm)


def test_verbatim_replay_keeps_the_audited_geometry_and_seed():
    with pytest.raises(ValueError, match="--replay-span"):
        _repeat_config("d1024", "full", 262144, replay_span=train.ReplayArm.FAR)
    with pytest.raises(ValueError, match="--replay-span"):
        _repeat_config("d1536", "cut", replay_span=train.ReplayArm.FAR)
    with pytest.raises(ValueError, match="--replay-span"):
        _repeat_config("d1536", "full", tile=train.TileArm.NEAR, replay_span=train.ReplayArm.NEAR)


@pytest.mark.parametrize("size", ["d1536", "d2048"])
def test_tile_uses_preflight_parent_seed_and_registered_absolute_saves(size):
    original = _repeat_config(size, "full", saves=direct_262.SAVES[size])
    trainer = original.trainer.trainer
    start = train.DIRECT_65K[size][1]
    for arm in train.TileArm:
        seed = None if arm == train.TileArm.NEAR else ORIGINAL_SEED
        run = _repeat_config(size, "full", seed, tile=arm)
        selected = run.trainer.trainer
        assert selected.id == TILE_PILOTS[size, arm]
        assert selected.load_checkpoint_path[-1] == trainer.load_checkpoint_path[-1]
        assert selected.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (8, 16, 32)]
        assert run.stop_step == start + 64 and selected.seed == trainer.seed
        assert run.trainer.data_seed == original.trainer.data_seed == 262144
        assert not run.trainer.balance_attention_rows
        assert run.model == original.model and run.optimizer == original.optimizer
        assert run.data == train.with_tiles(original.data, arm=arm)
        assert run.data.mixture_start_step == start


def test_tile_rejects_unregistered_streams_and_paired_interventions():
    for size, history, seed in (
        ("d768", "full", 262144),
        ("d1024", "full", 262145),
        ("d1536", "full", 262145),
        ("d2048", "full", 262146),
        ("d1536", "cut", 262144),
    ):
        with pytest.raises(ValueError, match="--tile"):
            _repeat_config(size, history, seed, tile=train.TileArm.FAR)
    for options in (
        dict(saves=(4, 16, 32, 64)),
        dict(continue_after=(32,)),
        dict(lr_multiplier=0.5),
        dict(full_history_period=2),
        dict(cut_history_period=4),
        dict(return_density=train.ReturnArm.RETURN),
        dict(move_mention=train.MoveArm.NEAR),
        dict(long_pool_min=262144),
    ):
        with pytest.raises(ValueError, match="--tile"):
            _repeat_config("d1536", "full", tile=train.TileArm.NEAR, **options)


def test_tile_cli_binds_artifact_to_published_version_hardware_and_offline_setting():
    flags = (
        "--size d2048 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --tile far "
        "--at-update 8 --at-update 16 --at-update 32 --updates 64 --data-seed 262144"
    ).split()
    options = "--version 2026.12.23 --accelerator GB200 --wandb-mode offline".split()
    runner = CliRunner()
    result = runner.invoke(train.main, [*flags, *options], catch_exceptions=False)
    assert result.exit_code == 0 and f"grug/{TILE_PILOTS['d2048', 'far']}@2026.12.23" in result.output
    for index, replacement in ((1, "2026.12.24"), (3, "H100"), (5, "online")):
        changed = options.copy()
        changed[index] = replacement
        with pytest.raises(ValueError, match="--tile"):
            runner.invoke(train.main, [*flags, *changed], catch_exceptions=False)


@pytest.mark.parametrize("size", MATCHED_PILOTS)
def test_delayed_handoff_uses_nearest_registered_flop_save_and_the_direct_262k_schedule(size):
    work65 = _flops_per_update(size, train.LCE_65K)
    work262 = _flops_per_update(size, train.LCE_262K)
    targets = (8, 16, 32, 64, 128) if size in ("d1536", "d2048") else (8, 16, 32, 64)
    assert offsets(size) == tuple(round(t * work262 / work65) for t in targets)
    recipe = dict(
        phase="262k",
        attention=train.Attention.INHERIT,
        mix=train.LongMix(16.0),
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
        version="2026.12.23",
        wandb_mode="offline",
        updates=32,
        at_update=(4, 8, 16),
    )

    def build(**parent):
        step = train.pilot(size, **recipe, **parent)
        assert step.deps[0].read_only
        return step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))

    direct = build(from_direct_65k=True)
    ids = {direct.trainer.trainer.id}
    for equivalent in (8, 16, 32, 64):
        config = build(from_matched_65k=equivalent)
        start = direct.data.mixture_start_step + round(equivalent * work262 / work65)
        trainer = config.trainer.trainer
        assert trainer.load_checkpoint_path[-1] == f"grug/{MATCHED_PILOTS[size]}@2026.12.23/checkpoints/step-{start}"
        assert trainer.id not in ids
        ids.add(trainer.id)
        assert config.data == dataclasses.replace(direct.data, mixture_start_step=start)
        assert config.trainer.data_seed == direct.trainer.data_seed == 262_144
        assert config.model == direct.model and config.optimizer == direct.optimizer
        assert trainer.num_train_steps == direct.trainer.trainer.num_train_steps
        assert trainer.checkpointer.keep == [{"every": start + n, "until": start + n} for n in (4, 8, 16)]
        assert config.stop_step == start + 32


def test_delayed_handoff_restores_optimizer_and_restarts_only_the_262k_stream(tmp_path, sample, monkeypatch):
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path))
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))
    recipe = dict(
        phase="262k",
        attention=train.Attention.INHERIT,
        mix=train.LongMix(16.0),
        version="2026.12.23",
        wandb_mode="offline",
        at_update=(4, 8, 16),
    )

    def build(**options):
        return materialized_config(train.pilot("d768", **recipe, **options), str(tmp_path))

    direct = build(updates=32, from_direct_65k=True)
    split = build(updates=32, from_matched_65k=32)
    longer = build(updates=64, from_matched_65k=32, continue_after=(32,))
    trainer = split.trainer.trainer
    start = 11_759
    source = f"{tmp_path}/grug/{MATCHED_PILOTS['d768']}/2026.12.23/checkpoints/step-{start}"
    assert trainer.load_checkpoint_path[-1] == source
    save_checkpoint(_checkpoint_state(start), start, source)
    assert int(_restore_state(trainer)["opt_state"]["moment"]) == start * 2
    end = f"{trainer.checkpointer.base_path}/step-{start + 32}"
    save_checkpoint(_checkpoint_state(start + 32), start + 32, end)
    assert int(_restore_state(trainer)["step"]) == start + 32
    assert longer.trainer.trainer.load_checkpoint_path[-1] == end
    assert int(_restore_state(longer.trainer.trainer)["step"]) == start + 32
    assert longer.data == split.data and longer.optimizer == split.optimizer
    assert _initial_rows(split, sample) == _initial_rows(direct, sample)

    flags = (
        "--size d768 --version 2026.12.23 --wandb-mode offline --phase 262k --from-matched-65k 32 "
        "--long-weight 16 --attention inherit --updates 32 --at-update 4 --at-update 8 --at-update 16"
    ).split()
    plan = CliRunner().invoke(train.main, flags, catch_exceptions=False)
    assert plan.exit_code == 0 and f"{trainer.id}@2026.12.23" in plan.output
    for other in (["--from-direct-65k"], ["--history", "chunks65k"], ["--data-seed", "65536"]):
        with pytest.raises(ValueError, match="--from-matched-65k"):
            CliRunner().invoke(train.main, flags + other, catch_exceptions=False)


@pytest.fixture
def split_runs(tmp_path, sample, monkeypatch):
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path))
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))

    def build(size):
        def config(phase, saves, **options):
            step = train.pilot(
                size,
                phase=phase,
                attention=train.Attention.GROWING if phase == "65k" else train.Attention.INHERIT,
                direct_from_4k=phase == "65k",
                mesh=train.Layout(4, 4) if size == "d1536" and phase == "65k" else None,
                accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
                updates=saves[-1],
                at_update=saves[:-1],
                version="2026.12.23",
                mix=train.LongMix(16.0),
                wandb_mode="offline",
                **options,
            )
            assert step.deps[0].read_only
            return materialized_config(step, str(tmp_path))

        matched = config("65k", offsets(size), resume_control=True)
        direct = config("262k", direct_262.SAVES[size], from_direct_65k=True)
        forward = config("262k", (4, 8, 16, 32), from_matched_65k=32)
        reverse = config("65k", reverse_offsets(size), from_direct_262k=32)
        return matched, direct, forward, reverse

    return build


@pytest.mark.parametrize("size", MATCHED_PILOTS)
def test_reverse_split_preserves_registered_parents_work_and_absolute_steps(size, split_runs):
    matched, direct, forward, reverse = split_runs(size)
    assert matched.trainer.trainer.id == MATCHED_PILOTS[size]
    assert direct.trainer.trainer.id == direct_262.PILOTS[size]
    assert forward.trainer.trainer.id == SPLIT_PILOTS[size, 64]
    trainer = reverse.trainer.trainer
    assert trainer.id == REVERSE_PILOTS[size]
    base = train.DIRECT_65K[size][1]
    assert trainer.load_checkpoint_path[-1] == f"{direct.trainer.trainer.checkpointer.base_path}/step-{base + 32}"
    ratio = _flops_per_update(size, train.LCE_262K) / _flops_per_update(size, train.LCE_65K)
    saves = tuple(base + 32 + round(t * ratio) for t in (4, 8, 16, 32))
    assert reverse_steps(size) == saves
    assert trainer.checkpointer.keep == [{"every": n, "until": n} for n in saves[:-1]]
    assert reverse.stop_step == forward.stop_step == saves[-1]
    assert reverse.trainer.data_seed == matched.trainer.data_seed == 65_536
    assert direct.trainer.data_seed == forward.trainer.data_seed == 262_144
    assert reverse.data == dataclasses.replace(matched.data, mixture_start_step=trainer.num_train_steps + 32)
    assert forward.data == dataclasses.replace(direct.data, mixture_start_step=base + round(32 * ratio))
    assert reverse.model == matched.model and reverse.optimizer == matched.optimizer
    assert direct.model == forward.model and direct.optimizer == forward.optimizer
    assert trainer.batch_schedule.segments == matched.trainer.trainer.batch_schedule.segments
    # The native tails have different lengths, even at one absolute optimizer count.
    last = saves[-1] - 1
    for phase, run in ((train.LCE_65K, reverse), (train.LCE_262K, forward)):
        steps = trainer.num_train_steps
        end = train.lce_continuation(steps, phase).stop_step
        rate = run.optimizer.lr_scheduler(steps)
        assert float(rate(last)) / run.optimizer.learning_rate == pytest.approx(
            0.05 - 0.04 * (last - steps) / (end - steps)
        )


def test_reverse_split_restores_real_moments_and_replays_both_training_streams(split_runs, sample):
    matched, direct, forward, reverse = split_runs("d768")
    trainer = reverse.trainer.trainer
    base = train.DIRECT_65K["d768"][1]
    fork = base + 32
    for first, second, start, delayed, count in (
        (matched, reverse, base, fork, 83),
        (direct, forward, base, base + 83, 32),
    ):
        for i in (0, count - 1):
            assert _initial_rows(first, sample, step=start + i) == _initial_rows(second, sample, step=delayed + i)
    assert _initial_rows(matched, sample, step=fork) != _initial_rows(reverse, sample, step=fork)

    # Dense CPU kernels exercise the real three-group optimizer with a small model.
    params, grads = _rate_test_tensors()
    steps = trainer.num_train_steps
    before = dataclasses.replace(direct.optimizer, use_syrk=False).build(steps)
    after = dataclasses.replace(reverse.optimizer, use_syrk=False).build(steps)
    saved = jax.lax.fori_loop(0, fork, lambda _, s: before.update(grads, s, params)[1], before.init(params))
    template = dict(step=jnp.asarray(0), opt_state=after.init(params))
    save_checkpoint(dict(step=saved.count, opt_state=saved), fork, trainer.load_checkpoint_path[-1])
    restored = _restore_state(trainer, template)["opt_state"]
    jax.tree.map(np.testing.assert_array_equal, restored, saved)
    for count in (fork, reverse.stop_step - 1):
        restored = jax.lax.fori_loop(restored.count, count + 1, lambda _, s: after.update(grads, s, params)[1], restored)
        assert int(restored.count) == count + 1
        assert float(restored.hyperparams["learning_rate"]) == pytest.approx(
            float(reverse.optimizer.lr_scheduler(steps)(count))
        )
        if count == fork:
            retry = f"{trainer.checkpointer.temporary_base_path}/step-{count + 1}"
            save_checkpoint(dict(step=restored.count, opt_state=restored), count + 1, retry)
            again = _restore_state(trainer, template)["opt_state"]
            jax.tree.map(np.testing.assert_array_equal, restored, again)
            restored = again


def test_reverse_split_cli_rejects_unmatched_layout_draws_and_budgets():
    flags = (
        "--size d1536 --mesh 4 4 --phase 65k --direct-from-4k --long-weight 16 --attention growing "
        "--from-direct-262k 32 --at-update 10 --at-update 20 --at-update 41 --updates 82 "
        "--wandb-mode offline --version 2026.12.23"
    ).split()
    runner = CliRunner()
    plan = runner.invoke(train.main, flags, catch_exceptions=False)
    assert plan.exit_code == 0 and REVERSE_PILOTS["d1536"] in plan.output
    for change in ("--from-direct-262k 64", "--resume-control", "--mesh 4 1", "--data-seed 262144", "--updates 83"):
        with pytest.raises(ValueError, match="--from-direct-262k"):
            runner.invoke(train.main, [*flags, *change.split()], catch_exceptions=False)


@pytest.fixture
def d2048_gb200(tmp_path, sample, monkeypatch):
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path))
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))

    def build(phase, updates, *, attention=train.Attention.GROWING, **options):
        step = train.pilot(
            "d2048",
            phase=phase,
            accelerator=train.Accelerator.GB200,
            updates=updates,
            mix=train.LongMix(16.0),
            attention=attention,
            version="2026.12.23",
            wandb_mode="offline",
            **options,
        )
        assert step.deps[0].read_only
        return materialized_config(step, str(tmp_path))

    return build


def test_d2048_262k_restores_the_staged_parent_even_if_direct_65k_ends_at_the_same_step(d2048_gb200):
    staged = d2048_gb200(
        "65k",
        2048,
        from_16k=train.Handoff16K(4.0, 2048, (8, 32, 128, 256, 512, 1024)),
        at_update=(8, 32, 64, 128, 256, 1024),
        continue_after=(512,),
    )
    first = (8, 32, 64, 128, 256, 384, 512, 768, 1024, 1466, 1536, 1594, 1850)
    direct = d2048_gb200(
        "65k",
        4096,
        direct_from_4k=True,
        at_update=(*first, 2048, 2176, 2304, 2362, 2560, 3072, 3386, 3584),
        continue_after=(2048,),
    )
    assert staged.stop_step == direct.stop_step == 224_884
    assert "gb200-from512-6cf90148/" in staged.trainer.trainer.checkpointer.base_path
    assert "gb200-b696bd7f/" in direct.trainer.trainer.load_checkpoint_path[-1]
    assert "gb200-from2048-8d8ebbf4/" in direct.trainer.trainer.checkpointer.base_path

    child = d2048_gb200("262k", 32, attention=train.Attention.INHERIT, from_65k_16g=True)
    parallel = d2048_gb200("262k", 32, attention=train.Attention.INHERIT, from_direct_65k=True)
    assert parallel.data == child.data and parallel.optimizer == child.optimizer and parallel.model == child.model
    assert parallel.trainer.trainer.checkpointer.base_path != child.trainer.trainer.checkpointer.base_path
    assert child.model == dataclasses.replace(staged.model, max_seq_len=262_144)
    assert child.trainer.data_seed != staged.trainer.data_seed
    trainer = child.trainer.trainer
    source = f"{staged.trainer.trainer.checkpointer.base_path}/step-224884"
    assert trainer.load_checkpoint_path[-1] == source
    save_checkpoint(_checkpoint_state(224_884), 224_884, f"{direct.trainer.trainer.checkpointer.base_path}/step-224884")
    assert int(_restore_state(parallel.trainer.trainer)["step"]) == 224_884
    with pytest.raises(FileNotFoundError):
        _restore_state(trainer)
    save_checkpoint(_checkpoint_state(224_884), 224_884, source)
    assert int(_restore_state(trainer)["opt_state"]["moment"]) == 449_768
    save_checkpoint(_checkpoint_state(224_892), 224_892, f"{trainer.checkpointer.base_path}/step-224892")
    assert int(_restore_state(trainer)["step"]) == 224_892


def test_d2048_262k_keeps_the_original_clock_on_ep2_cp4_through_resume(d2048_gb200):
    def branch(updates, *, attention=train.Attention.INHERIT, **options):
        return d2048_gb200("262k", updates, attention=attention, from_65k_16g=True, at_update=(8, 16), **options)

    child = branch(32)
    trainer = child.trainer.trainer
    original = d2048_gb200(
        "262k", 128, attention=train.Attention.INHERIT, from_65k_16g=True, at_update=(8, 16, 64), continue_after=(32,)
    )
    assert f"/{matched_exposure.DEFAULT}/" in trainer.checkpointer.base_path
    assert f"/{matched_exposure.CONTINUATION}/" in original.trainer.trainer.checkpointer.base_path
    standard = branch(32, attention=train.Attention.STANDARD)
    growing = branch(32, attention=train.Attention.GROWING)
    resumed = branch(1833, continue_after=(32,))
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{trainer.checkpointer.base_path}/step-224916"
    assert child.data.mixture_start_step == 224_884
    assert child.trainer.data_seed == resumed.trainer.data_seed == 262_144
    assert trainer.num_train_steps == 220_788 and child.stop_step == 224_916 and resumed.stop_step == 226_717
    assert child.data == resumed.data == standard.data == growing.data
    assert child.optimizer == resumed.optimizer == standard.optimizer == growing.optimizer
    rate = child.optimizer.lr_scheduler(trainer.num_train_steps)
    for step in (224_884, 224_916, 226_717):
        expected = 0.05 - 0.04 * (step - 220_788) / (297_696 - 220_788)
        assert float(rate(step)) / child.optimizer.learning_rate == pytest.approx(expected)
    model, _ = stage_model_and_checkpoint("d2048", "ctx262k")
    assert standard.model == model
    assert growing.model == inference_attention(model, qk_mult=1.66, log_scale=LogScaling(65_536, 0.2, 1.0))
    assert (
        child.model == resumed.model == inference_attention(model, qk_mult=1.48, log_scale=LogScaling(16_384, 0.2, 1.0))
    )
    assert len({arm.trainer.trainer.checkpointer.base_path for arm in (child, growing, standard)}) == 3

    assert child.resources.replicas == 16 and child.processes_per_task == 4
    assert trainer.train_batch_size == 16
    assert compact_grug_mesh_shape(
        process_count=child.resources.replicas * child.processes_per_task,
        local_device_count=1,
        replica_axis_size=child.trainer.replica_axis_size,
        expert_axis_size=child.trainer.expert_axis_size,
        context_axis_size=child.trainer.context_axis_size,
        model_axis_size=1,
    ) == (8, 1, 2, 4, 1)
    with pytest.raises(ValueError, match="1 to 1833 updates"):
        branch(1834)
    with pytest.raises(ValueError, match="32 batch shards"):
        branch(32, mesh=train.Layout(16, 4))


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


def test_continuation_finds_existing_gb200_pilot_and_saves_at_absolute_steps(tmp_path, sample):
    step = train.pilot(
        "d2048",
        phase="16k",
        accelerator=train.Accelerator.GB200,
        updates=2048,
        continue_after=(256,),
        at_update=(8, 32, 128, 512, 1024),
        mix=train.LongMix(1.0),
        version="2026.12.23",
        wandb_mode="offline",
    )
    config = materialized_config(step, str(tmp_path))
    trainer = config.trainer.trainer
    parent = tmp_path / "grug/cg169-d2048-16k-x1-256-gb200-4b5203ca/2026.12.23"
    assert trainer.checkpoint_search_paths(trainer.id)[-1] == str(parent / "checkpoints/step-221044")
    assert step.deps[0].read_only
    assert config.data.mixture_start_step == trainer.num_train_steps == 220_788
    checkpointer = trainer.checkpointer.create(trainer.id)
    tree = {"x": jax.numpy.zeros(2)}
    for current in range(221_045, config.stop_step + 1):
        checkpointer.on_step(tree=tree, step=current)
    checkpointer.save_final_checkpoint(tree=tree, step=config.stop_step)
    checkpoints = discover_checkpoint_candidates(trainer.checkpointer.base_path)
    assert sorted(c.step for c in checkpoints) == [221_300, 221_812, 222_836]


def test_lr_multiplier_applies_to_restored_moments_at_the_original_clock(tmp_path, sample):
    def config_for(multiplier):
        step = train.pilot(
            "d512",
            phase="16k",
            updates=256,
            at_update=(8, 32, 128),
            mix=train.LongMix(16.0),
            lr_multiplier=multiplier,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control = config_for(1.0)
    scaled = config_for(2.0)
    base = control.trainer.trainer
    trial = scaled.trainer.trainer
    assert base.load_checkpoint_path[-1] == trial.load_checkpoint_path[-1]
    assert base.checkpointer.base_path != trial.checkpointer.base_path
    assert base.checkpointer.keep == trial.checkpointer.keep
    assert control.data == scaled.data
    assert control.stop_step == scaled.stop_step == 4_186
    assert base.num_train_steps == trial.num_train_steps == 3_930

    # Accumulate nonzero Adam moments through the 4K handoff using a tiny embedding.
    params = {"token_embed": jax.numpy.ones((2, 2))}
    original = control.optimizer.build(base.num_train_steps)
    faster = scaled.optimizer.build(trial.num_train_steps)
    state = jax.lax.fori_loop(
        0, base.num_train_steps, lambda _, s: original.update(params, s, params)[1], original.init(params)
    )
    updates, regular = original.update(params, state, params)
    doubled, resumed = faster.update(params, state, params)
    assert int(regular.count) == int(resumed.count) == 3_931
    jax.tree.map(np.testing.assert_array_equal, regular.inner_state, resumed.inner_state)
    np.testing.assert_allclose(doubled["token_embed"], 2 * updates["token_embed"])
    assert float(resumed.hyperparams["learning_rate"]) == pytest.approx(0.10 * control.optimizer.learning_rate)
    assert float(resumed.hyperparams["adam_lr"]) == pytest.approx(0.10 * control.optimizer.adam_lr)


@pytest.mark.parametrize(
    ("size", "original", "start", "decay", "stop", "child"),
    [
        ("d768", "f72c2318", 11_420, Cooldown(512, 64, 0.0155), None, "177bf895"),
        ("d1024", "c986e1cf", 30_552, Cooldown(512, 64, 0.0155), None, "34d9c64f"),
        ("d1536", "n4cp4-0ac666d2", 90_767, Cooldown(512, 64, 0.0155), None, "ba9e81e4"),
        ("d2048", "gb200-b696bd7f", 220_788, Cooldown(1850, 192, 0.0155), None, "b7c950f1"),
        ("d768", "f72c2318", 11_420, Cooldown(64, 16, 0.0155), 128, "1f69d044"),
        ("d1024", "c986e1cf", 30_552, Cooldown(128, 32, 0.0155), 256, "fb8f3edf"),
    ],
)
@pytest.mark.usefixtures("sample")
def test_cooldown_cli_restores_the_saved_direct_parent_and_cools_both_schedules(
    tmp_path, size, original, start, decay, stop, child
):
    saves = (8, 32, 64, 128, 256, 384, 512)
    updates = 768
    if size == "d2048":
        saves += (768, 1024, 1466, 1536, 1594, 1850)
        updates = 2048
    recipe = dict(
        phase="65k",
        updates=updates,
        at_update=saves,
        mix=train.LongMix(16.0),
        direct_from_4k=True,
        attention=train.Attention.GROWING,
        version="2026.12.23",
        wandb_mode="offline",
        mesh=train.Layout(4, 4) if size == "d1536" else None,
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
    )
    parent = train.pilot(size, **recipe)
    assert parent.name == f"grug/cg169-{size}-65k-x16-{updates}-direct4k-growing-{original}"
    branch = train.pilot(size, **recipe, cooldown=decay, cool_to_update=stop)
    assert f"-x16-{stop or updates}-direct4k-growing" in branch.name
    assert branch.name.endswith(f"-cool{decay.duration}-from{decay.restore_update}-{child}")
    assert branch.deps[0].read_only
    plain = materialized_config(parent, str(tmp_path))
    cooled = materialized_config(branch, str(tmp_path))
    trainer = cooled.trainer.trainer
    source = f"{parent.name}/2026.12.23/checkpoints/step-{start + decay.restore_update}"
    assert trainer.checkpoint_search_paths(trainer.id)[-1] == str(tmp_path / source)
    assert trainer.num_train_steps == cooled.data.mixture_start_step == start
    assert plain.stop_step == start + updates
    assert cooled.stop_step == start + (stop or updates)
    assert cooled.model == plain.model and cooled.data == plain.data
    assert cooled.trainer.data_seed == plain.trainer.data_seed
    flags = (
        f"--size {size} --version 2026.12.23 --phase 65k --updates {updates} --long-weight 16 "
        f"--wandb-mode offline --direct-from-4k --attention growing --cooldown {decay.restore_update} "
        f"{decay.duration} .0155"
    ).split()
    for saved in saves:
        flags.extend(["--at-update", str(saved)])
    if stop is not None:
        flags.extend(["--cool-to-update", str(stop)])
    if size == "d1536":
        flags.extend(["--mesh", "4", "4"])
    if size == "d2048":
        flags.extend(["--accelerator", "GB200"])
    plan = CliRunner().invoke(train.main, flags, catch_exceptions=False)
    assert plan.exit_code == 0 and f"{branch.name}@2026.12.23" in plan.output
    assert f"Start at {train.PUBLISHED_PREFIX}/{source}\n" in plan.output
    tokens = (cooled.stop_step - start - decay.restore_update) * 4_194_304
    assert f"Train {tokens:,} tokens" in plan.output
    assert f"Permanent steps [{cooled.stop_step}]" in plan.output

    first = cooled.stop_step - decay.duration
    for override in (None, plain.optimizer.adam_lr):
        ordinary = plain.optimizer.lr_scheduler(start, override)
        schedule = cooled.optimizer.lr_scheduler(start, override)
        peak = plain.optimizer.learning_rate if override is None else override
        prefix = jnp.arange(start, first + 1)
        np.testing.assert_array_equal(jax.vmap(schedule)(prefix), jax.vmap(ordinary)(prefix))
        expected = np.linspace(float(ordinary(first)), peak * decay.terminal_ratio, decay.duration)
        # Interpolate in FP64 for comparison with the FP32 Optax schedule.
        np.testing.assert_allclose(jax.vmap(schedule)(jnp.arange(first, cooled.stop_step)), expected, rtol=3e-7)
        assert float(schedule(cooled.stop_step)) == float(schedule(cooled.stop_step - 1))


def test_cooldown_identity_tracks_the_parent_save_and_terminal_schedule():
    def branch(decay, *, saves=(32, 64), direct=True, stop=None):
        return train.pilot(
            "d768",
            phase="65k",
            updates=128,
            at_update=saves,
            mix=train.LongMix(16.0),
            direct_from_4k=direct,
            cooldown=decay,
            cool_to_update=stop,
            version="dev",
        )

    decay = Cooldown(64, 64, 0.0155)
    arms = [
        branch(decay),
        branch(dataclasses.replace(decay, restore_update=32)),
        branch(dataclasses.replace(decay, terminal_ratio=0.01)),
        branch(dataclasses.replace(decay, duration=32)),
        branch(dataclasses.replace(decay, duration=32), stop=96),
        branch(dataclasses.replace(decay, duration=32), stop=112),
        branch(decay, saves=(8, 32, 64)),
    ]
    assert len({arm.name for arm in arms}) == len(arms)
    assert len({arm.deps[0].name for arm in arms}) == 2
    with pytest.raises(ValueError, match="--at-update"):
        branch(decay, saves=(32,))
    with pytest.raises(ValueError, match="--cooldown"):
        branch(None, stop=96)
    with pytest.raises(ValueError, match="--cool-to-update"):
        branch(decay, stop=129)
    with pytest.raises(ValueError, match="restore"):
        branch(decay, stop=96)
    with pytest.raises(ValueError, match="--direct-from-4k"):
        branch(decay, direct=False)
    with pytest.raises(ValueError, match="restore"):
        branch(dataclasses.replace(decay, duration=65))
    with pytest.raises(ValueError, match="terminal ratio"):
        branch(dataclasses.replace(decay, terminal_ratio=0.05))


@pytest.mark.parametrize(
    ("size", "start", "restore", "stop", "original"),
    [
        ("d768", 11_420, 128, 256, "f72c2318"),
        ("d1024", 30_552, 128, 256, "c986e1cf"),
        ("d1024", 30_552, 384, 768, "c986e1cf"),
        ("d1536", 90_767, 256, 512, "n4cp4-0ac666d2"),
        ("d1536", 90_767, 1024, 2048, "n4cp4-from768-28e69004"),
        ("d2048", 220_788, 4096, 6144, "gb200-from2048-8d8ebbf4"),
    ],
)
@pytest.mark.usefixtures("sample")
def test_curriculum_cli_uses_the_original_saved_control_and_its_optimizer_clock(
    tmp_path, size, start, restore, stop, original
):
    saves = (8, 32, 64, 128, 256, 384, 512)
    endpoints = ()
    updates = 768
    if size == "d1536" and restore == 1024:
        saves += (1024, 1280, 1536, 1664, 1792, 2048, 2304)
        endpoints = (768,)
        updates = 2560
    if size == "d2048":
        saves += (768, 1024, 1466, 1536, 1594, 1850, 2176, 2304, 2362, 2560, 3072, 3386, 3584)
        saves += tuple(range(4352, 6144, 256))
        endpoints = (2048, 4096)
        updates = 6144
    recipe = dict(
        phase="65k",
        updates=updates,
        at_update=saves,
        continue_after=endpoints,
        mix=train.LongMix(16.0),
        direct_from_4k=True,
        attention=train.Attention.GROWING,
        version="2026.12.23",
        wandb_mode="offline",
        mesh=train.Layout(4, 4) if size == "d1536" else None,
        accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
    )
    control = train.pilot(size, **recipe)
    plain = materialized_config(control, str(tmp_path))
    paths = {plain.trainer.trainer.checkpointer.base_path}
    for order in train.Order:
        spec = train.Curriculum(order, restore, stop)
        branch = train.pilot(size, curriculum=spec, **recipe)
        config = materialized_config(branch, str(tmp_path))
        trainer = config.trainer.trainer
        parent = branch.deps[0]
        assert parent.read_only and parent.name.endswith(original)
        assert trainer.load_checkpoint_path[-1] == str(
            tmp_path / parent.name / "2026.12.23" / f"checkpoints/step-{start + restore}"
        )
        assert config.optimizer == plain.optimizer and config.model == plain.model
        assert trainer.num_train_steps == config.data.mixture_start_step == start
        assert config.trainer.data_seed == plain.trainer.data_seed == train.HANDOFF_DATA_SEED
        assert config.stop_step == start + stop
        assert trainer.checkpointer.base_path not in paths
        paths.add(trainer.checkpointer.base_path)
        if size in ("d768", "d1024"):
            flags = (
                f"--size {size} --version 2026.12.23 --phase 65k --updates {updates} --long-weight 16 "
                f"--wandb-mode offline --direct-from-4k --attention growing --curriculum {order} {restore} {stop}"
            ).split()
            for saved in saves:
                flags.extend(["--at-update", str(saved)])
            plan = CliRunner().invoke(train.main, flags, catch_exceptions=False)
            assert plan.exit_code == 0 and f"{branch.name}@2026.12.23" in plan.output


def test_curriculum_restores_exact_intermediate_state_and_prefers_a_later_retry(tmp_path, sample, monkeypatch):
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))
    recipe = dict(
        phase="65k",
        updates=8,
        at_update=(2, 4),
        mix=train.LongMix(16.0),
        direct_from_4k=True,
        attention=train.Attention.GROWING,
        version="dev",
        wandb_mode="offline",
    )
    spec = train.Curriculum(train.Order.LONG_FIRST, 2, 6)
    parent = materialized_config(train.pilot("d1024", **recipe), str(tmp_path))
    branch = materialized_config(train.pilot("d1024", curriculum=spec, **recipe), str(tmp_path))
    trainer = branch.trainer.trainer
    root = parent.trainer.trainer.checkpointer.base_path
    fork = parent.data.mixture_start_step + spec.restore_update
    save_checkpoint(_checkpoint_state(parent.stop_step), parent.stop_step, f"{root}/step-{parent.stop_step}")
    with pytest.raises(FileNotFoundError):
        _restore_state(trainer)
    save_checkpoint(_checkpoint_state(fork), fork, f"{root}/step-{fork}")
    assert int(_restore_state(trainer)["opt_state"]["moment"]) == fork * 2
    retry = f"{trainer.checkpointer.temporary_base_path}/step-{fork + 1}"
    save_checkpoint(_checkpoint_state(fork + 1), fork + 1, retry)
    assert int(_restore_state(trainer)["step"]) == fork + 1

    # A small real cache checks that the training reader reorders, including on a resumed partial fetch.
    def read(config, positions):
        cell = "c00q3"
        data = dataclasses.replace(
            config.data,
            tokenizer=sample,
            components={cell: dataclasses.replace(config.data.components[cell], long_weight=1.0)},
            train_weights=[(0, {cell: 1.0})],
            mixture_block_size=32,
            target_budget=None,
            experiment_budget=None,
        )
        schedule = trainer.batch_schedule
        mix = build_train_dataset(
            data, max_seq_len=65_536, batch_schedule=schedule, key=jax.random.PRNGKey(config.trainer.data_seed)
        )
        offset = schedule.global_data_offset_by_step(fork)
        examples = mix.as_sync_dataset().get_batch([offset + i for i in positions])
        return [int(ex.tokens[0]) for ex in examples]

    assert Counter(read(parent, range(128))) == {10: 64, 20: 64}
    early = read(branch, range(128))
    assert Counter(early) == {10: 51, 20: 77}
    assert read(branch, range(64, 128)) == early[64:]
    assert Counter(read(branch, range(128, 256))) == {10: 77, 20: 51}
    with pytest.raises(ValueError, match="last control segment"):
        train.pilot(
            "d1024",
            curriculum=dataclasses.replace(spec, restore_update=4, stop_update=8),
            **(recipe | {"continue_after": (6,)}),
        )


def _rate_test_tensors():
    matrix = jax.numpy.linspace(-0.015, 0.017, 12).reshape(3, 4)
    params = {
        "token_embed": matrix,
        "output_proj": matrix,
        "attn": {"w_q": matrix, "attn_gate": matrix},
        "rms_attn": {"weight": matrix[0]},
        "sconv_k": {"weight": matrix},
        "mlp": {
            "router": matrix,
            "shared": {"w_up": matrix},
            "expert_mlp": {name: matrix.reshape(1, 2, 2, 3) for name in ("w_up", "w_gate", "w_down")},
        },
    }
    grads = jax.tree.map(lambda p: jax.numpy.sin(100 * p + 0.3), params)
    return params, grads


@pytest.mark.usefixtures("sample")
def test_phase_rates_act_on_the_correct_tensors_with_existing_moments(tmp_path):
    def optimizer(**multipliers):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=128,
            direct_from_4k=True,
            mix=train.LongMix(4.0),
            gram_product=train.GramProduct.DENSE,
            version="dev",
            wandb_mode="offline",
            **multipliers,
        )
        config = materialized_config(step, str(tmp_path))
        return config.optimizer.build(config.trainer.trainer.num_train_steps)

    control = optimizer()
    half = optimizer(lr_multiplier=0.5)
    # Restore the full rate on expert banks while reducing ordinary Adam to one eighth.
    treatment = optimizer(lr_multiplier=0.5, expert_bank_lr_multiplier=2.0, adam_lr_multiplier=0.25)
    params, grads = _rate_test_tensors()
    state = jax.lax.fori_loop(0, 11_420, lambda _, s: control.update(grads, s, params)[1], control.init(params))
    regular, expected = control.update(grads, state, params)
    slower, _ = half.update(grads, state, params)
    changed, resumed = treatment.update(grads, state, params)
    assert int(resumed.count) == 11_421
    assert jax.tree.structure(treatment.init(params)) == jax.tree.structure(state)
    jax.tree.map(np.testing.assert_array_equal, expected.inner_state, resumed.inner_state)
    for name, bank in changed["mlp"]["expert_mlp"].items():
        np.testing.assert_array_equal(bank, regular["mlp"]["expert_mlp"][name])
        assert np.any(bank != slower["mlp"]["expert_mlp"][name])
    np.testing.assert_allclose(changed["token_embed"], regular["token_embed"] / 8)
    for key, leaf in (("attn", "attn_gate"), ("mlp", "router"), ("rms_attn", "weight"), ("sconv_k", "weight")):
        np.testing.assert_allclose(changed[key][leaf], regular[key][leaf] / 8)
    np.testing.assert_array_equal(changed["attn"]["w_q"], slower["attn"]["w_q"])
    np.testing.assert_array_equal(changed["mlp"]["shared"]["w_up"], slower["mlp"]["shared"]["w_up"])
    np.testing.assert_array_equal(changed["output_proj"], slower["output_proj"])
    assert np.any(changed["output_proj"] != regular["output_proj"])


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize("direct", [True, False])
def test_receiver_capacity_preserves_transport_and_restores_the_right_pilot(tmp_path, direct):
    def build(capacity=None, *, after=()):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=256 if after else 128,
            at_update=(8, 32, 64),
            continue_after=after,
            direct_from_4k=direct,
            from_16k=None if direct else train.Handoff16K(4.0, 128, (8, 32, 64)),
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            version="2026.12.23",
            wandb_mode="offline",
            expert_capacity=capacity,
        )
        return materialized_config(step, str(tmp_path))

    control = build()
    assert build(1.15).trainer.trainer.checkpointer == control.trainer.trainer.checkpointer
    pilot, resumed = build(1.5), build(1.5, after=(128,))
    assert pilot.model == resumed.model == dataclasses.replace(control.model, capacity_factor=1.5)
    assert pilot.model.pooled_transport_capacity_factor == 1.15
    assert pilot.data == control.data == resumed.data
    assert pilot.optimizer == control.optimizer == resumed.optimizer
    assert pilot.trainer.trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
    root = pilot.trainer.trainer.checkpointer.base_path
    assert root != control.trainer.trainer.checkpointer.base_path
    assert root != build(1.35).trainer.trainer.checkpointer.base_path
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{root}/step-{pilot.stop_step}"

    def checkpoint(config):
        path = tmp_path / "score.jsonl"
        source = f"{config.trainer.trainer.checkpointer.base_path}/step-{config.stop_step}"
        path.write_text(json.dumps(dict(size="d768", stage="ctx65k", checkpoint=source)) + "\n")
        return horizon._checkpoint(path)

    first = checkpoint(pilot)
    last = checkpoint(resumed)
    assert first.transfer_recipe() == last.transfer_recipe() != checkpoint(control).transfer_recipe()
    assert (first.update, last.resumed_at, last.update) == (128, 128, 256)


def test_receiver_capacity_rejects_a_mesh_without_expert_parallelism():
    with pytest.raises(ValueError, match="expert parallelism"):
        train.pilot("d768", phase="262k", updates=16, mix=train.LongMix(16.0), expert_capacity=1.5, version="2026.12.23")


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize(("size", "heads", "direct"), [("d1024", 2, True), ("d2048", 4, False)])
def test_kv_expansion_resumes_its_own_artifact_and_keeps_the_original_parent(tmp_path, size, heads, direct):
    def build(expand, *, after=()):
        step = train.pilot(
            size,
            phase="65k",
            updates=256 if after else 128,
            at_update=(8, 32, 64),
            continue_after=after,
            direct_from_4k=direct,
            from_16k=None if direct else train.Handoff16K(4.0, 128, (8, 32, 64)),
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            expand_global_kv=expand,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control, split, resumed = build(False), build(True), build(True, after=(128,))
    assert split.model == resumed.model == dataclasses.replace(control.model, global_kv_heads=heads)
    assert split.data == resumed.data == control.data
    assert split.optimizer == resumed.optimizer == control.optimizer
    source = control.trainer.trainer.load_checkpoint_path[-1]
    handoff = split.trainer.checkpoint_handoff
    assert handoff.source_checkpoint == source == split.trainer.trainer.load_checkpoint_path[-1]
    assert handoff.source_step == split.stop_step - 128
    assert handoff == resumed.trainer.checkpoint_handoff
    root = split.trainer.trainer.checkpointer.base_path
    assert root != control.trainer.trainer.checkpointer.base_path
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{root}/step-{split.stop_step}"
    if direct:
        assert source == stage_model_and_checkpoint(size, "ctx4k")[1]


@pytest.mark.usefixtures("sample")
def test_auxiliary_arms_share_rows_and_resume_only_their_own_checkpoints(tmp_path):
    def build(distill=None, choice=None, *, after=()):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=256 if after else 128,
            at_update=(8, 32, 64, 128) if after else (8, 32, 64),
            continue_after=after,
            direct_from_4k=True,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            version="2026.12.23",
            wandb_mode="offline",
            distill=distill,
            choice=choice,
        )
        return materialized_config(step, str(tmp_path))

    control = build()
    paths = {control.trainer.trainer.checkpointer.base_path}
    arms = [(train.DistillObjective(mode), None) for mode in train.Distill]
    arms.extend((None, train.ChoiceObjective(mode)) for mode in train.Choice)
    for distill, choice in arms:
        objective = distill if distill is not None else choice
        pilot = build(distill, choice)
        resumed = build(distill, choice, after=(128,))
        assert pilot.data == control.data == resumed.data
        assert pilot.trainer.auxiliary_loss == resumed.trainer.auxiliary_loss == objective
        root = pilot.trainer.trainer.checkpointer.base_path
        assert pilot.trainer.trainer.load_checkpoint_path == [
            root,
            pilot.trainer.trainer.checkpointer.temporary_base_path,
            stage_model_and_checkpoint("d768", "ctx4k")[1],
        ]
        assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{root}/step-{pilot.stop_step}"
        assert root not in paths
        paths.add(root)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.usefixtures("sample")
def test_phase_optimizer_overrides_preserve_the_parent_and_resume_the_exact_recipe(tmp_path, direct):
    def build(*, after=(), **multipliers):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=384 if after else 128,
            at_update=(8, 32, 64, 256) if after else (8, 32, 64),
            continue_after=after,
            direct_from_4k=direct,
            from_16k=None if direct else train.Handoff16K(4.0, 128, (8, 32, 64)),
            mix=train.LongMix(4.0),
            attention=train.Attention.GROWING,
            version="2026.12.23",
            wandb_mode="offline",
            **multipliers,
        )
        return materialized_config(step, str(tmp_path))

    control = build()
    bank = build(expert_bank_lr_multiplier=0.25)
    slow = build(global_attention_lr_multiplier=0.5)
    fast = build(global_attention_lr_multiplier=2.0)
    fast_resume = build(global_attention_lr_multiplier=2.0, after=(128,))
    adam = build(adam_lr_multiplier=0.25)
    both = build(expert_bank_lr_multiplier=0.25, adam_lr_multiplier=0.25)
    frozen = build(router_bias=train.RouterBiasMode.FROZEN)
    frozen_resume = build(router_bias=train.RouterBiasMode.FROZEN, after=(128,))
    resumed = build(expert_bank_lr_multiplier=0.25, adam_lr_multiplier=0.25, after=(128,))
    source = control.trainer.trainer.load_checkpoint_path[-1]
    if direct:
        assert source == stage_model_and_checkpoint("d768", "ctx4k")[1]
        assert "cg169-d768-65k-x4-128-direct4k-growing-455bba8d/" in control.trainer.trainer.checkpointer.base_path
    else:
        assert source.endswith("cg169-d768-16k-x4-128-54fd1d59/2026.12.23/checkpoints/step-11548")
        assert "cg169-d768-65k-x4-128-p128-growing-4770c046/" in control.trainer.trainer.checkpointer.base_path
    pilots = (control, bank, adam, both, frozen, slow, fast)
    assert fast_resume.trainer.trainer.load_checkpoint_path[-1] == (
        f"{fast.trainer.trainer.checkpointer.base_path}/step-{fast.stop_step}"
    )
    assert fast_resume.data == fast.data == slow.data == control.data
    assert fast_resume.model == fast.model == slow.model == control.model
    assert (
        fast_resume.optimizer
        == fast.optimizer
        == dataclasses.replace(control.optimizer, global_attention_lr_multiplier=2.0)
    )
    assert slow.optimizer == dataclasses.replace(control.optimizer, global_attention_lr_multiplier=0.5)
    assert frozen.trainer.router_bias_mode == frozen_resume.trainer.router_bias_mode == train.RouterBiasMode.FROZEN
    assert control.trainer.router_bias_mode == train.RouterBiasMode.UPDATE
    assert frozen.optimizer == control.optimizer
    assert frozen.data == control.data == frozen_resume.data
    assert frozen_resume.trainer.trainer.load_checkpoint_path[-1] == (
        f"{frozen.trainer.trainer.checkpointer.base_path}/step-{frozen.stop_step}"
    )
    assert all(c.trainer.trainer.load_checkpoint_path[-1] == source for c in pilots)
    assert len({c.trainer.trainer.checkpointer.base_path for c in pilots}) == len(pilots)
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == (
        f"{both.trainer.trainer.checkpointer.base_path}/step-{both.stop_step}"
    )
    assert resumed.data == both.data == control.data
    assert (
        resumed.optimizer
        == both.optimizer
        == dataclasses.replace(control.optimizer, expert_bank_lr_multiplier=0.25, adam_lr=control.optimizer.adam_lr / 4)
    )
    for flag in ("expert_bank_lr_multiplier", "global_attention_lr_multiplier", "adam_lr_multiplier"):
        for value in (0.0, -1.0, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="finite and positive"):
                build(**{flag: value})


@pytest.mark.multidevice
@pytest.mark.timeout(180)
@pytest.mark.parametrize("multiplier", [0.5, 2.0])
def test_only_scanned_global_projections_follow_the_changed_muonh_rate(multiplier):
    # The five-layer model attends globally in layer 3 and again in the final incomplete group.
    cfg = dataclasses.replace(small_model(), num_layers=5, global_every=3, local_kv_heads=2, global_kv_heads=1)
    recipe = GrugMoeMuonHConfig(learning_rate=0.03125, adam_lr=0.004, warmup=0, use_syrk=False)
    treatment = dataclasses.replace(recipe, global_attention_lr_multiplier=multiplier)
    reference = dataclasses.replace(recipe, learning_rate=recipe.learning_rate * multiplier)

    @jax.jit
    def compare(params, state):
        grads = jax.tree.map(lambda w: jnp.sin(10 * w + 0.3), params)
        # Continue all three optimizers from the same nonzero momentum and schedule count.
        _, state = recipe.build(100).update(grads, state, params)
        return tuple(c.build(100).update(grads, state, params) for c in (recipe, treatment, reference))

    with use_cpu_devices(2), jax.set_mesh(compact_grug_mesh(expert_axis_size=2, replica_axis_size=1)):
        params = jax.jit(lambda key: Transformer.init(cfg, key=key))(jax.random.key(4))
        state = recipe.build(100).init(params)
        (baseline, expected_state), (changed, actual_state), (scaled, _) = compare(params, state)
        assert jax.tree.structure(actual_state) == jax.tree.structure(expected_state) == jax.tree.structure(state)
        for actual, expected in zip(jax.tree.leaves(actual_state), jax.tree.leaves(expected_state), strict=True):
            np.testing.assert_array_equal(actual, expected)

        projections = 0
        for (path, param), base, actual, ref in zip(
            jax.tree_util.tree_leaves_with_path(params),
            jax.tree.leaves(baseline),
            jax.tree.leaves(changed),
            jax.tree.leaves(scaled),
            strict=True,
        ):
            name = jax.tree_util.keystr(path)
            if not name.endswith((".attn.w_q", ".attn.w_k", ".attn.w_v", ".attn.w_o")):
                np.testing.assert_array_equal(actual, base, err_msg=name)
                continue
            projections += 1
            update = np.asarray(actual)
            np.testing.assert_array_equal(update[[0, 1, 3]], np.asarray(base)[[0, 1, 3]], err_msg=name)
            np.testing.assert_array_equal(update[[2, 4]], np.asarray(ref)[[2, 4]], err_msg=name)
            assert np.all(np.any(update[[2, 4]] != np.asarray(base)[[2, 4]], axis=(1, 2)))
            # A post-hoc multiple of the optimizer update would leave the original Frobenius sphere.
            before = np.linalg.norm(np.asarray(param, dtype=np.float64), axis=(1, 2))
            after = np.linalg.norm((np.asarray(param) + update).astype(np.float64), axis=(1, 2))
            np.testing.assert_allclose(after, before, rtol=2 * np.finfo(np.float32).eps, err_msg=name)
        assert projections == 4


def _checkpoint_state(step):
    return {"step": jax.numpy.asarray(step), "opt_state": {"moment": jax.numpy.asarray(step * 2)}}


def _restore_state(trainer, template=None):
    return restore_grug_state_from_checkpoint(
        _checkpoint_state(0) if template is None else template,
        checkpoint_search_paths=trainer.checkpoint_search_paths(trainer.id),
        load_checkpoint_setting=trainer.load_checkpoint,
        mesh=None,
        allow_partial=trainer.allow_partial_checkpoint,
    )


@pytest.mark.usefixtures("sample")
def test_cooldown_restores_real_optimizer_state_across_the_fork_and_mid_decay_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))

    def config(decay):
        step = train.pilot(
            "d768",
            phase="65k",
            direct_from_4k=True,
            updates=8,
            at_update=(2, 6),
            continue_after=(1,),
            cooldown=decay,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            gram_product=train.GramProduct.DENSE,
            version="dev",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    parent = config(None)
    decay = Cooldown(2, 4, 0.0155)
    branch = config(decay)
    trainer = branch.trainer.trainer
    start = trainer.num_train_steps
    fork = start + decay.restore_update
    params, grads = _rate_test_tensors()
    plain = parent.optimizer.build(start)
    cooled = branch.optimizer.build(start)
    # Independent terminal reference through Grug's constant extension. MuonH and AdamH retract
    # the weights after applying the rate, so their final updates need not scale linearly.
    terminal = dataclasses.replace(
        parent.optimizer,
        min_lr_ratio=decay.terminal_ratio,
        schedule_extension=dataclasses.replace(parent.optimizer.schedule_extension, final_lr_ratio=decay.terminal_ratio),
    ).build(start)
    saved = jax.lax.fori_loop(0, fork, lambda _, s: plain.update(grads, s, params)[1], plain.init(params))
    template = {"step": jnp.asarray(0), "opt_state": cooled.init(params)}
    assert jax.tree.map(lambda x: (x.shape, x.dtype), saved) == jax.tree.map(
        lambda x: (x.shape, x.dtype), template["opt_state"]
    )
    root = parent.trainer.trainer.checkpointer.base_path
    final = jax.lax.fori_loop(fork, parent.stop_step, lambda _, s: plain.update(grads, s, params)[1], saved)
    save_checkpoint({"step": final.count, "opt_state": final}, parent.stop_step, f"{root}/step-{parent.stop_step}")
    with pytest.raises(FileNotFoundError):
        _restore_state(trainer, template)
    save_checkpoint({"step": saved.count, "opt_state": saved}, fork, f"{root}/step-{fork}")
    state = _restore_state(trainer, template)["opt_state"]
    jax.tree.map(np.testing.assert_array_equal, state, saved)
    for count in range(fork, branch.stop_step):
        if count == branch.stop_step - 1:
            retry = f"{trainer.checkpointer.temporary_base_path}/step-{count}"
            save_checkpoint({"step": state.count, "opt_state": state}, count, retry)
            state = _restore_state(trainer, template)["opt_state"]
        assert int(state.count) == count
        ordinary, expected = plain.update(grads, state, params)
        actual, resumed = cooled.update(grads, state, params)
        jax.tree.map(np.testing.assert_array_equal, resumed.inner_state, expected.inner_state)
        if count <= branch.stop_step - decay.duration:
            jax.tree.map(np.testing.assert_array_equal, actual, ordinary)
        elif count == branch.stop_step - 1:
            target, _ = terminal.update(grads, state, params)
            jax.tree.map(np.testing.assert_array_equal, actual, target)
            assert all(np.any(a != b) for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(ordinary), strict=True))
        state = resumed


@pytest.mark.parametrize(("prior", "direct"), [((), False), ((2,), False), ((2,), True)])
def test_continuation_restores_final_state_and_data_offset_then_prefers_its_own_retry(
    tmp_path, sample, monkeypatch, prior, direct
):
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))

    def config_for(updates, saves, continue_after=()):
        step = train.pilot(
            "d768",
            phase="65k",
            updates=updates,
            at_update=saves,
            continue_after=continue_after,
            direct_from_4k=direct,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            data_seed=None if direct else 17,
            version="dev",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    parent = config_for(3, (1,), continue_after=prior)
    extended = config_for(8, (1, 6), continue_after=(*prior, 3))
    uninterrupted = config_for(8, (1, 3, 6))
    trainer = extended.trainer.trainer
    assert trainer.checkpointer.base_path != uninterrupted.trainer.trainer.checkpointer.base_path
    assert extended.stop_step == uninterrupted.stop_step
    assert extended.optimizer == uninterrupted.optimizer
    assert extended.model == uninterrupted.model
    assert extended.data == uninterrupted.data

    previous = parent.trainer.trainer
    checkpointer = previous.checkpointer.create(previous.id)
    checkpointer.save_final_checkpoint(tree=_checkpoint_state(parent.stop_step - 2), step=parent.stop_step - 2)
    with pytest.raises(FileNotFoundError):
        _restore_state(trainer)
    checkpointer.save_final_checkpoint(tree=_checkpoint_state(parent.stop_step), step=parent.stop_step)
    restored = _restore_state(trainer)
    assert int(restored["opt_state"]["moment"]) == parent.stop_step * 2

    def next_rows(config, step):
        # The tiny 65K fixture has fewer rows than the production simulated-epoch divisor.
        data = dataclasses.replace(config.data, target_budget=None, experiment_budget=None)
        key = jax.random.PRNGKey(config.trainer.data_seed)
        return _sample_tokens(dataclasses.replace(config, data=data), sample, step, key)

    expected = next_rows(uninterrupted, parent.stop_step)
    assert next_rows(extended, int(restored["step"])) == expected
    assert expected != next_rows(parent, parent.data.mixture_start_step)
    retry_step = parent.stop_step + 1
    save_checkpoint(
        _checkpoint_state(retry_step), retry_step, f"{trainer.checkpointer.temporary_base_path}/step-{retry_step}"
    )
    assert int(_restore_state(trainer)["step"]) == retry_step


@pytest.mark.parametrize(
    ("size", "attention"),
    [("d512", train.Attention.STANDARD), ("d768", train.Attention.GROWING), ("d2048", train.Attention.EARLY)],
)
def test_direct_65k_matches_staged_token_budget_decay_and_initial_shuffle(size, attention, tmp_path, sample):
    source = train.Handoff16K(4.0, updates=128, at_update=(8, 32, 64))

    def build(phase, updates, *, direct=False, handoff=None):
        step = train.pilot(
            size,
            phase=phase,
            updates=updates,
            at_update=source.at_update,
            from_16k=handoff,
            direct_from_4k=direct,
            accelerator=train.Accelerator.GB200 if size == "d2048" else train.Accelerator.H100,
            mix=train.LongMix(source.long_weight),
            attention=attention if phase == "65k" else train.Attention.STANDARD,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    parent = build("16k", source.updates)
    staged = build("65k", 128, handoff=source)
    direct = build("65k", 256, direct=True)
    trainer = direct.trainer.trainer
    assert trainer.load_checkpoint and trainer.load_checkpoint_path[-1] == stage_model_and_checkpoint(size, "ctx4k")[1]
    assert staged.trainer.trainer.load_checkpoint_path[-1] == (
        f"{parent.trainer.trainer.checkpointer.base_path}/step-{parent.stop_step}"
    )
    start = trainer.num_train_steps
    assert direct.data.mixture_start_step == start
    assert staged.data.mixture_start_step == parent.stop_step == start + 128
    assert direct.stop_step == staged.stop_step == start + 256
    assert direct.model == staged.model
    assert trainer.train_batch_size * direct.model.max_seq_len == (
        parent.trainer.trainer.train_batch_size * parent.model.max_seq_len
    )
    assert direct.optimizer == staged.optimizer == parent.optimizer
    rate = direct.optimizer.lr_scheduler(start)
    assert float(rate(start)) / direct.optimizer.learning_rate == pytest.approx(0.05)
    assert direct.trainer.data_seed == staged.trainer.data_seed == train.HANDOFF_DATA_SEED
    assert direct.data == dataclasses.replace(staged.data, mixture_start_step=start)

    assert _initial_rows(direct, sample) == _initial_rows(staged, sample)
    with pytest.raises(ValueError, match="--direct-from-4k"):
        build("65k", 128, direct=True, handoff=source)
    with pytest.raises(ValueError, match="--direct-from-4k"):
        build("16k", 128, direct=True)


@pytest.mark.usefixtures("sample")
def test_direct_query_gate_resumes_each_sign_and_matches_the_evaluator(tmp_path):
    def build(scale, *, resume=False):
        step = train.pilot(
            "d768",
            phase="65k",
            direct_from_4k=True,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            query_gate_scale=scale,
            updates=1024 if resume else 768,
            continue_after=(768,) if resume else (),
            at_update=(8, 32, 64, 128, 256, 384, 512),
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    baseline = build(0.0)
    # The saved control must stay discoverable by the original continuation command.
    path = baseline.trainer.trainer.checkpointer.base_path
    assert "cg169-d768-65k-x16-768-direct4k-growing-f72c2318/" in path
    assert "query_gate" not in canonical_json(baseline.model)
    paths = set()
    identities = set()
    model, _ = stage_model_and_checkpoint("d768", "ctx65k")
    scoring_args = "--size d768 --stage ctx65k --corpus test --out scores --qk 1.48 --log-scale 16384 .2 1".split()
    for scale in (0.0, 0.1, -0.1):
        config = build(scale) if scale else baseline
        trainer = config.trainer.trainer
        paths.add(trainer.checkpointer.base_path)
        resumed = build(scale, resume=True)
        assert (
            resumed.trainer.trainer.load_checkpoint_path[-1]
            == f"{trainer.checkpointer.base_path}/step-{config.stop_step}"
        )
        assert config.data == baseline.data and config.optimizer == baseline.optimizer
        args = parse_measure_args([*scoring_args, "--query-gate-scale", str(scale)])
        scoring = inference_attention(
            model, qk_mult=args.qk, log_scale=args.log_scale, query_gate_scale=args.query_gate_scale
        )
        assert scoring == config.model
        gate = scoring.query_gate
        identities.add(attention_settings(query_gate_metadata(gate) if gate else {}))

    assert len(paths) == len(identities) == 3


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize(
    ("size", "first", "middle", "last", "saves", "existing"),
    [
        ("d768", 128, 384, 534, (8, 32, 64, 256, 512), "cg169-d768-65k-x16-384-growing-from128-adf862dd"),
        ("d1024", 128, 1024, 1429, (8, 32, 64, 256, 512, 1280), "cg169-d1024-65k-x16-1024-growing-from128-0c8289fc"),
        (
            "d2048",
            512,
            2048,
            4096,
            (8, 32, 64, 128, 256, 1024, 3072),
            "cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb",
        ),
    ],
)
def test_nested_continuation_recovers_existing_artifacts_and_keeps_future_saves(
    tmp_path, size, first, middle, last, saves, existing
):
    large = size == "d2048"

    def config(end, prior):
        step = train.pilot(
            size,
            phase="65k",
            updates=end,
            at_update=tuple(n for n in saves if n < end),
            continue_after=prior,
            from_16k=train.Handoff16K(4.0, 2048, (8, 32, 128, 256, 512, 1024)) if large else None,
            accelerator=train.Accelerator.GB200 if large else train.Accelerator.H100,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    parent = config(middle, (first,))
    resumed = config(last, (first, middle))
    uninterrupted = config(last, ())
    trainer = resumed.trainer.trainer
    assert trainer.load_checkpoint_path[-1] == f"{parent.trainer.trainer.checkpointer.base_path}/step-{parent.stop_step}"
    known = parent if large else resumed
    assert f"/{existing}/2026.12.23/checkpoints/" in known.trainer.trainer.load_checkpoint_path[-1]
    assert resumed.data == uninterrupted.data
    assert resumed.optimizer == uninterrupted.optimizer
    assert resumed.trainer.data_seed == uninterrupted.trainer.data_seed
    assert resumed.stop_step == uninterrupted.stop_step
    assert f"-from{middle}-" in trainer.checkpointer.base_path
    save = resumed.data.mixture_start_step + saves[-1]
    assert trainer.checkpointer.keep == [{"every": save, "until": save}]


@pytest.mark.usefixtures("sample")
def test_full_d512_phase_handoff_matches_resumed_parent(tmp_path):
    source = train.Handoff16K(4.0, updates=1153, at_update=(8, 32, 128, 512, 1024), continue_after=(256,))
    step = train.pilot(
        "d512",
        phase="65k",
        updates=184,
        at_update=(8, 32, 64, 128),
        from_16k=source,
        mix=train.LongMix(4.0),
        version="2026.12.23",
        wandb_mode="offline",
    )
    config = materialized_config(step, str(tmp_path))
    assert config.trainer.trainer.load_checkpoint_path[-1].endswith(
        "cg169-d512-16k-x4-1153-from256-4824810c/2026.12.23/checkpoints/step-5083"
    )
    assert config.data.mixture_start_step == 5083
    assert config.stop_step == 5267
    assert config.model == stage_model_and_checkpoint("d512", "ctx65k")[0]


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize(("size", "base"), [("d768", 11_420), ("d1024", 30_552)])
def test_saved_16k_handoff_restores_the_exact_parent_step_then_resumes_65k(size, base, tmp_path, monkeypatch):
    monkeypatch.setenv("MARIN_TEMP_PREFIX", str(tmp_path / "scratch"))
    source = train.Handoff16K(4.0, 256, (8, 32, 128), restore_update=128)
    recipe = dict(mix=train.LongMix(4.0), version="2026.12.23", wandb_mode="offline")
    parent = train.pilot(size, phase="16k", updates=source.updates, at_update=source.at_update, **recipe)
    parent_config = materialized_config(parent, str(tmp_path))

    def branch(handoff, after=()):
        return train.pilot(
            size,
            phase="65k",
            updates=384 if after else 128,
            at_update=(8, 32, 64, 256) if after else (8, 32, 64),
            continue_after=after,
            attention=train.Attention.GROWING,
            from_16k=handoff,
            **recipe,
        )

    child = branch(source)
    assert child.deps[0].read_only
    assert child.deps[0].name == parent.name == f"grug/cg169-{size}-16k-x4-256-951ae02a"
    assert "-p128-" in child.name
    assert child.name != branch(train.Handoff16K(4.0, 128, (8, 32, 64))).name
    config = materialized_config(child, str(tmp_path))
    resumed = materialized_config(branch(source, after=(128,)), str(tmp_path))
    trainer = config.trainer.trainer
    assert trainer.num_train_steps == base
    assert config.data.mixture_start_step == base + 128
    assert config.stop_step == parent_config.stop_step == base + 256
    assert config.optimizer == parent_config.optimizer == resumed.optimizer
    assert resumed.data == config.data
    assert resumed.trainer.data_seed == config.trainer.data_seed == train.HANDOFF_DATA_SEED
    assert resumed.trainer.trainer.load_checkpoint_path[-1] == f"{trainer.checkpointer.base_path}/step-{base + 256}"
    assert resumed.stop_step == base + 512

    root = parent_config.trainer.trainer.checkpointer.base_path
    save_checkpoint(_checkpoint_state(base + 256), base + 256, f"{root}/step-{base + 256}")
    with pytest.raises(FileNotFoundError):
        _restore_state(trainer)
    save_checkpoint(_checkpoint_state(base + 128), base + 128, f"{root}/step-{base + 128}")
    restored = _restore_state(trainer)
    assert int(restored["step"]) == base + 128
    assert int(restored["opt_state"]["moment"]) == (base + 128) * 2


def test_16k_restore_update_only_accepts_saves_in_the_final_segment():
    source = train.Handoff16K(4.0, 256, (8, 32, 128), continue_after=(64,))

    def branch(restore):
        return train.pilot(
            "d768",
            phase="65k",
            updates=128,
            mix=train.LongMix(4.0),
            from_16k=dataclasses.replace(source, restore_update=restore),
            version="2026.12.23",
            wandb_mode="offline",
        )

    assert branch(256).name == branch(None).name
    assert "-256-from64-" in branch(128).deps[0].name
    for update in (8, 64, 96, 257):
        with pytest.raises(ValueError, match="final 16K segment"):
            branch(update)


@pytest.mark.parametrize(("previous", "multiplier"), [((), 1.0), ((256,), 1.0), ((128, 256), 1.0), ((), 0.31648)])
def test_d2048_65k_branches_share_16k_state_schedule_and_fresh_stream(previous, multiplier, tmp_path, sample):
    source = train.Handoff16K(4.0, updates=2048, at_update=(8, 32, 128, 256, 512, 1024), continue_after=previous)

    def build(phase, weight, updates, saves, *, after=(), attention=train.Attention.STANDARD):
        step = train.pilot(
            "d2048",
            phase=phase,
            accelerator=train.Accelerator.GB200,
            updates=updates,
            at_update=saves,
            continue_after=after,
            from_16k=source if phase == "65k" else None,
            lr_multiplier=multiplier if phase == "65k" else 1.0,
            mix=train.LongMix(weight),
            attention=attention,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    parent = build("16k", 4.0, source.updates, source.at_update, after=previous)
    first = build("65k", 4.0, 128, (8, 32, 64))
    growing = build("65k", 16.0, 128, (8, 32, 64), attention=train.Attention.GROWING)
    longer = build("65k", 4.0, 384, (8, 32, 64, 256), after=(128,))

    def final(config):
        return f"{config.trainer.trainer.checkpointer.base_path}/step-{config.stop_step}"

    assert first.trainer.trainer.load_checkpoint_path[-1] == final(parent)
    assert growing.trainer.trainer.load_checkpoint_path[-1] == final(parent)
    if not previous:
        assert "cg169-d2048-16k-x4-2048-gb200-486cb765/" in final(parent)
    assert final(first) != final(growing)
    assert longer.trainer.trainer.load_checkpoint_path[-1] == final(first)
    assert first.data.mixture_start_step == growing.data.mixture_start_step == parent.stop_step == 222_836
    assert longer.data == first.data
    assert longer.stop_step == 223_220
    assert first.optimizer == growing.optimizer == longer.optimizer
    assert first.optimizer == dataclasses.replace(
        parent.optimizer,
        learning_rate=parent.optimizer.learning_rate * multiplier,
        adam_lr=parent.optimizer.adam_lr * multiplier,
    )
    assert first.trainer.trainer.num_train_steps == parent.trainer.trainer.num_train_steps == 220_788
    for parent_peak, rate in (
        (parent.optimizer.learning_rate, longer.optimizer.lr_scheduler(220_788)),
        (parent.optimizer.adam_lr, longer.optimizer.lr_scheduler(220_788, override_lr=longer.optimizer.adam_lr)),
    ):
        for step in (222_836, 222_963, 222_964, 223_219, 295_863):
            ratio = 0.05 - 0.04 * (step - 220_788) / 75_075
            assert float(rate(step)) / parent_peak == pytest.approx(multiplier * ratio)
    assert first.trainer.data_seed is not None
    assert first.trainer.data_seed == growing.trainer.data_seed == longer.trainer.data_seed
    assert first.trainer.data_seed != parent.trainer.data_seed
    assert first.model == stage_model_and_checkpoint("d2048", "ctx65k")[0]
    assert growing.model == inference_attention(first.model, qk_mult=1.48, log_scale=LogScaling(16_384, 0.2, 1.0))
    assert first.resources.replicas == 16 and first.processes_per_task == 4
    assert first.trainer.trainer.train_batch_size == 64
    grug = first.trainer
    assert (grug.replica_axis_size, grug.expert_axis_size, grug.context_axis_size) == (8, 8, 1)

    key = jax.random.PRNGKey(first.trainer.data_seed)
    # A fresh mixture must have data at the shortened handoff rather than waiting for the full 16K endpoint.
    initial = _sample_tokens(first, sample, parent.stop_step, key)
    assert initial != _sample_tokens(first, sample, parent.stop_step, jax.random.split(jax.random.PRNGKey(0))[0])
    assert _sample_tokens(first, sample, first.stop_step, key) == _sample_tokens(longer, sample, first.stop_step, key)


def test_65k_pool_resume_reuses_the_pool_source_and_keeps_the_original_phase(sample, tmp_path):
    def build(min_tokens, after=()):
        step = train.pilot(
            "d768",
            phase="65k",
            mix=train.LongMix(4.0),
            attention=train.Attention.GROWING,
            long_pool_min=min_tokens,
            updates=384 if after else 128,
            continue_after=after,
            at_update=(8, 32, 64, 128, 256) if after else (8, 32, 64),
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    control, pool, resumed = build(None), build(262144), build(262144, (128,))
    assert isinstance(pool.data, LongPoolDataConfig)
    assert "seq_len" not in json.loads(canonical_json(pool.data))
    assert pool.trainer.trainer.id == "cg169-d768-65k-x4-128-growing-pool262144-16679cbc"
    assert pool.data.components == control.data.components
    assert pool.data.train_weights == control.data.train_weights
    assert pool.trainer.trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
    assert pool.trainer.trainer.checkpointer.base_path != control.trainer.trainer.checkpointer.base_path
    assert (
        resumed.trainer.trainer.load_checkpoint_path[-1] == f"{pool.trainer.trainer.checkpointer.base_path}/step-14897"
    )
    assert resumed.data == dataclasses.replace(pool.data, pilot_rows=384 * 64)


def test_262k_long_pool_preserves_the_direct_recipe_and_reports_supply_without_token_caches(tmp_path, monkeypatch):
    # A metadata-only sample of 32,768 short and 32,768 extra-long documents per cell.
    long_tokens = 32_768 * 524_288
    total = 32_768 * 65_536 + long_tokens
    stats = DocumentLengthStats(
        num_documents=65_536,
        total_tokens=total,
        tokens_above={threshold: long_tokens for threshold in train.LENGTH_THRESHOLDS},
        chunk_total_tokens=[total],
        chunk_tokens_above={threshold: [long_tokens] for threshold in train.LENGTH_THRESHOLDS},
    )
    summary = BucketLengthStats(chunk_rows=65_536, buckets={cell: stats for cell in train._COOLDOWN_WEIGHTS})
    (tmp_path / "length-stats").mkdir()
    (tmp_path / "length-stats/length_stats.json").write_text(summary.model_dump_json())
    monkeypatch.setattr(train, "SAMPLE", dataclasses.replace(train.SAMPLE, adopt_source=str(tmp_path)))
    monkeypatch.setattr(train, "PUBLISHED_PREFIX", str(tmp_path))
    monkeypatch.setattr(train, "configure_coreweave_s3", lambda: None)

    def build(**options):
        step = train.pilot(
            "d768",
            phase="262k",
            from_direct_65k=True,
            attention=train.Attention.INHERIT,
            mix=train.LongMix(16.0),
            updates=64,
            at_update=(8, 16, 32),
            version="2026.12.23",
            wandb_mode="offline",
            **options,
        )
        return materialized_config(step, str(tmp_path))

    control, pool = build(), build(long_pool_min=262_144)
    assert pool.model == control.model and pool.optimizer == control.optimizer
    assert pool.trainer.trainer.load_checkpoint_path[-1] == control.trainer.trainer.load_checkpoint_path[-1]
    assert pool.trainer.data_seed == control.trainer.data_seed
    assert pool.data.components == control.data.components
    assert pool.data.train_weights == control.data.train_weights
    assert pool.data.mixture_start_step == control.data.mixture_start_step
    assert pool.data.seq_len == 262_144
    assert {cell.threshold for cell in pool.data.components.values()} == {65_536}

    flags = (
        "--size d768 --version 2026.12.23 --wandb-mode offline --phase 262k --from-direct-65k "
        "--long-weight 16 --attention inherit --updates 64 --at-update 8 --at-update 16 --at-update 32 "
        "--long-pool-min 262144 --pool-report"
    ).split()
    # The smallest cells round to zero draws under the original block allocation.
    with pytest.warns(UserWarning, match="has 0 samples in the block"):
        result = CliRunner().invoke(train.main, flags, catch_exceptions=False)
    assert result.exit_code == 0 and pool.trainer.trainer.id in result.output
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["seq_len"] == 262_144 and report["pilot_rows"] == 64 * 16
    assert report["guarded_rows"] == 49_152
    assert 0 < report["expected_replaced_rows"] <= report["expected_long_rows"]
    with pytest.raises(ValueError, match="--long-pool-min"):
        build(long_pool_min=524_288)
    with pytest.raises(ValueError, match="document history"):
        build(long_pool_min=262_144, history=train.History.CHUNKS_65K)
    with pytest.raises(ValueError, match="--attention inherit"):
        build(long_pool_min=262_144, lr_multiplier=0.5)


def test_first_batch_probe_preserves_handoff_and_sampler(tmp_path, sample):
    def build(probe, product=train.GramProduct.SYRK):
        step = train.pilot(
            "d1536",
            phase="65k",
            updates=512,
            accelerator=train.Accelerator.GB200,
            mix=train.LongMix(16.0),
            attention=train.Attention.GROWING,
            mesh=train.Layout(2, 1),
            step_diagnostic=probe,
            gram_product=product,
            version="2026.12.23",
            wandb_mode="offline",
        )
        return materialized_config(step, str(tmp_path))

    original, diagnostic = build(False), build(True)
    base, changed = original.trainer.trainer, diagnostic.trainer.trainer
    assert base.checkpoint_search_paths(base.id)[-1] == changed.checkpoint_search_paths(changed.id)[-1]
    assert changed.id != base.id
    assert diagnostic.trainer.watch_mode == train.WatchMode.DIAGNOSTIC
    assert changed.watch.is_enabled and changed.watch.interval == original.data.mixture_start_step
    assert diagnostic.data.mixture_start_step == original.data.mixture_start_step
    assert diagnostic.trainer.data_seed == original.trainer.data_seed
    assert diagnostic.stop_step == original.stop_step
    dense = build(True, train.GramProduct.DENSE)
    assert dense.trainer.trainer.id != changed.id
    assert dense.optimizer == dataclasses.replace(diagnostic.optimizer, use_syrk=False)
    assert dense.data == diagnostic.data
    assert dense.model == diagnostic.model


def test_row_history_keeps_sequence_order_and_loss_across_actual_boundaries(sample, tmp_path):
    def rows(history):
        cfg = materialized_config(
            train.pilot(
                "d768",
                phase="65k",
                updates=128,
                mix=train.LongMix(4),
                version="dev",
                history=history,
                attention=train.Attention.GROWING,
                wandb_mode="offline",
            ),
            str(tmp_path),
        )
        data = dataclasses.replace(
            cfg.data,
            tokenizer=sample,
            components={"c00q3": cfg.data.components["c00q3"]},
            train_weights=[(0, {"c00q3": 1.0})],
            mixture_block_size=8,
            target_budget=None,
            experiment_budget=None,
        )
        return mixture_rows(dataclasses.replace(cfg, data=data), rows=8)

    crossed = 0
    for a, b in zip(rows(train.History.DOCUMENT), rows(train.History.ROW), strict=True):
        np.testing.assert_array_equal(a.tokens, b.tokens)
        np.testing.assert_array_equal(a.loss_weight, b.loss_weight)
        ids = a.attn_mask.segment_ids
        assert ids is not None and b.attn_mask.is_causal
        if np.any(np.asarray(ids[0]) > 0):
            crossed += 1
            other = b.attn_mask.segment_ids
            assert other is None or np.all(np.asarray(other[0]) == 0)
    assert crossed > 0
