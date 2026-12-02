# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native FTPO/R3 collation and frozen-token qualification contract."""

import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from cloud.iris.iris_backend import _gpu_multinode, _iris_submission_state, build_config_task_command
from cloud.iris.launch_config import load_launch_config, validate_launch_driver_config
from cloud.iris.rl_config_translation import compose_skyrl_config, parse_rl_config
from marin.execution.lazy import StepContext
from omegaconf import OmegaConf
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task, rollout_spec
from skyrl_gym.verification import VerificationResult, VerificationStatus
from skyrl_train.config.driver_validation import moe_router_replay_requested, validate_cfg
from skyrl_train.config.ftpo import validate_ftpo
from skyrl_train.config.mismatch_probe import validate_mismatch_probe_config
from skyrl_train.config.validation import validate_megatron_config
from skyrl_train.dataset.tasks import SourceTaskDataset
from skyrl_train.entrypoints.main_base import create_ray_wrapped_inference_engines_from_config
from skyrl_train.group_admission import GroupAdvantageInvariant
from skyrl_train.inference_engines import ray_wrapped_inference_engine
from skyrl_train.mismatch_probe.collect import ProbeCollector
from skyrl_train.rollouts import context as rollout_context
from skyrl_train.rollouts.context import TrainingContext
from skyrl_train.trainer import RayPPOTrainer
from skyrlrecipe.cuda_graphs import GRUG_SPLITTING_OPS
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from experiments.post_training.structure_closure.arm_recipe import DATA_ROOT, Arm, role_plan, training_recipe
from experiments.post_training.structure_closure.launcher import REGIONAL_OUTPUT, Stage, build_arm, main
from experiments.post_training.structure_closure.qualification import (
    FIXTURE_SIZE,
    FixtureConfig,
    frozen_fixture,
    prepare_fixture,
    qualification_recipe,
)
from experiments.post_training.structure_closure.render import rendered_case


def compiled_recipe():
    recipe = qualification_recipe("s3://marin-us-east-08a/test/qualification")
    return compose_skyrl_config(
        parse_rl_config(recipe.to_skyrl()),
        {
            "num_nodes": role_plan().num_nodes,
            "gpus_per_node": 4,
            "job_name": "sc-cpu-test",
            "model_path": "/tmp/model",
            "seed": 42,
            "checkpoint_root": "/tmp/ckpt",
            "export_root": "/tmp/export",
        },
        SimpleNamespace(gpus_per_node=4),
    ).config


def test_neutral_raw_ftpo_probe_is_valid_but_filtered_probabilities_are_refused():
    cfg = compiled_recipe()
    validate_ftpo(cfg)
    validate_mismatch_probe_config(OmegaConf.to_container(cfg, resolve=True))
    cfg.generator.sampling_params.top_p = 0.8
    with pytest.raises(ValueError, match="top_p"):
        validate_mismatch_probe_config(OmegaConf.to_container(cfg, resolve=True))
    cfg.generator.sampling_params.top_p = 1.0
    cfg.trainer.algorithm.policy_loss_type = "regular"
    with pytest.raises(ValueError, match="processed_logprobs"):
        validate_mismatch_probe_config(OmegaConf.to_container(cfg, resolve=True))


def test_fixture_uses_reproducible_train_identities_and_refuses_validation():
    table = pa.table({"case_id": list(range(100)), "split": ["train"] * 100})
    a, b = frozen_fixture(table), frozen_fixture(table)
    assert a.equals(b) and len(set(a["case_id"].to_pylist())) == FIXTURE_SIZE
    with pytest.raises(ValueError, match="training rows"):
        frozen_fixture(table.set_column(1, "split", pa.array(["validation"] * 100)))


def test_repaired_learner_branch_and_frozen_sampled_branch_keep_separate_route_histories():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]")
    cfg = compiled_recipe()
    trainer = object.__new__(RayPPOTrainer)
    trainer.cfg = cfg
    trainer.tokenizer = tokenizer
    trainer.global_step = 0
    trainer.all_metrics = {}
    trainer._training_metrics_enabled = False
    trainer._num_experts_cache = 8
    trainer.group_advantage_invariant = GroupAdvantageInvariant.no_group_advantage(physical_group_size=1)
    trainer.policy_model = SimpleNamespace(actor_infos=[SimpleNamespace(rank=SimpleNamespace(dp_size=4))])
    trainer.ref_model = None
    prefix, expected = '{"a":[1', '{"a":[1]}'
    prompt = tokenizer.encode(prefix, add_special_tokens=False)
    response = tokenizer.encode("]", add_special_tokens=False)
    verification = VerificationResult(
        VerificationStatus.VERIFIED,
        score=0,
        passed=False,
        diagnostics={
            "closure": {
                "prefix": prefix,
                "expected": expected,
                "format": "json",
                "family": "json_nested",
                "control": "close_required",
            }
        },
    )
    routes = np.array([[[1, 2], [3, 4]]], dtype=np.uint8)
    batch = {
        "prompt_token_ids": [prompt, prompt],
        "response_ids": [response, response],
        "loss_masks": [[1], [1]],
        "rewards": [[0.0], [0.0]],
        "rollout_logprobs": [np.array([-1.0], dtype=np.float32)] * 2,
        "rollout_routed_experts": [routes.copy(), routes.copy()],
        "student_topk_indices": [np.arange(32, dtype=np.int64)[None, :]] * 2,
        "behavior_topk_logprobs": [np.full((1, 32), -1, dtype=np.float32)] * 2,
        "verification_results": [verification, verification],
        "stop_reasons": ["stop", "stop"],
    }
    learner = trainer.convert_to_training_input(copy.deepcopy(batch), ["a", "b"])
    assert learner["ftpo_repair_mask"].sum() > 0
    assert learner.metadata["response_length"] > len(response)
    learned_routes = learner.routed_expert_rows.materialize()
    np.testing.assert_array_equal(learned_routes[0, :1].numpy(), routes)
    assert not learned_routes[0, 1:].any()
    collector = ProbeCollector(cfg)
    collector._collate_and_freeze(trainer, copy.deepcopy(batch), ["a", "b"], ["a:0", "b:0"], [11, 12])
    for row in collector.probes:
        assert row.vllm_output_ids == row.trainer_input_ids == response
    assert collector.training_input.metadata["response_length"] == len(response)
    np.testing.assert_array_equal(batch["rollout_routed_experts"][0], routes)


@pytest.mark.parametrize("stage", ["qualify", "graphs"])
def test_public_cli_accepts_exact_submitted_argv(monkeypatch, stage):
    submitted = []
    argv = ["--arm", "ftpo", "--stage", stage, "--version", "2026.12.02.2", "--run"]

    def capture_submission(module_name, handles, max_concurrent, environ, *, argv):
        submitted.append((module_name, handles, argv))

    monkeypatch.setattr("marin.rl.cli.submit_or_run", capture_submission)
    monkeypatch.setattr(sys, "argv", [main.name, *argv])
    result = CliRunner().invoke(main, argv)
    assert result.exit_code == 0, result.output
    [(module_name, handles, forwarded_argv)] = submitted
    assert module_name == "experiments.post_training.structure_closure.launcher"
    assert forwarded_argv == tuple(argv)
    assert len(handles) == 1 and handles[0].version == "2026.12.02.2"


def test_fixture_io_seals_identical_training_only_probe_files(tmp_path):
    source = tmp_path / "source.parquet"
    original = rollout_spec(arithmetic_task(), model_turn_timeout=180, total_turn_timeout=240, attempt_timeout=300)
    table = pa.table(
        {
            "case_id": list(range(100)),
            "source_task_id": list(range(100)),
            "split": ["train"] * 100,
            "prompt_token_sha256": [f"tokens-{i}" for i in range(100)],
            TASK_ROLLOUT_COLUMN: [original.model_dump_json()] * 100,
        }
    )
    pq.write_table(table, source)
    output = tmp_path / "fixture"
    output.mkdir()
    prepare_fixture(FixtureConfig(str(output), str(source), hashlib.sha256(source.read_bytes()).hexdigest()))
    assert (output / "train.parquet").read_bytes() == (output / "validation.parquet").read_bytes()
    receipt = json.loads((output / "qualification-manifest.json").read_text())
    assert receipt["rows"] == FIXTURE_SIZE and receipt["development_validation_used"] is False
    assert receipt["parquet_sha256"] == hashlib.sha256((output / "train.parquet").read_bytes()).hexdigest()
    stored = pq.read_table(output / "train.parquet")
    assert stored["prompt_token_sha256"].to_pylist() == frozen_fixture(table)["prompt_token_sha256"].to_pylist()
    for encoded in stored[TASK_ROLLOUT_COLUMN].to_pylist():
        actual = TaskRolloutSpec.model_validate_json(encoded)
        assert actual.task == original.task and actual.harness == original.harness
        assert actual.limits.max_total_tokens == original.limits.max_total_tokens
        assert actual.limits.max_turns == original.limits.max_turns
        assert actual.limits.model_turn_timeout == 900
        assert actual.limits.attempt_timeout > actual.limits.total_turn_timeout > actual.limits.model_turn_timeout


@pytest.mark.parametrize("stage", [Stage.QUALIFY, Stage.GRAPHS])
def test_complete_native_launch_and_driver_preflight(tmp_path, stage):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    for filename in ("train.parquet", "validation.parquet"):
        pq.write_table(
            pa.table({"case_id": list(range(FIXTURE_SIZE)), "split": ["train"] * FIXTURE_SIZE}), fixture / filename
        )
    step = build_arm(arm=Arm.FTPO, version="2026.12.02.3", training_data=DATA_ROOT, stage=stage)
    context = StepContext(
        output_path=step.path(),
        prefix=REGIONAL_OUTPUT,
        region="us-east-08a",
        is_fingerprint=False,
        _dep_ref=lambda dep: dep.adopt_source or str(fixture),
        _runtime_args=step.runtime_args,
        _deps=step.deps,
    )
    launch = step.build_config(context)
    path = tmp_path / "launch.yaml"
    path.write_text(launch.launch_config_yaml)
    config = load_launch_config(path)
    validate_launch_driver_config(config)
    submission = _iris_submission_state(path, config)
    command = build_config_task_command(submission)
    assert ("--gate-single-nvlink-domain" in command) is (stage is Stage.GRAPHS)
    coscheduling = _gpu_multinode(
        config.iris.allocation.gpu_variant, config.iris.allocation.gpus_per_node, config.iris.allocation.num_nodes
    )
    assert coscheduling.group_by == ("nvlink.domain.sliced" if stage is Stage.QUALIFY else "nvlink.domain")
    assert config.runtime.training_type == ("sync" if stage is Stage.QUALIFY else None)
    assert config.iris.allocation.num_nodes * config.iris.allocation.gpus_per_node == (
        192 if stage is Stage.QUALIFY else 16
    )
    assert config.skyrl.generator.engine_init_kwargs.logprobs_mode == "raw_logprobs"
    if stage is Stage.GRAPHS:
        assert config.runtime.entrypoint == "skyrl_train.entrypoints.main_generate"
        assert not launch.export_hf
        assert config.skyrl.trainer.eval_num_prompts == 1
        assert config.skyrl.trainer.callbacks == []
        assert config.skyrl.generator.engine_init_kwargs.require_cuda_graph_capture


@pytest.mark.parametrize("arm", [Arm.FTPO, Arm.MARKER])
def test_streamed_engine_factory_keeps_bounded_loader_and_cuda_graphs(monkeypatch, arm):
    recipe = (
        qualification_recipe("s3://marin-us-east-08a/test/qualification")
        if arm is Arm.FTPO
        else training_recipe(arm, marker_penalty=0.10)
    )
    config = compose_skyrl_config(
        parse_rl_config(recipe.to_skyrl()),
        {
            "num_nodes": role_plan().num_nodes,
            "gpus_per_node": 4,
            "job_name": "engine-preflight",
            "model_path": "/tmp/model",
            "seed": 42,
            "checkpoint_root": "/tmp/ckpt",
            "export_root": "/tmp/export",
        },
        SimpleNamespace(gpus_per_node=4),
    ).config
    config.trainer.policy.model.source_uri = "s3://marin-us-east-08a/test/pinned-model"
    captured = []
    engines = [object()]

    def allocate_engines(**kwargs):
        captured.append(kwargs)
        return engines

    monkeypatch.setattr(ray_wrapped_inference_engine, "create_ray_wrapped_inference_engines", allocate_engines)
    assert create_ray_wrapped_inference_engines_from_config(config, None) is engines
    [kwargs] = captured
    assert kwargs["engine_init_kwargs"]["load_format"] == "runai_streamer"
    assert kwargs["engine_init_kwargs"]["model_loader_extra_config"] == {
        "distributed": False,
        "concurrency": 4,
        "memory_limit": 8 * 2**30,
    }
    assert kwargs["engine_init_kwargs"]["compilation_config"] == {
        "mode": 3,
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "splitting_ops": list(GRUG_SPLITTING_OPS),
    }
    assert kwargs["engine_init_kwargs"]["require_cuda_graph_capture"] is True
    assert kwargs["enforce_eager"] is False


@pytest.mark.parametrize("row_count", [64, FIXTURE_SIZE])
def test_rendered_fixture_builds_real_dataset_and_prompt_sampler(tmp_path, monkeypatch, row_count):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.chat_template = "{% for m in messages %}{{ m.role ~ ': ' ~ m.content }}{% endfor %}"
    rows = [
        rendered_case(
            {
                "case_id": f"case-{i}",
                "task_id": f"task-{i}",
                "split": "train",
                "family": "json",
                "control": "close_required",
                "format": "json",
                "instruction": "Complete JSON.",
                "prefix": '{"a":[1',
                "expected": '{"a":[1]}',
            },
            tokenizer,
        )
        for i in range(100)
    ]
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    prepare_fixture(FixtureConfig(str(fixture), str(source), hashlib.sha256(source.read_bytes()).hexdigest()))
    path = fixture / "train.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(0, row_count), path)
    config = compiled_recipe()
    validate_cfg(config, check_runtime_resources=False)
    dataset = SourceTaskDataset(
        [str(path)],
        tokenizer,
        config.trainer.max_prompt_length,
        environment_configs=OmegaConf.to_container(config.environment.task_sessions, resolve=True),
        num_workers=1,
    )
    monkeypatch.setattr(rollout_context, "start_rollout_buffer", lambda config: object())
    if row_count == 64:
        with pytest.raises(ValueError, match="needs 65"):
            TrainingContext.from_config(config, dataset, workers=None)
        return
    training = TrainingContext.from_config(config, dataset, workers=None)
    assert len(dataset) == FIXTURE_SIZE
    for _ in range(2):
        live = set()
        for _ in range(config.trainer.train_batch_size):
            prompt = training.loader.next_prompt(live)
            assert prompt is not None and prompt["uid"] not in live
            live.add(prompt["uid"])
        spare = training.loader.next_prompt(live)
        assert spare is not None and spare["uid"] not in live
    assert config.trainer.train_batch_size == 64 and config.trainer.max_steps == 2


def test_reference_offload_conflict_is_rejected_before_gpu_model_construction():
    config = compiled_recipe()
    validate_megatron_config(config)
    policy = config.trainer.policy.megatron_config.transformer_config_kwargs
    reference = config.trainer.ref.megatron_config.transformer_config_kwargs
    assert policy.grug_checkpoint_cpu_offload is True
    reference.grug_checkpoint_cpu_offload = True
    with pytest.raises(ValueError, match="full/uniform recomputation"):
        validate_megatron_config(config)
    reference.grug_checkpoint_cpu_offload = False
    config.trainer.gradient_checkpointing = False
    with pytest.raises(ValueError, match="full/uniform recomputation"):
        validate_megatron_config(config)


def test_compiled_ftpo_reference_keeps_replay_without_policy_activation_offload():
    config = compiled_recipe()
    validate_megatron_config(config)
    validate_ftpo(config)
    for role in ("policy", "ref"):
        assert moe_router_replay_requested(config, role=role)
    policy = config.trainer.policy.megatron_config.transformer_config_kwargs
    reference = config.trainer.ref.megatron_config.transformer_config_kwargs
    assert policy.grug_checkpoint_cpu_offload
    assert not reference.get("grug_checkpoint_cpu_offload", False)


@pytest.mark.parametrize("shared_reference", [True, False])
def test_model_setup_releases_only_shared_reference_before_policy_sizing(monkeypatch, shared_reference):
    class ModelActors:
        def __init__(self):
            self.resident = False
            self.cache_released = False

        def async_init_model(self, path, **kwargs):
            def complete():
                self.resident = True

            return [complete]

        def offload_to_cpu(self, *, nonblocking):
            assert nonblocking and self.resident

            def complete():
                self.resident = False

            return [complete]

        def async_run_ray_method(self, scope, method, *args):
            def complete():
                if method == "empty_cache":
                    assert not self.resident
                    self.cache_released = True

            return [complete]

    config = compiled_recipe()
    config.trainer.placement.colocate_policy_ref = shared_reference
    trainer = object.__new__(RayPPOTrainer)
    trainer.cfg = config
    trainer.total_training_steps = 2
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    policy, reference = ModelActors(), ModelActors()
    monkeypatch.setattr("skyrl_train.trainer.ray.get", lambda refs, timeout=None: [ref() for ref in refs])
    trainer._initialize_model_actors(config, policy, reference)
    assert policy.resident
    assert reference.resident is not shared_reference
    assert reference.cache_released is shared_reference


@pytest.mark.parametrize("allocator_config", [None, "expandable_segments:True"])
def test_policy_allocator_setting_reaches_only_policy_actor_creation(monkeypatch, allocator_config):
    config = compiled_recipe()
    config.trainer.policy.cuda_allocator_config = allocator_config
    calls = []

    class ActorGroup:
        def __init__(self, cfg, nodes, gpus, actor, **options):
            calls.append((actor, options.get("actor_env_vars")))

    trainer = object.__new__(RayPPOTrainer)
    trainer.cfg = config
    trainer._initialize_model_actors = lambda *args: None
    monkeypatch.setattr("skyrl_train.trainer.PPORayActorGroup", ActorGroup)
    monkeypatch.setattr(
        "skyrl_train.trainer.placement_group", lambda *args, **kwargs: SimpleNamespace(ready=lambda: None)
    )
    monkeypatch.setattr("skyrl_train.trainer.ray.get", lambda *args, **kwargs: None)
    trainer.build_models("policy", "reference")
    environments = dict(calls)
    policy = environments["policy"] or {}
    reference = environments["reference"] or {}
    assert policy.get("PYTORCH_CUDA_ALLOC_CONF") == allocator_config
    assert "PYTORCH_CUDA_ALLOC_CONF" not in reference
    assert policy["NCCL_BUFFSIZE"] == str(config.trainer.policy.nccl_buffer_size_bytes)
