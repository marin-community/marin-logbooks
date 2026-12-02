# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run forward-only policy/reference scores on the registered regional gang."""

import copy
import json
import os
import time

import ray
import torch
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from megatron.core.transformer.moe.router import TopKRouter
from omegaconf import OmegaConf
from skyrl_train.distributed.dispatch import concatenate_outputs_after_mesh_dispatch
from skyrl_train.distributed.megatron.megatron_strategy import MegatronStrategy
from skyrl_train.distributed.megatron.megatron_utils import get_model_config
from skyrl_train.env_vars import PYTORCH_CUDA_ALLOC_CONF_ENV
from skyrl_train.io import io
from skyrl_train.models.megatron_router_replay import capture_layer_indices, expand_moe_layer_freq
from skyrl_train.trainer_memory_profile import cgroup_memory
from skyrl_train.utils.utils import initialize_ray, policy_spread_bundles
from skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase, MegatronRefWorkerBase
from skyrl_train.workers.megatron.router_replay_install import install_megatron_router_replay
from skyrl_train.workers.worker import PPORayActorGroup

from experiments.post_training.mismatch_probe.metrics import comparison_metrics
from experiments.post_training.mismatch_probe.report import load_archive
from experiments.post_training.structure_closure.assets import MODEL_LOCAL_PATH
from experiments.post_training.structure_closure.checkpoint_probe_gpu import inventory
from experiments.post_training.structure_closure.numerics_diag import (
    ARCHIVE,
    GPUS_PER_TASK,
    MAX_OUTPUT_BYTES,
    NUM_TASKS,
    frozen_batch,
)
from experiments.post_training.structure_closure.numerics_routing import (
    RouteMode,
    RouterTrace,
    decode_traces,
    encode_traces,
)
from experiments.post_training.structure_closure.placement import checkpoint_placement


class DiagnosticScoring:
    def install_trace(self):
        config = get_model_config(self.actor_module[0])
        mapping = capture_layer_indices(expand_moe_layer_freq(config.moe_layer_freq, config.num_layers))
        self.traces = {}
        self.frozen_traces = {}
        for chunk in self.actor_module:
            for module in chunk.modules():
                if isinstance(module, TopKRouter):
                    index = mapping[module.layer_number]
                    trace = RouterTrace(module.router_replay)
                    module.router_replay = trace
                    module.register_forward_hook(trace.capture_mixture)
                    self.traces[index] = trace

    def diagnostic_score(self, data):
        phase = data.metadata["diagnostic_phase"]
        mode = RouteMode(data.metadata["diagnostic_mode"])
        if mode is not RouteMode.CAPTURE and not self.frozen_traces:
            self.frozen_traces = decode_traces(
                io.read_bytes(f"{self.cfg.trainer.export_path}/policy_response/rank-{self._rank}.npz")
            )
        for layer, trace in self.traces.items():
            trace.begin(mode, self.frozen_traces.get(layer, []))
        rng_state = MegatronStrategy.get_rng_state()
        tracker = get_cuda_rng_tracker()
        tracker_states = copy.deepcopy(tracker.get_states())
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        try:
            output = self.forward(data)
            torch.cuda.synchronize()
        finally:
            MegatronStrategy.load_rng_state(rng_state)
            tracker.set_states(tracker_states)
        lengths = data["attention_mask"].sum(dim=1).tolist()
        traces = {layer: trace.observed for layer, trace in self.traces.items()}
        for layer, calls in traces.items():
            if len(calls) != data.batch_size or [len(call.experts) for call in calls] != lengths:
                raise ValueError(f"Layer{layer} did not capture every full-sequence microbatch")
            if mode is not RouteMode.CAPTURE:
                if len(calls) != len(self.frozen_traces[layer]):
                    raise ValueError("Fixed-route repeat changed the number of microbatches")
                for actual, frozen in zip(calls, self.frozen_traces[layer], strict=True):
                    if not torch.equal(actual.experts, frozen.experts):
                        raise ValueError("Fixed-route repeat changed ordered expert IDs")
                    if mode is RouteMode.FIXED_MIXTURE and not torch.equal(actual.mixture, frozen.mixture):
                        raise ValueError("Fixed-mixture repeat changed combine weights")
        if phase == "policy_response":
            self.frozen_traces = traces
        prefix = f"{self.cfg.trainer.export_path}/{phase}/rank-{self._rank}"
        io.write_bytes_atomic(prefix + ".npz", encode_traces(traces))
        free, total = torch.cuda.mem_get_info()
        peak = torch.cuda.max_memory_reserved()
        external = max(0, total - free - torch.cuda.memory_reserved())
        headroom = (total - peak - external) / total
        host = cgroup_memory()
        receipt = {
            "phase": phase,
            "rank": self._rank,
            "seconds": time.monotonic() - started,
            "sample_positions": data["diagnostic_positions"].flatten().tolist(),
            "sequence_lengths": lengths,
            "local_layers": sorted(traces),
            "gpu_peak_reserved_bytes": peak,
            "gpu_headroom_fraction": headroom,
            "cgroup": host,
        }
        io.write_bytes_atomic(prefix + ".json", json.dumps(receipt).encode())
        if headroom < 0.10 or host["peak_bytes"] > host["limit_bytes"] * 0.90:
            raise RuntimeError(f"Numerical diagnostic headroom gate failed: {receipt}")
        return output


class PolicyDiagnosticWorker(DiagnosticScoring, MegatronPolicyWorkerBase):
    def init_model(self, model_path, num_training_steps):
        self.init_model_for_export(model_path)
        self._maybe_install_router_replay("policy")
        self.install_trace()


class ReferenceDiagnosticWorker(DiagnosticScoring, MegatronRefWorkerBase):
    def init_model(self, model_path, num_training_steps):
        super().init_model(model_path, num_training_steps)
        # Native reference passes carry all-sentinel routes. The controller also
        # permits a separate response-only replay measurement of the proposed fix.
        self.model.router_replay = install_megatron_router_replay(self.actor_module, recompute_enabled=False)
        self.install_trace()


def score_group(cfg, placement, worker_type, probes, phases, results):
    actor_env = {"NCCL_BUFFSIZE": str(cfg.trainer.policy.nccl_buffer_size_bytes)}
    if worker_type is PolicyDiagnosticWorker:
        actor_env[PYTORCH_CUDA_ALLOC_CONF_ENV] = cfg.trainer.policy.cuda_allocator_config
    actors = PPORayActorGroup(
        cfg,
        NUM_TASKS,
        GPUS_PER_TASK,
        ray.remote(num_gpus=1)(worker_type),
        pg=placement,
        num_gpus_per_actor=1,
        colocate_all=False,
        sequence_parallel_size=1,
        actor_env_vars=actor_env,
    )
    try:
        ray.get(actors.async_init_model(MODEL_LOCAL_PATH, num_training_steps=0))
        for phase, mode, response_replay in phases:
            data = frozen_batch(probes, 0, response_replay=response_replay)
            data.metadata.update(diagnostic_phase=phase, diagnostic_mode=mode.value)
            outputs = ray.get(actors.async_run_ray_method("mesh", "diagnostic_score", data=data))
            values = concatenate_outputs_after_mesh_dispatch(actors.actor_infos, outputs)["output"]
            results[phase] = [
                values[index, : len(row.vllm_output_ids)].float().tolist() for index, row in enumerate(probes)
            ]
            io.write_bytes_atomic(cfg.trainer.export_path + "/scores.json", json.dumps(results).encode())
    finally:
        actors.kill_actors()


def run_groups(output, cfg, *, groups, comparisons):
    archive = load_archive(ARCHIVE)
    probes = archive.probes
    if len(probes) != 64 or sum(sum(row.loss_mask) for row in probes) != 27142:
        raise ValueError("Numerical pass must score exactly the sealed64answers and loss tokens")
    initialize_ray(cfg)
    results = {
        "generation": [archive.scores["vllm.generate@0"][row.sample_id].logprobs for row in probes],
        "historical_policy_response": [
            archive.scores["trainer@0:router_replay"][row.sample_id].logprobs for row in probes
        ],
    }
    receipt = {
        "source": os.environ["GIT_COMMIT"],
        "source_archive": ARCHIVE,
        "source_commit_token": archive.commit_token,
        "probe_hash": archive.manifest.probe_hash,
        "new_generations": 0,
        "optimizer_updates": 0,
        "worker_groups": [worker.__name__ for worker, _ in groups],
        "passed": False,
    }
    io.write_bytes_atomic(output + "/resolved-skyrl.yaml", OmegaConf.to_yaml(cfg).encode())
    io.write_bytes_atomic(
        output + "/sample-order.json",
        json.dumps(
            [
                {
                    "sample_id": row.sample_id,
                    "prompt_tokens": len(row.prompt_token_ids),
                    "response_tokens": len(row.vllm_output_ids),
                }
                for row in probes
            ]
        ).encode(),
    )
    try:
        with checkpoint_placement(policy_spread_bundles(cfg), timeout=1800) as placement:
            for worker, phases in groups:
                score_group(cfg, placement, worker, probes, phases, results)
        masks = [row.loss_mask for row in probes]
        receipt["comparisons"] = {}
        for target, reference in comparisons:
            metrics = comparison_metrics(results[target], results[reference], masks)
            receipt["comparisons"][f"{target}_vs_{reference}"] = {
                key: metrics[key] for key in ("tokens", "k3", "abs_mean", "abs_p99", "abs_max")
            }
        receipt["output_bytes"] = sum(inventory(output).values())
        if receipt["output_bytes"] > MAX_OUTPUT_BYTES:
            raise RuntimeError("Numerical diagnostic exceeded its16GiB output limit")
        receipt["passed"] = True
    finally:
        io.write_bytes_atomic(output + "/receipt.json", json.dumps(receipt, indent=2).encode())
        ray.shutdown()


def driver(output, cfg):
    run_groups(
        output,
        cfg,
        groups=(
            (
                PolicyDiagnosticWorker,
                (
                    ("policy_native", RouteMode.CAPTURE, False),
                    ("policy_response", RouteMode.CAPTURE, True),
                    ("policy_full_repeat1", RouteMode.FIXED_ROUTES, True),
                    ("policy_full_repeat2", RouteMode.FIXED_ROUTES, True),
                ),
            ),
            (
                ReferenceDiagnosticWorker,
                (
                    ("reference_native", RouteMode.CAPTURE, False),
                    ("reference_response", RouteMode.CAPTURE, True),
                    ("reference_full", RouteMode.FIXED_ROUTES, False),
                    ("reference_fixed_mixture", RouteMode.FIXED_MIXTURE, False),
                ),
            ),
        ),
        comparisons=(
            ("policy_response", "historical_policy_response"),
            ("policy_response", "generation"),
            ("policy_full_repeat1", "policy_response"),
            ("policy_full_repeat2", "policy_full_repeat1"),
            ("reference_native", "policy_native"),
            ("reference_native", "policy_response"),
            ("reference_response", "policy_response"),
            ("reference_full", "policy_response"),
            ("reference_fixed_mixture", "policy_response"),
        ),
    )
