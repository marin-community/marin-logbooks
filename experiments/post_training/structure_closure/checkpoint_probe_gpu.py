# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Policy-only native save/export measurement on the allocated regional gang."""

import hashlib
import io as stdlib_io
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import ray
import torch
import torch.distributed as dist
from cloud.iris.hf_model_cache import stage_artifact_model_metadata
from cloud.iris.ray_ports import RayPort, resolve_ray_ports
from cloud.iris.ray_storage import RaySpillBackend, resolve_ray_spill_target
from cloud.iris.task_runtime import (
    RayLogSyncSession,
    _pin_boto3_s3_addressing_style,
    pin_socket_ifname,
    ray_start_head,
    ray_stop,
    run_worker,
    training_driver_env,
    wait_for_nodes,
    write_head_result,
    write_rendezvous,
)
from iris.cluster.client.job_info import get_job_info
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
from omegaconf import OmegaConf
from rigging.filesystem.buckets import filesystem_for
from skyrl_train import hf_model_io
from skyrl_train.checkpoint_exporter import CheckpointExporter, CheckpointExportPlan, RayPolicyExportWorkers
from skyrl_train.distributed.megatron.megatron_utils import materialize_megatron_params, release_pinned_host_cache
from skyrl_train.io import io
from skyrl_train.tokenizer import tokenizer_from_config
from skyrl_train.trainer_memory_profile import cgroup_memory
from skyrl_train.utils.utils import initialize_ray, policy_spread_bundles
from skyrl_train.workers.megatron.megatron_worker import MegatronPolicyWorkerBase
from skyrl_train.workers.worker import PPORayActorGroup

from experiments.post_training.structure_closure.assets import (
    GPUS_PER_TASK,
    MODEL_IDENTITY,
    MODEL_LOCAL_PATH,
    MODEL_MANIFEST_SHA256,
    MODEL_URI,
    NUM_TASKS,
)
from experiments.post_training.structure_closure.checkpoint_probe_config import probe_config
from experiments.post_training.structure_closure.placement import checkpoint_placement

MODULE = "experiments.post_training.structure_closure.checkpoint_probe"
MAX_OUTPUT_BYTES = 6 * 2**40


def inventory(root: str) -> dict[str, int]:
    filesystem, key = filesystem_for(root)
    return {
        path: int(entry["size"]) for path, entry in filesystem.find(key, detail=True).items() if entry["type"] == "file"
    }


class CheckpointProbeWorker(MegatronPolicyWorkerBase):
    def observation(self, phase, action):
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        free_before, total = torch.cuda.mem_get_info(device)
        external_before = max(0, total - free_before - torch.cuda.memory_reserved(device))
        started = time.monotonic()
        outcome = "failed"
        try:
            result = action()
            torch.cuda.synchronize(device)
            outcome = "passed"
            return result
        finally:
            free, _ = torch.cuda.mem_get_info(device)
            peak = torch.cuda.max_memory_reserved(device)
            external_after = max(0, total - free - torch.cuda.memory_reserved(device))
            memory = cgroup_memory()
            headroom = (total - peak - max(external_before, external_after)) / total
            report = {
                "phase": phase,
                "rank": self._rank,
                "host": socket.gethostname(),
                "gpu_uuid": str(torch.cuda.get_device_properties(device).uuid),
                "seconds": time.monotonic() - started,
                "outcome": outcome,
                "gpu_peak_reserved_bytes": peak,
                "gpu_total_bytes": total,
                "gpu_headroom_fraction": headroom,
                "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "cgroup": memory,
                "cgroup_peak_semantics": "lifetime high-water, includes earlier phases",
            }
            io.write_bytes_atomic(
                f"{self.cfg.trainer.export_path}/measurements/{phase}-rank{self._rank}.json", json.dumps(report).encode()
            )
            if outcome == "passed" and (headroom < 0.10 or memory["peak_bytes"] > 0.90 * memory["limit_bytes"]):
                raise RuntimeError(f"Save/export headroom gate failed: {report}")

    def init_model(self, model_path, num_training_steps):
        self.observation(
            "policy_init", lambda: super(CheckpointProbeWorker, self).init_model(model_path, num_training_steps)
        )
        return {"rank": self._rank, "gpu_uuid": str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)}

    def warm_optimizer(self):
        def update():
            self.optimizer.zero_grad()
            for chunk in self.actor_module:
                chunk.zero_grad_buffer()
            result = self.strategy.optimizer_step(
                self.optimizer, self.model, self.scheduler, name="storage_probe_zero_grad"
            )
            if not result.applied or result.grad_norm != 0:
                raise RuntimeError(f"Storage warmup requires an applied zero-gradient update: {result}")
            release_pinned_host_cache()
            return {"rank": self._rank, "applied": True, "grad_norm": result.grad_norm}

        return self.observation("optimizer_warm", update)

    def save_native(self, destination):
        def save():
            self.save_checkpoint(destination, self.tokenizer)
            self.finish_checkpoint()

        self.observation("native_save", save)

    def init_model_for_export(self, model_path):
        return self.observation(
            "export_init", lambda: super(CheckpointProbeWorker, self).init_model_for_export(model_path)
        )

    def load_checkpoint(self, ckpt_dir, load_training_state=True):
        return self.observation(
            "export_restore", lambda: super(CheckpointProbeWorker, self).load_checkpoint(ckpt_dir, load_training_state)
        )

    def save_hf_model(self, output, tokenizer):
        def save_configs(directory):
            self.strategy.save_hf_configs(self.strategy.hf_config, directory, tokenizer)
            local_bytes = sum(path.stat().st_size for path in Path(directory).rglob("*") if path.is_file())
            io.write_bytes_atomic(
                f"{self.cfg.trainer.export_path}/hf-local-staging.json",
                json.dumps(
                    {
                        "bytes_before_publication": local_bytes,
                        "scope": (
                            "rank-zero complete HF directory before publication; final small manifests not yet added"
                        ),
                    }
                ).encode(),
            )

        def export():
            materialize_megatron_params(self.model.actor_module)
            dist.barrier()
            hf_model_io.save_megatron_hf_model(
                self.bridge,
                self.model.actor_module,
                output,
                rank_zero=self.strategy.is_rank_0(),
                local_state_source_type=SafeTensorsStateSource,
                save_configs=save_configs,
            )

        self.observation("hf_export", export)


def driver(output):
    cfg = probe_config(output)
    initialize_ray(cfg)
    report = {
        "source": os.environ["GIT_COMMIT"],
        "purpose": "save_export_only",
        "training_qualified": False,
        "passed": False,
    }
    report["phase"] = "placement"
    try:
        with checkpoint_placement(
            policy_spread_bundles(cfg), timeout=int(cfg.trainer.distributed.placement_group_timeout_seconds)
        ) as placement:
            _save_and_export(cfg, output, report, placement)
    except BaseException as error:
        report["passed"] = False
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        raise
    finally:
        try:
            io.write_bytes_atomic(output + "/receipt.json", json.dumps(report, indent=2).encode())
        finally:
            ray.shutdown()


def _save_and_export(cfg, output, report, placement):
    actors = None
    try:
        report["phase"] = "policy_init"
        io.write_bytes_atomic(output + "/resolved-skyrl.yaml", OmegaConf.to_yaml(cfg).encode())
        actors = PPORayActorGroup(
            cfg,
            NUM_TASKS,
            GPUS_PER_TASK,
            ray.remote(num_gpus=1)(CheckpointProbeWorker),
            pg=placement,
            num_gpus_per_actor=1,
            colocate_all=False,
            sequence_parallel_size=1,
            actor_env_vars={"NCCL_BUFFSIZE": str(cfg.trainer.policy.nccl_buffer_size_bytes)},
        )
        identities = ray.get(actors.async_init_model(MODEL_LOCAL_PATH, num_training_steps=2))
        if len({item["gpu_uuid"] for item in identities}) != NUM_TASKS * GPUS_PER_TASK:
            raise RuntimeError("Policy actors share physical GPUs")
        report["phase"] = "optimizer_warm"
        report["warmup"] = ray.get(actors.async_run_ray_method("pass_through", "warm_optimizer"))
        report["phase"] = "native_save"
        native = output + "/native/global_step_1"
        ray.get(actors.async_run_ray_method("pass_through", "save_native", native + "/policy"))
        state = stdlib_io.BytesIO()
        torch.save(
            {"global_step": 1, "purpose": "synthetic zero-gradient storage diagnostic; not an RL resume input"}, state
        )
        io.write_bytes_atomic(native + "/trainer_state.pt", state.getvalue())
        native_bytes = sum(inventory(native).values())
        report["native_bytes"] = native_bytes
        if native_bytes < 3.5 * 2**40:
            raise RuntimeError("Native diagnostic is smaller than a complete warmed MuonH checkpoint")
        actors.kill_actors()
        actors = None
        report["phase"] = "export_actor_init"
        exports = PPORayActorGroup(
            cfg,
            NUM_TASKS,
            GPUS_PER_TASK,
            ray.remote(num_gpus=1)(CheckpointProbeWorker),
            pg=placement,
            num_gpus_per_actor=1,
            colocate_all=False,
            sequence_parallel_size=1,
            actor_env_vars={"NCCL_BUFFSIZE": str(cfg.trainer.policy.nccl_buffer_size_bytes)},
        )
        report["phase"] = "hf_export"
        exported = CheckpointExporter(
            CheckpointExportPlan(1, native, output + "/exports", MODEL_LOCAL_PATH),
            RayPolicyExportWorkers(exports),
            tokenizer_from_config(cfg),
        ).run()
        report["hf_export"] = exported.export_path
        report["hf_bytes"] = sum(inventory(exported.export_path).values())
        report["total_output_bytes"] = sum(inventory(output).values())
        if report["total_output_bytes"] > MAX_OUTPUT_BYTES:
            raise RuntimeError("Probe output exceeded 6 TiB")
        report["passed"] = True
        report["phase"] = "complete"
    finally:
        if actors is not None:
            actors.kill_actors()


def task(output, *, module: str, num_tasks: int):
    _pin_boto3_s3_addressing_style()
    info = get_job_info()
    if info is None or info.num_tasks != num_tasks or torch.cuda.device_count() != GPUS_PER_TASK:
        raise ValueError(f"Diagnostic requires {num_tasks} tasks, each owning {GPUS_PER_TASK} GPUs")
    if info.task_index == 0:
        filesystem, key = filesystem_for(output)
        if filesystem.exists(key):
            raise FileExistsError(f"Refusing to reuse checkpoint-probe output: {output}")
    filesystem, key = filesystem_for(MODEL_URI + "/.marinskyrl-model-manifest.json")
    with filesystem.open(key, "rb") as source:
        manifest = source.read()
    if (
        hashlib.sha256(manifest).hexdigest() != MODEL_MANIFEST_SHA256
        or json.loads(manifest)["identity"] != MODEL_IDENTITY
    ):
        raise ValueError("Protected400407 input manifest changed")
    stage_artifact_model_metadata(MODEL_URI, MODEL_IDENTITY, MODEL_LOCAL_PATH)
    ports = resolve_ray_ports(info.ports)
    interface = pin_socket_ifname()
    rendezvous = output + "/rendezvous"
    args = SimpleNamespace(
        rendezvous_dir=rendezvous,
        ray_log_dir=output + "/ray-logs",
        ray_spill_backend=RaySpillBackend.LOCAL,
        ray_spill_dir="/tmp/skyrl-ray-spill",
        ray_labels={},
        rendezvous_timeout=1800,
        cluster_join_timeout=1800,
    )
    if info.task_index:
        raise SystemExit(run_worker(args, ports=ports))
    epoch = uuid.uuid4().hex
    logs = RayLogSyncSession(args.ray_log_dir, f"rank0-{socket.gethostname()}")
    stop_sync = None

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        spill = resolve_ray_spill_target(rendezvous, args.ray_spill_backend, args.ray_spill_dir)
        ray_start_head(info.advertise_host, spill, ports=ports)
        stop_sync = logs.start_periodic(rendezvous)
        port = ports[RayPort.HEAD]
        write_rendezvous(rendezvous, info.advertise_host, port, epoch)
        address = f"{info.advertise_host}:{port}"
        wait_for_nodes(
            address, num_tasks, 1800, rewrite_cb=lambda: write_rendezvous(rendezvous, info.advertise_host, port, epoch)
        )
        env = training_driver_env(interface)
        env["RAY_ADDRESS"] = address
        subprocess.run([sys.executable, "-m", module, "--driver", "--output-prefix", output], env=env, check=True)
        write_head_result(rendezvous, epoch)
    finally:
        if stop_sync is not None:
            stop_sync.set()
        logs.sync_bounded("Structure-closure checkpoint probe teardown")
        ray_stop()
