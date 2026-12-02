# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the sealed tokens in runnerV1, then score their fresh routes."""

import asyncio
import inspect
import io as bytes_io
import json
import os
from uuid import uuid4

import numpy as np
import ray
import torch
import vllm
from omegaconf import OmegaConf
from ray.util.placement_group import PlacementGroup, placement_group_table, remove_placement_group
from skyrl_train.entrypoints.main_base import create_ray_wrapped_inference_engines_from_config
from skyrl_train.inference_engines.vllm import vllm_engine
from skyrl_train.io import io
from skyrl_train.utils.utils import initialize_ray, policy_spread_bundles
from vllm import SamplingParams
from vllm.v1.sample.sampler import Sampler

from experiments.post_training.mismatch_probe.metrics import comparison_metrics
from experiments.post_training.mismatch_probe.report import load_archive
from experiments.post_training.structure_closure.checkpoint_probe_gpu import inventory
from experiments.post_training.structure_closure.numerics_diag import ARCHIVE, MAX_OUTPUT_BYTES
from experiments.post_training.structure_closure.numerics_diag_gpu import PolicyDiagnosticWorker, score_group
from experiments.post_training.structure_closure.numerics_routing import RouteMode, RouteTrace
from experiments.post_training.structure_closure.placement import checkpoint_placement
from experiments.post_training.structure_closure.serving_replay import TRACE_KEY, full_prediction_routes


class ReplayEngine(vllm_engine.AsyncVLLMInferenceEngine):
    async def replay(self, rows):
        async def one(position, prompt, answer):
            params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                logprobs=0,
                max_tokens=len(answer),
                ignore_eos=True,
                detokenize=False,
                routed_experts_prompt_start=0,
                extra_args={TRACE_KEY: answer},
            )
            output, _ = await self._collect_outputs(prompt, uuid4().hex, params)
            response = output.outputs[0]
            if list(response.token_ids) != answer:
                raise ValueError("Serving emitted tokens outside the sealed answer")
            scores = [values[token].logprob for token, values in zip(answer, response.logprobs, strict=True)]
            if not np.isfinite(scores).all() or not np.any(np.asarray(scores) < -0.01):
                raise ValueError("Serving did not retain finite raw pre-injection scores")
            routes = full_prediction_routes(response.routed_experts, len(prompt), len(answer))
            return position, scores, routes

        return await asyncio.gather(*(one(*row) for row in rows))


class FreshRouteWorker(PolicyDiagnosticWorker):
    def diagnostic_score(self, data):
        if data.metadata["diagnostic_mode"] == RouteMode.FIXED_ROUTES.value:
            with np.load(bytes_io.BytesIO(io.read_bytes(self.cfg.trainer.export_path + "/serving1-routes.npz"))) as bank:
                positions = data["diagnostic_positions"].flatten().tolist()
                self.frozen_traces = {
                    layer: [
                        RouteTrace(
                            torch.from_numpy(bank[f"sample{position}"][:, layer, :].astype(np.int64)), torch.empty(0)
                        )
                        for position in positions
                    ]
                    for layer in self.traces
                }
        return super().diagnostic_score(data)


def serving_passes(cfg, probes, output, results):
    # This fresh Ray job has no concurrent placement-group creation. Record the
    # factory's exact new reservations so only this scope's groups are removed.
    before = set(placement_group_table())
    original = vllm_engine.AsyncVLLMRayActor
    engines = []
    try:
        vllm_engine.AsyncVLLMRayActor = ray.remote(ReplayEngine)
        engines = create_ray_wrapped_inference_engines_from_config(cfg, None)
        if len(engines) != 16:
            raise ValueError("Expected one TP1/EP16 engine with16DP actors")
        rows = [(index, row.prompt_token_ids, row.vllm_output_ids) for index, row in enumerate(probes)]
        banks = {}
        for phase in ("serving1", "serving2"):
            ray.get([engine.inference_engine_actor.reset_prefix_cache.remote() for engine in engines])
            chunks = [rows[index::16] for index in range(16)]
            collected = ray.get(
                [
                    engine.inference_engine_actor.replay.remote(chunk)
                    for engine, chunk in zip(engines, chunks, strict=True)
                ]
            )
            ordered = sorted((row for chunk in collected for row in chunk), key=lambda row: row[0])
            if [row[0] for row in ordered] != list(range(64)):
                raise ValueError("Serving replay changed the sealed order/panel")
            results[phase] = [row[1] for row in ordered]
            bank = {f"sample{position}": routes for position, _, routes in ordered}
            destination = bytes_io.BytesIO()
            np.savez_compressed(destination, **bank)
            io.write_bytes_atomic(output + f"/{phase}-routes.npz", destination.getvalue())
            io.write_bytes_atomic(output + "/scores.json", json.dumps(results).encode())
            banks[phase] = bank
        io.write_bytes_atomic(
            output + "/serving-route-repeat.json",
            json.dumps(
                {
                    "ordered_expert_rows": sum(
                        int(np.all(banks["serving1"][key][:-1] == banks["serving2"][key][:-1], axis=-1).sum())
                        for key in banks["serving1"]
                    ),
                    "token_layer_rows": sum(int(np.prod(value[:-1].shape[:2])) for value in banks["serving1"].values()),
                    "tail": "one unscored final input row appended using preceding experts; excluded from repeat audit",
                }
            ).encode(),
        )
        return banks["serving1"]
    finally:
        vllm_engine.AsyncVLLMRayActor = original
        for engine in engines:
            ray.kill(engine.inference_engine_actor, no_restart=True)
        for group_id in set(placement_group_table()) - before:
            remove_placement_group(PlacementGroup(ray.PlacementGroupID.from_hex(group_id)))


def driver(output, cfg):
    archive = load_archive(ARCHIVE)
    probes = archive.probes
    if len(probes) != 64 or sum(sum(row.loss_mask) for row in probes) != 27142:
        raise ValueError("The scoring panel must contain exactly the existing64answers")
    # Fail before model loading if the pinned sampler no longer makes the raw
    # distribution before applying even the argmax-changing custom processors.
    sampler_source = inspect.getsource(Sampler.forward)
    raw_position = sampler_source.index('if logprobs_mode == "raw_logprobs":')
    injection_position = sampler_source.index("self.apply_logits_processors")
    if "36cef9c0caf3" not in vllm.__version__ or raw_position >= injection_position:
        raise ValueError("Unverified vLLM raw-logprob ordering/version")
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "0":
        raise ValueError("Serving replay requires runnerV1 explicitly")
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
        "forced_replay_passes": 2,
        "optimizer_updates": 0,
        "passed": False,
        "vllm_version": vllm.__version__,
        "raw_logprobs_before_injection": True,
        "runner": "V1",
        "prefix_caching": False,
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
        bank = serving_passes(cfg, probes, output, results)
        fresh_probes = []
        for index, row in enumerate(probes):
            routes = bank[f"sample{index}"][len(row.prompt_token_ids) - 1 : -1].copy()
            fresh_probes.append(
                row.model_copy(
                    update={
                        "routed_experts": routes.tobytes(),
                        "routed_experts_shape": list(routes.shape),
                        "routed_experts_dtype": str(routes.dtype),
                    }
                )
            )
        with checkpoint_placement(policy_spread_bundles(cfg), timeout=1800) as placement:
            score_group(
                cfg,
                placement,
                FreshRouteWorker,
                fresh_probes,
                (
                    ("policy_response", RouteMode.CAPTURE, True),
                    ("policy_fresh_full", RouteMode.FIXED_ROUTES, True),
                ),
                results,
            )
        receipt["comparisons"] = {}
        for target, reference in (
            ("serving2", "serving1"),
            ("serving1", "generation"),
            ("policy_response", "serving1"),
            ("policy_fresh_full", "serving1"),
            ("policy_fresh_full", "policy_response"),
        ):
            metrics = comparison_metrics(results[target], results[reference], [row.loss_mask for row in probes])
            receipt["comparisons"][f"{target}_vs_{reference}"] = {
                key: metrics[key] for key in ("tokens", "k3", "abs_mean", "abs_p99", "abs_max")
            }
        receipt["output_bytes"] = sum(inventory(output).values())
        if receipt["output_bytes"] > MAX_OUTPUT_BYTES:
            raise RuntimeError("Diagnostic exceeded16GiB output bound")
        receipt["passed"] = True
    finally:
        io.write_bytes_atomic(output + "/receipt.json", json.dumps(receipt, indent=2).encode())
        ray.shutdown()
