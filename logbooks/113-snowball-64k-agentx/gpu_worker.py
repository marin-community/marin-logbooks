# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Start one GPU-local Snowball replica, compile its buckets, and publish its ready URL."""

import argparse
import dataclasses
import json
import logging
import signal
import threading
import time
from pathlib import Path

import haliax as hax
import jax
import jax.numpy as jnp
import jmp
import requests
from cohort_makespan import MAX_CONTEXT, MODEL, MODEL_REVISION
from levanter.compat.hf_checkpoints import HfLmCheckpointConverter, load_tokenizer
from levanter.inference.engine import InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.inference.openai import InferenceServer, InferenceServerConfig
from levanter.inference.snowball_loading import load_snowball_serving_model
from levanter.layers.sampler import LogprobMode
from levanter.models.snowball import SnowballConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.inference.dashboard_server import bind_serving_socket, serve_app_background

PREFILL_BUCKETS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
SLOTS = 32


def warm_buckets(server: InferenceServer, url: str, filler: int) -> None:
    """Force one fresh prompt in each bucket up to 64K before cohort release."""
    response = requests.post(
        f"{url}/v1/completions",
        json={"model": MODEL, "prompt": [filler], "max_tokens": 2, "temperature": 0, "ignore_eos": True},
        timeout=1800,
    )
    response.raise_for_status()
    if response.json()["usage"]["completion_tokens"] != 2:
        raise RuntimeError("Native preflight did not return the requested length")
    context = server.inference_context
    trainer = server.config.trainer
    with context.model_lock, trainer.use_device_mesh(), hax.axis_mapping(trainer.compute_axis_mapping):
        for index, size in enumerate(PREFILL_BUCKETS):
            prompt = [index] + [filler] * size
            request = Request(
                prompt_tokens=prompt,
                request_id=0,
                n_generations=1,
                decode_params=dataclasses.replace(
                    SeqDecodingParams.default(),
                    max_num_tokens=jnp.asarray(len(prompt) + 1, dtype=jnp.int32),
                ),
            )
            context.engine.generate([request])
        context.engine.reset()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--accelerator", choices=("h100x4", "h100x8", "b200x4", "b200x8", "gb200x4"), required=True)
    parser.add_argument("--max-seqs-in-prefill", type=int, required=True)
    parser.add_argument("--max-retained-prompts", type=int, required=True)
    parser.add_argument("--kv-cache-contexts", type=int, required=True)
    parser.add_argument("--window-cache-pages", type=int, default=4096)
    parser.add_argument("--rollout", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    accelerator, chips = args.accelerator.split("x")
    width = int(chips)
    devices = jax.devices()
    if len(devices) != width or any(
        d.platform != "gpu" or accelerator.upper() not in d.device_kind.split() for d in devices
    ):
        raise RuntimeError(f"Expected {args.accelerator}, got {devices}")
    trainer = TrainerConfig(
        mp=jmp.get_policy("p=bf16,c=bf16"),
        mesh=MeshConfig(axes={"replica": 1, "data": 1, "model": 1, "expert": width, "context": 1}),
        use_explicit_mesh_axes=True,
    )
    service = InferenceEngineConfig(
        max_seq_len=MAX_CONTEXT,
        max_seqs=SLOTS,
        max_seqs_in_prefill=args.max_seqs_in_prefill,
        max_queued_tokens=SLOTS,
        max_tokens_per_round=SLOTS,
        max_rounds=16,
        prefill_bucket_sizes=PREFILL_BUCKETS,
        max_retained_prompts=args.max_retained_prompts,
        window_cache_max_pages=args.window_cache_pages,
    )
    service = dataclasses.replace(service, max_pages=service.max_pages_per_seq * args.kv_cache_contexts)
    config = InferenceServerConfig(trainer=trainer, model_name=MODEL, service=service, batch_timeout=0.001)
    if args.rollout:
        service = dataclasses.replace(
            service,
            max_prefill_size=2048,
            prefill_bucket_sizes=(512, 1024),
            max_retained_prompts=0,
            logprob_mode=LogprobMode.POLICY,
        )
        config = dataclasses.replace(config, service=service, capture_routes=True, initial_policy_id=MODEL_REVISION)
    started = time.monotonic()
    converter = HfLmCheckpointConverter.from_hf(args.weights)
    model_config = converter.default_config
    if not isinstance(model_config, SnowballConfig):
        raise TypeError(f"Expected a Snowball checkpoint, got {type(model_config).__name__}")
    model_config = dataclasses.replace(model_config, inference_kv_sharding="expert_local")
    tokenizer = load_tokenizer(MODEL, revision=MODEL_REVISION)
    with trainer.use_device_mesh():
        if width == 8:
            model = load_snowball_serving_model(
                converter,
                args.weights,
                model_config,
                dtype=trainer.mp.compute_dtype,
                axis_mapping=trainer.parameter_axis_mapping,
            )
        else:
            model = converter.load_pretrained(
                model_config.model_type,
                ref=args.weights,
                config=model_config,
                dtype=trainer.mp.compute_dtype,
                axis_mapping=trainer.parameter_axis_mapping,
            )
        jax.block_until_ready(model)
        loaded = time.monotonic()
        server = InferenceServer.create(config, model=model, tokenizer=tokenizer)
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    try:
        sock = bind_serving_socket(args.host, args.port)
        url = f"http://{args.host}:{sock.getsockname()[1]}"
        with serve_app_background(server.app, sock, name="snowball-native-agentx"):
            if not args.rollout:
                warm_buckets(server, url, tokenizer.encode(" example", add_special_tokens=False)[0])
            receipt = {
                "devices": [d.device_kind for d in devices],
                "jax_version": jax.__version__,
                "model_revision": MODEL_REVISION,
                "load_seconds": loaded - started,
                "warmup_seconds": time.monotonic() - loaded,
                "kv_sharding": model_config.inference_kv_sharding,
                "max_pages": service.max_pages,
                "max_seqs": service.max_seqs,
                "max_seqs_in_prefill": service.max_seqs_in_prefill,
                "max_retained_prompts": service.max_retained_prompts,
                "window_cache_max_pages": service.window_cache_max_pages,
                "prefill_buckets": service.prefill_bucket_sizes,
            }
            args.ready_file.with_name("probe.json").write_text(json.dumps(receipt, indent=2))
            args.ready_file.write_text(url)
            stopped.wait()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
