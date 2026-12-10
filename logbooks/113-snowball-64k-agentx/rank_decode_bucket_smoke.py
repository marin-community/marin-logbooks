# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare full-width and compact rank-local decode on a two-GPU Snowball fixture."""

import dataclasses
import json
import os
import statistics
import time
from pathlib import Path

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.models.snowball import EXPERT_LOCAL_KV_SHARDING, SnowballConfig, SnowballLMHeadModel


def main() -> None:
    devices = jax.devices("gpu")
    assert len(devices) == 2 and all("H100" in device.device_kind for device in devices), devices
    model_config = SnowballConfig(
        vocab_size=256,
        hidden_dim=256,
        intermediate_dim=256,
        shared_expert_intermediate_dim=256,
        num_layers=4,
        num_experts=8,
        num_experts_per_token=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=128,
        max_seq_len=8192,
        sliding_window=512,
        inference_attention_implementation="gpu",
        inference_decode_implementation="unrolled_split_cache",
        inference_decode_token_layout="packed",
        inference_expert_implementation="separate",
        inference_kv_append="separate",
        inference_max_unrolled_prefill_tokens=8192,
        inference_kv_sharding=EXPERT_LOCAL_KV_SHARDING,
    )
    serving = InferenceEngineConfig(
        max_seq_len=8192,
        max_prefill_size=8192,
        max_pages=512,
        page_size=128,
        max_seqs=8,
        max_seqs_in_prefill=4,
        max_tokens_per_round=8,
        max_queued_tokens=8,
        max_rounds=16,
        compute_dtype=jnp.bfloat16,
        prefix_cache="recent_prompts",
        window_cache_max_pages=256,
        return_policy_logprobs=True,
    )
    rng = np.random.default_rng(178)
    prompts = [rng.integers(1, model_config.vocab_size, n).tolist() for n in (4097, 1027, 3079)]
    total_lengths = [256, 7, 127]

    def requests(indices: tuple[int, ...]) -> list[Request]:
        return [
            Request(
                prompts[index],
                index,
                dataclasses.replace(
                    SeqDecodingParams.default(),
                    max_num_tokens=jnp.asarray(len(prompts[index]) + total_lengths[index], jnp.int32),
                    temperature=jnp.array(0.0),
                    key=jax.random.PRNGKey(index),
                ),
                1,
            )
            for index in indices
        ]

    report = {}
    strict_scores = True
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=2)):
        model = SnowballLMHeadModel.init(
            hax.Axis("vocab", model_config.vocab_size), model_config, key=jax.random.key(41)
        )
        model = jax.tree.map(lambda weight: weight.astype(jnp.bfloat16), model)
        full = InferenceEngine.from_model_with_config(model, None, serving)
        compact = InferenceEngine.from_model_with_config(
            model, None, dataclasses.replace(serving, decode_bucket_sizes=(2, 4))
        )
        for name, indices in [("one", (0,)), ("tail", (0, 1, 2))]:
            batch = requests(indices)
            full_result = full.generate(batch)
            compact_result = compact.generate(batch)
            assert full_result.tokens == compact_result.tokens
            assert full_result.finish_reasons == compact_result.finish_reasons
            assert [len(tokens) for tokens in full_result.tokens] == [total_lengths[index] for index in indices]
            score_errors = {}
            for field in ("logprobs", "policy_logprobs"):
                score_pairs = [
                    (np.asarray(expected), np.asarray(actual))
                    for expected, actual in zip(getattr(full_result, field), getattr(compact_result, field), strict=True)
                ]
                score_errors[field] = max(float(np.abs(actual - expected).max()) for expected, actual in score_pairs)
                strict_scores = strict_scores and all(
                    np.allclose(actual, expected, rtol=1e-4, atol=1e-4) for expected, actual in score_pairs
                )

            times = {"full": [], "compact": []}
            for repeat in range(4):
                engines = (("full", full), ("compact", compact))
                for mode, engine in engines[:: 1 if repeat % 2 == 0 else -1]:
                    start = time.monotonic()
                    result = engine.generate(batch)
                    times[mode].append(time.monotonic() - start)
                    assert result.tokens == full_result.tokens
            report[name] = {
                "tokens": sum(total_lengths[index] for index in indices),
                "max_absolute_score_error": score_errors,
                "full_seconds": statistics.median(times["full"]),
                "compact_seconds": statistics.median(times["compact"]),
            }

    result_dir = Path(os.environ["IRIS_OUTPUT_DIR"])
    (result_dir / "rank-decode-bucket-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RANK_DECODE_BUCKET_SMOKE", json.dumps(report), flush=True)
    assert strict_scores, "Compact decode failed the pinned score tolerance"


if __name__ == "__main__":
    main()
