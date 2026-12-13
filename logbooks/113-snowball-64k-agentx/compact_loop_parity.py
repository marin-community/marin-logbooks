"""Exercise compact banks through the native engine with a retained prompt and a continuation."""

import dataclasses
import json
import runpy

from haliax import Axis
import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.models.snowball import SnowballLMHeadModel


def measure(model, loop):
    model = dataclasses.replace(model.with_split_decode_cache(), compact_loop=loop)
    config = InferenceEngineConfig(
        max_seq_len=32,
        max_pages=32,
        window_cache_max_pages=22,
        max_retained_prompts=2,
        compute_dtype=jnp.float32,
        page_size=2,
        max_rounds=2,
        max_seqs=2,
        max_queued_tokens=8,
        max_seqs_in_prefill=2,
        max_prefill_size=24,
    )
    engine = InferenceEngine.from_model_with_config(model, tokenizer=None, config=config)
    prompt = [2, 7, 4, 9, 6, 10, 11, 18, 3]
    evidence = []
    for i, suffix in enumerate(([], [], [5, 14, 8])):
        tokens = prompt + suffix
        params = dataclasses.replace(SeqDecodingParams.default(), max_num_tokens=jnp.int32(len(tokens) + 4))
        result = engine.generate([Request(tokens, i, params, n_generations=1)])
        evidence.append((list(result.tokens[0]), np.asarray(result.logprobs[0]).tolist()))
    engine.reset()
    return evidence


if __name__ == "__main__":
    tiny = runpy.run_path("lib/levanter/tests/test_snowball.py")["_tiny_config"]
    with jax.set_mesh(compact_grug_mesh()):
        config = tiny(num_layers=10, sliding_window=3, initializer_std=0.1)
        base = SnowballLMHeadModel.init(Axis("vocab", config.vocab_size), config, key=jax.random.key(21))
        expected = measure(base, None)
        for mode in ("unroll", "group", "scan"):
            actual = measure(base, mode)
            for (tokens, scores), (rt, rs) in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(tokens, rt)
                np.testing.assert_allclose(scores, rs, atol=1e-5, rtol=1e-5)
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "tokens": [x[0] for x in actual],
                        "worst_score_delta": max(
                            abs(a - b) for (_, x), (_, y) in zip(actual, expected) for a, b in zip(x, y)
                        ),
                    }
                ),
                flush=True,
            )
