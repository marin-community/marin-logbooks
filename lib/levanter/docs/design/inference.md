# Draft Design Document for Inference

> **Note**: This document contains the technical design and architecture for
> the inference server.

## References

* [JAX LLM Example](https://github.com/jax-ml/jax-llm-examples/blob/b282713880943cebe7183815918fb7dd60922b14/llama3/llama3_jax/model.py) <-- pretty basic kv cache, but easy to follow
* [Fancier JAX LLM Example](https://github.com/jax-ml/jax-llm-examples/pull/22/files)

### MaxText

* [Page Manager](https://github.com/AI-Hypercomputer/maxtext/blob/eac885edb371e6141a2bb784f9060f816ce17b23/MaxText/inference/page_manager.py)
* [Paged Attention](https://github.com/AI-Hypercomputer/maxtext/blob/main/MaxText/inference/paged_attention.py#L298)
* [Jetstream](https://github.com/AI-Hypercomputer/JetStream) <-- session management and such
* [MaxEngine](https://github.com/AI-Hypercomputer/maxtext/blob/main/MaxText/maxengine.py) <-- maxtext impl of jetstream protocol

### EasyDel

* [VSurge](https://github.com/erfanzar/EasyDeL/tree/main/easydel/inference/vsurge)

### JAX Repo

- [Ragged Paged Attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py)

### Nano-VLLM

torch, not much interesting here given jetstream. focused on batch inference I think?

* https://github.com/GeeeekExplorer/nano-vllm/

### SGLang

* [SGLang](https://github.com/sgl-project/sglang)

## Architecture Overview

**Goal**: Expose Levanter models via an OpenAI-compatible HTTP API with streaming, batching, and scheduler-backed decoding. Reuse `src/levanter/main/sample_lm.py` and dependencies: `JitScheduler`, `DecodeState`, `PageTable`, `KvPageCache`, `Sampler`, tokenizer/HF loader, and `TrainerConfig` device mesh setup.

**Core Architecture**:
- Reuse `run_generation_loop`, `_one_round`, and `GenState` patterns from `src/levanter/main/sample_lm.py` but extract into a reusable service.
- Maintain decode state in a long-lived service object that owns: `JitScheduler`, `PageTable`, `KvPageCache`, `DecodeState`, `Sampler`, `tokenizer`, and the `LlamaLMHeadModel` (or other `LmHeadModel`).
- Requests enqueue prompt tokens into the service; a background loop performs prefill+decode rounds and streams tokens back to callers.
- Keep JIT-safety: no Python control flow in jitted sections; use existing named-jit and Equinox modules.

## Technical Design

### Service architecture

`InferenceServer` serves the OpenAI endpoints. Its generation worker admits
queued requests between rounds of `InferenceEngine.generate_continuously`.
The engine releases a slot once that choice finishes and returns a request
when all its choices finish. A request that cannot fit in the page pool
fails before admission.

### Paged KV attention

Use `levanter.layers.paged_attention.ragged_paged_attention_append` to write new keys
and values and attend to the updated cache. Omit the keys and values to attend
to an already populated cache. The operation takes the scheduler's
`PageBatchInfo` and returns attention output and the resulting cache.

TPU v5p and v6e use RPA v3 by default for BF16 queries and cache pages with
128-wide heads, 128-token pages, and a static attention scale. Select
`tpu_rpa_v3` to request the same kernel explicitly.

Set a maximum fused query width to enable fused writes. The new positions
must form a contiguous suffix in private writable pages for each sequence.
The separate write path uses the scheduler's explicit destinations.

### Snowball on GPUs

Set `SnowballConfig.inference_kv_sharding="expert_local"` on an explicit
expert mesh to store each request's KV pages on one GPU. Use BF16 and one
generation per request. Choose `max_pages`, `window_cache_max_pages`,
`max_seqs` and prefill capacities divisible by the expert count. Set
`max_tokens_per_round` to the number of slots and leave decode buckets
empty. The engine validates the sliding-window budget at startup.

The prefill kernel reads compatible 128-token pages directly on Hopper.
Blackwell gathers the visible KV rows for segmented attention. Decode
splits the context across blocks on the owning GPU. Set
`max_retained_prompts` to reuse whole prompt pages across requests.
The cache can resume a prefix only while its sliding-window tail remains
resident.

For in-process rollouts, call `engine.generate(requests, capture_routes=True)`.
Each choice carries expert IDs indexed by layer, position and expert slot.
Use the validity mask to exclude the last sampled token, which has yet to
enter the model. To publish a checkpoint, call `publish_snowball_checkpoint`
with the learner's policy version and the expected serving version. The
server stages the new model, drains active requests and invalidates cached
pages and routes before admitting requests on the new version.

### API design

`/v1/completions` accepts text, token IDs, or a batch of either. Token
prompts must leave room for the entire requested output. Send
`ignore_eos=true` for fixed-length replay and omit explicit stops. Use
`return_token_ids=true` on non-streaming requests for generated IDs, the
model version and the policy ID. An unexpected `expected_policy_id` or
`expected_logprob_mode` returns HTTP 409. For chat requests,
`max_completion_tokens` takes precedence over `max_tokens`.

### Performance Considerations
- **JIT Compilation**: Warmup generation on startup to trigger JIT compilation
- **Memory Management**: Efficient KV cache page allocation and deallocation
- **Batching**: Support for concurrent requests with `JitScheduler`
- **Streaming**: Server-Sent Events (SSE) for real-time token streaming

After the HTTP serving loop exits, shutdown gives the admission and generation workers a shared deadline. The default is 30 seconds and can be set with `InferenceServerConfig.shutdown_timeout`.
If a worker is still active at the deadline, shutdown raises `TimeoutError`. If serving already failed, its exception propagates and the shutdown timeout is logged.

## File/Code References
- `src/levanter/main/sample_lm.py`: `SampleLmConfig`, `_load_model`, `GenState`, `run_generation_loop`, `_one_round`, `extract_outputs`.
- `src/levanter/inference/jit_scheduler.py`: `JitScheduler`, `DecodeState`, `SeqDecodingParams`.
- `levanter.inference.page_table.PageTable`, `levanter.layers.kv_cache.KvPageCache`.
- `levanter.layers.sampler.Sampler`.
- `levanter.models.llama.LlamaLMHeadModel` and `levanter.models.lm_model.LmHeadModel`.
- `levanter.compat.hf_checkpoints.HfLmCheckpointConverter`, `load_tokenizer`.
- `levanter.trainer.TrainerConfig` and `levanter.utils.jax_utils.use_cpu_device`.

## Implementation Notes

### Current Status
- Basic FastAPI server with `/v1/completions` endpoint implemented
- `GenerationService` with single-sequence generation working
- Warmup JIT compilation on startup implemented
- Health check endpoint (`/healthz`) functional
- Accurate token counting using actual tokenizer instead of rough estimates
- End-to-end testing completed successfully with tiny HF model on CPU

### Key Design Decisions
- **Optional Dependencies**: FastAPI and Uvicorn are optional `serve` dependencies
- **Configuration**: Uses `draccus` for configuration management, consistent with other Levanter components
- **Error Handling**: Comprehensive error reporting with proper HTTP status codes
- **Logging**: Structured logging with configurable verbosity levels

### Short-convolution state

Each request slot keeps the last `kernel_size - 1` convolution inputs.
Packed prefill and decode convolve each contiguous chunk in parallel. A tap
that reaches before the start of a chunk reads from the request's slot. The
end of each chunk supplies the history for the next step.
Position-zero inputs clear history on slot reuse. Cloning copies history into
the new slot, so the two continuations can update it independently. Resetting
the cache clears every slot.

The current history describes the processed prefix at one position. Reusing KV
pages for an earlier prefix requires restoring the convolution history at that
position, or recomputing it.
