# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""
OpenAI-compatible inference API for Levanter models.

This module provides FastAPI-based endpoints that are compatible with OpenAI's
completions and chat completions APIs, allowing Levanter models to be used as
drop-in replacements for OpenAI models.
"""

import asyncio
import collections
import collections.abc
import logging
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import List, Literal, Optional, Union, cast

import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai.types import Completion, CompletionUsage, Model
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice as ChatCompletionChoice
from openai.types.chat.chat_completion import ChoiceLogprobs
from openai.types.chat.chat_completion_chunk import Choice as ChatCompletionChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.chat.chat_completion_chunk import ChoiceLogprobs as ChunkChoiceLogprobs
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_token_logprob import ChatCompletionTokenLogprob
from openai.types.completion_choice import CompletionChoice, Logprobs
from levanter.inference.engine import (
    GeneratedExpertRoutes,
    GenerationResult,
    InferenceEngine,
    InferenceEngineConfig,
    Request,
    TokenSequenceLogprobs,
)
from levanter.inference.jit_scheduler import FinishReason, SeqDecodingParams
from levanter.inference.utils import INVALID
from levanter.inference.openai_protocol import (
    MAX_POLICY_ID_LENGTH,
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    TokenList,
    TokensRequest,
    TokensResponse,
)
from levanter.models.lm_model import LmHeadModel
from levanter.tokenizers import MarinTokenizer
from levanter.trainer import TrainerConfig

logger = logging.getLogger(__name__)


DEFAULT_MODEL_NAME = "levanter"
RESERVED_CHAT_TEMPLATE_KWARGS = frozenset({"add_generation_prompt", "chat_template", "return_dict", "tokenize"})


@dataclass
class InferenceServerConfig:
    """Configuration for OpenAI-compatible inference server."""

    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    tokenizer: str | None = None

    capture_routes: bool = False
    initial_policy_id: str | None = None

    # Inference service/memory layout configuration
    service: InferenceEngineConfig = field(default_factory=lambda: InferenceEngineConfig(4096))

    model_name: str = DEFAULT_MODEL_NAME
    """Model id this server advertises from ``/v1/models``."""

    # Default generation parameters for API
    temperature: float = 0.7
    seed: int = 42

    batch_timeout: float = 0.1  # seconds to wait for more requests before processing batch
    shutdown_timeout: float = 30.0  # seconds for the inference and batch workers to exit

    host: str = "localhost"
    port: int = 0  # auto-assign port

    def engine_config(self, tokenizer: MarinTokenizer) -> InferenceEngineConfig:
        """Reserve a separate stop sequence for EOS when stop matching is enabled."""
        service = self.service
        if service.max_stop_seqs and service.max_stop_tokens and tokenizer.eos_token_id is not None:
            return replace(service, max_stop_seqs=service.max_stop_seqs + 1)
        return service


@dataclass
class InferenceRequest:
    """Internal request structure for the inference thread"""

    request_id: str
    prompt_tokens: List[int]
    max_tokens: int
    temperature: float
    top_p: float | None
    stop_tokens: list[list[int]] | None
    seed: int | None
    future: asyncio.Future
    n_generations: int = 1
    ignore_eos: bool = False
    expected_policy_id: str | None = None
    echo_logprobs_top_k: int | None = None


@dataclass
class InferenceResponse:
    """Internal response structure for the inference thread"""

    request_id: str
    text: str
    tokens: List[int]
    prompt_tokens: int
    completion_tokens: int
    logprobs: Optional[List[float]] = None
    finish_reason: Literal["length", "stop"] = "stop"
    expert_routes: GeneratedExpertRoutes | None = None
    model_version: int = 0
    policy_id: str | None = None
    echo_token_ids: List[int] | None = None
    echo_logprobs: TokenSequenceLogprobs | None = None


# A callback which replaces the current model.
WeightSource = collections.abc.Callable[[LmHeadModel], LmHeadModel]


def _encode_stop_tokens(stop: Union[str, List[str], None], tokenizer: MarinTokenizer) -> list[list[int]] | None:
    """Keep each stop string as a separate sequence of IDs."""
    if not stop:
        return None
    strings = [stop] if isinstance(stop, str) else stop
    return [ids for string in strings if (ids := tokenizer.encode(string, add_special_tokens=False))] or None


def _resolve(future: asyncio.Future, result: list[InferenceResponse] | Exception) -> None:
    if future.done():
        return
    if isinstance(result, Exception):
        future.set_exception(result)
    else:
        future.set_result(result)


class InferenceContext:
    """Background thread that manages the InferenceEngine and processes requests"""

    def __init__(self, model: LmHeadModel, tokenizer, engine: InferenceEngine, config: InferenceServerConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine
        self.config = config
        self.request_queue: queue.Queue[InferenceRequest] = queue.Queue()
        self._deferred: InferenceRequest | None = None
        self.shutdown_event = threading.Event()
        self._admission_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self._publication_lock = threading.Lock()
        self._publication_pending = threading.Event()
        self._model_version = 0
        self._policy_id = config.initial_policy_id
        self._published_policy_ids: set[str] = set()
        if self._policy_id is not None:
            self._check_policy_update(0, self._policy_id)
            self._published_policy_ids.add(self._policy_id)
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._next_request_id = 0

    def start(self):
        """Start the generation worker."""
        self.inference_thread.start()

    def shutdown(self):
        """Drain the active requests or report a stuck worker."""
        with self._admission_lock:
            self.shutdown_event.set()
        self.inference_thread.join(timeout=self.config.shutdown_timeout)
        if self.inference_thread.is_alive():
            raise TimeoutError("Inference workers still active after the shutdown deadline: generation")

    def unload(self):
        """Unload the inference model to free up resources."""
        logger.info("Unloading inference model...")
        with self._publication_barrier():
            # pyrefly: ignore[bad-assignment]  # unload() deliberately clears the model; reload() restores it
            self.model = None
            self.engine = None  # type: ignore[assignment]
        logger.info("Inference model unloaded.")

    def _check_policy_update(self, expected_version: int | None, policy_id: str | None) -> None:
        if expected_version is not None and expected_version != self._model_version:
            raise ValueError(f"Expected model version {expected_version}, serving {self._model_version}")
        if policy_id is not None and (
            not 0 < len(policy_id) <= MAX_POLICY_ID_LENGTH or policy_id in self._published_policy_ids
        ):
            raise ValueError("A weight update requires a new, nonempty policy ID")

    @contextmanager
    def _publication_barrier(self) -> collections.abc.Iterator[None]:
        with self._publication_lock:
            self._publication_pending.set()
            try:
                with (
                    self.model_lock,
                    self.config.trainer.use_device_mesh(),
                    hax.axis_mapping(self.config.trainer.compute_axis_mapping),
                ):
                    yield
            finally:
                self._publication_pending.clear()

    def publish(self, restore: WeightSource, *, expected_version: int, policy_id: str) -> int:
        """Stage compatible weights while serving, then install at the expected version."""
        with self._publication_lock:
            self._check_policy_update(expected_version, policy_id)
            active, engine = self.model, self.engine
            if active is None or engine is None:
                raise ValueError("Load a serving model before publishing staged weights")
        with (
            self.config.trainer.use_device_mesh(),
            hax.axis_mapping(self.config.trainer.compute_axis_mapping),
        ):
            candidate = restore(active)
            if not engine.can_reuse_cache(candidate):
                raise ValueError("Staged weights must preserve the model structure and array layouts")
            jax.block_until_ready(candidate)

        with self._publication_barrier():
            self._check_policy_update(expected_version, policy_id)
            if engine is not self.engine:
                raise ValueError("Serving engine changed while staging weights")
            self._reset_engine_for_model(engine, candidate)
            return self._commit_policy(candidate, engine, policy_id)

    def reload(
        self, weight_callback: WeightSource, *, expected_version: int | None = None, policy_id: str | None = None
    ) -> int:
        """Install new weights with empty KV state and return the new serving version."""
        with self._publication_barrier():
            self._check_policy_update(expected_version, policy_id)
            model = weight_callback(self.model)
            jax.block_until_ready(model)
            engine = self.engine
            if engine is not None and engine.can_reuse_cache(model):
                self._reset_engine_for_model(engine, model)
            else:
                engine = InferenceEngine.from_model_with_config(
                    model=model,
                    tokenizer=self.tokenizer,
                    config=self.config.engine_config(self.tokenizer),
                    axis_resources=self.config.trainer.compute_axis_mapping,
                )
            return self._commit_policy(model, engine, policy_id)

    @staticmethod
    def _reset_engine_for_model(engine: InferenceEngine, model: LmHeadModel) -> None:
        engine.reset()
        jax.block_until_ready(engine.gen_state)
        engine.model = model

    def _commit_policy(self, model: LmHeadModel, engine: InferenceEngine, policy_id: str | None) -> int:
        self.model, self.engine = model, engine
        self._model_version += 1
        self._policy_id = policy_id
        if policy_id is not None:
            self._published_policy_ids.add(policy_id)
        return self._model_version

    def submit_request(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        stop_tokens: list[list[int]] | None,
        seed: int | None,
        future: asyncio.Future,
        n_generations: int = 1,
        echo_logprobs_top_k: int | None = None,
        ignore_eos: bool = False,
        expected_policy_id: str | None = None,
    ) -> str:
        """Submit a request to the inference queue"""
        request_id = f"req_{self._next_request_id}"
        self._next_request_id += 1

        request = InferenceRequest(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_tokens=stop_tokens,
            seed=seed,
            future=future,
            n_generations=n_generations,
            echo_logprobs_top_k=echo_logprobs_top_k,
            ignore_eos=ignore_eos,
            expected_policy_id=expected_policy_id,
        )

        with self._admission_lock:
            if self.shutdown_event.is_set():
                raise HTTPException(503, "Inference server is shutting down")
            self.request_queue.put(request)
        return request_id

    def _inference_loop(self) -> None:
        with self.config.trainer.use_device_mesh(), hax.axis_mapping(self.config.trainer.compute_axis_mapping):
            while not self.shutdown_event.is_set():
                if self._deferred is None:
                    try:
                        first = self.request_queue.get(timeout=self.config.batch_timeout)
                    except queue.Empty:
                        continue
                else:
                    first, self._deferred = self._deferred, None
                with self.model_lock:
                    try:
                        self._execute_batch(first)
                    except Exception as error:
                        logger.exception("Generation failed")
                        first.future.get_loop().call_soon_threadsafe(_resolve, first.future, error)

        if self._deferred is not None:
            self.request_queue.put(self._deferred)
            self._deferred = None
        while True:
            try:
                request = self.request_queue.get_nowait()
            except queue.Empty:
                break
            error = HTTPException(503, "Inference server is shutting down")
            request.future.get_loop().call_soon_threadsafe(_resolve, request.future, error)

    def _service_request(self, req: InferenceRequest, request_id: int) -> Request:
        stops = list(req.stop_tokens or ())
        service = self.config.service
        if len(stops) > service.max_stop_seqs:
            raise ValueError("Too many stop sequences")
        if req.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if req.echo_logprobs_top_k is not None:
            if req.echo_logprobs_top_k < 1:
                raise ValueError("Echo scoring requires at least one logprob")
            if self.engine.gen_state.decode_state.page_table.ranks > 1:
                raise ValueError("Echo scoring is unavailable with rank-local KV")
        eos = self.tokenizer.eos_token_id
        if not req.ignore_eos and service.max_stop_seqs and service.max_stop_tokens and eos is not None:
            stops.append([eos])
        stop_ids = None
        if stops:
            width = max(map(len, stops))
            padded = [[INVALID] * (width - len(ids)) + ids for ids in stops]
            stop_ids = hax.named(jnp.asarray(padded, dtype=jnp.int32), ("stop_seq", "position"))
        seed = req.seed if req.seed is not None else int(np.random.default_rng().integers(0, 2**32))
        params = SeqDecodingParams(
            max_num_tokens=jnp.array(len(req.prompt_tokens) + req.max_tokens, dtype=jnp.int32),
            stop_tokens=stop_ids,
            temperature=jnp.array(req.temperature, dtype=jnp.float32),
            top_p=jnp.array(1.0 if req.top_p is None else req.top_p, dtype=jnp.float32),
            key=jrandom.PRNGKey(seed),
        )
        return Request(req.prompt_tokens, request_id, params, req.n_generations)

    def _execute_batch(self, first: InferenceRequest) -> None:
        """Admit queued work between decode rounds while holding a single policy version."""
        active: dict[int, InferenceRequest] = {}
        next_id = 0

        def admit(req: InferenceRequest) -> Request | None:
            nonlocal next_id
            if req.future.cancelled():
                return None
            if req.expected_policy_id is not None and req.expected_policy_id != self._policy_id:
                error = HTTPException(409, "Requested policy is no longer active")
                req.future.get_loop().call_soon_threadsafe(_resolve, req.future, error)
                return None
            try:
                request = self._service_request(req, next_id)
                self.engine.validate_generation_requests([request])
            except (ValueError, OverflowError) as error:
                req.future.get_loop().call_soon_threadsafe(_resolve, req.future, HTTPException(400, str(error)))
                return None
            active[next_id] = req
            next_id += 1
            return request

        def poll(available: int) -> list[Request]:
            incoming = []
            while available and not self.shutdown_event.is_set() and not self._publication_pending.is_set():
                if self._deferred is None:
                    try:
                        self._deferred = self.request_queue.get_nowait()
                    except queue.Empty:
                        break
                req = self._deferred
                if available < req.n_generations <= self.engine.config.max_seqs:
                    break
                self._deferred = None
                if (request := admit(req)) is not None:
                    incoming.append(request)
                    available -= req.n_generations
            return incoming

        def responses(req: InferenceRequest, result: GenerationResult) -> list[InferenceResponse]:
            outputs = []
            for index, tokens in enumerate(result.tokens):
                if self.config.capture_routes:
                    if result.expert_routes is None:
                        raise ValueError("Missing expert routes")
                    valid = result.expert_routes[index].valid
                    if len(valid) != len(req.prompt_tokens) + len(tokens) or not valid[:-1].all():
                        raise ValueError("Incomplete route capture at a causal predictor")
                echo_ids = None
                echo_scores = None
                if req.echo_logprobs_top_k is not None:
                    echo_ids = req.prompt_tokens + tokens
                    echo_scores = self.engine.score_token_logprobs(echo_ids, req.echo_logprobs_top_k)
                outputs.append(
                    InferenceResponse(
                        request_id=req.request_id,
                        text=self.tokenizer.decode(tokens, skip_special_tokens=True),
                        tokens=tokens,
                        prompt_tokens=len(req.prompt_tokens),
                        completion_tokens=len(tokens),
                        logprobs=result.logprobs[index] if result.logprobs is not None else None,
                        echo_token_ids=echo_ids,
                        echo_logprobs=echo_scores,
                        finish_reason="length" if result.finish_reasons[index] == FinishReason.LENGTH else "stop",
                        expert_routes=result.expert_routes[index] if result.expert_routes is not None else None,
                        model_version=self._model_version,
                        policy_id=self._policy_id,
                    )
                )
            return outputs

        def complete(request_id: int, result: GenerationResult) -> None:
            req = active.pop(request_id)
            if req.future.cancelled():
                return
            try:
                outputs = responses(req, result)
            except Exception as error:
                req.future.get_loop().call_soon_threadsafe(_resolve, req.future, error)
                return
            req.future.get_loop().call_soon_threadsafe(_resolve, req.future, outputs)

        initial = admit(first)
        if initial is None:
            return
        try:
            self.engine.generate_continuously(
                [initial], on_complete=complete, poll_requests=poll, capture_routes=self.config.capture_routes
            )
        except Exception as error:
            for req in active.values():
                req.future.get_loop().call_soon_threadsafe(_resolve, req.future, error)
            raise


def _health_check() -> dict:
    """Health check endpoint."""
    return {"status": "healthy", "service": "levanter-inference"}


def _sse_event(payload: str) -> str:
    return f"data: {payload}\n\n"


def _chat_completion_events(completion: ChatCompletion) -> collections.abc.Iterator[str]:
    """Render a finished chat completion as an OpenAI server-sent-event stream.

    The engine returns each generation whole, so a choice is delivered as one content chunk
    followed by a chunk carrying its finish reason: the events are well-formed but not
    incremental, and a client sees the whole completion in the first delta it receives.
    """
    for choice in completion.choices:
        logprobs = (
            ChunkChoiceLogprobs(content=choice.logprobs.content, refusal=choice.logprobs.refusal)
            if choice.logprobs is not None
            else None
        )
        content = ChatCompletionChunkChoice(
            index=choice.index,
            delta=ChoiceDelta(role="assistant", content=choice.message.content),
            logprobs=logprobs,
        )
        finish = ChatCompletionChunkChoice(index=choice.index, delta=ChoiceDelta(), finish_reason=choice.finish_reason)
        for chunk_choice in (content, finish):
            chunk = ChatCompletionChunk(
                id=completion.id,
                object="chat.completion.chunk",
                created=completion.created,
                model=completion.model,
                choices=[chunk_choice],
            )
            yield _sse_event(chunk.model_dump_json())
    yield _sse_event("[DONE]")


def _completion_events(completion: Completion) -> collections.abc.Iterator[str]:
    """Render a finished text completion as an OpenAI server-sent-event stream.

    The streaming and non-streaming completion payloads share a shape, so each choice rides
    its own event. As with chat, the events are well-formed but not incremental.
    """
    for choice in completion.choices:
        chunk = Completion(
            id=completion.id,
            object="text_completion",
            created=completion.created,
            model=completion.model,
            choices=[choice],
        )
        yield _sse_event(chunk.model_dump_json())
    yield _sse_event("[DONE]")


def _decoded_token_pieces(tokenizer: MarinTokenizer, token_ids: List[int]) -> List[str]:
    return [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in token_ids]


def _token_text_offsets(tokens: List[str]) -> List[int]:
    offsets = []
    offset = 0
    for token in tokens:
        offsets.append(offset)
        offset += len(token)
    return offsets


@dataclass(frozen=True)
class CompletionLogprobData:
    tokens: List[str]
    token_logprobs: List[float]
    top_logprobs: List[dict[str, float]]
    text_offset: List[int]


def _completion_logprobs(
    tokenizer: MarinTokenizer,
    token_ids: List[int],
    sequence_logprobs: TokenSequenceLogprobs,
) -> CompletionLogprobData:
    tokens = _decoded_token_pieces(tokenizer, token_ids)
    if len(tokens) != len(sequence_logprobs.token_logprobs):
        raise ValueError(f"Expected {len(tokens)} token logprobs, got {len(sequence_logprobs.token_logprobs)}")
    if len(tokens) != len(sequence_logprobs.top_token_logprobs):
        raise ValueError(
            f"Expected {len(tokens)} top-logprob entries, got {len(sequence_logprobs.top_token_logprobs)}"
        )

    top_logprobs = [
        {
            tokenizer.decode([token_id], skip_special_tokens=False): logprob
            for token_id, logprob in token_logprobs.items()
        }
        for token_logprobs in sequence_logprobs.top_token_logprobs
    ]
    return CompletionLogprobData(
        tokens=tokens,
        token_logprobs=sequence_logprobs.token_logprobs,
        top_logprobs=top_logprobs,
        text_offset=_token_text_offsets(tokens),
    )


def _completion_prompts(
    prompt: str | list[str] | list[int] | list[list[int]],
) -> collections.abc.Sequence[str | list[int]]:
    if isinstance(prompt, str):
        return [prompt]
    if not prompt:
        raise HTTPException(status_code=400, detail="A completion request needs at least one prompt")
    if isinstance(prompt[0], int):
        return [cast(list[int], prompt)]
    return cast(list[str] | list[list[int]], prompt)


async def _create_completion(ctx: InferenceContext, request: CompletionRequest) -> Completion:
    """Create a text completion using OpenAI API format."""
    try:
        prompts = _completion_prompts(request.prompt)
        if request.max_tokens <= 0 or (request.n is not None and request.n < 1):
            raise HTTPException(400, "Expected positive max_tokens and n")
        if request.return_token_ids and request.stream:
            raise HTTPException(400, "Token IDs require a non-streaming completion")
        if request.expected_logprob_mode is not None:
            if request.echo:
                raise HTTPException(400, "Score mode applies only to generated tokens")
            if request.expected_logprob_mode != ctx.config.service.logprob_mode:
                raise HTTPException(409, "Requested scoring mode is unavailable")
        stop_tokens = _encode_stop_tokens(request.stop, ctx.tokenizer)
        if request.stop_token_ids:
            if any(token < 0 or token >= ctx.model.Vocab.size for token in request.stop_token_ids):
                raise HTTPException(400, "Stop token ID outside the model vocabulary")
            stop_tokens = (stop_tokens or []) + [[token] for token in request.stop_token_ids]

        # Create futures for all prompts
        futures = []
        choices = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        prompt_token_lists: List[List[int]] = []
        echo_logprobs_top_k = int(request.logprobs) if request.echo and request.logprobs is not None else None

        for prompt in prompts:
            if isinstance(prompt, str):
                prompt_tokens = ctx.tokenizer.encode(prompt, add_special_tokens=False)
            else:
                prompt_tokens = prompt
                if any(token < 0 or token >= ctx.model.Vocab.size for token in prompt_tokens):
                    raise HTTPException(400, "Token ID outside the model vocabulary")
            if not prompt_tokens:
                raise HTTPException(400, "Expected at least one prompt token")
            scored_token_budget = len(prompt_tokens) + request.max_tokens
            if echo_logprobs_top_k is not None and scored_token_budget > ctx.config.service.max_seq_len:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "echo logprobs are not supported when prompt tokens plus max_tokens exceeds "
                        f"max_seq_len={ctx.config.service.max_seq_len}"
                    ),
                )
            if isinstance(prompt, list) and scored_token_budget > ctx.config.service.max_seq_len:
                raise HTTPException(400, "Token prompt plus max_tokens exceeds max_seq_len")
            prompt_token_lists.append(prompt_tokens)
            total_prompt_tokens += len(prompt_tokens)

        for prompt_tokens in prompt_token_lists:
            # Create future for this request
            future: asyncio.Future = asyncio.Future()
            futures.append(future)

            # Submit to inference thread
            ctx.submit_request(
                prompt_tokens=prompt_tokens,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stop_tokens=stop_tokens,
                seed=request.seed,
                future=future,
                n_generations=request.n or 1,
                echo_logprobs_top_k=echo_logprobs_top_k,
                ignore_eos=request.ignore_eos,
                expected_policy_id=request.expected_policy_id,
            )

        # Wait for all results
        results: List[List[InferenceResponse]] = await asyncio.gather(*futures)

        # Format responses
        choice_idx = 0
        for prompt, result in zip(prompts, results, strict=True):
            for generation in result:
                choice_text = generation.text
                if request.echo:
                    prefix = prompt if isinstance(prompt, str) else ctx.tokenizer.decode(prompt)
                    choice_text = prefix + choice_text

                # Format logprobs if available
                logprobs = None
                if request.logprobs is not None:
                    if request.echo:
                        if generation.echo_token_ids is None or generation.echo_logprobs is None:
                            raise RuntimeError("Echo logprobs requested but missing from generation result.")
                        echo_logprobs = _completion_logprobs(
                            ctx.tokenizer,
                            generation.echo_token_ids,
                            generation.echo_logprobs,
                        )
                        logprobs = Logprobs(
                            tokens=echo_logprobs.tokens,
                            token_logprobs=echo_logprobs.token_logprobs,
                            text_offset=echo_logprobs.text_offset,
                            top_logprobs=echo_logprobs.top_logprobs,
                        )
                    else:
                        # Convert logprobs to API format
                        generated_tokens = generation.tokens

                        # Create token logprobs in OpenAI format
                        tokens = []
                        token_logprobs = []
                        if generation.logprobs:
                            for token_id, lp in zip(generated_tokens, generation.logprobs):
                                # Use convert_ids_to_tokens to preserve BPE format
                                token_str = ctx.tokenizer.convert_ids_to_tokens(token_id)
                                tokens.append(token_str)
                                token_logprobs.append(float(lp))

                        logprobs = Logprobs(
                            tokens=tokens,
                            token_logprobs=token_logprobs,
                            text_offset=None,
                            top_logprobs=None,
                        )

                choice = CompletionChoice(
                    text=choice_text,
                    index=choice_idx,
                    finish_reason=generation.finish_reason,
                    logprobs=logprobs,
                )
                if request.return_token_ids:
                    metadata: dict[str, object] = {
                        "token_ids": generation.tokens,
                        "model_version": generation.model_version,
                        "policy_id": generation.policy_id,
                    }
                    if not request.echo and request.logprobs is not None:
                        metadata["logprob_mode"] = ctx.config.service.logprob_mode
                    choice = choice.model_copy(update=metadata)
                choices.append(choice)
                total_completion_tokens += generation.completion_tokens
                choice_idx += 1

        return Completion(
            id=f"cmpl-{uuid.uuid4().hex[:8]}",
            object="text_completion",
            created=int(time.time()),
            model=request.model,
            choices=choices,
            usage=CompletionUsage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            ),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error in completion.", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _compute_tokens(
    messages: list[ChatMessage],
    tokenizer: MarinTokenizer,
    tools: list[dict[str, object]] | None = None,
    chat_template_kwargs: dict[str, object] | None = None,
) -> List[int]:
    """Encode a conversation with the tokenizer's chat template.

    A model with no chat template cannot represent a conversation, so a chat request against one
    is rejected rather than rendered into some invented format the model never saw. Base and
    midtrained checkpoints are served through ``/v1/completions`` instead.
    """
    if tokenizer.chat_template is None:
        raise HTTPException(
            status_code=400,
            detail="This model has no chat template; use /v1/completions, or serve it with a chat template.",
        )
    dict_messages = [msg.model_dump(exclude_none=True) for msg in messages]
    template_kwargs = dict(chat_template_kwargs or {})
    overridden = sorted(RESERVED_CHAT_TEMPLATE_KWARGS.intersection(template_kwargs))
    if overridden:
        names = ", ".join(overridden)
        raise HTTPException(status_code=400, detail=f"chat_template_kwargs may not override: {names}")
    if tools is not None:
        template_kwargs["tools"] = tools
    # return_dict=False pins the token ids to a flat list; tokenizers otherwise hand back a
    # BatchEncoding here, which is the shape the rest of this module cannot use.
    result = tokenizer.apply_chat_template(
        dict_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        **template_kwargs,
    )
    assert isinstance(result, list)
    return result


async def _fetch_tokens(ctx: InferenceContext, request: TokensRequest) -> TokensResponse:
    """Fetch tokenized prompts after system prompt injection and encoding."""
    try:
        results = []
        for messages in request.message_list:
            token_ids = _compute_tokens(messages, ctx.tokenizer)
            results.append(TokenList(tokens=token_ids))

        return TokensResponse(results=results)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error in tokenization.", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _create_chat_completion(ctx: InferenceContext, request: ChatCompletionRequest) -> ChatCompletion:
    """Create a chat completion using OpenAI API format."""
    try:
        # Convert Pydantic models to dicts for tokenizer
        prompt_tokens = _compute_tokens(
            request.messages,
            ctx.tokenizer,
            request.tools,
            request.chat_template_kwargs,
        )

        stop_tokens = _encode_stop_tokens(request.stop, ctx.tokenizer)

        # Create future and submit request
        future: asyncio.Future = asyncio.Future()
        max_tokens = request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
        ctx.submit_request(
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop_tokens=stop_tokens,
            seed=request.seed,
            future=future,
            n_generations=request.n or 1,
        )

        # Wait for result
        results: List[InferenceResponse] = await future

        # Format response
        choices = []
        total_completion_tokens = 0

        for i, generation in enumerate(results):
            # Format logprobs if available
            logprobs = None
            if request.logprobs:
                generated_tokens = generation.tokens

                # Create content logprobs in OpenAI format
                content_logprobs = []
                assert generation.logprobs is not None, "Logprobs requested but missing in generation result"
                for token_id, lp in zip(generated_tokens, generation.logprobs, strict=True):
                    # Use convert_ids_to_tokens to preserve BPE format (e.g., Ġ for spaces)
                    # This allows the client to round-trip: convert_tokens_to_ids(token_str) == token_id
                    token_str = ctx.tokenizer.convert_ids_to_tokens(token_id)
                    content_logprobs.append(
                        ChatCompletionTokenLogprob(
                            token=token_str,
                            logprob=float(lp),
                            bytes=list(token_str.encode("utf-8")),
                            top_logprobs=[],
                        )
                    )

                logprobs = ChoiceLogprobs(content=content_logprobs)

            choices.append(
                ChatCompletionChoice(
                    index=i,
                    message=ChatCompletionMessage(role="assistant", content=generation.text),
                    finish_reason=generation.finish_reason,
                    logprobs=logprobs,
                )
            )
            total_completion_tokens += generation.completion_tokens

        response = ChatCompletion(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            object="chat.completion",
            created=int(time.time()),
            model=request.model,
            choices=choices,
            usage=CompletionUsage(
                prompt_tokens=len(prompt_tokens),
                completion_tokens=total_completion_tokens,
                total_tokens=len(prompt_tokens) + total_completion_tokens,
            ),
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat completion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


class InferenceServer:
    """Wraps a FastAPI server around the inference context.

    Provides OpenAI compatible endpoints for text and chat completions.
    """

    _server: uvicorn.Server | None
    app: FastAPI
    config: InferenceServerConfig
    inference_context: InferenceContext

    def __init__(self, config: InferenceServerConfig, inference_context: InferenceContext, app: FastAPI):
        """Initialize the inference server with pre-built components.

        Use InferenceServer.create() to build a new server instance.
        """
        self.config = config
        self.inference_context = inference_context
        self.app = app
        self._server = None

    @staticmethod
    def create(config: InferenceServerConfig, model: LmHeadModel, tokenizer: MarinTokenizer) -> "InferenceServer":
        """Create and initialize a new InferenceServer.

        This factory method loads the model, tokenizer, and creates all necessary
        components for the inference server.
        """
        service = InferenceEngine.from_model_with_config(
            model=model,
            tokenizer=tokenizer,
            config=config.engine_config(tokenizer),
            axis_resources=config.trainer.compute_axis_mapping,
        )

        # Create and start inference thread
        inference_context = InferenceContext(model, tokenizer, service, config)
        inference_context.start()

        # Create FastAPI app with initialized context
        app = InferenceServer._create_app(inference_context)
        return InferenceServer(config, inference_context, app)

    @staticmethod
    def _create_app(inference_context: InferenceContext) -> FastAPI:
        """Create and configure the FastAPI application."""
        app = FastAPI(title="Levanter Inference Service", version="1.0.0")
        model_name = inference_context.config.model_name

        # Register routes with thin wrappers that call helper functions
        @app.get("/health")
        async def health_check():
            return _health_check()

        @app.get("/v1/models")
        async def list_models() -> dict:
            model = Model(id=model_name, object="model", created=int(time.time()), owned_by="levanter")
            return {
                "object": "list",
                "data": [
                    {**model.model_dump(mode="json"), "max_model_len": inference_context.engine.config.max_seq_len}
                ],
            }

        # A streaming request returns a StreamingResponse, which FastAPI passes through
        # untouched; `response_model` still describes the non-streaming body.
        @app.post("/v1/chat/completions", response_model=ChatCompletion)
        async def create_chat_completion(request: ChatCompletionRequest):
            completion = await _create_chat_completion(inference_context, request)
            if not request.stream:
                return completion
            return StreamingResponse(_chat_completion_events(completion), media_type="text/event-stream")

        @app.post("/v1/completions", response_model=Completion)
        async def create_completion(request: CompletionRequest):
            completion = await _create_completion(inference_context, request)
            if not request.stream:
                return completion
            return StreamingResponse(_completion_events(completion), media_type="text/event-stream")

        @app.post("/v1/tokens", response_model=TokensResponse)
        async def fetch_tokens(request: TokensRequest) -> TokensResponse:
            return await _fetch_tokens(inference_context, request)

        return app

    def unload(self):
        """Unload the inference model to free up resources."""
        self.inference_context.unload()

    def reload(self, weight_callback: WeightSource):
        """Reload the model weights using the provided callback.

        Args:
            weight_callback: Function that takes the current model and returns new model
        """
        self.inference_context.reload(weight_callback)

    def publish(self, restore: WeightSource, *, expected_version: int, policy_id: str) -> int:
        """Install a compatible policy snapshot after the current requests finish."""
        return self.inference_context.publish(restore, expected_version=expected_version, policy_id=policy_id)

    def address(self):
        """Get the full address the server is running on."""
        for server in self._server.servers:
            for sock in server.sockets:
                addr = sock.getsockname()
                host, port = addr[0], addr[1]
                # handle weird ipv6 localhost address which confuses clients
                if host == "::1" or host == ":1":
                    host = "localhost"
                return f"{host}:{port}"
        return None

    def port(self):
        """Get the port the server is running on."""
        if self.config.port > 0:
            return self.config.port

        # query the uvicorn server socket list for the port
        for server in self._server.servers:
            for sock in server.sockets:
                addr = sock.getsockname()
                return addr[1]

        return None

    def serve(self):
        with self.shutdown_on_exit():
            logger.info(f"Starting Levanter inference server on {self.config.host}:{self.config.port}")
            self._server = uvicorn.Server(uvicorn.Config(self.app, host=self.config.host, port=self.config.port))
            self._server.run()

    async def serve_async(self):
        with self.shutdown_on_exit():
            logger.info(f"Starting Levanter inference server on {self.config.host}:{self.config.port}")
            config = uvicorn.Config(self.app, host=self.config.host, port=self.config.port)
            self._server = uvicorn.Server(config)
            await self._server.serve()

    @contextmanager
    def shutdown_on_exit(self) -> collections.abc.Iterator[None]:
        """Shut down after serving. Log a timeout during error recovery."""
        try:
            yield
        except BaseException:
            try:
                self.shutdown()
            except TimeoutError:
                logger.exception("Shutdown failed during error recovery")
            raise
        else:
            self.shutdown()

    def shutdown(self):
        """Shut down the inference context, raising on a worker timeout."""
        self.inference_context.shutdown()
