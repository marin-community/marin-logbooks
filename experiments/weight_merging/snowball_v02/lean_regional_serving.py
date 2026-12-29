# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the frozen Lean candidate and join two replicas for regional evaluation."""

import argparse
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import replace
from pathlib import Path

import httpx
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import EndpointAccess, JobName
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.dashboard_server import bind_serving_socket, serve_app_background
from marin.inference.http_proxy import forwardable_request_headers, forwardable_response_headers
from marin.inference.iris import RemoteInferenceSession, prepare_inference, serve_inference
from marin.inference.types import OpenAIEndpoint, RunningModel
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

MODEL_CONFIG = Path("experiments/lean_snowball/model-arm3-both-7p26-hf-262k.yaml")
TOKENIZER = "open-athena/Marin-Snowball-67B-A2B-v0.2"
TOKENIZER_REVISION = "b6bec6aa5681a117ac511ed92538df652684c877"
logger = logging.getLogger(__name__)


def regional_accelerator(cluster: str) -> AcceleratorChoice:
    """Select the local GPU shape while retaining eight data-parallel ranks."""
    gpu_type, gpu_count = {"cw-us-east-08a": ("GB200", 4), "cw-us-east-02a": ("H100", 8)}[cluster]
    return AcceleratorChoice(Platform.GPU, gpu_type=gpu_type, gpu_count=gpu_count, target_cluster=cluster)


def remote_serve(variant: str, weights: str, cluster: str, stage_root: str | None = None) -> None:
    """Serve one eight-rank replica from verified local weights."""
    configure_coreweave_s3()
    if stage_root:
        context = iris_ctx()
        if context.client is None or context.job_id is None or not stage_root.startswith("sv02m-"):
            raise ValueError("The stage predecessor must be a campaign root in this Iris region")
        context.client.job(JobName.root(context.job_id.user, stage_root)).wait(timeout=float("inf"))
    if not StoragePath(prefix_join(weights, ".verified-copy-manifest.json")).exists():
        raise ValueError("The verified regional checkpoint manifest is required")
    name = f"sv02m-{variant}-compiler"
    original = load_model_config(MODEL_CONFIG)
    accelerator = regional_accelerator(cluster)
    assert accelerator.gpu_type is not None
    model = replace(
        original,
        name=name,
        location=weights,
        revision=None,
        identity=f"sv02m-{variant}",
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REVISION,
        resource_hint=replace(original.resource_hint, gpu={accelerator.gpu_type: accelerator.gpu_count}),
    )
    config = inference_config_for_model(
        model,
        accelerator,
        env_vars={},
        priority=priority_band_value("batch"),
        api_model=name,
        secret_refs=("secret/tasks/users/me/evals",),
    )
    with serve_inference(prepare_inference(config)) as session:
        logger.info("REGIONAL_CANDIDATE_READY %s", session.endpoint_name)
        for job in session.jobs:
            job.wait()


def _relay_app(upstreams: tuple[str, ...], concurrency: int, request_timeout: float) -> Starlette:
    active = [0] * len(upstreams)

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
        async with AsyncExitStack() as stack:
            app.state.clients = [
                await stack.enter_async_context(httpx.AsyncClient(base_url=url, limits=limits, timeout=request_timeout))
                for url in upstreams
            ]
            yield

    async def relay(request: Request):
        body = await request.body()
        index = min(range(len(active)), key=active.__getitem__)
        client = request.app.state.clients[index]
        outgoing = client.build_request(
            request.method,
            request.url.path,
            params=request.query_params,
            content=body,
            headers=forwardable_request_headers(request.headers),
        )
        active[index] += 1
        try:
            response = await client.send(outgoing, stream=True)
        except httpx.HTTPError:
            active[index] -= 1
            return JSONResponse({"error": "Regional inference transport failed"}, status_code=502)
        except BaseException:
            active[index] -= 1
            raise
        if response.is_error:
            active[index] -= 1
            await response.aclose()
            return JSONResponse({"error": "Regional inference rejected the request"}, status_code=response.status_code)

        async def stream() -> AsyncIterator[bytes]:
            try:
                async for block in response.aiter_raw():
                    yield block
            except httpx.HTTPError:
                raise RuntimeError("Regional inference stream failed") from None
            finally:
                active[index] -= 1
                await response.aclose()

        return StreamingResponse(
            stream(), status_code=response.status_code, headers=forwardable_response_headers(response.headers)
        )

    return Starlette(
        routes=[Route("/v1/{path:path}", relay, methods=["GET", "POST"]), Route("/tokenize", relay, methods=["POST"])],
        lifespan=lifespan,
    )


@contextmanager
def relay_candidate(
    endpoints: tuple[str, ...], model: str, concurrency: int, request_timeout: float
) -> Iterator[RemoteInferenceSession]:
    """Verify both local Iris endpoints and distribute in-flight requests between them."""
    if len(set(endpoints)) != 2 or len(endpoints) != 2:
        raise ValueError("The regional candidate requires two distinct Iris endpoints")
    context = iris_ctx()
    if context.client is None:
        raise RuntimeError("The regional relay requires an Iris task context")
    origins = tuple(context.client.resolve_endpoint(endpoint).rstrip("/") for endpoint in endpoints)
    try:
        for origin in origins:
            response = httpx.get(f"{origin}/v1/models", timeout=30)
            response.raise_for_status()
            if model not in {item["id"] for item in response.json()["data"]}:
                raise ValueError("The regional candidate reported a different model")
    except httpx.HTTPError:
        raise RuntimeError("A regional candidate endpoint is unavailable") from None
    job_info = get_job_info()
    if job_info is None:
        raise RuntimeError("The regional relay requires an Iris task context")
    endpoint_name = f"{iris_ctx().job_id}/regional-candidate"
    app = _relay_app(origins, concurrency, request_timeout)
    with bind_serving_socket("0.0.0.0", 0) as listener:
        address = f"http://{job_info.advertise_host}:{listener.getsockname()[1]}"
        with (
            serve_app_background(app, listener, name="regional-candidate-relay", log_level="warning"),
            context.registry.registered(endpoint_name, address, {}, access=EndpointAccess.ENDPOINT_ACCESS_PRIVATE),
        ):
            yield RemoteInferenceSession(
                model=RunningModel(OpenAIEndpoint(f"{address}/v1", model), tokenizer=TOKENIZER),
                jobs=(),
                endpoint_name=endpoint_name,
                endpoint_health_timeout_seconds=30,
                streaming=True,
                tensor_parallel_size=1,
                backend_name="vllm",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("verified_checkpoint")
    parser.add_argument("--cluster", choices=("cw-us-east-08a", "cw-us-east-02a"), default="cw-us-east-08a")
    parser.add_argument("--wait-for-stage-root")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    remote_serve(args.variant, args.verified_checkpoint, args.cluster, args.wait_for_stage_root)


if __name__ == "__main__":
    main()
