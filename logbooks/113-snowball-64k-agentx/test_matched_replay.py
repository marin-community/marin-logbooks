# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise logical ingress windows and rank hints through HTTP completions."""

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from audit_h100_cohort import audit_arm, audit_matched
from cohort_makespan import Ingress, TraceRouting, Turn, ordered_turns, replay, vllm_ingresses


@pytest.mark.parametrize("vllm_endpoints", [1, 2])
@pytest.mark.parametrize("hints_enabled", [False, True])
def test_matched_replay_preserves_trace_order_and_branch_affinity(tmp_path, hints_enabled, vllm_endpoints):
    turns = []
    for copy in range(2):
        for family in ("short", "long"):
            root = f"{copy}/{family}"
            for index, parents in enumerate(((), (0,), (0,), (1, 2))):
                turns.append(
                    Turn((root, index), root, tuple((root, i) for i in parents), [1, 2], 3, f"{root}/{index}", root)
                )

    hints = None
    if hints_enabled:
        hints = tmp_path / "cost.json"
        hints.write_text(json.dumps({"short": 2, "long": 10}))
    ordered, digest = ordered_turns(turns, hints)
    routed = {}

    async def serve(request):
        body = await request.json()
        request_id = request.headers["X-Request-ID"]
        routed[request_id] = (
            request.headers["X-Session-ID"],
            request.headers.get("X-Data-Parallel-Rank"),
            request.match_info["ingress"],
        )
        return web.json_response({"usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3}})

    async def compare():
        app = web.Application()
        app.router.add_post("/{ingress}/v1/completions", serve)
        async with TestServer(app) as server:
            native_urls = [Ingress(str(server.make_url(f"/{i}"))) for i in range(2)]
            compiled = vllm_ingresses(
                [str(server.make_url(f"/vllm{i}")) for i in range(vllm_endpoints)],
                dp_size=8 // vllm_endpoints,
                windows=2,
            )
            results = []
            for targets in (native_urls, compiled):
                result = await replay(
                    targets, "model", ordered, 4, routing=TraceRouting.STRIPED, active_traces_per_replica=1
                )
                result.update(
                    cohort_sha256="fixture",
                    routing="striped",
                    active_traces_per_replica=1,
                    trace_priority="historical-cost" if digest else "fifo",
                    trace_cost_hints_sha256=digest,
                )
                cohort = dict(cohort_sha256="fixture", turns=16, root_traces=4, output_tokens=48, concurrency=4)
                audit_arm(result, turns, cohort, replicas=2)
                results.append((result, routed.copy()))
                routed.clear()
            return results

    (native, native_routes), (vllm, vllm_routes) = asyncio.run(compare())
    vllm["endpoint_count"] = vllm_endpoints
    for copy in range(2):
        for offset, family in enumerate(("long", "short") if hints_enabled else ("short", "long")):
            root = f"{copy}/{family}"
            for turn in range(4):
                assert native_routes[f"{root}/{turn}"] == (root, None, str(copy))
                rank = 4 * copy + offset if vllm_endpoints == 1 else offset
                ingress = "vllm0" if vllm_endpoints == 1 else f"vllm{copy}"
                assert vllm_routes[f"{root}/{turn}"] == (root, str(rank), ingress)
    audit_matched(native, vllm, turns, replicas=2, width=4, hints=hints)
    vllm["requests"][-1]["target_rank"] = 7
    with pytest.raises(AssertionError, match="Session affinity"):
        audit_matched(native, vllm, turns, replicas=2, width=4, hints=hints)
