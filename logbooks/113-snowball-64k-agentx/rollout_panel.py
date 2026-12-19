# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure raw-score rollout collection on a frozen four-prompt evaluation panel."""

import asyncio
import hashlib
import json
import math
import time
from pathlib import Path

import httpx
from cohort_makespan import MODEL, MODEL_REVISION

PANEL_DIGEST = "26bc23057c02912a10a94dc00b9fd93a77cbf01b9ff1df5922702b01343e9b11"
GROUP_SIZE = 4
REPEATS = 3


async def run_panel(path: Path, urls: list[str], arm: str, size: int, release: str, output: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PANEL_DIGEST:
        raise ValueError("Unexpected frozen MATH panel")
    data = json.loads(raw)
    prompts = data["prompts"]
    length = data["max_new_tokens"]
    native = arm == "native"
    if size != 8 or len(urls) != (2 if native else 1):
        raise ValueError("Use two EP4 replicas or a single DP8 ingress on one H100 host")

    async with httpx.AsyncClient(timeout=1800, trust_env=False) as client:

        async def collect(index: int, sample: int, iteration: int):
            prompt = prompts[index]
            rank = index % 2 * GROUP_SIZE + sample
            body = dict(
                model=MODEL,
                prompt=prompt["tokens"],
                max_tokens=length,
                temperature=1.0,
                top_p=1.0,
                seed=prompt["seed"] + len(prompts) * (iteration * GROUP_SIZE + sample),
                ignore_eos=True,
                return_token_ids=True,
                logprobs=1,
                stream=False,
            )
            headers = {}
            if native:
                body.update(expected_policy_id=MODEL_REVISION, expected_logprob_mode="policy")
            else:
                headers["X-Data-Parallel-Rank"] = str(rank)
            response = await client.post(urls[index % len(urls)] + "/v1/completions", headers=headers, json=body)
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            tokens = choice["token_ids"]
            scores = choice["logprobs"]["token_logprobs"]
            if native and (choice["model_version"], choice["policy_id"], choice["logprob_mode"]) != (
                0,
                MODEL_REVISION,
                "policy",
            ):
                raise ValueError("Stale policy or processed scores")
            if (
                result["usage"]["prompt_tokens"] != len(prompt["tokens"])
                or len(tokens) != length
                or len(scores) != length
            ):
                raise ValueError("Incomplete rollout")
            if not all(math.isfinite(score) for score in scores):
                raise ValueError("Nonfinite scores")
            return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()

        results = []
        for iteration in range(REPEATS + 1):
            started = time.monotonic()
            digests = await asyncio.gather(
                *(collect(i, j, iteration) for i in range(len(prompts)) for j in range(GROUP_SIZE))
            )
            seconds = time.monotonic() - started
            row = dict(
                arm=arm,
                iteration=iteration,
                warmup=iteration == 0,
                seconds=seconds,
                tokens_per_second=len(digests) * length / seconds,
                groups_per_second=len(prompts) / seconds,
                unique_outputs=len(set(digests)),
            )
            print("ROLLOUT_BURST", json.dumps(row), flush=True)
            results.append(dict(**row, digests=digests))
        report = dict(
            panel=PANEL_DIGEST, revision=MODEL_REVISION, release=release, capture_routes=native, bursts=results
        )
        (output / "rollouts.json").write_text(json.dumps(report, indent=2))
