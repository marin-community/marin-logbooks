# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Wait for the P1 transports before opening a cohort's availability window."""

import asyncio
import time

from pydantic import TypeAdapter
from rigging.secrets import get_secret, require_secret
from taskforge.llm.client import ModelRequestRejected, ModelUnavailable
from taskforge.llm.glm_client import GlmClient
from taskforge.llm.policy import EffortPlacement, LLMPolicy, LLMProviderConfig
from taskforge.resources.provider import ModelAdmission
from taskforge.wiring import endpoint_source

READINESS_INTERVAL = 20
PROBE = [{"role": "user", "content": "Return only the integer 7."}]


class ProviderReadiness:
    """Share a recent readiness result across cohorts using the same pinned models."""

    def __init__(self, provider_defaults: dict) -> None:
        self.config = {
            name.removeprefix("provider."): value
            for name, value in provider_defaults.items()
            if name.startswith("provider.") and name not in ("provider.unavailable_wait", "provider.pool")
        }
        self.config.update(max_attempts=1, hold_timeout=0)
        self.locks: dict[tuple[str, str], asyncio.Lock] = {}
        self.ready_until: dict[tuple[str, str], float] = {}

    async def wait(self, policy: dict) -> None:
        roles = ("author", "solver", "judge") if policy["judge.model"] else ("author", "solver")
        await asyncio.gather(*(self.wait_for_role(policy, role) for role in roles))

    async def wait_for_role(self, policy: dict, role: str) -> None:
        model = policy[f"{role}.model"]
        relay = policy[f"{role}.relay_job"]
        hosted = role == "judge" and not relay
        url = policy["judge.hosted_base_url"] if hosted else None
        key = (model, url or relay)
        cache_lock = self.locks.setdefault(key, asyncio.Lock())
        async with cache_lock:
            if time.monotonic() < self.ready_until.get(key, 0):
                return
            token = require_secret(policy["judge.hosted_secret_name"]) if hosted else get_secret("GLM_API_KEY")
            source = endpoint_source(url, relay or None, token or "unused", model, "high")
            config = TypeAdapter(LLMProviderConfig).validate_python({**self.config, "model": model})
            effort = EffortPlacement(policy[f"{role}.reasoning_effort_placement"])
            admission = ModelAdmission(1, policy[f"{role}.metrics_url"])
            async with GlmClient(source, config, limit_output=hosted, effort=effort) as client:
                while True:
                    try:
                        await admission.check(client.metrics_text, time.monotonic())
                        result = await client.complete(
                            PROBE, LLMPolicy(max_tokens=1024, max_continuations=0, temperature=0), {"tools": []}
                        )
                    except ModelUnavailable as error:
                        attempts = [(attempt.outcome.value, attempt.http_status) for attempt in error.attempts]
                        print("P1_PROVIDER_WAIT", role, model, attempts, flush=True)
                    except ModelRequestRejected as error:
                        raise RuntimeError(f"P1 readiness rejected {role} {model} with HTTP {error.status}") from None
                    else:
                        if result.content.strip().rstrip(".") == "7":
                            self.ready_until[key] = time.monotonic() + READINESS_INTERVAL
                            print("P1_PROVIDER_READY", role, model, flush=True)
                            return
                        print("P1_PROVIDER_WAIT", role, model, "unexpected probe response", flush=True)
                    await asyncio.sleep(READINESS_INTERVAL)
