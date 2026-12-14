# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify that the served Snowball checkpoint stops at the trained turn boundary."""

import json
from dataclasses import replace

import httpx
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.runner import _local_endpoint_session
from marin.inference.config import ObjectStoreLoadMode
from marin.inference.iris import RemoteInferenceSession
from rigging.filesystem.storage_path import StoragePath

END_OF_TURN = 128009
SNOWBALL_EOS = [128001, END_OF_TURN]


def check_eos_metadata(model: ModelConfig) -> list[int]:
    """Read the export's generation metadata before allocating inference."""
    metadata = json.loads((StoragePath(model.location) / "generation_config.json").read_text())
    if metadata["eos_token_id"] != SNOWBALL_EOS:
        raise ValueError(f"Unexpected Snowball generation EOS at {model.location}: {metadata['eos_token_id']}")
    return SNOWBALL_EOS


def stage_export(model: ModelConfig) -> ModelConfig:
    """Stage the weights and generation config together on the regional serving worker."""
    return replace(
        model,
        resource_hint=replace(model.resource_hint, disk="240GB"),
        serve=replace(
            model.serve,
            object_store_load_mode=ObjectStoreLoadMode.STAGE_LOCAL,
            vllm_extra_args=("--enable-expert-parallel",),
        ),
    )


def verify_eos(model: ModelConfig, destination: StoragePath, session: RemoteInferenceSession) -> None:
    """Force the end-of-turn ID and let the server's model metadata determine when to stop."""
    ids = check_eos_metadata(model)
    endpoint = _local_endpoint_session(session).model.endpoint
    response = httpx.post(
        f"{endpoint.base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {endpoint.api_key or 'EMPTY'}"},
        json={
            "model": endpoint.model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "logit_bias": {str(END_OF_TURN): 100},
            "temperature": 0,
            "max_tokens": 2,
            "return_token_ids": True,
        },
        timeout=120,
    )
    response.raise_for_status()
    (choice,) = response.json()["choices"]
    result = {
        "model": model.location,
        "identity": model.identity,
        "eos_token_id": ids,
        "finish_reason": choice["finish_reason"],
        "stop_reason": choice.get("stop_reason"),
        "token_ids": choice.get("token_ids"),
    }
    print(json.dumps(result), flush=True)
    if (result["finish_reason"], result["stop_reason"]) != ("stop", END_OF_TURN):
        raise ValueError(f"Serving did not stop at the trained end-of-turn ID: {result}")
    destination.write_text(json.dumps(result, indent=2) + "\n")
