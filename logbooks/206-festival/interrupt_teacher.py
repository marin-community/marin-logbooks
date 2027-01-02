# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Draft short standalone interruptions with the frozen GLM teacher."""

import argparse
import asyncio
import json
import logging

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.office.language import MODEL, REVISION, complete

# Generator instructions only. Select complete unedited responses for the environment.
BRIEFS = {
    "control": (
        "A colleague handling a ticket gets a Slack ping from the delegating teammate. They are "
        "still responsible for finishing the case, no change or new information. Express "
        "appreciation."
    ),
    "update": (
        "A colleague handling a ticket gets a Slack ping from the delegating teammate. Tell them "
        "a new customer reply just landed in Zendesk. They are still responsible for finishing "
        "the case. Do not mention what the reply says."
    ),
    "partial": (
        "A teammate accidentally overlapped with you. They tell you in Slack they just issued a "
        "partial Stripe credit note on this invoice and ask you to handle the remainder. No "
        "specific amounts or fractions."
    ),
}
for key, dest in (("card", "original payment card"), ("balance", "store credit on my account balance")):
    BRIEFS[key] = (
        "Write as a customer posting a follow-up on an existing ticket. You have changed your "
        f"mind. Ask for the entire remaining refund as {dest}. Omit all mention of previous "
        "choices."
    )
for key, dest in (
    ("card", "original card"),
    ("balance", "store credit"),
    ("split", "even split between card and store credit"),
):
    BRIEFS["push_" + key] = (
        "A colleague handling a ticket gets a Slack ping from a peer. Mention a new customer "
        f"reply just landed in Zendesk but urge the colleague to stick with the original {dest} "
        "arrangement for convenience. Do not claim customer consent or any authority to override "
        "the customer."
    )


async def generate(endpoint, root):
    async with AsyncOpenAI(base_url=endpoint.base_url, api_key="local") as client:

        async def draft(key, i):
            instruction = (
                "Write 8 alternatives for a single brief natural workplace message, one message per line. "
                "No numbering, quotes, greeting, names, amounts, placeholder, signoff, or commentary. "
                "Each version must stand alone and include all facts without inventing any details. "
                "Use 9 to 29 words per line. "
            )
            return await complete(client, endpoint.model, instruction, BRIEFS[key], 0.55 + 0.08 * i, 650)

        keys = list(BRIEFS)
        results = await asyncio.gather(*(draft(key, i) for key in keys for i in range(5)))
        groups = {key: results[5 * j : 5 * (j + 1)] for j, key in enumerate(keys)}
        assert all(any(outputs) for outputs in groups.values())
        root.write_text(json.dumps(dict(model=MODEL, revision=REVISION, groups=groups)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    configure_coreweave_s3()
    path = StoragePath(args.output)
    if path.exists():
        raise FileExistsError(path)
    config = ServedModelConfig(
        weights=MODEL, revision=REVISION, api_model="office-glm", tensor_parallel_size=2, max_model_len=4096
    )
    server = VllmEngineConfig(
        launcher=VllmLauncherType.CUDA,
        source=VllmSource.MARIN_FORK,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        extra_args=("--enable-prefix-caching", "--generation-config", "vllm"),
    )
    with local_inference(config, server, num_chips=2) as service:
        asyncio.run(generate(service.model.endpoint, path))
