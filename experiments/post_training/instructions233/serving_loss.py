# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the two supervised token losses using the serving stack on fixed Index rows."""

import asyncio
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean

import aiohttp
import click
import yaml
from rigging.auth import CfAccessTokenProvider
from transformers import AutoTokenizer

from experiments.post_training.instructions233 import client, collect, distill

SAMPLE_SIZE = 128
SEED = 23348


def prompts(data: bytes) -> list[list[int]]:
    """Replay the supervised digit and end marker after the exact inference prefix."""
    if hashlib.sha256(data).hexdigest() != distill.INDEX_DIGEST:
        raise ValueError("Expected the original Index training dialogues in order")
    name, revision = collect.MODELS["snowball"].split("@")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    samples = random.Random(SEED).sample(data.decode().splitlines(), SAMPLE_SIZE)
    result = []
    for record in samples:
        messages = json.loads(record)["messages"]
        ids = tokenizer.apply_chat_template(
            messages[:-1], enable_thinking=False, add_generation_prompt=True, return_dict=True
        )["input_ids"]
        target = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
        if len(target) != 1:
            raise ValueError("Expected a single digit")
        result.append([*ids, *target, tokenizer.convert_tokens_to_ids("<|eot_id|>")])
    return result


async def losses(model: str, endpoint: str, examples: list[list[int]]) -> list[tuple[float, float]]:
    """Request teacher-forced probabilities with no output constraint."""
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    auth = CfAccessTokenProvider(hub)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        send = client.iris_transport(session, hub, endpoint, auth.get_token)
        if model not in {m["id"] for m in (await send("/models", None))["data"]}:
            raise ValueError("Model mismatch")

        async def score(ids: list[int]) -> tuple[float, float]:
            request = dict(temperature=0, max_tokens=1, model=model, prompt=ids, prompt_logprobs=1)
            response = await send("/completions", request)
            (choice,) = response["choices"]
            logp = choice["prompt_logprobs"]
            if len(logp) != len(ids):
                raise ValueError("Prompt length mismatch")
            digit, end = (-row[str(token)]["logprob"] for row, token in zip(logp[-2:], ids[-2:], strict=True))
            if not all(math.isfinite(v) and v >= 0 for v in (digit, end)):
                raise ValueError("Invalid supervised loss")
            return digit, end

        rows = []
        for start in range(0, len(examples), 8):
            rows.extend(await asyncio.gather(*(score(ids) for ids in examples[start : start + 8])))
        return rows


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("source", type=click.Path(path_type=Path, exists=True))
def main(model: str, endpoint: str, source: Path) -> None:
    rows = asyncio.run(losses(collect.MODELS[model], endpoint, prompts(source.read_bytes())))
    digit, end = (mean(column) for column in zip(*rows, strict=True))
    click.echo(json.dumps(dict(rows=len(rows), digit=digit, end=end, average=(digit + end) / 2)))


if __name__ == "__main__":
    main()
