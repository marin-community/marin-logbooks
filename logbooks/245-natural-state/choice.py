# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc choice control with crossed answer order and no generation."""
import argparse
import asyncio
import json
import math
from pathlib import Path

import aiohttp
import compare
from rigging.auth import CfAccessTokenProvider
from transformers import AutoTokenizer


def prompts(root, tokenizer):
    for base in [root, root / "regional"]:
        for key, prompt, gold, other in compare.sample(base):
            values = [compare.target_text(base, v) for v in [gold, other]]
            question = prompt.rsplit("\nReturn only compact JSON", 1)[0]
            for slot in [0, 1]:
                message = (
                    question
                    + "\nWhich result is correct? Respond with A or B."
                    + f"\nA. {values[slot]}\nB. {values[1-slot]}"
                )
                ids = tokenizer.apply_chat_template(
                    [dict(role="user", content=message)],
                    enable_thinking=False,
                    add_generation_prompt=True,
                    return_dict=True,
                )["input_ids"]
                yield key, slot, ids


async def run(root, model):
    name, revision = compare.MODELS[model].split("@")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    a, b = [tokenizer.encode(v, add_special_tokens=False) for v in ["A", "B"]]
    assert len(a) == len(b) == 1
    auth = CfAccessTokenProvider(compare.HUB)
    url = compare.HUB + "/proxy/serve.state245-" + model + "/v1/completions"
    path = root / f"choice-{model}.jsonl"
    done = set()
    if path.exists():
        with path.open() as before:
            done = {(r["key"], r["slot"]) for r in map(json.loads, before)}
    inputs = [p for p in prompts(root, tokenizer) if p[:2] not in done]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:

        async def collect(key, slot, ids):
            body = dict(
                model=compare.MODELS[model], temperature=0, prompt=[ids + a, ids + b], max_tokens=1, prompt_logprobs=1
            )
            async with session.post(
                url, json=body, headers={"cf-access-token": auth.get_token()}, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise ValueError(response.status, (await response.text())[:130])
                result = await response.json()
            choices = sorted(result["choices"], key=lambda c: c["index"])
            assert [c["index"] for c in choices] == [0, 1]
            loss = [-c["prompt_logprobs"][-1][str(t)]["logprob"] for c, t in zip(choices, [a[0], b[0]], strict=True)]
            assert all(math.isfinite(v) and v >= 0 for v in loss)
            return dict(key=key, slot=slot, loss=loss)

        with path.open("a") as out:
            for start in range(0, len(inputs), 10):
                for record in await asyncio.gather(*(collect(*p) for p in inputs[start : start + 10])):
                    out.write(json.dumps(record) + "\n")
                out.flush()
                if start % 100 == 0:
                    print(model, start, len(inputs), flush=True)


def report(root, model):
    with (root / f"choice-{model}.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    losses = {(r["key"], r["slot"]): r["loss"] for r in rows}
    assert len(rows) == len(losses) == 1904
    for name in [*compare.SCHEMA, "original", "priority", "scope", "regional", "all"]:
        keys = sorted(
            {
                key
                for key, _ in losses
                if name == "all"
                or key.startswith(name + "-")
                or (name == "regional" and key.startswith(("scope-", "priority-")))
                or (name == "original" and not key.startswith(("withdraw-", "scope-", "priority-")))
            }
        )
        both = avg = pair = robust = apos = 0
        for k in keys:
            a, b = [losses[k, i] for i in [0, 1]]
            margins = [a[1] - a[0], b[0] - b[1]]
            both += min(margins) > 0
            avg += sum(margins) > 0
            apos += int(a[0] < a[1]) + int(b[0] < b[1])
            if k.endswith("-0"):
                left = margins
            else:
                pair += sum(left) > 0 and sum(margins) > 0
                robust += min(*left, *margins) > 0
        print(model, name, len(keys), apos, avg, both, pair, robust, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=compare.MODELS)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        asyncio.run(run(args.root, args.model))
    report(args.root, args.model)
