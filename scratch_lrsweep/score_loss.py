# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score held-out documents' next-token loss through vLLM servers (scratch; copied from the marin#12857 pivot-ablation eval branch).

Each document is sent as token ids with ``prompt_logprobs``; the reply holds the log-probability of every prompt
token. Reports summed negative log-likelihood over all tokens and over assistant message bodies (tokens after an
assistant header through its end-of-turn token), per document.

Usage: python -m scratch_lrsweep.score_loss --label L --urls http://..,.. --docs s3://.../docs.jsonl \
    --tokenizer s3://.../tokenizer.json --out s3://.../dir
"""

import argparse
import asyncio
import csv
import io
import json

import fsspec
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from tokenizers import Tokenizer

BOS, EOT = 128000, 128009
ASSISTANT_HEADER = (128006, 78191, 128007, 198)


def assistant_mask(ids: list[int]) -> list[bool]:
    mask, inside = [False] * len(ids), False
    width = len(ASSISTANT_HEADER)
    for index, token in enumerate(ids):
        if inside:
            mask[index] = True
            if token == EOT:
                inside = False
        elif index >= width - 1 and tuple(ids[index - width + 1 : index + 1]) == ASSISTANT_HEADER:
            inside = True
    return mask


async def score(client: AsyncOpenAI, model: str, ids: list[int]) -> tuple[float, float, int, int]:
    reply = await client.completions.create(
        model=model, prompt=ids, max_tokens=1, temperature=0, extra_body={"prompt_logprobs": 1}
    )
    entries = reply.choices[0].model_extra["prompt_logprobs"]
    assert len(entries) == len(ids), (len(entries), len(ids))
    mask = assistant_mask(ids)
    nll_all = nll_assistant = 0.0
    for index in range(1, len(ids)):
        logprob = entries[index][str(ids[index])]["logprob"]
        nll_all -= logprob
        if mask[index]:
            nll_assistant -= logprob
    return nll_all, nll_assistant, len(ids) - 1, sum(mask[1:])


async def run(args: argparse.Namespace) -> None:
    with fsspec.open(args.tokenizer, "rb") as handle:
        tokenizer = Tokenizer.from_str(handle.read().decode())
    with fsspec.open(args.docs, "r") as handle:
        docs = [json.loads(line) for line in handle]
    clients = [AsyncOpenAI(base_url=f"{url}/v1", api_key="none", timeout=1800) for url in args.urls.split(",")]
    model = (await clients[0].models.list()).data[0].id
    semaphore = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = []

    async def one(index: int, doc: dict) -> None:
        ids = [BOS, *tokenizer.encode(doc["text"], add_special_tokens=False).ids]
        async with semaphore:
            nll_all, nll_assistant, n_all, n_assistant = await score(clients[index % len(clients)], model, ids)
        rows.append(
            {
                "label": args.label,
                "set": doc["set"],
                "id": doc["id"],
                "tokens": n_all,
                "nll": nll_all,
                "assistant_tokens": n_assistant,
                "assistant_nll": nll_assistant,
            }
        )
        if len(rows) % 50 == 0:
            print(f"{args.label}: {len(rows)}/{len(docs)}", flush=True)

    await asyncio.gather(*(one(index, doc) for index, doc in enumerate(docs)))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda row: (row["set"], row["id"])))
    with fsspec.open(f"{args.out}/{args.label}.csv", "w") as handle:
        handle.write(buffer.getvalue())
    totals: dict[str, list[float]] = {}
    for row in rows:
        total = totals.setdefault(row["set"], [0.0, 0, 0.0, 0])
        total[0] += row["nll"]
        total[1] += row["tokens"]
        total[2] += row["assistant_nll"]
        total[3] += row["assistant_tokens"]
    for name, (nll, tokens, assistant_nll, assistant_tokens) in sorted(totals.items()):
        print(f"{args.label} {name}: loss {nll / tokens:.4f} assistant loss {assistant_nll / assistant_tokens:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--urls", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    configure_coreweave_s3()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
