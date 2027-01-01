# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Teacher-force the visible word sequence and the full reference solution on each smaller model."""

import asyncio
import json
import math
import re
import sys

import fsspec
import httpx
from rigging.filesystem.s3_compat import configure_coreweave_s3
from scratch_olymp.d2048 import MATRIX
from scratch_olymp.driver import backend
from scratch_olymp.masks import VERSION, mask_words, matrix, solution
from tokenizers import Tokenizer

OUT = f"{MATRIX}/{VERSION}"


def examples(source, mode):
    tokenizer = Tokenizer.from_file("scratch_olymp/tokenizer/tokenizer.json")
    ids = sorted({p for p, h in source})
    for level in [10, *range(1, 10)]:
        for index, p in enumerate(ids):
            row = source[p, level]
            problem = row["prompt"].rsplit("Hint: ", 1)[0].rsplit("Problem:", 1)[1].strip()
            prefix = "Problem:\n" + problem + "\n\nSolution:"
            start = tokenizer.encode(prefix).ids
            full = solution(source[p, 10])
            variants = [("old", solution(row))]
            if level < 10:
                text = mask_words(full, level / 10, seed=f"{p}|{VERSION}|{index%8}")
                variants.append(("new", text))
            for panel, text in variants:
                visible = " ".join(w for w in text.split() if w != "<mask>")
                suffix = " " + (" ".join(text.split()) if mode == "markers" else visible)
                encoded = tokenizer.encode(prefix + suffix)
                tokens = encoded.ids
                assert tokens[: len(start)] == start and len(start) < len(tokens) < 8192
                positions = list(range(len(start), len(tokens)))
                if mode == "markers":
                    hidden = bytearray(len(prefix + suffix))
                    for match in re.finditer("<mask>", suffix):
                        lo = len(prefix) + match.start()
                        hidden[lo : lo + 6] = b"111111"
                    offsets = encoded.offsets
                    positions = [i for i in positions if not any(hidden[slice(*offsets[i])])]
                assert positions
                yield (p, level, panel, positions, len((" " + visible).encode()), tokens)


async def score(client, url, model, item):
    p, level, panel, positions, size, tokens = item
    params = dict(
        model=model,
        prompt=tokens,
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=1,
        add_special_tokens=False,
        return_tokens_as_token_ids=True,
    )
    res = await client.post(url + "/v1/completions", json=params)
    res.raise_for_status()
    entries = res.json()["choices"][0]["prompt_logprobs"]
    assert len(entries) == len(tokens) and entries[0] is None
    nll = -sum(entries[i][str(tokens[i])]["logprob"] for i in positions)
    assert math.isfinite(nll) and nll >= 0
    return [p, level, panel, size, len(positions), nll]


async def run(server, label, rows, mode):
    path = f"{OUT}/{mode}-nll-v1/{label}.json"
    fs, key = fsspec.core.url_to_fs(path)
    data = json.loads(fs.cat_file(key)) if fs.exists(key) else []
    seen = {tuple(r[:3]) for r in data}
    assert len(data) == len(seen)
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        batch = []
        for item in examples(rows, mode):
            if item[:3] in seen:
                continue
            batch.append(item)
            if len(batch) == 32:
                data.extend(await asyncio.gather(*(score(client, server.base_url, label, t) for t in batch)))
                batch = []
                if len(data) % 640 == 0:
                    fs.pipe_file(key, json.dumps(data).encode())
                    print(label, len(data), "scored", flush=True)
        data.extend(await asyncio.gather(*(score(client, server.base_url, label, t) for t in batch)))
    assert len(data) == len({tuple(r[:3]) for r in data}) == 12445
    raw = json.dumps(data).encode()
    fs.pipe_file(key, raw)
    assert fs.cat_file(key) == raw
    print(label, len(data), "verified", flush=True)


def main(width, mode):
    assert mode in ("visible", "markers")
    configure_coreweave_s3()
    with fsspec.open(f"{MATRIX}/inputs/requests_paper_protocol.json.gz", "rb") as f:
        rows = matrix(f.read())
    label = f"mochiko_sft_d{width}"
    worker, spec = backend(width, label)
    with worker.serve(spec) as server:
        asyncio.run(run(server, label, rows, mode))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
