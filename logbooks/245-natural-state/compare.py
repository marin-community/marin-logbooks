# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Paired teacher-forcing and greedy evaluation on frozen diagnostic rows."""
import argparse
import asyncio
import gzip
import hashlib
import json
import math
import subprocess
import unicodedata
from pathlib import Path

import aiohttp
from rigging.auth import CfAccessTokenProvider
from transformers import AutoTokenizer

MODELS = {
    "snow": "open-athena/Marin-Snowball-67B-A2B-v0.25@e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2",
    "qwen": "Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc",
}
HUB = "https://iris.oa.dev"
SCHEMA = {
    "games": "a JSON string containing just the FEN piece placement",
    "css": "a two-string array [probe property value,child padding-left value]",
    "sql": "an array of [path,net,total] rows (repeat the total on each row)",
    "history": 'an array of [path,net] rows followed inside the array by ["TOTAL",sum]',
    "ignore": "an array of ignored paths in input order",
    "withdraw": "an array of two blob ID strings in the stated order",
}


def sample(root):
    schemas = SCHEMA
    if root.name == "regional":
        schemas = dict.fromkeys(
            ["priority", "scope"], "a two-string array of translations with original Unicode characters"
        )
    for family in schemas:
        path = root / "out" / "suite" / f"{family}.jsonl.gz"
        if family == "withdraw":
            path = root / "withdraw" / "runtime.jsonl.gz"
        with gzip.open(path) as f:
            docs = list(map(json.loads, f))
        if family == "withdraw":
            docs = sorted(
                (
                    row
                    for row in docs
                    if len(set(row["blobs"][0] + row["blobs"][1])) == 4
                    and "0" * 40 not in row["blobs"][0] + row["blobs"][1]
                ),
                key=lambda row: hashlib.sha256(row["stop"].encode()).digest(),
            )[:64]
        assert 0 < len(docs) <= 64 if root.name == "regional" else len(docs) == (28 if family == "ignore" else 64)
        for index, doc in enumerate(docs):
            assert doc["split"] == "diagnostic"
            if root.name == "regional":
                doc = json.loads(unicodedata.normalize("NFC", json.dumps(doc, ensure_ascii=False)))
            left, right = doc["branches"]
            assert left["answer"] != right["answer"]
            for j, branch in enumerate(doc["branches"]):
                prompt = (
                    branch["prompt"]
                    + "\nReturn only compact JSON without spaces or markdown, as "
                    + schemas[family]
                    + "."
                )
                yield f"{family}-{index}-{j}", prompt, branch["answer"], doc["branches"][1 - j]["answer"]


def conflicts(root, project="runtime"):
    with gzip.open(root / "withdraw" / f"{project}.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    queries = []
    for row in rows:
        names = [s.split()[0] for s in row["branches"][0]["prompt"].splitlines()[1:3]]
        for k, name in enumerate(names):
            a, b = row["blobs"][k]
            for ref, value in [
                (row["start"] + "^", a),
                (row["start"], b),
                (row["stop"] + "^", b),
                (row["stop"], a if k == row["observed"] else b),
            ]:
                queries.append((f"{ref}:{name}", value))
    result = (
        subprocess.check_output(
            ["git", "-C", str(root / f"input/{project}.git"), "cat-file", "--batch-check=%(objectname)"],
            input="".join(q + "\n" for q, _ in queries).encode(),
        )
        .decode()
        .splitlines()
    )
    rejected = set()
    for index, ((q, v), r) in enumerate(zip(queries, result, strict=True)):
        if (q + " missing" if v == "0" * 40 else v) != r:
            rejected.add(rows[index // 8]["stop"])
    print(project, len(queries), "queries,", len(rejected), "excluded", flush=True)
    return rejected


def target_text(root, value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=root.name != "regional")


def inputs(tokenizer, root):
    for key, prompt, gold, other in sample(root):
        ids = tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)], add_generation_prompt=True, enable_thinking=False, return_dict=True
        )["input_ids"]
        targets = []
        for value in [gold, other]:
            tokens = tokenizer.encode(target_text(root, value), add_special_tokens=False)
            assert tokenizer.decode(tokens) == target_text(root, value)
            targets.append(tokens)
        yield key, ids, targets


def output_path(root, model):
    prefix = "nfc-" if root.name == "regional" else ""
    return root / f"{prefix}{model}.jsonl"


async def evaluate(args, examples, stop, tokenizer):
    model = MODELS[args.model]
    auth = CfAccessTokenProvider(HUB)
    path = args.root / f"prefill-{args.model}.jsonl" if args.prefill else output_path(args.root, args.model)
    done = {json.loads(line)["key"] for line in path.open()} if path.exists() else set()
    gate = asyncio.Semaphore(12)
    endpoint = args.endpoint or "state245-" + args.model
    url = HUB + "/proxy/serve." + endpoint + "/v1"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:

        async def send(body=None):
            async with gate:
                async with session.request(
                    "GET" if body is None else "POST",
                    url + ("/models" if body is None else "/completions"),
                    headers={"cf-access-token": auth.get_token()},
                    json=body,
                    allow_redirects=False,
                ) as response:
                    if response.status != 200 or "json" not in response.content_type:
                        raise RuntimeError(response.status, (await response.text())[:270])
                    return await response.json()

        for attempt in range(90):
            try:
                models = await send()
                break
            except (RuntimeError, aiohttp.ClientError, TimeoutError) as err:
                if attempt == 89:
                    raise
                print("waiting", attempt, str(err)[:65], flush=True)
                await asyncio.sleep(12)
        assert model in {m["id"] for m in models["data"]}, models

        async def collect(key, ids, targets):
            async def loss(target):
                full = ids + target + [stop]
                response = await send(dict(model=model, temperature=0, max_tokens=1, prompt=full, prompt_logprobs=1))
                rows = response["choices"][0]["prompt_logprobs"]
                assert len(rows) == len(full)
                nll = [-r[str(t)]["logprob"] for r, t in zip(rows[len(ids) :], [*target, stop], strict=True)]
                assert all(math.isfinite(n) and n >= 0 for n in nll)
                return nll

            async def generate(prefix=""):
                response = await send(
                    dict(
                        model=model,
                        temperature=0,
                        max_tokens=max(map(len, targets)) + 96,
                        prompt=ids + tokenizer.encode(prefix, add_special_tokens=False),
                        stop_token_ids=[stop],
                    )
                )
                choice = response["choices"][0]
                return choice["text"], choice["finish_reason"]

            if args.prefill:
                opening = '"' if key.startswith("games") else "["
                text, finish = await generate(opening)
                return dict(key=key, model=model, text=opening + text, finish=finish)
            gold, other, (text, finish) = await asyncio.gather(loss(targets[0]), loss(targets[1]), generate())
            return dict(key=key, model=model, gold=gold, other=other, text=text, finish=finish)

        with path.open("a") as out:
            todo = [e for e in examples if e[0] not in done]
            for i in range(0, len(todo), 12):
                for record in await asyncio.gather(*(collect(*e) for e in todo[i : i + 12])):
                    out.write(json.dumps(record) + "\n")
                out.flush()
                print("saved", todo[i][0], min(i + 12, len(todo)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--endpoint")
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    name, revision = MODELS[args.model].split("@")
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    examples = list(inputs(tok, args.root))
    print(
        "inputs",
        len(examples),
        max(len(i) for _, i, t in examples),
        max(len(a) for _, i, t in examples for a in t),
        flush=True,
    )
    if args.check:
        if args.root.name != "regional":
            assert not conflicts(args.root)
            print("verified")
    else:
        end = tok.convert_tokens_to_ids("<|eot_id|>" if args.model == "snow" else "<|im_end|>")
        asyncio.run(evaluate(args, examples, end, tok))
