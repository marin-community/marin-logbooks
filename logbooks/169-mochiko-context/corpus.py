# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze paired text examples locally. Only raw UTF-8 prompts and targets cross tokenizer boundaries."""

import argparse
import gzip
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

BASE = "89f85850977656e822aa7c4cc4d9d006f56ba62e"
TOKENIZER_REVISION = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
PG19 = "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"
OPENHANDS = "baf3a4e4bff514d48ddc08a93a2ade5c126212c7"
MRCR = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
SHORT = 3840
CONTINUATION = 240
SEED = 169


@dataclass(frozen=True)
class Example:
    source: str
    uid: str
    prompts: dict[str, str]
    target: str
    distance: int | None = None
    needles: int | None = None


def parquet_rows(repo: str, revision: str, filename: str) -> Iterator[dict]:
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
        yield from batch.to_pylist()


def book_documents() -> Iterator[tuple[str, str]]:
    for row in parquet_rows("emozilla/pg19", PG19, "data/test-00000-of-00001-29a571947c0b5ccc.parquet"):
        yield row["url"].split("/")[-1], row["text"]


def code_documents() -> Iterator[tuple[str, str]]:
    """Hold out one continuation per package from a pinned post-training snapshot of the Marin repo."""
    files = subprocess.check_output(["git", "ls-tree", "-rl", BASE, "lib", "experiments"], text=True)
    packages = defaultdict(list)
    for line in files.splitlines():
        _, kind, oid, size, path = line.split(maxsplit=4)
        if kind == "blob" and path.endswith(".py") and not path.endswith("_pb2.py") and int(size) < 250_000:
            packages[str(Path(path).parent)].append((path, oid, int(size)))
    for path, entries in sorted(packages.items()):
        if len(entries) < 2 or sum(size for _, _, size in entries) < 40_000:
            continue
        parts = []
        for name, oid, _ in entries:
            text = subprocess.check_output(["git", "cat-file", "blob", oid]).decode("utf-8")
            parts.append(f"# File: {name}\n{text}")
        yield path, "\n\n".join(parts)


def action(message: dict) -> str:
    parts = [message["content"] or ""]
    for call in message["tool_calls"] or ():
        fn = call["function"]
        parts.append(f'{fn["name"]}({fn["arguments"]})')
    return "\n".join(parts).strip()


def agent_turns() -> Iterator[tuple[str, str, str]]:
    """Choose the last substantive assistant tool action from each successful trajectory."""
    for shard in range(3):
        for row in parquet_rows(
            "SWE-Gym/OpenHands-Sampled-Trajectories", OPENHANDS, f"data/train.raw-{shard:05d}-of-00003.parquet"
        ):
            if not row["resolved"]:
                continue
            history = []
            candidate = None
            for message in row["messages"]:
                header = message["role"].capitalize() + ":"
                body = action(message)
                if message["role"] == "assistant" and message["tool_calls"] and 100 <= len(body) <= 1400:
                    candidate = (len(history), header, " " + body)
                history.append(f"{header} {body}\n")
            if candidate:
                index, header, target = candidate
                yield row["instance_id"], "".join(history[:index]) + header, target


def encode(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def suffix(tok, ids: list[int], limit: int) -> str:
    # Avoid splitting a multi-token Unicode scalar at the window boundary.
    start = max(0, len(ids) - limit)
    while True:
        text = tok.decode(ids[start:], clean_up_tokenization_spaces=False)
        if not text.startswith("\ufffd"):
            return text
        start += 1


def paired_prompts(tok, prompt: str, length: int) -> dict[str, str]:
    ids = encode(tok, prompt)
    prompts = {"4k": suffix(tok, ids, SHORT)}
    for window in (8192, 16384, 32768, 65536, 131072):
        if window < length and len(ids) > window:
            prompts[f"{window // 1024}k"] = suffix(tok, ids, window - 512)
    prompts["full"] = prompt
    return prompts


def natural(tok, length: int, count: int) -> Iterator[Example]:
    budget = length - 1024
    for source, documents in (("book", book_documents()), ("code", code_documents())):
        n = 0
        for uid, text in documents:
            # Vary endpoints across books and files. Avoid footers at the end of documents.
            ids = encode(tok, text)
            if len(ids) < budget + CONTINUATION:
                continue
            end = random.Random(f"{SEED}/{uid}").randint(budget, len(ids) - CONTINUATION)
            while tok.decode(ids[end : end + 4]).startswith("\ufffd"):
                end -= 1
            prompt = suffix(tok, ids[:end], budget)
            target = tok.decode(ids[end : end + CONTINUATION], clean_up_tokenization_spaces=False).rstrip("\ufffd")
            if prompt + target not in text:
                continue
            yield Example(source, uid, paired_prompts(tok, prompt, length), target)
            n += 1
            if n >= count:
                break

    seen = set()
    for uid, history, target in agent_turns():
        if uid in seen or len(history) < budget or len(encode(tok, target)) > 512:
            continue
        ids = encode(tok, history)
        if len(ids) < budget:
            continue
        prompt = suffix(tok, ids, budget)
        seen.add(uid)
        yield Example("agent", uid, paired_prompts(tok, prompt, length), target)
        if len(seen) >= count:
            break


def retrieval_rows(tok, length: int, count: int | None = None) -> Iterator[tuple[Example, dict]]:
    """Yield eligible MRCR examples with the original row for constructing exact turn controls."""
    for needles in (2, 4, 8):
        n = 0
        for shard in (1, 0):
            filename = f"{needles}needle/{needles}needle_{shard}.parquet"
            for index, row in enumerate(parquet_rows("openai/mrcr", MRCR, filename)):
                if not 1.5 * length <= row["n_chars"] <= 6 * length:
                    continue
                messages = json.loads(row["prompt"])
                nonce = row["random_string_to_prepend"]
                target = row["answer"].removeprefix(nonce)
                response = row["desired_msg_index"] + 1
                if messages[response]["content"] != target or not row["answer"].startswith(nonce):
                    raise ValueError(f"Bad MRCR reference at {filename}:{index}")
                turns = [f"{m['role'].capitalize()}: {m['content']}\n" for m in messages]
                turns.append("Assistant: " + nonce)
                prompt = "".join(turns)
                width = len(encode(tok, prompt)) + len(encode(tok, target))
                if not length // 2 < width <= length:
                    continue
                distance = len(encode(tok, "".join(turns[response + 1 :])))
                if distance < 4096:
                    continue
                prompts = paired_prompts(tok, prompt, length)
                prompts["query"] = turns[0] + turns[-2] + turns[-1]
                yield Example("mrcr", f"{needles}-{shard}-{index}", prompts, target, distance, needles), row
                n += 1
                if count is not None and n >= count:
                    break
            if count is not None and n >= count:
                break


def retrieval(tok, length: int, count: int) -> Iterator[Example]:
    """Keep full official conversations where the desired answer is outside the short window."""
    for example, _ in retrieval_rows(tok, length, count):
        yield example


def synthetic(tok, length: int, count: int) -> Iterator[Example]:
    """Measure retrieval of random identifiers with matched conflicting-history controls."""
    for uid, text in book_documents():
        ids = encode(tok, text)
        if len(ids) < length:
            continue
        rng = random.Random(f"lookup-{SEED}-{uid}")
        key, *decoys = rng.sample(range(10000, 99999), 4)
        value = f" {rng.randrange(10**11, 10**12)}"
        header = f"\n\nReference {key} has tracking number"
        fact = header + value + ".\n\n"
        middle = length - 1024
        position = rng.randint(512, middle - 4608)
        before = tok.decode(ids[:position]).rstrip("\ufffd")
        after = tok.decode(ids[position:middle]).strip("\ufffd")
        for other in decoys:
            after += f"\nReference {other} has tracking number {rng.randrange(10**11, 10**12)}."
        after += header
        prompts = paired_prompts(tok, before + fact + after, length)
        prompts["decoy"] = before + fact.replace(value, " " + str(1099999999999 - int(value))) + after
        yield Example("lookup", uid, prompts, value, len(encode(tok, after)), 4)
        count -= 1
        if count == 0:
            break


def main():
    from experiments.marin_tokenizer import marin_tokenizer  # noqa: PLC0415 - keep training dependencies out of scoring.

    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    counts = Counter()
    unique = set()
    data = hashlib.sha256()
    with gzip.open(args.out, "xb") as out:
        for group in (
            natural(tok, args.length, args.count),
            retrieval(tok, args.length, (args.count + 2) // 3),
            synthetic(tok, args.length, args.count),
        ):
            for item in group:
                k = (item.source, item.uid)
                if k in unique or not item.target or any(not p for p in item.prompts.values()):
                    raise ValueError(k)
                unique.add(k)
                counts[item.source] += 1
                line = (json.dumps(asdict(item), ensure_ascii=False, sort_keys=True) + "\n").encode()
                out.write(line)
                data.update(line)
            print(counts, flush=True)
    print(data.hexdigest())


if __name__ == "__main__":
    main()
