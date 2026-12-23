# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh 262K evaluation titles from PG19 train shard zero.

Harrier's source list includes Project Gutenberg. These are fresh evaluation
units with possible pretraining exposure. Use the 64k condition to measure
the increment over a 65,536-token window on exactly the same target bytes.
"""

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import PG19, TOKENIZER_REVISION, Example, encode, parquet_rows
from .holdout import BASELINE_PANELS, PG19_TEST, PG19_VALIDATION, Seen, continuations, shared_prompts
from .long_agents import QWEN_REVISION, write_panel

TRAIN_SHARD = "data/train-00000-of-00023-5263dc4323e881d2.parquet"
CONTEXT = 262_144
MIN_FULL = 240 * 1024
MIN_CHARS = 1_000_000


def _work(title: str) -> tuple[str, str]:
    """Group volumes of the same work and keep a byline when PG19 supplies one."""
    name, _, author = title.casefold().rpartition(" by ")
    if not name:
        name, author = author, ""
    name = re.sub(r"^(?:a|an|the)\s+", "", name.strip())
    name = re.split(r"\b(?:v|vol|volume|part)\.?\s*(?:[0-9]+|[ivx]+)\b", name, maxsplit=1)[0]
    return "".join(c for c in name if c.isalnum()), " ".join(author.split())


def _uid(row: dict) -> str:
    return row["url"].rstrip("/").split("/")[-1]


def panel(previous: Iterable[dict], candidates: Iterable[dict], marin, qwen, *, seen: Seen, count: int) -> list[Example]:
    """Choose one deterministic continuation per qualifying work in published order."""
    works, authors = set(), set()
    for row in previous:
        seen.uids.add(_uid(row))
        works.add(_work(row["short_book_title"])[0])

    result = []
    for row in candidates:
        uid = _uid(row)
        work, author = _work(row["short_book_title"])
        if uid in seen.uids or not work or work in works or author in authors or len(row["text"]) < MIN_CHARS:
            continue
        turn = next(continuations([(uid, row["text"])], marin, CONTEXT, seen), None)
        if turn is None or turn[2] in seen.targets:
            continue
        _, history, target = turn
        prompts = shared_prompts(history, target, marin, qwen, CONTEXT)
        if prompts is None:
            continue
        lengths = [len(encode(tok, prompts["full"])) for tok in (marin, qwen)]
        if min(lengths) < MIN_FULL:
            continue
        seen.uids.add(uid)
        seen.targets.add(target)
        works.add(work)
        if author:
            authors.add(author)
        result.append(Example("book", uid, {key: prompts[key] for key in ("4k", "64k", "full")}, target))
        print("titles", len(result), "full prompt tokens (Marin, Qwen)", *lengths, flush=True)
        if len(result) == count:
            return result
    raise ValueError(f"Requested {count} distinct long titles, found {len(result)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True, help="All previous natural evaluation panels")
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use a positive count")
    seen = Seen()
    if missing := BASELINE_PANELS - {seen.exclude(path) for path in args.exclude}:
        parser.error(f"Missing baseline panel(s) in --exclude: {sorted(missing)}")
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    previous = (
        row for filename in (PG19_TEST, PG19_VALIDATION) for row in parquet_rows("emozilla/pg19", PG19, filename)
    )
    train = parquet_rows("emozilla/pg19", PG19, TRAIN_SHARD)
    examples = panel(previous, train, marin, qwen, seen=seen, count=args.count)
    print("dataset_hash", write_panel(args.out, examples))


if __name__ == "__main__":
    main()
