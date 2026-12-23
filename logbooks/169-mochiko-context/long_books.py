# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fresh 262K evaluation titles from the first N PG19 train shards.

Harrier's source list includes Project Gutenberg. These are fresh evaluation
units with possible pretraining exposure. Use the 64k condition to measure
the increment over a 65,536-token window on exactly the same target bytes.
Multi-shard replications require the original 24-title panel in --exclude.
"""

import argparse
import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import PG19, TOKENIZER_REVISION, Example, encode, parquet_rows
from .holdout import BASELINE_PANELS, PG19_TEST, PG19_VALIDATION, Seen, continuations, shared_prompts
from .long_agents import QWEN_REVISION, write_panel

TRAIN_SHARDS = (
    "data/train-00000-of-00023-5263dc4323e881d2.parquet",
    "data/train-00001-of-00023-2b13c68dbeba63b5.parquet",
    "data/train-00002-of-00023-8e4dd6b70d51dfcf.parquet",
    "data/train-00003-of-00023-e7f0ba0d3c2eb6c0.parquet",
    "data/train-00004-of-00023-3f9e7e096fa07f4b.parquet",
    "data/train-00005-of-00023-87dece6a0ab708e8.parquet",
    "data/train-00006-of-00023-c50fea56d0518a87.parquet",
    "data/train-00007-of-00023-e9fea5c158e172e2.parquet",
    "data/train-00008-of-00023-275017526d706c9d.parquet",
    "data/train-00009-of-00023-f07a29af90b71085.parquet",
    "data/train-00010-of-00023-dd5d8583a9f6a549.parquet",
    "data/train-00011-of-00023-6c0bc91e6df2e661.parquet",
    "data/train-00012-of-00023-78d820574bddc6bb.parquet",
    "data/train-00013-of-00023-5b853732c713dded.parquet",
    "data/train-00014-of-00023-54b567998cd5eb4b.parquet",
    "data/train-00015-of-00023-7a78b1e66cfe52de.parquet",
    "data/train-00016-of-00023-8269d10108995a28.parquet",
    "data/train-00017-of-00023-e240b232c0daddca.parquet",
    "data/train-00018-of-00023-f59d477d80180c78.parquet",
    "data/train-00019-of-00023-198af082bd917d87.parquet",
    "data/train-00020-of-00023-f9b058c5e9338514.parquet",
    "data/train-00021-of-00023-e221306b7359a366.parquet",
    "data/train-00022-of-00023-5a956eb2a5d6cab5.parquet",
)
ORIGINAL_PANEL = "b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9"
DEFAULT_CAPS = ("4k", "64k", "full")
HISTORY_GRID = ("4k", "16k", "32k", "64k", "128k", "full")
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


def training_titles(filenames: Iterable[str]) -> Iterator[dict]:
    """Read only title and ID columns before considering siblings in earlier rows."""
    for filename in filenames:
        path = hf_hub_download("emozilla/pg19", filename, repo_type="dataset", revision=PG19)
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(columns=["url", "short_book_title"]):
                yield from batch.to_pylist()


def panel(
    previous: Iterable[dict],
    candidates: Iterable[dict],
    marin,
    qwen,
    *,
    seen: Seen,
    count: int,
    train_titles: Iterable[dict] = (),
    caps: tuple[str, ...] = DEFAULT_CAPS,
) -> list[Example]:
    """Choose one deterministic continuation per qualifying work in published order."""
    works, authors = set(), set()
    for row in previous:
        seen.uids.add(_uid(row))
        works.add(_work(row["short_book_title"])[0])
    for row in train_titles:
        if _uid(row) in seen.uids:
            work, author = _work(row["short_book_title"])
            works.add(work)
            if author:
                authors.add(author)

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
        if any(not prompts[long].endswith(prompts[short]) for short, long in pairwise(caps)):
            raise ValueError(f"Non-nested shared histories for book {uid}")
        lengths = [len(encode(tok, prompts["full"])) for tok in (marin, qwen)]
        if min(lengths) < MIN_FULL:
            continue
        seen.uids.add(uid)
        seen.targets.add(target)
        works.add(work)
        if author:
            authors.add(author)
        result.append(Example("book", uid, {key: prompts[key] for key in caps}, target))
        print("titles", len(result), "full prompt tokens (Marin, Qwen)", *lengths, flush=True)
        if len(result) == count:
            return result
    raise ValueError(f"Requested {count} distinct long titles, found {len(result)}")


def at_65k(example: Example) -> Example:
    """Re-use the exact lower histories and held-out bytes from a 262K grid."""
    prompts = {cap: example.prompts[cap] for cap in ("4k", "16k", "32k")}
    return replace(example, prompts={**prompts, "full": example.prompts["64k"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--also-65k", type=Path, help="Save the same targets with the 64k history as full.")
    parser.add_argument("--exclude", nargs="+", type=Path, required=True, help="All previous natural evaluation panels")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--shards", type=int, default=1, choices=range(1, len(TRAIN_SHARDS) + 1))
    parser.add_argument(
        "--history-grid",
        action="store_const",
        dest="caps",
        const=HISTORY_GRID,
        default=DEFAULT_CAPS,
        help="Include 16k, 32k and 128k alongside 4k, 64k and full.",
    )
    args = parser.parse_args()
    if args.also_65k and (args.caps != HISTORY_GRID or args.also_65k.resolve() == args.out.resolve()):
        parser.error("--also-65k requires --history-grid and a separate output file")
    if args.count < 1:
        parser.error("Use a positive count")
    seen = Seen()
    excluded = {seen.exclude(path) for path in args.exclude}
    if missing := BASELINE_PANELS - excluded:
        parser.error(f"Missing baseline panel(s) in --exclude: {sorted(missing)}")
    if args.shards > 1 and ORIGINAL_PANEL not in excluded:
        parser.error(f"Include the original 24-book panel in --exclude: {ORIGINAL_PANEL}")
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    previous = (
        row for filename in (PG19_TEST, PG19_VALIDATION) for row in parquet_rows("emozilla/pg19", PG19, filename)
    )
    shards = TRAIN_SHARDS[: args.shards]
    train = (row for filename in shards for row in parquet_rows("emozilla/pg19", PG19, filename))
    examples = panel(
        previous, train, marin, qwen, seen=seen, count=args.count, train_titles=training_titles(shards), caps=args.caps
    )
    print("dataset_hash", write_panel(args.out, examples))
    if args.also_65k:
        print("dataset_hash_65k", write_panel(args.also_65k, [at_65k(example) for example in examples]))


if __name__ == "__main__":
    main()
