# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze fresh natural controls after excluding previous context-gain panels.

The 16K panel uses PG19 validation, the pinned Marin snapshot and OpenHands.
At 65K no unused package qualifies, so use books and A11 actions. Include the
earlier A11 panel and any new 16K holdout among the exclusions for that run.
"""

import argparse
import gzip
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from . import corpus, long_agents
from .corpus import CONTINUATION, PG19, SEED, TOKENIZER_REVISION, Example, encode, paired_prompts, parquet_rows, suffix
from .long_agents import MAX_TARGET, QWEN_REVISION, write_panel

PG19_TEST = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"
PG19_VALIDATION = "data/validation-00000-of-00001-0f92e2337f79aeac.parquet"
BASELINE_PANELS = {
    "2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e",  # 16K
    "0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af",  # 65K
}
type Turn = tuple[str, str, str]


@dataclass
class Seen:
    """Global exclusions include books previously used as synthetic lookup backgrounds."""

    uids: set[str] = field(default_factory=set)
    targets: set[str] = field(default_factory=set)

    def exclude(self, path: Path) -> str:
        """Record all previous IDs and exact targets, returning the decompressed panel digest."""
        digest = hashlib.sha256()
        with gzip.open(path, "rb") as rows:
            for line in rows:
                digest.update(line)
                row = json.loads(line)
                self.uids.add(row["uid"])
                self.targets.add(row["target"])
        return digest.hexdigest()


def validation_books(test: Iterable[dict], validation: Iterable[dict]) -> Iterator[tuple[str, str]]:
    """Keep one edition per validation title, excluding titles from the test split."""
    titles = {" ".join(row["short_book_title"].casefold().split()) for row in test}
    for row in validation:
        title = " ".join(row["short_book_title"].casefold().split())
        if title and title not in titles:
            titles.add(title)
            yield row["url"].rstrip("/").split("/")[-1], row["text"]


def continuations(documents: Iterable[tuple[str, str]], marin, length: int, seen: Seen) -> Iterator[Turn]:
    """Use the original panel's deterministic endpoint distribution on unused documents."""
    budget = length - 1024
    for uid, text in documents:
        if uid in seen.uids:
            continue
        ids = encode(marin, text)
        if len(ids) < budget + CONTINUATION:
            continue
        end = random.Random(f"{SEED}/{uid}").randint(budget, len(ids) - CONTINUATION)
        while end >= budget and marin.decode(ids[end : end + 4]).startswith("\ufffd"):
            end -= 1
        if end < budget:
            continue
        # Keep some extra history for retokenizing a cut word before selecting the common suffix.
        prompt = suffix(marin, ids[:end], length)
        target = marin.decode(ids[end : end + CONTINUATION], clean_up_tokenization_spaces=False).rstrip("\ufffd")
        if prompt + target in text:
            yield uid, prompt, target


def shared_prompts(history: str, target: str, marin, qwen, length: int) -> dict[str, str] | None:
    """Trim each common suffix until both tokenizations fit the complete continuation."""
    budgets = []
    for tok in (marin, qwen):
        ids = encode(tok, target)
        if not 0 < len(ids) <= MAX_TARGET or tok.decode(ids, clean_up_tokenization_spaces=False) != target:
            return None
        budgets.append((tok, len(ids)))
    ids = encode(marin, history)
    if len(ids) < length - 1024:
        return None
    prompts = paired_prompts(marin, suffix(marin, ids, length - 1024), length)
    for name, text in prompts.items():
        window = length if name == "full" else int(name.removesuffix("k")) * 1024
        # Cutting at a token boundary in one vocabulary can retokenize the first word in the other.
        while True:
            shorter = text
            for tok, n_target in budgets:
                ids = encode(tok, text)
                if not ids or tok.decode(ids, clean_up_tokenization_spaces=False) != text:
                    return None
                if len(ids) + n_target > window:
                    candidate = suffix(tok, ids, window - n_target)
                    if len(candidate) >= len(text):
                        return None
                    shorter = min(shorter, candidate, key=len)
            if shorter == text:
                break
            text = shorter
        if not history.endswith(text):
            raise ValueError("Tokenizer changed the underlying document")
        prompts[name] = text
    return prompts


def select(source: str, turns: Iterable[Turn], marin, qwen, *, length: int, count: int, seen: Seen) -> list[Example]:
    """Accept one valid example per source unit and one copy of each exact target."""
    selected = []
    for uid, history, target in turns:
        if uid in seen.uids or target in seen.targets:
            continue
        prompts = shared_prompts(history, target, marin, qwen, length)
        if prompts is None:
            continue
        seen.uids.add(uid)
        seen.targets.add(target)
        selected.append(Example(source, uid, prompts, target))
        if len(selected) == count:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True, help="Previous 16K, 65K and optional panels")
    parser.add_argument("--length", type=int, choices=(16384, 65536), default=16384)
    parser.add_argument("--count", type=int, default=48, help="Maximum distinct examples per source")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("Use a positive count")
    seen = Seen()
    digests = set()
    for path in args.exclude:
        digest = seen.exclude(path)
        print("excluded", path, digest, flush=True)
        digests.add(digest)
    if missing := BASELINE_PANELS - digests:
        parser.error(f"Missing baseline panel(s) in --exclude: {sorted(missing)}")
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    books = validation_books(
        parquet_rows("emozilla/pg19", PG19, PG19_TEST), parquet_rows("emozilla/pg19", PG19, PG19_VALIDATION)
    )
    sources = {"book": continuations(books, marin, args.length, seen)}
    if args.length == 16384:
        sources["code"] = continuations(corpus.code_documents(), marin, args.length, seen)
        sources["agent"] = corpus.agent_turns()
    else:
        sources["agent"] = long_agents.agent_turns()
    examples = []
    for source, turns in sources.items():
        rows = select(source, turns, marin, qwen, length=args.length, count=args.count, seen=seen)
        if not rows:
            raise ValueError(f"No eligible {source} examples remain")
        print(source, len(rows), "of", args.count, "requested", flush=True)
        examples.extend(rows)
    print("dataset_hash", write_panel(args.out, examples))


if __name__ == "__main__":
    main()
