# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive natural Python continuations from the pinned JetBrains LCA test snapshots.

This measures teacher-forced continuation loss. The official completion tasks
and their metrics differ. Repository contents are inert text throughout.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice, pairwise
from pathlib import Path, PurePosixPath

from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import CONTINUATION, SEED, TOKENIZER_REVISION, Example, encode, parquet_rows
from .holdout import BASELINE_PANELS, Seen, shared_prompts
from .long_agents import CONTEXT as SHORT_CONTEXT
from .long_agents import write_panel
from .long_books import CONTEXT as LONG_CONTEXT
from .long_books import HISTORY_GRID, at_65k
from .mrcr_replication import QWEN, QWEN_REVISION

DATASET = "JetBrains-Research/lca-project-level-code-completion"
REVISION = "1cdf62335c3c30b3b887498fdf2127e39e01b785"
SHARDS = {"huge_context": 11, "large_context": 6}
SHORT_GRID = ("4k", "16k", "32k", "full")
MIN_PREFIX, MAX_PREFIX = 256, 2048
MAX_HISTORY_CHARS = 8 * LONG_CONTEXT
MAX_FILE_CHARS = 65_536


@dataclass(frozen=True)
class Sample:
    example: Example
    row_index: int
    commit_digest: str
    prefix_tokens: int


def records() -> Iterator[dict]:
    """Traverse test rows in release order, starting with the longest configuration."""
    for config, count in SHARDS.items():
        for shard in range(count):
            yield from parquet_rows(DATASET, REVISION, f"data/{config}/test-{shard:05d}-of-{count:05d}.parquet")


def _path(name: str) -> str | None:
    path = PurePosixPath(name.replace("\\", "/").lstrip("/"))
    if path.suffix != ".py" or ".." in path.parts or any(c in name for c in "\n\r\x00"):
        return None
    return str(path)


def _continuation(marin, text: str, uid: str, name: str) -> tuple[str, str, int] | None:
    ids = encode(marin, text[:MAX_FILE_CHARS])
    last = min(MAX_PREFIX, len(ids) - CONTINUATION)
    if last < MIN_PREFIX:
        return None
    rng = random.Random(f"{SEED}/{uid}/{name}")
    # Retry split Unicode scalars and boundaries that retokenize when scored separately.
    for end in rng.sample(range(MIN_PREFIX, last + 1), min(16, last - MIN_PREFIX + 1)):
        prefix = marin.decode(ids[:end], clean_up_tokenization_spaces=False)
        target = marin.decode(ids[end : end + CONTINUATION], clean_up_tokenization_spaces=False)
        if not text.startswith(prefix + target):
            continue
        if len(encode(marin, target)) == CONTINUATION and len(encode(marin, prefix)) == end:
            return prefix, target, end
    return None


def _history(snapshot: dict, name: str, prefix: str, stats: Counter[str]) -> str:
    names = [_path(entry) for entry in snapshot["filename"]]
    counts = Counter(names)
    sources = []
    for path, text in zip(names, snapshot["content"], strict=True):
        if path is None:
            continue
        if path == name or counts[path] > 1:
            stats["excluded_file_entries"] += 1
            continue
        sources.append((path, text))
    # Build the suffix of the sorted document backwards, even for one enormous file.
    parts = [f"# File: {name}\n{prefix}"]
    remaining = MAX_HISTORY_CHARS - len(parts[0])
    for path, text in sorted(sources, reverse=True):
        if remaining <= 0:
            break
        chunk = f"# File: {path}\n{text[-remaining:]}\n\n"
        parts.append(chunk[-remaining:])
        remaining -= len(parts[-1])
    return "".join(reversed(parts))


def _prompts(history: str, target: str, marin, qwen, *, upgrade: bool) -> dict[str, str] | None:
    n_bytes = len(history.encode())
    for length, grid in ((LONG_CONTEXT, HISTORY_GRID), (SHORT_CONTEXT, SHORT_GRID)):
        if n_bytes < length - 1024 or (upgrade and length == SHORT_CONTEXT):
            continue
        prompts = shared_prompts(history, target, marin, qwen, length)
        if prompts is None:
            continue
        if all(prompts[b].endswith(prompts[a]) and prompts[b] != prompts[a] for a, b in pairwise(grid)):
            return {key: prompts[key] for key in grid}
    return None


def select(rows: Iterable[dict], marin, qwen, seen: Seen) -> tuple[list[Sample], Counter[str]]:
    """Choose the first eligible example at the longest usable horizon per repository."""
    selected: dict[str, Sample] = {}
    targets = set()
    stats = Counter()
    for index, row in enumerate(rows):
        stats["rows"] += 1
        repo = row["repo"].strip().rstrip("/").casefold()
        uid = "lca/" + hashlib.sha256(repo.encode()).hexdigest()
        previous = selected.get(uid)
        if uid in seen.uids:
            stats["excluded_repository"] += 1
            continue
        if previous and "64k" in previous.example.prompts:
            stats["already_long"] += 1
            continue
        file = row["completion_file"]
        name = _path(file["filename"])
        if not repo or name is None:
            stats["invalid_name"] += 1
            continue
        cut = _continuation(marin, file["content"], uid, name)
        if cut is None:
            stats["no_continuation"] += 1
            continue
        prefix, target, end = cut
        if target in seen.targets or (target in targets and (not previous or previous.example.target != target)):
            stats["duplicate_target"] += 1
            continue
        history = _history(row["repo_snapshot"], name, prefix, stats)
        if target in history:
            stats["copied_target"] += 1
            continue
        prompts = _prompts(history, target, marin, qwen, upgrade=previous is not None)
        if prompts is None:
            stats["no_upgrade" if previous else "no_shared_window"] += 1
            continue
        if previous:
            targets.remove(previous.example.target)
            stats["upgraded"] += 1
        else:
            stats["accepted"] += 1
        targets.add(target)
        commit_digest = hashlib.sha256(row["commit_hash"].encode()).hexdigest()
        selected[uid] = Sample(Example("code", uid, prompts, target), index, commit_digest, end)
    return list(selected.values()), stats


def trim_65k(row: Example) -> Example:
    """Reuse the paired 262K panel's exact UTF-8 suffix including its 64K condition."""
    if "64k" not in row.prompts:
        return row
    return at_65k(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True, help="All prior natural panels")
    parser.add_argument("--out-65k", type=Path, required=True)
    parser.add_argument("--out-262k", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Scan at most this many input rows for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    paths = {path.resolve() for path in (args.out_65k, args.out_262k, args.manifest)}
    if len(paths) != 3 or any(path.exists() for path in paths):
        parser.error("Choose three unused output paths")
    seen = Seen()
    excluded = {seen.exclude(path) for path in args.exclude}
    if not BASELINE_PANELS <= excluded:
        parser.error("Include both original 16K and 65K panels in --exclude")
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION, trust_remote_code=False)
    qwen = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION, trust_remote_code=False)
    qwen.backend_tokenizer.normalizer = None
    samples, stats = select(islice(records(), args.limit), marin, qwen, seen)
    short = [trim_65k(s.example) for s in samples]
    long = [s.example for s in samples if "64k" in s.example.prompts]
    summary = {"stats": dict(stats), "n_65k": len(short), "n_262k": len(long)}
    if not samples:
        raise ValueError(f"No eligible repositories. {summary}")
    manifest = {
        **summary,
        "dataset": DATASET,
        "revision": REVISION,
        "shards": list(SHARDS.items()),
        "limit": args.limit,
        "seed": SEED,
        "prefix_range": [MIN_PREFIX, MAX_PREFIX],
        "continuation_tokens": CONTINUATION,
        "max_history_chars": MAX_HISTORY_CHARS,
        "max_file_chars": MAX_FILE_CHARS,
        "tokenizers": {marin_tokenizer: TOKENIZER_REVISION, QWEN: QWEN_REVISION},
        "excluded": sorted(excluded),
        "panel_65k_sha256": write_panel(args.out_65k, short),
        "panel_262k_sha256": write_panel(args.out_262k, long),
        "samples": [
            dict(uid=s.example.uid, index=s.row_index, commit_sha256=s.commit_digest, prefix_tokens=s.prefix_tokens)
            for s in samples
        ],
    }
    with args.manifest.open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
