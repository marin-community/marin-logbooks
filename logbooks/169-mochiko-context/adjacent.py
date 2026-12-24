# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score the common end of each original history as an adjacent continuation.

The original continuation never enters the new panel. A history's nominal cap
covers the remaining prompt and the teacher-forced continuation together.
The transformed text stays in memory on the worker.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from itertools import pairwise

from .corpus import Example

# Keep this grid independent of the JAX data builders on Qwen workers.
HISTORY_GRID = ("4k", "16k", "32k", "64k", "128k", "full")
SOURCES = ("book", "code")
MAX_BYTES = 4096


def _adjacent(example: Example) -> Example:
    if example.source not in SOURCES or not all(cap in example.prompts for cap in HISTORY_GRID):
        raise ValueError("Expected a book or code document with all six histories")
    histories = [example.prompts[cap] for cap in HISTORY_GRID]
    if any(len(a) >= len(b) or not b.endswith(a) for a, b in pairwise(histories)):
        raise ValueError("Adjacent histories must be strictly nested suffixes")

    raw = histories[0].encode()
    start = len(raw) - min(MAX_BYTES, len(raw) // 2)
    # Round the left boundary forward past any UTF-8 continuation bytes.
    while start < len(raw) and raw[start] & 0xC0 == 0x80:
        start += 1
    if start == len(raw):
        raise ValueError("The common suffix contains no complete Unicode character within the target budget")
    target = raw[start:].decode()
    prompts = {cap: example.prompts[cap][: -len(target)] for cap in HISTORY_GRID}
    return replace(example, prompts=prompts, target=target)


def adjacent_examples(examples: Sequence[Example]) -> tuple[str, list[Example]]:
    """Return the canonical panel SHA-256 and transformed rows in (source, uid) order.

    The hash covers all six views in the usual uncompressed UTF-8 JSONL
    format, independent of the requested scoring subset and tokenizer.
    """
    if not examples or len({(ex.source, ex.uid) for ex in examples}) != len(examples):
        raise ValueError("Expected a nonempty panel of distinct documents")
    digest = hashlib.sha256()
    rows = []
    for example in sorted(examples, key=lambda ex: (ex.source, ex.uid)):
        row = _adjacent(example)
        digest.update((json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n").encode())
        rows.append(row)
    return digest.hexdigest(), rows
