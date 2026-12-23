# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Oracle-normalized MRCR on frozen Mochiko examples.

The four-condition contrast follows marin-community/marin#8701 (4bb8b762c3).
The original 4k suffix remains a separate recent-history diagnostic.
"""

import argparse
import json
import math
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, Score, _check_corpus, _check_match, _estimate, read_scores
from .corpus import MRCR, Example, parquet_rows
from .long_agents import write_panel
from .measure import read_examples

CONDITIONS = ("4k", "full", "query", "oracle", "remove_needle")
NEEDLES = (2, 4, 8)
DISTANCE_BOUNDS = (32_768, 65_536, 131_072)
RESAMPLES = 10_000
MIN_ORACLE_NATS = 0.10
MIN_POSITIVE_FRACTION = 0.99
MIN_RECOVERY = 0.80


def _controls(ex: Example, row: dict) -> Example:
    messages = json.loads(row["prompt"])
    selected = row["desired_msg_index"]
    nonce = row["random_string_to_prepend"]
    if not 1 <= selected < len(messages) - 2 or selected % 2 == 0 or len(messages) % 2:
        raise ValueError(f"Invalid selected request or incomplete conversation for {ex.uid}")
    if messages[0]["role"] != "user" or messages[-1]["role"] != "user":
        raise ValueError(f"Missing MRCR preamble or final query for {ex.uid}")
    if not ex.target or row["answer"] != nonce + ex.target or messages[selected + 1]["content"] != ex.target:
        raise ValueError(f"Target mismatch for {ex.uid}")
    turns = [f"{m['role'].capitalize()}: {m['content']}\n" for m in messages]
    suffix = turns[-1] + "Assistant: " + nonce
    full = "".join(turns[:-1]) + suffix
    if full != ex.prompts["full"] or turns[0] + suffix != ex.prompts["query"] or not full.endswith(ex.prompts["4k"]):
        raise ValueError(f"Frozen prompts differ from the official row for {ex.uid}")

    # Keep all occurrences so the ordinal in the final query still selects the same response.
    needles, distractors = [], []
    for i in range(1, len(messages) - 1, 2):
        if messages[i]["role"] != "user" or messages[i + 1]["role"] != "assistant":
            raise ValueError(f"Malformed turn pair for {ex.uid}")
        group = needles if messages[i]["content"] == messages[selected]["content"] else distractors
        group.append(turns[i] + turns[i + 1])
    if len(needles) != ex.needles or row["n_needles"] != ex.needles:
        raise ValueError(f"Needle count mismatch for {ex.uid}")
    prompts = {key: ex.prompts[key] for key in ("4k", "full", "query")}
    prompts["oracle"] = turns[0] + "".join(needles) + suffix
    prompts["remove_needle"] = turns[0] + "".join(distractors) + suffix
    return replace(ex, prompts=prompts)


def supplement(examples: Sequence[Example]) -> list[Example]:
    """Join the exact frozen row indices to the pinned official shards, retaining panel order."""
    shards: dict[str, dict[int, Example]] = defaultdict(dict)
    for ex in examples:
        identity = re.fullmatch(r"([248])-([01])-(0|[1-9][0-9]*)", ex.uid)
        if ex.source != "mrcr" or not identity or int(identity[1]) != ex.needles:
            raise ValueError(f"Invalid MRCR identity {ex.uid}")
        needles, shard, index = map(int, identity.groups())
        pending = shards[f"{needles}needle/{needles}needle_{shard}.parquet"]
        if index in pending:
            raise ValueError(f"Duplicate MRCR row {ex.uid}")
        pending[index] = ex

    result = {}
    for filename, pending in shards.items():
        for index, row in enumerate(parquet_rows("openai/mrcr", MRCR, filename)):
            if index in pending:
                ex = pending.pop(index)
                result[ex.uid] = _controls(ex, row)
            if not pending:
                break
        if pending:
            raise ValueError(f"Missing row {min(pending)} in {filename}")
    return [result[ex.uid] for ex in examples]


@dataclass(frozen=True)
class Recovery:
    model: str
    needles: int | None
    examples: int
    tokens: int
    ppl: dict[str, Estimate]
    isolated_gain_nats: Estimate
    distracted_gain_nats: Estimate
    positive_fraction: float
    zero_denominators: int
    recovery: Estimate | None
    passes_prior_gate: bool | None = None


def _draws(rows: list[Score]) -> np.ndarray:
    """Use one paired document sample across all conditions and checkpoints."""
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        if row.needles not in NEEDLES or row.distance is None or row.distance < 0:
            raise ValueError(f"Invalid MRCR stratum for {row.uid}")
        strata[row.needles, bisect_left(DISTANCE_BOUNDS, row.distance)].append(i)
    rng = np.random.default_rng(0)
    weights = np.ones((RESAMPLES + 1, len(rows)))
    for indices in strata.values():
        n = len(indices)
        weights[1:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    return weights


def _recovery(
    path: Path, scores: dict[Key, Score], uids: list[str], weights: np.ndarray, needles: int | None
) -> Recovery:
    bits = {c: np.array([scores["mrcr", uid, c].bits for uid in uids]) for c in CONDITIONS}
    tokens = weights @ np.array([scores["mrcr", uid, "full"].n_tokens for uid in uids])
    ppl = {name: _estimate(np.exp2((weights @ values) / tokens)) for name, values in bits.items()}
    isolated = (weights @ (bits["query"] - bits["oracle"])) * math.log(2) / tokens
    distracted = (weights @ (bits["remove_needle"] - bits["full"])) * math.log(2) / tokens
    oracle = _estimate(isolated)
    positive = float(np.mean(isolated[1:] > 0))
    zeros = int(np.count_nonzero(isolated[1:] == 0))
    recovery = None
    if oracle.value >= MIN_ORACLE_NATS and oracle.low > 0 and positive >= MIN_POSITIVE_FRACTION and zeros == 0:
        recovery = _estimate(distracted / isolated)
    return Recovery(
        str(path), needles, len(uids), int(tokens[0]), ppl, oracle, _estimate(distracted), positive, zeros, recovery
    )


def summarize(corpus: Path, paths: Sequence[Path]) -> list[Recovery]:
    """Pool target tokens within each model and report per-needle and overall recovery."""
    files = [read_scores(path) for path in paths]
    _check_corpus(corpus, files[0], None, None, 0)
    for other in files[1:]:
        _check_match(files[0], other)
    rows = [s for key, s in sorted(files[0].items()) if key[2] == "full"]
    if files[0].keys() != {("mrcr", row.uid, c) for row in rows for c in CONDITIONS}:
        raise ValueError("Expected all five MRCR conditions for every task")
    weights = _draws(rows)
    uids = [row.uid for row in rows]
    results = []
    for path, scores in zip(paths, files, strict=True):
        slices = []
        for count in NEEDLES:
            indices = [i for i, row in enumerate(rows) if row.needles == count]
            if indices:
                slices.append(_recovery(path, scores, [uids[i] for i in indices], weights[:, indices], count))
        overall = _recovery(path, scores, uids, weights, None)
        passes = (
            overall.recovery is not None
            and overall.recovery.low >= MIN_RECOVERY
            and overall.distracted_gain_nats.low > 0
            and len(slices) == len(NEEDLES)
            and all(s.distracted_gain_nats.low > 0 for s in slices)
        )
        results.extend([replace(overall, passes_prior_gate=passes), *slices])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--corpus", required=True, help="Original frozen JSONL.gz panel")
    build.add_argument("--out", type=Path, required=True)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--corpus", type=Path, required=True, help="Five-condition supplement")
    analyze.add_argument("scores", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        _, examples = read_examples(args.corpus, 0, ["mrcr"])
        print("MRCR tasks", len(examples), "dataset_hash", write_panel(args.out, supplement(examples)))
    else:
        for row in summarize(args.corpus, args.scores):
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
