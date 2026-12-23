# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate the benefit of a real distant prefix from the cost of unrelated history.

Build once per tokenizer. Run measure.py on the result with --conditions swapped.
Each --pair supplies the original recent/full scores and the corresponding swapped scores.
Use --recent 16k for both build and analyze to isolate the 16K to 65K change.
Compare checkpoints on the same exchange panel. The first pair is the reference.

Benefit is swapped BPB minus true full BPB. Distractor cost is swapped minus recent
BPB and includes the topic break, changed positions and retained bridge. Their
difference is the original context gain. Positive benefit alone can reflect
worse handling of unrelated prefixes, so inspect all three losses together.
"""

import argparse
import gzip
import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, _estimate, attention_settings
from .corpus import TOKENIZER_REVISION, Example, encode
from .long_agents import QWEN_REVISION, write_panel
from .measure import read_examples

CONDITIONS = ("4k", "full", "swapped")
BRIDGE = 16


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def blocks(examples: Sequence[Example]) -> Iterator[list[Example]]:
    """Pair independent documents within domains. Rotate a final trio for odd counts."""
    if not examples or any(ex.source not in NATURAL for ex in examples):
        raise ValueError("Expected a nonempty natural-text panel")
    if len({(ex.source, ex.uid) for ex in examples}) != len(examples):
        raise ValueError("Repeated document in exchange panel")
    for source in NATURAL:
        rows = [ex for ex in examples if ex.source == source]
        if len(rows) == 1:
            raise ValueError(f"Need at least two documents for {source}")
        rows.sort(key=lambda ex: _hash(f"{SEED}/{source}/{ex.uid}"))
        for i in range(0, len(rows) - 1, 2):
            yield rows[i:] if len(rows) - i == 3 else rows[i : i + 2]


def _exchange(group: list[Example], tok, recent_label: str) -> tuple[list[Example], int, list[int]]:
    def decode(ids):
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    full, distant = [], []
    for ex in group:
        prompt, recent = ex.prompts["full"], ex.prompts[recent_label]
        ids, short, target = (encode(tok, text) for text in (prompt, recent, ex.target))
        reversible = (decode(ids), decode(short), decode(target)) == (prompt, recent, ex.target)
        if not short or not target or not prompt.endswith(recent) or not reversible:
            raise ValueError(f"Invalid recent suffix or non-reversible text for {ex.uid}")
        full.append(ids)
        distant.append(len(ids) - len(short))
    # Use the same cut in every member, before whitespace at a word boundary. The
    # bridge protects the recent text even when encoding that text alone changes its first token.
    for cut in range(min(distant) - BRIDGE, min(distant) // 2, -1):
        if not all(decode(ids[cut : cut + 1])[:1].isspace() for ids in full):
            continue
        exchanged = []
        for i, ex in enumerate(group):
            head, tail = full[i - 1][:cut], full[i][cut:]
            prefix, suffix = decode(head), decode(tail)
            if not prefix or prefix[-1].isspace() or not suffix.endswith(ex.prompts[recent_label]):
                break
            if not group[i - 1].prompts["full"].startswith(prefix) or not ex.prompts["full"].endswith(suffix):
                break
            swapped = prefix + suffix
            if swapped == ex.prompts["full"] or encode(tok, swapped) != head + tail:
                break
            prompts = {recent_label: ex.prompts[recent_label], "full": ex.prompts["full"], "swapped": swapped}
            exchanged.append(replace(ex, prompts=prompts))
        else:
            return exchanged, cut, [n - cut for n in distant]
    raise ValueError(f"No clean common token boundary for {[ex.uid for ex in group]}")


def supplement(examples: Sequence[Example], tok, recent: str = "4k") -> list[Example]:
    """Exchange the exact remote tokens once each, leaving target bytes and positions fixed."""
    result, cuts, bridges = [], [], []
    for group in blocks(examples):
        rows, cut, bridge = _exchange(group, tok, recent)
        result.extend(rows)
        cuts.append(cut)
        bridges.extend(bridge)
    print("exchanged tokens", min(cuts), max(cuts), "retained beyond", recent, min(bridges), max(bridges))
    return result


def _bits(examples: list[Example], digest: str, original: Path, swapped: Path, recent: str = "4k") -> dict[Key, float]:
    """Join old and new runs by exact prompt and target hashes, model and attention settings."""
    documents = {(ex.source, ex.uid): ex for ex in examples}
    sources = {ex.source for ex in examples}
    rows, runs = {}, set()
    for path, conditions in ((original, (recent, "full")), (swapped, ("swapped",))):
        panels = set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                source, uid, condition = row["source"], row["uid"], row["condition"]
                if condition not in conditions or source not in sources:
                    continue
                runs.add((row["checkpoint"], row["size"], *attention_settings(row)))
                panels.add(row["dataset_hash"])
                key = source, uid, condition
                if key in rows or (source, uid) not in documents:
                    raise ValueError(f"Duplicate or unexpected score {key}")
                ex = documents[source, uid]
                if row["prompt_hash"] != _hash(ex.prompts[condition]) or row["target_hash"] != _hash(ex.target):
                    raise ValueError(f"Prompt or target mismatch for {key}")
                if row["n_bytes"] != len(ex.target.encode()) or not 0 <= row["bits"] < np.inf or row["n_tokens"] <= 0:
                    raise ValueError(f"Invalid target or loss for {key}")
                rows[key] = row
        if len(panels) != 1 or ("swapped" in conditions and panels != {digest}):
            raise ValueError(f"Wrong or mixed evaluation panel in {path}")
    if len(runs) != 1 or len(rows) != len(examples) * 3:
        raise ValueError("Mixed checkpoint, attention settings or incomplete exchange scores")
    for ex in examples:
        short, full, swap = [rows[ex.source, ex.uid, c] for c in (recent, "full", "swapped")]
        if not short["prompt_tokens"] < full["prompt_tokens"] == swap["prompt_tokens"]:
            raise ValueError(f"Unequal long contexts for {ex.uid}")
        if not short["n_tokens"] == full["n_tokens"] == swap["n_tokens"]:
            raise ValueError(f"Target tokenization changed for {ex.uid}")
    return {key: row["bits"] for key, row in rows.items()}


@dataclass(frozen=True)
class Comparison:
    model: str
    source: str
    documents: int
    blocks: int
    bpb: dict[str, Estimate]
    delta_from_first: dict[str, Estimate] | None


def summarize(corpus: Path, pairs: Sequence[tuple[Path, Path]], recent: str = "4k") -> list[Comparison]:
    """Pool bytes within each domain and bootstrap exchange blocks across all runs jointly."""
    digest = hashlib.sha256()
    examples = []
    with gzip.open(corpus, "rb") as stream:
        for line in stream:
            digest.update(line)
            examples.append(Example(**json.loads(line)))
    files = [_bits(examples, digest.hexdigest(), *pair, recent=recent) for pair in pairs]
    groups = list(blocks(examples))
    samples = {}
    sizes: dict[str, tuple[int, int]] = {}
    for index, source in enumerate(NATURAL):
        units = [group for group in groups if group[0].source == source]
        n = len(units)
        if not n:
            continue
        sizes[source] = sum(map(len, units)), n
        rng = np.random.default_rng([SEED, index])
        counts = np.ones((RESAMPLES + 1, n))
        counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
        lengths = np.array([sum(len(ex.target.encode()) for ex in group) for group in units])[:, None]
        totals = np.array(
            [
                [sum(file[source, ex.uid, c] for ex in group) for file in files for c in (recent, "full", "swapped")]
                for group in units
            ]
        )
        samples[source] = ((counts @ totals) / (counts @ lengths)).reshape(len(counts), len(files), 3)
    if set(samples) in (set(NATURAL), {"book", "code"}):
        aggregate = "natural" if set(samples) == set(NATURAL) else "book_code"
        samples[aggregate] = np.mean(list(samples.values()), axis=0)
        sizes[aggregate] = len(examples), len(groups)

    result = []
    for source, sample in samples.items():
        short, full, swap = np.moveaxis(sample, -1, 0)
        metrics = dict(
            short=short,
            full=full,
            swapped=swap,
            benefit=swap - full,
            distractor_cost=swap - short,
            gain=short - full,
        )
        documents, count = sizes[source]
        for i, (path, _) in enumerate(pairs):
            estimates = {k: _estimate(v[:, i]) for k, v in metrics.items()}
            delta = {k: _estimate(v[:, i] - v[:, 0]) for k, v in metrics.items()} if i else None
            result.append(Comparison(str(path), source, documents, count, estimates, delta))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--corpus", required=True)
    build.add_argument("--tokenizer", choices=("marin", "qwen"), required=True)
    build.add_argument("--sources", nargs="+", choices=NATURAL, default=list(NATURAL))
    build.add_argument("--out", type=Path, required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--corpus", type=Path, required=True)
    analyze.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("ORIGINAL", "SWAPPED"))
    for action in (build, analyze):
        action.add_argument("--recent", choices=("4k", "16k"), default="4k")
    args = parser.parse_args()
    if args.command == "build":
        _, examples = read_examples(args.corpus, 0, args.sources)
        if args.tokenizer == "marin":
            tok = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
        else:
            tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
            tok.backend_tokenizer.normalizer = None
        print("dataset_hash", write_panel(args.out, supplement(examples, tok, args.recent)))
    else:
        for row in summarize(args.corpus, args.pair, args.recent):
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
