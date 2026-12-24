# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate the benefit of a real distant prefix from the cost of unrelated history.

Build once per tokenizer. Run measure.py on the result with --conditions swapped.
Each --pair supplies the original recent/full scores and the corresponding swapped scores.
Use --recent 16k at 65K or --recent 64k at 262K for both build and analyze.
Compare checkpoints on the same exchange panel. The first pair is the reference.

For a length sensitivity, build Marin with --write-pairing PLAN.json then
build Qwen and analyze either with --pairing PLAN.json. This fixes donor
groups by Marin distant length. Each tokenizer still chooses its own cut.
At 262K, measure --length-matched-swap reproduces the same exchange from
the original corpus in memory, including the canonical panel digest.

Benefit is swapped BPB minus true full BPB. Distractor cost is swapped minus recent
BPB and includes the topic break, changed positions and retained bridge. Their
difference is the original context gain. Positive benefit alone can reflect
worse handling of unrelated prefixes, so inspect all three losses together.
"""

import argparse
import gzip
import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from pathlib import Path
from typing import Protocol

import numpy as np
from tokenizers.decoders import ByteLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest as fingerprint

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, _estimate, attention_settings
from .corpus import TOKENIZER_REVISION, Example, encode

# Importing experiments.marin_tokenizer loads the JAX training stack on PyTorch workers.
MARIN_TOKENIZER = "marin-community/marin-tokenizer"
CONDITIONS = ("4k", "full", "swapped")
RECENT = ("4k", "16k", "64k")
BRIDGE = 16


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _key(ex: Example) -> str:
    return _hash(f"{SEED}/{ex.source}/{ex.uid}")


def blocks(examples: Sequence[Example], lengths: dict[str, int] | None = None) -> Iterator[list[Example]]:
    """Pair within domains by seeded hash, optionally sorting by distant length first."""
    if not examples or any(ex.source not in NATURAL for ex in examples):
        raise ValueError("Expected a nonempty natural-text panel")
    if len({(ex.source, ex.uid) for ex in examples}) != len(examples):
        raise ValueError("Repeated document in exchange panel")
    for source in NATURAL:
        rows = [ex for ex in examples if ex.source == source]
        if len(rows) == 1:
            raise ValueError(f"Need at least two documents for {source}")
        rows.sort(key=_key)
        trio = len(rows) - 3 if len(rows) % 2 else None
        if lengths is not None:
            rows.sort(key=lambda ex: lengths[_key(ex)])
            if trio is not None:
                # Even starts leave an even count of adjacent partners on both sides.
                trio = min(
                    range(0, len(rows) - 2, 2),
                    key=lambda i: (lengths[_key(rows[i + 2])] - lengths[_key(rows[i])], _key(rows[i])),
                )
        i: int = 0
        while i < len(rows):
            end = i + (3 if i == trio else 2)
            yield rows[i:end]
            i = end


def _manifest(groups: list[list[Example]], recent: str, lengths: dict[str, int]) -> dict:
    # Commit to the exact conditioning texts, independently of the continuation.
    prompts = [
        [ex.source, _key(ex), _hash(ex.prompts["full"]), _hash(ex.prompts[recent])] for group in groups for ex in group
    ]
    plan = dict(
        revision=TOKENIZER_REVISION,
        recent=recent,
        prompts_sha256=fingerprint(prompts),
        blocks=[[[_key(ex), lengths[_key(ex)]] for ex in group] for group in groups],
    )
    return dict(plan, sha256=fingerprint(plan))


def _distant_lengths(examples: Sequence[Example], marin, recent: str) -> dict[str, int]:
    if any(recent not in ex.prompts or "full" not in ex.prompts for ex in examples):
        raise ValueError(f"Need {recent} and full prompts on every document")
    lengths = {
        _key(ex): len(encode(marin, ex.prompts["full"])) - len(encode(marin, ex.prompts[recent])) for ex in examples
    }
    if any(n <= 0 for n in lengths.values()):
        raise ValueError("Need a positive distant history for every document")
    return lengths


def write_pairing(path: Path, examples: Sequence[Example], marin, recent: str) -> str:
    """Freeze adjacent pairs and the smallest-spread eligible trio using only Marin prompts."""
    lengths = _distant_lengths(examples, marin, recent)
    plan = _manifest(list(blocks(examples, lengths)), recent, lengths)
    with path.open("x") as out:
        json.dump(plan, out, sort_keys=True, separators=(",", ":"))
        out.write("\n")
    return plan["sha256"]


def _exchange(group: list[Example], tok, recent_label: str) -> tuple[list[Example], int, list[int]]:
    def decode(ids):
        return tok.decode(ids, clean_up_tokenization_spaces=False)

    full, distant = [], []
    for ex in group:
        if recent_label not in ex.prompts or "full" not in ex.prompts:
            raise ValueError(f"Missing {recent_label} or full prompt for {ex.uid}")
        prompt, recent = ex.prompts["full"], ex.prompts[recent_label]
        ids, short, target = (encode(tok, text) for text in (prompt, recent, ex.target))
        reversible = (decode(ids), decode(short), decode(target)) == (prompt, recent, ex.target)
        if not short or not target or not prompt.endswith(recent) or not reversible:
            raise ValueError(f"Invalid recent suffix or non-reversible text for {ex.uid}")
        full.append(ids)
        distant.append(len(ids) - len(short))
    # Use the same cut in every member, before whitespace at a word boundary. The
    # bridge protects the recent text even when encoding that text alone changes its first token.
    byte_level = type(tok) is PreTrainedTokenizerFast and isinstance(tok.backend_tokenizer.decoder, ByteLevel)
    for cut in range(min(distant) - BRIDGE, min(distant) // 2, -1):
        if not all(decode(ids[cut : cut + 1])[:1].isspace() for ids in full):
            continue
        # ByteLevel concatenates bytes. A complete whitespace scalar at the end of
        # one token also ends the whole prefix. A split UTF-8 scalar still needs
        # the exact check below, as do decoders with context-sensitive endings.
        if byte_level and any(decode(ids[cut - 1 : cut])[-1:].isspace() for ids in full):
            continue
        prefixes = [decode(ids[:cut]) for ids in full]
        if any(not prefix or prefix[-1].isspace() for prefix in prefixes):
            continue
        exchanged = []
        for i, ex in enumerate(group):
            head, tail = full[i - 1][:cut], full[i][cut:]
            prefix, suffix = prefixes[i - 1], decode(tail)
            if not suffix.endswith(ex.prompts[recent_label]):
                break
            if not group[i - 1].prompts["full"].startswith(prefix) or not ex.prompts["full"].endswith(suffix):
                break
            swapped = prefix + suffix
            if swapped == ex.prompts["full"] or encode(tok, swapped) != head + tail or decode(head + tail) != swapped:
                break
            prompts = {recent_label: ex.prompts[recent_label], "full": ex.prompts["full"], "swapped": swapped}
            exchanged.append(replace(ex, prompts=prompts))
        else:
            return exchanged, cut, [n - cut for n in distant]
    raise ValueError(f"No clean common token boundary for {[ex.uid for ex in group]}")


def in_memory_swap(examples: Sequence[Example], tokenizer, *, marin=None) -> tuple[str, list[Example]]:
    """Match by Marin length, swap beyond 64K with the scorer tokenizer and hash the virtual panel."""
    if marin is None:
        marin = AutoTokenizer.from_pretrained(MARIN_TOKENIZER, revision=TOKENIZER_REVISION)
    lengths = _distant_lengths(examples, marin, "64k")
    digest = hashlib.sha256()
    result = []
    for group in blocks(examples, lengths):
        rows, _, _ = _exchange(group, tokenizer, "64k")
        for row in rows:
            # Match long_agents.write_panel before dropping the unscored prompts.
            digest.update((json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n").encode())
            result.append(replace(row, prompts={"swapped": row.prompts["swapped"]}))
    return digest.hexdigest(), result


def supplement(examples: Sequence[Example], tok, recent: str = "4k", *, pairing: Path | None = None) -> list[Example]:
    """Exchange the exact remote tokens once each, leaving target bytes and positions fixed."""
    result, cuts, bridges = [], [], []
    for group in paired_blocks(examples, recent, pairing):
        rows, cut, bridge = _exchange(group, tok, recent)
        result.extend(rows)
        cuts.append(cut)
        bridges.extend(bridge)
    print("exchanged tokens", min(cuts), max(cuts), "retained beyond", recent, min(bridges), max(bridges))
    print("blocks", len(cuts), "documents", len(result), "trios", len(result) - 2 * len(cuts))
    return result


class _Endpoint(Protocol):
    @property
    def path(self) -> str: ...


@dataclass(frozen=True)
class Model:
    size: str
    checkpoint: str
    attention: tuple
    overrides: str
    endpoints: tuple[_Endpoint, ...]

    @property
    def stage(self) -> str:
        return self.attention[0]


@dataclass(frozen=True)
class Scores:
    model: Model
    original_hash: str
    bits: dict[Key, float]
    counts: dict[Key, tuple[int, int]]


def _bridges(group: list[Example], recent_label: str = "4k") -> int:
    """Verify a full cycle and measure the largest retained suffix beyond the recent cap."""
    full = [ex.prompts["full"] for ex in group]
    swap = [ex.prompts["swapped"] for ex in group]
    recent = [ex.prompts[recent_label] for ex in group]
    # Each swap takes the preceding head and keeps its own tail. Its length
    # change fixes adjacent cuts relative to one another, even for unequal
    # token/character ratios. Choose the earliest mutually feasible cuts.
    offsets = list(accumulate(len(f) - len(s) for f, s in zip(full, swap, strict=True)))
    if offsets[-1]:
        raise ValueError("Donor exchange did not conserve the block's text length")
    start = 0
    bridges = []
    for f, s, r, offset in zip(full, swap, recent, offsets, strict=True):
        if not r or not f.endswith(r) or not s.endswith(r) or f == s:
            raise ValueError("Invalid exchange or changed recent suffix")
        backward = zip(reversed(f), reversed(s), strict=False)
        common = next((i for i, (a, b) in enumerate(backward) if a != b), min(len(f), len(s)))
        start = max(start, max(1, len(f) - common) - offset)
        bridges.append(len(f[len(f) - common : -len(r)].encode()))
    cuts = [start + offset for offset in offsets]
    for i, cut in enumerate(cuts):
        if cut > len(full[i]) - len(recent[i]) or swap[i] != full[i - 1][: cuts[i - 1]] + full[i][cut:]:
            raise ValueError("Swapped text does not match the prescribed donor rotation")
    return max(bridges)


def paired_blocks(
    examples: Sequence[Example], recent: str, pairing: Path | None, scores: Sequence[Scores] = ()
) -> list[list[Example]]:
    """Check a shared donor plan before applying it to either tokenizer's panel."""
    if pairing is None:
        return list(blocks(examples))
    plan = json.loads(pairing.read_text())
    if not isinstance(plan, dict) or plan.get("recent") != recent or plan.get("revision") != TOKENIZER_REVISION:
        raise ValueError("Pairing plan has a different recent cap or Marin tokenizer revision")
    try:
        lengths = {key: n for group in plan["blocks"] for key, n in group}
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Malformed pairing plan") from exc
    if lengths.keys() != {_key(ex) for ex in examples} or any(type(n) is not int or n <= 0 for n in lengths.values()):
        raise ValueError("Unexpected pairing documents or lengths")
    groups = list(blocks(examples, lengths))
    if _manifest(groups, recent, lengths) != plan:
        raise ValueError("Pairing plan, order or prompt digest differs")
    for file in scores:
        if file.model.stage == "qwen":
            continue
        for ex in examples:
            full = file.counts[ex.source, ex.uid, "full"][0]
            short = file.counts[ex.source, ex.uid, recent][0]
            if full - short != lengths[_key(ex)]:
                raise ValueError("Pairing length differs from native prompt token counts")
    return groups


def _model(row: dict) -> Model:
    """Bind each score to its checkpoint and validate derived weights without restoring them."""
    from . import handoff_mean, history_contrast, history_transfer  # noqa: PLC0415 - JAX analysis only.
    from .interpolate import Endpoint  # noqa: PLC0415 - JAX analysis only.
    from .policy_comparison import _checkpoint  # noqa: PLC0415 - depends on measure.
    from .temporal_mean import TemporalMean  # noqa: PLC0415 - JAX analysis only.

    checkpoint = _checkpoint(row)
    size = row["size"]
    if not checkpoint or not size:
        raise ValueError("Missing checkpoint identity")
    if row["stage"] == "qwen":
        repo, _, revision = checkpoint.partition("@")
        if repo != f"Qwen/Qwen3.5-{size}-Base" or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Expected a pinned Qwen3.5 Base revision")
    else:
        revision = TOKENIZER_REVISION
    if row.get("tokenizer_revision") not in (None, revision):
        raise ValueError("Changed tokenizer revision")

    kind = checkpoint.partition(":")[0]
    validators = {
        "history_contrast": history_contrast.checkpoint_id,
        "history_transfer": history_transfer.checkpoint_id,
        "handoff_mean": handoff_mean.checkpoint_id,
    }
    if kind in validators:
        validators[kind](row)
    endpoints = tuple(
        Endpoint(**info)
        for field in ("temporal_sources", "full_sources", "matched_sources", "cut_sources")
        for info in row.get(field, ())
    )
    if kind == "handoff_mean":
        endpoints = (Endpoint(**row["parent_source"]), *endpoints)
    elif kind == "temporal_mean":
        if TemporalMean(endpoints).metadata()["checkpoint"] != checkpoint:
            raise ValueError("Unexpected ordered temporal mean sources or weights")
    elif endpoints and kind not in validators:
        raise ValueError("Unexpected ordered sources on a raw checkpoint")
    if any(not s.metadata_digest or not s.weights for s in endpoints):
        raise ValueError("Missing source manifest or weight path")
    for path in (checkpoint, *(s.path for s in endpoints)):
        match = re.search(r"(?:^|/)cg169-(d\d+)-", path)
        if match and match[1] != size:
            raise ValueError("Checkpoint trajectory and recorded size differ")
    # adapter_sha256 is part of attention_settings. Compare the recipe fields too.
    overrides = {
        k: v
        for k, v in row.items()
        if v is not None
        and (
            k.startswith(("tail_", "query_gate_", "recent_"))
            or k in ("global_kv", "kv_handoff", "checkpoint_metadata_sha256", "query_adapter")
        )
    }
    return Model(size, checkpoint, attention_settings(row), json.dumps(overrides, sort_keys=True), endpoints)


def verified_scores(examples: list[Example], digest: str, original: Path, swapped: Path, recent: str) -> Scores:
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
                if source not in sources:
                    continue
                try:
                    runs.add(_model(row))
                except (KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid checkpoint metadata in {path}") from exc
                panels.add(row["dataset_hash"])
                if condition not in conditions:
                    continue
                key = source, uid, condition
                if key in rows or (source, uid) not in documents:
                    raise ValueError(f"Duplicate or unexpected score {key}")
                ex = documents[source, uid]
                if (
                    condition not in ex.prompts
                    or row["prompt_hash"] != _hash(ex.prompts[condition])
                    or row["target_hash"] != _hash(ex.target)
                ):
                    raise ValueError(f"Prompt or target mismatch for {key}")
                if (
                    row["n_bytes"] != len(ex.target.encode())
                    or not 0 <= row["bits"] < np.inf
                    or any(type(row[k]) is not int or row[k] <= 0 for k in ("n_tokens", "prompt_tokens"))
                ):
                    raise ValueError(f"Invalid target or loss for {key}")
                rows[key] = row
        if len(panels) != 1 or not all(panels) or ("swapped" in conditions and panels != {digest}):
            raise ValueError(f"Wrong or mixed evaluation panel in {path}")
        if "full" in conditions:
            original_hash = next(iter(panels))
    if len(runs) != 1 or len(rows) != len(examples) * 3:
        raise ValueError("Mixed checkpoint, attention settings or incomplete exchange scores")
    for ex in examples:
        short, full, swap = [rows[ex.source, ex.uid, c] for c in (recent, "full", "swapped")]
        if not 0 < short["prompt_tokens"] < full["prompt_tokens"] == swap["prompt_tokens"]:
            raise ValueError(f"Unequal long contexts for {ex.uid}")
        if not short["n_tokens"] == full["n_tokens"] == swap["n_tokens"]:
            raise ValueError(f"Target tokenization changed for {ex.uid}")
    return Scores(
        runs.pop(),
        original_hash,
        {key: row["bits"] for key, row in rows.items()},
        {key: (row["prompt_tokens"], row["n_tokens"]) for key, row in rows.items()},
    )


def _bits(examples: list[Example], digest: str, original: Path, swapped: Path, recent: str = "4k") -> dict[Key, float]:
    return verified_scores(examples, digest, original, swapped, recent).bits


@dataclass(frozen=True)
class Comparison:
    model: str
    source: str
    documents: int
    blocks: int
    bpb: dict[str, Estimate]
    delta_from_first: dict[str, Estimate] | None


def summarize(
    corpus: Path, pairs: Sequence[tuple[Path, Path]], recent: str = "4k", *, pairing: Path | None = None
) -> list[Comparison]:
    """Pool bytes within each domain and bootstrap exchange blocks across all runs jointly."""
    digest = hashlib.sha256()
    examples = []
    with gzip.open(corpus, "rb") as stream:
        for line in stream:
            digest.update(line)
            examples.append(Example(**json.loads(line)))
    scores = [verified_scores(examples, digest.hexdigest(), *pair, recent) for pair in pairs]
    files = [file.bits for file in scores]
    groups = paired_blocks(examples, recent, pairing, scores)
    for group in groups:
        _bridges(group, recent)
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
    plans = build.add_mutually_exclusive_group()
    plans.add_argument("--write-pairing", type=Path, help="Create the length-matched plan with the Marin tokenizer")
    plans.add_argument("--pairing", type=Path, help="Use a frozen Marin length-matched plan")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--pairing", type=Path, help="Use the same donor plan as the panel build")
    analyze.add_argument("--corpus", type=Path, required=True)
    analyze.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("ORIGINAL", "SWAPPED"))
    for action in (build, analyze):
        action.add_argument("--recent", choices=RECENT, default="4k")
    args = parser.parse_args()
    if args.command == "build":
        from . import mrcr_replication  # noqa: PLC0415 - panel builders import JAX.
        from .long_agents import QWEN_REVISION, write_panel  # noqa: PLC0415 - panel builders import JAX.
        from .measure import read_examples  # noqa: PLC0415 - measure uses in_memory_swap.

        if args.write_pairing and args.tokenizer != "marin":
            parser.error("--write-pairing requires --tokenizer marin")
        _, examples = read_examples(args.corpus, 0, args.sources)
        if args.tokenizer == "marin":
            tok = AutoTokenizer.from_pretrained(MARIN_TOKENIZER, revision=TOKENIZER_REVISION)
        else:
            repo, revision = "Qwen/Qwen3.5-0.8B-Base", QWEN_REVISION
            if args.recent == "64k":
                repo, revision = mrcr_replication.QWEN, mrcr_replication.QWEN_REVISION
            tok = AutoTokenizer.from_pretrained(repo, revision=revision)
            tok.backend_tokenizer.normalizer = None
        if args.write_pairing:
            print("pairing_sha256", write_pairing(args.write_pairing, examples, tok, args.recent))
        rows = supplement(examples, tok, args.recent, pairing=args.write_pairing or args.pairing)
        print("dataset_hash", write_panel(args.out, rows))
    else:
        for row in summarize(args.corpus, args.pair, args.recent, pairing=args.pairing):
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
