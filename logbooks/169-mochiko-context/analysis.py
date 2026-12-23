# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired BPB estimates over documents. Deltas are candidate minus reference."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

NATURAL = ("book", "code", "agent")
SOURCES = (*NATURAL, "lookup", "mrcr")
RESAMPLES = 4000
SEED = 169
ATTENTION_FIELDS = ("stage", "qk", "log_scaling_n_floor", "log_scaling_alpha", "log_scaling_power")
type Key = tuple[str, str, str]
type Group = tuple[str, str, int | None]


def attention_settings(row: dict) -> tuple:
    """Read the attention settings. Earlier runs have zero additional query ramps."""
    return (
        *(row.get(k) for k in ATTENTION_FIELDS),
        row.get("depth_ramp", 0.0),
        row.get("uniform_ramp", 0.0),
        row.get("adapter_sha256"),
    )


@dataclass(frozen=True)
class Score:
    source: str
    uid: str
    condition: str
    bits: float
    n_bytes: int
    n_tokens: int
    dataset_hash: str
    target_hash: str
    prompt_hash: str
    distance: int | None
    needles: int | None
    greedy_exact: bool | None

    @property
    def target(self) -> tuple[str, int, int | None, int | None]:
        return self.target_hash, self.n_bytes, self.distance, self.needles


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


@dataclass(frozen=True)
class Summary:
    source: str
    condition: str
    weighting: str
    n_docs: int
    n_bytes: int
    short_bpb: Estimate
    full_bpb: Estimate
    gain: Estimate
    delta_short_bpb: Estimate | None
    delta_full_bpb: Estimate | None
    delta_gain: Estimate | None
    distance_bin: int | None
    short_exact: float | None
    full_exact: float | None


def read_scores(path: Path) -> dict[Key, Score]:
    """Index one checkpoint's scores, rejecting incomplete pairs and changing targets."""
    scores = {}
    runs = set()
    names = tuple(f.name for f in fields(Score))
    with path.open() as rows:
        for line in rows:
            raw = json.loads(line)
            runs.add((raw.get("checkpoint"), raw.get("size"), *attention_settings(raw)))
            row = Score(**{name: raw[name] for name in names})
            key = row.source, row.uid, row.condition
            if key in scores:
                raise ValueError(f"Duplicate score {key} in {path}")
            if row.source not in SOURCES or not row.uid or not row.condition:
                raise ValueError(f"Invalid score key {key}")
            if not math.isfinite(row.bits) or row.bits < 0 or row.n_bytes <= 0 or row.n_tokens <= 0:
                raise ValueError(f"Invalid loss or target length for {key}")
            if row.source == "lookup" and not isinstance(row.greedy_exact, bool):
                raise ValueError(f"Missing lookup generation result for {key}")
            scores[key] = row
    if len(runs) > 1:
        raise ValueError(f"Mixed checkpoint or attention settings in {path}")
    if not scores or len({s.dataset_hash for s in scores.values()}) != 1:
        raise ValueError(f"Expected one nonempty dataset in {path}")
    for (source, uid, condition), score in scores.items():
        full = scores.get((source, uid, "full"))
        if full is None or (source, uid, "4k") not in scores:
            raise ValueError(f"Missing 4k/full score for {(source, uid)} in {path}")
        if (score.target, score.n_tokens) != (full.target, full.n_tokens):
            raise ValueError(f"Target changed under {condition} for {(source, uid)}")
    return scores


def _select(path: Path, conditions: Sequence[str] | None, sources: Sequence[str] | None) -> dict[Key, Score]:
    scores = read_scores(path)
    if sources:
        if missing := set(sources) - {s.source for s in scores.values()}:
            raise ValueError(f"Missing sources {sorted(missing)} in {path}")
        scores = {k: s for k, s in scores.items() if s.source in sources}
    if conditions is None:
        return scores
    wanted = set(conditions) | {"full"}
    if missing := wanted - {s.condition for s in scores.values()}:
        raise ValueError(f"Missing conditions {sorted(missing)} in {path}")
    return {k: s for k, s in scores.items() if s.condition in wanted}


def _check_corpus(
    path: Path,
    scores: dict[Key, Score],
    conditions: Sequence[str] | None,
    sources: Sequence[str] | None,
    per_source: int,
) -> None:
    digest = hashlib.sha256()
    seen = set()
    counts = Counter()
    with gzip.open(path, "rb") as rows:
        for line in rows:
            digest.update(line)
            item = json.loads(line)
            if sources and item["source"] not in sources:
                continue
            counts[item["source"]] += 1
            if per_source and counts[item["source"]] > per_source:
                continue
            target = item["target"].encode()
            identity = hashlib.sha256(target).hexdigest(), len(target), item["distance"], item["needles"]
            for name, text in item["prompts"].items():
                if conditions is not None and name != "full" and name not in conditions:
                    continue
                key = item["source"], item["uid"], name
                if key in seen or key not in scores:
                    raise ValueError(f"Duplicate example or missing score for {key}")
                row = scores[key]
                if row.target != identity or row.prompt_hash != hashlib.sha256(text.encode()).hexdigest():
                    raise ValueError(f"Score differs from corpus for {key}")
                seen.add(key)
    if seen != scores.keys() or digest.hexdigest() != next(iter(scores.values())).dataset_hash:
        raise ValueError(f"Scores do not match corpus {path}")


def _draws(rows: list[Score], files: list[dict[Key, Score]], resamples: int, seed: int) -> dict[str, np.ndarray]:
    # One row of bootstrap counts per draw, shared across both contexts and both models.
    # Row zero holds the observed sample. Domains get independent, reproducible draws.
    n = len(rows)
    rng = np.random.default_rng([seed, SOURCES.index(rows[0].source)])
    counts = np.ones((resamples + 1, n))
    counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
    sizes = np.array([s.n_bytes for s in rows])[:, None]
    bits = np.array([[file[s.source, s.uid, c].bits for file in files for c in (s.condition, "full")] for s in rows])
    return {"micro": (counts @ bits) / (counts @ sizes), "macro": counts @ (bits / sizes) / n}


def _estimate(values: np.ndarray) -> Estimate:
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return Estimate(float(values[0]), float(low), float(high))


def matched_draws(
    paths: Sequence[Path], corpus: Path, sources: Sequence[str], condition: str = "4k"
) -> dict[str, np.ndarray]:
    """Return pooled BPB by draw, checkpoint and context, sharing draws across all checkpoints."""
    files = [_select(path, [condition], sources) for path in paths]
    _check_corpus(corpus, files[0], [condition], sources, 0)
    for other in files[1:]:
        _check_match(files[0], other)
    samples = {}
    for source in sources:
        rows = [s for key, s in sorted(files[0].items()) if key[0] == source and key[2] == condition]
        draws = _draws(rows, files, RESAMPLES, SEED)["micro"]
        samples[source] = draws.reshape(len(draws), len(files), 2)
    if set(NATURAL) <= set(samples):
        samples["natural"] = np.mean([samples[k] for k in NATURAL], axis=0)
    return samples


def _check_match(scores: dict[Key, Score], other: dict[Key, Score]) -> None:
    if scores.keys() != other.keys():
        raise ValueError(f"Score sets differ, e.g. {min(scores.keys() ^ other.keys())}")
    for key, row in scores.items():
        ref = other[key]
        if (row.dataset_hash, row.prompt_hash, row.target) != (ref.dataset_hash, ref.prompt_hash, ref.target):
            raise ValueError(f"Different evaluation inputs for {key}")


def summarize(
    path: Path,
    reference: Path | None = None,
    *,
    corpus: Path | None = None,
    conditions: Sequence[str] | None = None,
    sources: Sequence[str] | None = None,
    per_source: int = 0,
    distance: bool = False,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> list[Summary]:
    """Compare each shorter or control prompt to full on the same examples.

    Micro pools bytes within each source. Macro averages document BPB. The
    natural aggregate averages three source estimates with equal weight.
    Distance bins cover [distance_bin, 2 * distance_bin) tokens.
    """
    scores = _select(path, conditions, sources)
    if corpus:
        _check_corpus(corpus, scores, conditions, sources, per_source)
    elif per_source:
        raise ValueError("Use --per-source with --corpus to check a pilot sample")
    files = [scores]
    if reference:
        other = _select(reference, conditions, sources)
        _check_match(scores, other)
        files.append(other)

    groups: dict[Group, list[Score]] = defaultdict(list)
    for key in sorted(scores):
        row = scores[key]
        if row.condition == "full":
            continue
        groups[row.source, row.condition, None].append(row)
        if distance and row.distance:
            groups[row.source, row.condition, 1 << (row.distance.bit_length() - 1)].append(row)
    if not groups:
        raise ValueError("Select at least one comparison condition")
    samples = {key: _draws(rows, files, resamples, seed) for key, rows in groups.items()}
    for condition in sorted({s.condition for s in scores.values()}):
        keys = [(source, condition, None) for source in NATURAL]
        if all(k in groups for k in keys):
            aggregate = "natural", condition, None
            groups[aggregate] = [s for k in keys for s in groups[k]]
            samples[aggregate] = {w: np.mean([samples[k][w] for k in keys], axis=0) for w in ("micro", "macro")}

    result = []
    for key, rows in groups.items():
        source, condition, bucket = key
        exact = full_exact = None
        if source == "lookup":
            exact = float(np.mean([s.greedy_exact for s in rows]))
            full_exact = float(np.mean([scores[source, s.uid, "full"].greedy_exact for s in rows]))
        for weighting, values in samples[key].items():
            short, full = values[:, 0], values[:, 1]
            delta_short = delta_full = delta_gain = None
            if reference:
                ds, df = short - values[:, 2], full - values[:, 3]
                delta_short, delta_full, delta_gain = _estimate(ds), _estimate(df), _estimate(ds - df)
            result.append(
                Summary(
                    source,
                    condition,
                    weighting,
                    len(rows),
                    sum(s.n_bytes for s in rows),
                    _estimate(short),
                    _estimate(full),
                    _estimate(short - full),
                    delta_short,
                    delta_full,
                    delta_gain,
                    bucket,
                    exact,
                    full_exact,
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--distance", action="store_true")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    for row in summarize(**vars(parser.parse_args())):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
