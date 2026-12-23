# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mix a causal, document-specific copying expert into teacher-forced probabilities.

At each predictor, use the empirical followers of its longest matching token
suffix (up to 32). Abstain if any tied follower is within 4608 tokens. Twelve
specialists require different minimum matches and interpolate at different
strengths. A Bayesian mixture starts each document and cap with 3/4 mass on
the base and the rest divided equally among specialists. Its total loss is
at most -log2(3/4) bits above the base per document, even on all misses.

Repeat --panel CORPUS SCORES [QWEN] for disjoint domains. The static
control is the earlier order-1 cache. short_copy gives every model view the
unguarded 4K copy bank. all_history uses that view's complete bank without
the distance rule. fixed_prior turns off posterior updates.

With --coefficient .125, also evaluate copying on top of the frozen corrected
two-view policy, using its own per-token probabilities for the posterior.
Report each method minus its own base. Lower BPB and higher gain are better.
QWEN adds full minus Qwen and Qwen G4 minus achieved G4 on 4K/full.
Use --qwen-copy for comparisons to the same copy rule on Qwen's own
tokenization. Both gap changes are method minus base, so negative means
less Qwen advantage. Intervals pair documents, pool bytes per domain and
weight book and code equally.
"""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import (
    NATURAL,
    Estimate,
    Key,
    _check_corpus,
    _check_match,
    _estimate,
    _select,
    attention_settings,
    read_scores,
)
from .attribution import token_rows, tokenizer_for
from .conditional_ensemble import BLEND_ARMS, RULE, _interval, _samples, _token_losses
from .conditional_report import TEMPERATURE
from .corpus import TOKENIZER_REVISION, Example, encode
from .history_ensemble import causal_bits
from .policy_comparison import _identity
from .suffix_cache import follower_likelihoods, interpolate

GUARD = 4608
MAX_SUFFIX = 32
MIN_LENGTHS = (2, 4, 8, 16)
MASSES = (1 / 64, 1 / 4, 3 / 4)
BASE_PRIOR = 3 / 4
METHODS = ("base", "static", "short_copy", "all_history", "fixed_prior", "adaptive")
CAPS = ("4k", "16k", "32k", "full")
PAIR = ("4k", "full")
type Panel = tuple[Path, ...]


@dataclass(frozen=True)
class Matches:
    """Longest suffix length, distance to newest tied follower and observed-token mass."""

    length: np.ndarray
    distance: np.ndarray
    probability: np.ndarray


def longest_followers(prompt: list[int], target: list[int]) -> Matches:
    """Match only completed followers, including prior continuation tokens."""
    start = len(prompt)
    length = np.zeros(len(target), np.int32)
    distance = np.zeros_like(length)
    probability = np.full(len(target), np.nan)
    history = np.empty(start + len(target), dtype=np.int32)
    history[:start] = prompt
    # Before i, run[j] is the length of the common suffix preceding j and i.
    # Only the last MAX_SUFFIX prompt updates can affect the first query.
    run = np.zeros(len(history), dtype=np.uint8)
    for i in range(max(0, start - MAX_SUFFIX), len(history)):
        if i >= start:
            k = i - start
            best = run[:i].max(initial=0)
            if best >= MIN_LENGTHS[0]:
                followers = np.flatnonzero(run[:i] == best)
                length[k] = best
                distance[k] = i - followers[-1]
                probability[k] = np.mean(history[followers] == target[k])
            history[i] = target[k]
        run[1 : i + 1] = np.where(history[:i] == history[i], np.minimum(run[:i] + 1, MAX_SUFFIX), 0)
    return Matches(length, distance, probability)


def copy_bits(bits: np.ndarray, match: Matches, *, guard: int = GUARD, fixed_prior: bool = False) -> np.ndarray:
    """Normalize each specialist, then average using only preceding likelihood ratios."""
    bits = np.asarray(bits, dtype=np.float64)
    if bits.ndim != 1 or not bits.size or not np.isfinite(bits).all() or bits.min() < -1e-6 or guard < 0:
        raise ValueError("Expected finite nonnegative token losses and guard")
    if any(x.shape != bits.shape for x in (match.length, match.distance, match.probability)):
        raise ValueError("Copy evidence and token losses must be aligned")
    active = (match.distance > guard) & (match.length >= np.asarray(MIN_LENGTHS)[:, None])
    if not active.any():
        return bits.copy()
    mixed = interpolate(bits, match.probability, np.asarray(MASSES))
    specialists = np.where(active[:, None, :], mixed[None, :, :], bits)
    members = np.vstack((bits, specialists.reshape(-1, len(bits))))
    prior = np.full(len(members), (1 - BASE_PRIOR) / (len(members) - 1))
    prior[0] = BASE_PRIOR
    log_weights = np.broadcast_to(np.log2(prior)[:, None], members.shape).copy()
    if not fixed_prior:
        log_weights[:, 1:] += np.cumsum(bits[:-1] - members[:, :-1], axis=1)
    log_weights -= log_weights.max(axis=0)
    output = np.logaddexp2.reduce(log_weights, axis=0) - np.logaddexp2.reduce(log_weights - members, axis=0)
    # Preserve exact base losses on abstentions, including after a posterior change.
    return np.where(active.any(axis=0), output, bits)


@dataclass(frozen=True)
class Result:
    source: str
    n_docs: int
    base: str
    coefficient: float
    method: str
    short: Estimate
    full: Estimate
    g4: Estimate
    delta_4k: Estimate
    delta_16k: Estimate | None
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_g4: Estimate
    delta_g16: Estimate | None
    full_minus_static: Estimate
    full_minus_short_copy: Estimate
    full_minus_qwen: Estimate | None
    qwen_minus_g4: Estimate | None
    full_minus_qwen_same_method: Estimate | None
    qwen_same_method_minus_g4: Estimate | None
    delta_full_gap: Estimate | None
    delta_g4_gap: Estimate | None


def _prompt_counts(path: Path, coefficient: float | None) -> dict[Key, int]:
    counts = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            if row["stage"] != "qwen" and row.get("tokenizer_revision") not in (None, TOKENIZER_REVISION):
                raise ValueError("Unexpected tokenizer revision")
            if coefficient is not None and (
                "conditional" not in row or row.get("tokenizer_revision") != TOKENIZER_REVISION
            ):
                raise ValueError("Use conditional_bias --token-losses for a corrected pair")
            counts[row["source"], row["uid"], row["condition"]] = row["prompt_tokens"]
    return counts


def _encoded(tokenizer, text: str, count: int) -> list[int]:
    ids = encode(tokenizer, text)
    if len(ids) != count or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
        raise ValueError("Tokenization does not match scored text")
    return ids


def _score_document(ex: Example, tokenizer, base, policies, counts, caps, files):
    doc = ex.source, ex.uid
    short_key = (*doc, "4k")
    target = _encoded(tokenizer, ex.target, base[short_key].n_tokens)
    short = _encoded(tokenizer, ex.prompts["4k"], counts[short_key])
    recent = longest_followers(short, target)
    for cap in caps:
        key = *doc, cap
        if not ex.prompts[cap].endswith(ex.prompts["4k"]):
            raise ValueError(f"Short history is not a suffix of {key}")
        prompt = short if cap == "4k" else _encoded(tokenizer, ex.prompts[cap], counts[key])
        match = recent if cap == "4k" else longest_followers(prompt, target)
        static = follower_likelihoods(prompt, target, order=1, guard=GUARD)
        for name, losses in policies.items():
            bits = losses[key]
            if name == "both" and cap != "4k":
                bits = causal_bits(np.stack((losses[short_key], bits)), RULE)[1]
            variants = {
                "base": bits,
                "static": interpolate(bits, static, np.array([1 / 256]))[0],
                "short_copy": copy_bits(bits, recent, guard=0),
                "all_history": copy_bits(bits, match, guard=0),
                "fixed_prior": copy_bits(bits, match, fixed_prior=True),
                "adaptive": copy_bits(bits, match),
            }
            for method, values in variants.items():
                total = float(values.sum())
                if not math.isfinite(total) or total < 0:
                    raise ValueError(f"Invalid {method} loss for {key}")
                files[name, method][key] = replace(base[key], bits=total)


def _paired(base, sources, caps, files):
    # _samples seeds each source independently and sorts document IDs. A 4K/full
    # Qwen reference therefore shares the draws used by every additional cap.
    samples = _samples(base, list(sources), list(caps[:-1]), files)
    if set(sources) == set(NATURAL):
        samples["natural"] = {cap: np.mean([samples[s][cap] for s in NATURAL], axis=0) for cap in caps}
    return samples


def _panel_models(panel: Panel) -> tuple:
    _, scores, *qwen = panel
    # read_scores checks the rest of the file. Older measure records omit
    # tokenizer_revision and use the same pinned Marin tokenizer.
    with scores.open() as rows:
        row = json.loads(next(rows))
    if row["stage"] == "qwen" or not row["checkpoint"] or not row["size"]:
        raise ValueError("Expected primary Marin scores")
    model = (row["size"], row["checkpoint"], *attention_settings(row))
    return model, *(_identity(path, "qwen") for path in qwen)


def _score_panel(panel, tokenizer, qwen_tokenizer, sources, caps, coefficient, files, seen):
    corpus, scores, *qwen = panel
    all_rows = read_scores(scores)
    domains = sorted({r.source for r in all_rows.values()}.intersection(sources))
    if not domains or seen.intersection(domains):
        raise ValueError("Expected nonempty, disjoint selected sources across panels")
    base = {key: r for key, r in all_rows.items() if r.source in domains and r.condition in caps}
    _check_corpus(corpus, base, caps[:-1], domains, 0)
    if any((*key[:2], cap) not in base for key in base for cap in caps):
        raise ValueError("Missing a requested view")
    counts = _prompt_counts(scores, coefficient)
    policies = {"native": token_rows(scores)}
    if coefficient is not None:
        _, corrected = _token_losses(scores, all_rows, guard=0, temperature=TEMPERATURE)
        policies["both"] = corrected[BLEND_ARMS[coefficient]]
    groups = [(tokenizer, base, policies, counts, caps)]
    if qwen:
        path = qwen[0]
        reference = _select(path, ("4k",), domains)
        _check_match({key: row for key, row in base.items() if row.condition in PAIR}, reference)
        if qwen_tokenizer is None:
            files["qwen", "base"].update(reference)
        else:
            groups.append((qwen_tokenizer, reference, {"qwen": token_rows(path)}, _prompt_counts(path, None), PAIR))
    with gzip.open(corpus, "rb") as stream:
        for raw in map(json.loads, stream):
            if raw["source"] in domains:
                example = Example(**raw)
                for group in groups:
                    _score_document(example, *group, files)
    return domains


def _rows(source, count, name, coefficient, sample, qwen):
    full = sample["full"]
    gain = sample["4k"] - full
    full_gap = gain_gap = matched_full = matched_gain = None
    if qwen is not None:
        ref_full = qwen["full"]
        ref_gain = qwen["4k"] - ref_full
        full_gap = full - ref_full[:, :1]
        gain_gap = ref_gain[:, :1] - gain
        if ref_full.shape == full.shape:
            matched_full = full - ref_full
            matched_gain = ref_gain - gain
    for i, method in enumerate(METHODS):
        delta = {cap: x[:, i] - x[:, 0] for cap, x in sample.items()}
        yield Result(
            source=source,
            n_docs=count,
            base=name,
            coefficient=coefficient if name == "both" else 0.0,
            method=method,
            short=_estimate(sample["4k"][:, i]),
            full=_estimate(full[:, i]),
            g4=_estimate(gain[:, i]),
            delta_4k=_estimate(delta["4k"]),
            delta_16k=_estimate(delta["16k"]) if "16k" in delta else None,
            delta_32k=_estimate(delta["32k"]) if "32k" in delta else None,
            delta_full=_estimate(delta["full"]),
            delta_g4=_estimate(delta["4k"] - delta["full"]),
            delta_g16=_estimate(delta["16k"] - delta["full"]) if "16k" in delta else None,
            full_minus_static=_estimate(full[:, i] - full[:, METHODS.index("static")]),
            full_minus_short_copy=_estimate(full[:, i] - full[:, METHODS.index("short_copy")]),
            full_minus_qwen=_estimate(full_gap[:, i]) if full_gap is not None else None,
            qwen_minus_g4=_estimate(gain_gap[:, i]) if gain_gap is not None else None,
            full_minus_qwen_same_method=_estimate(matched_full[:, i]) if matched_full is not None else None,
            qwen_same_method_minus_g4=_estimate(matched_gain[:, i]) if matched_gain is not None else None,
            delta_full_gap=_estimate(matched_full[:, i] - matched_full[:, 0]) if matched_full is not None else None,
            delta_g4_gap=_estimate(matched_gain[:, i] - matched_gain[:, 0]) if matched_gain is not None else None,
        )


def compare(
    panels: list[Panel],
    tokenizer,
    *,
    sources: tuple[str, ...] = ("book", "code"),
    caps: tuple[str, ...] = PAIR,
    coefficient: float | None = None,
    qwen_tokenizer=None,
) -> list[Result]:
    """Compare frozen and adaptive copy rules on identical paired draws."""
    if not set(PAIR) <= set(caps) or caps != tuple(cap for cap in CAPS if cap in caps):
        raise ValueError("Use ordered 4k/full views with optional 16k and 32k")
    if not sources or set(sources) - set(NATURAL) or len(set(sources)) != len(sources):
        raise ValueError("Choose distinct natural sources")
    if coefficient is not None and coefficient not in BLEND_ARMS:
        raise ValueError("Choose a supported correction coefficient")
    if {len(p) for p in panels} not in ({2}, {3}) or (qwen_tokenizer is not None and len(panels[0]) != 3):
        raise ValueError("Supply CORPUS SCORES and optionally QWEN on every panel")
    if len({_panel_models(panel) for panel in panels}) != 1:
        raise ValueError("Inconsistent model checkpoints across panels")
    files = defaultdict(dict)
    seen = set()
    for panel in panels:
        seen.update(_score_panel(panel, tokenizer, qwen_tokenizer, sources, caps, coefficient, files, seen))
    if seen != set(sources):
        raise ValueError(f"Missing sources {sorted(set(sources) - seen)}")
    documents = Counter(src for src, _, cap in files["native", "base"] if cap == "full")
    documents["book_code"] = documents["book"] + documents["code"]
    documents["natural"] = sum(documents[s] for s in NATURAL)

    samples = {}
    for name in dict.fromkeys(name for name, _ in files):
        methods = ("base",) if name == "qwen" and qwen_tokenizer is None else METHODS
        variants = [files[name, method] for method in methods]
        samples[name] = _paired(variants[0], sources, PAIR if name == "qwen" else caps, variants)
    results = []
    for source in samples["native"]:
        qwen = samples.get("qwen", {}).get(source)
        for name, data in samples.items():
            if name != "qwen" or qwen_tokenizer is not None:
                results.extend(_rows(source, documents[source], name, coefficient, data[source], qwen))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, action="append", nargs="+", type=Path, metavar="PATH")
    parser.add_argument("--qwen-copy", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=NATURAL, default=("book", "code"))
    parser.add_argument("--caps", nargs="+", choices=CAPS, default=PAIR)
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND_ARMS))
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if len(args.panel[0]) not in (2, 3) or (args.qwen_copy and len(args.panel[0]) != 3):
        parser.error("Use --panel CORPUS SCORES [QWEN] with QWEN required for --qwen-copy")
    results = compare(
        [tuple(p) for p in args.panel],
        tokenizer_for(args.panel[0][1]),
        sources=tuple(args.sources),
        caps=tuple(args.caps),
        coefficient=args.coefficient,
        qwen_tokenizer=tokenizer_for(args.panel[0][2]) if args.qwen_copy else None,
    )
    if args.compact:
        print(
            "source n base coeff method | full | G4 | Δ4K | Δ16K | Δ32K | Δfull | ΔG4 | ΔG16 "
            "| full vs static | full vs short copy | full vs Qwen | Qwen G4 minus method G4 "
            "| full vs Qwen same rule | Qwen same rule G4 minus method G4 | Δfull gap | ΔG4 gap (paired 95% CI)"
        )
    for row in results:
        if args.compact:
            label = f"{row.source} {row.n_docs} {row.base} {row.coefficient:g} {row.method}"
            values = (
                row.full,
                row.g4,
                row.delta_4k,
                row.delta_16k,
                row.delta_32k,
                row.delta_full,
                row.delta_g4,
                row.delta_g16,
                row.full_minus_static,
                row.full_minus_short_copy,
                row.full_minus_qwen,
                row.qwen_minus_g4,
                row.full_minus_qwen_same_method,
                row.qwen_same_method_minus_g4,
                row.delta_full_gap,
                row.delta_g4_gap,
            )
            print(label, *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
