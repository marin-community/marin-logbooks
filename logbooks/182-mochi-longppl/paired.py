# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare fixed Qwen3.5-35B-A3B and Mochi selectors on exact UTF-8 token spans.

    ... --condition 64k --panel book BOOK.gz QBOOK MBOOK --panel code CODE.gz QCODE MCODE \
        --candidate parent PBOOK PCODE --candidate terminal TBOOK TCODE

All files in a panel must have the same raw prompts and targets. Keep one-token
matches between selectors. Select by recent minus full > 2 and full < 2 nats.
Scores of the two selectors are descriptive because they also define the groups.
Candidate deltas subtract the first candidate on paired documents. Each BPB
contribution uses ALL continuation bytes, even for unaligned or empty subsets.

Pool tokens within source, then average source means equally before exponentiating.
Intervals are paired document bootstraps conditional on checkpoints and on seeing
the relevant subset in every source. Missing estimates are null.
"""

import argparse
import gzip
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

ref = import_module("logbooks.169-mochiko-context.reference_tokens")
analysis = import_module("logbooks.169-mochiko-context.analysis")
overlapping_uid = import_module("logbooks.169-mochiko-context.pool_audit").overlapping_uid
SELECTORS = ("qwen", "mochi")
CELLS = ("neither", "qwen_only", "mochi_only", "both")
GROUPS = (*CELLS, "qwen_selected", "mochi_selected", "union", "aligned")
LN2 = math.log(2)


@dataclass(frozen=True)
class Panel:
    source: str
    corpus: Path
    qwen: Path
    mochi: Path


@dataclass(frozen=True)
class Totals:
    counts: dict[str, int]
    # [group, model, recent/full] and [model, recent/full], in bits.
    grouped: np.ndarray
    all_bits: np.ndarray


def partition(ends: list[np.ndarray], losses: list[np.ndarray]) -> Totals:
    """Aggregate one target, keeping group definitions fixed across candidates."""
    if len(ends) != len(losses) or len(ends) < 2:
        raise ValueError("Need selector boundaries and losses for Qwen and Mochi")
    for e, b in zip(ends, losses, strict=True):
        if b.shape != (len(e), 2) or not len(e) or e[-1] != ends[0][-1]:
            raise ValueError("Token losses do not cover the same target")
    spans = [{(a, b): i for i, (a, b) in enumerate(zip(np.r_[0, e[:-1]], e, strict=True))} for e in ends[:2]]
    aligned = sorted(spans[0].keys() & spans[1].keys())
    indices = [np.array([index[s] for s in aligned], dtype=int) for index in spans]
    widths = np.array([b - a for a, b in aligned], dtype=int)
    for e in ends[2:]:
        # Adding a candidate must never change the selector intersection.
        if np.array_equal(e, ends[1]):
            indices.append(indices[1])
        elif np.array_equal(e, ends[0]):
            indices.append(indices[0])
        else:
            raise ValueError("Candidate token boundaries differ from both selector tokenizations")
    values = np.stack([b[idx] for idx, b in zip(indices, losses, strict=True)], axis=1)
    counts = dict(documents=1, target_bytes=int(ends[0][-1]))
    picks = []
    for name, b, idx in zip(SELECTORS, losses[:2], indices[:2], strict=True):
        recent, full = b.T
        mask = (full * LN2 < ref.MAX_FULL_NATS) & ((recent - full) * LN2 > ref.MIN_GAIN_NATS)
        counts[f"{name}_tokens"] = len(mask)
        counts[f"{name}_picks"] = int(mask.sum())
        counts[f"{name}_unmatched_picks"] = int(mask.sum() - mask[idx].sum())
        picks.append(mask[idx])
    q, m = picks
    masks = (~q & ~m, q & ~m, ~q & m, q & m, q, m, q | m, np.ones(len(q), dtype=bool))
    for name, mask in zip(GROUPS, masks, strict=True):
        counts[f"{name}_tokens"] = int(mask.sum())
        counts[f"{name}_bytes"] = int(widths[mask].sum())
        counts[f"{name}_documents"] = int(mask.any())

    # Why did the other selector miss each one-sided pick?
    for i, name in enumerate(("qwen_only", "mochi_only")):
        recent, full = values[:, 1 - i].T
        hard = full * LN2 >= ref.MAX_FULL_NATS
        low = (recent - full) * LN2 <= ref.MIN_GAIN_NATS
        for reason, rejected in (("full", hard & ~low), ("gain", low & ~hard), ("both", hard & low)):
            counts[f"{name}_rejected_{reason}"] = int((masks[i + 1] & rejected).sum())
    return Totals(counts, np.stack([values[s].sum(0) for s in masks]), np.stack([b.sum(0) for b in losses]))


@dataclass(frozen=True)
class Draws:
    counts: dict[str, int]
    overlap: dict[str, np.ndarray]
    nats: np.ndarray
    contributions: np.ndarray


def paired_draws(source: str, docs: list[Totals]) -> Draws:
    """Resample whole documents jointly across models, conditions and groups."""
    n = len(docs)
    rng = np.random.default_rng([analysis.SEED, analysis.NATURAL.index(source)])
    weights = np.ones((analysis.RESAMPLES + 1, n))
    weights[1:] = rng.multinomial(n, np.full(n, 1 / n), size=analysis.RESAMPLES)
    counts = {k: weights @ np.array([doc.counts[k] for doc in docs]) for k in docs[0].counts}
    grouped = np.einsum("rd,dgmt->rgmt", weights, np.stack([d.grouped for d in docs]))
    total = np.einsum("rd,dmt->rmt", weights, np.stack([d.all_bits for d in docs]))
    tokens = np.stack([counts[f"{g}_tokens"] for g in GROUPS], axis=1)
    nats = ref._ratio(grouped * LN2, tokens[:, :, None, None])
    rest = total - grouped[:, GROUPS.index("aligned")]
    contributions = np.concatenate([grouped, rest[:, None], total[:, None]], axis=1)
    contributions /= counts["target_bytes"][:, None, None, None]
    overlap = {
        "aligned_byte_share": counts["aligned_bytes"] / counts["target_bytes"],
        "jaccard": ref._ratio(counts["both_tokens"], counts["union_tokens"]),
    }
    for s in SELECTORS:
        selected = counts[f"{s}_selected_tokens"]
        overlap[f"{s}_retained_share"] = ref._ratio(selected, counts[f"{s}_picks"])
        overlap[f"{s}_also_selected_share"] = ref._ratio(counts["both_tokens"], selected)
    return Draws({k: int(v[0]) for k, v in counts.items()}, overlap, nats, contributions)


def equal_domains(draws: list[Draws]) -> Draws:
    """Keep each domain's weight fixed, including on sparse bootstrap draws."""
    return Draws(
        {k: sum(d.counts[k] for d in draws) for k in draws[0].counts},
        {k: np.mean([d.overlap[k] for d in draws], axis=0) for k in draws[0].overlap},
        np.mean([d.nats for d in draws], axis=0),
        np.mean([d.contributions for d in draws], axis=0),
    )


def _estimate(x: np.ndarray) -> dict | None:
    valid = np.isfinite(x)
    if not valid[0] or not valid[1:].any():
        return None
    return dict(**asdict(analysis._estimate(x[valid])), valid_draws=int(valid[1:].sum()))


def _metrics(pair: np.ndarray) -> dict:
    recent, full = pair.T
    return {
        "recent_nats": _estimate(recent),
        "full_nats": _estimate(full),
        "gain_nats": _estimate(recent - full),
    }


def summarize(draws: Draws, models: list[str]) -> dict:
    """Summarize levels, candidate changes and changes on one-sided selections."""
    groups = {}
    for i, name in enumerate((*GROUPS, "unaligned", "all")):
        levels = {}
        deltas = {}
        for j, model in enumerate(models):
            recent, full = draws.contributions[:, i, j].T
            levels[model] = {"gain_contrib_bpb": _estimate(recent - full), "full_contrib_bpb": _estimate(full)}
            if name in GROUPS:
                values = draws.nats[:, i, j]
                levels[model].update(_metrics(values), longppl=_estimate(np.exp(values[:, 1])))
            if j > len(SELECTORS):
                base_recent, base_full = draws.contributions[:, i, len(SELECTORS)].T
                deltas[model] = {
                    "gain_contrib_bpb": _estimate(recent - full - (base_recent - base_full)),
                    "full_contrib_bpb": _estimate(full - base_full),
                }
                if name in GROUPS:
                    deltas[model].update(_metrics(draws.nats[:, i, j] - draws.nats[:, i, len(SELECTORS)]))
        recent_gap, full_gap = (draws.contributions[:, i, 0] - draws.contributions[:, i, 1]).T
        gap = {
            "recent_contrib_bpb": _estimate(recent_gap),
            "full_contrib_bpb": _estimate(full_gap),
            "gain_contrib_bpb": _estimate(recent_gap - full_gap),
        }
        if name in GROUPS:
            gap.update(_metrics(draws.nats[:, i, 0] - draws.nats[:, i, 1]))
        groups[name] = {"levels": levels, "minus_reference": deltas, "qwen_minus_mochi": gap}
    diff = draws.nats[:, GROUPS.index("qwen_only")] - draws.nats[:, GROUPS.index("mochi_only")]
    contrasts = {models[j]: _metrics(diff[:, j] - diff[:, 2]) for j in range(3, len(models))}
    return {
        "counts": draws.counts,
        "overlap": {k: _estimate(v) for k, v in draws.overlap.items()},
        "groups": groups,
        "qwen_only_minus_mochi_only_change": contrasts,
    }


def _identity(path: Path) -> tuple:
    with path.open() as stream:
        row = json.loads(next(stream))
    return row["stage"], row["size"], row["checkpoint"], analysis.attention_settings(row)


def _read(
    panel: Panel, paths: list[Path], condition: str, tokenizers: list, *, exclude_overlap: str | None = None
) -> tuple[Draws, str]:
    source = panel.source
    base = analysis._select(paths[0], [condition], [source])
    analysis._check_corpus(panel.corpus, base, [condition], [source], 0)
    for path in paths[1:]:
        analysis._check_match(base, analysis._select(path, [condition], [source]))
    rows = [ref.token_rows(p) for p in paths]
    documents = {}
    with gzip.open(panel.corpus, "rb") as stream:
        for row in map(json.loads, stream):
            if row["source"] != source:
                continue
            uid, prompts = row["uid"], row["prompts"]
            if prompts["full"] == prompts[condition] or not prompts["full"].endswith(prompts[condition]):
                raise ValueError(f"Expected a shortened suffix for {source}/{uid}")
            boundaries = {i: ref.token_ends(tok, row["target"]) for i, tok in enumerate(tokenizers) if tok is not None}
            ends = [boundaries[i] if tok is not None else boundaries[1] for i, tok in enumerate(tokenizers)]
            losses = [np.column_stack([scores[source, uid, c] for c in (condition, "full")]) for scores in rows]
            documents[uid] = partition(ends, losses)
    if exclude_overlap:
        del documents[overlapping_uid(next(iter(base.values())).dataset_hash, documents, exclude_overlap)]
    return paired_draws(source, [documents[k] for k in sorted(documents)]), next(iter(base.values())).dataset_hash


def compare(
    panels: list[Panel], candidates: dict[str, list[Path]], condition: str, *, tokenizers: tuple | None = None
) -> dict:
    """Check panel identity and compute selection and likelihood across all inputs."""
    sources = {p.source for p in panels}
    if not panels or len(sources) != len(panels) or not sources <= set(analysis.NATURAL):
        raise ValueError("Expected one panel per natural domain")
    if set(candidates) & set(SELECTORS) or any(len(files) != len(panels) for files in candidates.values()):
        raise ValueError("Give each candidate a distinct name and one file per panel")
    names = [*SELECTORS, *candidates]
    paths = [[p.qwen, p.mochi, *(files[i] for files in candidates.values())] for i, p in enumerate(panels)]
    identities = [_identity(p) for p in paths[0]]
    if identities[0][:2] != ("qwen", "35B-A3B") or identities[1][:2] != ("ctx262k", "d6144"):
        raise ValueError("Expected Qwen3.5-35B-A3B and full Mochi 262K as selectors")
    if len(set(i[2] for i in identities)) < len(names):
        raise ValueError("Selectors and candidate checkpoints must be distinct")
    if any([_identity(p) for p in row] != identities for row in paths[1:]):
        raise ValueError("Checkpoint, size or attention changes across domains")
    # Every native checkpoint uses the same pinned Marin tokenizer.
    if tokenizers is None:
        tokenizers = tuple(
            ref.tokenizer_for(path) if i == 1 or identities[i][0] == "qwen" else None for i, path in enumerate(paths[0])
        )
    if len(tokenizers) != len(names) or any(tokenizers[i] is None for i in (0, 1)):
        raise ValueError("Supply both selectors and one tokenizer per candidate")
    samples, datasets, files = {}, {}, {}
    for panel, row in zip(panels, paths, strict=True):
        samples[panel.source], datasets[panel.source] = _read(panel, row, condition, list(tokenizers))
        files[panel.source] = {
            name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in zip(names, row, strict=True)
        }
    if len(panels) > 1:
        samples["equal_domain"] = equal_domains(list(samples.values()))
    return {
        "condition": condition,
        "full_below_nats": ref.MAX_FULL_NATS,
        "gain_above_nats": ref.MIN_GAIN_NATS,
        "reference": next(iter(candidates), None),
        "models": dict(zip(names, identities, strict=True)),
        "datasets": datasets,
        "score_sha256": files,
        "resamples": analysis.RESAMPLES,
        "outcomes": {key: summarize(draws, names) for key, draws in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("4k", "16k", "32k", "64k", "128k"), required=True)
    parser.add_argument(
        "--panel", action="append", nargs=4, metavar=("SOURCE", "CORPUS", "QWEN", "MOCHI"), required=True
    )
    parser.add_argument("--candidate", action="append", nargs="+", metavar="NAME_OR_PANEL_FILE", default=[])
    args = parser.parse_args()
    panels = [Panel(source, Path(corpus), Path(qwen), Path(mochi)) for source, corpus, qwen, mochi in args.panel]
    candidates = {key: list(map(Path, files)) for key, *files in args.candidate}
    if len(candidates) != len(args.candidate):
        parser.error("Candidate names must be unique")
    print(json.dumps(compare(panels, candidates, args.condition), allow_nan=False))


if __name__ == "__main__":
    main()
