# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Predict recipe effects at common extension progress on the two frozen selector panels.

Without --verify this only opens the first three widths and the D2048 ordinary
checkpoint. Use --verify raw for the prospective test, --verify mean for the
secondary test using the four-save mean at D2048 only. Effects subtract ordinary.
"""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from .forecast import PROJECT_OVERLAP
from .paired import GROUPS, Draws, Panel, _estimate, _identity, _read, equal_domains, ref

progress = import_module("logbooks.169-mochiko-context.progress_transfer")
ARMS = progress.ARMS
DONORS = ("d768", "d1024", "d1536")
TARGET = "d2048"
PRIMARY = "union"


def score_file(root: Path, source: str, size: str, arm: str, kind: str) -> Path:
    """Check the exact recipe, parent step and window before opening a score table."""
    run = progress.DIRECT_PILOTS[size] if (size, arm) == (TARGET, "ordinary") else progress.PILOTS[size, arm]
    steps = [progress.DIRECT_65K[size][1] + step for step in progress.WINDOWS[size]]
    checkpoints = [progress._checkpoint(f"grug/{run}", step) for step in steps]
    label = "r" if kind == "mean" else "raw"
    path = root / f"lp182-{label}-{size}-{arm}-{source[0]}.jsonl"
    identity = progress._mean_id(path, checkpoints) if kind == "mean" else checkpoints[-1]
    settings = ("ctx262k", 1.48, 16384, 0.2, 1, 0, 0, None)
    if _identity(path) != ("ctx262k", size, identity, settings):
        raise ValueError(f"Unexpected training recipe or evaluation settings in {path}")
    return path


def measures(draws: Draws) -> dict[str, np.ndarray]:
    """Reduce [draw, group, model, context] to matrices, excluding selector columns."""
    result = {name: draws.nats[:, i, 2:, 1] for i, name in enumerate(GROUPS)}
    recent = draws.contributions[:, -1, 2:, 0]
    full = draws.contributions[:, -1, 2:, 1]
    result.update(full_bpb=full, local_bpb=recent, gain_bpb=recent - full)
    recent_union = draws.nats[:, GROUPS.index(PRIMARY), 2:, 0]
    result["union_gain"] = recent_union - result[PRIMARY]
    return result


def effects(values: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Difference within width before transferring effects. The recipient can be ordinary alone."""
    rows, n = values.shape
    count = len(ARMS)
    donors = values[:, : len(DONORS) * count].reshape(rows, len(DONORS), count)
    recipient = values[:, len(DONORS) * count :]
    if recipient.shape[1] not in (1, count):
        raise ValueError(f"Invalid recipient grid of {n} total scores")
    deltas = donors - donors[:, :, :1]
    by_size = dict(zip(DONORS, deltas.transpose(1, 0, 2), strict=True))
    by_size["prediction"] = deltas.mean(axis=1)
    if recipient.shape[1] == count:
        by_size["actual"] = recipient - recipient[:, :1]
    return by_size, recipient


def winners(cost: np.ndarray) -> dict:
    """Point choice and its stability when resampling whole documents."""
    valid = np.isfinite(cost).all(axis=1)
    if not valid[0] or valid.sum() < 2:
        return {}
    best = cost[valid].argmin(axis=1)
    return {
        "choice": ARMS[best[0]],
        "valid": len(best) - 1,
        "shares": dict(zip(ARMS, (np.bincount(best[1:], minlength=len(ARMS)) / (len(best) - 1)).tolist(), strict=True)),
    }


def compare(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """Report regret for the frozen point choice and magnitude errors against zero."""
    result = winners(forecast)
    if not result:
        return {}
    pick = ARMS.index(result["choice"])
    result["vs_ordinary"] = _estimate(actual[:, pick])
    result["regret"] = _estimate(actual[:, pick] - actual.min(axis=1))
    result["vs_each"] = {arm: _estimate(actual[:, pick] - actual[:, i]) for i, arm in enumerate(ARMS)}
    return result


def evaluate(draws: Draws) -> dict:
    """Evaluate paired changes, retaining each domain, comparator and selector separately."""
    tables = {name: effects(x) for name, x in measures(draws).items()}
    union, _ = tables[PRIMARY]
    policies = {
        "primary": union["prediction"],
        "nearest": union[DONORS[-1]],
        "ordinary": np.zeros_like(union["prediction"]),
        "full_bpb": tables["full_bpb"][0]["prediction"],
        "gain_bpb": -tables["gain_bpb"][0]["prediction"],
    }
    results = {"counts": draws.counts, "choices": {name: winners(x) for name, x in policies.items()}}
    if "actual" in union:
        results["decisions"] = {name: compare(union["actual"], x) for name, x in policies.items()}
        results["observed_best"] = winners(union["actual"])
    results["metrics"] = {}
    for name, (values, target) in tables.items():
        by_arm = {}
        for i, arm in enumerate(ARMS):
            predicted = values["prediction"][:, i]
            data = {k: _estimate(a[:, i]) for k, a in values.items()}
            data["forecast_level"] = _estimate(target[:, 0] + predicted)
            if "actual" in values:
                data["level"] = _estimate(target[:, i])
                data["error"] = _estimate(predicted - values["actual"][:, i])
            by_arm[arm] = data
        results["metrics"][name] = by_arm
    if "actual" in union:
        actual = union["actual"][:, 1:]
        result = {}
        for method in ("primary", "nearest", "ordinary"):
            prediction = policies[method][:, 1:]
            result[method] = {
                "mae": _estimate(np.abs(prediction - actual).mean(axis=1)),
                "correct_signs": int((prediction[0] * actual[0] > 0).sum()),
            }
        results["errors"] = result
    return results


def run(args: argparse.Namespace) -> dict:
    paths = {}
    panels = []
    hashes = {}
    identity = None
    for source, stem, corpus in (("book", "crossbooks", args.books), ("code", "project", args.code)):
        q = args.archive / f"cg169-{stem}262-q35-tok.jsonl"
        m = args.selectors / f"lp182-mochi-1-{source[0]}.jsonl"
        panels.append(Panel(source, corpus, q, m))
        files = [q, m, *(score_file(args.scores, source, size, arm, "raw") for size in DONORS for arm in ARMS)]
        for arm in ARMS if args.verify else ("ordinary",):
            files.append(score_file(args.scores, source, TARGET, arm, args.verify or "raw"))
        ids = [_identity(p) for p in files]
        if ids[0][:2] != ("qwen", "35B-A3B") or ids[1][:2] != ("ctx262k", "d6144"):
            raise ValueError("Unexpected selector")
        if identity is not None and identity != ids:
            raise ValueError("Checkpoints differ by source")
        identity = ids
        paths[source] = files
        hashes.update({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    tokenizers = [ref.tokenizer_for(p) for p in paths["book"][:2]] + [None] * (len(paths["book"]) - 2)
    samples = {}
    datasets = {}
    for panel in panels:
        skip = PROJECT_OVERLAP if args.exclude_overlap and panel.source == "code" else None
        samples[panel.source], datasets[panel.source] = _read(
            panel, paths[panel.source], args.condition, tokenizers, exclude_overlap=skip
        )
    samples["equal_domain"] = equal_domains(list(samples.values()))
    return {
        "condition": args.condition,
        "recipient": args.verify,
        "exclude_overlap": args.exclude_overlap,
        "hashes": hashes,
        "datasets": datasets,
        "results": {s: evaluate(x) for s, x in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "selectors", "scores", "books", "code"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--condition", choices=("4k", "64k"), required=True)
    parser.add_argument("--verify", choices=("raw", "mean"))
    parser.add_argument("--exclude-overlap", action="store_true")
    print(json.dumps(run(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
