# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Transfer changes on fixed token groups. Run without --verify to withhold the last save."""

import argparse
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np

from .paired import GROUPS, Panel, _estimate, _identity, _read, equal_domains, ref, summarize

_interpolate = import_module("logbooks.169-mochiko-context.matched_exposure")._interpolate
PROJECT_OVERLAP = import_module("logbooks.169-mochiko-context.density_effect").PROJECT_OVERLAP
DONORS = {768: (0, 16, 32, 64, 95), 1024: (0, 16, 32, 64, 128, 254), 1536: (0, 32, 64, 128, 256, 512, 754)}
PILOT = (0, 64, 128, 256, 512, 1024)
TARGET = 1833


def predictions(donors: list[dict[int, np.ndarray]], pilot: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Use change at equal fractions of the donor budgets, paired within draw."""
    result = {}
    for origin in (0, 512, 1024):
        changes = []
        for donor in donors:
            end = max(donor)
            start = donor[0]
            if origin:
                clock = {k: float(k) for k in sorted(donor) if k}
                start = _interpolate(clock, origin * end / TARGET, np.stack([donor[t] for t in clock], axis=1))
            changes.append(donor[end] - start)
        result[f"hold_{origin}"] = pilot[origin]
        result[f"transfer_{origin}"] = pilot[origin] + np.mean(changes, axis=0)
    center = np.mean([pilot[k] for k in (256, 512, 1024)], axis=0)
    result["log_line"] = center + (pilot[1024] - pilot[256]) * np.log2(TARGET / 512) / 2
    return result


def evaluate(series: dict[str, np.ndarray], observed: np.ndarray | None) -> dict:
    """Report level, signed and absolute prediction errors per token subset."""
    result = {}
    for i, group in enumerate(GROUPS):
        record = {}
        if observed is not None:
            record["actual"] = _estimate(observed[:, i])
        for method, draws in series.items():
            item = {"forecast": _estimate(draws[:, i])}
            if observed is not None:
                error = draws[:, i] - observed[:, i]
                item.update(error=_estimate(error), absolute=_estimate(abs(error)))
                if method.startswith("transfer"):
                    hold = series[method.replace("transfer", "hold")][:, i]
                    item["absolute_minus_hold"] = _estimate(abs(error) - abs(hold - observed[:, i]))
            record[method] = item
        result[group] = record
    return result


def run(args: argparse.Namespace) -> dict:
    panels = []
    paths = []
    steps = {**DONORS, 2048: PILOT + ((TARGET,) if args.verify else ())}
    positions = [(width, t) for width, row in steps.items() for t in row]
    for source, stem, corpus in (("book", "crossbooks", args.books), ("code", "project", args.code)):
        letter = source[0]
        prefix = f"cg169-{stem}262-"
        qwen = args.archive / (prefix + "q35-tok.jsonl")
        mochi = args.scores / f"lp182-mochi-{args.attempt}-{letter}.jsonl"
        panels.append(Panel(source, corpus, qwen, mochi))
        row = [qwen, mochi]
        for width, t in positions:
            if width == 2048:
                suffix = f"262x16dirmean-u{t}" if t else "65dir"
                row.append(args.archive / (prefix + f"d2048-{suffix}-a.jsonl"))
            else:
                row.append(args.scores / f"lp182-d{width}-u{t}-{letter}.jsonl")
        paths.append(row)
    identities = [_identity(p) for p in paths[0]]
    if identities != [_identity(p) for p in paths[1]] or len({x[2] for x in identities}) != len(identities):
        raise ValueError("Missing, duplicated or inconsistent model checkpoints")
    if [x[1] for x in identities] != ["35B-A3B", "d6144", *(f"d{width}" for width, _ in positions)]:
        raise ValueError("Unexpected checkpoint sizes")
    tokenizers = [ref.tokenizer_for(p) for p in paths[0][:2]] + [None] * len(positions)
    names = ["qwen", "mochi", *(f"d{w}u{t}" for w, t in positions)]
    samples = {}
    for panel, files in zip(panels, paths, strict=True):
        skip = PROJECT_OVERLAP if panel.source == "code" and args.exclude_overlap else None
        samples[panel.source], _ = _read(panel, files, args.condition, tokenizers, exclude_overlap=skip)
    samples["equal_domain"] = equal_domains(list(samples.values()))
    report = {}
    for domain, draws in samples.items():
        full = draws.nats[:, :, :, 1]
        gain = draws.nats[:, :, :, 0] - full
        forecasts = {}
        for label, values in (("full", full), ("gain", gain)):
            curves = {w: {t: values[:, :, names.index(f"d{w}u{t}")] for t in row} for w, row in steps.items()}
            observed = curves[2048].pop(TARGET, None)
            forecasts[label] = evaluate(predictions([curves[w] for w in DONORS], curves[2048]), observed)
        changes = {}
        for width, row in steps.items():
            idx = [0, 1, *(names.index(f"d{width}u{t}") for t in row)]
            subset = replace(draws, nats=draws.nats[:, :, idx], contributions=draws.contributions[:, :, idx])
            changes[width] = summarize(subset, [names[i] for i in idx])
        report[domain] = dict(forecasts=forecasts, ladder=changes)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("books", "code", "archive", "scores"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--condition", choices=("4k", "64k"), required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--exclude-overlap", action="store_true")
    print(json.dumps(run(parser.parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
