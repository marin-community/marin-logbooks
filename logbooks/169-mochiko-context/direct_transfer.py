# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast direct 4K to 65K continuation at 256, 512 and 768 updates from 128.

    uv run python -m logbooks.169-mochiko-context.direct_transfer \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d1024

Append --verify 512 to score only that held endpoint. By default d768 predicts
d1024 and d1024 predicts d1536. Use --donor d768 for the d1536 sensitivity.

The primary row is fresh, book_code, 512, blend. Pool target bytes within a
domain and average the domains equally. The blend averages inverse root and
the same-panel donor increment. On the fresh panel, dev_increment transfers
the development donor change, dev_donor_blend averages that forecast and the
fresh inverse root, and dev_blend_change transfers the entire predicted
development blend change, each anchored to the fresh recipient at 128.

Errors are forecast minus actual. The joint criterion is the maximum
absolute error on 4K, full and G4. Negative blend-minus-method differences
favor the primary blend. Document intervals condition on the training runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, Key, Score, _check_corpus, _check_match, _draws, _estimate, _select
from .dose import extrapolate
from .horizon import _chain

PILOTS = {
    "d768": "cg169-d768-65k-x16-768-direct4k-growing-f72c2318",
    "d1024": "cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf",
    "d1536": "cg169-d1536-65k-x16-768-direct4k-growing-n4cp4-0ac666d2",
}
NEAREST = {"d1024": "d768", "d1536": "d1024"}
ATTENTION = ("ctx65k", 1.48, 16384, 0.20, 1.0, 0.0, 0.0, None)
PREFIX = [8, 32, 64, 128]
TARGETS = (256, 512, 768)
CAPS = ("4k", "16k")
PRIMARY = ("4k", "full", "G4")
METRICS = (*PRIMARY, "16k", "G16")
DOMAINS = ("book", "code")
type Curve = dict[tuple[str, int], np.ndarray]


@dataclass(frozen=True)
class Panel:
    corpus: Path
    sha256: str


@dataclass(frozen=True)
class Forecast:
    recipient: str
    donor: str
    panel: str
    domain: str
    target: int
    method: str
    forecast: dict[str, float]
    actual: dict[str, float] | None
    error: dict[str, Estimate] | None
    max_absolute_error: float | None
    blend_minus_method_max_error: Estimate | None


def _metrics(files: list[dict[Key, Score]], source: str, seed: int) -> np.ndarray:
    base = files[0]
    docs = sorted(uid for src, uid, cap in base if (src, cap) == (source, "full"))
    views = {}
    for cap in CAPS:
        if any((source, uid, cap) not in base for uid in docs):
            raise ValueError(f"Incomplete {cap} view for {source}")
        rows = [base[source, uid, cap] for uid in docs]
        pairs = _draws(rows, files, RESAMPLES, seed)["micro"]
        views[cap], views["full"] = pairs[:, ::2], pairs[:, 1::2]
    short, mid, full = views["4k"], views["16k"], views["full"]
    return np.stack([short, full, short - full, mid, mid - full], axis=-1)


def _panel(
    root: Path, panel: Panel, tag: str, sources: tuple[str, ...], plan: dict[str, list[int]], seed: int
) -> dict[str, Curve]:
    series = {}
    for size, updates in plan.items():
        paths = [root / f"cg169-{tag}-{size}-65x16gd4k-u{t}-a.jsonl" for t in updates]
        run = _chain(paths, updates, {})
        if run.name != PILOTS[size] or run.attention != ATTENTION or run.location[1] != "2026.12.23":
            raise ValueError(f"Unexpected direct growing pilot or attention for {size} in {tag}")
        for t, path in zip(updates, paths, strict=True):
            series[size, t] = _select(path, CAPS, sources)

    base = next(iter(series.values()))
    if next(iter(base.values())).dataset_hash != panel.sha256:
        raise ValueError(f"Unexpected panel digest in {tag}")
    _check_corpus(panel.corpus, base, CAPS, sources, 0)
    for scores in series.values():
        _check_match(base, scores)
        if any(row.n_tokens != base[key].n_tokens for key, row in scores.items()):
            raise ValueError(f"Changed target token counts in {tag}")

    return {
        source: dict(zip(series, _metrics(list(series.values()), source, seed).swapaxes(0, 1), strict=True))
        for source in sources
    }


def _predict(curve: Curve, recipient: str, donor: str, target: int) -> dict[str, np.ndarray]:
    hold = curve[recipient, 128]
    prefix = np.stack([curve[recipient, t] for t in PREFIX], axis=-1)
    fits = extrapolate(PREFIX, target, prefix.reshape(-1, len(PREFIX)))
    root = fits["power-0.5"].reshape(hold.shape)
    increment = hold + (curve[donor, target] - curve[donor, 128])
    return {
        "hold": hold,
        "log": fits["log"].reshape(hold.shape),
        "inverse_root": root,
        "increment": increment,
        "blend": (root + increment) / 2,
    }


def _point(values: np.ndarray) -> dict[str, float]:
    return dict(zip(METRICS, values[0].tolist(), strict=True))


def _read(
    root: Path, development: Panel, books: Panel, code: Panel, plan: dict[str, list[int]]
) -> dict[str, dict[str, Curve]]:
    # _draws also keys the bootstrap by source. Separate seeds keep different
    # sets of books (or code) independent, even when the counts happen to match.
    panels = {
        "development": _panel(root, development, "p65", DOMAINS, plan, SEED),
        "fresh": {
            **_panel(root, books, "lcrossbooks65", ("book",), plan, SEED + 1),
            **_panel(root, code, "lproject65", ("code",), plan, SEED + 1),
        },
    }
    for curves in panels.values():
        curves["book_code"] = {key: (y + curves["code"][key]) / 2 for key, y in curves["book"].items()}
    return panels


def fit(
    root: Path,
    development: Panel,
    books: Panel,
    code: Panel,
    recipient: str,
    *,
    verify: tuple[int, ...] = (),
    donor: str | None = None,
) -> Iterator[Forecast]:
    """Compare same-document and independent-panel forecasts at fixed update 128."""
    donor = donor or NEAREST[recipient]
    if donor not in ("d768", NEAREST[recipient]) or not set(verify) <= set(TARGETS):
        raise ValueError("Expected a smaller donor and registered verification endpoints")
    inputs = _read(root, development, books, code, {recipient: PREFIX, donor: [128, *TARGETS]})
    held = _read(root, development, books, code, {recipient: sorted(set(verify))}) if verify else {}
    for target in TARGETS:
        for domain in (*DOMAINS, "book_code"):
            dev = _predict(inputs["development"][domain], recipient, donor, target)
            fresh = _predict(inputs["fresh"][domain], recipient, donor, target)
            fresh["dev_increment"] = fresh["hold"] + (dev["increment"] - dev["hold"])
            fresh["dev_donor_blend"] = (fresh["inverse_root"] + fresh["dev_increment"]) / 2
            fresh["dev_blend_change"] = fresh["hold"] + (dev["blend"] - dev["hold"])
            for panel, predictions in (("development", dev), ("fresh", fresh)):
                actual = held[panel][domain][recipient, target] if target in verify else None
                worst = {}
                if actual is not None:
                    worst = {
                        k: abs(prediction - actual)[:, : len(PRIMARY)].max(axis=1)
                        for k, prediction in predictions.items()
                    }
                for method, y in predictions.items():
                    error = None
                    if actual is not None:
                        error = {m: _estimate(e) for m, e in zip(METRICS, (y - actual).T, strict=True)}
                    yield Forecast(
                        recipient=recipient,
                        donor=donor,
                        panel=panel,
                        domain=domain,
                        target=target,
                        method=method,
                        forecast=_point(y),
                        actual=_point(actual) if actual is not None else None,
                        error=error,
                        max_absolute_error=float(worst[method][0]) if worst else None,
                        blend_minus_method_max_error=_estimate(worst["blend"] - worst[method]) if worst else None,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", choices=NEAREST, required=True)
    parser.add_argument("--donor", choices=("d768", "d1024"))
    parser.add_argument("--verify", type=int, nargs="+", choices=TARGETS, default=())
    args = parser.parse_args()
    for row in fit(
        args.root,
        Panel(args.development, "0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af"),
        Panel(args.books, "fd4e86c88bd785837860b9f48c93040ba5678811936416348dd6514c793f9248"),
        Panel(args.code, "e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01"),
        args.recipient,
        donor=args.donor,
        verify=tuple(args.verify),
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
