# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the native 65K effect of averaging four checkpoints, conditional on their individual scores.

    uv run python -m logbooks.169-mochiko-context.mean_transfer \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d2048 --target 5120

Add --verify to open the recipient mean. Each change subtracts the last
save at the same training cost. Local predicts the average of the four
individual losses minus the last loss. Transfer adds the donor's measured
difference between averaged weights and averaged losses. Raw transfers
the whole donor change. Zero predicts unchanged quality. At d768 only
local and zero apply.

Use native 4K/full bits, pooled by bytes within book and code and equally
weighted across the two domains. Reuse paired document draws across sizes
and saves. Errors subtract observations. Negative transfer-minus-method
differences favor transfer on the worst absolute error of 4K, full and G4.
Intervals describe document sampling conditional on the trained runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import (
    RESAMPLES,
    SEED,
    Estimate,
    _check_corpus,
    _check_match,
    _draws,
    _estimate,
    _select,
    attention_settings,
)
from .corpus import TOKENIZER_REVISION
from .direct_transfer import ATTENTION, DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .history_ensemble import _losses
from .horizon import _handoff
from .interpolate import Endpoint
from .long_transfer import DEVELOPMENT_HASH, EXTENSIONS, _path
from .normalized_transfer import RUNS, _point
from .odds_transfer import _estimates
from .policy_comparison import _checkpoint, _identity
from .temporal_mean import TemporalMean
from .train import PUBLISHED_PREFIX

type Trial = tuple[str, int]
WINDOWS = {
    ("d768", 256): (32, 64, 128, 256),
    ("d1024", 768): (256, 384, 512, 768),
    ("d1536", 2048): (1280, 1536, 1792, 2048),
    ("d1536", 2560): (1792, 2048, 2304, 2560),
    ("d2048", 5120): (4352, 4608, 4864, 5120),
    ("d2048", 6144): (5376, 5632, 5888, 6144),
}
DONORS = {
    ("d1024", 768): ("d768", 256),
    ("d1536", 2048): ("d1024", 768),
    ("d1536", 2560): ("d1024", 768),
    ("d2048", 5120): ("d1536", 2048),
    ("d2048", 6144): ("d1536", 2560),
}


@dataclass(frozen=True)
class Result:
    panel: str
    domain: str
    recipient: str
    target: int
    updates: tuple[int, ...]
    donor: Trial | None
    forecast: dict[str, dict[str, float]]
    actual: dict[str, Estimate] | None
    error: dict[str, dict[str, Estimate]]
    max_absolute_error: dict[str, Estimate]
    transfer_minus_method_max_error: dict[str, Estimate]


def _mean_id(path: Path, checkpoints: list[str]) -> str:
    """Verify ordered sources, weights, precision and all row digests without opening a checkpoint."""
    with path.open() as rows:
        first = json.loads(next(rows))
    sources = tuple(Endpoint(**source) for source in first.get("temporal_sources", ()))
    if [s.path for s in sources] != checkpoints or any(not s.metadata_digest or not s.weights for s in sources):
        raise ValueError(f"Unexpected four-save window in {path}")
    expected = TemporalMean(sources).metadata()["checkpoint"]
    # Native mean scores may omit the revision. Count-policy scores carry it.
    with path.open() as rows:
        for row in map(json.loads, rows):
            if _checkpoint(row) != expected or row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                raise ValueError(f"Unexpected mean identity in {path}")
    return expected


def _read(
    root: Path,
    panel: Panel,
    tag: str,
    sources: tuple[str, ...],
    plan: dict[Trial, bool],
    mean_ids: dict[Trial, str],
) -> dict[str, dict[Trial, np.ndarray]]:
    files = {}
    for trial, include_mean in plan.items():
        size, target = trial
        pilot = (EXTENSIONS if size in ("d1536", "d2048") else RUNS)[size]
        prefix = f"{PUBLISHED_PREFIX}/grug/{pilot}/2026.12.23/checkpoints/step-"
        origin = _handoff(size, "ctx16k")
        paths = [_path(root, tag, size, t) for t in WINDOWS[trial]]
        checkpoints = [prefix + str(origin + t) for t in WINDOWS[trial]]
        if include_mean:
            stem = tag if tag == "p65" else "l" + tag
            mean = root / f"cg169-{stem}-{size}-65x16gd4kmean-u{target}-a.jsonl"
            identity = _mean_id(mean, checkpoints)
            if mean_ids.setdefault(trial, identity) != identity:
                raise ValueError(f"Changed temporal mean across panels for {trial}")
            paths.append(mean)
            checkpoints.append(identity)

        files[trial] = []
        for path, checkpoint in zip(paths, checkpoints, strict=True):
            with path.open() as stream:
                row = json.loads(next(stream))
            if row["checkpoint"] != checkpoint or row["size"] != size or attention_settings(row) != ATTENTION:
                raise ValueError(f"Unexpected direct checkpoint or attention in {path}")
            scores = _select(path, ("4k",), sources)
            if path.name.endswith("-tok.jsonl"):
                _identity(path)
                _losses(path, scores)
            files[trial].append(scores)

    base = next(iter(files.values()))[0]
    if next(iter(base.values())).dataset_hash != panel.sha256:
        raise ValueError(f"Unexpected panel digest in {tag}")
    _check_corpus(panel.corpus, base, ("4k",), sources, 0)
    for group in files.values():
        for scores in group:
            _check_match(base, scores)
            if any(row.n_tokens != base[key].n_tokens for key, row in scores.items()):
                raise ValueError(f"Changed target token counts in {tag}")
    curves = {}
    for source in sources:
        rows = [r for (s, _, cap), r in sorted(base.items()) if s == source and cap == "4k"]
        curves[source] = {}
        for trial, group in files.items():
            # Keep the same draw matrix and product shape before and after revealing a mean.
            values = []
            for scores in group:
                short, full = _draws(rows, [scores], RESAMPLES, SEED + (tag != "p65"))["micro"].T
                values.append(np.stack((short, full, short - full), axis=-1))
            curves[source][trial] = np.stack(values, axis=0)
    return curves


def _report(panel: str, domain: str, trial: Trial, curve: dict[Trial, np.ndarray]) -> Result:
    singles = curve[trial][:4]
    local = singles.mean(axis=0) - singles[-1]
    forecast = {"zero": np.zeros_like(local), "local": local}
    donor = DONORS.get(trial)
    if donor is not None:
        original, mean = curve[donor][:4], curve[donor][4]
        forecast["raw"] = mean - original[-1]
        forecast["transfer"] = local + (mean - original.mean(axis=0))

    actual = curve[trial][4] - singles[-1] if len(curve[trial]) == 5 else None
    errors = {k: y - actual for k, y in forecast.items()} if actual is not None else {}
    worst = {k: abs(y).max(axis=1) for k, y in errors.items()}
    return Result(
        panel,
        domain,
        *trial,
        WINDOWS[trial],
        donor,
        {k: _point(y) for k, y in forecast.items()},
        _estimates(actual) if actual is not None else None,
        {k: _estimates(y) for k, y in errors.items()},
        {k: _estimate(y) for k, y in worst.items()},
        {k: _estimate(worst["transfer"] - y) for k, y in worst.items() if donor and k != "transfer"},
    )


def fit(
    root: Path, development: Panel, books: Panel, code: Panel, recipient: str, target: int, *, verify: bool = False
) -> Iterator[Result]:
    """Use four single scores per width and reveal the recipient's weight mean only on verification."""
    trial = recipient, target
    if trial not in WINDOWS:
        raise ValueError(f"Expected a registered recipient and endpoint from {list(WINDOWS)}")
    plan = {trial: verify}
    if trial in DONORS:
        plan[DONORS[trial]] = True
    mean_ids = {}
    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan, mean_ids),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan, mean_ids),
            **_read(root, code, "project65", ("code",), plan, mean_ids),
        },
    }
    for panel, curves in panels.items():
        curves["book_code"] = {k: (curves["book"][k] + curves["code"][k]) / 2 for k in plan}
        for domain, curve in curves.items():
            yield _report(panel, domain, trial, curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", required=True, choices=RUNS)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    results = fit(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        args.target,
        verify=args.verify,
    )
    for result in results:
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
