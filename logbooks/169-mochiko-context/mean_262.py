# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of a four-checkpoint weight mean on the original 24 long books.

    uv run python -m logbooks.169-mochiko-context.mean_262 \
        --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz \
        --recipient d1024 --target 64

Use --recipient d2048 for the direct continuation or --recipient staged for
the older branch. At targets 256, 512 and 1024, transfer holds that branch's
observed mean-minus-raw change at update 128. Only --verify reads any later
scores. Zero predicts no effect.

For the other windows, including 1833, the forecast uses all four raw scores.
Only --verify reads the target mean. Local predicts the average loss of the
four saves minus the last loss. Transfer adds the donor's weight-mean loss
minus its average raw loss. Raw transfers the entire donor change. Each change
subtracts the last raw save at that endpoint. Errors subtract observations.
Intervals resample paired books conditional on these training runs.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .analysis import _estimate, attention_settings
from .corpus import TOKENIZER_REVISION
from .direct_262 import LONG_TARGETS, METRICS, _path, _summary
from .direct_transfer import Panel
from .long_books import ORIGINAL_PANEL
from .matched_exposure import INHERITED, _samples
from .mean_transfer import Result, Trial, _mean_id

EARLY = (8, 16, 32, 64)
MIDDLE = (16, 32, 64, 128)
ROLLING = {
    (branch, target): tuple(target // divisor for divisor in (8, 4, 2, 1))
    for branch in ("d2048", "staged")
    for target in LONG_TARGETS[:-1]
}
WINDOWS = {
    **ROLLING,
    ("d768", 64): EARLY,
    ("d1024", 64): EARLY,
    ("d1024", 254): (32, 64, 128, 254),
    ("d1536", 64): EARLY,
    ("d1536", 128): MIDDLE,
    ("d1536", 754): (128, 256, 512, 754),
    ("d2048", 64): EARLY,
    ("d2048", 128): MIDDLE,
    ("d2048", 1833): LONG_TARGETS,
    ("staged", 128): MIDDLE,
    ("staged", 1833): LONG_TARGETS,
}
DONORS = {
    **{trial: (trial[0], 128) for trial in ROLLING},
    ("d1024", 64): ("d768", 64),
    ("d1024", 254): ("d768", 64),
    ("d1536", 64): ("d1024", 64),
    ("d1536", 128): ("d1024", 64),
    ("d1536", 754): ("d1024", 254),
    ("d2048", 64): ("d1536", 64),
    ("d2048", 128): ("d1536", 128),
    ("d2048", 1833): ("d1536", 754),
    ("staged", 128): ("d1536", 128),
    ("staged", 1833): ("d1536", 754),
}


def _singles(root: Path, trial: Trial) -> list[Path]:
    return [_path(root, trial[0], step) for step in WINDOWS[trial]]


def _mean_path(singles: list[Path]) -> Path:
    """Bind the averaged weights to the four validated physical saves, including restarts."""
    headers = []
    for path in singles:
        with path.open() as stream:
            headers.append(json.loads(next(stream)))
    last = singles[-1]
    mean = last.with_name(last.name.replace("-u", "mean-u"))
    _mean_id(mean, [row["checkpoint"] for row in headers])
    with mean.open() as stream:
        first = json.loads(next(stream))
    if first["size"] != headers[-1]["size"] or attention_settings(first) != INHERITED:
        raise ValueError(f"Unexpected mean size or attention in {mean}")
    return mean


def _draws(paths: list[Path], panel: Panel) -> np.ndarray:
    # _samples checks corpus bytes, prompts, answers and shared draws across both caps.
    counts = {}
    for path in paths:
        with path.open() as stream:
            for row in map(json.loads, stream):
                if (
                    row["dataset_hash"] != panel.sha256
                    or row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION
                ):
                    raise ValueError(f"Unexpected panel or tokenizer in {path}")
                if counts.setdefault(row["uid"], row["n_tokens"]) != row["n_tokens"]:
                    raise ValueError(f"Changed continuation token count in {path}")
    samples = _samples(paths, panel.corpus, "book", False)
    return np.stack([samples[m] for m in METRICS], axis=-1).transpose(1, 0, 2)


def _forecast(root: Path, panel: Panel, trial: Trial) -> dict[str, np.ndarray]:
    if trial in ROLLING:
        past = _singles(root, DONORS[trial])
        raw, mean = _draws([*past, _mean_path(past)], panel)[-2:]
        return {"zero": np.zeros_like(raw), "transfer": mean - raw}
    singles = _singles(root, trial)
    donor = DONORS.get(trial)
    paths = singles.copy()
    if donor:
        original = _singles(root, donor)
        paths.extend([*original, _mean_path(original)])
    draws = _draws(paths, panel)
    local = draws[:4].mean(axis=0) - draws[3]
    forecast = {"zero": np.zeros_like(local), "local": local}
    if donor:
        raw, mean = draws[4:8], draws[8]
        forecast["raw"] = mean - raw[-1]
        forecast["transfer"] = local + (mean - raw.mean(axis=0))
    return forecast


def fit(root: Path, panel: Panel, recipient: str, target: int, *, verify: bool = False) -> Result:
    """Predict the change from averaging and optionally verify against the paired endpoint."""
    trial = recipient, target
    if trial not in WINDOWS:
        raise ValueError(f"Use a registered branch and endpoint from {list(WINDOWS)}")
    donor = DONORS.get(trial)
    forecast = _forecast(root, panel, trial)
    # Keep the input matrix and its reduction order identical when revealing the answer.
    actual = None
    if verify:
        singles = _singles(root, trial)
        checked = singles if trial in ROLLING else singles[-1:]
        last, averaged = _draws([*checked, _mean_path(singles)], panel)[-2:]
        actual = averaged - last
    errors = {} if actual is None else {k: y - actual for k, y in forecast.items()}
    worst = {k: abs(y).max(axis=1) for k, y in errors.items()}
    return Result(
        "longbooks262",
        "book",
        recipient,
        target,
        WINDOWS[trial],
        donor,
        {k: dict(zip(METRICS, y[0].tolist(), strict=True)) for k, y in forecast.items()},
        _summary(actual) if actual is not None else None,
        {k: _summary(y) for k, y in errors.items()},
        {k: _estimate(y) for k, y in worst.items()},
        {k: _estimate(worst["transfer"] - y) for k, y in worst.items() if donor and k != "transfer"},
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--recipient", choices=sorted({arm for arm, _ in WINDOWS}), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = fit(args.root, Panel(args.corpus, ORIGINAL_PANEL), args.recipient, args.target, verify=args.verify)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
