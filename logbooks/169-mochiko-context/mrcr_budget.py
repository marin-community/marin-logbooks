# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast teacher-forced MRCR answer-body loss on the original paired panel.

    uv run python -m logbooks.169-mochiko-context.mrcr_budget \
      --corpus panel16.jsonl.gz --root scratch/scores --verify

For other Mochiko pilots supply --series PATH... per trajectory instead of
--root. Give calibration files in --updates order. Only with --verify, append
the target file to each series. For a continuation supply --resume CHILD PARENT.

Pool bits and counts across answers. Gain uses bytes. ln_ppl_ratio is
ln(PPL_4k / PPL_full) in nats per Marin token. The same bit reduction underlies
both. Forecast losses before exponentiating, without clipping extrapolations.
Signed error is predicted minus measured. Negative MAE differences favor the
row over holding the last checkpoint. The paired 95% intervals resample
conversations within needle-count and distance strata, holding runs fixed.
The nonce is supplied. Low body loss alone cannot establish ordinal selection.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.marin_tokenizer import marin_tokenizer

from .analysis import Estimate, _check_corpus, _check_match, _estimate, _select
from .dose import extrapolate
from .horizon import _chain
from .mrcr import _draws
from .native import TOKENIZER_REVISION

STANDARD = [(size, mix) for size in ("d1536", "d2048") for mix in ("x1", "x16")]


@dataclass(frozen=True)
class Trial:
    run: str
    observed: dict[int, dict[str, Estimate]]
    forecast: dict[str, dict[str, Estimate]]
    error: dict[str, dict[str, Estimate]]


@dataclass(frozen=True)
class Comparison:
    metric: str
    method: str
    mae: Estimate
    minus_last: Estimate


@dataclass(frozen=True)
class Report:
    tokenizer: str
    conversations: int
    target_bytes: int
    target_tokens: int
    updates: list[int]
    target: int
    trials: list[Trial]
    comparisons: list[Comparison]


def _panel(corpus: Path, paths: list[Path]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    files = [_select(path, ["4k"], ["mrcr"]) for path in paths]
    _check_corpus(corpus, files[0], ["4k"], ["mrcr"], 0)
    for other in files[1:]:
        _check_match(files[0], other)
        if any(row.n_tokens != other[key].n_tokens for key, row in files[0].items()):
            raise ValueError("Target token count changed across Mochiko scores")
    rows = [s for key, s in sorted(files[0].items()) if key[2] == "full"]
    weights = _draws(rows)
    lengths = weights @ np.array([(s.n_bytes, s.n_tokens) for s in rows])
    bits = np.array([[f["mrcr", s.uid, c].bits for f in files for c in ("4k", "full")] for s in rows])
    return len(rows), lengths[:, 0], lengths[:, 1], (weights @ bits).reshape(len(weights), len(files), 2)


def _metrics(bits: np.ndarray, n_bytes: np.ndarray, tokens: np.ndarray) -> dict[str, np.ndarray]:
    short, full = bits.T
    return {
        "gain_bpb": (short - full) / n_bytes,
        "ln_ppl_ratio": np.log(2) * (short - full) / tokens,
        "ppl_4k": np.exp2(short / tokens),
        "ppl_full": np.exp2(full / tokens),
    }


def fit(
    corpus: Path,
    updates: list[int],
    target: int,
    *,
    root: Path | None = None,
    series: list[list[Path]] | None = None,
    verify: bool = False,
    parents: dict[str, str] | None = None,
) -> Report:
    """Compare dose forecasts on the same bootstrap draws with equal weight per run."""
    steps = [*updates, target] if verify else updates
    if root is not None:
        if series is not None:
            raise ValueError("Specify a score directory or explicit trajectories")
        series = [[root / f"cg169-p16-{size}-16{mix}-u{t}-a.jsonl" for t in steps] for size, mix in STANDARD]
    if not series or any(len(group) != len(steps) for group in series):
        raise ValueError("Supply one file per update and append the target only with --verify")
    runs = [_chain(group, steps, parents or {}) for group in series]
    if len({run.name for run in runs}) != len(runs) or len({run.stage for run in runs}) != 1:
        raise ValueError("Supply distinct Mochiko pilots in one extension phase")
    if root is not None:
        for run, (size, mix) in zip(runs, STANDARD, strict=True):
            if (run.size, run.recipe[0], run.end, run.attention[:3]) != (size, mix, 256, ("ctx16k", None, None)):
                raise ValueError(f"Expected the standard 16K pilot for {size} {mix}")
    docs, n_bytes, tokens, bits = _panel(corpus, [p for group in series for p in group])
    trials = []
    errors = defaultdict(lambda: defaultdict(list))
    for run, samples in zip(runs, np.split(bits, len(runs), axis=1), strict=True):
        measured = {step: _metrics(samples[:, k], n_bytes, tokens) for k, step in enumerate(steps)}
        observed = {step: {key: _estimate(v) for key, v in row.items()} for step, row in measured.items()}
        forecasts, signed = {}, {}
        # Counts are fixed within a draw. Linear projection of the two bit totals
        # gives both the BPB and log-perplexity forecasts with the same weights.
        short, full = (extrapolate(updates, target, samples[:, : len(updates), c]) for c in (0, 1))
        for method in short:
            prediction = _metrics(np.column_stack((short[method], full[method])), n_bytes, tokens)
            forecasts[method] = {name: _estimate(v) for name, v in prediction.items()}
            if verify:
                signed[method] = {}
                for name, values in prediction.items():
                    error = values - measured[target][name]
                    signed[method][name] = _estimate(error)
                    errors[name][method].append(abs(error))
        trials.append(Trial(run.name, observed, forecasts, signed))
    comparisons = []
    for metric, methods in errors.items():
        mae = {method: np.mean(values, axis=0) for method, values in methods.items()}
        for method, values in mae.items():
            comparisons.append(Comparison(metric, method, _estimate(values), _estimate(values - mae["last"])))
    return Report(
        tokenizer=f"{marin_tokenizer}@{TOKENIZER_REVISION}",
        conversations=docs,
        target_bytes=int(n_bytes[0]),
        target_tokens=int(tokens[0]),
        updates=updates,
        target=target,
        trials=trials,
        comparisons=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Standard d1536/d2048 1x and 16x pilots at 16K")
    source.add_argument("--series", type=Path, nargs="+", action="append")
    parser.add_argument("--updates", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument("--target", type=int, default=256)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--resume", action="append", nargs=2, default=[], metavar=("CHILD", "PARENT"))
    args = vars(parser.parse_args())
    resume = args.pop("resume")
    if len(dict(resume)) != len(resume):
        parser.error("Duplicate continuation IDs")
    report = fit(**args, parents=dict(resume))
    print(json.dumps(asdict(report), allow_nan=False))


if __name__ == "__main__":
    main()
