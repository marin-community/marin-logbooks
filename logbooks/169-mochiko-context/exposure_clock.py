# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Predict 262K four-save means using all updates for short losses and distant pairs for gain.

    uv run python -m logbooks.169-mochiko-context.exposure_clock --recipient d2048
    uv run python -m logbooks.169-mochiko-context.exposure_clock --recipient d2048 \
        --pilot --verify direct cut4 half4

Train slopes on strictly smaller ordinary models on cross excluding the overlapping
project. Use the fresh 192 only for recipient calibration at 7% and verification.
Each clock averages log2 cumulative exposure across a mean's four saves. A cut
batch retains the share of query/key pairs at least 65536 apart in an intact row.
This is a proxy for packed rows. The cut forecasts start at the ordinary anchor,
so only the destination clock changes. Staged uses its own 7% anchor.

Use --short-drift inverse-root to weight each donor's three relative
short loss slopes by the square root of its terminal budget divided by
the recipient's. Keep G64 per doubling unchanged. Zero holds short losses
and inverse uses the budget ratio directly. The default constant reproduces
the original transfer. With --adjacent-target evaluate the direct D2048
forecast on a different continuation in the same fresh documents. The
donor panel, its original targets and the training runs stay fixed.

The ordinary endpoint stays sealed until verification, when it is always read
as the paired control. Only named alternative scores are read. The separate
u256 pilot shares three ordinary saves with its anchor. Terminal windows are
disjoint from their anchors. Intervals independently resample documents on
the two panels, pairing all models within each panel. Errors subtract outcomes.
In effect errors, hold means zero change from ordinary. Passing requires both
full and G64 errors within .0005 BPB and both smaller than holding the anchor.
For alternatives the larger of these two errors on the recipe effect must
also beat zero. The candidate's parent and endpoint guards are separate.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np

from .adjacent import adjacent_examples
from .adjacent_effect import _validate
from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, _estimate
from .budget_decision import TOLERANCE
from .chunk_boundary import (
    ADAPTIVE_PILOTS,
    HALF_CUT_PILOTS,
    HALF_HISTORY_WIDTH,
    LONG_CUT_PILOTS,
    TERMINAL_CUT_PILOTS,
    long_cut_saves,
)
from .chunk_effect import panel_paths
from .contrast_effect import Joint
from .corpus import Example
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _scores
from .direct_262 import BUDGETS, _at
from .direct_transfer import Panel
from .doubling_262 import Verification, _verify
from .endpoint_budget import Candidate, Summary, _candidate, _report
from .exchange_gap import _read as _examples
from .horizon_262 import GRID, METRICS
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .long_interleave import PERIOD, _identity
from .mean_horizon import _domains, _joint
from .mean_ladder import MEANS, _paths
from .mean_width import WIDTHS, Anchor, _runs
from .pool_audit import overlapping_uid
from .pool_effect import Scores
from .progress_recipes import WINDOWS
from .repeat_262 import GROUPS, PANELS
from .risk_interleave import _cuts
from .terminal_cut import SIZE, _standalone

DISTANCE = 65_536
LENGTH = 262_144
type Inputs = tuple[str, list[str]]
type Predictions = dict[str, np.ndarray]


class ShortDrift(StrEnum):
    CONSTANT = "constant"
    INVERSE_ROOT = "inverse-root"
    INVERSE = "inverse"
    ZERO = "zero"

    def weight(self, donor: str, recipient: str) -> float:
        ratio = BUDGETS[donor] / BUDGETS[recipient]
        return {
            ShortDrift.CONSTANT: 1.0,
            ShortDrift.INVERSE_ROOT: ratio**0.5,
            ShortDrift.INVERSE: ratio,
            ShortDrift.ZERO: 0.0,
        }[self]


@dataclass(frozen=True)
class Clock:
    period: int | None
    chunk_tokens: int
    retained_on_cut: float
    effective_updates: tuple[float, ...]
    short_doublings: float
    gain_doublings: float


@dataclass(frozen=True)
class Forecast:
    clock: Clock
    primary: Candidate
    fraction: Summary
    hold: Summary


@dataclass(frozen=True)
class Check:
    observed: Candidate
    levels: dict[str, Verification]
    effect: dict[str, Verification]
    passed: dict[str, Joint]


@dataclass(frozen=True)
class Result:
    recipient: str
    target: int
    pilot: bool
    short_drift: ShortDrift
    adjacent_target: bool
    windows: dict[str, tuple[int, ...]]
    panels: dict[str, str]
    excluded_project: str
    documents: dict[str, int]
    checkpoints: dict[str, str]
    slopes: dict[str, dict[str, Estimate]]
    forecast: dict[str, Forecast]
    verification: dict[str, Check]


def _clock(size: str, window: tuple[int, ...], period: int | None = None, width: int = LENGTH) -> Clock:
    # An intact block of width w has (w-D)(w-D+1)/2 pairs at distance >= D.
    retained = (
        (LENGTH // width) * (width - DISTANCE) * (width - DISTANCE + 1) / ((LENGTH - DISTANCE) * (LENGTH - DISTANCE + 1))
    )
    effective = tuple(t - (1 - retained) * (_cuts(t, period) if period else 0) for t in window)
    origin = np.log2(WINDOWS[size]).mean()
    return Clock(
        period,
        width,
        retained,
        effective,
        float(np.log2(window).mean() - origin),
        float(np.log2(effective).mean() - origin),
    )


@dataclass
class _Reader:
    root: Path
    panels: dict[str, Panel]
    excluded_project: str
    adjacent: dict[str, list[Example]] = field(default_factory=dict)
    documents: dict[str, int] = field(default_factory=dict)
    checkpoints: dict[str, str] = field(default_factory=dict)
    reference: dict[str, Scores] = field(default_factory=dict)
    manifests: dict[str, Endpoint] = field(default_factory=dict)

    def read(self, group: str, size: str, inputs: Inputs) -> np.ndarray:
        stem, paths = inputs
        samples = []
        for tag in GROUPS[group]:
            panel = self.panels[tag]
            source = PANELS[tag][0]
            name = f"{size}-{stem}"
            marker = "adj" if tag in self.adjacent else ""
            caps = METRICS[:-1] if marker else HISTORY_GRID
            path = self.root / f"cg169-{marker}{tag}-{name}-a.jsonl"
            identity = _identity(path, paths, self.manifests)
            if self.checkpoints.setdefault(name, identity) != identity:
                raise ValueError(f"Different manifests across sources in {path}")
            data = _scores(path, panel, source, size, identity)
            if tag not in self.reference:
                if tag in self.adjacent:
                    _validate(data, self.adjacent[tag], caps)
                else:
                    _check_corpus(panel.corpus, data, caps, [source], 0)
                self.reference[tag] = data
            base = self.reference[tag]
            _check_match(base, data)
            if any(row.n_tokens != base[key].n_tokens for key, row in data.items()):
                raise ValueError(f"Changed tokenization in {path}")
            if tag == "project262":
                skip = overlapping_uid(panel.sha256, (r.uid for r in data.values()), self.excluded_project)
                data = {k: v for k, v in data.items() if v.uid != skip}
            docs = sorted(r.uid for r in data.values() if r.condition == "full")
            if not docs or len(data) != len(docs) * len(caps):
                raise ValueError("Expected all registered caps on a nonempty panel")
            self.documents[tag] = len(docs)
            values = {}
            for cap in METRICS[:3]:
                rows = [data[source, uid, cap] for uid in docs]
                # Equal-sized independent panels must not share multinomial counts.
                values[cap], values["full"] = _draws(rows, [data], RESAMPLES, SEED + int(group == "fresh"))["micro"].T
            values["G64"] = values["64k"] - values["full"]
            samples.append(np.column_stack([values[k] for k in METRICS]))
        return np.stack(samples)


def _calibrate(reader: _Reader, recipient: str, target: int, short_drift: ShortDrift) -> tuple[np.ndarray, np.ndarray]:
    slopes, changes = [], []
    for d in WIDTHS[: WIDTHS.index(recipient)]:
        runs = _runs(d, Anchor.PROGRESS, True)
        start = reader.read("cross", d, runs["progress"])
        end = reader.read("cross", d, runs["mean"])
        if np.any(start[..., 2] <= 0):
            raise ValueError("Scaling requires positive 64K BPB")
        # Scale all three short changes by the same initial 64K loss. G64 stays in BPB.
        delta = end - start
        short = delta[..., :3] / start[..., 2:3] * short_drift.weight(d, recipient)
        slope = np.concatenate([short, delta[..., 4:]], axis=-1)
        slopes.append(slope / _clock(d, GRID[d][-4:]).short_doublings)
        if target != BUDGETS[recipient]:
            # The 256 pilot's fraction control interpolates within measured donor means.
            step = BUDGETS[d] * target / BUDGETS[recipient]
            bracket = {max(t for t in MEANS[d] if t <= step), min(t for t in MEANS[d] if t >= step)}
            curve = {t: reader.read("cross", d, (f"262x16dirmean-u{t}", _paths(d, t))) for t in sorted(bracket)}
            end = np.stack([_at({t: x[i] for t, x in curve.items()}, step) for i in range(2)])
        changes.append(end - start)
    return np.mean(slopes, axis=0), np.mean(changes, axis=0)


def _predict(anchor: np.ndarray, slopes: np.ndarray, change: np.ndarray, clock: Clock) -> Predictions:
    short = anchor[..., :3] + anchor[..., 2:3] * slopes[..., :3] * clock.short_doublings
    gain = anchor[..., 4:] + slopes[..., 3:] * clock.gain_doublings
    primary = np.concatenate([short, short[..., 2:3] - gain, gain], axis=-1)
    return {"primary": primary, "hold": anchor, "fraction": anchor + change}


def _plans(size: str, window: tuple[int, ...]) -> dict[str, tuple[Clock, Inputs]]:
    t = window[-1]
    ordinary = _clock(size, window)
    plans = {"direct": (ordinary, (f"262x16dirmean-u{t}", _paths(size, t)))}
    if size == SIZE and t == BUDGETS[size]:
        plans["staged"] = (ordinary, _runs(size, Anchor.STAGED, True)["mean"])
        runs = {k: (f"terminalcut{k}", pilot) for k, pilot in TERMINAL_CUT_PILOTS.items()}
    else:
        plans["cut4"] = (
            _clock(size, window, PERIOD, DISTANCE),
            (f"262x16longthreemean-u{t}", _standalone(size, LONG_CUT_PILOTS[size], window)),
        )
        runs = {PERIOD: ("halfcut4", HALF_CUT_PILOTS[size])}
        runs.update({k: (f"longcut{k}", v) for (d, k), v in ADAPTIVE_PILOTS.items() if d == size and size != SIZE})
    for k, (label, pilot) in runs.items():
        arm, width = ("half4", HALF_HISTORY_WIDTH) if k == PERIOD else (f"cut{k}", DISTANCE)
        plans[arm] = (
            _clock(size, window, k, width),
            (f"262x16{label}mean-u{t}", _standalone(size, pilot, window)),
        )
    return plans


def _check(
    prediction: Predictions, control: Predictions | None, actual: np.ndarray, direct: np.ndarray, parent: np.ndarray
) -> Check:
    levels, effects, passes = {}, {}, []
    for source, observed in _domains(actual).items():
        values = {k: _domains(v)[source] for k, v in prediction.items()}
        levels[source] = _verify(values, observed)
        error = abs(values["primary"] - observed)[:, 3:]
        passed = ((error <= TOLERANCE) & (error < abs(values["hold"] - observed)[:, 3:])).all(axis=1)
        if control is not None:
            delta = _domains(actual - direct)[source]
            changes = {k: _domains(prediction[k] - control[k])[source] for k in prediction}
            changes["hold"] = np.zeros_like(delta)
            effects[source] = _verify(changes, delta)
            passed &= abs(changes["primary"] - delta)[:, 3:].max(axis=1) < abs(delta)[:, 3:].max(axis=1)
        passes.append(passed)
    return Check(_candidate(actual, parent, direct), levels, effects, _joint(np.stack(passes)))


def fit(
    root: Path,
    panels: dict[str, Panel],
    recipient: str = SIZE,
    *,
    pilot: bool = False,
    short_drift: ShortDrift = ShortDrift.CONSTANT,
    adjacent_target: bool = False,
    verify: tuple[str, ...] = (),
    excluded_project: str = PROJECT_OVERLAP,
) -> Result:
    """Calibrate on smaller ordinary widths and forecast fresh levels and recipe effects."""
    if recipient not in WIDTHS[1:] or (pilot and recipient != SIZE):
        raise ValueError("Select d1024 or larger. The separate u256 pilot requires d2048")
    if panels.keys() != set(GROUPS["cross"] + GROUPS["fresh"]) or len({p.sha256 for p in panels.values()}) != 4:
        raise ValueError("Supply distinct complete cross and fresh panels")
    window = (long_cut_saves(recipient) if pilot else GRID[recipient])[-4:]
    plans = _plans(recipient, window)
    adjacent = {}
    if adjacent_target:
        if recipient != SIZE or pilot:
            raise ValueError("Adjacent continuation requires the terminal D2048 forecast")
        plans = {"direct": plans["direct"]}
        panels = panels.copy()
        for tag in GROUPS["fresh"]:
            panel = panels[tag]
            digest, originals = _examples(panel.corpus)
            if digest != panel.sha256:
                raise ValueError("Changed source corpus")
            expected, adjacent[tag] = adjacent_examples(originals)
            panels[tag] = Panel(panel.corpus, expected)
    if len(set(verify)) != len(verify) or not set(verify) <= plans.keys():
        raise ValueError(f"Choose distinct verification arms from {tuple(plans)}")
    reader = _Reader(root, panels, excluded_project, adjacent)
    slopes, change = _calibrate(reader, recipient, window[-1], short_drift)
    parent = reader.read("fresh", recipient, _runs(recipient, Anchor.PARENT, False)["parent"])
    early = reader.read("fresh", recipient, _runs(recipient, Anchor.PROGRESS, False)["progress"])
    predictions = {}
    for arm, (clock, _) in plans.items():
        start = early
        if arm == "staged":
            start = reader.read("fresh", recipient, _runs(recipient, Anchor.STAGED, False)["staged"])
        predictions[arm] = _predict(start, slopes, change, clock)
    control = predictions["direct"]
    forecast = {
        k: Forecast(
            plans[k][0], _candidate(x["primary"], parent, control["primary"]), _report(x["fraction"]), _report(x["hold"])
        )
        for k, x in predictions.items()
    }
    verification = {}
    if verify:
        direct = reader.read("fresh", recipient, plans["direct"][1])
        for arm in dict.fromkeys(("direct", *verify)):
            actual = direct if arm == "direct" else reader.read("fresh", recipient, plans[arm][1])
            verification[arm] = _check(predictions[arm], None if arm == "direct" else control, actual, direct, parent)
    labels = ("relative_4k", "relative_16k", "relative_64k", "G64")
    return Result(
        recipient,
        window[-1],
        pilot,
        short_drift,
        adjacent_target,
        {"anchor": WINDOWS[recipient], "target": window},
        {tag: p.sha256 for tag, p in panels.items()},
        excluded_project,
        reader.documents,
        reader.checkpoints,
        {
            s: {k: _estimate(v) for k, v in zip(labels, x.T, strict=True)}
            for s, x in zip(("book", "code"), slopes, strict=True)
        },
        forecast,
        verification,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--recipient", choices=WIDTHS[1:], default=SIZE)
    parser.add_argument("--pilot", action="store_true", help="Separate D2048 u256 test")
    parser.add_argument("--short-drift", type=ShortDrift, choices=list(ShortDrift), default=ShortDrift.CONSTANT)
    parser.add_argument("--adjacent-target", action="store_true")
    parser.add_argument("--verify", nargs="+", default=(), help="direct, staged, half4 or cutK as registered")
    args = parser.parse_args()
    panels = {tag: p for group in PANELS_USED for tag, p in panel_paths(args.corpus_dir, group).items()}
    result = fit(
        args.root,
        panels,
        args.recipient,
        pilot=args.pilot,
        short_drift=args.short_drift,
        adjacent_target=args.adjacent_target,
        verify=tuple(args.verify),
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
