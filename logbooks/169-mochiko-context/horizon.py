# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Forecast BPB after more training, including paired changes in a recipe's advantage.

Supply only the observed prefixes in --series. Add --verify NAME PATH per arm
after freezing predictions. Contrasts subtract the first arm. Optional --donor
files transfer the contrast at a smaller width and a user-selected dose, e.g.
128 steps at d512 for roughly equal tokens per parameter at d768 step 384.
With --donor-end, supply the smaller arm at the last calibration update and
the target update. If the first of those saves is already on a continuation,
prepend the original and intermediate scores to --donor NAME in time order.
Only the last --donor score and --donor-end enter the increment. Transfer
that increment to the target width, estimating
both absolute gains and treatment effects. Donors and targets can differ in
hardware. For d2048, report differences in handoff and rate separately.
Errors are forecast minus actual. Intervals resample documents, holding the
training trajectories fixed.
"""

import argparse
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import numpy as np

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_262K

from .analysis import NATURAL, SOURCES, Estimate, _estimate, attention_settings, matched_draws
from .dose import extrapolate
from .forecast import ACTIVE
from .native import stage_model_and_checkpoint
from .train import D2048_65K_STEP, DIRECT_65K

SCHEDULE = re.compile(r"-[ps]\d+|-lr\d+(?:p\d+)?")
HARDWARE = re.compile(r"-n\d+cp\d+|-gb200")
PILOT = re.compile(r"cg169-(d\d+)-(16k|65k|262k)-(x[\d.]+)-(\d+)(.*?)(?:-from(\d+))?-[0-9a-f]{8}")


@dataclass(frozen=True)
class Checkpoint:
    name: str
    size: str
    stage: str
    location: tuple[str, str]
    recipe: tuple[str, str]
    attention: tuple
    update: int
    end: int
    resumed_at: int

    def transfer_recipe(self) -> tuple:
        """Group like-for-like interventions across hardware and the shorter d2048 handoff."""
        weight, variant = self.recipe
        if self.size == "d2048" and self.stage in ("ctx65k", "ctx262k"):
            variant = SCHEDULE.sub("", variant)
        return (weight, HARDWARE.sub("", variant), self.attention)


@dataclass(frozen=True)
class Prediction:
    size: str
    stage: str
    condition: str
    series: str
    reference: str | None
    domain: str
    metric: str
    model: str
    updates: list[int]
    observed: list[float]
    target: int
    forecast: Estimate
    forecast_change: Estimate
    actual: Estimate | None
    actual_change: Estimate | None
    error: Estimate | None
    absolute_error_minus_last: Estimate | None


@cache
def _handoff(size: str, stage: str) -> int:
    if stage == "ctx262k" and size == "d2048":
        raise ValueError("The d2048 pilot has no published 65K parent")
    previous = {"ctx16k": "ctx4k", "ctx65k": "ctx16k", "ctx262k": "ctx65k"}[stage]
    _, checkpoint = stage_model_and_checkpoint(size, previous)
    return int(checkpoint.rsplit("/step-", 1)[1])


def _checkpoint(path: Path) -> Checkpoint:
    with path.open() as f:
        row = json.loads(f.readline())
    root, name, version, directory, suffix = row["checkpoint"].rsplit("/", 4)
    run = PILOT.fullmatch(name)
    step = re.fullmatch(r"step-(\d+)", suffix)
    if not run or not step or directory != "checkpoints" or not version:
        raise ValueError(f"Expected a regular pilot checkpoint in {path}")
    size, phase, weight, budget, variant, resumed = run.groups()
    stage = f"ctx{phase}"
    if size not in ACTIVE or (row["size"], row["stage"]) != (size, stage):
        raise ValueError(f"Checkpoint does not match scorer size or phase in {path}")
    staged = re.findall(r"-s(\d+)(?=-|$)", variant)
    if "direct65" in variant.split("-"):
        if stage != "ctx262k" or size not in DIRECT_65K or staged:
            raise ValueError("Unknown direct 65K handoff")
        start = DIRECT_65K[size][1]
    elif staged:
        if (size, stage) != ("d2048", "ctx262k") or staged != [str(D2048_65K_STEP)]:
            raise ValueError("Unknown staged 65K handoff")
        start = D2048_65K_STEP
    else:
        start = _handoff(size, stage)
    trimmed = re.search(r"-p(\d+)(?:-|$)", variant)
    if "direct4k" in variant.split("-"):
        if stage != "ctx65k" or trimmed:
            raise ValueError("Expected exactly one 4K handoff for the direct 65K arm")
        start = _handoff(size, "ctx16k")
    elif trimmed:
        if stage != "ctx65k":
            raise ValueError("Unexpected phase for a custom 16K parent")
        base = _handoff(size, "ctx16k")
        if not 0 < int(trimmed[1]) <= start - base:
            raise ValueError("Invalid 16K parent duration")
        start = base + int(trimmed[1])
    update = int(step[1]) - start
    end, resumed_at = int(budget), int(resumed or 0)
    if not resumed_at < update <= end:
        raise ValueError(f"Checkpoint outside the training segment in {path}")
    # The scorer records the CLI override for QK and the effective values for log scaling.
    if stage == "ctx262k" and row.get("qk") is None:
        row["qk"] = LCE_262K.qk_mult
    attention = attention_settings(row)
    return Checkpoint(name, size, stage, (root, version), (weight, variant), attention, update, end, resumed_at)


def _chain(paths: list[Path], steps: list[int], parents: dict[str, str]) -> Checkpoint:
    # A -from128 marker alone cannot distinguish different seeds or mixture
    # overrides. Require the exact parent and child IDs from the training plan.
    previous = None
    for path, step in zip(paths, steps, strict=True):
        current = _checkpoint(path)
        if current.update != step:
            raise ValueError(f"Expected update {step}, found {current.update} in {path}")
        if previous is None:
            if current.resumed_at:
                raise ValueError("Include the original pilot in the calibration sequence")
        else:
            for field in ("size", "stage", "location", "recipe", "attention"):
                if getattr(previous, field) != getattr(current, field):
                    raise ValueError(f"Changed {field} in {path}")
            if current.name != previous.name and (
                current.resumed_at != previous.end or parents.get(current.name) != previous.name
            ):
                raise ValueError(f"Unverified continuation of {previous.name} in {path}")
        previous = current
    if previous is None:
        raise ValueError("Empty sequence")
    return previous


def _curves(draws: np.ndarray, names: list[str]) -> Iterator[tuple[str, str | None, str, np.ndarray]]:
    # The last axis is context. Within each series the optional held-out and
    # donor scores follow the calibration prefix in that order.
    panel = draws.reshape(len(draws), len(names), -1, 2)
    short, full = panel[:, :, :, 0], panel[:, :, :, 1]
    for metric, data in (("short", short), ("full", full), ("gain", short - full)):
        for i, name in enumerate(names):
            yield name, None, metric, data[:, i]
            if i:
                yield name, names[0], metric, data[:, i] - data[:, 0]


def fit(
    series: dict[str, list[Path]],
    corpus: Path,
    updates: list[int],
    target: int,
    *,
    verification: dict[str, Path] | None = None,
    parents: dict[str, str] | None = None,
    donors: dict[str, list[Path]] | None = None,
    donor_ends: dict[str, Path] | None = None,
    sources: Sequence[str] | None = None,
    condition: str = "4k",
) -> list[Prediction]:
    """Fit each trajectory and its paired difference from the first trajectory."""
    if not series or any(len(paths) != len(updates) for paths in series.values()):
        raise ValueError("Provide one calibration path per update for every series")
    for extra in (verification, donors, donor_ends):
        if extra and extra.keys() != series.keys():
            raise ValueError("Verification or donor paths must cover exactly the same series")
    if donor_ends and not donors:
        raise ValueError("Supply a donor start for every donor endpoint")
    if donors and not donor_ends and len(series) < 2:
        raise ValueError("Transfer a paired effect with at least two series")

    files = []
    arms = []
    transfers = set()
    steps = [*updates, target] if verification else updates
    for name, paths in series.items():
        group = [*paths, verification[name]] if verification else paths
        arm = _chain(group, steps, parents or {})
        arms.append(arm)
        files.extend(group)
        if donors:
            prefix = donors[name]
            if not prefix:
                raise ValueError(f"No donor scores for {name}")
            donor = _checkpoint(prefix[-1])
            matching = (
                donor.transfer_recipe() == arm.transfer_recipe()
                if donor_ends
                else (donor.recipe, donor.attention) == (arm.recipe, arm.attention)
            )
            if donor.stage != arm.stage or not matching:
                raise ValueError(f"Donor settings or recipe differ for {name}")
            if ACTIVE[donor.size] >= ACTIVE[arm.size]:
                raise ValueError("Donors must come from a smaller width")
            transfers.add((donor.size, donor.update))
            files.append(prefix[-1])
            prior_steps = [_checkpoint(p).update for p in prefix[:-1]]
            donor_steps = [*prior_steps, updates[-1] if donor_ends else donor.update]
            if any(a >= b for a, b in zip(prior_steps, donor_steps[1:], strict=True)):
                raise ValueError("Donor checkpoints must be in increasing order")
            if donor_ends:
                _chain([*prefix, donor_ends[name]], [*donor_steps, target], parents or {})
                files.append(donor_ends[name])
            else:
                _chain(prefix, donor_steps, parents or {})

    size, stage = arms[0].size, arms[0].stage
    if any((arm.size, arm.stage) != (size, stage) for arm in arms) or len(transfers) > 1:
        raise ValueError("Compare one width and phase, with a common donor width and dose")
    if donor_ends and len({tuple(SCHEDULE.findall(arm.recipe[1])) for arm in arms}) > 1:
        raise ValueError("Transfer requires the same rate and handoff within each comparison")
    if sources is None:
        sources = (*NATURAL, "mrcr") if stage == "ctx16k" else ("book", "code", "mrcr")
    samples = matched_draws(files, corpus, sources, condition)
    if {"book", "code"} <= samples.keys():
        samples["book_code"] = (samples["book"] + samples["code"]) / 2

    rows = []
    for domain, draws in samples.items():
        for name, reference, metric, data in _curves(draws, list(series)):
            calibration = data[:, : len(updates)]
            fits = extrapolate(updates, target, calibration)
            if transfers and donor_ends:
                width, step = next(iter(transfers))
                estimate = calibration[:, -1] + (data[:, -1] - data[:, -2])
                fits[f"increment-{width}-u{step}"] = estimate
                fits[f"blend-{width}-u{step}"] = (estimate + fits["power-0.5"]) / 2
            elif transfers and reference is not None:
                width, step = next(iter(transfers))
                fits[f"carry-effect-{width}-u{step}"] = data[:, -1]
            latest = fits["last"]
            actual = data[:, len(updates)] if verification else None
            measured = _estimate(actual) if actual is not None else None
            change = _estimate(actual - latest) if actual is not None else None
            for model, forecast in fits.items():
                error = difference = None
                if actual is not None:
                    error = _estimate(forecast - actual)
                    difference = _estimate(abs(forecast - actual) - abs(latest - actual))
                rows.append(
                    Prediction(
                        size=size,
                        stage=stage,
                        condition=condition,
                        series=name,
                        reference=reference,
                        domain=domain,
                        metric=metric,
                        model=model,
                        updates=updates,
                        observed=calibration[0].tolist(),
                        target=target,
                        forecast=_estimate(forecast),
                        forecast_change=_estimate(forecast - latest),
                        actual=measured,
                        actual_change=change,
                        error=error,
                        absolute_error_minus_last=difference,
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--series", action="append", nargs="+", required=True, metavar=("NAME", "PATH"))
    parser.add_argument("--verify", action="append", nargs=2, default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--donor", action="append", nargs="+", default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--donor-end", action="append", nargs=2, default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--resume", action="append", nargs=2, default=[], metavar=("CHILD_ID", "PARENT_ID"))
    parser.add_argument("--sources", nargs="+", choices=SOURCES)
    parser.add_argument("--condition", default="4k", help="Shorter prompt to compare with full, e.g. 64k for 262K.")
    args = parser.parse_args()
    for entries in (args.series, args.verify, args.donor, args.donor_end, args.resume):
        if len({key for key, *_ in entries}) != len(entries):
            parser.error("Duplicate series name or continuation ID")
    for row in fit(
        {key: list(map(Path, paths)) for key, *paths in args.series},
        args.corpus,
        args.updates,
        args.target,
        verification={key: Path(path) for key, path in args.verify},
        parents=dict(args.resume),
        donors={key: list(map(Path, paths)) for key, *paths in args.donor},
        donor_ends={key: Path(path) for key, path in args.donor_end},
        sources=args.sources,
        condition=args.condition,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
