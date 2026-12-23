# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Does knowing the donor recipe help predict 65K gain after update 128?

    uv run python -m logbooks.169-mochiko-context.recipe_transfer \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

Transfer changes from d768 to d1024 and d1024 to d2048, at matched updates.
Every arm starts at its own measured 128 gain. Add nothing, the same donor
arm's change, the four-arm mean, or the mean of the other three donor arms.
The latter excludes the forecast arm separately for each level. Subtracting
the 4x standard forecast cancels a common change across arms. Thus mean_all
holds the contrast and mean_others adds -1/3 of the donor contrast change.
The extra zero baseline predicts no treatment effect.

Compute 4K minus full BPB pooled by bytes within books and code, then average
domains before absolute errors. Weight widths equally and balance arms and
horizons within width. A positive same-minus-method MAE favors the alternative.
Intervals resample documents jointly across widths, arms and updates, conditional
on fixed training runs. Shared data order, handoff and hardware can affect the
comparisons. The two widths share the d1024 trajectory.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .analysis import attention_settings, matched_draws
from .budget_scorecard import ARMS, PARENTS, PILOTS
from .horizon import _chain, _checkpoint
from .paired_transfer import Benchmark, Gains, Key, Trial, _benchmark, _contrasts
from .schedule_end import ENDPOINTS

TRANSFERS = {"d1024": "d768", "d2048": "d1024"}
TARGETS = (256, 512)


def _inputs(root: Path, targets: tuple[int, ...]) -> dict[Key, Path]:
    steps = [128, *targets]
    files = {}
    for size in ("d768", *TRANSFERS):
        for arm in ARMS:
            paths = [root / f"cg169-p65-{size}-65x{arm}-u{t}-a.jsonl" for t in steps]
            if _checkpoint(paths[0]).name != PILOTS[size, arm]:
                raise ValueError(f"Unexpected primary trajectory for {size} {arm}")
            parents = PARENTS
            if size == "d768" and 512 in targets:
                # The 512 save belongs to the 534 run resumed from the 384 segment.
                parents = PARENTS | {ENDPOINTS[size, arm]: _checkpoint(paths[1]).name}
            run = _chain(paths, steps, parents)
            settings = dict(stage="ctx65k")
            if arm.endswith("g"):
                settings.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
            if run.attention != attention_settings(settings):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            files.update({(size, arm, t): path for t, path in zip(steps, paths, strict=True)})
    return files


def _levels(gains: Gains, size: str, t: int) -> list[Trial]:
    donor = TRANSFERS[size]
    changes = {a: gains[donor, a, t] - gains[donor, a, 128] for a in ARMS}
    pooled = np.mean(list(changes.values()), axis=0)
    rows = []
    for arm in ARMS:
        latest = gains[size, arm, 128]
        predictions = {
            "hold": latest,
            "same": latest + changes[arm],
            "mean_all": latest + pooled,
            "mean_others": latest + np.mean([changes[a] for a in ARMS if a != arm], axis=0),
        }
        rows.append(Trial(size, arm, t, predictions, gains[size, arm, t]))
    return rows


def scorecard(root: Path, corpus: Path, *, through: int = 512) -> list[Benchmark]:
    """Evaluate the balanced panel, each horizon and each donor pair at each horizon."""
    if through not in TARGETS:
        raise ValueError("Choose a matched forecast horizon")
    targets = tuple(t for t in TARGETS if t <= through)
    files = _inputs(root, targets)
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    pooled = (samples["book"] + samples["code"]) / 2
    gains = dict(zip(files, (pooled[..., 0] - pooled[..., 1]).T, strict=True))
    levels = [row for size in TRANSFERS for t in targets for row in _levels(gains, size, t)]
    results = []
    for quantity, rows in (("level", levels), ("contrast", _contrasts(levels))):
        results.append(_benchmark("book_code", quantity, "same", rows))
        for t in targets:
            horizon = [row for row in rows if row.update == t]
            if len(targets) > 1:
                results.append(_benchmark("book_code", f"u{t}_{quantity}", "same", horizon))
            for size in TRANSFERS:
                subset = [row for row in horizon if row.size == size]
                results.append(_benchmark("book_code", f"{size}_u{t}_{quantity}", "same", subset))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--through", type=int, choices=TARGETS, default=512)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = scorecard(args.root, args.corpus, through=args.through)
    if args.json:
        print(json.dumps(list(map(asdict, results)), allow_nan=False))
        return
    print("Target group            N Method          MAE      Same minus method [95%]")
    for table in results:
        for name, method in table.methods.items():
            d = method.primary_minus_method
            interval = f"{d.value:+.8f} [{d.low:+.8f}, {d.high:+.8f}]"
            print(f"{table.name:22} {table.trials:2} {name:12} {method.mae.value:.8f}  {interval}")


if __name__ == "__main__":
    main()
