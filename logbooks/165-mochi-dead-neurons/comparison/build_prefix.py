# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Refresh the inline proxy sweeps in the standalone prefix report, retaining the earlier evaluations."""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("p-base", "p-local16", "p-gain", "p-ns10", "p-bias", "p-wide", "p-adamh", "p-adamh16", "c-base", "c-bias")
STEPS = (512, 1536, 3072, 5120)
DATA_TAG = '<script id="inline" type="application/json">'


def summarize(scores: np.ndarray) -> list:
    """Return loss and the half-width of the paired penalty, by sample and domain."""
    rows = []
    for size in (64, 32):
        for selection in (slice(None), slice(0, 1), slice(1, 2)):
            x = scores[:, selection, :size].reshape(25, -1)
            error = 1.96 * (x - x[:1]).std(axis=1, ddof=1) / np.sqrt(x.shape[1])
            rows.append([x.mean(1).round(8).tolist(), error.round(8).tolist()])
    return rows


def sweep(root: Path, step: int) -> dict:
    """Keep matched seed pairs adjacent so the figure controls can address them together."""
    runs = []
    averages = {}
    for arm in ARMS:
        pair = []
        for seed in (0, 1):
            name = f"mdp-{arm}-s{seed}-1221"
            record = json.loads((root / f"{name}-{step}.json").read_text())
            assert record["run"] == name and record["step"] == step
            if arm.startswith("p-"):
                assert sum(record["stats"]["drops"]) == 0
            scores = np.array([record["losses"][f"0:{n}"] for n in range(25)])
            assert scores.shape == (25, 128) and np.isfinite(scores).all() and scores.min() > 0
            pair.append(scores.reshape(25, 2, 64))
            runs.append(
                dict(run=name, depth=24, width=512 if arm == "p-wide" else 256, step=step, data=summarize(pair[-1]))
            )
        averages[len(runs) - 2] = summarize(np.mean(pair, axis=0))
    return dict(runs=runs, avg=averages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source = args.report.read_text()
    assert source.count(DATA_TAG) == 1
    before, data = source.split(DATA_TAG)
    _, after = data.split("</script>", 1)
    payload = {step: sweep(args.proxy, step) for step in STEPS}
    args.report.write_text(
        before + DATA_TAG + json.dumps(payload, separators=(",", ":"), allow_nan=False) + "</script>" + after
    )


if __name__ == "__main__":
    main()
