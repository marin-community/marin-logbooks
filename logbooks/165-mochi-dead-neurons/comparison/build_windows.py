# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare isolated ablations and matched prefix increments, paired within excerpt."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SNOWBALL = {
    "snowball-base-42150": "Base · 42,150",
    "snowball-sft-s2-thinking-630": "Thinking · 630",
    "snowball-sft-s3-agentic-1903": "Agentic · 1,903",
    "snowball-datakit-sft-262k-0921": "Datakit · 262K SFT",
}
PROXY = {
    "p-base": "MuonH · baseline",
    "p-adamh": "AdamH",
    "p-local16": "Local attention",
    "p-adamh16": "AdamH + local attention",
    "p-ns10": "10 Newton-Schulz iterations",
    "p-gain": "Unit gain",
    "p-wide": "Wider routed input",
    "p-bias": "Half balancing bias",
    "c-base": "Capped · baseline",
    "c-bias": "Capped · half bias",
}
DOMAINS = ("c4_en", "dolma_100_programing_languages")


def read_masks(paths: list[Path]) -> dict:
    """Align the two CSV layouts by checkpoint, interval, domain and document."""
    masks = {run: {} for run in SNOWBALL}
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row.get("family", "snowball") != "snowball":
                    continue
                key = (0, int(row["n"])) if "n" in row else (int(row["start"]), int(row["stop"]))
                scores = masks[row["run"]].setdefault(key, np.full((2, 32), np.nan))
                doc = int(row["doc"])
                assert 0 <= doc < 32
                index = DOMAINS.index(row["domain"]), doc
                assert np.isnan(scores[index])
                scores[index] = float(row["loss"])
    return masks


def summary(intact: np.ndarray, isolated: np.ndarray, conditional: np.ndarray) -> list:
    """Compute means and approximate 95% half-widths across paired documents."""
    assert isolated.shape == conditional.shape and isolated.shape[1:] == intact.shape
    values = np.stack((isolated, conditional, isolated - conditional), axis=1)
    assert np.isfinite(values).all() and np.isfinite(intact).all()
    result = []
    for selection in (slice(None), slice(0, 1), slice(1, 2)):
        sample = values[:, :, selection, :].reshape(*values.shape[:2], -1)
        mean = sample.mean(-1)
        radius = 1.96 * sample.std(-1, ddof=1) / np.sqrt(sample.shape[-1])
        pairs = np.stack((mean, radius), axis=2).reshape(len(values), 6)
        result.append([round(float(intact[selection].mean()), 6), pairs.round(6).tolist()])
    return result


def snowball_series(prefix_file: Path, windows: list[Path]) -> dict:
    """Check repeated masks before combining the original and new sweeps."""
    old = read_masks([prefix_file])
    fresh = read_masks(windows)
    result = {"four": {}, "one": {}}
    for run, name in SNOWBALL.items():
        masks = fresh[run]
        assert len(old[run]) == 27 and len(masks) == 52
        common = old[run].keys() & masks.keys()
        assert common == {(0, i) for i in (0, 1, 4, 11, 15)}
        drift = np.stack([masks[key] - old[run][key] for key in sorted(common)])
        print(run, "max absolute drift per score and mask mean", np.abs(drift).max(), np.abs(drift.mean((1, 2))).max())
        assert np.isfinite(drift).all()
        prefix = np.stack([old[run][0, i] for i in range(27)])
        for width, key in [(4, "four"), (1, "one")]:
            isolated = np.stack([masks[i, i + width] for i in range(27 - width)]) - masks[0, 0]
            # Keep both operands of every loss difference in the same evaluation job.
            conditional = prefix[width:] - prefix[:-width]
            conditional[0] = isolated[0]
            if width == 4:
                conditional[11] = masks[0, 15] - masks[0, 11]
            result[key][name] = summary(masks[0, 0], isolated, conditional)
    return result


def proxy_series(root: Path, step: int) -> dict:
    """Calculate two-seed averages within document, preserving each seed separately."""
    result = {}
    for arm, name in PROXY.items():
        prefixes, windows = [], []
        for seed in (0, 1):
            run = f"mdp-{arm}-s{seed}-1221"
            record = json.loads((root / f"{run}-{step}.json").read_text())
            assert record["run"] == run and record["step"] == step
            scores = record["losses"]
            prefixes.append([scores[f"0:{i}"] for i in range(25)])
            windows.append([scores[f"{i}:{i+3}"] for i in range(22)])
        prefix = np.asarray(prefixes).reshape(2, 25, 2, 64)
        window = np.asarray(windows).reshape(2, 22, 2, 64)
        result[name] = []
        for selection in (slice(None), slice(0, 1), slice(1, 2)):
            p = prefix[selection].mean(0)
            result[name].append(summary(p[0], window[selection].mean(0) - p[0], p[3:] - p[:-3]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--windows", type=Path, nargs="+", required=True)
    parser.add_argument("--proxy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = snowball_series(args.prefix, args.windows)
    data["proxy"] = {step: proxy_series(args.proxy, step) for step in (512, 1536, 3072, 5120)}
    template = Path(__file__).with_name("windows.html").read_text()
    assert template.count("__SERIES__") == 1
    args.output.write_text(template.replace("__SERIES__", json.dumps(data, ensure_ascii=False, allow_nan=False)))


if __name__ == "__main__":
    main()
