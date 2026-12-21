# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plot gain, strict counts and paired loss effects from regional summaries."""

import csv
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt

LAYERS = ((0, "#ba4d29"), (12, "#147775"))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def render(folder, run_names, output):
    documents = {}
    for path in sorted(folder.glob("*-fn-*.csv")):
        for row in rows(path):
            key = row["run"], int(row["step"])
            documents.setdefault(key, {})[row["domain"], row["doc"]] = row

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, panels = plt.subplots(1, 3, figsize=(11.2, 3.7), layout="constrained")
    for axis, title in zip(
        panels, ["Latent gain RMS", "Strict neurons (%)", "Muting cost (millinats/token)"], strict=True
    ):
        axis.set_title(title, loc="left", weight="bold", pad=12)
        axis.spines["bottom"].set_color("#c6cdcd")
        axis.spines["left"].set_visible(False)
        axis.grid(axis="y", color="#e1e7e7")
        axis.tick_params(length=0, pad=6)
        axis.set_xlabel("Training step", color="#485858")
    panels[2].axhline(0, color="#9ca7a7", linewidth=1)
    for i, run in enumerate(run_names):
        measurements = rows(folder / f"{run}.csv")
        for layer, color in LAYERS:
            data = [row for row in measurements if int(row["layer"]) == layer]
            steps = [int(row["step"]) for row in data]
            gain = [float(row["gain_rms"]) for row in data]
            strict = [100 * int(row["strict001"]) / int(row["neurons"]) for row in data]
            style = dict(color=color, marker=["o", "s"][i], markersize=4, lw=1.8, ls=["-", "--"][i])
            panels[0].plot(steps, gain, label=f"L{layer} · seed {i}", **style)
            panels[1].plot(steps, strict, **style)
            measured = [step for step in steps if (run, step) in documents]
            effect, halfwidth = [], []
            for step in measured:
                pairs = documents[run, step]
                assert len(pairs) == 64
                arm = "l0" if layer == 0 else "middle"
                values = [1000 * (float(r[arm]) - float(r["base"])) for r in pairs.values()]
                effect.append(mean(values))
                halfwidth.append(1.96 * stdev(values) / len(values) ** 0.5)
            panels[2].errorbar(measured, effect, yerr=halfwidth, capsize=3, **style)
    panels[0].legend(frameon=False, fontsize=9, loc="center right")
    fig.savefig(output, dpi=160, facecolor="white")


if __name__ == "__main__":
    render(Path(sys.argv[1]), sys.argv[2:4], sys.argv[4])
