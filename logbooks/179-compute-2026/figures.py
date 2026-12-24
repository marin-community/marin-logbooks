# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plot local aggregates. Run with Python 3.12, Matplotlib 3.11."""

import csv
import datetime as dt
import sys
from pathlib import Path

import matplotlib.pyplot as plt

INK = "#0C2E40"
MUTED = "#4B6779"
PALE = "#E6EDF1"
GREEN = "#00796C"
BLUE = "#4058BF"


def canvas(title: str, subtitle: str, height: float):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(0.045, 0.935, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.045, 0.935 - 0.45 / height, subtitle, fontsize=13, color=MUTED, va="top")
    return fig


def monthly(folder: Path) -> None:
    with (folder / "months.csv").open() as src:
        rows = [r for r in csv.DictReader(src) if r["months"] != "Total"]
    fig = canvas(
        "When Marin’s public training runs used each device",
        "Estimated device-hours, in thousands. Each row has its own scale. December ends on the 23rd.",
        7.2,
    )
    for i, (device, label, color) in enumerate(
        [("v4", "TPU v4", GREEN), ("v5", "TPU v5", GREEN), ("GB200", "GB200", BLUE), ("H100", "H100", BLUE)]
    ):
        values = [float(r.get(device, 0)) / 1000 for r in rows]
        base = 0.665 - i * 0.178
        ax = fig.add_axes([0.172, base, 0.798, 0.124])
        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(0, max(values) * 1.32)
        ax.axis("off")
        ax.axhline(0, color="#ADC1CB", lw=1)
        fig.text(0.045, base + 0.036, label, weight="bold", fontsize=15, color=INK)
        for j, n in enumerate(values):
            ax.bar(j, n, width=0.72, color=color)
            fmt = f"{n:,.0f}" if n >= 1 else ("<1" if n > 0 else "–")
            ax.text(j, n + max(values) * 0.06, fmt, ha="center", color=INK if n else MUTED, fontsize=11.5)
            if i == 3:
                ax.text(
                    j,
                    -max(values) * 0.34,
                    dt.date(2026, j + 1, 1).strftime("%b"),
                    ha="center",
                    color=MUTED,
                    fontsize=11.5,
                )
    fig.text(
        0.045,
        0.035,
        "W&B run summaries  /  A dash means no eligible records. Other hardware and separate campaign ledgers are omitted.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(folder / "months.png", dpi=160)
    plt.close(fig)


def activity(folder: Path) -> None:
    fig = canvas(
        "GB200 activity was lower in November than in September",
        "Average GPU utilization and tensor activity during covered intervals. Weekly starting dates in 2026.",
        5.4,
    )
    records = [s.split() for s in (folder / "capacity.txt").read_text().splitlines() if " GB200 " in s]
    assert len(records) == 13
    ax = fig.add_axes([0.09, 0.21, 0.87, 0.54])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.5, 12.5)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(range(len(records)), labels=[dt.date.fromisoformat(r[0]).strftime("%b %-d") for r in records])
    ax.tick_params(length=0, pad=8, labelcolor=MUTED, labelsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=PALE)
    ax.axvspan(3.5, 8.5, color="#F2F5F7")
    ax.text(6, 52, "No activity data in these reports", fontsize=12, color=MUTED, ha="center")
    ax.text(6, 39, "Oct 5 – Nov 8", fontsize=11, color=MUTED, ha="center")
    for i, row in enumerate(records):
        if len(row) == 4:
            continue
        for pos, col, color in [(i - 0.175, 5, BLUE), (i + 0.175, 4, GREEN)]:
            v = int(row[col])
            ax.bar(pos, v, width=0.32, color=color)
            ax.text(pos, v + 2, str(v), ha="center", fontsize=10, color=color, weight="bold")
    fig.text(0.09, 0.78, "■  GPU utilization", color=BLUE, fontsize=12, weight="bold")
    fig.text(0.28, 0.78, "■  Tensor activity", color=GREEN, fontsize=12, weight="bold")
    fig.text(
        0.045,
        0.048,
        "Marin weekly summaries  /  GB200 telemetry covered 65% in the first week and 100% in the other seven observed weeks.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(folder / "activity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    activity(target)
    monthly(target)
