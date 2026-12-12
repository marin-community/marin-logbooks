"""Plot Exp7 SFT train and eval loss for the MuonH-bank baseline and the Adam-bank variant."""

import sys

import matplotlib
import wandb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    # (label, W&B path, color)
    ("MuonH expert banks (Exp7)", "marin-community/marin-long-loop/exp7-262k-32node-2026.12.04-8d8d268fc3b9", "#257de0"),
    ("Adam expert banks", "marin-community/marin-long-loop/exp7-adam-banks-262k-32node-2026.12.04-fab83829a549", "#f47230"),
]
EVAL_KEYS = [("eval/loss", "eval/loss (token-weighted)"), ("eval/sft/macro_loss", "macro_loss (mean over sources)")]
WINDOW = 20
INK, MUTED, GRID = "#191919", "#666666", "#e6e8eb"


def series(run, key: str) -> dict[int, float]:
    return {
        int(r["_step"]): float(r[key])
        for r in run.scan_history(keys=["_step", key])
        if r.get(key) is not None
    }


def rolling_mean(values: list[float]) -> list[float]:
    return [sum(values[max(0, i - WINDOW + 1) : i + 1]) / len(values[max(0, i - WINDOW + 1) : i + 1]) for i in range(len(values))]


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_xlabel("optimizer update", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def main(png_path: str) -> None:
    api = wandb.Api(timeout=120)
    data = {}
    for label, path, _ in RUNS:
        run = api.run(path)
        data[label] = {"train": series(run, "train/loss"), **{k: series(run, k) for k, _ in EVAL_KEYS}}

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), dpi=150, gridspec_kw={"width_ratios": [2.2, 1, 1]})
    adam_last = max(data[RUNS[1][0]]["train"])
    for label, _, color in RUNS:
        train = data[label]["train"]
        steps = sorted(train)
        values = [train[s] for s in steps]
        smooth = rolling_mean(values)
        axes[0].plot(steps, values, color=color, linewidth=0.7, alpha=0.2)
        axes[0].plot(steps, smooth, color=color, linewidth=2, label=label)
        axes[0].annotate(f"{smooth[-1]:.3f} @ {steps[-1]}", xy=(steps[-1], smooth[-1]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8.5, color=INK)
        for ax, (key, _) in zip(axes[1:], EVAL_KEYS):
            ev = data[label][key]
            es = sorted(ev)
            ax.plot(es, [ev[s] for s in es], color=color, linewidth=2, marker="o", markersize=6, label=label)
            for s in es:
                ax.annotate(f"{ev[s]:.3f}", xy=(s, ev[s]), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=8, color=color)
        print(label, "train last", steps[-1], f"{smooth[-1]:.4f}",
              {k: {s: round(v, 4) for s, v in sorted(data[label][k].items())} for k, _ in EVAL_KEYS})

    style(axes[0], f"Train loss (faint: per update, bold: {WINDOW}-update mean)", "train loss")
    axes[0].axvline(adam_last, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_xlim(0, 1780)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    for ax, (_, title) in zip(axes[1:], EVAL_KEYS):
        style(ax, f"Held-out {title}", "eval loss")
        ax.set_xlim(300, 1780)
    fig.suptitle("Exp7 Snowball SFT on V10.1: MuonH vs Adam on the routed expert banks", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(png_path)
    print("wrote", png_path)


if __name__ == "__main__":
    main(sys.argv[1])
