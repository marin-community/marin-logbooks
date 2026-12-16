"""Plot Exp7 SFT train loss against held-out loss with identity-data excluded, for both expert-weight arms."""
import json
import sys

import matplotlib
import wandb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [("adam", "Adam expert weights", "marin-community/marin-long-loop/exp7-adam-banks-262k-32node-2026.12.04-fab83829a549", "#2a78d6"),
        ("muonh", "MuonH expert weights", "marin-community/marin-long-loop/exp7-262k-32node-2026.12.04-8d8d268fc3b9", "#eb6834")]
SOURCES = ["competitive_programming_v2", "science_v2", "agenttrove", "finance_v1", "math_v3", "math_proofs_v1", "identity-data"]
WINDOW = 50

held = json.load(open(sys.argv[1]))["runs"]
api = wandb.Api(timeout=120)
fig, ax = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw={"width_ratios": [1.45, 1, 1.05]})
for arm, label, path, color in RUNS:
    train = {int(r["_step"]): float(r["train/loss"]) for r in api.run(path).scan_history(keys=["_step", "train/loss"])}
    ts = sorted(train)
    vals = [train[s] for s in ts]
    sm = [sum(vals[max(0, i - WINDOW + 1): i + 1]) / len(vals[max(0, i - WINDOW + 1): i + 1]) for i in range(len(ts))]
    es = sorted(int(s) for s in held[arm])
    h = {s: held[arm][str(s)] for s in es}
    ax[0].plot(ts, vals, color=color, lw=.6, alpha=.15)
    ax[0].plot(ts, sm, color=color, lw=2, label=f"{label} — train")
    ax[0].plot(es, [h[s]["micro_no_identity"] for s in es], color=color, lw=2, ls="--", marker="o", ms=7, mfc="white", mew=2, label=f"{label} — held-out")
    ax[1].plot(es, [h[s]["macro_no_identity"] for s in es], color=color, lw=2, marker="o", ms=7, label=f"{label} — without identity-data")
    ax[1].plot(es, [h[s]["macro"] for s in es], color=color, lw=1.2, ls=":", marker="o", ms=4, alpha=.7, label=f"{label} — all 7 sources")
    for s in es:
        other = held["muonh" if arm == "adam" else "adam"][str(s)]
        for a, key in ((ax[0], "micro_no_identity"), (ax[1], "macro_no_identity")):
            above = (h[s][key], arm) > (other[key], "muonh" if arm == "adam" else "adam")
            a.annotate(f"{h[s][key]:.3f}", xy=(s, h[s][key]), xytext=(0, 9 if above else -16), textcoords="offset points", ha="center", fontsize=8.5, color=color)
    last = h[es[-1]]
    off = .19 if arm == "adam" else -.19
    ys = [len(SOURCES) - 1 - i + off for i in range(len(SOURCES))]
    ax[2].barh(ys, [last[k] for k in SOURCES], height=.36, color=color, label=label)
    for y, k in zip(ys, SOURCES):
        ax[2].text(last[k] + .008, y, f"{last[k]:.3f}", va="center", fontsize=8.5, color=color)
ax[0].set_ylim(.38, 1.0)
ax[0].set_title(f"Token-weighted loss: train (solid, mean of last {WINDOW} updates)\nand held-out without identity-data (dashed)", fontsize=10.5, loc="left")
ax[0].set_ylabel("loss per token")
ax[1].set_title("Held-out macro loss (mean over sources)", fontsize=10.5, loc="left")
ax[1].set_ylabel("loss")
ax[1].set_ylim(.38, .56)
ax[2].set_title("Held-out loss by source, step 1679", fontsize=10.5, loc="left")
ax[2].set_yticks(range(len(SOURCES)))
ax[2].set_yticklabels(SOURCES[::-1])
ax[2].set_xlim(0, .9)
ax[2].set_xlabel("loss")
for a in ax[:2]:
    a.set_xlabel("optimizer update")
for a in ax:
    a.grid(alpha=.25)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=8.5, loc="upper left" if a is ax[1] else "best")
fig.suptitle("Exp7 Snowball SFT — train vs held-out loss, Adam vs MuonH expert weights", fontsize=12)
fig.subplots_adjust(left=.045, right=.99, top=.84, bottom=.1, wspace=.0)
for a, w in ((ax[1], .06), (ax[2], .15)):
    b = a.get_position()
    a.set_position([b.x0 + w, b.y0, b.width - w, b.height])
fig.savefig(sys.argv[2], dpi=140)
