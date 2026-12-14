import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = json.load(open("rl_hist.json"))
C = {"adam": "#2a78d6", "muonh": "#eb6834"}; N = {"adam": "Adam expert weights", "muonh": "MuonH expert weights"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for arm in ("muonh", "adam"):
    e = d[arm]["eval/all/pass_at_1"]; ax[0].plot([x[0] for x in e], [x[1] for x in e], "o-", color=C[arm], lw=2, label=N[arm])
    ax[0].annotate(f"{e[-1][1]:.2f}", (e[-1][0], e[-1][1]), textcoords="offset points", xytext=(6, -3), color=C[arm], fontsize=10)
    t = d[arm]["reward/avg_pass_at_4"]; xs = [x[0] for x in t]; ys = [x[1] for x in t]
    w = 10; sm = [sum(ys[max(0, i - w + 1): i + 1]) / len(ys[max(0, i - w + 1): i + 1]) for i in range(len(ys))]
    ax[1].plot(xs, sm, color=C[arm], lw=2, label=N[arm])
    print(arm, "eval:", [(x[0], round(x[1], 2)) for x in e]); print(arm, "train pass@4 first10/last10:", round(sum(ys[:10]) / 10, 3), round(sum(ys[-10:]) / 10, 3), "n", len(ys))
ax[0].set_title("EvalLite pass@1 (100 held-out tasks, greedy)"); ax[0].set_xlabel("RL update"); ax[0].set_ylim(0.5, 0.9); ax[0].legend(frameon=False, loc="lower right")
ax[1].set_title("Training pass@4 (10-update rolling mean)"); ax[1].set_xlabel("RL update"); ax[1].legend(frameon=False, loc="lower right")
for a in ax: a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Exp7 SFT → 100 RL updates (train-long-rno2a)", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=140); print("wrote", sys.argv[1])
