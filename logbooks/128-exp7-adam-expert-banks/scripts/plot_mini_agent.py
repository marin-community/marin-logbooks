import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# (name, items, adam, muonh) rewards from the marin-2026-11-30 mini agent half.
D = {"SFT step 1679": [("ds-1000", 40, .250, .250), ("ot-tblite", 18, .2778, .2778), ("swebench-multilingual", 8, .500, .500),
                       ("tb2", 18, .1111, .0), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)],
     "After RL (Adam update 80, MuonH update 90)": [("ds-1000", 40, .425, .425), ("ot-tblite", 18, .3333, .3889), ("swebench-multilingual", 8, .375, .375),
                       ("tb2", 18, .1667, .0556), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)]}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for a, (title, R) in zip(ax, D.items()):
    y = list(range(len(R)))[::-1]
    for yi, (n, k, ad, mu) in zip(y, R):
        a.barh(yi + .18, ad, height=.34, color="#2a78d6", label="Adam expert weights" if yi == y[0] else None)
        a.barh(yi - .18, mu, height=.34, color="#eb6834", label="MuonH expert weights" if yi == y[0] else None)
        a.text(ad + .008, yi + .18, f"{round(ad * k)}/{k}", va="center", fontsize=8.5, color="#2a78d6")
        a.text(mu + .008, yi - .18, f"{round(mu * k)}/{k}", va="center", fontsize=8.5, color="#eb6834")
    a.set_yticks(y); a.set_yticklabels([f"{r[0]}  (n={r[1]})" for r in R]); a.set_xlim(0, .62); a.set_xlabel("reward (fraction solved)")
    a.set_title(title, fontsize=11); a.grid(axis="x", alpha=.25); a.spines[["top", "right"]].set_visible(False)
    print(title, "adam mean", round(sum(r[2] for r in R) / 6, 3), "muonh mean", round(sum(r[3] for r in R) / 6, 3), "solved", sum(round(r[2]*r[1]) for r in R), sum(round(r[3]*r[1]) for r in R), "of", sum(r[1] for r in R))
ax[0].legend(frameon=False, loc="lower right")
fig.suptitle("Mini (marin-2026-11-30) agent evaluations — Exp7 Adam vs MuonH expert weights", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=140)
