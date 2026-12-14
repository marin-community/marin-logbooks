import sys, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# (name, items, adam, muonh); FrontierScience Research is rubric points / 10.
R = [("FACTS Grounding v2", 30, .467, .500), ("GPQA Diamond", 30, .600, .567), ("LiveCodeBench", 30, .700, .567),
     ("FrontierScience Olympiad", 30, .367, .133), ("LongBench v2", 100, .440, .460), ("FrontierScience Research (pts/10)", 20, .276, .2625),
     ("PDBThink", 30, .216, .122), ("IMO-ProofBench", 30, .152, .152), ("PHYSICS-Verified", 30, .467, .367),
     ("SuperGPQA", 30, .267, .433), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .500, .400), ("MultiChallenge", 30, .133, .200),
     ("SimpleQA Verified", 30, .067, .100), ("MRCR", 30, .348, .253), ("IFBench", 100, .520, .440), ("GenomeQA", 100, .340, .290)]
R = sorted(R, key=lambda r: r[2] - r[3])
fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.25, 1]}, sharey=True)
y = range(len(R))
for i, (n, k, a, m) in enumerate(R):
    ax[0].plot([m, a], [i, i], color="#bbb", lw=2, zorder=1)
    d = a - m; se = math.sqrt(a * (1 - a) / k + m * (1 - m) / k)
    ax[1].barh(i, d, color="#2a78d6" if d > 0 else "#eb6834" if d < 0 else "#999", height=.6)
    ax[1].errorbar(d, i, xerr=1.96 * se, color="#333", lw=1, capsize=2)
ax[0].scatter([r[3] for r in R], y, color="#eb6834", s=45, zorder=2, label="MuonH expert weights")
ax[0].scatter([r[2] for r in R], y, color="#2a78d6", s=45, zorder=2, label="Adam expert weights")
ax[0].set_yticks(list(y)); ax[0].set_yticklabels([f"{r[0]}  (n={r[1]})" for r in R]); ax[0].set_xlabel("score"); ax[0].set_xlim(-.02, .8)
ax[0].legend(frameon=False, loc="lower right"); ax[0].set_title("Score")
ax[1].axvline(0, color="#333", lw=.8); ax[1].set_xlabel("Adam − MuonH (bars: 95% interval, items independent)"); ax[1].set_title("Difference")
for a in ax: a.grid(axis="x", alpha=.25); a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Mini (marin-2026-11-30) chat evaluations — Exp7 after RL (best checkpoint: Adam update 80, MuonH update 90)", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=140)
print("adam mean", round(sum(r[2] for r in R) / 17, 3), "muonh mean", round(sum(r[3] for r in R) / 17, 3))
