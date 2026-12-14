import sys, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# (name, items, adam, muonh); FrontierScience Research is rubric points / 10.
R = [("FACTS Grounding v2", 30, .567, .300), ("GPQA Diamond", 30, .567, .367), ("LiveCodeBench", 30, .700, .533),
     ("FrontierScience Olympiad", 30, .300, .133), ("LongBench v2", 100, .370, .310), ("FrontierScience Research (pts/10)", 20, .238, .186),
     ("PDBThink", 30, .183, .133), ("IMO-ProofBench", 30, .238, .195), ("PHYSICS-Verified", 30, .467, .433),
     ("SuperGPQA", 30, .333, .300), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .400, .400), ("MultiChallenge", 30, .133, .133),
     ("SimpleQA Verified", 30, .100, .100), ("MRCR", 30, .262, .267), ("IFBench", 100, .370, .390), ("GenomeQA", 100, .250, .380)]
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
fig.suptitle("Mini (marin-2026-11-30) chat evaluations — Exp7 SFT step 1679", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=140)
print("adam mean", round(sum(r[2] for r in R) / 17, 3), "muonh mean", round(sum(r[3] for r in R) / 17, 3))
