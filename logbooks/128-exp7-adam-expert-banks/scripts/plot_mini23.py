"""Plot all 23 mini evaluations (17 chat, 6 agent) for Adam vs MuonH expert weights at one stage."""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADAM, MUONH = "#2a78d6", "#eb6834"
# (name, items, adam, muonh); FrontierScience Research is rubric points / 10.
CHAT = {
    "sft": [("FACTS Grounding v2", 30, .567, .300), ("GPQA Diamond", 30, .567, .367), ("LiveCodeBench", 30, .700, .533),
            ("FrontierScience Olympiad", 30, .300, .133), ("LongBench v2", 100, .370, .310), ("FrontierScience Research (pts/10)", 20, .238, .186),
            ("PDBThink", 30, .183, .133), ("IMO-ProofBench", 30, .238, .195), ("PHYSICS-Verified", 30, .467, .433),
            ("SuperGPQA", 30, .333, .300), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .400, .400), ("MultiChallenge", 30, .133, .133),
            ("SimpleQA Verified", 30, .100, .100), ("MRCR", 30, .262, .267), ("IFBench", 100, .370, .390), ("GenomeQA", 100, .250, .380)],
    "rl": [("FACTS Grounding v2", 30, .467, .500), ("GPQA Diamond", 30, .600, .567), ("LiveCodeBench", 30, .700, .567),
           ("FrontierScience Olympiad", 30, .367, .133), ("LongBench v2", 100, .440, .460), ("FrontierScience Research (pts/10)", 20, .276, .2625),
           ("PDBThink", 30, .216, .122), ("IMO-ProofBench", 30, .152, .152), ("PHYSICS-Verified", 30, .467, .367),
           ("SuperGPQA", 30, .267, .433), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .500, .400), ("MultiChallenge", 30, .133, .200),
           ("SimpleQA Verified", 30, .067, .100), ("MRCR", 30, .348, .253), ("IFBench", 100, .520, .440), ("GenomeQA", 100, .340, .290)],
}
AGENT = {
    "sft": [("ds-1000", 40, 10 / 40, 10 / 40), ("ot-tblite", 18, 5 / 18, 5 / 18), ("swebench-multilingual", 8, 4 / 8, 4 / 8),
            ("tb2", 18, 2 / 18, 0), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)],
    "rl": [("ds-1000", 40, 17 / 40, 17 / 40), ("ot-tblite", 18, 6 / 18, 7 / 18), ("swebench-multilingual", 8, 3 / 8, 3 / 8),
           ("tb2", 18, 3 / 18, 1 / 18), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)],
}
TITLE = {"sft": "Exp7 SFT step 1679", "rl": "Exp7 after RL (best checkpoint: Adam update 80, MuonH update 90)"}

stage, out = sys.argv[1], sys.argv[2]
chat = sorted(CHAT[stage], key=lambda r: r[2] - r[3])
agent = sorted(AGENT[stage], key=lambda r: r[2] - r[3])
fig, ax = plt.subplots(2, 2, figsize=(12, 8.2), sharey="row", sharex="col",
                       gridspec_kw={"width_ratios": [1.25, 1], "height_ratios": [len(chat), len(agent)], "hspace": .16})
for row, (rows, label) in enumerate([(chat, "Chat evaluations (17)"), (agent, "Agent evaluations (6)")]):
    left, right = ax[row]
    y = range(len(rows))
    for i, (_, k, a, m) in enumerate(rows):
        left.plot([m, a], [i, i], color="#bbb", lw=2, zorder=1)
        d = a - m
        se = math.sqrt(a * (1 - a) / k + m * (1 - m) / k)
        right.barh(i, d, color=ADAM if d > 0 else MUONH if d < 0 else "#999", height=.6)
        right.errorbar(d, i, xerr=1.96 * se, color="#333", lw=1, capsize=2)
    # MuonH is a larger open ring so it stays visible when the two scores are equal.
    left.scatter([r[3] for r in rows], y, facecolors="none", edgecolors=MUONH, linewidths=2.2, s=130, zorder=3, label="MuonH expert weights")
    left.scatter([r[2] for r in rows], y, color=ADAM, s=40, zorder=2, label="Adam expert weights")
    left.set_yticks(list(y))
    left.set_yticklabels([f"{r[0]}  (n={r[1]})" for r in rows])
    left.set_xlim(-.02, .8)
    left.set_ylim(-.7, len(rows) - .3)
    left.set_ylabel(label, fontsize=10)
    right.axvline(0, color="#333", lw=.8)
    for a in (left, right):
        a.grid(axis="x", alpha=.25)
        a.spines[["top", "right"]].set_visible(False)
ax[0][0].set_title("Score")
ax[0][1].set_title("Difference")
ax[0][0].legend(frameon=False, loc="lower right")
ax[1][0].set_xlabel("score (chat) / fraction of tasks solved (agent)")
ax[1][1].set_xlabel("Adam − MuonH (bars: 95% interval, items independent)")
fig.suptitle(f"Mini (marin-2026-11-30), all 23 evaluations — {TITLE[stage]}", fontsize=12, y=.985)
fig.subplots_adjust(left=.27, right=.985, top=.92, bottom=.07, wspace=.06)
fig.savefig(out, dpi=140)
allr = chat + agent
mean = lambda rs, j: round(sum(r[j] for r in rs) / len(rs), 3)
print(stage, "chat", mean(chat, 2), mean(chat, 3), "agent", mean(agent, 2), mean(agent, 3), "all23", mean(allr, 2), mean(allr, 3),
      "ahead/level/behind", sum(r[2] - r[3] > 1e-9 for r in allr), sum(abs(r[2] - r[3]) <= 1e-9 for r in allr), sum(r[3] - r[2] > 1e-9 for r in allr))
