import sys
import math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = [("GPQA Diamond",30,.5667,.3667),("LiveCodeBench",30,.7000,.5333),("LongBench v2",100,.37,.31),("PDBThink",30,.1833,.1333),
        ("IMO-ProofBench",30,.2381,.1952),("PHYSICS-Verified",30,.4667,.4333),("SuperGPQA",30,.3333,.3000),("MRCR",30,.2617,.2668),
        ("GenomeQA",100,.25,.38),("ARC-AGI-2",60,0,0)]
rows.sort(key=lambda r: r[2]-r[3], reverse=True)
fig, ax = plt.subplots(figsize=(8,5.2))
y = range(len(rows))
for i,(n,k,a,m) in enumerate(rows):
    d = a-m; se = math.sqrt(a*(1-a)/k + m*(1-m)/k)
    ax.errorbar(d, i, xerr=1.96*se, fmt="o", color="#2a6fdb" if d>=0 else "#d1495b", ecolor="#999", capsize=3)
    ax.text(0.62, i, f"Adam {a:.2f} · MuonH {m:.2f}  (n={k})", va="center", fontsize=8.5, color="#333")
ax.axvline(0, color="#444", lw=1)
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlim(-0.6, 1.35); ax.set_xticks([-0.4,-0.2,0,0.2,0.4]); ax.set_xticklabels(["−0.4","−0.2","0","+0.2","+0.4"])
ax.set_xlabel("Adam − MuonH score (95% interval, items treated as independent)")
ax.set_title("Exp7 SFT step 1679 on the 2026-11-30 mini: Adam vs MuonH expert weights", fontsize=10.5)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=150)
