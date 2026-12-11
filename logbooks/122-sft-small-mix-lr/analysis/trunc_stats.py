"""How much of the hero's held-out set the 65K-context ladder scoring keeps, per family and replay set."""
import csv, collections, re, numpy as np
CONTEXT = 65536
z = np.load("herov/heldout_262k.npz", allow_pickle=True)
names = sorted({k.rsplit("/", 1)[0] if "/" in k else k for k in z.keys()})
kept = collections.defaultdict(lambda: [0, 0, 0, 0])  # docs, scored tokens, truncated docs
for r in csv.DictReader(open("herov/scores/h_d1536_base.csv")):
    s = r["set"].replace("|trunc", ""); kept[s][0] += 1; kept[s][1] += int(r["tokens"]); kept[s][2] += r["set"].endswith("|trunc")
print("npz keys sample", list(z.keys())[:6])
tot = collections.defaultdict(int)
for k in z.keys():
    if k.endswith("__seg"): tot[k[:-5].replace("__", "/")] = int((z[k] >= 0).sum())
fam = collections.defaultdict(lambda: [0, 0, 0, 0])
for s, (n, t, nt, _) in sorted(kept.items()):
    g = "sft" if s.startswith("sft/") else "replay"; full = tot.get(s, 0)
    fam[g][0] += n; fam[g][1] += t; fam[g][2] += nt; fam[g][3] += full
    if g == "replay": print(f"{s:40s} docs {n:4d} truncated {nt:3d} scored {t:9d} full {full:9d} kept {t / full if full else float('nan'):.1%}")
for g, (n, t, nt, full) in fam.items(): print(g, "docs", n, "truncated", nt, "scored", t, "full", full, f"kept {t / full if full else float('nan'):.1%}")
