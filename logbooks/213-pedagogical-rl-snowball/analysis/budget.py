"""Accuracy if replies longer than a budget count as wrong. Usage: budget.py EVAL_DIR BASE NAME. Labels and lengths only."""
import json,sys,numpy as np
d,b,a=sys.argv[1:4]; R={n:json.load(open(f"{d}/{n}.json")) for n in(b,a)}; rng=np.random.default_rng(0)
for mode in("nothink","think"):
    X={n:[r for r in R[n] if r["arm"]==mode] for n in R}; ts=sorted({r["task"] for r in X[b]})
    print(f"\n{mode}: tasks solved at least once", {n:len({r['task'] for r in X[n] if r['gold']}) for n in X},"| solved by "+a+" only",len({r['task'] for r in X[a] if r['gold']}-{r['task'] for r in X[b] if r['gold']}))
    print(" length p10/p50/p90/max",{n:np.percentile([r['n'] for r in X[n]],[10,50,90,100]).astype(int).tolist() for n in X})
    for B in(1000,2000,4000,8000,16000,32001):
        m={n:np.array([np.mean([bool(r["gold"]) and r["n"]<=B for r in X[n] if r["task"]==t]) for t in ts]) for n in X}; df=m[a]-m[b]
        bs=df[rng.integers(0,len(ts),(10000,len(ts)))].mean(1); lo,hi=np.percentile(bs,[2.5,97.5])*100
        print(f" budget {B:>5}: {b} {m[b].mean()*100:.1f}%  {a} {m[a].mean()*100:.1f}%  diff {df.mean()*100:+.1f} [{lo:+.1f}, {hi:+.1f}]")
