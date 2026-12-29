import json,random,collections as c,numpy as np
R=json.load(open("<workdir>/results-nothink/rows.json")); random.seed(0)
pr=lambda x,y:(x>y)+.5*(x==y)
for a in("nt","cut"):
    for ch in("think","visible","nothink"):
        g=c.defaultdict(list); b=c.defaultdict(list)
        for r in R:
            if ch not in r: continue
            if r["arm"]==a and r["gold"]: g[r["task"]].append(r)
            if r["arm"]==a+"_wrong" and r["wrong"]: b[r["task"]].append(r)
        o=[]
        for q in("G15","G05","W15"):
            A=[z[ch][q] for v in g.values() for z in v]; B=[z[ch][q] for v in b.values() for z in v]
            pair=[np.mean([pr(x[ch][q],y[ch][q]) for x in g[t] for y in b[t]]) for t in b if t in g]
            bs=sorted(np.mean(random.choices(pair,k=len(pair))) for _ in range(3000)); o.append(f"{q}: med {np.median(A):.3g} vs {np.median(B):.3g} AUC {np.mean([pr(x,y) for x in A for y in B]):.2f} same-task {np.mean(pair):.2f} [{bs[75]:.2f},{bs[2924]:.2f}] n={len(pair)}")
        print(a,ch,"correct",sum(map(len,g.values())),"copied",sum(map(len,b.values())),"|"," | ".join(o))
for a in("nt","cut"):
    G=[r for r in R if r["arm"]==a and r["gold"]]; W=[r for r in R if r["arm"]==a+"_wrong" and r["wrong"]]; print(a,"lesson tokens correct/copied",np.median([r["vis"] for r in G]),np.median([r["vis"] for r in W]))
# matched tasks: finish and accept rates
w={r["task"] for r in R if r["arm"]=="nt_wrong"}
for a in("nt","cut"):
    q=[r for r in R if r["arm"]==a and r["task"] in w]; v=[r for r in R if r["arm"]==a+"_wrong"]; print(a,"same 64 tasks: gives right answer",round(np.mean([r["gold"] for r in q]),3),"gives wrong answer",round(np.mean([r["wrong"] for r in v]),3))
