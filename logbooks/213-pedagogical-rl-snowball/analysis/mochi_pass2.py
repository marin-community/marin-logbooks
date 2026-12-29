"""Step 0M pass 2 table. Usage (from wt): mochi_pass2.py SCORES_ROOT OUT_DIR. Automated statistics only."""
import json,sys,math,random,collections as c,numpy as np
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
from experiments.post_training.pedagogical_rl.step0 import Store
root,out=sys.argv[1:3]
if root.startswith("s3://"):
    from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
X={x["key"]:x for x in Store(root).read("scores")}; R=json.load(open(out+"/rows.json"))
def lme(v,b): v=b*np.asarray(v); m=v.max(); return math.exp(-(m+math.log(np.exp(v-m).mean()))/b)
short=0
for r in R:
    for ch,a in(("think",1),("visible",2)):
        x=X.get(f"{r['key']}|{ch}")
        if not x: continue
        lp=np.array(x["logprob"][a:-1]); d=np.array(x["top_logprob"][a:-1])-lp; s=-lp; assert d.min()>-1e-3
        if len(d)<50: short+=1; continue
        q=np.r_[0,np.cumsum(s)]; r[ch]={"G15":lme(d,1.5),"G05":lme(d,.5),"W15":lme((q[16:]-q[:-16])/16,1.5),"n":len(d),"nll":float(s.mean()),"off5":float((d>5).mean()),"dmax":float(d.max())}
json.dump(R,open(out+"/scored.json","w")); want=sum(r["visible"] is not False and r["stop"] for r in R)*2
print(f"scores {len(X)}, expected {want}, lessons under 50 tokens {short}")
m=lambda v:float(np.median(v)) if len(v) else float("nan")
def table(who,R,a,ch):
    f=[r for r in R if r["arm"]==a and r["gold"] and isinstance(r.get(ch),dict)]
    if not f: return
    g=c.defaultdict(list); [g[r["task"]].append(r[ch]["G05"]) for r in f]; two=[v for v in g.values() if len(v)>1]; q=np.percentile([r[ch]["G05"] for r in f],[10,50,90])
    x=[r[ch] for r in f]; e=lambda k:f"{np.mean([y[k] for y in x]):.3f}" if k in x[0] else "-"
    print(f"| {who} | {a} | {ch} | {len(f)} | {q[1]:.3f} ({q[0]:.3f} to {q[2]:.3f}) | {m([y['G15'] for y in x]):.3g} | {m([y['W15'] for y in x]):.3g} | {np.mean([np.std(v) for v in two]) if two else float('nan'):.3f} ({len(two)}) | {np.std([y['G05'] for y in x]):.3f} | {e('nll')} | {e('off5')} |")
print("| teacher | arm | channel | correct lessons | G05 median (p10 to p90) | G15 | W15 | within-task sd G05 (tasks) | overall sd | mean nll | share d>5 |\n"+"|---"*11+"|")
for a in("short","plain"): [table("Mochi",R,a,ch) for ch in("think","visible")]
B=json.load(open(P+"results-prompt-test/rows.json")); N=json.load(open(P+"results-nothink/rows.json"))
for a in("short","plain"): [table("Snowball",B,a,ch) for ch in("think","visible")]
for a in("nt","cut"): [table("Snowball",N,a,ch) for ch in("think","visible")]
rng=random.Random(0)
for ch in("think","visible"):
    A=c.defaultdict(lambda:([],[])); 
    for k,S in enumerate((R,B)): [A[r["task"]][k].append(r[ch]["G05"]) for r in S if r["arm"]=="short" and r["gold"] and isinstance(r.get(ch),dict)]
    d=[np.mean(x)-np.mean(y) for x,y in A.values() if x and y]
    if d: b=sorted(np.mean(rng.choices(d,k=len(d))) for _ in range(3000)); print(f"G05 Mochi minus Snowball Prompt A, {ch}, same tasks: {np.mean(d):+.3f} [{b[75]:+.3f}, {b[2924]:+.3f}] over {len(d)}")
    f=[r for r in R if r["arm"]=="short" and r["gold"] and isinstance(r.get(ch),dict)]
    rk=lambda v:np.argsort(np.argsort(v)); print(f"rank correlation of G05 with lesson length, {ch}: {np.corrcoef(rk([r[ch]['G05'] for r in f]),rk([r[ch]['n'] for r in f]))[0,1]:+.2f}")
