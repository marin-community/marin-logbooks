"""Paired EvalLite differences by task, bootstrap over tasks. Scores and labels only."""
import glob,collections as c,numpy as np,pyarrow.parquet as pq
D="<workdir>/results-stage2/evallite"; S={}; L={}
for n in("base","answer","problem"):
    t=pq.read_table(glob.glob(f"{D}/{n}/evaluations-*.parquet")[0],columns=["task_id","data_source","score","outcome","error_type"]).to_pylist()
    S[n]={(r["data_source"],r["task_id"]):r["score"] for r in t}; assert len(S[n])==1500
    L[n]=c.Counter((r["outcome"],str(r["error_type"])[:50]) for r in t if "Tool-Use" in r["data_source"])
K=sorted(S["base"]); assert all(sorted(S[n])==K for n in S); rng=np.random.default_rng(0)
for src in ["all"]+sorted({k[0] for k in K}):
    ks=[k for k in K if src in("all",k[0])]; out=[]
    for a,b in(("answer","base"),("problem","base"),("answer","problem")):
        d=np.array([(S[a][k] or 0)-(S[b][k] or 0) for k in ks]); bs=100*d[rng.integers(0,len(d),(5000,len(d)))].mean(1); out.append(f"{a}-{b} {100*d.mean():+.1f} [{np.percentile(bs,2.5):+.1f},{np.percentile(bs,97.5):+.1f}]")
    print(src.split("/")[-1][:30],len(ks)," | ".join(out))
for n in L: print("tool use",n,L[n].most_common(5))
