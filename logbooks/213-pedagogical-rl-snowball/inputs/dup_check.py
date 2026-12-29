"""Stage 2 check 1: near-duplicates between candidate training tasks and the test sets, and inside the candidates. Counts and ids only."""
import json,re,collections as c,pyarrow.parquet as pq
W="fallback-slice/work/"; n=lambda s:re.sub(r"[^a-z0-9]","",s.lower())
held={r["task_id"]:r for r in map(json.loads,open("fallback-slice/tasks.jsonl"))}
S={x["task_id"]:x for x in json.load(open(W+"agg.json")) if x["family"]=="polaris"}; M=c.defaultdict(dict)
for l in open(W+"mochi_polaris.jsonl"): r=json.loads(l); M[r["t"]][r["rid"]]=r
spec={}
for r in pq.read_table(W+"stem_train.parquet",columns=["task_spec","family"],filters=[("family","==","polaris")])["task_spec"].to_pylist(): s=json.loads(r); spec[s["id"]]=s
def good(v): k=sum(o for o,_,_ in v); w=c.Counter(str(e) for o,s,e in v if not o and s!="length" and e is not None); return k>=2 and k>max(w.values(),default=0)
rate=lambda v:sum(o for o,_,_ in v)/len(v)
s={t:[(a["ok"],a["stop"],a["ex"]) for a in x["ans"]] for t,x in S.items()}; m={t:[(r["ok"],r["stop"],r["ex"]) for r in v.values()] for t,v in M.items()}
cand=[];why=c.Counter()
for t in sorted((set(s)|set(m))-set(held)):
    if not(good(s.get(t,[])) or good(m.get(t,[]))): continue
    if (rate(s[t]) if t in s else rate(m[t]))>.625: continue
    why["key supported, pass rate <= 62.5%"]+=1
    if t in s and 0<rate(s[t])<=.4: why["dropped: in the earlier low-pass set, rejected on reading or screen"]+=1; continue
    if t not in spec: why["dropped: task text not in the STEM set"]+=1; continue
    cand.append(t)
print(dict(why),"left",len(cand),"measured on Snowball",sum(t in s for t in cand))
from datasets import Dataset; import glob
T={"polaris127":[(t,n(r["problem"].split("\n\nPut your final")[0])) for t,r in held.items()]}
for k,f in(("evallite100","evallite_validation"),("evallite1500","evallite_full_validation")): T[k]=[(json.loads(r)["id"],n(" ".join(str(e.get("content")) for e in json.loads(r)["context"]["events"]))) for r in pq.read_table(W+f+".parquet",columns=["task_spec"])["task_spec"].to_pylist()]
for k,g in(("math500","HuggingFaceH4___math-500"),("aime24","HuggingFaceH4___aime_2024"),("aime25","math-ai___aime25")):
    d=Dataset.from_file(glob.glob(f"{W}hf/{g}/default/0.0.0/*/*.arrow")[0]); q=[x for x in d.column_names if x.lower() in("problem","question")][0]; T[k]=[(str(i),n(x)) for i,x in enumerate(d[q])]
C=[(t,n(spec[t]["context"]["events"][0]["content"])) for t in cand]
def sh(t,k): return {t[i:i+k] for i in range(max(1,len(t)-k+1))}
drop={}
for k in(40,20):
    for name,Q in T.items():
        inv=c.defaultdict(set); [inv[g].add(j) for j,(_,x) in enumerate(Q) for g in sh(x,k)]; hit=[]
        for t,x in C:
            g=sh(x,k); cnt=c.Counter(j for h in g for j in inv.get(h,())); 
            if cnt: j,v=cnt.most_common(1)[0]; f=max(v/len(g),v/len(sh(Q[j][1],k))); hit.append((round(f,2),t,Q[j][0]))
        hit.sort(reverse=True); big=[h for h in hit if h[0]>=.5]; mid=[h for h in hit if .3<=h[0]<.5]
        print(f"{name} pieces of {k}: >=.5 {len(big)}, .3-.5 {len(mid)}, top {[h[0] for h in hit[:4]]}"); 
        for h in big: drop[h[1]]=(name,h[2],h[0])
        if name=="polaris127" or name=="evallite100": [print("  ",h[0],spec[h[1]]["context"]["events"][0]["content"][:160].replace("\n"," "),"\n       TEST:",(held[h[2]]["problem"][:160].replace("\n"," ") if h[2] in held else h[2])) for h in (big+mid)[:8]]
inv={};dup=0
for t,x in C:
    if x in inv: dup+=1
    inv[x]=t
print("flagged for removal",len(drop),"exact repeats inside candidates",dup,"final",len(cand)-len(set(drop)))
json.dump([dict(task_id=t,snowball=rate(s[t]) if t in s else None,mochi=rate(m[t]) if t in m else None) for t in cand if t not in drop],open("work/stage2-candidates.json","w"))
