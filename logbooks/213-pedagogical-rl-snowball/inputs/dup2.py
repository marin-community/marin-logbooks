"""Paraphrase check: IDF-weighted word and number overlap. Prints problem statements only."""
import json,re,math,collections as c,pyarrow.parquet as pq,glob
from datasets import Dataset
W="fallback-slice/work/"; cand=[r["task_id"] for r in json.load(open("work/stage2-candidates.json"))]
spec={}
for r in pq.read_table(W+"stem_train.parquet",columns=["task_spec","family"],filters=[("family","==","polaris")])["task_spec"].to_pylist(): s=json.loads(r); spec[s["id"]]=s
ST=set("the a an of is are to in and that for on with be by at as it if from this find given what how many let which its each value determine such number there left right frac text mathrm".split())
tk=lambda s:c.Counter(w for w in re.findall(r"[a-z]{3,}|\d+",re.sub(r"\\[a-z]+"," ",s.lower())) if w not in ST)
A={t:spec[t]["context"]["events"][0]["content"] for t in cand}; ans={t:str(spec[t]["grader"]["parameters"]["expected"]) for t in cand}
B={}
for l in open("fallback-slice/tasks.jsonl"): r=json.loads(l); B["P127",r["task_id"]]=(r["problem"].split("\n\nPut your final")[0],str(r["answer"]))
for k,f in(("EL100","evallite_validation"),("EL1500","evallite_full_validation")):
    for r in pq.read_table(W+f+".parquet",columns=["task_spec"])["task_spec"].to_pylist(): s=json.loads(r); p=s["grader"].get("parameters") or {}; B[k,s["id"]]=(" ".join(str(e.get("content")) for e in s["context"]["events"]),str(p.get("expected") if isinstance(p,dict) else ""))
for k,g in(("M500","HuggingFaceH4___math-500"),("A24","HuggingFaceH4___aime_2024"),("A25","math-ai___aime25")):
    d=Dataset.from_file(glob.glob(f"{W}hf/{g}/default/0.0.0/*/*.arrow")[0]); q=[x for x in d.column_names if x.lower() in("problem","question")][0]
    for i,r in enumerate(d): B[k,i]=(r[q],str(r.get("answer")))
TA={t:tk(x) for t,x in A.items()}; TB={k:tk(x) for k,(x,_) in B.items()}; df=c.Counter(w for v in[*TA.values(),*TB.values()] for w in v); N=len(TA)+len(TB); idf={w:math.log(N/d) for w,d in df.items()}
vec=lambda v:{w:idf[w] for w in v}
VA={t:vec(v) for t,v in TA.items()}; VB={k:vec(v) for k,v in TB.items()}; nm=lambda v:math.sqrt(sum(x*x for x in v.values())) or 1
inv=c.defaultdict(list); [inv[w].append((k,x)) for k,v in VB.items() for w,x in v.items() if df[w]<400]; NB={k:nm(v) for k,v in VB.items()}
na=lambda s:re.sub(r"[\s$\\{}]","",s)
P=[]
for t,v in VA.items():
    sc=c.Counter()
    for w,x in v.items():
        for k,y in inv.get(w,()): sc[k]+=x*y
    for k,z in sc.most_common(3): P.append((z/nm(v)/NB[k],na(ans[t])==na(B[k][1]),t,k))
P.sort(key=lambda r:-r[0]); json.dump([[round(a,3),b,t,list(k)] for a,b,t,k in P if a>=.3],open("work/dup2.json","w"))
print("pairs >=.8/.6/.5/.4:",[sum(p[0]>=x for p in P) for x in(.8,.6,.5,.4)],"with the same answer",[sum(p[0]>=x and p[1] for p in P) for x in(.8,.6,.5,.4)])
for z,same,t,k in P:
    if z>=.5 or(z>=.3 and same): print(f"{z:.2f} same_answer={same} {k[0]}\n  TRAIN {' '.join(A[t].split())[:210]}\n  TEST  {' '.join(B[k][0].split())[:210]}")
