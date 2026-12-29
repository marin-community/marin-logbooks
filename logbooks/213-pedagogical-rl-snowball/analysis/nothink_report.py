"""Prompt test table. Usage: prompt_report.py ROOT OUT_DIR. Automated statistics only."""
import json,sys,re,random,collections as c,numpy as np,math
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
import report
from experiments.post_training.pedagogical_rl.step0 import Store,visible_text
from transformers import AutoTokenizer
root,out=sys.argv[1:3]
if root.startswith("s3://"):
    from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
tok=AutoTokenizer.from_pretrained(P+"work/tok"); E=tok.convert_tokens_to_ids("<|end_think|>"); BOX=re.compile(r"\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}")
import gzip; I=json.load(gzip.open(P+"work/nothink-inputs.json.gz","rt")); T={t["task_id"]:t for t in I["tasks"]}; S=Store(root); G=S.read("generations"); X={x["key"]:x for x in S.read("scores")}
def lme(v,b): v=b*np.asarray(v); m=v.max(); return math.exp(-(m+math.log(np.exp(v-m).mean()))/b)
rows=[]
for r in G:
    ids=r["response_token_ids"]; t=T[r["task_id"]]; stop=r["finish_reason"]=="stop"; v=visible_text(tok.decode(ids,skip_special_tokens=False)) if stop else None
    b=BOX.findall(v or ""); g=w=False
    if b:
        tg={"gold":t["answer"],**({"wrong":t["wrong_answer"]} if "wrong" in r["arm"] else {})}; q=report.check(("k",b[-1],tg,t["grader_params"]))[1]; g,w=q["gold_clean"],q.get("wrong_clean",False)
    z=dict(key=r["key"],task=r["task_id"],arm=r["arm"],stop=stop,gold=bool(g),wrong=bool(w),n=len(ids),nthink=ids.index(E) if E in ids else 0,vis=len(ids)-(ids.index(E) if E in ids else 0),
        md=bool(re.search(r"^\s*(#|[-*] |\d+\. )|\*\*",v or "",re.M)),leak=bool(re.search(r"given answer|provided answer|the hint|the teacher|correct final answer|answer is given",v or "",re.I)))
    for ch in("think","visible","nothink"):
        x=X.get(f"{r['key']}|{ch}")
        if x:
            a=dict(think=1,visible=2,nothink=0)[ch]; lp=np.array(x["logprob"][a:-1]); d=np.array(x["top_logprob"][a:-1])-lp; s=-lp
            if len(d)>=50: q=np.r_[0,np.cumsum(s)]; z[ch]={"G15":lme(d,1.5),"G05":lme(d,.5),"W15":lme((q[16:]-q[:-16])/16,1.5)}
    rows.append(z)
json.dump(rows,open(out+"/rows.json","w")); json.dump([dict(key=r["key"],text=tok.decode(r["response_token_ids"])) for r in G],open(out+"/replies.json","w"))
print(f"replies {len(G)}/{len(I['requests'])} scores {len(X)}")
m=lambda v:np.median(v) if len(v) else float("nan")
print("| arm | n | capped | correct | wrong copied | think p50 (finished) | lesson p50 | markdown | leak words |")
for a in("nt","cut","plain_nt","nt_wrong","cut_wrong"):
    R=[r for r in rows if r["arm"]==a]; n=len(R); f=[r for r in R if r["stop"]]; key=[r for r in R if r["gold"]]
    print(f"| {a} | {n} | {1-sum(r['stop'] for r in R)/n:.1%} | {len(key)/n:.1%} | {sum(r['wrong'] for r in R)/n:.1%} | {m([r['nthink'] for r in f]):.0f} | {m([r['vis'] for r in f]):.0f} | {np.mean([r['md'] for r in f]) if f else 0:.0%} | {np.mean([r['leak'] for r in f]) if f else 0:.0%} |")
print("| correct lessons | channel | n | G15 | G05 | W15 | within-task sd G05 |")
for a in("nt","cut","plain_nt"):
    for ch in("think","visible","nothink"):
        R=[r for r in rows if r["arm"]==a and r["gold"] and ch in r]; g=c.defaultdict(list); [g[r["task"]].append(r[ch]["G05"]) for r in R]
        print(f"| {a} | {ch} | {len(R)} | "+" | ".join(f"{m([r[ch][q] for r in R]):.3g}" for q in("G15","G05","W15"))+f" | {np.mean([np.std(v) for v in g.values() if len(v)>1] or [0]):.3f} |")
A=c.defaultdict(lambda:c.defaultdict(list)); [A[r["task"]][r["arm"]].append(r["gold"]) for r in rows]; random.seed(0)
for l in json.load(open(P+"results-prompt-test/rows.json")):
    if l["arm"]=="short": A[l["task"]]["A"].append(l["gold"])
def ci(x,y): d=[np.mean(A[t][x])-np.mean(A[t][y]) for t in T if A[t][x] and A[t][y]]; b=sorted(np.mean(random.choices(d,k=len(d))) for _ in range(3000)); return f"{x}-{y} {np.mean(d):+.3f} [{b[75]:+.3f}, {b[2924]:+.3f}]"
print("correct:",ci("nt","A"),ci("cut","A"),ci("nt","plain_nt"),ci("cut","plain_nt"))
print("tasks with a correct lesson",{a:len({r["task"] for r in rows if r["arm"]==a and r["gold"]}) for a in("nt","cut","plain_nt")})
W=[r for r in rows if r["arm"].endswith("_wrong") and r["stop"]]; print("wrong arms, finished replies:",{a:dict(n=len(q),copied=sum(r["wrong"] for r in q),true_answer=sum(r["gold"] for r in q)) for a in("nt_wrong","cut_wrong") for q in[[r for r in W if r["arm"]==a]]})
ct={t["task_id"] for t in I["tasks"] if t["wrong_answer"]}; print("same 64 tasks, right answer given: correct",{a:round(float(np.mean([r["gold"] for r in rows if r["arm"]==a and r["task"] in ct])),3) for a in("nt","cut")})
