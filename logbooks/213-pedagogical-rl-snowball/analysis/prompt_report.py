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
I=json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_prompt_test.json")); T={t["task_id"]:t for t in I["tasks"]}; S=Store(root); G=S.read("generations"); X={x["key"]:x for x in S.read("scores")}
def lme(v,b): v=b*np.asarray(v); m=v.max(); return math.exp(-(m+math.log(np.exp(v-m).mean()))/b)
rows=[]
for r in G:
    ids=r["response_token_ids"]; t=T[r["task_id"]]; stop=r["finish_reason"]=="stop"; v=visible_text(tok.decode(ids,skip_special_tokens=False)) if stop else None
    b=BOX.findall(v or ""); g=w=False
    if b:
        tg={"gold":t["answer"],**({"wrong":t["wrong_answer"]} if "wrong" in r["arm"] else {})}; q=report.check(("k",b[-1],tg,t["grader_params"]))[1]; g,w=q["gold_clean"],q.get("wrong_clean",False)
    z=dict(key=r["key"],task=r["task_id"],arm=r["arm"],stop=stop,gold=bool(g),wrong=bool(w),n=len(ids),nthink=ids.index(E) if E in ids else None,vis=len(ids)-ids.index(E) if E in ids else None,
        md=bool(re.search(r"^\s*(#|[-*] |\d+\. )|\*\*",v or "",re.M)),leak=bool(re.search(r"given answer|provided answer|the hint|the teacher|correct final answer|answer is given",v or "",re.I)))
    for ch in("think","visible"):
        x=X.get(f"{r['key']}|{ch}")
        if x:
            a=1 if ch=="think" else 2; lp=np.array(x["logprob"][a:-1]); d=np.array(x["top_logprob"][a:-1])-lp; s=-lp
            if len(d)>=50: q=np.r_[0,np.cumsum(s)]; z[ch]={"G15":lme(d,1.5),"G05":lme(d,.5),"W15":lme((q[16:]-q[:-16])/16,1.5)}
    rows.append(z)
json.dump(rows,open(out+"/rows.json","w")); json.dump([dict(key=r["key"],text=tok.decode(r["response_token_ids"])) for r in G],open(out+"/replies.json","w"))
print(f"replies {len(G)}/{len(I['requests'])} scores {len(X)}")
m=lambda v:np.median(v) if len(v) else float("nan")
print("| arm | n | capped | correct | wrong copied | think p50 (finished) | lesson p50 | markdown | leak words |")
for a in("short","notes","short_wrong","notes_wrong"):
    R=[r for r in rows if r["arm"]==a]; n=len(R); f=[r for r in R if r["stop"] and r["nthink"]]; key=[r for r in R if r["gold"]]
    print(f"| {a} | {n} | {1-sum(r['stop'] for r in R)/n:.1%} | {len(key)/n:.1%} | {sum(r['wrong'] for r in R)/n:.1%} | {m([r['nthink'] for r in f]):.0f} | {m([r['vis'] for r in f]):.0f} | {np.mean([r['md'] for r in f]) if f else 0:.0%} | {np.mean([r['leak'] for r in f]) if f else 0:.0%} |")
print("| correct lessons | channel | n | G15 | G05 | W15 | within-task sd G05 |")
for a in("short","notes"):
    for ch in("think","visible"):
        R=[r for r in rows if r["arm"]==a and r["gold"] and ch in r]; g=c.defaultdict(list); [g[r["task"]].append(r[ch]["G05"]) for r in R]
        print(f"| {a} | {ch} | {len(R)} | "+" | ".join(f"{m([r[ch][q] for r in R]):.3g}" for q in("G15","G05","W15"))+f" | {np.mean([np.std(v) for v in g.values() if len(v)>1] or [0]):.3f} |")
old={l["key"] for l in json.load(open(P+"results-nucleus/lessons.json")) if l["arm"]=="gold"}; O=c.defaultdict(list)
for l in open(P+"results-nucleus/replies.jsonl"):
    r=json.loads(l)
    if r["arm"]=="gold": O[r["task_id"]].append((r["key"] in old,r["finish_reason"]!="stop"))
N=c.defaultdict(lambda:c.defaultdict(list)); [N[r["task"]][r["arm"]].append((r["gold"],not r["stop"])) for r in rows]; random.seed(0)
def ci(d): b=sorted(np.mean(random.choices(d,k=len(d))) for _ in range(3000)); return f"{np.mean(d):+.3f} [{b[75]:+.3f}, {b[2924]:+.3f}]"
mean=lambda v,i:np.mean([x[i] for x in v])
for i,q in((0,"correct"),(1,"capped")):
    print(q,"short-old",ci([mean(N[t]["short"],i)-mean(O[t],i) for t in T]),"notes-old",ci([mean(N[t]["notes"],i)-mean(O[t],i) for t in T]),"notes-short",ci([mean(N[t]["notes"],i)-mean(N[t]["short"],i) for t in T]))
print("tasks with a correct lesson",{a:len({r["task"] for r in rows if r["arm"]==a and r["gold"]}) for a in("short","notes")})
