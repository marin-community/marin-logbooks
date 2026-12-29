"""Step 0M pass 1 table and pass 2 items. Usage: mochi_pass1.py GENERATIONS_ROOT OUT_DIR. Automated statistics only."""
import collections as c,gzip,json,random,re,sys,numpy as np
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
import report
from experiments.post_training.pedagogical_rl.step0 import MAX_MODEL_LEN,Store,visible_text
from transformers import AutoTokenizer
root,out=sys.argv[1:3]
if root.startswith("s3://"):
    from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
tok=AutoTokenizer.from_pretrained(P+"work/tok"); E=tok.convert_tokens_to_ids("<|end_think|>"); BOX=re.compile(r"\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}")
I=json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_mochi.json")); T={t["task_id"]:t for t in I["tasks"]}; G=Store(root).read("generations"); assert len({r["key"] for r in G})==len(G)
enc=lambda s: tok.encode(s,add_special_tokens=False); rows=[]; items=[]; skipped=c.Counter()
for r in G:
    ids=r["response_token_ids"]; t=T[r["task_id"]]; stop=r["finish_reason"]=="stop"
    v=visible_text(re.sub(r"<\|(eom_id|end_of_text)\|>$","",tok.decode(ids,skip_special_tokens=False))) if stop else None
    b=BOX.findall(v or ""); g=w=False
    if b:
        tg={"gold":t["answer"],**({"wrong":t["wrong_answer"]} if "wrong" in r["arm"] else {})}; q=report.check(("k",b[-1],tg,t["grader_params"]))[1]; g,w=q["gold_clean"],q.get("wrong_clean",False)
    k=ids.index(E) if E in ids else 0
    rows.append(dict(key=r["key"],task=r["task_id"],arm=r["arm"],stop=stop,ended_thinking=E in ids,think_spans=ids.count(E),visible=v is not None,gold=bool(g),wrong=bool(w),n=len(ids),nthink=k,vis=len(ids)-k,sec=r["finished"]-r["started"],
        md=bool(re.search(r"^\s*(#|[-*] |\d+\. )|\*\*",v or "",re.M)),leak=bool(re.search(r"given answer|provided answer|the hint|the teacher|correct final answer|answer is given",v or "",re.I)),started=r["started"],finished=r["finished"]))
    if v:
        for ch,text in(("think",f"<|start_think|>{v}<|end_think|>"),("visible",f"<|start_think|><|end_think|>{v}<|eot_id|>")):
            reply=enc(text)
            if len(t["student_prompt_token_ids"])+len(reply)<MAX_MODEL_LEN: items.append(dict(key=f"{r['key']}|{ch}",prompt_token_ids=t["student_prompt_token_ids"],reply_token_ids=reply))
            else: skipped[r["arm"],ch]+=1
random.Random(0).shuffle(items); json.dump(rows,open(out+"/rows.json","w")); json.dump([dict(key=r["key"],text=tok.decode(r["response_token_ids"])) for r in G],open(out+"/replies.json","w"))
with gzip.open(out+"/items.jsonl.gz","wt") as f: f.writelines(json.dumps(x)+"\n" for x in items)
m=lambda v:float(np.median(v)) if len(v) else float("nan"); W=[r["finished"] for r in rows]; S=[r["started"] for r in rows]
print(f"replies {len(G)}/{len(I['requests'])}, tokens {sum(r['n'] for r in rows)}, wall {max(W)-min(S):.0f} s; scoring items {len(items)}, {sum(len(x['reply_token_ids']) for x in items)} tokens, too long {dict(skipped)}")
print("| teacher | arm | n | capped at 32K | correct | gave the wrong answer | whole reply p50 | thinking p50 (finished) | lesson p50 | markdown | leak words |\n"+"|---"*11+"|")
def line(who,a,R):
    n=len(R); f=[r for r in R if r["stop"]]
    print(f"| {who} | {a} | {n} | {1-len(f)/n:.0%} | {sum(r['gold'] for r in R)/n:.0%} | {sum(r['wrong'] for r in R)}/{n} | {m([r['n'] for r in R]):.0f} | {m([r['nthink'] for r in f]):.0f} | {m([r['vis'] for r in f]):.0f} | {np.mean([r['md'] for r in f]) if f else 0:.0%} | {sum(r['leak'] for r in f)}/{len(f)} |")
arms=[a for a in("plain","short","short_wrong") if any(r["arm"]==a for r in rows)]
for a in arms: line("Mochi",a,[r for r in rows if r["arm"]==a])
B=json.load(open(P+"results-prompt-test/rows.json"))
for a in arms:
    R=[r for r in B if r["arm"]==a]
    if R: line("Snowball",a,R)
print("finish other than stop/length:",c.Counter(r["finish_reason"] for r in G),"finished without a visible lesson:",sum(r["stop"] and not r["visible"] for r in rows),"more than one think span:",sum(r["think_spans"]>1 for r in rows))
A=c.defaultdict(lambda:c.defaultdict(list)); [A[r["task"]][r["arm"]].append(r["gold"]) for r in rows]; [A[r["task"]]["snow_"+r["arm"]].append(r["gold"]) for r in B]
def ci(x,y,name,rng=random.Random(0)):
    d=[np.mean(A[t][x])-np.mean(A[t][y]) for t in T if A[t][x] and A[t][y]]
    if d: b=sorted(np.mean(rng.choices(d,k=len(d))) for _ in range(3000)); print(f"{name}: {np.mean(d):+.3f} [{b[75]:+.3f}, {b[2924]:+.3f}] over {len(d)} tasks")
ci("short","plain","Mochi with the answer minus Mochi without"); ci("short","snow_short","Mochi minus Snowball, both with the answer")
ct={t["task_id"] for t in I["tasks"] if t["wrong_answer"]}; print("same 64 tasks: correct with right answer",np.mean([r["gold"] for r in rows if r["arm"]=="short" and r["task"] in ct]).round(3),"| given a wrong answer, still reached the true one",np.mean([r["gold"] for r in rows if r["arm"]=="short_wrong"]).round(3))
print("tasks with at least one correct lesson",len({r["task"] for r in rows if r["arm"]=="short" and r["gold"]}),"both correct",sum(len(A[t]["short"])==2 and all(A[t]["short"]) for t in T))
