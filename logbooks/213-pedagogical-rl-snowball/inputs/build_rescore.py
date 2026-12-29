import json,gzip,collections,re,sys
P="<workdir>/"; sys.path.insert(0,P+"wt")
from transformers import AutoTokenizer
from experiments.post_training.pedagogical_rl.step0 import parse_lesson,MAX_MODEL_LEN
tok=AutoTokenizer.from_pretrained(P+"work/tok"); enc=lambda s:tok.encode(s,add_special_tokens=False)
T={t["task_id"]:t for t in json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_fallback_nucleus.json"))["tasks"]}
R=[json.loads(l) for l in open(P+"results-nucleus/replies.jsonl")]; len_ok={l["key"]:l["lesson"] for l in json.load(open(P+"results-nucleus/lessons.json"))}
B,E,Z=enc("<|start_think|>"),enc("<|end_think|>"),enc("<|eot_id|>"); assert len(B)==len(E)==len(Z)==1
PRE={"think":B,"visible":B+E,"visible_nl":B+enc("\n\n")+E}
items,meta=[],{}
def add(key,task,kind,channel,pre,body,post):
    p=T[task]["student_prompt_token_ids"]; r=pre+body+post
    if len(p)+len(r)>=MAX_MODEL_LEN: return
    k=f"{key}|{kind}|{channel}"; items.append(dict(key=k,prompt_token_ids=p,reply_token_ids=r)); meta[k]=dict(source=key,task=task,kind=kind,channel=channel,start=len(pre),end=len(pre)+len(body))
I={g['key']:g['response_token_ids'] for g in json.load(open(P+'work/nucleus-gen.json'))}
starts=collections.Counter()
for r in R:
    ids=I[r["key"]]; t=r["task_id"]
    if r["arm"]=="gold" and r["key"] in len_ok:
        L=parse_lesson(r["text"]) if r["format"] else None
        kind="lesson_strict" if L else "lesson_lenient"; text=L[0] if L else len_ok[r["key"]]; body=enc(text)
        for c,pre in PRE.items(): add(r["key"],t,kind,c,pre,body,(E if c=="think" else [])+(enc("\n\n"+L[1]) if L and c!="think" else enc(L[1]) if L else [])+Z)
    if r["arm"]=="plain":
        starts[ids[0]==B[0]]+=1
        if len([x for x in items if "|own_thinking|think" in x["key"]])<64 or r["finish_reason"]=="stop":
            body=ids[1:1001]; body=body[:body.index(E[0])] if E[0] in body else body
            for c,pre in PRE.items(): add(r["key"],t,"own_thinking",c,pre,body,[])
        if r["finish_reason"]=="stop" and E[0] in ids:
            i=len(ids)-1-ids[::-1].index(E[0]); vis=[x for x in ids[i+1:] if x!=Z[0]]
            if len(vis)>=50:
                add(r["key"],t,"own_answer","native",ids[:i+1],vis,Z)
                for c,pre in PRE.items(): add(r["key"],t,"own_answer",c,pre,vis,Z)
for t in T.values():
    a=t["answer"]; b=enc(f"The final answer is \\boxed{{{a}}}.")
    for c in("think","visible"): add(t["task_id"]+"/paste",t["task_id"],"pasted",c,PRE[c],b,(E if c=="think" else [])+Z)
print("starts with think tag",dict(starts)); print(dict(collections.Counter((m["kind"],m["channel"]) for m in meta.values()))); print("items",len(items),"tokens",sum(len(i["reply_token_ids"])+len(i["prompt_token_ids"]) for i in items))
assert len(meta)==len(items)
old={x["key"]:x["reply_token_ids"] for x in json.load(open(P+"results-nucleus/scores.json"))}; new={i["key"]:i["reply_token_ids"] for i in items}
print("strict think items identical to first scoring",sum(new[k+"|lesson_strict|think"]==old.get(k) for k in len_ok if k+"|lesson_strict|think" in new))
gzip.open(P+"work/rescore-items.jsonl.gz","wt").write("".join(json.dumps(i)+"\n" for i in items)); json.dump(meta,open(P+"work/rescore-meta.json","w"))
