import json,sys,re,collections
P="<workdir>/"; sys.path.insert(0,P); import report
T={t["task_id"]:t for t in json.load(open("experiments/post_training/pedagogical_rl/step0_inputs_fallback.json"))["tasks"]}
C=collections.defaultdict(collections.Counter); keep=[]
for l in open(P+sys.argv[1]+"/replies.jsonl"):
    r=json.loads(l); c=C[r["arm"]]; c["n"]+=1
    if r["finish_reason"]!="stop": continue
    v=r["text"].rpartition("<|end_think|>")[2] if "<|end_think|>" in r["text"] else ""
    b=re.findall(r"\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",v); c["finished"]+=1
    if not b: continue
    t=T[r["task_id"]]; k="wrong" if r["arm"]=="wrong" else "gold"; ok=report.check(("k",b[-1],{k:t["answer"] if k=="gold" else t["wrong_answer"]},t["grader_params"]))[1][k+"_clean"]; c["ok"]+=ok
    if ok and r["arm"]!="plain": keep.append(dict(key=r["key"],arm=r["arm"],problem=r["problem"],answer=t["answer"],handed=t["answer"] if k=="gold" else t["wrong_answer"],strict=r["format"],lesson=re.sub(r"</?student_thinking>|<\|eot_id\|>","",v).strip()))
for a,c in C.items(): print(a,dict(c),f"{c['ok']/c['n']:.1%}")
print("lessons",len(keep),"tasks",len({k["key"].split("/")[0] for k in keep})); json.dump(keep,open(P+sys.argv[1]+"/lessons.json","w"),indent=1)
