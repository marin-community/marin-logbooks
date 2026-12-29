"""Teacher without thinking, teacher with thinking cut at 8K tokens, and the student in no-thinking mode."""
import collections,gzip,hashlib,json,random,re
P="<workdir>/"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/tok"); src=open(P+"build_prompt_test.py").read(); ns={}; exec(src[src.index('HEAD="""'):src.index("render=")],ns)
head=ns["HEAD"].split("\n\n")[0]+"\n\n"; body=ns["BODY"]["short"].replace("Then write","Write"); assert "private" not in head+body
I=json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_prompt_test.json")); msgs={t["task_id"]:t["messages"][0]["content"] for t in map(json.loads,open(P+"fallback-slice/tasks.jsonl"))}
nt=lambda s: tok.apply_chat_template([{"role":"user","content":s}],add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=False)
S,E=(tok.convert_tokens_to_ids(x) for x in("<|start_think|>","<|end_think|>")); CUT=8192; Q=[]; tasks=[]; T={}
def add(t,arm,k,p,**kw):
    key=f"{t}/{arm}/{k}"; Q.append(dict(key=key,task_id=t,arm=arm,sample=k,seed=int(hashlib.sha256(key.encode()).hexdigest()[:7],16),prompt_token_ids=p,**kw))
for t in I["tasks"]:
    i=t["task_id"]; T[i]=t; tasks.append({**{k:v for k,v in t.items() if not re.match(r"(short|notes)",k)},"student_nothink_prompt_token_ids":nt(msgs[i])})
    for k in range(2): add(i,"nt",k,nt((head+body+ns["END"]).format(problem=msgs[i],answer=t["answer"])))
    if t["wrong_answer"] is not None: add(i,"nt_wrong",0,nt((head+body+ns["END"]).format(problem=msgs[i],answer=t["wrong_answer"])))
    add(i,"plain_nt",0,nt(msgs[i]))
early=0
for r in json.load(open(P+"work/prompt-gen.json")):
    if r["arm"] not in("short","short_wrong"): continue
    ids=r["response_token_ids"]; assert ids[0]==S; n=ids.index(E) if E in ids else len(ids); early+=n<CUT; ids=ids[:min(n,CUT)]+[E]
    add(r["task_id"],r["arm"].replace("short","cut"),r["sample"],T[r["task_id"]][r["arm"]+"_prompt_token_ids"]+ids,max_tokens=8000,stored_early=n<CUT)
random.Random(1).shuffle(Q); assert len({q["key"] for q in Q})==len(Q)
json.dump(dict(grader="verifyit",sampling=I["sampling"],tasks=tasks,requests=Q),gzip.open(P+"work/nothink-inputs.json.gz","wt"))
print(len(Q),collections.Counter(q["arm"] for q in Q),"thinking already ended before the cut:",early,"max prompt",max(len(q["prompt_token_ids"]) for q in Q)); print(tok.decode(next(q for q in Q if q["arm"]=="nt")["prompt_token_ids"])[:900])
