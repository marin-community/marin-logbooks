"""Build step0_inputs_fallback.json from the 127 checked Polaris tasks. Wrong answers: the nearest-sized integer key of another task."""
import collections,hashlib,json,math,random,re,sys
P="<workdir>/"; sys.path.insert(0,P); 
src=open(P+"build_inputs.py").read(); TEACHER=re.search(r'TEACHER="""(.*?)"""',src,re.S)[1].replace("the final answer as a single exact SymPy expression with ** for powers, with no markdown and no other text.","the final answer within \\boxed{{}}, with no other text.")
assert "boxed{{}}" in TEACHER
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/tok"); R=[json.loads(l) for l in open(P+"fallback-slice/tasks.jsonl")]
render=lambda ms: tok.apply_chat_template(ms,add_generation_prompt=True,tokenize=True,return_dict=False)
user=lambda s:[{"role":"user","content":s}]
isint=lambda a: re.fullmatch(r"-?\d+",a) is not None
rng=random.Random(20261223); ints=[r for r in R if isint(r["answer"])]; C={r["task_id"] for r in rng.sample(ints,64)}
size=lambda a: math.log(abs(int(a))+1); tasks=[]; reqs=[]
for r in R:
    a=r["answer"]; t=dict(task_id=r["task_id"],family="polaris",key_check=r["key_check"],problem=r["problem"],answer=a,wrong_answer=None,grader_params=r["grader_params"],base_passes=r["base_passes"],base_samples=r["base_samples"])
    body=r["messages"][0]["content"]; t["student_prompt_token_ids"]=render(r["messages"]); t["gold_prompt_token_ids"]=render(user(TEACHER.format(problem=body,answer=a)))
    if r["task_id"] in C:
        t["wrong_answer"]=min({x["answer"] for x in ints if int(x["answer"])!=int(a)},key=lambda b:(abs(size(b)-size(a)),b)); t["wrong_prompt_token_ids"]=render(user(TEACHER.format(problem=body,answer=t["wrong_answer"])))
    tasks.append(t); reqs+=[(k,rng.random(),arm,r["task_id"]) for arm,n in (("plain",4),("gold",4),("wrong",2 if r["task_id"] in C else 0)) for k in range(n)]
reqs.sort(key=lambda x:x[:2])
Q=[dict(key=f"{t}/{arm}/{k}",task_id=t,arm=arm,sample=k,seed=int(hashlib.sha256(f"{t}/{arm}/{k}".encode()).hexdigest()[:7],16)) for k,_,arm,t in reqs]
s=json.dumps(dict(grader="verifyit",tasks=tasks,requests=Q)); open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_fallback.json","w").write(s)
print(len(tasks),collections.Counter(q["arm"] for q in Q),round(len(s)/1e6,2),"MB","max prompt",max(len(v) for t in tasks for k,v in t.items() if k.endswith("ids")),[(t["answer"],t["wrong_answer"]) for t in tasks if t["wrong_answer"]][:12]); print(tok.decode(tasks[0]["student_prompt_token_ids"])[-160:]); print(tok.decode(tasks[0]["gold_prompt_token_ids"])[-900:])
