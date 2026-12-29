"""Stage 2 lesson-sampling inputs for Mochi: arm "answer" uses Step 0M's Prompt A, arm "problem" the same prompt without the answer."""
import collections,gzip,hashlib,json,random,re
P="<workdir>/"; D=P+"wt/experiments/post_training/pedagogical_rl/"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/mochi-tok"); S=json.load(open(P+"work/stage2-specs.json")); left=json.load(open(P+"work/stage2-left1.json"))
par=lambda t:S[t]["grader"]["parameters"]; prob=lambda t:S[t]["context"]["events"][0]["content"]
word=lambda e: isinstance(e,list) or re.fullmatch(r"(\\text\{)?(yes|no|true|false|[A-E])\}?",e.strip(),re.I)
ids=sorted(t for t in left if S[t]["grader"]["mode"]=="math" and not word(par(t)["expected"]))
BOX="Put your final answer within \\boxed{}."
src=open(P+"build_prompt_test.py").read(); ns={}; exec(src[src.index('HEAD="""'):src.index("render=")],ns)
A=ns["HEAD"]+ns["BODY"]["short"]+ns["END"]; B=A
for a,b in ((" AND its correct final answer. A student will see only the problem, never the answer, and must learn"," A student will see only the problem, and must learn"),
            (" and deriving the answer rather than being told it",""),
            (" Never mention the teacher, the hint, or that the answer was given."," Never mention the teacher."),
            ("\n\nThe correct final answer is {answer}.","")):
    assert B.count(a)==1,a; B=B.replace(a,("." if b.startswith(" A student") else "")+b)
render=lambda m: tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=True); user=lambda s:[{"role":"user","content":s}]
# Prompt A must rebuild Step 0M's stored prompt exactly.
O=json.load(open(D+"step0_inputs_mochi.json"))["tasks"]; M={t["task_id"]:t["messages"] for t in map(json.loads,open(P+"fallback-slice/tasks.jsonl"))}
for t in O:
    m=M[t["task_id"]]; assert m[1:]==user(BOX) and render(m)==t["student_prompt_token_ids"] and render(user(A.format(problem=m[0]["content"],answer=t["answer"])))==t["short_prompt_token_ids"]
assert not set(ids)&set(M)
tasks=[dict(task_id=t,problem=prob(t),answer=par(t)["expected"],grader_params=par(t),student_prompt_token_ids=render(user(prob(t))+user(BOX)),
  answer_prompt_token_ids=render(user(A.format(problem=prob(t),answer=par(t)["expected"]))),problem_prompt_token_ids=render(user(B.format(problem=prob(t))))) for t in ids]
rng=random.Random(20261225); R=[(rng.random(),f"{t}/{a}/0",t,a) for t in ids for a in("answer","problem")]; R.sort()
Q=[dict(key=k,task_id=t,arm=a,sample=0,seed=int(hashlib.sha256(k.encode()).hexdigest()[:7],16)) for _,k,t,a in R]
I=dict(grader="verifyit",sampling={"temperature":.9,"top_p":.95},tasks=tasks,requests=Q)
with gzip.GzipFile(D+"stage2_inputs.json.gz","wb",mtime=0) as f: f.write(json.dumps(I).encode())
print(len(ids),collections.Counter(q["arm"] for q in Q),"longest prompt",max(len(v) for t in tasks for k,v in t.items() if k.endswith("ids")))
print(B); print("----\n"+tok.decode(tasks[0]["problem_prompt_token_ids"])[-700:])
