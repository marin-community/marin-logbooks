"""Inputs for the teacher prompt test: prompt "short" (A) and "notes" (B), same tasks and sampling settings as the nucleus rerun."""
import collections,hashlib,json,random
P="<workdir>/"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/tok"); I=json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_fallback_nucleus.json"))
msgs={t["task_id"]:t["messages"][0]["content"] for t in map(json.loads,open(P+"fallback-slice/tasks.jsonl"))}
HEAD="""You are a teacher. You are given a math problem AND its correct final answer. A student will see only the problem, never the answer, and must learn to solve it from the reasoning you write.

Keep your private thinking short: at most a few hundred words. Find one route that leads from the problem to the answer, then stop. Do not solve the problem several ways and do not re-check work that is already done.

"""
BODY=dict(short="""Then write the reasoning the student should have, in the student's own voice, as if the student were working the problem out themselves and deriving the answer rather than being told it. Show every step that matters.""",
notes="""Then write the reasoning the student should have, in the student's own voice, as rough working notes: the way someone thinks while solving the problem on scratch paper. Use plain running text, try things, compute as you go, and correct yourself when needed. Do not write a polished solution: no headings, no bold text, no bullet lists, no summary. Show every step that matters.""")
END=""" Never mention the teacher, the hint, or that the answer was given. End with the final answer within \\boxed{{}}.

Problem: {problem}

The correct final answer is {answer}."""
render=lambda s: tok.apply_chat_template([{"role":"user","content":s}],add_generation_prompt=True,tokenize=True,return_dict=False)
rng=random.Random(20261224); reqs=[]; tasks=[]
for t in I["tasks"]:
    t={k:v for k,v in t.items() if k not in("gold_prompt_token_ids","wrong_prompt_token_ids")}; tasks.append(t)
    for a,b in BODY.items():
        for arm,ans,n in((a,t["answer"],2),(a+"_wrong",t["wrong_answer"],1)):
            if ans is None: continue
            t[arm+"_prompt_token_ids"]=render((HEAD+b+END).format(problem=msgs[t["task_id"]],answer=ans)); reqs+=[(rng.random(),t["task_id"],arm,k) for k in range(n)]
reqs.sort(); Q=[dict(key=f"{t}/{arm}/{k}",task_id=t,arm=arm,sample=k,seed=int(hashlib.sha256(f"{t}/{arm}/{k}".encode()).hexdigest()[:7],16)) for _,t,arm,k in reqs]
assert len({q["key"] for q in Q})==len(Q)
json.dump(dict(grader="verifyit",sampling=I["sampling"],tasks=tasks,requests=Q),open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_prompt_test.json","w"))
print(len(Q),collections.Counter(q["arm"] for q in Q),I["sampling"]); print(tok.decode(tasks[0]["notes_prompt_token_ids"]))
