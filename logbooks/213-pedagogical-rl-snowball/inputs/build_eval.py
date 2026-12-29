"""Stage 2 test inputs: the 127 checked tasks, 8 samples each, thinking and no-thinking, both with the boxed-answer line."""
import collections,gzip,hashlib,json,random
P="<workdir>/"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/tok"); R=[json.loads(l) for l in open(P+"fallback-slice/tasks.jsonl")]
O={t["task_id"]:t for t in json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_mochi.json"))["tasks"]}
render=lambda m,t: tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=t)
tasks=[dict(task_id=r["task_id"],problem=r["problem"],answer=r["answer"],grader_params=r["grader_params"],think_prompt_token_ids=render(r["messages"],True),nothink_prompt_token_ids=render(r["messages"],False)) for r in R]
for t in tasks: assert t["think_prompt_token_ids"]==O[t["task_id"]]["student_prompt_token_ids"] and "boxed" in tok.decode(t["nothink_prompt_token_ids"])
Q=[dict(key=k,task_id=t["task_id"],arm=a,sample=i,seed=int(hashlib.sha256(k.encode()).hexdigest()[:7],16)) for t in tasks for a in("think","nothink") for i in range(8) for k in[f"{t['task_id']}/{a}/{i}"]]
random.Random(7).shuffle(Q); I=dict(grader="verifyit",sampling={"temperature":.9,"top_p":.95},tasks=tasks,requests=Q)
with gzip.GzipFile(P+"wt/experiments/post_training/pedagogical_rl/stage2_eval_inputs.json.gz","wb",mtime=0) as f: f.write(json.dumps(I).encode())
print(len(tasks),collections.Counter(q["arm"] for q in Q)); print(tok.decode(tasks[0]["nothink_prompt_token_ids"]))
