"""Step 0M inputs for Mochi: the same tasks, prompts, keys and seeds as Snowball's plain and Prompt A arms."""
import collections,json
P="<workdir>/"; D=P+"wt/experiments/post_training/pedagogical_rl/"
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/mochi-tok"); I=json.load(open(D+"step0_inputs_prompt_test.json")); N=json.load(open(D+"step0_inputs_fallback_nucleus.json"))
msgs={t["task_id"]:t["messages"] for t in map(json.loads,open(P+"fallback-slice/tasks.jsonl"))}
render=lambda m: tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=True)
tasks=[{k:v for k,v in t.items() if not k.startswith("notes")} for t in I["tasks"]]
BOT=tok.convert_tokens_to_ids("<|begin_of_text|>")
for t in tasks:
    # Mochi's own thinking-mode template must give the stored token IDs.
    assert render(msgs[t["task_id"]])==t["student_prompt_token_ids"]
    for f in("short_prompt_token_ids","short_wrong_prompt_token_ids"):
        if f in t:
            text=tok.decode(t[f]); u=text.split("<|start_header_id|>user<|end_header_id|>\n",1)[1].rsplit("<|eot_id|>",1)[0]; assert render([{"role":"user","content":u}])==t[f]
R=[q for q in N["requests"] if q["arm"]=="plain" and q["sample"]==0]+[q for q in I["requests"] if q["arm"] in("short","short_wrong")]
assert I["sampling"]==N["sampling"]=={"temperature":.9,"top_p":.95} and len({q["key"] for q in R})==len(R)
json.dump(dict(grader="verifyit",sampling=I["sampling"],tasks=tasks,requests=R),open(D+"step0_inputs_mochi.json","w"))
print(len(tasks),len(R),collections.Counter(q["arm"] for q in R))
