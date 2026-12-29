"""Training files <OUT>/<arm>/lessons.jsonl.gz from the usable lessons. Usage: build_train.py RESULTS OUT. Prints counts only."""
import gzip,json,os,random,sys,numpy as np
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
from experiments.post_training.pedagogical_rl.stage2 import ARMS,LESSONS_FILE,SEQ_LEN,lesson_row
from transformers import AutoTokenizer
res,out=sys.argv[1:3]; tok=AutoTokenizer.from_pretrained(P+"work/tok"); T={t["task_id"]:t for t in json.load(gzip.open(P+"wt/experiments/post_training/pedagogical_rl/stage2_inputs.json.gz","rt"))["tasks"]}
BOX={"role":"user","content":"Put your final answer within \\boxed{}."}; R=json.load(open(res+"/rows.json")); held={json.loads(l)["task_id"] for l in open(P+"fallback-slice/tasks.jsonl")}
for a in ARMS:
    rows=[]; long=0
    for r in sorted((r for r in R if r["arm"]==a and r["use"]),key=lambda r:r["key"]):
        assert r["task"] not in held; m=[{"role":"user","content":T[r["task"]]["problem"]},BOX]; n=len(tok.apply_chat_template(m,add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=False))+len(tok.encode(r["lesson"],add_special_tokens=False))+2
        if n>SEQ_LEN: long+=1; continue
        rows.append((n,lesson_row(m,r["lesson"])))
    random.Random(3).shuffle(rows); os.makedirs(f"{out}/{a}",exist_ok=True)
    with gzip.open(f"{out}/{a}/{LESSONS_FILE}","wt") as f: f.writelines(json.dumps(x)+"\n" for _,x in rows)
    print(a,"lessons",len(rows),"too long",long,"tokens",sum(n for n,_ in rows),"p50/p90",np.percentile([n for n,_ in rows],[50,90]).astype(int).tolist(),"steps per pass at batch 8",len(rows)/8)
