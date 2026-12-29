"""Build step0_inputs.json: 128 train tasks, 16 from each of the 8 largest exact-math families."""
import base64,collections,glob,hashlib,json,random,sys,tomllib
sys.path.insert(0,"<workdir>/grader")
from exact_math_grading import Question,grade
from transformers import AutoTokenizer
P="<workdir>/"; T="<exact-math-dir>/"
TAIL="Once you have an exact expression, stop checking and emit it."
TEACHER="""You are a teacher. You are given a math problem AND its correct final answer. A student will see only the problem, never the answer, and must learn to solve it from the reasoning you write.

Think privately first: work out how to justify the answer, and how a student who has not seen it would arrive at it.

Then write your reply in exactly two parts:
1. A <student_thinking>...</student_thinking> block containing the reasoning the student should have -- written in the student's own voice, as if the student were working the problem out themselves, deriving the answer rather than being told it. Never mention the teacher, the hint, or that the answer was given.
2. After the closing tag, the final answer as a single exact SymPy expression with ** for powers, with no markdown and no other text.

Problem: {problem}

The correct final answer is {answer}."""
tok=AutoTokenizer.from_pretrained(P+"work/tok")
render=lambda text: tok.apply_chat_template([{"role":"user","content":text}],add_generation_prompt=True,tokenize=True,return_dict=False)
train=collections.Counter()
for l in open(T+"em-pub.jsonl"):
    for f in json.loads(l)["files"]:
        if f["path"]=="question.json": train[json.loads(base64.b64decode(f["source"]["content_base64"]))["reference_answer"]]+=1
fam=collections.defaultdict(list)
for d in sorted(glob.glob(T+"x/exact-math/tasks/*")):
    a=json.load(open(d+"/tests/question.json"))["reference_answer"]; q=open(d+"/instruction.md").read(); assert TAIL in q
    fam[tomllib.load(open(d+"/task.toml","rb"))["metadata"]["family_id"]].append((d.split("/")[-1],q,a))
def same(a,b): return grade(a,Question("",b,"x",(),"constant")).reward==1.0
rng=random.Random(20261223); tasks=[]; reqs=[]
for f in sorted(fam,key=lambda f:-len(fam[f]))[:8]:
    assert all(a in train for _,_,a in fam[f]),f
    pick=rng.sample(fam[f],16)
    for i,(tid,q,a) in enumerate(pick):
        wrong=next(x[2] for x in pick[i+1:]+pick[:i] if not same(x[2],a)); body=q.split(TAIL)[0].strip()
        g,w=(TEACHER.format(problem=body,answer=v) for v in (a,wrong))
        tasks.append(dict(task_id=tid,family=f,problem=q,answer=a,wrong_answer=wrong,student_prompt_token_ids=render(q),gold_prompt_token_ids=render(g),wrong_prompt_token_ids=render(w)))
        reqs+=[(r,t,arm,tid) for arm,n in (("plain",2),("gold",4),("wrong",2 if i<8 else 0)) for r in range(n) for t in [rng.random()]]
reqs.sort(key=lambda x:(x[0],x[1]))
R=[dict(key=f"{t}/{arm}/{r}",task_id=t,arm=arm,sample=r,seed=int(hashlib.sha256(f"{t}/{arm}/{r}".encode()).hexdigest()[:7],16)) for r,_,arm,t in reqs]
assert len({r["key"] for r in R})==len(R)
s=json.dumps(dict(tasks=tasks,requests=R)); out=P+"wt/experiments/post_training/pedagogical_rl/step0_inputs.json"; open(out,"w").write(s)
print(len(tasks),collections.Counter(t["family"] for t in tasks),collections.Counter(r["arm"] for r in R),len(s)/1e6,"MB",hashlib.sha256(s.encode()).hexdigest()[:12],"max prompt",max(len(t[k]) for t in tasks for k in t if k.endswith("ids")))
print(tok.decode(tasks[0]["gold_prompt_token_ids"]))
