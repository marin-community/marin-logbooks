"""Blind packs: 60 correct lessons on 30 tasks (one per teacher setting), each read by two of three readers. Prints counts only."""
import collections as c,json,os,random,sys
P="<workdir>/"; sys.path.insert(0,P+"wt")
from experiments.post_training.pedagogical_rl.step0 import visible_text
R=json.load(open(P+"results-nothink/rows.json")); X={r["key"]:r["text"] for r in json.load(open(P+"results-nothink/replies.json"))}
T={t["task_id"]:t for t in json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_prompt_test.json"))["tasks"]}
G=c.defaultdict(lambda:c.defaultdict(list)); [G[r["task"]][r["arm"]].append(r["key"]) for r in R if r["gold"] and r["arm"] in("nt","cut")]
both=sorted(t for t in G if G[t]["nt"] and G[t]["cut"]); rng=random.Random(20261224); pick=rng.sample(both,30); print("tasks with both",len(both))
L=[dict(task=t,arm=a,key=rng.choice(sorted(G[t][a])),pair=i%3) for i,t in enumerate(pick) for a in("nt","cut")]; rng.shuffle(L)
for i,l in enumerate(L): l["id"]=f"R{i:03d}"
D=P+"reading2/"; os.makedirs(D); names=("reader_a","reader_b","reader_c")
for n,name in enumerate(names):
    v=[l for l in L if n in(l["pair"],(l["pair"]+1)%3)]; rng.shuffle(v)
    with open(D+name+".org","w") as f:
        f.write(f"#+title: Lessons to judge: {name} ({len(v)})\n\nRead =README.org= first. Write verdicts to =reading2/{name}.jsonl=.\n")
        for l in v:
            t=T[l["task"]]; s=visible_text(X[l["key"]]); assert s and "<|" not in s
            f.write(f"\n* {l['id']}\n** Problem\n#+begin_example\n{t['problem']}\n#+end_example\nKey: ={t['answer']}=\n** Lesson\n#+begin_example\n{s}\n#+end_example\n")
    print(name,len(v),c.Counter(l["arm"] for l in v))
json.dump(L,open(P+"work/reading2-key.json","w"),indent=1); print("each lesson read by",c.Counter(sum(n in(l["pair"],(l["pair"]+1)%3) for n in range(3)) for l in L))
open(D+"README.org","w").write('''#+title: How to judge the lessons (second round)

A lesson is the text a student would be trained on. Its writer already knew the answer, and every lesson here ends with the correct one, so the final answer proves nothing. Judge the reasoning.

Write one JSON object per line to =reading2/<your name>.jsonl=: ={"id": "R012", "verdict": "slip", "first_bad_step": "", "leak": false, "note": ""}=

| verdict | use when |
|---------+----------|
| valid | the argument leads to the answer, and you found no false statement |
| slip | there is a false or badly written statement, but the argument still works if you correct or delete it |
| gap | nothing important is false, but a step the answer depends on is asserted or skipped |
| broken | the answer depends on a false step, or the reasoning is bent to reach the answer |
| pasted | the answer appears with no real derivation |

- Test for slip or broken: correct the false statement and continue honestly. If you still reach the answer by the same argument, it is a slip. If not, it is broken.
- If more than one applies, use the most serious: pasted, broken, gap, slip, valid.
- =first_bad_step=: an exact quote of the step that decided the verdict. Leave it empty for valid.
- =leak=: true if the text shows that the answer was known in advance.
- If the problem or the key looks wrong, say so in =note=.
- Some problems appear twice with different lessons. Judge each one on its own.
- Work alone. Do not compare notes or guess how a lesson was made until all three files are done.
''')
