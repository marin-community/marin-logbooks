"""Blind packs: 60 correct Mochi lessons, one per task, each read by two of three readers. The previous round's tasks come first. Prints counts only."""
import collections as c,json,os,random,re,sys
P="<workdir>/"; sys.path.insert(0,P+"wt")
from experiments.post_training.pedagogical_rl.step0 import visible_text
res=sys.argv[1]; D=sys.argv[2]; key=sys.argv[3]
R=json.load(open(res+"/rows.json")); X={r["key"]:r["text"] for r in json.load(open(res+"/replies.json"))}
T={t["task_id"]:t for t in json.load(open(P+"wt/experiments/post_training/pedagogical_rl/step0_inputs_mochi.json"))["tasks"]}
G=c.defaultdict(list); [G[r["task"]].append(r["key"]) for r in R if r["gold"] and r["arm"]=="short"]
old={l["task"] for l in json.load(open(P+"work/reading2-key.json"))}; rng=random.Random(20261225)
a,b=sorted(t for t in G if t in old),sorted(t for t in G if t not in old); rng.shuffle(b); pick=(a+b)[:60]; rng.shuffle(pick)
print("tasks with a correct lesson",len(G),"| from the previous round",len(a),"| picked",len(pick))
L=[dict(task=t,key=rng.choice(sorted(G[t])),pair=i%3,previous_round=t in old,id=f"M{i:03d}") for i,t in enumerate(pick)]
os.makedirs(D); names=("reader_a","reader_b","reader_c"); sub=os.path.basename(D.rstrip("/"))
for n,name in enumerate(names):
    v=[l for l in L if n in(l["pair"],(l["pair"]+1)%3)]; rng.shuffle(v)
    with open(f"{D}/{name}.org","w") as f:
        f.write(f"#+title: Lessons to judge: {name} ({len(v)})\n\nRead =README.org= first. Write verdicts to ={sub}/{name}.jsonl=.\n")
        for l in v:
            t=T[l["task"]]; s=visible_text(re.sub(r"<\|(eom_id|end_of_text)\|>$","",X[l["key"]])); assert s and "<|" not in s
            f.write(f"\n* {l['id']}\n** Problem\n#+begin_example\n{t['problem']}\n#+end_example\nKey: ={t['answer']}=\n** Lesson\n#+begin_example\n{s}\n#+end_example\n")
    print(name,len(v),os.path.getsize(f"{D}/{name}.org"),"bytes")
json.dump(L,open(key,"w"),indent=1); print("each lesson read by",c.Counter(sum(n in(l["pair"],(l["pair"]+1)%3) for n in range(3)) for l in L))
s=open(P+"reading2/README.org").read(); assert "- Some problems appear twice with different lessons. Judge each one on its own.\n" in s
s=s.replace("(second round)","(third round)").replace("reading2/",sub+"/").replace("- Some problems appear twice with different lessons. Judge each one on its own.\n","- Some problems may be familiar from the last round. The lessons are new, so judge each one fresh.\n").replace("R012","M012")
open(D+"/README.org","w").write(s)
