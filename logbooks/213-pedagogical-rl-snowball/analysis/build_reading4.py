"""Blind packs, round 4: 30 usable lessons per arm, both readers read all 60. Usage: build_reading4.py OUT_DIR READ_DIR KEY_JSON. Prints counts only."""
import collections as c,gzip,json,os,random,sys
P="<workdir>/"; res,D,key=sys.argv[1:4]
R=json.load(open(res+"/rows.json")); T={t["task_id"]:t for t in json.load(gzip.open(P+"wt/experiments/post_training/pedagogical_rl/stage2_inputs.json.gz","rt"))["tasks"]}
rng=random.Random(20261226); L=[]
for a in("answer","problem"): L+=[dict(arm=a,task=r["task"],key=r["key"]) for r in rng.sample(sorted((r for r in R if r["arm"]==a and r["use"]),key=lambda r:r["key"]),30)]
rng.shuffle(L); [l.update(id=f"P{i:03d}") for i,l in enumerate(L)]; X={r["key"]:r["lesson"] for r in R}; os.makedirs(D); sub=os.path.basename(D.rstrip("/"))
for name in("reader_b","reader_c"):
    v=L[:]; rng.shuffle(v)
    with open(f"{D}/{name}.org","w") as f:
        f.write(f"#+title: Lessons to judge: {name} ({len(v)})\n\nRead =README.org= first. Write verdicts to ={sub}/{name}.jsonl=.\n")
        for l in v: t=T[l["task"]]; f.write(f"\n* {l['id']}\n** Problem\n#+begin_example\n{t['problem']}\n#+end_example\nKey: ={t['answer']}=\n** Lesson\n#+begin_example\n{X[l['key']]}\n#+end_example\n")
    print(name,len(v),os.path.getsize(f"{D}/{name}.org"),"bytes")
json.dump(L,open(key,"w"),indent=1); n=c.Counter(l["task"] for l in L); print("tasks drawn in both arms",sum(x>1 for x in n.values()))
s=open(P+"reading3/README.org").read()
for a,b in(("(third round)","(fourth round)"),("reading3/",sub+"/"),("- Some problems may be familiar from the last round. The lessons are new, so judge each one fresh.\n","- All problems are new. A problem can appear twice with different lessons. Judge each one on its own.\n"),("M012","P012")): assert a in s,a; s=s.replace(a,b)
open(D+"/README.org","w").write(s)
