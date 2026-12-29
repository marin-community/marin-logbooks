"""Round 3 readers' labels, and whether Snowball's score separates sound lessons. Labels and scores only. Usage: read3_report.py [READ_DIR] [SCORED_JSON]"""
import json,random,sys,collections as c,numpy as np
P="<workdir>/"; D=sys.argv[1] if len(sys.argv)>1 else P+"reading3"; F=sys.argv[2] if len(sys.argv)>2 else P+"results-mochi/scored.json"
K={l["id"]:l for l in json.load(open(P+"work/reading3-key.json"))}; S={r["key"]:r for r in json.load(open(F))}; N=("reader_a","reader_b","reader_c"); V=c.defaultdict(dict)
for n in N:
    for l in open(f"{D}/{n}.jsonl"):
        if l.strip(): r=json.loads(l); assert r["verdict"] in("valid","slip","gap","broken","pasted") and n not in V[r["id"]]; V[r["id"]][n]=r
assert set(V)==set(K) and all(len(v)==2 for v in V.values()); ok=("valid","slip"); rng=random.Random(0)
def boot(d): b=sorted(np.mean(rng.choices(d,k=len(d))) for _ in range(4000)); return f"{np.mean(d):.2f} [{b[100]:.2f}, {b[3899]:.2f}]"
sound={i:sum(r["verdict"] in ok for r in v.values()) for i,v in V.items()}
print("verdicts",dict(c.Counter(r["verdict"] for v in V.values() for r in v.values())),"| leak flags",sum(bool(r["leak"]) for v in V.values() for r in v.values()),"of",2*len(V))
for name,ids in(("all",list(V)),("tasks from last round",[i for i in V if K[i]["previous_round"]]),("new tasks",[i for i in V if not K[i]["previous_round"]])):
    q=[sound[i] for i in ids]; print(f"{name}: n {len(q)}, both sound {q.count(2)}, split {q.count(1)}, neither {q.count(0)}, mean sound share {boot([x/2 for x in q])}")
e=[[r["verdict"] for r in v.values()] for v in V.values()]; b=[[x in ok for x in y] for y in e]; po=np.mean([x==y for x,y in b]); p=np.mean(b); pe=p*p+(1-p)**2
print("exact agreement",sum(x==y for x,y in e),"| sound or not",sum(x==y for x,y in b),"of",len(e),"| kappa",round((po-pe)/(1-pe),2) if pe<1 else "n/a","| sound share by reader",{n:round(np.mean([v[n]["verdict"] in ok for v in V.values() if n in v]),2) for n in N})
print("notes that question the problem or key:",sum(bool(r.get("note")) for v in V.values() for r in v.values()),"notes in total (text not printed)")
au=lambda x,y:float(np.mean([(p>q)+.5*(p==q) for p in x for q in y]))
for lab,A,B in(("both sound vs neither",[i for i in V if sound[i]==2],[i for i in V if sound[i]==0]),("any sound vs neither",[i for i in V if sound[i]],[i for i in V if not sound[i]])):
    for ch in("think","visible"):
        for k in("G05","G15","W15","n"):
            x,y=([S[K[i]["key"]][ch][k] for i in I if isinstance(S[K[i]["key"]].get(ch),dict)] for I in(A,B))
            if min(len(x),len(y))<3: print(lab,ch,k,len(x),len(y),"too few"); continue
            b=sorted(au(rng.choices(x,k=len(x)),rng.choices(y,k=len(y))) for _ in range(1000)); print(f"{lab} | {ch} | {k} | n {len(x)}/{len(y)} | {au(x,y):.2f} [{b[25]:.2f}, {b[974]:.2f}]")
