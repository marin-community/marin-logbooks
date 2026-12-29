import json,collections as c,random,numpy as np
P="<workdir>/";ok=("valid","slip")
def load(n):
    K={l["id"]:l for l in json.load(open(P+f"work/{n}-key.json"))};V=c.defaultdict(list)
    for r in("reader_a","reader_b","reader_c"):
        for l in open(P+f"{n}/{r}.jsonl"):
            if l.strip(): x=json.loads(l);V[x["id"]].append(x["verdict"])
    return K,V
K3,V3=load("reading3");K2,V2=load("reading2")
print("verdict pairs",c.Counter(tuple(sorted(v)) for v in V3.values()))
sh=lambda v:np.mean([x in ok for x in v]);rng=random.Random(0)
M={K3[i]["task"]:sh(v) for i,v in V3.items()}
print("verdicts round 2",{a:dict(c.Counter(x for i,v in V2.items() if K2[i]["arm"]==a for x in v)) for a in("nt","cut")})
for a in("nt","cut"):
    S={K2[i]["task"]:sh(v) for i,v in V2.items() if K2[i]["arm"]==a};t=[x for x in M if x in S];d=[M[x]-S[x] for x in t];b=sorted(np.mean(rng.choices(d,k=len(d))) for _ in range(4000))
    q=list(S.values());print(a,"both sound",sum(x==1 for x in q),"of",len(q),"| same tasks",len(t),"Mochi",round(np.mean([M[x] for x in t]),2),"Snowball",round(np.mean([S[x] for x in t]),2),"diff",round(np.mean(d),2),[round(b[100],2),round(b[3899],2)],"both sound",sum(M[x]==1 for x in t),"vs",sum(S[x]==1 for x in t))
