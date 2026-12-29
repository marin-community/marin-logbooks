import json,random,collections as c,numpy as np
P="<workdir>/"; K={l["id"]:l for l in json.load(open(P+"work/reading2-key.json"))}; S={r["key"]:r for r in json.load(open(P+"results-nothink/rows.json"))}
V=c.defaultdict(dict)
for n in("reader_a","reader_b","reader_c"):
    for l in open(P+f"reading2/{n}.jsonl"):
        if l.strip(): r=json.loads(l); V[r["id"]][n]=r
assert set(V)==set(K) and all(len(v)==2 for v in V.values()); ok=("valid","slip"); random.seed(0)
sound={i:sum(r["verdict"] in ok for r in v.values()) for i,v in V.items()}
def boot(d): b=sorted(np.mean(random.choices(d,k=len(d))) for _ in range(4000)); return f"{np.mean(d):.2f} [{b[100]:.2f},{b[3899]:.2f}]"
print("verdicts by arm",{a:dict(c.Counter(r["verdict"] for i,v in V.items() if K[i]["arm"]==a for r in v.values())) for a in("nt","cut")})
print("leak flags by arm",{a:sum(bool(r["leak"]) for i,v in V.items() if K[i]["arm"]==a for r in v.values()) for a in("nt","cut")})
for a in("nt","cut"): q=[sound[i] for i in V if K[i]["arm"]==a]; print(a,"n",len(q),"both sound",sum(x==2 for x in q),"split",sum(x==1 for x in q),"neither",sum(x==0 for x in q),"mean sound share",boot([x/2 for x in q]))
e=[[r["verdict"] for r in v.values()] for v in V.values()]; b=[[x in ok for x in y] for y in e]; po=np.mean([x==y for x,y in b]); p=np.mean(b); pe=p*p+(1-p)**2; print("exact agree",sum(x==y for x,y in e),"sound/not agree",sum(x==y for x,y in b),"of",len(e),"kappa",round((po-pe)/(1-pe),2))
print("by reader",{n:round(np.mean([v[n]["verdict"] in ok for v in V.values() if n in v]),2) for n in("reader_a","reader_b","reader_c")})
T=c.defaultdict(dict); [T[K[i]["task"]].__setitem__(K[i]["arm"],sound[i]/2) for i in V]; print("nt minus cut, paired",boot([t["nt"]-t["cut"] for t in T.values()]))
pr=lambda x,y:(x>y)+.5*(x==y)
for lab,A,B in(("both sound vs neither",[i for i in V if sound[i]==2],[i for i in V if sound[i]==0]),("any sound vs neither",[i for i in V if sound[i]>0],[i for i in V if sound[i]==0])):
    for arm in(None,"nt","cut"):
        a=[S[K[i]["key"]] for i in A if arm in(None,K[i]["arm"])]; z=[S[K[i]["key"]] for i in B if arm in(None,K[i]["arm"])]
        if len(a)<2 or len(z)<2: print(lab,arm,len(a),len(z),"too few"); continue
        o={}
        for ch in("think","visible","nothink"):
            x=[r[ch]["G05"] for r in a if ch in r]; y=[r[ch]["G05"] for r in z if ch in r]; f=lambda x,y:np.mean([pr(p,q) for p in x for q in y]); bs=sorted(f(random.choices(x,k=len(x)),random.choices(y,k=len(y))) for _ in range(1000)); o[ch]=f"{f(x,y):.2f} [{bs[25]:.2f},{bs[974]:.2f}]"
        print(lab,arm or "all",f"n={len(a)}/{len(z)}",o)
