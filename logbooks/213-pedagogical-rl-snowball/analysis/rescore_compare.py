import json,math,statistics as st,numpy as np,collections as c,random
P="<workdir>/"; M=json.load(open(P+"work/rescore-meta.json")); X={x["key"]:x for x in json.load(open(P+"results-rescore/scores.json"))}
def lme(v,b): v=b*np.asarray(v); m=v.max(); return math.exp(-(m+math.log(np.exp(v-m).mean()))/b)
def win(v,w): q=np.r_[0,np.cumsum(v)]; return q[w:]-q[:-w] if len(v)>w else np.array([v.sum()])
S=c.defaultdict(dict)
for k,m in M.items():
    x=X[k]; a,b=m["start"],m["end"]; lp=np.array(x["logprob"][a:b]); d=np.array(x["top_logprob"][a:b])-lp; s=-lp
    if len(d)<50 and m["kind"]!="pasted": continue
    w=win(s,16); wd=win(d,16)
    S[m["kind"],m["channel"]][m["source"]]=dict(n=len(d),mean_s=s.mean(),mean_d=d.mean(),f5=(d>5).mean()*1000,max=d.max(),G15=lme(d,1.5),G05=lme(d,.5),G15_skip50=lme(d[50:],1.5) if len(d)>60 else np.nan,W15=lme(w/16,1.5),W05=lme(w/16,.5),Wd15=lme(wd/16,1.5),ws16=w.max(),max16d=wd.max(),task=m["task"])
C="n mean_s mean_d f5 max G15 G05 G15_skip50 W15 W05 Wd15 ws16".split(); print("| kind | channel | count | "+" | ".join(C)+" |")
for (k,h),v in sorted(S.items()): print("|",k,"|",h,"|",len(v),"|"," | ".join(f"{np.nanmedian([z[q] for z in v.values()]):.3g}" for q in C),"|")
print("paired visible/think: share of texts whose score rises, median ratio")
for k in("lesson_strict","lesson_lenient","own_answer","own_thinking"):
    a,b=S[k,"think"],S[k,"visible"]; print(k,{q:(round(np.mean([b[i][q]>a[i][q] for i in a if i in b]),2),round(float(np.median([b[i][q]/max(a[i][q],1e-12) for i in a if i in b])),2)) for q in("G15","G05","W15")})
def auc(a,b): return round(float(np.mean([(x>y)+.5*(x==y) for x in a for y in b])),2)
for h in("think","visible"):
    L={**S["lesson_strict",h],**S["lesson_lenient",h]}; tk={z["task"] for z in L.values()}
    p={i:z for i,z in S["pasted",h].items() if z["task"] in tk}
    print("AUC lesson beats pasted answer",h,{q:auc([z[q] for z in L.values()],[z[q] for z in p.values()]) for q in("G15","G05","W15","W05","Wd15")})
    g=c.defaultdict(lambda:c.defaultdict(list))
    for z in L.values():
        for q in("G15","G05","W15","W05"): g[q][z["task"]].append(z[q])
    print(" within-task sd",h,{q:round(float(np.mean([st.pstdev(v) for v in u.values() if len(v)>1])),4) for q,u in g.items()})
