import json,math,re,sys,statistics as st,random,numpy as np
P="<workdir>/"; D=sys.argv[1]
R={r["key"]:r for r in map(json.loads,open(P+D+"/replies.jsonl"))}; X={x["key"]:x for x in json.load(open(P+D+"/scores.json"))}
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P+"work/tok"); e=tok.convert_tokens_to_ids("<|end_think|>")
def lme(v,b): v=b*np.asarray(v); m=v.max(); return math.exp(-(m+math.log(np.exp(v-m).mean()))/b)
def win(v,w): c=np.r_[0,np.cumsum(v)]; return (c[w:]-c[:-w]) if len(v)>w else np.array([v.sum()])
def auc(a,b): return np.mean([(x>y)+.5*(x==y) for x in a for y in b]) if a and b else None
S={}
for k,r in R.items():
    if k not in X or (r["arm"]!="plain" and not r["format"]): continue
    x=X[k]; d=np.array(x["top_logprob"])-np.array(x["logprob"]); s=-np.array(x["logprob"]); ids=x["reply_token_ids"]; n=ids.index(e) if e in ids else len(ids)
    d,s=d[:n],s[:n]
    g=("plain" if r["arm"]=="plain" else "lesson ok" if r.get("gold_clean") and r["arm"]=="gold" else "lesson bad")
    # length-match plain text to the lessons: first 1,000 tokens, and a middle 1,000
    segs={g:(d,s)} if g!="plain" else {"plain first1k":(d[:1000],s[:1000]),"plain mid1k":(d[len(d)//2:][:1000],s[len(d)//2:][:1000])}
    for a,(d1,s1) in segs.items():
        if len(d1)<50: continue
        S.setdefault(a,{})[k]=dict(n=len(d1),mean_d=d1.mean(),mean_s=s1.mean(),f5=(d1>5).mean()*1000,max=d1.max(),argfrac=d1.argmax()/len(d1),first20=d1[:20].max(),G=lme(d1,1.5),G05=lme(d1,.5),G_skip50=lme(d1[50:],1.5) if len(d1)>60 else 1,ws16=win(s1,16).max(),wd16=win(d1,16).max(),ws32=win(s1,32).max(),Gw=lme(win(s1,16)/16,1.5))
cols="n mean_d mean_s f5 max argfrac first20 G05 G G_skip50 ws16 wd16 ws32 Gw".split()
print(D); print("| set | count | "+" | ".join(cols)+" |")
for a,v in sorted(S.items()): print("|",a,"|",len(v),"|"," | ".join(f"{st.median(z[c] for z in v.values()):.3g}" for c in cols),"|")
for c in ("G","G05","G_skip50","Gw"): print("AUC ok>bad",c,auc([z[c] for z in S.get("lesson ok",{}).values()],[z[c] for z in S.get("lesson bad",{}).values()]))
if "fallback" in D:
    key=json.load(open(P+"reading/ids.json")); L={}
    for n in("reader_a","reader_b","reader_c"):
        for l in open(P+f"reading/{n}.jsonl"): z=json.loads(l); L.setdefault(key[z["id"]],[]).append(z["verdict"]=="valid")
    ok=S["lesson ok"]; a=[k for k in ok if sum(L.get(k,[0]))*2>len(L.get(k,[0]))]; b=[k for k in ok if k in L and k not in a]
    print("reader valid",len(a),"not",len(b),{c:round(float(auc([ok[k][c] for k in a],[ok[k][c] for k in b])),2) for c in("G","G05","Gw","mean_s","ws16")})
