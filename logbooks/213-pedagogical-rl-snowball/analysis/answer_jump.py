import json,re,statistics as st,collections,sys,os
sys.path.insert(0,"<workdir>"); from report import jump
from transformers import AutoTokenizer
P="<workdir>/"; D=P+sys.argv[1]+"/"; tok=AutoTokenizer.from_pretrained(P+"work/tok")
R={r["key"]:r for r in map(json.loads,open(D+"replies.jsonl"))}; X={x["key"]:x for x in json.load(open(D+"scores.json"))}
med=lambda v: round(st.median(v),2) if v else None
wt={r["task_id"] for r in R.values() if r["arm"]=="wrong"}
for a in("gold","wrong"):
    v=[r for r in R.values() if r["arm"]==a and r["task_id"] in wt]; print("same tasks",a,len(v),"gives handed answer",round(sum(bool(r.get(a+"_clean")) for r in v)/len(v),3))
for arm in("gold","wrong"):
    out=[];n=miss=0
    for k,r in R.items():
        if r["arm"]!=arm or not r["format"] or not r.get(arm+"_clean") or k not in X: continue
        n+=1; x=X[k]; ids=x["reply_token_ids"]; d=[a-b for a,b in zip(x["top_logprob"],x["logprob"])]
        pos=[0];t=""
        pieces=[tok.decode([i]) for i in ids]
        for p in pieces: pos.append(pos[-1]+len(p))
        full="".join(pieces); num=max(re.findall(r"\d+",r["final"]) or [""],key=len); body=full.split("<|end_think|>")[0]; i=body.find(num) if len(num)>=5 else -1
        if i<0: miss+=1; continue
        s=[j for j in range(len(ids)) if pos[j+1]>i and pos[j]<i+len(num)]; o=[j for j in range(len(ids)) if j not in set(s)]
        out.append((sum(x["logprob"][j] for j in s),max(d[j] for j in s),max(d[j] for j in o),i/max(1,len(body)),jump(d,1.5),jump([d[j] for j in o],1.5),len(num)))
    print(arm,"lessons",n,"long number found in lesson",len(out),"not found/short",miss,"| medians: logp(number)",med([o[0] for o in out]),"digits",med([o[6] for o in out]),"max d in number",med([o[1] for o in out]),"max d elsewhere",med([o[2] for o in out]),"number position",med([o[3] for o in out]),"G1.5 with",med([o[4] for o in out]),"without number",med([o[5] for o in out]))
    print("   number holds the biggest jump in",sum(o[1]>o[2] for o in out),"of",len(out))
# give-away phrases
pat=re.compile(r"\b(CAS|computer algebra|SymPy|Python|software|calculator|carrying out|after simplif|one (?:finds|obtains)|we (?:obtain|get)|yields|numerical(?:ly)? evaluat)",re.I)
v=[r for r in R.values() if r["arm"]=="gold" and r["format"] and r.get("gold_clean")]; print("correct lessons",len(v),"mention CAS/SymPy/Python/software",sum(bool(re.search(r"\bCAS\b|computer algebra|SymPy|Python|software|calculator",r["lesson"],re.I)) for r in v),"lesson tokens p50/p90",sorted(r.get("lesson_tokens",0) for r in v)[len(v)//2],sorted(r.get("lesson_tokens",0) for r in v)[int(.9*len(v))])
