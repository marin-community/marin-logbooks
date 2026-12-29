import json,sys,random,collections as c
P="<workdir>/"
for D in ("results-fallback","results-nucleus"):
    ok={l["key"] for l in json.load(open(P+D+"/lessons.json")) if l["arm"]=="gold"}; T=c.defaultdict(lambda:c.defaultdict(list)); fin=c.defaultdict(list)
    for r in map(json.loads,open(P+D+"/replies.jsonl")):
        T[r["task_id"]][r["arm"]].append((r["key"] in ok) if r["arm"]=="gold" else bool(r.get("gold_clean"))); fin[r["arm"]].append(r["finish_reason"]=="stop")
    t=[v for v in T.values() if v["plain"] and v["gold"]]; m=lambda x:sum(x)/len(x); d=[m(v["gold"])-m(v["plain"]) for v in t]; random.seed(0)
    b=sorted(m(random.choices(d,k=len(d))) for _ in range(5000)); print(D,"plain",round(m([m(v["plain"]) for v in t]),3),"given",round(m([m(v["gold"]) for v in t]),3),"diff",round(m(d),3),"95%",round(b[125],3),round(b[4874],3),"finished",{a:round(m(v),3) for a,v in fin.items()})
