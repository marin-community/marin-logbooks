"""Do Snowball's maths SFT sources contain our Polaris problems? Reads the problem columns only and reports counts."""
import json,re,sys,collections as c,time,pyarrow.parquet as pq,urllib.request
from concurrent.futures import ProcessPoolExecutor,as_completed
W="fallback-slice/work/"; n=lambda s:re.sub(r"[^a-z0-9]","",s.lower())
spec={}
for r in pq.read_table(W+"stem_train.parquet",columns=["task_spec","family"],filters=[("family","==","polaris")])["task_spec"].to_pylist(): s=json.loads(r); spec[s["id"]]=s["context"]["events"][0]["content"]
Q={("test",r["task_id"]):n(r["problem"].split("\n\nPut your final")[0]) for r in map(json.loads,open("fallback-slice/tasks.jsonl"))}
Q.update({("train",r["task_id"]):n(spec[r["task_id"]]) for r in json.load(open("work/stage2-candidates.json"))})
K=30; inv=c.defaultdict(set); [inv[x[i:i+K]].add(k) for k,x in Q.items() for i in range(max(1,len(x)-K+1))]; NG={k:max(1,len(x)-K+1) for k,x in Q.items()}
D={"numinamath-1.5":"project-numina/NuminaMath-1.5","synthetic-1":"PrimeIntellect/SYNTHETIC-1","nemotron math_v4":"nvidia/Nemotron-SFT-Math-v4","superior-reasoning":"Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b"}
def first(v):
    if isinstance(v,str): return v
    if isinstance(v,(list,tuple)):
        for m in v:
            if isinstance(m,dict) and m.get("role",m.get("from")) in("user","human"): return str(m.get("content",m.get("value")))
    return ""
def scan(a):
    name,url=a; import fsspec
    for t in range(4):
        try:
            best={}; rows=0
            with fsspec.open(url,block_size=8<<20).open() as f:
                p=pq.ParquetFile(f); col=next(x for x in("problem","prompt","input","question","messages","conversations") if x in p.schema_arrow.names)
                for b in p.iter_batches(batch_size=2000,columns=[col]):
                    for v in b.column(0).to_pylist():
                        rows+=1; x=n(first(v)[:6000]); h=c.Counter()
                        for i in range(0,max(1,len(x)-K+1)):
                            for k in inv.get(x[i:i+K],()): h[k]+=1
                        for k,z in h.items():
                            q=min(1,z/NG[k]); 
                            if q>best.get(k,0): best[k]=q
            return name,col,rows,best
        except StopIteration: return name,"no problem column: "+",".join(p.schema_arrow.names),0,{}
        except Exception as e: err=f"{type(e).__name__} {str(e)[:80]}"; time.sleep(3*(t+1))
    return name,"ERROR "+err,0,{}
if __name__=="__main__":
    J=[]
    for name,d in D.items():
        r=json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/parquet?dataset={d}",timeout=40)); u=[(name,x["url"]) for x in r["parquet_files"]]; print(name,len(u),"files",sorted({(x["config"],x["split"]) for x in r["parquet_files"]})[:6],"partial",r.get("partial"),flush=True); J+=u
    B=c.defaultdict(dict); R=c.Counter(); C=c.Counter()
    with ProcessPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(scan,j) for j in J]):
            name,col,rows,b=f.result(); R[name]+=rows; C[name,col]+=1
            for k,v in b.items(): B[name][k]=max(v,B[name].get(k,0))
    print("files read by column",dict(C))
    tot={"test":127,"train":len(Q)-127}
    for name in[*D,"any"]:
        b=B[name] if name!="any" else {k:max(B[x].get(k,0) for x in D) for k in Q}
        print(name,"rows",R[name] if name!="any" else sum(R.values()),{s:{f">={x}":sum(v>=x and k[0]==s for k,v in b.items()) for x in(.9,.6)} for s in tot},"of",tot)
    json.dump({x:{"/".join(k):v for k,v in b.items()} for x,b in B.items()},open("work/contam.json","w")); print("CONTAM DONE")
