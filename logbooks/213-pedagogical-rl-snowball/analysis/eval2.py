"""Stage 2 test table. Usage: eval2.py OUT_DIR NAME=ROOT [NAME=ROOT ...]. The first name is the baseline. Automated statistics only."""
import collections as c,gzip,json,os,random,re,sys,zlib,numpy as np
from concurrent.futures import ProcessPoolExecutor
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
import report
from grade2 import BOX,clean
from experiments.post_training.pedagogical_rl.step0 import Store
def main():
    from transformers import AutoTokenizer
    out=sys.argv[1]; os.makedirs(out,exist_ok=True); runs=[x.split("=",1) for x in sys.argv[2:]]; tok=AutoTokenizer.from_pretrained(P+"work/tok")
    if any(r.startswith("s3://") for _,r in runs):
        from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
    I=json.load(gzip.open(P+"wt/experiments/post_training/pedagogical_rl/stage2_eval_inputs.json.gz","rt")); T={t["task_id"]:t for t in I["tasks"]}; A={}
    print("| run | mode | n | correct | capped at 32K | finished, no box | tokens p50 | repeats among capped |\n"+"|---"*8+"|")
    for name,root in runs:
        G=Store(root).read("generations"); assert len({r["key"] for r in G})==len(G); rows=[]; jobs=[]
        for r in G:
            text=tok.decode(r["response_token_ids"],skip_special_tokens=False); stop=r["finish_reason"]=="stop"; b=BOX.findall((clean(text) or "") if stop else ""); tail=text[-12000:]
            rows.append(dict(key=r["key"],task=r["task_id"],arm=r["arm"],stop=stop,box=bool(b),n=len(r["response_token_ids"]),loop=not stop and len(zlib.compress(tail.encode()))/max(1,len(tail))<.12,gold=False))
            if b: t=T[r["task_id"]]; jobs.append((r["key"],b[-1],{"gold":t["answer"]},t["grader_params"]))
        with ProcessPoolExecutor(6) as ex: ok={k:o["gold_clean"] for k,o in ex.map(report.check,jobs,chunksize=16)}
        for r in rows: r["gold"]=bool(ok.get(r["key"]))
        json.dump(rows,open(f"{out}/{name}.json","w"))
        for a in("nothink","think"):
            R=[r for r in rows if r["arm"]==a]; q=[r for r in R if not r["stop"]]; d=c.defaultdict(list); [d[r["task"]].append(r["gold"]) for r in R]; A[name,a]=d
            if R: print(f"| {name} | {a} | {len(R)} | {np.mean([r['gold'] for r in R]):.1%} | {len(q)/len(R):.1%} | {sum(r['stop'] and not r['box'] for r in R)} | {int(np.median([r['n'] for r in R]))} | {sum(r['loop'] for r in q)}/{len(q)} |")
    base=runs[0][0]; rng=random.Random(0)
    def ci(x,y,a):
        d=[np.mean(A[x,a][t])-np.mean(A[y,a][t]) for t in T if A[x,a][t] and A[y,a][t]]; b=sorted(np.mean(rng.choices(d,k=len(d))) for _ in range(4000)); print(f"{a}: {x} minus {y}: {np.mean(d):+.1%} [{b[100]:+.1%}, {b[3899]:+.1%}] over {len(d)} tasks")
    for a in("nothink","think"):
        for name,_ in runs[1:]: ci(name,base,a)
    if len(runs)==3: [ci(runs[1][0],runs[2][0],a) for a in("nothink","think")]
if __name__=="__main__": main()
