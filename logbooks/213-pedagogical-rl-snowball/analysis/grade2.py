"""Stage 2 lessons: grade, filter and count. Usage: grade2.py GENERATIONS_ROOT OUT_DIR. Automated statistics only; never prints lesson text."""
import collections as c,gzip,json,os,random,re,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
P="<workdir>/"; sys.path[:0]=[P,P+"wt"]
import report
from experiments.post_training.pedagogical_rl.step0 import Store,visible_text
BOX=re.compile(r"\\boxed\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}")
# Headings that mark a pasted planning section, words that reveal the teacher setup, and stray special tokens.
FLAGS=dict(plan=re.compile(r"private (thinking|thought|reasoning|notes)|^\W*(plan|thinking|internal (thinking|reasoning))\W*$",re.I|re.M),
    role=re.compile(r"\bstudent('s)?\b.{0,20}\b(reasoning|voice|solution|thinking)|\bteacher\b",re.I),
    leak=re.compile(r"(given|provided|stated|known|correct|target|expected) (final )?answer|the hint|answer (is|was) given|we are told the answer",re.I),token=re.compile(r"<\|"))
clean=lambda s: visible_text(re.sub(r"<\|(eom_id|end_of_text)\|>$","",s))
def flags(v,problem=""):
    # A word problem may itself be about students or teachers.
    skip={"role"} if re.search(r"student|teacher",problem,re.I) else set()
    return [k for k,r in FLAGS.items() if k not in skip and r.search(v)]
def main():
    from transformers import AutoTokenizer
    root,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
    if root.startswith("s3://"):
        from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
    tok=AutoTokenizer.from_pretrained(P+"work/tok"); E=tok.convert_tokens_to_ids("<|end_think|>")
    I=json.load(gzip.open(P+"wt/experiments/post_training/pedagogical_rl/stage2_inputs.json.gz","rt")); T={t["task_id"]:t for t in I["tasks"]}
    G=Store(root).read("generations"); assert len({r["key"] for r in G})==len(G); rows=[]; jobs=[]
    for r in G:
        ids=r["response_token_ids"]; t=T[r["task_id"]]; stop=r["finish_reason"]=="stop"; v=clean(tok.decode(ids,skip_special_tokens=False)) if stop else None
        b=BOX.findall(v or ""); k=ids.index(E) if E in ids else 0
        rows.append(dict(key=r["key"],task=r["task_id"],arm=r["arm"],stop=stop,n=len(ids),nthink=k,vis=len(ids)-k,flags=flags(v or "",t["problem"]),boxes=len(b),lesson=v,sec=r["finished"]-r["started"],started=r["started"],finished=r["finished"],gold=False))
        if b: jobs.append((r["key"],b[-1],{"gold":t["answer"]},t["grader_params"]))
    with ProcessPoolExecutor(6) as ex: ok={k:o["gold_clean"] for k,o in ex.map(report.check,jobs,chunksize=8)}
    for r in rows: r["gold"]=bool(ok.get(r["key"])); r["use"]=r["gold"] and not r["flags"]
    json.dump(rows,open(out+"/rows.json","w")); print(f"replies {len(G)}/{len(I['requests'])}, tokens {sum(r['n'] for r in rows)}, wall {(max(r['finished'] for r in rows)-min(r['started'] for r in rows))/60:.0f} min")
    m=lambda v:int(np.median(v)) if len(v) else None
    print("| arm | n | capped at 32K | correct | usable | thinking p50 | lesson p50 | lesson p90 | flags among correct |\n"+"|---"*9+"|")
    for a in("answer","problem"):
        R=[r for r in rows if r["arm"]==a]; f=[r for r in R if r["stop"]]; g=[r for r in R if r["gold"]]; u=[r["vis"] for r in R if r["use"]]
        if R: print(f"| {a} | {len(R)} | {1-len(f)/len(R):.0%} | {len(g)} ({len(g)/len(R):.0%}) | {len(u)} | {m([r['nthink'] for r in f])} | {m(u)} | {int(np.percentile(u,90)) if u else None} | {dict(c.Counter(x for r in g for x in r['flags']))} |")
    A,B=({r["task"] for r in rows if r["arm"]==a and r["use"]} for a in("answer","problem")); print("tasks usable in both",len(A&B),"| only answer",len(A-B),"| only problem",len(B-A))
if __name__=="__main__": main()
