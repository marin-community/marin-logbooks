"""Grade Step 0 and print the gate table. Usage: report.py ROOT_OR_LOCAL_DIR INPUTS OUT_DIR"""
import collections,json,math,re,statistics as st,sys,zlib
from concurrent.futures import ProcessPoolExecutor,TimeoutError
sys.path[:0]=["<workdir>/grader","<workdir>/wt"]
from exact_math_grading import Question,grade
from experiments.post_training.pedagogical_rl.step0 import Store
from transformers import AutoTokenizer
LESSON = re.compile(r"<student_thinking>(.*?)</student_thinking>(.*)", re.DOTALL)
def parse_lesson(text: str) -> tuple[str, str] | None:
    """Return the student reasoning and the final answer from a teacher reply that kept the format."""
    # Private thinking often quotes the tags, so only the visible part counts.
    _, closed, visible = text.rpartition("<|end_think|>")
    match = LESSON.search(visible) if closed else None
    if match is None:
        return None
    reasoning, answer = match[1].strip(), match[2].replace("<|eot_id|>", "").strip()
    return (reasoning, answer) if reasoning and answer else None
def boxed(answer,params,ref):
    from verifyit.spec import spec_from_table
    from verifyit.modes.grade_math import grade_math_candidate
    return grade_math_candidate(spec_from_table({"mode":"math",**params,"expected":ref}),answer)
def check(job):
    key,answer,targets,params=job; out={}
    if params is not None:
        for name,ref in targets.items():
            v=boxed(answer,params,ref); score=getattr(v,"reward",getattr(v,"score",v)); out[f"{name}_strict"]=out[f"{name}_clean"]=float(score)==1.0
        return key,out
    clean=re.sub(r"^```\w*\n?|\n?```$","",re.sub(r"^#+\s*","",answer.strip())).strip()
    for name,ref in targets.items():
        for form,text in (("strict",answer),("clean",clean)):
            try: out[f"{name}_{form}"]=grade(text,Question("",ref,"x",(),"constant")).reward==1.0
            except Exception as e: out[f"{name}_{form}"]=None
    return key,out
def jump(d,beta):
    m=max(beta*x for x in d); return math.exp(-(m+math.log(sum(math.exp(beta*x-m) for x in d)/len(d)))/beta)
pct=lambda v,q: sorted(v)[min(len(v)-1,int(q*len(v)))] if v else None
def main():
    root,inputs,out=sys.argv[1:4]
    if root.startswith("s3://"):
        from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
    I=json.load(open(inputs)); T={t["task_id"]:t for t in I["tasks"]}; S=Store(root)
    G={r["key"]:r for r in S.read("generations")}; X={r["key"]:r for r in S.read("scores")}
    tok=AutoTokenizer.from_pretrained("<workdir>/work/tok"); jobs=[]
    for k,r in G.items():
        t=T[r["task_id"]]; text=tok.decode(r["response_token_ids"],skip_special_tokens=False); r["text"]=text; r["family"]=t["family"]
        r["capped"]=r["finish_reason"]=="length"; tail=text[-12000:]; r["repeats"]=len(zlib.compress(tail.encode()))/max(1,len(tail))<.12
        L=None if r["arm"]=="plain" else parse_lesson(text); r["format"]=L is not None
        final=L[1] if L else (text.rpartition("<|end_think|>")[2].replace("<|eot_id|>","").strip() if r["arm"]=="plain" and "<|end_think|>" in text else "")
        L=None if r["capped"] else L; r["format"]=L is not None; r["lesson"]=L[0] if L else None; r["final"]=final
        if final: jobs.append((k,final,{"gold":t["answer"],**({"wrong":t["wrong_answer"]} if r["arm"]=="wrong" else {})},t.get("grader_params")))
        if k in X and (r["arm"]=="plain" or L):
            x=X[k]; d=[a-b for a,b in zip(x["top_logprob"],x["logprob"])]; r["lesson_tokens"]=len(d)
            r["G"]={b:jump(d,b) for b in (.5,1.,1.5)}; w=[d[i:i+256] for i in range(0,len(d),256)]; r["G_worst256"]=min(jump(c,1.5) for c in w); r["max_jump"]=max(d)
    with ProcessPoolExecutor(6) as ex:
        F={ex.submit(check,j):j[0] for j in jobs}
        for f,k in F.items(): G[k].update(f.result()[1])
    def row(name,rs):
        n=len(rs); s=[r for r in rs if "G" in r]; key="wrong_clean" if rs[0]["arm"]=="wrong" else "gold_clean"
        grp=collections.defaultdict(list)
        for r in s: grp[r["task_id"]].append(r["G"][1.5])
        sd=[st.pstdev(v) for v in grp.values() if len(v)>1]
        return [name,n]+[f"{sum(bool(r.get(c)) for r in rs)/n:.0%}" for c in (key.replace("clean","strict"),key,"gold_clean","capped","repeats","format")]+[pct([len(r["response_token_ids"]) for r in rs],.5),pct([r["lesson_tokens"] for r in s],.5),pct([r["lesson_tokens"] for r in s],.9)]+[f"{st.median(r['G'][b] for r in s):.2f}" if s else "-" for b in (.5,1.,1.5)]+[f"{st.mean(sd):.3f}" if sd else "-"]
    H=["arm / family","n","given answer strict","given answer clean","correct","capped","repeats","format","reply p50","scored p50","scored p90","G .5","G 1","G 1.5","G1.5 in-group sd"]
    rows=[row(a,[r for r in G.values() if r["arm"]==a]) for a in ("plain","gold","wrong") if any(r["arm"]==a for r in G.values())]
    fams=collections.Counter(r["family"] for r in G.values())
    for a in ("gold","wrong"): rows+=[row(f"{a} / {f}",rs) for f in fams for rs in [[r for r in G.values() if r["arm"]==a and r["family"]==f]] if rs]
    lines=["| "+" | ".join(map(str,x))+" |" for x in [H]+rows]; lines.insert(1,"|"+"---|"*len(H)); txt="\n".join(lines)
    n=len(I["requests"]); txt=f"replies {len(G)}/{n}, scored {len(X)}, unresolved grades {sum(r.get('gold_clean','x') is None for r in G.values())}\n\n"+txt
    for kind,rs,f in (("sampling",G.values(),"response_token_ids"),("scoring",X.values(),"reply_token_ids")):
        if rs: txt+=f"\n{kind}: {sum(len(r[f]) for r in rs)} tokens, {sum(len(r[f]) for r in rs)/max(1e-9,max(r['finished'] for r in rs)-min(r['started'] for r in rs)):.0f} tokens/s"
    print(txt); open(out+"/report.md","w").write(txt)
    with open(out+"/replies.jsonl","w") as fh:
        for r in G.values(): fh.write(json.dumps({k:v for k,v in {**r,"problem":T[r["task_id"]]["problem"],"answer":T[r["task_id"]]["answer"],"wrong_answer":T[r["task_id"]]["wrong_answer"]}.items() if k!="response_token_ids"})+"\n")
if __name__=="__main__": main()
