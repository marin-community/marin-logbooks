"""EvalLite table from saved metrics. Usage: evallite_table.py DIR NAME [NAME ...]. First name is the baseline. Scores only."""
import glob,sys,math,pyarrow.parquet as pq
d,*N=sys.argv[1:]; M={n:{} for n in N}
for n in N:
    for p in glob.glob(f"{d}/{n}/metrics-*.parquet"):
        for r in pq.read_table(p).to_pylist(): M[n][r.get("name") or r.get("metric") or r.get("key")]=r["value"]
C=sorted({k[5:].rsplit("/",1)[0] for k in M[N[0]] if k.startswith("eval/") and k.endswith("/sequences")})
print("| cohort | n | "+" | ".join(f"{n} score" for n in N)+" | "+" | ".join(f"{n} cut off" for n in N)+" | "+" | ".join(f"{n} mean tokens" for n in N)+" |")
g=lambda n,c,k:M[n].get(f"eval/{c}/{k}",float("nan"))
for c in C: print(f"| {c.split('/')[-1][:48]} | {g(N[0],c,'sequences'):.0f} | "+" | ".join(f"{100*g(n,c,'avg_score'):.1f}" for n in N)+" | "+" | ".join(f"{100*g(n,c,'length_stop_fraction'):.0f}%" for n in N)+" | "+" | ".join(f"{g(n,c,'response_tokens_mean'):.0f}" for n in N)+" |")
print("other:",{k:[round(M[n].get(k,math.nan),4) for n in N] for k in M[N[0]] if ("mean" in k or "all" in k or "family" in k) and not any(c in k for c in C) and k.startswith("eval")})
