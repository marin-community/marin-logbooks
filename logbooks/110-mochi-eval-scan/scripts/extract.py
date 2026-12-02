"""Extract samples/steps from each downloaded mochi eval archive into flat parquet files."""
import sys, json
from pathlib import Path
import pyarrow.parquet as pq
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
configure_coreweave_s3()

T = Path(sys.argv[1])
out = T / "flat"; out.mkdir(exist_ok=True)
summary = []
from concurrent.futures import ThreadPoolExecutor
B = "s3://marin-us-east-02a/marin/evals/"
names = [l.strip().strip("/") for l in open(T / "roots.txt") if l.strip()]
def one(name):
    class D: pass
    d = D(); d.name = name.replace("/", "__")
    rec = {"run": name}
    try:
        v = ReadView(B + name)
        rec["tables"] = list(v.table_names()); rec["sealed"] = v.is_sealed()
        for t in ("samples", "steps", "rollouts_v1"):
            if t in rec["tables"]:
                tab = v.scan(t)
                if tab is not None:
                    pq.write_table(tab, out / f"{d.name}.{t}.parquet")
                    rec[t] = tab.num_rows
    except Exception as e:
        rec["error"] = repr(e)[:300]
    print(json.dumps(rec)[:300], flush=True)
    return rec
with ThreadPoolExecutor(8) as ex:
    summary = list(ex.map(one, names))
(T / "summary.json").write_text(json.dumps(summary, indent=1))
