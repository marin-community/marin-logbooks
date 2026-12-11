import os, json, fsspec
from concurrent.futures import ThreadPoolExecutor
from rigging.filesystem.s3_compat import configure_coreweave_s3
configure_coreweave_s3(); fs = fsspec.filesystem("s3")
T = os.environ.get("WORK_DIR", ".") + "/"
dirs = sorted(set(l.strip().rstrip("/") for l in open(T + "evals_ls2.txt") if l.strip()))
def rec(d):
    try: r = json.loads(fs.cat("marin-us-east-02a/marin/evals/" + d + "/record.json"))
    except Exception: return None
    return dict(dir=d, loc=r["model"]["location"], ver=r.get("version"), ev=(r.get("eval") or {}).get("name"), st=r.get("status"), t=r.get("created_at"))
with ThreadPoolExecutor(64) as ex: R = [r for r in ex.map(rec, dirs) if r]
json.dump(R, open(T + "archive_index.json", "w"))
print(len(R))
