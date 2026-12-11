import os, re, json, collections, pickle, fsspec
from concurrent.futures import ThreadPoolExecutor
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
configure_coreweave_s3(); fs = fsspec.filesystem("s3")
T = os.environ.get("WORK_DIR", ".") + "/"
dirs = sorted(set(l.strip().rstrip("/") for l in open(T + "evals_ls2.txt") if l.strip()))
# checkpoint key -> (model, x, regex on dir name)
CK = {
 "sb-muonh1x":  ("snowball", 0.6475, r"^task664-s[01]-muonh1x-ctl-s2-"),
 "sb-bank100x": ("snowball", 0.4937, r"^task664-s[01]-bank100x-r3-"),
 "sb-muonh10x": ("snowball", 0.5310, r"^task682-s0-muonh10x-"),
 "sb-muonh300x":("snowball", 0.5404, r"^task682-s0-muonh300x-"),
 "sb-adam0p3x": ("snowball", 0.5341, r"^task682-s0-adam0p3x-"),
 "sb-adam1x":   ("snowball", 0.4879, r"^task682-s0-adam1x-armE-s2-"),
 "sb-adam3x":   ("snowball", 0.5073, r"^task682-s0-adam3x-"),
 "sb-adam10x":  ("snowball", 0.5780, r"^task682-s0-adam10x-"),
 "sb-mixctl":   ("snowball", 0.4884, r"^\d{8}-\d{6}-snowball-12677-control-c150-mini-r[12]-"),
 "sb-mixclean": ("snowball", 0.4982, r"^\d{8}-\d{6}-snowball-12677-clean-r2-c150-mini-r[12]-"),
 "sb-wmh10x":   ("snowball", 0.5202, r"^task817-mini-wmh10x-"),
 "mo-r20":      ("mochi", 0.3424, r"^\d{8}-\d{6}-mochi-fresh-adam-r20-step1000-"),
 "mo-muonh":    ("mochi", 0.3730, r"^\d{8}-\d{6}-mochi-muonh-r20-step1000-"),
 "mo-bank100x": ("mochi", 0.3507, r"^\d{8}-\d{6}-mochi-bank100x-step1000-"),
 "mo-684v4e":   ("mochi", 0.3456, r"^\d{8}-\d{6}-mochi-684v4e-step1000-"),
 "mo-400407":   ("mochi", 0.3013, r"^\d{8}-\d{6}-mochi-sft-step400407-[0-9a-f]{32}-"),
}
jobs = [(k, d) for k, (_, _, rx) in CK.items() for d in dirs if re.search(rx, d)]
print("dirs matched:", collections.Counter(k for k, _ in jobs))
def load(j):
    k, d = j
    base = "marin-us-east-02a/marin/evals/" + d
    try: r = json.loads(fs.cat(base + "/record.json"))
    except Exception: return k, d, None, "norecord"
    if r.get("version") != "marin-2026-11-30-mini": return k, d, None, f"version {r.get('version')}"
    if r.get("status") != "succeeded": return k, d, None, f"status {r.get('status')}"
    ev = (r.get("eval") or {}).get("name")
    try:
        t = ReadView("s3://" + base + "/results").scan("samples").select(["doc_id", "grading", "metrics", "correct"]).to_pylist()
    except Exception as e: return k, d, None, "read " + repr(e)[:60]
    items = collections.defaultdict(list)
    for row in t:
        g = (row["grading"] or {}).get("metric"); m = dict(row["metrics"] or [])
        s = m.get(g) if g in m else (float(row["correct"]) if row["correct"] is not None else None)
        if s is not None: items[row["doc_id"]].append(float(s))
    return k, d, (ev, {i: sum(v) / len(v) for i, v in items.items()}), "ok"
with ThreadPoolExecutor(16) as ex: res = list(ex.map(load, jobs))
print(collections.Counter(s.split()[0] for _, _, _, s in res))
pickle.dump({"CK": CK, "res": res}, open(T + "pereval_raw.pkl", "wb"))
# per checkpoint per eval: mean over runs of item-mean
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for k, d, v, s in res:
    if v and v[1]: agg[k][v[0]].append((sum(v[1].values()) / len(v[1]), len(v[1])))
evals = sorted({e for k in agg for e in agg[k]})
print("evals:", len(evals), evals)
for k in CK:
    print(f"{k:12s}", " ".join(f"{e[:8]}:{sum(a for a,_ in agg[k][e])/len(agg[k][e]):.2f}/{len(agg[k][e])}" if agg[k].get(e) else f"{e[:8]}:--" for e in evals))
json.dump({k: {e: dict(score=sum(a for a, _ in v) / len(v), runs=len(v), items=max(n for _, n in v)) for e, v in agg[k].items()} for k in agg}, open(T + "pereval.json", "w"), indent=1)
