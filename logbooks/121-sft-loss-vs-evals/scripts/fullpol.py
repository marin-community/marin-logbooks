import os, json, collections
from concurrent.futures import ThreadPoolExecutor
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3

configure_coreweave_s3()
T = os.environ.get("WORK_DIR", ".") + "/"
R = json.load(open(T + "archive_index.json"))
CK = {
    "sft0921": ("Grug-67B-A2B-Datakit-SFT-262K-2026.09.21", "eval-policy-2026-10-23-verified"),
    "sft1005": ("Grug-67B-A2B-Datakit-SFT-262K-2026.10.05", "eval-policy-2026-10-23-verified"),
    "dare": ("Merge-Campaign3-DARE-Linear-02", "eval-policy-2026-10-23-verified"),
    "v011": ("Marin-Snowball-67B-A2B-v0.1.1", "eval-policy-2026-10-23-verified"),
    "v01": ("@open-athena/Marin-Snowball-67B-A2B-v0.1", "marin-2026-11-30"),
    "f000": ("grug-sft-continue-161770-control-f000", "marin-2026-11-30"),
    "inv20": ("snowball-inventory/2026.11.20.4", "marin-2026-11-30"),
}
jobs = []
for k, (pat, ver) in CK.items():
    for r in R:
        if r["ver"] != ver or r["st"] != "succeeded":
            continue
        if pat.startswith("@"):
            if r["loc"] != pat[1:]:
                continue
        elif pat not in r["loc"]:
            continue
        jobs.append((k, ver, r["dir"], r["ev"]))
print(collections.Counter(k for k, *_ in jobs))


def load(j):
    k, ver, d, ev = j
    try:
        t = (
            ReadView("s3://marin-us-east-02a/marin/evals/" + d + "/results")
            .scan("samples")
            .select(["doc_id", "grading", "metrics", "correct"])
            .to_pylist()
        )
    except Exception as e:
        return k, ver, ev, None, "err " + repr(e)[:80]
    items = collections.defaultdict(list)
    for row in t:
        g = (row["grading"] or {}).get("metric")
        m = dict(row["metrics"] or [])
        s = m.get(g) if g in m else (float(row["correct"]) if row["correct"] is not None else None)
        if s is not None:
            items[row["doc_id"]].append(float(s))
    return k, ver, ev, {i: sum(v) / len(v) for i, v in items.items()}, "ok"


with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(load, jobs))
print(collections.Counter(s.split(" ")[0] for *_, s in res))
for k, ver, ev, v, s in res:
    if s != "ok":
        print("  fail", k, ev, s)
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for k, ver, ev, v, s in res:
    if v:
        agg[(k, ver)][ev].append((100 * sum(v.values()) / len(v), len(v)))
out = {
    f"{k}|{ver}": {ev: dict(score=sum(a for a, _ in xs) / len(xs), runs=len(xs), items=max(n for _, n in xs)) for ev, xs in d.items()}
    for (k, ver), d in agg.items()
}
json.dump(out, open(T + "fullpol.json", "w"), indent=1)
for key, d in out.items():
    print(key, len(d), sorted(d))
