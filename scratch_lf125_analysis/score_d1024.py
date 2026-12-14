"""Submit score jobs for finished d1024 Snowflake runs that have no score job yet."""
import csv, json, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
csv.field_size_limit(10**8)
D = "/home/exedev/Documents/lf125"
runs = json.load(open(f"{D}/sf_d1024_runs.json"))
out = subprocess.run(["uv", "run", "iris", "--cluster=marin", "job", "list", "--prefix", "/dml/lf125", "--limit", "6000"], capture_output=True, text=True, cwd="/home/exedev/src/lf125-sf").stdout
state = {l.split()[0].split("/")[2]: l.split()[1] for l in out.splitlines() if l.startswith("/dml") and l.split()[0].count("/") == 2}
old = {}
for r in csv.DictReader(open(f"{D}/sfscore_cfg.csv")):
    m = re.match(r"/dml/lf125-sfscore-(s\d+)-d768-u(\d+)-s(\d)$", r["job_id"])
    if m: old[(m.group(1), int(m.group(3)), int(m.group(2)))] = json.loads(r["submit_argv_json"])
OLD = {93: 87, 309: 290}
RES = ["--gpu", "H100x8", "--cpu", "32", "--memory", "400g", "--disk", "200g", "--enable-extra-resources", "--extra", "gpu", "--max-retries", "2", "-e", "MARIN_PREFIX", "s3://marin-us-east-02a/marin",
       "--tracking-category", "evaluation", "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/125"]
jobs = []
for p in runs:
    label = p["run"].removeprefix("lf125-"); name = f"lf125-sfscore-{label}"
    if state.get(p["run"]) != "succeeded" or name in state: continue
    a = old[(p["rec"], p["seed"], OLD[p["steps"]])]; tail = a[a.index("--") + 1:]
    i = tail.index("--checkpoint") + 1
    ck = tail[i].replace("/d768/", "/d1024/").replace(f"-lf125-{p['rec']}-u{OLD[p['steps']]}", f"-noclip-lf125-{p['rec']}-u{p['steps']}-const").replace("lr1.19e-05", "lr7.95e-06").replace("/2026.12.11.1/", "/2026.12.14.2/")
    tail[i] = re.sub(r"step-\d+$", f"step-{p['steps']}", ck); assert "/d1024/" in tail[i] and "lr7.95e-06" in tail[i] and "noclip" in tail[i], tail[i]
    tail[tail.index("--width") + 1] = "1024"; tail[tail.index("--label") + 1] = label
    jobs.append((name, f"Held-out loss of a Snowflake d1024 ladder checkpoint for the ladder-forecast study: {label}", tail))
import collections
print("train", dict(collections.Counter(state.get(p["run"]) for p in runs)), "| to score now", len(jobs), flush=True)
if len(sys.argv) > 1: print(" ".join(jobs[0][2]) if jobs else "none"); sys.exit()
PLACES = [("cw-rno2a", "production"), ("cw-us-east-02a", "interactive")]
def submit(item):
    k, (name, desc, tail) = item; cluster, prio = PLACES[k % 2]
    cmd = ["uv", "run", "--project", "/home/exedev/src/lf125-sf", "iris", "--cluster=marin", "job", "run", "--no-wait", "--target-cluster", cluster, "--priority", prio] + RES + ["--description", desc, "--job-name", name, "--"] + tail
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd="/home/exedev/src/lf125-sfscore", timeout=600)
        return f"{name} {r.returncode} {[l for l in (r.stdout + r.stderr).splitlines() if not l.startswith('I2026')][-1:]}"
    except subprocess.TimeoutExpired: return f"{name} TIMEOUT"
with ThreadPoolExecutor(4) as pool:
    for line in pool.map(submit, enumerate(jobs)): print(line, flush=True)
