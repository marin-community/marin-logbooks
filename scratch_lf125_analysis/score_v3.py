"""Submit score jobs for finished -v3 ladder runs (Mochiko and Snowflake) that have no score job yet."""
import collections, csv, json, re, subprocess, sys
csv.field_size_limit(10**8)
D = "/home/exedev/Documents/lf125"
moch = json.load(open(f"{D}/v3_runs.json")) + json.load(open(f"{D}/v3_m1_runs.json"))
snow = json.load(open(f"{D}/sf_v3_runs.json"))
out = subprocess.run(["uv", "run", "iris", "--cluster=marin", "job", "list", "--prefix", "/dml/lf125", "--limit", "5000"], capture_output=True, text=True, cwd="/home/exedev/src/lf125-m25knobs").stdout
state = {l.split()[0].split("/")[2]: l.split()[1] for l in out.splitlines() if l.startswith("/dml") and l.split()[0].count("/") == 2}
old = {}
for r in csv.DictReader(open(f"{D}/sfscore_cfg.csv")):
    m = re.match(r"/dml/lf125-sfscore-(s\d+)-d(\d+)-u(\d+)-s(\d)$", r["job_id"])
    if m: old[(m.group(1), int(m.group(2)), int(m.group(4)), int(m.group(3)))] = json.loads(r["submit_argv_json"])
OLD_STEPS = {(512, 13): 30, (768, 38): 87, (512, 43): 100, (768, 125): 290}
RES = ["--gpu", "H100x8", "--cpu", "32", "--memory", "400g", "--disk", "200g", "--enable-extra-resources", "--extra", "gpu", "--max-retries", "2", "-e", "MARIN_PREFIX", "s3://marin-us-east-02a/marin",
       "--tracking-category", "evaluation", "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/125"]
jobs = []
for p in moch:
    label = p["run"].removeprefix("lf125-"); name = f"lf125-score-{label}"
    if state.get(p["run"]) != "succeeded" or name in state: continue
    a = p["argv"]; g = lambda f: a[a.index(f) + 1]
    fresh = "--optimizer-state" in a and g("--optimizer-state") == "fresh"
    step = p["steps"] if fresh else int(g("--initialize-from-checkpoint").rsplit("step-", 1)[1]) + p["steps"]
    tail = ["python", "scratch_mix25_lrsweep/score_levanter.py", "--size", p["size"], "--checkpoint", f"s3://marin-us-east-02a/marin/grug/{p['run']}/2026.12.14.1/checkpoints/step-{step}",
            "--docs", "s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_hero_heldout.jsonl", "--label", label, "--out", "s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval"]
    jobs.append((name, "/home/exedev/src/lf125-m25knobs", f"Held-out loss of a Mochiko ladder SFT checkpoint for the ladder-forecast study: {label}", tail))
for p in snow:
    w = int(p["size"][1:]); label = p["run"].removeprefix("lf125-"); name = f"lf125-sfscore-{label}"
    if state.get(p["run"]) != "succeeded" or name in state: continue
    a = old[(p["rec"], w, p["seed"], OLD_STEPS[(w, p["steps"])])]; tail = a[a.index("--") + 1:]
    i = tail.index("--checkpoint") + 1
    ck = tail[i].replace(f"-lf125-{p['rec']}-u{OLD_STEPS[(w, p['steps'])]}", f"-lf125-{p['rec']}-u{p['steps']}-const").replace("/2026.12.11.1/", "/2026.12.14.1/")
    tail[i] = re.sub(r"step-\d+$", f"step-{p['steps']}", ck); assert "-const" in tail[i] and tail[i].endswith(f"step-{p['steps']}"), tail[i]
    tail[tail.index("--label") + 1] = label
    jobs.append((name, "/home/exedev/src/lf125-sfscore", f"Held-out loss of a Snowflake ladder checkpoint for the ladder-forecast study: {label}", tail))
done = collections.Counter(state.get(p["run"]) for p in moch + snow)
print("train states", dict(done), "| to score now", len(jobs), flush=True)
if len(sys.argv) > 1 and sys.argv[1] == "dry":
    for j in jobs[:2] + jobs[-2:]: print(j[0], " ".join(j[3]))
    sys.exit()
from concurrent.futures import ThreadPoolExecutor
PLACES = [("cw-rno2a", "production"), ("cw-us-east-02a", "interactive")]
def submit(item):
    index, (name, cwd, desc, tail) = item
    cluster, priority = PLACES[index % len(PLACES)]
    cmd = ["uv", "run", "iris", "--cluster=marin", "job", "run", "--no-wait", "--target-cluster", cluster, "--priority", priority] + RES + ["--description", desc, "--job-name", name, "--"] + tail
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=600)
        return f"{name} {cluster} {r.returncode} {[l for l in (r.stdout + r.stderr).splitlines() if not l.startswith('I2026')][-1:]}"
    except subprocess.TimeoutExpired:
        return f"{name} {cluster} TIMEOUT"
with ThreadPoolExecutor(4) as pool:
    for line in pool.map(submit, enumerate(jobs)):
        print(line, flush=True)
