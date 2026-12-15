"""score_any.py <plans.json>...: submit a held-out score job for each finished Snowflake run that has none yet."""
import collections, json, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
plans = [p for f in sys.argv[1:] if not f.startswith("--") for p in json.load(open(f))]
out = subprocess.run(["uv", "run", "iris", "--cluster=marin", "job", "list", "--prefix", "/dml/lf125", "--limit", "8000"], capture_output=True, text=True, cwd="/home/exedev/src/lf125-sf", timeout=300).stdout
state, child = {}, {}
for l in out.splitlines():
    if not l.startswith("/dml/"): continue
    parts = l.split()[0].split("/")
    if len(parts) == 3: state[parts[2]] = l.split()[1]
    elif len(parts) == 4: child[parts[2]] = parts[3]
DOCS = "s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/heldout/docs_snowball_heldout_262k.jsonl"
RES = ["--gpu", "H100x8", "--cpu", "32", "--memory", "400g", "--disk", "200g", "--enable-extra-resources", "--extra", "gpu", "--max-retries", "2", "-e", "MARIN_PREFIX", "s3://marin-us-east-02a/marin",
       "--tracking-category", "evaluation", "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/125"]
jobs = []
for p in plans:
    label = p["run"].removeprefix("lf125-"); name = f"lf125-sfscore-{label}"
    if state.get(p["run"]) != "succeeded" or name in state: continue
    width = p["size"][1:]; version = p["argv"][p["argv"].index("--version") + 1]
    m = re.match(rf"grug-train-users-dml-snowflake-lr-sweep-d{width}-(.+)-{re.escape(version)}$", child[p["run"]])
    assert m, child[p["run"]]
    ck = f"s3://marin-us-east-02a/marin/users/dml/snowflake-lr-sweep/d{width}/{m.group(1)}/{version}/checkpoints/step-{p['steps']}"
    tail = ["python", "-m", "scratch_lrsweep.score_levanter", "--width", width, "--checkpoint", ck, "--docs", DOCS, "--tokenizer", "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18/tokenizer.json",
            "--label", label, "--out", "s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval-snowflake", "--capacity-factor", "1.0"]
    jobs.append((name, f"Held-out loss of a Snowflake d{width} ladder checkpoint for the ladder-forecast study: {label}", tail))
print("train", dict(collections.Counter(state.get(p["run"]) for p in plans)), "| scored or scoring", sum(f"lf125-sfscore-{p['run'].removeprefix('lf125-')}" in state for p in plans), "| to score now", len(jobs), flush=True)
if "--dry" in sys.argv: print(" ".join(jobs[0][2]) if jobs else "none"); sys.exit()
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
