"""submit_par.py <mochiko|snowflake> <plans.json>: submit ladder runs four at a time."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
kind, plans = sys.argv[1], json.load(open(sys.argv[2]))
def submit(p):
    base = ["uv", "run", "iris", "--cluster=marin", "job", "run", "--no-wait", "--target-cluster", p["cluster"], "--priority", p["priority"], "--cpu", "1", "--memory", "3g", "--max-retries", "3",
            "-e", "WANDB_MODE", "disabled", "-e", "MARIN_PREFIX", "s3://marin-us-east-02a/marin", "-e", "XLA_FLAGS", "--xla_gpu_per_fusion_autotune_cache_dir=/cache/xla/local-autotune",
            "--tracking-category", "sft", "--tracking-gh-issue", "https://github.com/marin-community/marin-logbooks/issues/125"]
    if kind == "mochiko":
        cwd = "/home/exedev/src/lf125-m25knobs"
        desc = p.get("desc") or f"Mochiko ladder SFT for the ladder-forecast study, matched to Mochi's budget share and update size: recipe {p['rec']}, {p['size']}, {p['steps']} updates of {p['batch']} sequences, data seed {p['seed']}"
    else:
        cwd = "/home/exedev/src/lf125-sf"; base += ["-e", "XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95"]
        desc = p.get("desc") or f"Snowflake ladder SFT for the ladder-forecast study, constant learning rate at Snowball's budget share: {p['size']}, {p['steps']} updates, seed {p['seed']}, recipe {p['rec']}"
    r = subprocess.run(base + ["--description", desc, "--job-name", p["run"], "--"] + p["argv"], capture_output=True, text=True, cwd=cwd, timeout=900)
    return f"{p['run']} {r.returncode} {[l for l in (r.stdout + r.stderr).splitlines() if not l.startswith('I2026')][-1:]}"
with ThreadPoolExecutor(4) as pool:
    for line in pool.map(submit, plans): print(line, flush=True)
