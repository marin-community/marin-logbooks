"""Per 10-update window summary of per-token d = trainer - sampler logprob, from d-stepN.json dump summaries.

Usage: d_windows.py <label> <dump summary dir> <train metrics jsonl>
Token-weighted: kl_k1 and frac |d| > x. max is the window max. p99 |d| (dump) is the mean of per-update p99.
p99 from logs is the mean of policy/mismatch/pooled/log_ratio_abs_p99 over the window's updates.
reward and pass@8 are window means of reward/avg_raw_reward and reward/avg_pass_at_8 from the logs.
"""

import glob
import json
import os
import re
import sys

LABEL, DUMPS, METRICS = sys.argv[1:4]
THRESHOLDS = ("0.5", "1", "2", "5", "10")
P99_KEY = "policy/mismatch/pooled/log_ratio_abs_p99"

steps = {}
for path in glob.glob(os.path.join(DUMPS, "d-step*.json")):
    steps[int(re.search(r"d-step(\d+)\.json", path).group(1))] = json.load(open(path))
logs = {}
for line in open(METRICS):
    row = json.loads(line)
    logs[int(row["trainer/global_step"])] = row

print(f"{LABEL}: dump summaries {DUMPS} (updates {min(steps)}-{max(steps)}, n={len(steps)}); log metrics {METRICS}")
print("| window | n | tokens | kl_k1 | frac>0.5 | frac>1 | frac>2 | frac>5 | frac>10 | count>2 | max | p99 abs d (dump) | p99 (log) | reward | pass@8 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for start in range(1, max(steps) + 1, 10):
    ws = [steps[u] for u in range(start, start + 10) if u in steps]
    if not ws:
        continue
    tokens = sum(s["tokens"] for s in ws)
    kl = sum(s["kl_k1"] * s["tokens"] for s in ws) / tokens
    frac = {t: sum(s["frac_abs_d_gt"][t] * s["tokens"] for s in ws) / tokens for t in THRESHOLDS}
    count2 = round(sum(s["frac_abs_d_gt"]["2"] * s["tokens"] for s in ws))
    dmax = max(s["abs_d"]["max"] for s in ws)
    p99d = sum(s["abs_d"]["p99"] for s in ws) / len(ws)
    lp = [logs[u][P99_KEY] for u in range(start, start + 10) if u in logs and P99_KEY in logs[u]]
    p99l = f"{sum(lp) / len(lp):.4f}" if lp else "n/a"
    rw = [logs[u]["reward/avg_raw_reward"] for u in range(start, start + 10) if u in logs]
    p8 = [logs[u]["reward/avg_pass_at_8"] for u in range(start, start + 10) if u in logs]
    rws = f"{sum(rw) / len(rw):.3f}" if rw else "n/a"
    p8s = f"{sum(p8) / len(p8):.3f}" if p8 else "n/a"
    end = start + 9 if len(ws) == 10 else max(u for u in range(start, start + 10) if u in steps)
    print(f"| u{start}-{end} | {len(ws)} | {tokens} | {kl:.5f} | {frac['0.5']:.2e} | {frac['1']:.2e} | {frac['2']:.2e} "
          f"| {frac['5']:.2e} | {frac['10']:.2e} | {count2} | {dmax:.2f} | {p99d:.4f} | {p99l} | {rws} | {p8s} |")
