"""Recompute summary tables and contrasts from frozen scores. Run with Python 3.12."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import correlation, mean

HERE = Path(__file__).resolve().parent
AGENTS = {"tb2", "ds-1000", "swebench-pro-hard", "swebench-science", "ot-tblite", "swebench-multilingual"}
FLAGGED = {"multichallenge", "longbench-v2", "ifbench", "physics-verified", "ds-1000", "livecodebench",
           "swebench-multilingual", "imo-answerbench", "ot-tblite"}

def read(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def write(name, data):
    with (HERE / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def matrix(data):
    scores = {(r["model"], r["evaluation"]): 100 * float(r["score"]) for r in data}
    assert len(data) == len(scores) == 414 and all(0 <= v <= 100 for v in scores.values())
    assert all(r["verdict"] == "valid" for r in data)
    return scores

rows = read("provenance")
scores = matrix(rows)
prior = matrix(read("reference"))
models = list(dict.fromkeys(r["model"] for r in rows))
tasks = list(dict.fromkeys(r["evaluation"] for r in rows))
assert len(models) == 18 and len(tasks) == 23 and set(tasks[14:]) == FLAGGED
assert all(int(r["n_infra_error"]) <= 0.02 * int(r["n_attempted"]) for r in rows)
assert all(int(r["n_scored"]) + int(r["n_infra_error"]) == int(r["n_attempted"]) for r in rows)
print(Counter(r["git_sha"][:12] for r in rows), sum(int(r["n_infra_error"]) for r in rows), "infra errors")
print("Fallbacks", Counter(r["model"] for r in rows if r["fallback"] == "True"))
print("GLM", Counter(r["date_utc"][:10] for r in rows if r["model"] == "glm-5.3-flash"))
panels = {"all": tasks, "chat": sorted(set(tasks) - AGENTS), "agents": sorted(AGENTS),
          "other14": tasks[:14], "flagged9": tasks[14:]}
def means(grid, model):
    return {k: mean(grid[model, b] for b in bs) for k, bs in panels.items()}

values = {m: means(scores, m) for m in models}
rank = sorted(models, key=lambda m: -values[m]["all"])
summary = []
for m in rank:
    row = dict(model=m, **values[m], rank=rank.index(m)+1,
               rank14=1+sum(v["other14"] > values[m]["other14"] for v in values.values()))
    summary.append(row)
    print(m, *(round(v, 3) for v in list(row.values())[1:]))
write("summary", summary)
write("matrix", [dict(benchmark=b, **{m: scores[m, b] for m in models}) for b in tasks])
for m in models[:5]:
    print(m, "original", *(round(v, 3) for v in means(prior, m).values()))
    shared = [r["evaluation"] for r in rows if r["model"] == m and r["fallback"] == "False"]
    for k in ("chat", "agents"):
        keys = set(shared) & set(panels[k])
        print(k, len(keys), "matched change", round(mean(scores[m,b]-prior[m,b] for b in keys), 3))
for b in tasks:
    print(b, *(round(scores[m,b], 2) for m in models[:4]), round(scores[models[3],b]-scores[models[0],b], 2))

for k in panels:
    print(k, values[models[3]][k] - values[models[0]][k])
for name, grid in (("selected", scores), ("original", prior)):
    for panel in (set(tasks)-{"livecodebench","imo-answerbench","ifbench"}, AGENTS-{"swebench-multilingual"}):
        print(name, len(panel), mean(grid[models[3],b]-grid[models[0],b] for b in panel))
for step in (0,10,30,45,55,105,130,200):
    group = [r for r in read("eval_mini") if int(r["step"]) == step]
    assert len(group) == 23
    print("Mini", step, mean(float(r["score"]) for r in group)*100)
    if step in (10,30):
        pairs = [r for r in read("mini_behavior") if int(r["step"]) == step]
        totals = {k: sum(float(r[k]) for r in pairs) for k in ("points","sft_loop","rl_loop","loop_gain","loop_loss","cap_gain","cap_loss","other_chat","agents")}
        print(totals)
for condition in ("all","precision","no_glm","both"):
    series = [r for r in read("progress_index") if r["score"]]
    if condition in ("precision", "both"):
        series = [r for r in series if r["match"] == "same_repository"]
    if condition in ("no_glm", "both"):
        series = [r for r in series if r["model"] != "glm-5.3-flash"]
    print(condition, len(series), *(correlation([float(r["score"]) for r in series],
        [values[r["model"]]["all"] for r in series], method=method) for method in ("linear","ranked")))
mc = read("thinking")
assert len(mc) == 18 and all(int(r["n_common"]) == 266 for r in mc)
for group in (mc, [r for r in mc if r["model"].startswith("mochi-")]):
    print("thinking",len(group),100*mean(int(r["off_correct"])-int(r["on_correct"]) for r in group)/266,
          sum(int(r["on_empty_final"]) for r in group), sum(int(r["off_empty_final"]) for r in group))
for k, v in json.loads((HERE/"phase2_3_full_analysis.json").read_text())["comparisons"].items():
    print(k, v["paired_scored_trials"], v["paired_tasks"], v["reward_diff_pp_b_minus_a"], v["timeout_diff_pp_b_minus_a"])
