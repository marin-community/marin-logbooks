"""Check the evidence behind the issue, using only included records."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

def count(rows, key):
    return sum(int(r[key]) for r in rows)

selected = read("provenance")
reference = read("reference")
assert len({r["run_label"] for r in selected}) == 414
assert {r["git_sha"][:12] for r in reference} == {"f6e7bcf5432c"}
assert all(r["git_dirty"] == "False" and r["step_succeeded"] == "True" for r in reference)
reference_ids = {r["run_label"] for r in reference}
assert all(r["run_label"] in reference_ids for r in selected if r["git_sha"].startswith("f6e7bcf"))
assert all(r["on_label"] in reference_ids for r in read("thinking"))
assert sum(r["fallback"] == "True" for r in selected) == 16
assert sum(r["model"].startswith("mochi-") and r["n_infra_error"] == "1" for r in selected) == 1
for key, n in (("priority-tb", 5), ("priority-ot", 1)):
    cases = read(key)
    assert count([r for r in cases if r["in_table"]=="True"],"n")==n
    for r in cases:
        assert (r["run_label"] in {x["run_label"] for x in selected}) == (r["in_table"] == "True")
tb = [r for r in read("run-coverage") if r["benchmark"] == "tb2"]
assert (count(tb,"n"),count(tb,"positive"),count(tb,"tb_flags")) == (4806,2028,7)
assert read("lineage")==[{"exclusion_list_size":"2920","selected_matches":"0","recorded_attempt_matches":"0"}]
assert count([r for r in read("code-checks") if r["identified_python"]=="True"],"n")==77
for row in read("material"):
    if row["screened_repo_hit"] == row["public_key_or_rubric"] == "True":
        print("Public material", row["benchmark"], row["n"])
for bench, expected in [("ds-1000",15),("ot-tblite",4)]:
    assert count([r for r in read("agent-components") if r["benchmark"]==bench and r["test_match"]=="True"],"n")==expected
q = [r for r in read("gpqa-questions") for _ in range(int(r["n"]))]
assert len(q)==198
for n in range(4):
    items = [r for r in q if int(r["caps"]) == n]
    print("GPQA", n, "cap(s)",len(items),[sum(float(r[k]) for r in items) for k in ("sft_correct","rl_correct")])
assert count(q,"sft_capped_flags")==118
assert int(next(r["passes"] for r in read("probe-results") if r["reply"]=="OK"))==113
assert count([r for r in read("ifbench-rows") if r["passes_any"]=="True"],"n")==127
judges = [r for r in read("judge-summary") if r["benchmark"] != "all"]
assert [count(judges,k) for k in ("runs","selected","scored","judge_finishes","nonstop_scored")] == [96,51030,51025,75255,0]
assert count(read("facts"),"sentences")==162642 and count(read("facts"),"unknown")==0
ep=[r for r in read("episode") for _ in range(int(r["n"]))]
timeouts=[r for r in ep if r["timeout"]=="True"]
assert (len(ep),len(timeouts),sum(r["unanswered"]=="True" for r in timeouts),sum(r["credit"]=="True" for r in timeouts)) == (1036,476,419,79)
print("Original comparison panel",median(float(r["episode_pct"]) for r in read("deadline-rates")
      if r["benchmarks"]=="6" and r["model"] not in ("105","150","200","SFT")))
assert count([r for r in read("science") if r["model"].startswith("beam") and r["last_tool"]=="bash"],"n")==45
mini = [r for r in read("eval_mini") if r["step"]=="200"]
assert count(mini,"n_scored") == 838
print("Mini chat and agent means", [100*mean(float(r["score"]) for r in mini if (r["metric"]=="reward")==a) for a in (False,True)])
assert {r["run_label"] for r in read("eval_mini")} == {r["run_label"] for r in read("mini_times")}

for k,v in json.loads((ROOT/"phase2_3_full_analysis.json").read_text())["comparisons"].items():
    assert v["paired_scored_trials"]==v["paired_wins_a"]+v["paired_wins_b"]+v["paired_ties"]
print("Checks passed")
