"""Reconcile MultiChallenge blanks and both scoring conditions."""
import csv
from pathlib import Path
from statistics import mean

def rows(name):
    with Path(__file__).with_name(name).open() as f:
        return list(csv.DictReader(f))

trials = [r for r in rows("multichallenge-stops.csv") for _ in range(int(r["n"]))]
study = rows("thinking.csv")
assert len(study) == 18 and len(trials) == 1064
for r in study:
    assert int(r["n_common"]) == int(r["on_n_scored"]) == int(r["off_n_scored"]) == 266
    assert int(r["on_correct"]) == int(r["both_pass"]) + int(r["on_only"])
    assert int(r["off_correct"]) == int(r["both_pass"]) + int(r["off_only"])
    assert int(r["net_diff"]) == int(r["off_correct"]) - int(r["on_correct"])
others = [r for r in study if not r["model"].startswith("mochi-sft-")]
for group in [others, [r for r in others if "deepseek" not in r["model"]]]:
    delta = [-100 * int(r["net_diff"]) / 266 for r in group]
    print("Default scored higher", sum(v > 0 for v in delta), "of", len(group), "mean advantage", mean(delta))
for label in ["SFT", "105", "150", "200"]:
    model = "mochi-sft-step400407" + ("" if label == "SFT" else "-big-mochi-rl-step" + label)
    row = next(r for r in study if r["model"] == model)
    group = [t for t in trials if t["model"] == label]
    assert len(group) == 266
    blanks = [t for t in group if t["empty"] == "True"]
    assert len(blanks) == int(row["on_empty_final"])
    assert all(t["reasoning"] == "True" for t in blanks)
    assert sum((t["passed"]=="True") for t in group) == int(row["on_correct"])
    assert sum((t["passed"]=="True") for t in blanks) == int(row["on_empty_final_yes"])
    normal = sum(t["normal"]=="True" for t in blanks)
    print(label, "passes", row["on_correct"], row["off_correct"], "blanks", len(blanks), row["off_empty_final"],
          "normal ends among blanks", normal, "credited blanks", row["on_empty_final_yes"])


selected = rows("multichallenge-selected.csv")
assert len(selected) == 4
scores = {row["run_label"]:float(row["score"]) for row in rows("provenance.csv")
          if row["model"].startswith("mochi-sft-") and row["evaluation"]=="multichallenge"}
assert {r["run_label"] for r in selected} == scores.keys()
for row in selected:
    n = int(row["trials"])
    assert n == 266 and abs(float(row["passes"])/n - scores[row["run_label"]]) < 1e-10
    assert int(row["blanks"]) == int(row["with_reasoning"]) == int(row["normal_end"]) + int(row["length_stop"])
    print(row["model"], "selected score", round(100 * int(row["passes"])/n, 2),
          "if blanks earn zero", round(100 * (int(row["passes"]) - int(row["credited"]))/n, 2))
