"""Per-source Micro210 scores for the plotted Snowball ablations.

Input: a directory of each run's ``aggregated_results.jsonl`` (from
``<run>/exports/dumped_evals/eval_only/``), named ``<group>__<run>.jsonl``, plus the
32 (label, held-out loss, run-1 score, run-2 score) rows in ``page/build.py``.
Each plotted Micro210 score is the equal-weight mean of ``avg_score`` over the 14
clean sources; every row's two runs are found by reproducing both scores to 0.01.

usage: micro210_persource.py <aggregates dir> <build.py> <out json>
"""

import glob
import json
import os
import re
import sys

CLEAN = {
    "HaotongYang_NUPA_text": "NUPA",
    "HuggingFaceH4_MATH-500": "MATH-500",
    "Idavidrein_gpqa": "GPQA",
    "TIGER-Lab_MMLU-Pro": "MMLU-Pro",
    "allenai_IFBench_test": "IFBench",
    "cruxeval-org_cruxeval": "CruxEval",
    "evalplus_humanevalplus": "HumanEval+",
    "evalplus_mbppplus": "MBPP+",
    "lmms-lab_olympiadbench": "OlympiadBench",
    "mandarjoshi_trivia_qa": "TriviaQA",
    "openai_gsm8k": "GSM8K",
    "openai_mrcr": "MRCR",
    "truthfulqa_truthful_qa": "TruthfulQA",
    "zwhe99_aime24": "AIME24",
}
# Rows whose score matches more than one run; resolved by run name.
FIX = {
    "Adam banks, later data-mix control, seed 2": ["base-start-micro210__c12677-control-full2-01", "base-start-micro210__c12677-control-full2-02"],
    "Earlier recipe, 20% replay, seed 0": ["base-start-micro210__e12-base-start-plain-full-01", "base-start-micro210__e12-base-start-plain-full-02"],
    "Earlier recipe, LR 5e-5, clip 1.0": ["base-start-micro210__e12-c150-lr5e5-clip1-full-02", "base-start-micro210__e12-c150-lr5e5-clip1-rerun-full-01"],
}

agg_dir, build_py, out = sys.argv[1:4]
agg = {os.path.basename(f)[:-6]: json.loads(open(f).readline()) for f in glob.glob(agg_dir + "/*.jsonl")}
agg = {k: d for k, d in agg.items() if all(f"eval/{c}/avg_score" in d for c in CLEAN)}


def score(d):
    return round(100 * sum(d[f"eval/{c}/avg_score"] for c in CLEAN) / len(CLEAN), 2)


rows = re.findall(r'\("(\w+)","([^"]+)",(\d+),([\d.]+),([\d.]+),([\d.]+),"([^"]+)"\)', open(build_py).read())
points = []
for series, label, _updates, x, r1, r2, _src in rows:
    keys = FIX.get(label)
    if keys is None:
        keys = []
        for r in (r1, r2):
            match = [k for k, d in agg.items() if abs(score(d) - float(r)) < 0.006]
            if len(match) != 1:
                raise ValueError(f"{label}: {len(match)} runs score {r}")
            keys.append(match[0])
    assert [score(agg[k]) for k in keys] == [float(r1), float(r2)], label
    for c, name in CLEAN.items():
        v = [agg[k][f"eval/{c}/avg_score"] for k in keys]
        points.append(
            dict(model="snowball", series=series, label=label, x=float(x), suite="micro210", eval=name,
                 y=round(100 * sum(v) / 2, 2), runs=2, items=int(agg[keys[0]].get(f"eval/{c}/sequences") or 0))
        )
json.dump(points, open(out, "w"), indent=0)
print(len(points))
