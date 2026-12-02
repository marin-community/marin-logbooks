"""Re-score NUPA and GSM8K outputs whose answer is glued to the end of the reasoning text.

Usage: python rescore.py <dir with flat parquet files from extract.py>
"""
import glob
import re
import sys

import pyarrow.parquet as pq

FLAT = sys.argv[1]
NUPA_RUNS = {
    "dp16 think": "*dp16-think-*nupa*",
    "dp16 nothink": "*dp16-nothink-*nupa*",
    "dp16 default": "*6657e944*nupa*",
}
GSM8K_RUN = "*9d3ed4a95*gsm8k*"


def load(pattern):
    (path,) = glob.glob(f"{FLAT}/{pattern}.samples.parquet")
    return pq.read_table(path, columns=["output", "extracted", "correct", "target_text", "filter"]).to_pylist()


for name, pattern in NUPA_RUNS.items():
    rows = load(pattern)
    correct = sum(bool(r["correct"]) for r in rows)
    glued = sum(
        1
        for r in rows
        if not r["correct"] and r["target_text"] and (r["output"] or "").rstrip().rstrip(".").endswith(r["target_text"].strip())
    )
    print(f"NUPA {name}: n={len(rows)} scored={correct / len(rows):.3f} wrong-but-ends-with-target={glued} corrected>={(correct + glued) / len(rows):.3f}")

rows = load(GSM8K_RUN)
for flt in sorted({r["filter"] for r in rows}):
    sub = [r for r in rows if r["filter"] == flt]
    print(f"GSM8K {flt}: n={len(sub)} scored={sum(bool(r['correct']) for r in sub) / len(sub):.3f}")
flex = [r for r in rows if r["filter"] == "flexible-extract"]
wrong = [r for r in flex if not r["correct"]]
stated = 0
for r in wrong:
    target = r["target_text"].split("####")[-1].strip().replace(",", "")
    tail = (r["output"] or "")[-300:].replace(",", "")
    if re.search(r"(?i)(answer|total|=)\D{0,40}\b" + re.escape(target) + r"\b", tail):
        stated += 1
print(f"GSM8K flexible-extract: wrong={len(wrong)} target-stated-near-end={stated} estimated={(len(flex) - len(wrong) + stated) / len(flex):.3f}")
