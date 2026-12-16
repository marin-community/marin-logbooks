"""How often does a hinted GSM8K masking hint show the final answer? (paper construction, first 256 test problems)"""
import re
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from taskcompendium.importers.tatsu_lab.hinted import HintMethod, gsm8k_rows

REV = "740312add88f781978c0658806c59bc2815b9866"
load = lambda f: pq.read_table(hf_hub_download("openai/gsm8k", f, repo_type="dataset", revision=REV)).to_pylist()
test, pool = load("main/test-00000-of-00001.parquet"), load("main/train-00000-of-00001.parquet")
for method in (HintMethod.TRUNCATION, HintMethod.MASKING):
    shown, total = Counter(), Counter()
    for row in gsm8k_rows(test, pool, method, source_row_prefix="g"):
        answer = row["grading"]["expected"]
        total[row["hint_level"]] += 1
        if re.search(rf"(?<![\d.]){re.escape(answer)}(?![\d.])", row["hint_text"].replace(",", "")):
            shown[row["hint_level"]] += 1
    print(method.value, {h: f"{shown[h]}/{total[h]}" for h in (0.1, 0.5, 1.0)})
ref = sum(bool(re.search(rf"(?<![\d.]){re.escape(r['grading']['expected'])}(?![\d.])", r["reference"].replace(",", ""))) for r in gsm8k_rows(test, pool, HintMethod.NONE, source_row_prefix="g"))
print("references that contain the answer:", ref, "/ 256")
