"""Build the sampler's requests.json.gz for hinted OlympiadBench from the eval's own row builder (scratch)."""
import gzip
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from taskcompendium.importers.tatsu_lab.hinted import HintMethod, olympiad_document, olympiad_rows

REVISION = "91184b52131e7fc9455fef848035173aea8cc01a"
FILE = "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"
ROLLOUTS = {HintMethod.NONE: 32, HintMethod.TRUNCATION: 16, HintMethod.MASKING: 16}
MAX_REFERENCE_CHARS = 5000

rows = pq.read_table(hf_hub_download("Hothan/OlympiadBench", FILE, repo_type="dataset", revision=REVISION)).to_pylist()
documents = [olympiad_document(row) for row in rows]
requests = []
for method, n in ROLLOUTS.items():
    for row in olympiad_rows(documents, method, max_reference_chars=MAX_REFERENCE_CHARS, source_row_prefix="olympiad"):
        requests.append({
            "method": method.value, "hint": row["hint_level"], "problem_id": row["problem_id"], "prompt": row["prompt"],
            "grading": row["grading"], "n": n, "top_k": -1 if method is HintMethod.NONE else 1000, "max_tokens": 1024,
            "stop": ["Problem:"],
        })
with gzip.open(sys.argv[1], "wt") as handle:
    json.dump(requests, handle)
print(len(requests), "requests")
