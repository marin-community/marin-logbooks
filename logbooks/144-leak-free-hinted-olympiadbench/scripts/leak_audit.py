"""Count hinted OlympiadBench hints that still show the final answer, ignoring whitespace and $."""
import re
import sys
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from taskcompendium.importers.tatsu_lab.hinted import HintMethod, olympiad_document, olympiad_rows

REV = "91184b52131e7fc9455fef848035173aea8cc01a"
FILE = "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"
_STRIP = re.compile(r"[\s$]")


def norm(text: str) -> str:
    return _STRIP.sub("", text)


rows = pq.read_table(hf_hub_download("Hothan/OlympiadBench", FILE, repo_type="dataset", revision=REV)).to_pylist()
documents = [olympiad_document(row) for row in rows]
long = {d["unique_id"] for d in documents if len(norm(d["answer"])) >= 3}
answers = {d["unique_id"]: norm(d["answer"]) for d in documents}
for method in (HintMethod.TRUNCATION, HintMethod.MASKING):
    leaks, population = Counter(), set()
    for row in olympiad_rows(documents, method, max_reference_chars=5000, source_row_prefix="o"):
        pid = row["problem_id"]
        if pid not in long:
            continue
        population.add(pid)
        if answers[pid] in norm(row["hint_text"]):
            leaks[row["hint_level"]] += 1
    print(f"{sys.argv[1]} {method.value}: n={len(population)} " + " ".join(f"H={h}:{leaks[h]}" for h in (0.1, 0.5, 1.0)))
