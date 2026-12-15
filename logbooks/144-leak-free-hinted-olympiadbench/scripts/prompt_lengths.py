import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from taskcompendium.importers.tatsu_lab.hinted import HintMethod, olympiad_document, olympiad_rows

REV = "91184b52131e7fc9455fef848035173aea8cc01a"
FILE = "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"
rows = pq.read_table(hf_hub_download("Hothan/OlympiadBench", FILE, repo_type="dataset", revision=REV)).to_pylist()
docs = [olympiad_document(r) for r in rows]
tok = AutoTokenizer.from_pretrained("marin-community/marin-tokenizer")
for method in HintMethod:
    out = list(olympiad_rows(docs, method, max_reference_chars=5000, source_row_prefix="o"))
    lengths = [len(tok(r["prompt"])["input_ids"]) for r in out]
    over = [(r["hint_level"], n) for r, n in zip(out, lengths) if n > 3072]; print(method.value, "max", max(lengths), "over3072", len(over), "problems", len({r["problem_id"] for r, n in zip(out, lengths) if n > 3072}), sorted({h for h, _ in over}))
