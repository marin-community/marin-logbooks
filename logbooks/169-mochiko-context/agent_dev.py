# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze public SWE-PreTrain dev at the authors' exact tool argument boundaries.

Use PYTHONPATH=/path/to/swe-pretrain with the revision in the notebook.
Only the local preparation step uses the external harness. The resulting
Parquet file contains reconstructible Open-SWE-Traces and stays in data storage.
"""

import argparse
import gzip
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import TOKENIZER_REVISION
from .long_agents import QWEN_REVISION

OFFICIAL_SCORE_SHA256 = "3ac02e291673b9aca01cf6eebb9cfe4be07a7bf8ce6d034abee5e8e772cc1afe"
EXPECTED = (495, 66, 65_555_631, 6_968_299)
INTS = pa.list_(pa.int32())
SCHEMA = pa.schema(
    [
        ("session", pa.int32()),
        ("repo", pa.int32()),
        ("bytes", INTS),
        ("common_history", INTS),
        *((f"{namespace}_{field}", INTS) for namespace in ("mochiko", "qwen") for field in ("ids", "targets", "calls")),
    ]
)


def marked(tokenizer, text: str, spans: list[tuple[int, int]], harness):
    """Map whole-session token offsets to argument indices using the official mask."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
        raise ValueError("The tokenizer changed a rendered session")
    offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64)
    if offsets.shape != (len(ids), 2) or offsets.min() < 0 or offsets.max() > len(text):
        raise ValueError("Token offsets outside the rendered session")
    mask = harness.model_output_mask(text, offsets, spans)
    targets = np.flatnonzero(mask)
    if mask[0] or np.any(np.diff(offsets[:, 1]) < 0):
        raise ValueError("Missing causal predictor or nonmonotonic character offsets")
    starts = [a for a, _ in spans]
    calls = np.searchsorted(starts, offsets[targets, 1] - 1, side="right") - 1
    # Count tokens completed before each JSON value starts, excluding any straddling token.
    history = np.searchsorted(offsets[:, 1], starts, side="right")
    return ids, targets, calls, history


def build(sessions: Path, output: Path) -> None:
    """Write one matched record per official development session after validating the cohort."""
    harness = import_module("swe_pretrain.score")
    if hashlib.sha256(Path(harness.__file__).read_bytes()).hexdigest() != OFFICIAL_SCORE_SHA256:
        raise ValueError("Unexpected SWE-PreTrain scorer revision")
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B-Base", revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    seen = set()
    repos = {}
    rendered_bytes = 0
    argument_bytes = 0
    source = hashlib.sha256()
    records = []
    with gzip.open(sessions, "rb") as stream:
        for i, line in enumerate(stream):
            source.update(line)
            row = json.loads(line)
            if row["id"] in seen or not row["resolved"]:
                raise ValueError("Expected unique resolved sessions")
            seen.add(row["id"])
            text = row["text"]
            rendered_bytes += len(text.encode())
            tools = harness.tool_call_spans(text, harness.assistant_spans(text))
            spans = harness.tool_args_spans(text, tools)
            sizes = [len(text[a:b].encode()) for a, b in spans]
            if len(tools) != len(spans) or sum(sizes) != harness.span_bytes(text, spans):
                raise ValueError("Inconsistent official tool arguments")
            argument_bytes += sum(sizes)
            repo = repos.setdefault(row["repo_key"], len(repos))
            result: dict[str, int | list[int] | np.ndarray] = {"session": i, "repo": repo, "bytes": sizes}
            history = []
            for name, tok in (("mochiko", marin), ("qwen", qwen)):
                ids, targets, calls, lengths = marked(tok, text, spans, harness)
                result.update({f"{name}_ids": ids, f"{name}_targets": targets, f"{name}_calls": calls})
                history.append(lengths)
            result["common_history"] = np.minimum(*history)
            records.append(result)
    totals = len(seen), len(repos), rendered_bytes, argument_bytes
    if totals != EXPECTED:
        raise ValueError(f"Public development set mismatch {totals} vs {EXPECTED}")
    schema = SCHEMA.with_metadata({"source_sha256": source.hexdigest(), "scorer_sha256": OFFICIAL_SCORE_SHA256})
    table = pa.Table.from_pylist(records, schema=schema)
    with output.open("xb") as out:
        pq.write_table(table, out, compression="zstd", use_dictionary=False)
    print("dev", totals, source.hexdigest(), "calls", sum(len(r["bytes"]) for r in records))
    for name in ("mochiko", "qwen"):
        print(name, *(sum(len(r[f"{name}_{key}"]) for r in records) for key in ("ids", "targets")))
    print("parquet", hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.sessions, args.out)


if __name__ == "__main__":
    main()
