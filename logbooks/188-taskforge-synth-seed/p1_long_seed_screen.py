# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Screen the actual long-document excerpts proposed for the P1 repair corpus."""

import argparse
import json

from p1_document_registry import CONTACT_EMAIL
from p1_numina_seed_screen import screen_sample
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer


def excerpt_rows(rows, tokenizer, *, redact_contacts=False):
    """Materialize an excerpt and verify its length with the census tokenizer."""
    for row in rows:
        target = row["target_tokens"]
        tokens = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)
        text = tokenizer.decode(tokens[:target + 512], clean_up_tokenization_spaces=False)
        if redact_contacts:
            text = CONTACT_EMAIL.sub("[contact removed]", text)
        count = len(tokenizer.encode(text, add_special_tokens=False, verbose=False))
        if count < target:
            raise ValueError(f"Source {row['seed_id']} no longer meets its recorded token length")
        yield {
            **row,
            "text": text,
            "token_count": count,
            "id": f"long-document/{row['seed_id']}",
            "family": "long-document",
            "repair": False,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shortlist", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    selection = json.loads((args.shortlist / "receipt.json").read_text())
    census = json.loads(StoragePath(selection["census"]).read_text())
    tokenizer = AutoTokenizer.from_pretrained(census["tokenizer"], token=False)
    rows = json.loads((args.shortlist / "candidate-documents.json").read_text())
    expected = sum(stratum["documents"] for stratum in selection["strata"])
    if len({row["seed_id"] for row in rows}) != len(rows) or len(rows) != expected:
        raise ValueError("The long-document shortlist changed after publication")
    excerpts = list(excerpt_rows(rows, tokenizer))
    receipt = screen_sample(excerpts, args.references, args.output)
    print("P1_LONG_SEED_LEXICAL", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
