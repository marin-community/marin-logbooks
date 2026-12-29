# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join the originals with the new traces and measure both.

Usage: collect.py ORIGINALS.jsonl RESPONSES_DIR TOKENIZER.json PAIRS.jsonl
"""

import json
import sys
from pathlib import Path

from loopdetect import detect
from recheck_screen import LOOPING_SIGNALS, prose_signals
from tokenizers import Tokenizer

# Left out of every count: a model provider's safeguard stopped a reader on these pairs.
EXCLUDED_PAIRS = {0, 1, 2, 5, 6, 7, 8, 10}
TEACHERS = ("deepseek", "kimi", "muse")


def measure(tokenizer, thought, final, finish_reason):
    loop = detect(thought, finish_reason)
    return {
        "tokens": sum(len(tokenizer.encode(s, add_special_tokens=False).ids) for s in (thought, final)),
        "recheck_screen": bool(LOOPING_SIGNALS & set(prose_signals(thought))),
        "loopdetect": loop and loop["loop_kind"],
        "capped": finish_reason == "length",
        "empty_final": not final.strip(),
    }


def main():
    originals, responses, tokenizer_path, output = map(Path, sys.argv[1:])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with output.open("w") as out:
        for row in map(json.loads, originals.open()):
            if row["pair_id"] in EXCLUDED_PAIRS:
                continue
            row["primary"] = TEACHERS[row["pair_id"] % len(TEACHERS)]
            row["metrics"] = measure(tokenizer, row["thought"], row["final"], None)
            row["rerolls"] = {}
            for teacher in TEACHERS:
                path = responses / teacher / f"{row['pair_id']:03d}.json"
                if not path.exists():
                    continue
                choice = json.loads(path.read_text())["response"]["choices"][0]
                message = choice["message"]
                thought = message.get("reasoning") or message.get("reasoning_content") or ""
                final = message.get("content") or ""
                row["rerolls"][teacher] = {
                    "thought": thought,
                    "final": final,
                    "metrics": measure(tokenizer, thought, final, choice["finish_reason"]),
                }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
