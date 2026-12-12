"""Regrade a hinted SWE-bench Pro run's saved completions with the current patch_match, writing a sampler-format CSV.

Used to put runs graded by different grader revisions on the same footing. The ``truncated`` column counts
replies whose finish reason was ``length``.

Usage: python -m scratch_swepro.regrade <label> <completions jsonl> <requests.json.gz> <out csv>
"""

import csv
import gzip
import json
import sys

from scratch_swepro import patch_match


def main() -> None:
    label, completions, requests_path, out = sys.argv[1:5]
    gold = {}
    with open(requests_path, "rb") as handle:
        for request in json.loads(gzip.decompress(handle.read())):
            gold[request["problem_id"]] = request["grading"]["gold_patch"]
    with open(completions) as source, open(out, "w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["model", "method", "hint", "problem_id", "passed", "f1", "files", "truncated"])
        for line in source:
            record = json.loads(line)
            scores = [patch_match.score(gold[record["problem_id"]], text) for text in record["completions"]]
            writer.writerow(
                [
                    label,
                    record["method"],
                    record["hint"],
                    record["problem_id"],
                    "".join("1" if s.exact else "0" for s in scores),
                    f"{sum(s.f1 for s in scores) / len(scores):.4f}",
                    f"{sum(s.files for s in scores) / len(scores):.4f}",
                    sum(1 for reason in record["finish"] if reason == "length"),
                ]
            )


if __name__ == "__main__":
    main()
