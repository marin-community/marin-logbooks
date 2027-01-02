# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Inspect class removal and viewport changes under the complete pinned stylesheet."""
import argparse
import gzip
import json
import tarfile
import time
from collections import Counter
from pathlib import Path

from styles import replay


def compare(inputs, out, deps, source, member):
    start = time.perf_counter()
    split = "train" if source == "bootstrap" else "diagnostic"
    with tarfile.open(inputs / f"{source}.tgz") as tar:
        sheet = tar.extractfile(member).read().decode()
    cases = [json.loads(line) for line in (inputs / f"{source}.jsonl").read_text().splitlines()]
    one, two = replay([{"sheet": sheet}, *cases], deps)
    counts = Counter()
    with gzip.open(out / f"{source}-full.jsonl.gz", "wt") as output:
        for c, a, b in zip(cases, one[2], two[2], strict=True):
            counts["elements"] += 1
            if a != b:
                counts["engine_mismatch"] += 1
                continue
            wide, narrow = a
            if any(x["initial"] != x["restored"] for x in a):
                counts["unstable"] += 1
                continue
            original = wide["initial"]
            changes = {k: v for k, v in wide["removals"].items() if v != original}
            counts["class_change"] += bool(changes)
            counts["viewport_change"] += original != narrow["initial"]
            # Keep real interactions. Both the removal effect and the viewport effect must be visible.
            hits = []
            for name, removed in changes.items():
                for key, value in original.items():
                    values = [value, removed[key], narrow["initial"][key], narrow["removals"][name][key]]
                    if len(set(values)) > 1 and (values[0] != values[1]) != (values[2] != values[3]):
                        hits.append(dict(remove=name, property=key, values=values))
            if hits:
                counts["conditional"] += 1
                print(
                    json.dumps(
                        dict(
                            source=source,
                            split=split,
                            doc=c["path"],
                            offset=c["offset"],
                            tag=c["tag"],
                            classes=c["classes"],
                            sheet=member,
                            hits=hits,
                        )
                    ),
                    file=output,
                )
    print(source, counts, time.perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("deps", type=Path)
    args = parser.parse_args()
    compare(args.inputs, args.out, args.deps, "bootstrap", "bootstrap-5.3.3/dist/css/bootstrap.css")
    compare(args.inputs, args.out, args.deps, "bulma", "bulma-1.0.2/css/bulma.css")
