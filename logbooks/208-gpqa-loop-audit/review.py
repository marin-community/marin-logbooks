# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Display blinded reasoning excerpts locally. Never publish these files or the excerpts."""

import argparse
import json
import re
from pathlib import Path

from extract import COMMITMENT
from paired import ARMS, GPQA, load_rows


def panel(trials: list[dict], verdicts: list[dict]) -> list[dict]:
    """Include passes from the pilot reconstruction, flagged passes and long or changed answers."""
    selected = set()
    for arm in ARMS[::2]:
        passes = [v for v in verdicts if v["arm"] == arm and v["benchmark"] == GPQA and v["stratum"] == "passed"]
        selected.update((arm, v["uid"]) for v in passes[:5])
        selected.update((arm, v["uid"]) for v in passes if v["final_label"] == "rambling_loop")
    return sorted(
        (
            r
            for r in trials
            if r["arm"] in ARMS[::2]
            and r["nonempty"]
            and ((r["arm"], r["uid"]) in selected or (r["after"] or 0) >= 1024 or r["early"].endswith("changed"))
        ),
        key=lambda r: r["blind_id"],
    )


def excerpts(reason: str, width: int, windows: int) -> str:
    """Sample non-overlapping windows after the first marker, retaining the opening context and end."""
    marker = COMMITMENT.search(reason)
    start = max(0, marker.start() - 90) if marker else 0
    tail = re.sub(r"\s+", " ", reason[start:])
    if len(tail) <= width * windows:
        return tail
    offsets = [j * (len(tail) - width) // (windows - 1) for j in range(windows)]
    return " […] ".join(tail[k : k + width] for k in offsets)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--cases", nargs="+", type=int)
    args = parser.parse_args()
    selected = panel(load_rows(args.scratch / "trials.jsonl"), load_rows(args.verdicts))
    print("Cases", len(selected))
    for i, row in enumerate(selected, 1):
        if args.cases and i not in args.cases:
            continue
        record = json.loads((args.scratch / "blind" / (row["blind_id"] + ".json")).read_text())
        print(i, excerpts(record["reason"], args.width, args.windows))


if __name__ == "__main__":
    main()
