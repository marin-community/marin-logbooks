# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show short blinded reasoning windows locally for the binary disagreements and controls."""

import argparse
import json
import random
from pathlib import Path

from paired import GPQA, SEED, load_rows
from review import excerpts


def audit_panel(scratch: Path, verdicts: Path) -> list[dict]:
    """Shuffle disagreement rows with six agreements of each kind."""
    glm = {(r["arm"], r["uid"]): r["final_label"] for r in load_rows(verdicts) if r["benchmark"] == GPQA}
    check = {r["blind_id"]: r["label"] for r in load_rows(scratch / "evidence.jsonl")}
    flags = {"strict_loop", "rambling_loop"}
    disputed = []
    controls = {True: [], False: []}
    for row in load_rows(scratch / "features.jsonl"):
        first = glm.get((row["arm"], row["uid"]))
        second = check[row["blind_id"]]
        if not first or "error" in (first, second):
            continue
        if (first in flags) != (second in flags):
            disputed.append(row)
        else:
            controls[first in flags].append(row)
    rng = random.Random(SEED)
    for pool in controls.values():
        disputed.extend(rng.sample(pool, 6))
    rng.shuffle(disputed)
    return disputed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("--cases", nargs="+", type=int)
    args = parser.parse_args()
    rows = audit_panel(args.scratch, args.verdicts)
    for i, r in enumerate(rows, 1):
        if args.cases and i not in args.cases:
            continue
        answer = json.loads((args.scratch / "blind" / (r["blind_id"] + ".json")).read_text())
        print(i, excerpts(answer["reason"], 120, 4))


if __name__ == "__main__":
    main()
