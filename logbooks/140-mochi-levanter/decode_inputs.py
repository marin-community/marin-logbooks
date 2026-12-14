# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin 16 complete training groups from the Mochi stress run, with no response contents."""

import argparse
import hashlib
import json
from collections import defaultdict
from statistics import mean

from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import run_records_root
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.storage_path import StoragePath


def prepare(source_run: str, attempt: str, output: str):
    dest = StoragePath(output + "/panel.json")
    if dest.exists():
        raise FileExistsError("panel.json")
    run = read_stored_skyrl_attempt(source_run)
    assert run.attempt_id == attempt and run.result.state == "succeeded"
    source = run_records_root(run.config["artifacts"]["export_root"])
    groups = defaultdict(dict)
    for record in iter_rollouts(source, attempt_id=attempt):
        item = record.attempt
        if item.phase != "train" or item.retry_index:
            continue
        calls = [m.generation for c in record.conversations for m in c.messages if m.generation is not None]
        if len(calls) != 1:
            continue
        turn = calls[0]
        prompt = list(turn.prompt_token_ids)
        length = len(turn.response_token_ids)
        if not (prompt and 0 < length <= 16384 and len(prompt) + length <= 262144):
            continue
        key = hashlib.sha256(str((item.policy_step, item.native_uid)).encode()).hexdigest()
        groups[key][item.repetition_index] = (prompt, length)
    selected = []
    for _, rows in sorted(groups.items()):
        if len(rows) != 8:
            continue
        prompt = next(iter(rows.values()))[0]
        if any(p != prompt for p, _ in rows.values()):
            continue
        selected.append(dict(prompt=prompt, lengths=[rows[i][1] for i in sorted(rows)]))

    def distance(start):
        lengths = [n for g in selected[start : start + 16] for n in g["lengths"]]
        return abs(sum(lengths) / (25971596 / 38) - 1) + abs(lengths.count(16384) / 28 - 1)

    start = min(range(0, len(selected) - 15), key=distance)
    print("panel start", start, "of", len(selected), flush=True)
    selected = selected[start : start + 16]
    assert len(selected) == 16, (len(groups), len(selected))
    work = json.dumps(selected, separators=(",", ":")).encode()
    lengths = [x for group in selected for x in group["lengths"]]
    dest.write_bytes(work)
    assert dest.read_bytes() == work
    print(
        "WORK",
        hashlib.sha256(work).hexdigest(),
        len(lengths),
        sum(lengths),
        max(lengths),
        lengths.count(16384),
        "prompt mean",
        mean(len(row["prompt"]) for row in selected),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_run")
    parser.add_argument("attempt")
    parser.add_argument("output")
    args = parser.parse_args()
    prepare(args.source_run, args.attempt, args.output)
