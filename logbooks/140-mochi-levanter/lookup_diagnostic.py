# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the pinned archive in-region and print aggregate lookup statistics only."""

import argparse
import hashlib
import json
import logging
import os
import time
from array import array
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from typing import NamedTuple

from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import run_records_root
from marin.rl.skyrl_records import read_stored_skyrl_attempt

from .lookup_simulate import Variant, report, simulate, suffix_matches

CAP = 16384
PANEL_SHA = "475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4"
PACKED_LIMIT = 2 * (1024**3)


class Group(NamedTuple):
    prompt: array
    responses: list[array]


def select_panel(records) -> list[Group]:
    """Use the same filters, ordering and closest 16-group window as decode_inputs.prepare."""
    groups = defaultdict(dict)
    prompts = {}
    packed = 0
    for record in records:
        item = record.attempt
        if item.phase != "train" or item.retry_index:
            continue
        calls = [m.generation for c in record.conversations for m in c.messages if m.generation is not None]
        if len(calls) != 1:
            continue
        turn = calls[0]
        prompt = array("I", turn.prompt_token_ids)
        length = len(turn.response_token_ids)
        if not (prompt and 0 < length <= CAP and len(prompt) + length <= 262144):
            continue
        digest = hashlib.sha256(prompt).digest()
        if digest not in prompts:
            prompts[digest] = prompt
            packed += len(prompt) * prompt.itemsize
        elif prompts[digest] != prompt:
            raise ValueError("prompt hash collision")
        response = array("I", turn.response_token_ids)
        packed += len(response) * response.itemsize
        if packed > PACKED_LIMIT:
            raise MemoryError("archive packed storage limit exceeded")
        key = hashlib.sha256(str((item.policy_step, item.native_uid)).encode()).hexdigest()
        groups[key][item.repetition_index] = (digest, response)
    selected = []
    for _, rows in sorted(groups.items()):
        if len(rows) != 8:
            continue
        digest = next(iter(rows.values()))[0]
        if any(d != digest for d, _ in rows.values()):
            continue
        selected.append(Group(prompts[digest], [rows[i][1] for i in sorted(rows)]))

    def distance(start):
        lengths = [len(answer) for group in selected[start : start + 16] for answer in group.responses]
        return abs(sum(lengths) / (25971596 / 38) - 1) + abs(lengths.count(CAP) / 28 - 1)

    start = min(range(len(selected) - 15), key=distance)
    return selected[start : start + 16]


def fingerprint(panel):
    rows = [dict(prompt=list(g.prompt), lengths=[len(r) for r in g.responses]) for g in panel]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def validate(panel):
    sizes = [len(r) for g in panel for r in g.responses]
    if (len(panel), len(sizes), sum(sizes), sizes.count(CAP)) != (16, 128, 684645, 28) or fingerprint(
        panel
    ) != PANEL_SHA:
        raise ValueError("archived panel failed counts or fingerprint check")


def archive(run_path, attempt, region):
    if not run_path.startswith(region):
        raise ValueError("wrong archive region")
    run = read_stored_skyrl_attempt(run_path)
    if run.attempt_id != attempt or run.result.state != "succeeded":
        raise ValueError("wrong attempt")
    source = run_records_root(run.config["artifacts"]["export_root"])
    if not str(source).startswith(region):
        raise ValueError("wrong record region")
    return select_panel(iter_rollouts(source, attempt_id=attempt))


def aggregate(panel):
    counts = defaultdict(Counter)
    for group in panel:
        prompt = tuple(group.prompt)
        for response in group.responses:
            tokens = prompt + tuple(response)
            matches = suffix_matches(tokens, len(prompt))
            bucket = "capped" if len(response) == CAP else "other"
            for variant in Variant:
                for k in range(1, 5):
                    counts[variant, k, bucket].update(simulate(tokens, matches, variant, k))
    for variant in Variant:
        for k in range(1, 5):
            capped = counts[variant, k, "capped"]
            other = counts[variant, k, "other"]
            for name, tally in (("all", capped + other), ("capped", capped), ("other", other)):
                yield {"variant": variant, "k": k, "bucket": name, **report(tally)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_path")
    parser.add_argument("attempt")
    parser.add_argument("region", help="Authorized in-region bucket prefix, including the trailing slash")
    args = parser.parse_args()
    if (
        not args.region.startswith("s3://")
        or not args.region.endswith("/")
        or args.region.count("/") != 3
        or len(args.region) <= 6
    ):
        parser.error("Use a single in-region storage bucket prefix")
    start = time.monotonic()
    logging.disable(logging.CRITICAL)
    print("LOOKUP reading archived training rollouts", flush=True)
    try:
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            panel = archive(args.run_path, args.attempt, args.region)
    except Exception as error:
        raise RuntimeError(f"archive read failed ({type(error).__name__})") from None
    validate(panel)
    ready = time.monotonic()
    print(f"LOOKUP verified panel sha256={PANEL_SHA} read_seconds={ready - start:.2f}", flush=True)
    for row in aggregate(panel):
        print("LOOKUP_RESULT", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
    print(f"LOOKUP complete simulation_seconds={time.monotonic() - ready:.2f}", flush=True)


if __name__ == "__main__":
    main()
