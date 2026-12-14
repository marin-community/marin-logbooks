# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the first actual model call for each Eval Lite task. Never retain prompts or responses."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE as ATTEMPTS
from finestore.rl.rollouts import ROLLOUT_CONVERSATIONS_TABLE as CONVERSATIONS
from rigging.filesystem.s3_compat import configure_coreweave_s3


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(attempt, conversation):
    model = [m["generation"] for m in conversation["messages"] if m["generation"] is not None]
    if not model:
        return None
    first = model[0]
    return dict(
        prompt=sha(first["prompt_token_ids"]),
        response=sha(first["response_token_ids"]),
        sampling=sha(json.loads(attempt["sampling_json"])),
        options=sha(json.loads(first["request_options_json"])),
        reward=attempt["outcome"]["reward"],
    )


def load(launch: Path, step, commit=None):
    config = json.loads(launch.read_bytes())["config"]
    attempt = config["run"]["attempt_id"]
    uri = config["artifacts"]["export_root"] + "/run-records"
    view = ReadView.at(uri, commit, cache_bytes=0) if commit else ReadView(uri, cache_bytes=0)
    filters = [("attempt_id", "==", attempt), ("phase", "==", "eval"), ("evaluation_step", "==", step)]
    fields = ["rollout_id", "task_id", "outcome", "sampling_json", "retry_index"]
    events = view.scan(ATTEMPTS, columns=fields, where=filters).to_pylist()
    latest = {}
    for event in events:
        task = event["task_id"]
        if task not in latest or event["retry_index"] > latest[task]["retry_index"]:
            latest[task] = event
    assert len(latest) == 100
    assert tuple(view.primary_key(CONVERSATIONS)) == ("attempt_id", "rollout_id", "conversation_index")
    index = {entry["rollout_id"]: task for task, entry in latest.items()}
    assert len(index) == 100
    rows = {}
    # The leading key is the entire training attempt. Restrict both the attempt and the rollout IDs.
    where = [("attempt_id", "==", attempt), ("rollout_id", "in", list(index)), ("conversation_index", "==", 0)]
    for value in view.iter_rows(CONVERSATIONS, columns=["rollout_id", "messages"], where=where):
        task = index[value["rollout_id"]]
        assert task not in rows
        if call := fingerprint(latest[task], value):
            rows[task] = call
    summary = dict(
        attempt=attempt,
        commit=view.token.commit_id,
        tasks=len(latest),
        calls=len(rows),
        retries=len(events) - len(latest),
        prompt_set_sha256=sha(sorted((k, r["prompt"]) for k, r in rows.items())),
    )
    return summary, set(latest), rows


def compare(a, b):
    matched = a.keys() & b.keys()
    counts = Counter()
    for task in matched:
        if a[task]["prompt"] != b[task]["prompt"]:
            counts["different_prompt"] += 1
            continue
        counts["same_prompt"] += 1
        for field in ("sampling", "options", "response"):
            counts["same_" + field] += a[task][field] == b[task][field]
        x, y = (r[task]["reward"] for r in (a, b))
        if x is None or y is None:
            counts["missing_reward"] += 1
        else:
            counts["higher_in_first" if x > y else "higher_in_second" if y > x else "tie"] += 1
    return dict(matched_calls=len(matched), counts=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=3, action="append", required=True, metavar=("NAME", "LAUNCH", "COMMIT_OR_HEAD"))
    parser.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    configure_coreweave_s3()
    data = {k: load(Path(p), args.step, None if c == "HEAD" else c) for k, p, c in args.arm}
    assert len(data) == len(args.arm) >= 2
    assert len({frozenset(v[1]) for v in data.values()}) == 1
    pairs = {a + "_vs_" + b: compare(data[a][2], data[b][2]) for a, b in itertools.combinations(data, 2)}
    print(
        json.dumps(dict(step=args.step, arms={k: v[0] for k, v in data.items()}, pairs=pairs), indent=2, sort_keys=True)
    )
