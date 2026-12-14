# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract timings without materializing messages. Run on authorized, pinned training archives."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from finestore.merge import newest_rows
from finestore.reader import ReadView, SystemColumns, _resolved_version_columns
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE
from rigging.filesystem.s3_compat import configure_coreweave_s3

COMMITS = {
    "a49e670230eb": "132b33c724eb4e7e99910764a5caf9ec",
    "a6481da8e147": "15e712a49cb0460d9029c6ab53bb4e8f",
    "a12d2e849c65": "ecdf208698094ba892ee1b659a608465",
}


def lengths(view, attempt):
    """Count response tokens per trial, resolving superseded rows before summing across turns."""
    table = ROLLOUT_CONVERSATIONS_TABLE
    fs = view._filesystem(table)
    key = list(view.primary_key(table))
    columns = [*key, SystemColumns.SEQUENCE, SystemColumns.COMMIT, SystemColumns.GENERATION]

    def count(shard):
        parts = []
        with fs.open_input_file(shard.path) as file:
            projection = [*columns, "messages.list.element.generation.response_token_ids"]
            for batch in pq.ParquetFile(file).iter_batches(64, columns=projection, use_threads=False):
                ids = _resolved_version_columns(
                    batch.drop_columns(["messages"]), shard.commit_sequence, shard.generation
                )
                messages = batch["messages"]
                responses = pc.struct_field(pc.list_flatten(messages), "generation")
                sizes = pc.list_value_length(pc.struct_field(responses, "response_token_ids"))
                totals = [0] * len(ids)
                for parent, size in zip(pc.list_parent_indices(messages).to_pylist(), sizes.to_pylist(), strict=True):
                    totals[parent] += size or 0
                parts.append(ids.select(columns).append_column("length", pa.array(totals)))
        return parts

    with ThreadPoolExecutor(3) as pool:
        counts = [part for parts in pool.map(count, view.list_shards(table)) for part in parts]
    tokens = Counter()
    for row in newest_rows(pa.Table.from_batches(counts), key).to_pylist():
        if row["attempt_id"] == attempt:
            tokens[row["rollout_id"]] += row["length"]
    return tokens


def tool_starts(inputs):
    """Match the consumed CalibForge groups to observed call starts by total length and commit time."""
    dispositions = json.loads(Path(inputs["dispositions"]).read_text())["B"]
    calls = json.loads(Path(inputs["calls"]).read_text())["B"]
    starts = {}
    for batch in dispositions.values():
        for row in batch:
            if not row["source"].startswith("smartie-calibforge"):
                continue
            commit = row["timestamp_ms"] - 1000 * float(row["dwell"])
            tokens = int(row["tokens"])
            matches = [c for c in calls if c["tokens"] == tokens and abs(c["hi"] - commit) <= 5000]
            if len(matches) == 1:
                starts[row["uid"]] = (matches[0]["lo"], matches[0]["hi"], tokens)
    assert len(set(starts.values())) == len(starts)
    return starts


def extract(inputs, cache):
    attempt = inputs["attempt"]
    assert COMMITS[attempt] == inputs["commit"]
    view = ReadView.at(inputs["uri"], inputs["commit"], cache_bytes=0)
    assert view.token.commit_id == inputs["commit"]
    columns = ["rollout_id", "native_uid", "group_id", "repetition_index", "retry_index", "metrics", "finished_at_ms"]
    rows = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=columns, where=[("attempt_id", "==", attempt)]).to_pylist()
    if cache.exists():
        with gzip.open(cache) as f:
            saved = json.load(f)
        assert saved["commit"] == inputs["commit"]
        sizes = saved["tokens"]
    else:
        sizes = lengths(view, attempt)
        with gzip.open(cache, "wt") as f:
            json.dump(dict(commit=inputs["commit"], tokens=sizes), f)
    if "families" in inputs:
        raw = Path(inputs["families"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == "f9e43de71e52f04a2286840c929082a46d816fd62250e4d2a1c95c235ae30784"
        families = json.loads(raw)
        starts = None
    else:
        starts = tool_starts(inputs)
        families = []
    grouped = defaultdict(dict)
    for row in rows:
        key = row["native_uid"], row["group_id"]
        rep = row["repetition_index"]
        if rep not in grouped[key] or grouped[key][rep]["retry_index"] < row["retry_index"]:
            grouped[key][rep] = row

    used = set()
    for (uid, _group), trials in sorted(grouped.items()):
        if set(trials) != set(range(8)):
            continue
        counts = [sizes.get(trials[i]["rollout_id"], 0) for i in range(8)]
        if starts is not None:
            if uid not in starts:
                continue
            lo, hi, total = starts[uid]
            end = [row["finished_at_ms"] for row in trials.values()]
            # Projection counts model tokens only. A tool response can also contain observations.
            if not (0 < sum(counts) <= total and lo <= min(end) and hi - 5000 <= max(end) <= hi + 1000):
                continue
            assert uid not in used
            used.add(uid)
            family = "calibforge"
        else:
            family = families[int(uid)]
        responses = []
        for i, n in enumerate(counts):
            row = trials[i]
            metrics = {m["name"]: m["value"] for m in row["metrics"]}
            grade = metrics.get("timing/grading", 0)
            if starts is None:
                duration = metrics["timing/conversation"] + metrics.get("timing/setup", 0) + grade
            else:
                duration = (row["finished_at_ms"] - starts[uid][0]) / 1000
            assert duration > 0 and grade >= 0
            responses.append((n, round(duration, 3), round(grade, 3)))
        yield family, responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    inputs = json.loads(args.manifest.read_text())
    cache = Path(inputs.get("lengths", args.output.with_suffix(".lengths.gz")))
    groups = list(extract(inputs, cache))
    if not groups:
        raise ValueError("No matched groups")
    print(inputs["attempt"], len(groups), Counter(f for f, _ in groups))
    args.output.write_text(json.dumps(groups, separators=(",", ":")))


if __name__ == "__main__":
    main()
