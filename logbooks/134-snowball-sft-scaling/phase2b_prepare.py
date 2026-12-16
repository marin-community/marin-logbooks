# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the reconstructed October SWE corpus entirely in Reno."""

import hashlib
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pyarrow.parquet as pq
from fray.types import ResourceConfig
from huggingface_hub import hf_hub_download
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.tokenizers import load_tokenizer
from marin.datakit.download.open_swe_traces import EXCLUSION_DATASET_ID, EXCLUSION_FILE, EXCLUSION_REVISION
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from phase2_inputs import DATA, DATA_REVISION
from phase2_inputs import ROOT as PHASE2_ROOT
from phase2_prepare import VERIFIED, VERIFIED_FILE, VERIFIED_REVISION, Trace, load_metadata
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROOT = PHASE2_ROOT.removesuffix("/phase2-v1") + "/phase2b-v1"
TOKENIZER = f"{PHASE2_ROOT}/tokenizer"
TRAIN_LENGTH = 65_536
SOURCE_LENGTH_LIMIT = 65_000
ROWS = 9_229
TASKS = 7_005
TARGET_TOKENS = 319_000_000
CORPUS_VERSION = "v2"
CANDIDATES_PER_TASK = 6
WORKERS = 12
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
LOGGER = logging.getLogger(__name__)


class UnusableTrace(ValueError):
    """A source trajectory that cannot be rendered in the one-command format."""


def data_format(template: str) -> ChatLmDatasetFormat:
    return ChatLmDatasetFormat(chat_template=template, mask_user_turns=True, slice_strategy="drop")


def source_rank(trajectory_id: str) -> bytes:
    return hashlib.sha256(f"134:{trajectory_id}".encode()).digest()


def observation(message: dict) -> tuple[str, int]:
    try:
        payload = json.loads(message["content"])
        output, exit_code = payload["output"], payload["returncode"]
    except (KeyError, TypeError, ValueError) as error:
        raise UnusableTrace("invalid_observation") from error
    if not isinstance(output, str) or type(exit_code) is not int:
        raise UnusableTrace("invalid_observation")
    return output.strip(), exit_code


def single_command_document(row: dict) -> dict:
    """Merge a parallel action and its observations into one historical-style bash turn."""
    messages = []
    source = row["messages"]
    index = 0
    while index < len(source):
        message = {key: value for key, value in source[index].items() if value is not None}
        index += 1
        calls = message.get("tool_calls") or []
        if not calls:
            if message["role"] == "tool":
                raise UnusableTrace("orphan_observation")
            messages.append(message)
            continue
        if message["role"] != "assistant":
            raise UnusableTrace("invalid_action")
        try:
            commands = [json.loads(call["function"]["arguments"])["command"] for call in calls]
        except (KeyError, TypeError, ValueError) as error:
            raise UnusableTrace("invalid_action") from error
        if not all(isinstance(command, str) and command for command in commands):
            raise UnusableTrace("invalid_action")
        replies = source[index : index + len(calls)]
        is_submission = len(commands) == 1 and commands[0].strip().startswith(SUBMIT)
        call_id = calls[0].get("id") or f"call_{index}"
        if any(reply["role"] != "tool" for reply in replies) or (len(replies) != len(calls) and not is_submission):
            raise UnusableTrace("missing_observation")
        if any(
            reply.get("tool_call_id") and call.get("id") and reply["tool_call_id"] != call["id"]
            for reply, call in zip(replies, calls, strict=False)
        ):
            raise UnusableTrace("observation_order")
        function = {
            "name": "bash",
            "arguments": json.dumps({"command": SUBMIT if is_submission else "\n".join(commands)}),
        }
        message["tool_calls"] = [{"type": "function", "id": call_id, "function": function}]
        messages.append(message)
        if is_submission:
            break
        index += len(replies)
        observations = [observation(reply) for reply in replies]
        output = "\n".join(value for value, _ in observations if value) or "(no output)"
        exit_code = next((code for _, code in observations if code), 0)
        messages.append({"role": "tool", "tool_call_id": call_id, "content": f"{output}\n\n(exit_code={exit_code})"})

    if not any(message.get("tool_calls") for message in messages):
        raise UnusableTrace("no_action")
    tools = [json.loads(tool) for tool in row["tools"]]
    return {"messages": messages, "chat_template_kwargs": {"tools": tools, "enable_thinking": True}}


def select_candidates(shards: list[str]) -> dict[str, Trace]:
    verified_file = hf_hub_download(VERIFIED, VERIFIED_FILE, repo_type="dataset", revision=VERIFIED_REVISION)
    verified = set(pq.read_table(verified_file, columns=["instance_id"])["instance_id"].to_pylist())
    audit_file = hf_hub_download(EXCLUSION_DATASET_ID, EXCLUSION_FILE, repo_type="dataset", revision=EXCLUSION_REVISION)
    excluded = set(pq.read_table(audit_file, columns=["trajectory_id"])["trajectory_id"].to_pylist())
    if len(verified) != 500:
        raise ValueError("Unexpected Verified exclusion inventory")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        traces = [trace for rows in pool.map(load_metadata, shards) for trace in rows]
    per_task: Counter[str] = Counter()
    selected = {}
    for trace in sorted(traces, key=lambda trace: source_rank(trace.trajectory_id)):
        if trace.resolved != 1 or trace.instance_id in verified or trace.trajectory_id in excluded:
            continue
        if per_task[trace.instance_id] < CANDIDATES_PER_TASK:
            per_task[trace.instance_id] += 1
            selected[trace.trajectory_id] = trace
    return selected


def render_shard(item: tuple[int, str], *, root: StoragePath, selected: dict[str, Trace], template: str) -> dict:
    index, shard = item
    destination = root / f"candidates-v1/{index:02d}.jsonl"
    receipt = root / f"candidates-v1/{index:02d}.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    format_config = data_format(template)
    processor = format_config.build_preprocessor(load_tokenizer(TOKENIZER))
    rows = []
    excluded: Counter[str] = Counter()
    with StoragePath(shard).open("rb") as source, destination.open("wt") as target:
        parquet = pq.ParquetFile(source)
        for batch in parquet.iter_batches(batch_size=16, columns=["trajectory_id", "messages", "tools"]):
            for source_row in batch.to_pylist():
                trajectory_id = source_row["trajectory_id"]
                if trajectory_id not in selected:
                    continue
                try:
                    document = single_command_document(source_row)
                except UnusableTrace as error:
                    excluded[str(error)] += 1
                    continue
                (processed,) = processor([document])
                length = len(processed["input_ids"])
                if length > SOURCE_LENGTH_LIMIT:
                    excluded["over_length"] += 1
                    continue
                if not 0 < int(processed["assistant_masks"].sum()) < length:
                    raise ValueError("The September tokenizer produced an invalid assistant mask")
                target.write(json.dumps({"trajectory_id": trajectory_id, **document}, ensure_ascii=False) + "\n")
                rows.append((trajectory_id, selected[trajectory_id].instance_id, length))
    result = {"rows": rows, "excluded": dict(excluded)}
    receipt.write_text(json.dumps(result))
    LOGGER.info("Rendered shard %d with %d eligible trajectories", index, len(rows))
    return result


def choose_corpus(receipts: list[dict]) -> dict[str, tuple[str, int]]:
    rows = sorted((row for receipt in receipts for row in receipt["rows"]), key=lambda row: source_rank(row[0]))
    tasks = set(list(dict.fromkeys(task for _, task, _ in rows))[:TASKS])
    ranked = [
        (int.from_bytes(source_rank(trajectory_id)) / 2**256, trajectory_id, task, length)
        for trajectory_id, task, length in rows
        if task in tasks
    ]
    if len(tasks) != TASKS or len(ranked) < ROWS:
        raise ValueError(f"Only {len(tasks)} tasks and {len(ranked)} candidates fit the reconstructed corpus")

    def pick(length_weight: float) -> dict[str, tuple[str, int]]:
        ordered = sorted(ranked, key=lambda row: row[0] - length_weight * row[3] / SOURCE_LENGTH_LIMIT)
        representatives = {}
        for _, trajectory_id, task, length in ordered:
            representatives.setdefault(task, (trajectory_id, length))
            if len(representatives) == TASKS:
                break
        selected = {trajectory_id: (task, length) for task, (trajectory_id, length) in representatives.items()}
        for _, trajectory_id, task, length in ordered:
            selected[trajectory_id] = (task, length)
            if len(selected) == ROWS:
                break
        return selected

    # Hold the hash-selected tasks fixed. Among their eligible rows, adjust the
    # length weight toward the published token dose while retaining hash order as
    # a tie breaker and a source of variation at every length.
    best = pick(0.0)
    difference = sum(length for _, length in best.values()) - TARGET_TOKENS
    low, high = (0.0, 16.0) if difference < 0 else (-16.0, 0.0)
    for _ in range(26):
        weight = (low + high) / 2
        selected = pick(weight)
        error = sum(length for _, length in selected.values()) - TARGET_TOKENS
        if abs(error) < abs(difference):
            best, difference = selected, error
        if abs(difference) < 50_000:
            break
        if error < 0:
            low = weight
        else:
            high = weight
    return best


def publish_shard(index: int, *, root: StoragePath, selected: dict) -> str | None:
    candidates = root / f"candidates-v1/{index:02d}.jsonl"
    destination = root / f"documents-{CORPUS_VERSION}/train-{index:02d}.jsonl"
    wrote = False
    with candidates.open("rt") as source, destination.open("wt") as target:
        for line in source:
            row = json.loads(line)
            if row.pop("trajectory_id") in selected:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                wrote = True
    return str(destination) if wrote else None


def main() -> None:
    configure_coreweave_s3()
    root = StoragePath(ROOT)
    receipt = root / f"corpus-{CORPUS_VERSION}.json"
    if receipt.exists():
        LOGGER.info("The Phase 2b corpus and token cache are already complete")
        return
    input_receipt = json.loads((StoragePath(PHASE2_ROOT) / "data-receipt.json").read_text())
    shards = input_receipt["shards"]
    if (input_receipt["repo"], input_receipt["revision"], len(shards)) != (DATA, DATA_REVISION, 44):
        raise ValueError("The staged teacher does not match the Phase 2b revision")
    template = json.loads((StoragePath(TOKENIZER) / "tokenizer_config.json").read_text())["chat_template"]
    candidates = select_candidates(shards)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        receipts = list(
            pool.map(partial(render_shard, root=root, selected=candidates, template=template), enumerate(shards))
        )
        selected = choose_corpus(receipts)
        files = list(pool.map(partial(publish_shard, root=root, selected=selected), range(len(shards))))
    cache = str(root / f"tokenized-{CORPUS_VERSION}")
    tokenize(
        TokenizeConfig(
            train_paths=[path for path in files if path is not None],
            validation_paths=[],
            tokenizer=TOKENIZER,
            cache_path=cache,
            format=data_format(template),
            max_workers=WORKERS,
            worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="16GB"),
            levanter_batch_size=8,
        )
    )
    excluded = Counter()
    for shard_receipt in receipts:
        excluded.update(shard_receipt["excluded"])
    inventory = {
        "rows": len(selected),
        "tasks": TASKS,
        "source_revision": DATA_REVISION,
        "candidates": len(candidates),
        "eligible_candidates": sum(len(shard_receipt["rows"]) for shard_receipt in receipts),
        "excluded": dict(excluded),
        "tokens": sum(length for _, length in selected.values()),
        "target_tokens": TARGET_TOKENS,
        "length_limit": SOURCE_LENGTH_LIMIT,
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "cache": cache,
        "files": [path for path in files if path is not None],
        "selection": selected,
    }
    receipt.write_text(json.dumps(inventory, indent=2) + "\n")
    LOGGER.info(
        "Phase 2b corpus: %s", {key: value for key, value in inventory.items() if key not in ("selection", "files")}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
