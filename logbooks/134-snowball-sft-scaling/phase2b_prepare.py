# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the reconstructed October SWE corpus entirely in Reno."""

import argparse
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pyarrow.parquet as pq
from fray.types import ResourceConfig
from haliax import Axis
from huggingface_hub import hf_hub_download
from levanter.data.text.datasets import DatasetComponent, UrlDatasetSourceConfig, dataset_for_component
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from levanter.utils.thread_utils import blocking_wait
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
SUBSET_SEED = 134
REFERENCE_PACKED_ROWS = 6_702
REFERENCE_STEPS = 760
REFERENCE_BATCH = 64
TARGET_PASSES = REFERENCE_STEPS * REFERENCE_BATCH / REFERENCE_PACKED_ROWS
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
    ranked = [
        (int.from_bytes(source_rank(trajectory_id)) / 2**256, trajectory_id, task, length)
        for receipt in receipts
        for trajectory_id, task, length in receipt["rows"]
    ]

    def pick(length_weight: float) -> dict[str, tuple[str, int]]:
        ordered = sorted(ranked, key=lambda row: (row[0] - length_weight * row[3] / SOURCE_LENGTH_LIMIT, row[1]))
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

    # Adjust the hash ranking for both tasks and repeats to match the published
    # token dose while retaining deterministic variation within each length.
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
    tasks = {task for task, _ in best.values()}
    if len(tasks) != TASKS or len(best) != ROWS:
        raise ValueError(f"Only {len(tasks)} tasks and {len(best)} rows fit the reconstructed corpus")
    return best


def choose_nested_subsets(
    selection: dict[str, list], sizes: list[int], *, seed: int = SUBSET_SEED
) -> dict[int, dict[str, tuple[str, int]]]:
    """Draw strictly nested subsets (smallest inside largest inside corpus-v2).

    Preserves source (repo), task-repeat multiplicity, and trajectory length
    distribution via stratified low-discrepancy interleaving of whole tasks.
    """
    ordered_sizes = sorted(sizes)
    if not ordered_sizes or ordered_sizes[0] <= 0 or ordered_sizes[-1] >= len(selection):
        raise ValueError(f"Subset sizes {sizes} must lie strictly inside 1..{len(selection) - 1}")

    by_task: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for trajectory_id, (task, length) in selection.items():
        by_task[task].append((trajectory_id, int(length)))
    for task in by_task:
        by_task[task].sort(key=lambda item: source_rank(item[0]))

    task_means = sorted(sum(length for _, length in items) / len(items) for items in by_task.values())
    q1 = task_means[len(task_means) // 3]
    q2 = task_means[(2 * len(task_means)) // 3]

    strata: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    for task, items in sorted(by_task.items()):
        repo = task.split("__", 1)[0]
        mean_len = sum(length for _, length in items) / len(items)
        len_bin = 0 if mean_len <= q1 else (1 if mean_len <= q2 else 2)
        strata[(repo, len(items), len_bin)].append(task)

    rng = random.Random(seed)
    interleaved: list[tuple[float, float, str]] = []
    for stratum_key in sorted(strata):
        tasks_in_stratum = strata[stratum_key]
        rng.shuffle(tasks_in_stratum)
        n_stratum = len(tasks_in_stratum)
        stratum_jitter = rng.random()
        for idx, task in enumerate(tasks_in_stratum):
            interleaved.append(((idx + 0.5) / n_stratum, stratum_jitter, task))
    interleaved.sort()

    ordered_trajectories: list[tuple[str, str, int]] = []
    for _, _, task in interleaved:
        for trajectory_id, length in by_task[task]:
            ordered_trajectories.append((trajectory_id, task, length))

    subsets: dict[int, dict[str, tuple[str, int]]] = {}
    for size in ordered_sizes:
        subsets[size] = {tid: (task, length) for tid, task, length in ordered_trajectories[:size]}
    return subsets


def publish_shard(
    index: int, *, root: StoragePath, selected: dict, doc_subdir: str | None = None
) -> str | None:
    candidates = root / f"candidates-v1/{index:02d}.jsonl"
    subdir = doc_subdir or f"documents-{CORPUS_VERSION}"
    destination = root / f"{subdir}/train-{index:02d}.jsonl"
    wrote = False
    with candidates.open("rt") as source, destination.open("wt") as target:
        for line in source:
            row = json.loads(line)
            if row.pop("trajectory_id") in selected:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                wrote = True
    return str(destination) if wrote else None


def prepare_subsets(sizes: list[int]) -> dict[int, dict]:
    root = StoragePath(ROOT)
    base_corpus = json.loads((root / f"corpus-{CORPUS_VERSION}.json").read_text())
    selection = base_corpus["selection"]
    template = json.loads((StoragePath(TOKENIZER) / "tokenizer_config.json").read_text())["chat_template"]
    if hashlib.sha256(template.encode()).hexdigest() != base_corpus["template_sha256"]:
        raise ValueError("Tokenizer chat template differs from sealed corpus-v2")
    num_shards = len(base_corpus["files"])
    subsets = choose_nested_subsets(selection, sizes)
    ordered_sizes = sorted(sizes)
    inventories: dict[int, dict] = {}
    for idx, size in enumerate(ordered_sizes):
        receipt = root / f"corpus-{CORPUS_VERSION}-n{size}.json"
        if receipt.exists():
            LOGGER.info("Phase 2b subset n%d already complete", size)
            inventories[size] = json.loads(receipt.read_text())
            continue
        selected = subsets[size]
        doc_subdir = f"documents-{CORPUS_VERSION}-n{size}"
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            files = list(
                pool.map(
                    partial(publish_shard, root=root, selected=selected, doc_subdir=doc_subdir),
                    range(num_shards),
                )
            )
        train_files = [path for path in files if path is not None]
        cache = str(root / f"tokenized-{CORPUS_VERSION}-n{size}")
        tokenize(
            TokenizeConfig(
                train_paths=train_files,
                validation_paths=[],
                tokenizer=TOKENIZER,
                cache_path=cache,
                format=data_format(template),
                max_workers=WORKERS,
                worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="16GB"),
                levanter_batch_size=8,
            )
        )
        component = DatasetComponent(
            source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=cache),
            cache_dir=cache,
            format=data_format(template),
            split="train",
        )
        processor = component.format.build_preprocessor(load_tokenizer(TOKENIZER))
        tree_cache = TreeCache.load(f"{cache}/train", processor.output_exemplar)
        packed = dataset_for_component(
            component,
            Axis("position", TRAIN_LENGTH),
            tree_cache,
            eos_id=None,
            block_cross_document_attention=True,
            remainder="pad",
        )
        packed_rows = int(blocking_wait(packed.async_len()))
        recommended_steps = round(TARGET_PASSES * packed_rows / REFERENCE_BATCH)
        tasks = {task for task, _ in selected.values()}
        tokens = sum(length for _, length in selected.values())
        nested_in = f"corpus-{CORPUS_VERSION}-n{ordered_sizes[idx + 1]}.json" if idx + 1 < len(ordered_sizes) else f"corpus-{CORPUS_VERSION}.json"
        inventory = {
            "rows": len(selected),
            "tasks": len(tasks),
            "tokens": tokens,
            "packed_rows": packed_rows,
            "recommended_steps": recommended_steps,
            "target_passes": TARGET_PASSES,
            "subset_seed": SUBSET_SEED,
            "nested_in": nested_in,
            "source_revision": base_corpus["source_revision"],
            "length_limit": SOURCE_LENGTH_LIMIT,
            "template_sha256": base_corpus["template_sha256"],
            "cache": cache,
            "files": train_files,
            "selection": {tid: [task, length] for tid, (task, length) in selected.items()},
        }
        receipt.write_text(json.dumps(inventory, indent=2) + "\n")
        summary = {k: v for k, v in inventory.items() if k not in ("selection", "files")}
        LOGGER.info("Phase 2b subset n%d: %s", size, summary)
        inventories[size] = inventory
    return inventories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="*", default=None, help="Nested subset sizes to draw from corpus-v2")
    args = parser.parse_args()
    configure_coreweave_s3()
    if args.sizes:
        inventories = prepare_subsets(args.sizes)
        print(
            json.dumps(
                {
                    str(size): {k: v for k, v in inv.items() if k not in ("selection", "files")}
                    for size, inv in inventories.items()
                },
                indent=2,
            ),
            flush=True,
        )
        return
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
