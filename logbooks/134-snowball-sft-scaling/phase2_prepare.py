# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the Phase 2 native MiniSweAgent training mixture in Reno."""

import hashlib
import json
import logging
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from huggingface_hub import hf_hub_download
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import TreeCache
from levanter.utils.thread_utils import blocking_wait
from marin.datakit.download.huggingface import DownloadConfig
from marin.datakit.download.open_swe_traces import EXCLUSION_DATASET_ID, EXCLUSION_FILE, EXCLUSION_REVISION
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from phase2_inputs import BASE, BASE_REVISION, DATA, DATA_REVISION, ROOT, stage
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

SEED = 0
CONTEXT = 131_072
SUCCESS_ROWS = 5_981
FAILURE_ROWS = 5_980
VERIFIED = "princeton-nlp/SWE-bench_Verified"
VERIFIED_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
VERIFIED_FILE = "data/test-00000-of-00001.parquet"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
META_COLUMNS = ["instance_id", "trajectory_id", "resolved"]
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trace:
    instance_id: str
    trajectory_id: str
    resolved: int

    @property
    def rank(self) -> bytes:
        return hashlib.sha256(f"{SEED}:{self.trajectory_id}".encode()).digest()


def load_metadata(shard: str) -> list[Trace]:
    with StoragePath(shard).open() as src:
        return [Trace(**row) for row in pq.read_table(src, columns=META_COLUMNS).to_pylist()]


def pick_mix(traces: list[Trace], verified: set[str], excluded: set[str]) -> dict[str, str]:
    solved = {trace.instance_id for trace in traces if trace.resolved == 1}
    seen_tasks: set[str] = set(verified)
    selection: dict[str, str] = {}
    success_count = 0
    failure_count = 0
    for trace in sorted(traces, key=lambda item: (item.resolved != 1, item.instance_id in solved, item.rank)):
        if trace.instance_id in seen_tasks or trace.trajectory_id in excluded:
            continue
        if trace.resolved == 1 and success_count < SUCCESS_ROWS:
            stratum = "success"
            success_count += 1
        elif trace.resolved == 0 and failure_count < FAILURE_ROWS:
            stratum = "failed_other" if trace.instance_id in solved else "failed_never_solved"
            failure_count += 1
        else:
            continue
        seen_tasks.add(trace.instance_id)
        selection[trace.trajectory_id] = stratum
    if success_count != SUCCESS_ROWS or failure_count != FAILURE_ROWS:
        raise ValueError(f"Could not fill one-trace-per-task mixture: {success_count} success, {failure_count} failure")
    return selection


def native_document(row: dict) -> dict:
    """Preserve native messages and restore missing observation tool IDs in call order."""
    pending: deque[str] = deque()
    messages: list[dict] = []
    tools = [json.loads(tool) for tool in row["tools"]]
    for index, message in enumerate(row["messages"]):
        message = dict(message)
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls = []
            for call_index, call in enumerate(message["tool_calls"]):
                call_id = call.get("id") or f"call_{index}_{call_index}"
                pending.append(call_id)
                calls.append({**call, "id": call_id})
            message["tool_calls"] = calls
        elif message["role"] == "tool" and pending:
            message["tool_call_id"] = message.get("tool_call_id") or pending[0]
            pending.remove(message["tool_call_id"])
        messages.append(message)
    if not any(message["role"] == "assistant" for message in messages):
        raise ValueError(f"Trace {row['trajectory_id']} has no assistant turn")
    return {"messages": messages, "chat_template_kwargs": {"tools": tools, "enable_thinking": True}}


def write_selected(shard: str, output: StoragePath, selected: dict[str, str]) -> set[str]:
    with StoragePath(shard).open() as src, output.open("wt") as dst:
        observed: set[str] = set()
        parquet = pq.ParquetFile(src)
        for batch in parquet.iter_batches(batch_size=32, columns=["trajectory_id", "messages", "tools"]):
            for row in batch.to_pylist():
                trajectory_id = row["trajectory_id"]
                if trajectory_id in selected:
                    dst.write(json.dumps(native_document(row), ensure_ascii=False) + "\n")
                    observed.add(trajectory_id)
    return observed


def dataset_format(template: str) -> ChatLmDatasetFormat:
    return ChatLmDatasetFormat(chat_template=template, mask_user_turns=True, slice_strategy="drop")


def main() -> None:
    configure_coreweave_s3()
    root = StoragePath(ROOT)
    receipt = json.loads((root / "data-receipt.json").read_text())
    if (receipt["repo"], receipt["revision"], len(receipt["shards"])) != (DATA, DATA_REVISION, 44):
        raise ValueError("Training source receipt does not match the pinned teacher pool")
    tokenizer_root = str(root / "tokenizer")
    stage(
        DownloadConfig(
            hf_dataset_id=BASE,
            revision=BASE_REVISION,
            hf_urls_glob=TOKENIZER_FILES,
            hf_repo_type_prefix="",
            gcs_output_path=tokenizer_root,
        )
    )
    tokenizer_config = json.loads((root / "tokenizer/tokenizer_config.json").read_text())
    template = tokenizer_config["chat_template"]
    verified_file = hf_hub_download(VERIFIED, VERIFIED_FILE, repo_type="dataset", revision=VERIFIED_REVISION)
    verified = set(pq.read_table(verified_file, columns=["instance_id"])["instance_id"].to_pylist())
    if len(verified) != 500:
        raise ValueError(f"Expected 500 SWE-bench Verified exclusions, got {len(verified)}")
    audit_file = hf_hub_download(EXCLUSION_DATASET_ID, EXCLUSION_FILE, repo_type="dataset", revision=EXCLUSION_REVISION)
    excluded = set(pq.read_table(audit_file, columns=["trajectory_id"])["trajectory_id"].to_pylist())
    with ThreadPoolExecutor(max_workers=8) as pool:
        traces = [trace for rows in pool.map(load_metadata, receipt["shards"]) for trace in rows]
        selected = pick_mix(traces, verified, excluded)
        manifest = {
            "source_rows": len(traces),
            "source_outcomes": dict(Counter(trace.resolved for trace in traces)),
            "verified_rows_excluded": sum(trace.instance_id in verified for trace in traces),
            "audit_rows_excluded": sum(trace.trajectory_id in excluded for trace in traces),
            "selected": dict(Counter(selected.values())),
            "selection": selected,
            "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        }
        LOGGER.info("Selected mixture: %s", {key: value for key, value in manifest.items() if key != "selection"})
        files = [root / f"mix-v1/train-{index:02d}.jsonl" for index in range(len(receipt["shards"]))]
        written = pool.map(write_selected, receipt["shards"], files, [selected] * len(files))
        used_files = []
        observed: set[str] = set()
        for path, ids in zip(files, written, strict=True):
            if ids:
                used_files.append(str(path))
                observed.update(ids)
        if observed != selected.keys():
            raise ValueError("Written mixture differs from the selected trajectory inventory")
    cache_root = str(root / "tokenized-v1")
    tokenize(
        TokenizeConfig(
            train_paths=used_files,
            validation_paths=[],
            tokenizer=tokenizer_root,
            cache_path=cache_root,
            format=dataset_format(template),
            max_workers=8,
            worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="16GB"),
            levanter_batch_size=8,
        )
    )
    cache = TreeCache.load(
        f"{cache_root}/train", {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)}
    )
    if len(cache) != len(selected):
        raise ValueError(f"Expected {len(selected)} tokenized rows, got {len(cache)}")
    offsets = blocking_wait(cache.flat_field_document_offsets("input_ids", 0, len(cache)))
    lengths = np.diff(offsets)
    in_context = (lengths > 0) & (lengths <= CONTEXT)
    manifest.update(
        cache=cache_root,
        raw_cache_tokens=int(lengths.sum()),
        eligible_tokens=int(lengths[in_context].sum()),
        eligible_rows=int(in_context.sum()),
        over_context_rows=int((lengths > CONTEXT).sum()),
        empty_rows=int((lengths == 0).sum()),
    )
    (root / "mix-receipt.json").write_text(json.dumps(manifest, indent=2))
    LOGGER.info("Completed training cache: %s", {key: value for key, value in manifest.items() if key != "selection"})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
