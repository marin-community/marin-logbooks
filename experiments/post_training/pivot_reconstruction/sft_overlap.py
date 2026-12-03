# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure task overlap between reconstructed PivotRL candidates and the 10.05 SFT mix's sources.

Rows are never the same across the two: pivots come from NVIDIA's RL releases and SFT documents
from separate trace datasets. A pivot task and an SFT trajectory share a task when they open with
the same task statement. Each pivot task's opening (system prompt plus first user message) is
indexed three ways, and every SFT conversation's opening is matched against it:

* ``exact``: the same normalized first user message.
* ``lines``: at least ``MIN_SHARED_LINES`` shared distinctive lines (``MIN_LINE_CHARS`` or longer,
  in at most ``MAX_LINE_TASKS`` pivot tasks), which survives different agent prompt templates
  wrapped around one issue or task description.
* ``id``: the same SWE ``instance_id`` or Terminus ``task_name``.

SFT sources are read from their pinned upstream Hugging Face revisions, one file at a time, since
filtering only removes rows. ``scan`` writes per-source counts and matched task keys; ``merge``
combines the scans into one summary.

    python -m experiments.post_training.pivot_reconstruction.sft_overlap scan \
        --pivots s3://.../pivot-reconstruction/2026-12-03 --output s3://.../overlap --sources agenttrove
"""

import argparse
import collections
import fnmatch
import hashlib
import io
import json
import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import msgspec
import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download
from marin.datakit.download import agenttrove, open_swe_traces, penfever_rollouts
from marin.datakit.download.nemotron_sft_v3 import NEMOTRON_SFT_V3_REPOSITORIES
from rigging.filesystem.storage_path import StoragePath, prefix_join

logger = logging.getLogger(__name__)

SFT_MANIFEST = "experiments/grug/moe_hero_ep/hero_sft_stores_2026_09_29.json"
MIN_LINE_CHARS = 40
MAX_LINE_TASKS = 5
MIN_SHARED_LINES = 3
MAX_EXAMPLES = 5
ID_KEYS = frozenset({"instance_id", "task_id", "task_name"})
USER_ROLES = frozenset({"user", "human"})
SYSTEM_ROLES = frozenset({"system", "developer"})
PARQUET_BATCH_ROWS = 32

_decoder = msgspec.json.Decoder()
_whitespace = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _whitespace.sub(" ", text).strip().lower()


def _hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _lines(text: str) -> set[int]:
    return {_hash(n) for line in text.splitlines() if len(n := _norm(line)) >= MIN_LINE_CHARS}


# ---------------------------------------------------------------------------------------------
# Generic opening extraction
# ---------------------------------------------------------------------------------------------


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_content_text(part) for part in content)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("value") or content.get("content") or "")
    return ""


def _messages(value: Any) -> list[dict[str, Any]] | None:
    """The first list of role-tagged messages found anywhere in ``value``."""
    if isinstance(value, str) and value[:1] == "[" and '"role"' in value[:2000]:
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, list):
        items = [json.loads(v) if isinstance(v, str) and v[:1] == "{" else v for v in value[:4]]
        if items and all(isinstance(item, dict) and ("role" in item or "from" in item) for item in items):
            return [json.loads(v) if isinstance(v, str) else v for v in value]
        for item in value:
            if found := _messages(item):
                return found
        return None
    if isinstance(value, dict):
        for item in value.values():
            if found := _messages(item):
                return found
    return None


def _ids(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ID_KEYS and isinstance(item, str) and item:
                out.add(item)
            elif isinstance(item, (dict, list)) and key not in ("messages", "conversations"):
                _ids(item, out)
    elif isinstance(value, list):
        for item in value[:50]:
            if isinstance(item, dict):
                _ids(item, out)


@dataclass(frozen=True)
class Opening:
    system: str
    user: str
    ids: frozenset[str]


def opening(row: dict[str, Any]) -> Opening | None:
    messages = _messages(row)
    if not messages:
        return None
    system = ""
    for message in messages:
        role = str(message.get("role") or message.get("from") or "").lower()
        text = _content_text(message.get("content", message.get("value")))
        if role in SYSTEM_ROLES and not system:
            system = text
        elif role in USER_ROLES:
            ids: set[str] = set()
            _ids(row, ids)
            return Opening(system, text, frozenset(ids))
    return None


# ---------------------------------------------------------------------------------------------
# Pivot index
# ---------------------------------------------------------------------------------------------


@dataclass
class PivotIndex:
    """Pivot tasks keyed by ``component/first-user-hash``, with exact, line and id lookups."""

    exact: dict[int, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    lines: dict[int, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    ids: dict[str, set[str]] = field(default_factory=lambda: collections.defaultdict(set))
    task_lines: dict[str, int] = field(default_factory=dict)
    tasks_per_component: collections.Counter = field(default_factory=collections.Counter)


def _candidate_rows(path: str) -> Iterator[dict[str, Any]]:
    with StoragePath(path).open("rb") as handle:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(handle), encoding="utf-8", newline="\n")
        for line in reader:
            if line.strip():
                yield _decoder.decode(line)


def build_index(pivots: str) -> PivotIndex:
    index = PivotIndex()
    fs_paths = sorted(StoragePath(prefix_join(pivots, "*/*/candidates-*.jsonl.zst")).glob(), key=str)
    seen_trajectories: set[tuple[str, str, int]] = set()
    for path in fs_paths:
        for row in _candidate_rows(str(path)):
            meta = row["pivot_reconstruction"]
            component = meta["component"]
            trajectory = (component, meta["trajectory_key"], meta["history_index"])
            if trajectory in seen_trajectories:
                continue
            seen_trajectories.add(trajectory)
            messages = [item for item in row["responses_create_params"]["input"] if "role" in item]
            found = opening({"messages": messages})
            if found is None:
                continue
            task = f"{component}/{_hash(_norm(found.user)):016x}"
            if task in index.task_lines:
                continue
            index.tasks_per_component[component] += 1
            index.exact[_hash(_norm(found.user))].add(task)
            task_lines = _lines(found.system + "\n" + found.user)
            index.task_lines[task] = len(task_lines)
            for line in task_lines:
                index.lines[line].add(task)
            for value in (row.get("metadata") or {}).get("instance_id"), row.get("task_name"):
                if value:
                    index.ids[value].add(task)
        logger.info("indexed %s: %d tasks", path, len(index.task_lines))
    boilerplate = [line for line, tasks in index.lines.items() if len(tasks) > MAX_LINE_TASKS]
    for line in boilerplate:
        del index.lines[line]
    logger.info(
        "index: %d tasks, %d distinctive lines (%d boilerplate dropped)",
        len(index.task_lines),
        len(index.lines),
        len(boilerplate),
    )
    return index


def matches(index: PivotIndex, found: Opening) -> dict[str, set[str]]:
    """Pivot tasks this SFT opening shares, by method."""
    shared: collections.Counter = collections.Counter()
    for line in _lines(found.system + "\n" + found.user):
        for task in index.lines.get(line, ()):
            shared[task] += 1
    by_lines = {
        task for task, count in shared.items() if count >= min(MIN_SHARED_LINES, index.task_lines[task]) and count >= 2
    }
    return {
        "exact": set(index.exact.get(_hash(_norm(found.user)), ())),
        "lines": by_lines,
        "id": {task for value in found.ids for task in index.ids.get(value, ())},
    }


# ---------------------------------------------------------------------------------------------
# SFT sources
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HfFiles:
    repo: str
    revision: str
    patterns: tuple[str, ...]


def sft_files(name: str) -> HfFiles:
    """The pinned upstream files of one 10.05 SFT source."""
    if name.startswith("nemotron_sft_v3/"):
        _, family, partition = name.split("/")
        repo, revision, partitions = NEMOTRON_SFT_V3_REPOSITORIES[family]
        return HfFiles(repo, revision, (partitions[partition],))
    if name in open_swe_traces.OPEN_SWE_TRACES_PARTITIONS:
        pattern, _ = open_swe_traces.OPEN_SWE_TRACES_PARTITIONS[name]
        return HfFiles(open_swe_traces.HF_DATASET_ID, open_swe_traces.HF_REVISION, (pattern,))
    if name.startswith("penfever-traces/"):
        rollout = next(r for r in penfever_rollouts.PENFEVER_ROLLOUTS if r.marin_name == name)
        return HfFiles(rollout.hf_dataset_id, rollout.revision, ("*.parquet", "*.jsonl", "**/*.parquet", "**/*.jsonl"))
    if name == "agenttrove":
        return HfFiles(
            agenttrove.HF_DATASET_ID, agenttrove.HF_REVISION, ("*.parquet", "*.jsonl", "**/*.parquet", "**/*.jsonl")
        )
    raise ValueError(f"no upstream mapping for SFT source {name!r}")


def _file_rows(path: str) -> Iterator[dict[str, Any] | None]:
    """Rows of a parquet or JSONL file; None for a malformed JSONL line, which upstream files contain."""
    if path.endswith(".parquet"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=PARQUET_BATCH_ROWS):
            yield from batch.to_pylist()
        return
    with open(path, "rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield _decoder.decode(line)
            except msgspec.DecodeError:
                yield None


@dataclass
class SourceResult:
    documents: int = 0
    documents_without_opening: int = 0
    documents_malformed: int = 0
    documents_matching: collections.Counter = field(default_factory=collections.Counter)
    tasks: dict[str, dict[str, set[str]]] = field(
        default_factory=lambda: collections.defaultdict(lambda: collections.defaultdict(set))
    )
    examples: list[dict[str, Any]] = field(default_factory=list)


def scan_source(name: str, index: PivotIndex, download_dir: str) -> SourceResult:
    spec = sft_files(name)
    files = [
        f
        for f in HfApi().list_repo_files(spec.repo, repo_type="dataset", revision=spec.revision)
        if any(fnmatch.fnmatch(f, pattern) for pattern in spec.patterns)
    ]
    if not files:
        raise ValueError(f"{name}: no files match {spec.patterns} in {spec.repo}@{spec.revision}")
    result = SourceResult()
    for file in files:
        path = hf_hub_download(spec.repo, file, repo_type="dataset", revision=spec.revision, local_dir=download_dir)
        for row in _file_rows(path):
            result.documents += 1
            if row is None:
                result.documents_malformed += 1
                continue
            found = opening(row)
            if found is None:
                result.documents_without_opening += 1
                continue
            found_matches = matches(index, found)
            components = set()
            for method, tasks in found_matches.items():
                for task in tasks:
                    component = task.rsplit("/", 1)[0]
                    components.add(component)
                    result.tasks[component][method].add(task)
                    result.documents_matching[f"{component}|{method}"] += 1
            for component in components:
                result.documents_matching[f"{component}|any"] += 1
            if components and len(result.examples) < MAX_EXAMPLES:
                result.examples.append(
                    {
                        "file": file,
                        "methods": {m: sorted(t)[:3] for m, t in found_matches.items() if t},
                        "sft_user_head": found.user[:300],
                    }
                )
        os.remove(path)
        logger.info("%s: %s done, %d documents so far", name, file, result.documents)
    return result


def scan(pivots: str, output: str, sources: list[str], download_dir: str) -> None:
    index = build_index(pivots)
    for name in sources:
        result = scan_source(name, index, download_dir)
        summary = {
            "source": name,
            "upstream": vars(sft_files(name)),
            "documents": result.documents,
            "documents_without_opening": result.documents_without_opening,
            "documents_malformed": result.documents_malformed,
            "documents_matching": dict(result.documents_matching),
            "pivot_tasks_matched": {
                component: {
                    **{method: len(tasks) for method, tasks in methods.items()},
                    "any": len(set().union(*methods.values())),
                }
                for component, methods in result.tasks.items()
            },
            "pivot_tasks_per_component": dict(index.tasks_per_component),
            "examples": result.examples,
        }
        keys = {component: sorted(set().union(*methods.values())) for component, methods in result.tasks.items()}
        target = prefix_join(output, "scans/" + name.replace("/", "__"))
        StoragePath(target + ".json").write_text(json.dumps(summary, indent=2))
        StoragePath(target + ".keys.json").write_text(json.dumps(keys))
        logger.info("%s: %s", name, json.dumps(summary["pivot_tasks_matched"]))


def merge(output: str) -> None:
    """Union matched pivot tasks across all scanned sources into ``summary.json``."""
    summaries = []
    union: dict[str, set[str]] = collections.defaultdict(set)
    tasks_per_component: dict[str, int] = {}
    for path in sorted(StoragePath(prefix_join(output, "scans/*.keys.json")).glob(), key=str):
        keys = json.loads(StoragePath(str(path)).read_text())
        summary = json.loads(StoragePath(str(path).removesuffix(".keys.json") + ".json").read_text())
        tasks_per_component = summary["pivot_tasks_per_component"]
        summaries.append({k: summary[k] for k in ("source", "documents", "pivot_tasks_matched")})
        for component, tasks in keys.items():
            union[component] |= set(tasks)
    merged = {
        "pivot_tasks_with_any_sft_overlap": {
            component: {"matched": len(union.get(component, ())), "total": total}
            for component, total in sorted(tasks_per_component.items())
        },
        "by_source": [s for s in summaries if s["pivot_tasks_matched"]],
        "sources_without_overlap": [s["source"] for s in summaries if not s["pivot_tasks_matched"]],
    }
    StoragePath(prefix_join(output, "summary.json")).write_text(json.dumps(merged, indent=2))
    print(json.dumps(merged["pivot_tasks_with_any_sft_overlap"], indent=2))


def manifest_sources(group: str) -> list[str]:
    with open(SFT_MANIFEST) as handle:
        names = list(json.load(handle)["stores"])
    prefixes = {
        "nemotron": ("nemotron_sft_v3/agentic", "nemotron_sft_v3/swe", "nemotron_sft_v3/opencode"),
        "open_swe": ("open_swe_traces/",),
        "penfever": ("penfever-traces/",),
        "agenttrove": ("agenttrove",),
    }[group]
    return [name for name in names if name.startswith(prefixes) and name != "agenttrove-glm53-compactions"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    scan_parser = sub.add_parser("scan")
    scan_parser.add_argument("--pivots", required=True)
    scan_parser.add_argument("--output", required=True)
    scan_parser.add_argument("--group", choices=("nemotron", "open_swe", "penfever", "agenttrove"))
    scan_parser.add_argument("--sources", nargs="*", default=())
    scan_parser.add_argument("--download-dir", default=os.environ.get("TMPDIR", "/tmp") + "/sft_overlap")
    merge_parser = sub.add_parser("merge")
    merge_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.output)
        return
    sources = list(args.sources) or manifest_sources(args.group)
    logger.info("scanning %d sources: %s", len(sources), sources)
    scan(args.pivots, args.output, sources, args.download_dir)


if __name__ == "__main__":
    main()
