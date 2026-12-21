# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage, tokenize, and decontaminate terminal_bench and tb_science_lite for Phase 3 pooled-nmax-v2."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import re
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from huggingface_hub import HfApi, hf_hub_download
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import (
    CacheCatalog,
    CacheCatalogEntry,
    CacheLedger,
    TreeCache,
    consolidate_shard_cache_ledgers,
    write_levanter_cache,
)
from levanter.store.tree_store import TreeStore
from levanter.utils.thread_utils import blocking_wait
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER
from experiments.sft_new_mix.decontaminate_1005 import read_drop_rows
from experiments.sft_new_mix.scan_packed_snowball import DEFAULT_INDEX, DEFAULT_REFERENCE, TOKENIZER
from experiments.sft_new_mix.scan_sft_stores import (
    all_chunks,
    collect,
    read_manifest_stores,
    scan_chunks,
    write_drop_list,
)

logger = logging.getLogger(__name__)

REPO = "ricdomolm/deepseek-synthetic"
REVISION = "68135eb233746d430197a9cc2da295a4e4409857"
NEW_SPLITS = ("terminal_bench", "tb_science_lite")
EXISTING_7SPLITS_CLEAN = (
    "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/datakit/decontaminated-store-v2/"
    "sft/phase3-pooled-nmax"
)
EXISTING_7SPLITS_DROPPED_ROWS = 499
EXISTING_7SPLITS_TRACES = 91_630  # distinct within-split trajectories in 7-split source before 499 row drops
TB_SCIENCE_V0_1_REF = "s3://marin-rno2a/marin/experiments/sftscale134/phase3-v2/tb_science_v0_1_tasks.json"
DEFAULT_OUTPUT_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase3-v2"
CONTEXT = 262_144
PACK = 256
SHINGLE_LEN = 13

ASSISTANT_WITH_WEIGHTS = """
    {%- set cut = message.get('budget_cut', false) -%}
    {%- set reasoning_cut = cut and message.get('reasoning_content')
          and not message.get('content') and not message.get('tool_calls') -%}
    {%- set response -%}
      {%- if message.get('reasoning_content') -%}
        {{- '<|start_think|>' ~ message.reasoning_content -}}
        {%- if not reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
      {%- endif -%}
      {{- text(content) | trim -}}
      {{- tool_calls(message.get('tool_calls') or []) -}}
      {%- if not cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
    {%- endset -%}
    {%- if message.get('weight', 1) == 1 -%}
      {% generation %}{{- response -}}{% endgeneration %}
    {%- else -%}
      {{- response -}}
    {%- endif -%}
    {%- if reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
    {%- if cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
"""


def phase3_chat_format() -> ChatLmDatasetFormat:
    before, generation, assistant = MARIN_CHAT_TEMPLATE.partition("{% generation %}")
    _, end_generation, after = assistant.partition("{% endgeneration %}")
    if not generation or not end_generation or "message.role == 'assistant'" not in before:
        raise ValueError("Missing assistant generation block in MARIN_CHAT_TEMPLATE")
    return ChatLmDatasetFormat(
        chat_template=before + ASSISTANT_WITH_WEIGHTS + after,
        mask_user_turns=True,
        pack=PACK,
        slice_strategy="raise",
    )


def _norm_slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _extract_row_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for m in messages:
        for k in ("content", "reasoning_content"):
            v = m.get(k)
            if isinstance(v, str) and v:
                parts.append(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
    return "\n".join(parts)


class TbScience01Matcher:
    """Match tb_science_lite rows against the 70 Terminal-Bench Science v0.1.0 tasks."""

    def __init__(self, ref_data: dict[str, Any]) -> None:
        self.repo = ref_data["repo"]
        self.tag = ref_data["tag"]
        self.sha = ref_data["sha"]
        self.slugs: dict[str, str] = {}
        raw_index: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
        for task in ref_data["tasks"]:
            slug = task["slug"]
            self.slugs[_norm_slug(slug)] = slug
            ws = _words(task["instruction"])
            for i in range(0, max(0, len(ws) - SHINGLE_LEN + 1)):
                raw_index[tuple(ws[i : i + SHINGLE_LEN])].add(slug)
        # Drop boilerplate shingles shared across >2 TB-Science 0.1 tasks (e.g. Harbor anti-cheat header)
        self.boilerplate_shingles = sum(1 for slugs in raw_index.values() if len(slugs) > 2)
        self.shingle_index: dict[tuple[str, ...], set[str]] = {
            sh: slugs for sh, slugs in raw_index.items() if len(slugs) <= 2
        }

    def match_row(self, task_id: str, messages: list[dict[str, Any]]) -> tuple[str, str, str] | None:
        """Return (matched_slug, match_type, detail) if row overlaps any TB-Science 0.1 task."""
        nt = _norm_slug(task_id)
        if nt in self.slugs:
            return (self.slugs[nt], "exact_slug", task_id)
        for norm_slug, orig_slug in self.slugs.items():
            if len(norm_slug) >= 8 and norm_slug in nt:
                return (orig_slug, "substring_slug", task_id)
        ws = _words(_extract_row_text(messages))
        for i in range(0, max(0, len(ws) - SHINGLE_LEN + 1)):
            sh = tuple(ws[i : i + SHINGLE_LEN])
            hits = self.shingle_index.get(sh)
            if hits:
                slug = sorted(hits)[0]
                return (slug, f"{SHINGLE_LEN}_gram", " ".join(sh))
        return None


def _count_assistant_tokens(train_path: str) -> tuple[int, int, int]:
    ledger = CacheLedger.load(train_path)
    total_rows = int(ledger.total_num_rows)
    total_tokens = int(ledger.field_counts["input_ids"])
    cache = TreeCache.load(
        train_path,
        {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)},
    )
    asst = 0
    chunk = 4 * 1024 * 1024
    for offset in range(0, total_tokens, chunk):
        masks = blocking_wait(cache.get_flat_field_batch("assistant_masks", [offset], min(chunk, total_tokens - offset)))
        asst += int(np.count_nonzero(masks[0]))
    return total_rows, total_tokens, asst


def _drop_rows_from_cache(raw_dir: str, clean_dir: str, drops: dict[str, frozenset[int]]) -> dict[str, Any]:
    raw_train = prefix_join(raw_dir, "train")
    clean_train = prefix_join(clean_dir, "train")
    raw_ledger = CacheLedger.load(raw_train)
    chat_ex = {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)}
    shard_dests: list[str] = []
    for shard_name in sorted(raw_ledger.shard_rows):
        src_shard = prefix_join(raw_train, shard_name)
        dst_shard = prefix_join(clean_train, shard_name)
        skip = drops.get(shard_name, frozenset())
        if not (StoragePath(dst_shard) / "shard_ledger.json").exists():

            def _iter_kept(path: str = src_shard, dropped: frozenset[int] = skip) -> Iterator[dict[str, np.ndarray]]:
                store = TreeStore.open(chat_ex, path, mode="r", cache_metadata=True)
                kept = [r for r in range(len(store)) if r not in dropped]
                for i in range(0, len(kept), 64):
                    yield from store.get_batch_sync(kept[i : i + 64])

            write_levanter_cache(_iter_kept(), dst_shard, metadata={}, batch_size=256)
        shard_dests.append(dst_shard)
    consolidate_shard_cache_ledgers(shard_dests, clean_train, chat_ex)
    clean_rows, clean_tokens, clean_asst = _count_assistant_tokens(clean_train)
    return {
        "raw_rows": int(raw_ledger.total_num_rows),
        "raw_tokens": int(raw_ledger.field_counts["input_ids"]),
        "dropped_rows": sum(len(v) for v in drops.values()),
        "clean_rows": clean_rows,
        "clean_tokens": clean_tokens,
        "clean_assistant_tokens": clean_asst,
        "cache_path": clean_dir,
        "train_path": clean_train,
    }


def _summarize_drop_list(drop_list_path: str, store_names: tuple[str, ...]) -> dict[str, Any]:
    with StoragePath(drop_list_path).open("rb") as stream:
        table = pq.read_table(stream, columns=["store", "shard", "row", "eval"])
    rows_by_store: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
    rows_by_store_eval: dict[str, dict[str, set[tuple[str, int]]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    for store, shard, row, eval_name in zip(
        table["store"].to_pylist(),
        table["shard"].to_pylist(),
        table["row"].to_pylist(),
        table["eval"].to_pylist(),
        strict=True,
    ):
        rows_by_store[store].add((shard, row))
        rows_by_store_eval[store][eval_name].add((shard, row))
    return {
        s: {
            "total_distinct_rows": len(rows_by_store[s]),
            "by_eval": {ev: len(v) for ev, v in sorted(rows_by_store_eval[s].items())},
        }
        for s in store_names
    }


def run(output_root: str, tb_ref_path: str, *, workers: int = 16) -> dict[str, Any]:
    configure_coreweave_s3()
    ref_data = json.loads(StoragePath(tb_ref_path).read_text())
    tb_matcher = TbScience01Matcher(ref_data)
    logger.info(
        "Loaded TB-Science v0.1.0 matcher: %d tasks, %d unique %d-grams",
        len(tb_matcher.slugs),
        len(tb_matcher.shingle_index),
        SHINGLE_LEN,
    )

    api = HfApi()
    all_files = api.list_repo_files(repo_id=REPO, revision=REVISION, repo_type="dataset")
    fmt = phase3_chat_format()
    cols = ["id", "task_id", "trace_id", "messages", "tools", "n_tokens", "n_train_tokens"]

    split_inventory: dict[str, Any] = {}
    raw_dirs: dict[str, str] = {}
    tb01_matches: list[dict[str, str]] = []

    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for split in NEW_SPLITS:
            split_files = sorted(f for f in all_files if f.startswith(f"data/{split}/") and f.endswith(".parquet"))
            if not split_files:
                raise ValueError(f"No parquet files found for {split} in {REPO}@{REVISION}")
            local_files = [
                hf_hub_download(repo_id=REPO, revision=REVISION, filename=f, repo_type="dataset", local_dir=str(tmp))
                for f in split_files
            ]

            # Pass 1: inventory & (for tb_science_lite) TB-Science 0.1 trace-level match detection
            total_rows = 0
            pos_rows = 0
            all_traces: set[str] = set()
            pos_traces: set[str] = set()
            matched_traces: set[str] = set()
            src_tokens = 0
            src_train_tokens = 0

            for lf in local_files:
                for batch in pq.ParquetFile(lf).iter_batches(batch_size=32, columns=cols):
                    for row in batch.to_pylist():
                        total_rows += 1
                        all_traces.add(row["trace_id"])
                        src_tokens += int(row["n_tokens"])
                        src_train_tokens += int(row["n_train_tokens"])
                        if row["n_train_tokens"] == 0:
                            continue
                        pos_rows += 1
                        pos_traces.add(row["trace_id"])
                        if split == "tb_science_lite":
                            hit = tb_matcher.match_row(str(row["task_id"]), row["messages"])
                            if hit is not None:
                                slug, mtype, detail = hit
                                matched_traces.add(row["trace_id"])
                                tb01_matches.append(
                                    {
                                        "id": str(row["id"]),
                                        "task_id": str(row["task_id"]),
                                        "trace_id": str(row["trace_id"]),
                                        "matched_tb_science_0_1_slug": slug,
                                        "match_type": mtype,
                                        "detail": detail[:200],
                                    }
                                )

            # Pass 2: stage kept positive-loss JSONL shards
            raw_dir = prefix_join(output_root, f"raw/{split}")
            raw_dirs[split] = raw_dir
            staged_paths: list[str] = []
            written_rows = 0
            tb01_dropped_rows = 0
            kept_traces: set[str] = set()

            for lf in local_files:
                stem = Path(lf).stem
                dest = prefix_join(output_root, f"staged/{split}/{stem}.jsonl")
                shard_written = 0
                with StoragePath(dest).open("wt") as handle:
                    for batch in pq.ParquetFile(lf).iter_batches(batch_size=32, columns=cols):
                        for row in batch.to_pylist():
                            if row["n_train_tokens"] == 0:
                                continue
                            if row["trace_id"] in matched_traces:
                                tb01_dropped_rows += 1
                                continue
                            tools = json.loads(row["tools"]) if row["tools"] else []
                            handle.write(
                                json.dumps(
                                    {"messages": row["messages"], "chat_template_kwargs": {"tools": tools}},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            kept_traces.add(row["trace_id"])
                            shard_written += 1
                            written_rows += 1
                if shard_written:
                    staged_paths.append(dest)
                logger.info("Staged %s/%s: %d rows kept", split, stem, shard_written)

            split_inventory[split] = {
                "shards": len(split_files),
                "source_rows": total_rows,
                "source_positive_loss_rows": pos_rows,
                "source_traces": len(all_traces),
                "source_positive_loss_traces": len(pos_traces),
                "source_tokens": src_tokens,
                "source_train_tokens": src_train_tokens,
                "tb_science_0_1_dropped_traces": len(matched_traces),
                "tb_science_0_1_dropped_rows": tb01_dropped_rows,
                "staged_rows": written_rows,
                "staged_traces": len(kept_traces),
            }

            if not staged_paths or written_rows == 0:
                raise ValueError(
                    f"Split {split} has 0 staged rows after filtering "
                    f"(source_pos_rows={pos_rows}, tb01_dropped_rows={tb01_dropped_rows})"
                )
            if not (StoragePath(prefix_join(raw_dir, "train")) / "ledger.json").exists():
                tokenize(
                    TokenizeConfig(
                        train_paths=staged_paths,
                        validation_paths=[],
                        tokenizer=TOKENIZER,
                        cache_path=raw_dir,
                        format=fmt,
                        max_workers=workers,
                        worker_resources=ResourceConfig(cpu=2, ram="12GB", disk="24GB"),
                        levanter_batch_size=8,
                    )
                )
            logger.info("Tokenized %s -> %s", split, raw_dir)

    # Save TB-Science 0.1 match log
    tb01_path = prefix_join(output_root, "tb_science_0_1_matches.json")
    StoragePath(tb01_path).write_text(json.dumps(tb01_matches, indent=2, sort_keys=True) + "\n")

    # Pass 3: December-policy ID decontam (exact mochisft2-decontam-phase3 method)
    scan_dir = prefix_join(output_root, "dec-id-decontam-scan")
    scan_manifest_path = prefix_join(scan_dir, "raw_manifest.json")
    scan_manifest = {
        "stores": {
            split: {
                "cache_path": raw_dirs[split],
                "tokenizer": TOKENIZER,
                "max_length": CONTEXT,
                "packed_sequences": int(CacheLedger.load(prefix_join(raw_dirs[split], "train")).total_num_rows),
            }
            for split in NEW_SPLITS
        }
    }
    StoragePath(scan_manifest_path).write_text(json.dumps(scan_manifest, indent=2, sort_keys=True) + "\n")
    stores = read_manifest_stores(scan_manifest_path)
    chunks = all_chunks(stores)
    chunks_dir = prefix_join(scan_dir, "chunks")
    collected_dir = prefix_join(scan_dir, "collected")
    drop_list_path = prefix_join(scan_dir, "drop_list.parquet")
    if not StoragePath(drop_list_path).exists():
        logger.info("Scanning %d chunks against December-policy ID reference...", len(chunks))
        scan_chunks(chunks, DEFAULT_INDEX, TOKENIZER, chunks_dir, workers=workers, worker_ram="8g")
        collect(chunks, chunks_dir, collected_dir)
        write_drop_list(collected_dir, DEFAULT_REFERENCE, stores, None, drop_list_path)

    dec_summary = _summarize_drop_list(drop_list_path, NEW_SPLITS)
    drops_by_store = read_drop_rows(drop_list_path)

    # Pass 4: Write clean caches + count assistant tokens for all 3 components
    clean_stats: dict[str, Any] = {}
    for split in NEW_SPLITS:
        clean_dir = prefix_join(output_root, f"clean/{split}")
        clean_stats[split] = _drop_rows_from_cache(raw_dirs[split], clean_dir, drops_by_store.get(split, {}))

    existing_train = prefix_join(EXISTING_7SPLITS_CLEAN, "train")
    ex_rows, ex_tokens, ex_asst = _count_assistant_tokens(existing_train)
    clean_stats["phase3_7splits"] = {
        "cache_path": EXISTING_7SPLITS_CLEAN,
        "train_path": existing_train,
        "dropped_rows": EXISTING_7SPLITS_DROPPED_ROWS,
        "clean_rows": ex_rows,
        "clean_tokens": ex_tokens,
        "clean_assistant_tokens": ex_asst,
    }

    # Build 3-component pooled-nmax-v2 manifest weighted proportionally by post-decontam tokens
    components_cfg = {
        "phase3-7splits": clean_stats["phase3_7splits"],
        "phase3-terminal-bench": clean_stats["terminal_bench"],
        "phase3-tb-science-lite": clean_stats["tb_science_lite"],
    }
    total_clean_tokens = sum(c["clean_tokens"] for c in components_cfg.values())
    total_clean_rows = sum(c["clean_rows"] for c in components_cfg.values())
    total_clean_asst = sum(c["clean_assistant_tokens"] for c in components_cfg.values())

    manifest_dir = prefix_join(output_root, "manifest")
    catalog_entries: dict[str, CacheCatalogEntry] = {}
    data_components: dict[str, Any] = {}
    train_weights: dict[str, float] = {}
    fmt_dict = {
        "type": "chat",
        "chat_template": fmt.chat_template,
        "mask_user_turns": True,
        "pack": PACK,
        "slice_strategy": "left",
    }
    for name, st in components_cfg.items():
        catalog_entries[name] = CacheCatalogEntry(cache_dir=st["train_path"], ledger=CacheLedger.load(st["train_path"]))
        data_components[name] = {
            "type": "cached",
            "cache_dir": st["train_path"],
            "flat_cache": True,
            "pack": PACK,
            "format": fmt_dict,
        }
        train_weights[name] = st["clean_tokens"] / total_clean_tokens

    catalog = CacheCatalog(splits={"train": catalog_entries})
    catalog_path = prefix_join(manifest_dir, "cache_catalog.json")
    StoragePath(catalog_path).write_text(catalog.to_json())
    data_json = {
        "auto_build_caches": False,
        "block_cross_document_attention": True,
        "cache_catalog": catalog_path,
        "components": data_components,
        "mixture_block_size": 64000,
        "stop_strategy": "restart",
        "tokenizer": SFT_MIX_TOKENIZER,
        "train_weights": train_weights,
    }
    data_json_path = prefix_join(manifest_dir, "data.json")
    StoragePath(data_json_path).write_text(json.dumps(data_json, indent=2, sort_keys=True) + "\n")

    # Estimate total clean trajectories (upper bound: subtract per-split row drops from staged traces if needed,
    # and also record exact Exp1 steps under both trace-proportional and token-proportional formulas)
    est_traces = (
        EXISTING_7SPLITS_TRACES
        + split_inventory["terminal_bench"]["staged_traces"]
        + split_inventory["tb_science_lite"]["staged_traces"]
    )
    exp1_steps_by_traces = math.ceil(est_traces / 200)
    # Also compute exact step count matching original pooled-nmax nominal passes (8.9192 passes)
    exp1_steps_by_passes = math.ceil(total_clean_tokens * (459 * 256 * CONTEXT / 3_453_544_787) / (256 * CONTEXT))

    receipt = {
        "source": f"{REPO}@{REVISION}",
        "tb_science_0_1_reference": f"{tb_matcher.repo}@{tb_matcher.tag} ({tb_matcher.sha})",
        "december_id_index": DEFAULT_INDEX,
        "december_id_reference": DEFAULT_REFERENCE,
        "new_splits_inventory": split_inventory,
        "tb_science_0_1_matches_path": tb01_path,
        "tb_science_0_1_match_count": len(tb01_matches),
        "december_id_decontam_summary": dec_summary,
        "clean_components": clean_stats,
        "combined_9split": {
            "rows": total_clean_rows,
            "tokens": total_clean_tokens,
            "assistant_loss_tokens": total_clean_asst,
            "assistant_loss_fraction": round(total_clean_asst / total_clean_tokens, 6),
            "est_traces": est_traces,
            "exp1_steps_by_traces_ceil_div_200": exp1_steps_by_traces,
            "exp1_steps_by_nominal_passes": exp1_steps_by_passes,
            "manifest_dir": manifest_dir,
            "data_json": data_json_path,
        },
    }
    receipt_path = prefix_join(output_root, "receipt.json")
    StoragePath(receipt_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tb-ref", default=TB_SCIENCE_V0_1_REF)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configure_logging(logging.INFO)
    if args.dry_run:
        fmt = phase3_chat_format()
        local_ref = Path("/Users/benfeuer/Documents/experiments/active/packed-snowball/tb_science_v0_1_tasks.json")
        ref_data = json.loads(local_ref.read_text())
        matcher = TbScience01Matcher(ref_data)
        # Positive self-test on task 0
        t0 = ref_data["tasks"][0]
        hit_slug = matcher.match_row(t0["slug"], [])
        hit_text = matcher.match_row("unrelated-task", [{"role": "user", "content": t0["instruction"]}])
        miss = matcher.match_row(
            "unrelated-task", [{"role": "user", "content": "Write a hello world script in python."}]
        )
        assert hit_slug is not None and hit_slug[1] == "exact_slug"
        assert hit_text is not None and hit_text[1] == f"{SHINGLE_LEN}_gram"
        assert miss is None
        print(
            f"DRY RUN OK: template={len(fmt.chat_template)} chars, "
            f"tb_science_0_1={len(matcher.slugs)} tasks ({len(matcher.shingle_index)} {SHINGLE_LEN}-grams), "
            f"self-test passed (slug={hit_slug[0]}, ngram={hit_text[0]}, miss=None)"
        )
        return
    run(args.output_root, args.tb_ref, workers=args.workers)


if __name__ == "__main__":
    main()
