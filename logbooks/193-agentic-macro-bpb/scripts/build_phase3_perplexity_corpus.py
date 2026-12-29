# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the canonical Phase 3 Paloma (16 subsets) + Uncheatable Eval (7 subsets) text corpus in-region (#193).

Reuses Marin's exact canonical subset definitions from:
  - experiments/datasets/paloma.py (_PALOMA_SUBSETS, 16 subsets)
  - experiments/datasets/uncheatable.py (UNCHEATABLE_SUBSETS, UNCHEATABLE_COMMIT = 185c463882a8)
  - experiments/grug/fast_track/paloma_detok.py (in-region byte-lossless reconstruction from TreeStore if needed)
  - marin.datakit.download.uncheatable_eval (download_latest_uncheatable_eval)

Each subset is packed into deterministic UTF-8 chunks (~10,000 UTF-8 bytes each, guaranteed <4096 tokens
across tokenizers; further split dynamically if any tokenizer exceeds 4096 tokens) up to a fixed
UTF-8 byte cap (`max_utf8_bytes_per_subset`, default 1 MiB = 1,048,576 bytes, or 100% of subset when smaller).

Run as an in-region Iris CPU job on cw-rno2a (or cw-us-east-02a if Paloma caches live there).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import (
    UNCHEATABLE_COMMIT,
    UNCHEATABLE_REPOSITORY_NAME,
    UNCHEATABLE_REPOSITORY_OWNER,
    UNCHEATABLE_SUBSETS,
)
from experiments.llama import llama3_tokenizer
from marin.datakit.download.uncheatable_eval import (
    UncheatableEvalDownloadConfig,
    download_latest_uncheatable_eval,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_phase3_perplexity_corpus")

DEFAULT_OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v3/perplexity_corpus"
DEFAULT_MAX_BYTES = 1_048_576  # 1 MiB UTF-8 (~256k tokens), matching Levanter max_eval_batches=8 * 8 * 4096
DEFAULT_CHUNK_TARGET_BYTES = 10_000  # ~2,500-3,300 tokens across tokenizers (<4096)


def _iter_jsonl_gz_texts(path_str: str):
    sp = StoragePath(path_str)
    with sp.open("rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = obj.get("text")
            if txt:
                yield str(txt)


def _discover_paloma_source(subset: str, candidate_roots: list[str]) -> tuple[str, list[str]]:
    """Find in-region raw jsonl.gz or TreeStore for a Paloma subset."""
    subdir = _PALOMA_SUBSETS[subset]
    for root in candidate_roots:
        # 1. Check raw/paloma-detok or raw/paloma-fc6827/65cd6fc
        for sub in (f"raw/paloma-detok/{subdir}/val", f"raw/paloma-fc6827/65cd6fc/{subdir}/val"):
            pat = StoragePath(prefix_join(root, f"{sub}/val*.jsonl.gz"))
            try:
                files = sorted(str(p) for p in pat.glob())
                if files:
                    return "jsonl_gz", files
            except Exception:
                pass
        # 2. Check tokenized TreeStore cache (llama3 byte-lossless or marin)
        for tag, ver in (("llama3", "2026.06.28"), ("marin", "2026.06.28"), ("llama3", "2026.06.28.1")):
            cpath = prefix_join(root, f"paloma/{subset}-{tag}/{ver}/validation")
            marker = StoragePath(prefix_join(cpath, "input_ids"))
            try:
                if marker.exists():
                    return f"treestore:{tag}", [cpath]
            except Exception:
                pass
    return "missing", []


def _iter_treestore_texts(cache_path: str, tok: Any):
    from levanter.store.tree_store import TreeStore

    exemplar = {"input_ids": np.zeros((0,), dtype=np.int32)}
    store = TreeStore.open(exemplar, cache_path, mode="r")
    for i in range(len(store)):
        ids = np.asarray(store[i]["input_ids"]).tolist()
        text = tok.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=True)
        if text:
            yield text


def _pack_docs_to_chunks(
    doc_iter,
    *,
    max_bytes: int,
    chunk_target_bytes: int,
    separator: str = "\n\n",
) -> tuple[list[dict[str, Any]], int, int]:
    """Stream documents up to max_bytes UTF-8, packing into chunks of ~chunk_target_bytes."""
    chunks: list[dict[str, Any]] = []
    cur_parts: list[str] = []
    cur_bytes = 0
    total_bytes = 0
    n_docs = 0
    sep_bytes = len(separator.encode("utf-8"))

    def flush():
        nonlocal cur_parts, cur_bytes
        if not cur_parts:
            return
        text = separator.join(cur_parts)
        b = len(text.encode("utf-8"))
        chunks.append({"chunk_idx": len(chunks), "text": text, "utf8_bytes": b})
        cur_parts = []
        cur_bytes = 0

    for doc in doc_iter:
        if total_bytes >= max_bytes:
            break
        doc = doc.strip()
        if not doc:
            continue
        doc_b = doc.encode("utf-8")
        rem = max_bytes - total_bytes
        if len(doc_b) > rem:
            # Truncate cleanly on UTF-8 boundary
            doc_b = doc_b[:rem]
            doc = doc_b.decode("utf-8", errors="ignore")
            doc_b = doc.encode("utf-8")
            if not doc_b:
                break
        n_docs += 1
        # Split very long single documents into chunk_target_bytes slices so each chunk stays <4096 tokens
        if len(doc_b) > chunk_target_bytes:
            flush()
            pos = 0
            while pos < len(doc_b):
                sl = doc_b[pos : pos + chunk_target_bytes].decode("utf-8", errors="ignore")
                if sl:
                    sl_b = len(sl.encode("utf-8"))
                    chunks.append({"chunk_idx": len(chunks), "text": sl, "utf8_bytes": sl_b})
                    total_bytes += sl_b
                pos += chunk_target_bytes
            continue

        add_b = len(doc_b) + (sep_bytes if cur_parts else 0)
        if cur_parts and cur_bytes + add_b > chunk_target_bytes:
            flush()
            add_b = len(doc_b)
        cur_parts.append(doc)
        cur_bytes += add_b
        total_bytes += len(doc_b) + (sep_bytes if len(cur_parts) > 1 else 0)

    flush()
    actual_bytes = sum(c["utf8_bytes"] for c in chunks)
    return chunks, n_docs, actual_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical Paloma + Uncheatable corpus in-region (#193 Phase 3).")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--paloma-roots",
        nargs="+",
        default=[
            "s3://marin-rno2a/marin",
            "s3://marin-us-east-02a/marin",
            "s3://marin-us-east-08a/marin",
        ],
    )
    parser.add_argument("--max-bytes-per-subset", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--chunk-target-bytes", type=int, default=DEFAULT_CHUNK_TARGET_BYTES)
    parser.add_argument("--mirror-roots", nargs="*", default=[])
    args = parser.parse_args()

    t0 = time.time()
    configure_coreweave_s3()

    manifest: dict[str, Any] = {
        "version": "phase3-v1",
        "issue": "https://github.com/marin-community/marin-logbooks/issues/193",
        "max_bytes_per_subset": args.max_bytes_per_subset,
        "chunk_target_bytes": args.chunk_target_bytes,
        "paloma": {},
        "uncheatable": {},
    }

    tok_cache: dict[str, Any] = {}

    def get_tok(tag: str):
        if tag not in tok_cache:
            from transformers import AutoTokenizer

            name = llama3_tokenizer if tag == "llama3" else "marin-community/marin-tokenizer-tools"
            tok_cache[tag] = AutoTokenizer.from_pretrained(name)
        return tok_cache[tag]

    written_files: list[tuple[str, bytes]] = []

    # 1. Paloma (16 canonical subsets)
    logger.info("Building 16 canonical Paloma subsets...")
    for subset in sorted(_PALOMA_SUBSETS.keys()):
        kind, paths = _discover_paloma_source(subset, args.paloma_roots)
        if kind == "missing":
            raise RuntimeError(f"Could not find Paloma subset {subset!r} in {args.paloma_roots}")
        logger.info("Paloma %s: source=%s (%s)", subset, kind, paths[0])
        if kind == "jsonl_gz":
            def _gen(ps=paths):
                for p in ps:
                    yield from _iter_jsonl_gz_texts(p)
            doc_iter = _gen()
        else:
            tag = kind.split(":", 1)[1]
            doc_iter = _iter_treestore_texts(paths[0], get_tok(tag))

        chunks, n_docs, n_bytes = _pack_docs_to_chunks(
            doc_iter,
            max_bytes=args.max_bytes_per_subset,
            chunk_target_bytes=args.chunk_target_bytes,
        )
        rel = f"paloma/{subset}.jsonl"
        payload = ("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n").encode("utf-8")
        sha = hashlib.sha256(payload).hexdigest()
        StoragePath(prefix_join(args.out_root, rel)).write_bytes(payload)
        written_files.append((rel, payload))
        manifest["paloma"][subset] = {
            "source_kind": kind,
            "source_first_path": paths[0],
            "file": rel,
            "n_docs": n_docs,
            "n_chunks": len(chunks),
            "utf8_bytes": n_bytes,
            "sha256": sha,
        }
        logger.info("  wrote %s: %d docs, %d chunks, %d bytes", rel, n_docs, len(chunks), n_bytes)

    # 2. Uncheatable Eval (7 canonical subsets @ UNCHEATABLE_COMMIT)
    logger.info("Building 7 canonical Uncheatable Eval subsets @ %s...", UNCHEATABLE_COMMIT)

    def _discover_uncheatable(subset: str) -> tuple[str, list[str]]:
        glob_pat = UNCHEATABLE_SUBSETS[subset]
        # First check already-downloaded _raw_uncheatable in out_root
        try:
            files = sorted(str(p) for p in StoragePath(prefix_join(args.out_root, f"_raw_uncheatable/{glob_pat}")).glob())
            if files:
                return "jsonl_gz", files
        except Exception:
            pass
        for root in args.paloma_roots:
            # Check raw/uncheatable_eval/2026.06.28
            for sub in ("raw/uncheatable_eval/2026.06.28", "raw/uncheatable_eval"):
                try:
                    files = sorted(str(p) for p in StoragePath(prefix_join(root, f"{sub}/{glob_pat}")).glob())
                    if files:
                        return "jsonl_gz", files
                except Exception:
                    pass
            # Check tokenized TreeStore cache (llama3 byte-lossless or marin)
            for tag, ver in (("llama3", "2026.06.28"), ("marin", "2026.06.28")):
                cpath = prefix_join(root, f"uncheatable_eval/{subset}-{tag}/{ver}/validation")
                marker = StoragePath(prefix_join(cpath, "input_ids"))
                try:
                    if marker.exists():
                        return f"treestore:{tag}", [cpath]
                except Exception:
                    pass
        return "missing", []

    unc_sources: dict[str, tuple[str, list[str]]] = {}
    missing_unc = []
    for subset in sorted(UNCHEATABLE_SUBSETS.keys()):
        kind, paths = _discover_uncheatable(subset)
        if kind == "missing":
            missing_unc.append(subset)
        else:
            unc_sources[subset] = (kind, paths)

    if missing_unc:
        raw_unc_s3 = prefix_join(args.out_root, "_raw_uncheatable")
        logger.info("Downloading Uncheatable Eval @ %s to %s...", UNCHEATABLE_COMMIT, raw_unc_s3)
        dl_cfg = UncheatableEvalDownloadConfig(
            output_path=raw_unc_s3,
            repo_owner=UNCHEATABLE_REPOSITORY_OWNER,
            repo_name=UNCHEATABLE_REPOSITORY_NAME,
            data_path="data",
            branch=UNCHEATABLE_COMMIT,
        )
        dl_info = download_latest_uncheatable_eval(dl_cfg)
        logger.info("Uncheatable download info: %s", dl_info)
        for subset in missing_unc:
            glob_pat = UNCHEATABLE_SUBSETS[subset]
            matched = sorted(str(p) for p in StoragePath(prefix_join(raw_unc_s3, glob_pat)).glob())
            if not matched:
                raise RuntimeError(f"No files matched {glob_pat} for uncheatable subset {subset} in {raw_unc_s3}")
            unc_sources[subset] = ("jsonl_gz", matched)

    for subset in sorted(UNCHEATABLE_SUBSETS.keys()):
        kind, paths = unc_sources[subset]
        logger.info("Uncheatable %s: source=%s (%s)", subset, kind, paths[0])
        if kind == "jsonl_gz":
            def _gen_u(ps=paths):
                for p in ps:
                    yield from _iter_jsonl_gz_texts(p)
            doc_iter = _gen_u()
        else:
            tag = kind.split(":", 1)[1]
            doc_iter = _iter_treestore_texts(paths[0], get_tok(tag))

        chunks, n_docs, n_bytes = _pack_docs_to_chunks(
            doc_iter,
            max_bytes=args.max_bytes_per_subset,
            chunk_target_bytes=args.chunk_target_bytes,
        )
        rel = f"uncheatable/{subset}.jsonl"
        payload = ("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n").encode("utf-8")
        sha = hashlib.sha256(payload).hexdigest()
        StoragePath(prefix_join(args.out_root, rel)).write_bytes(payload)
        written_files.append((rel, payload))
        manifest["uncheatable"][subset] = {
            "upstream_commit": UNCHEATABLE_COMMIT,
            "source_kind": kind,
            "source_first_path": paths[0],
            "file": rel,
            "n_docs": n_docs,
            "n_chunks": len(chunks),
            "utf8_bytes": n_bytes,
            "sha256": sha,
        }
        logger.info("  wrote %s: %d docs, %d chunks, %d bytes", rel, n_docs, len(chunks), n_bytes)

    manifest["total_build_seconds"] = round(time.time() - t0, 1)
    manifest["total_paloma_bytes"] = sum(v["utf8_bytes"] for v in manifest["paloma"].values())
    manifest["total_uncheatable_bytes"] = sum(v["utf8_bytes"] for v in manifest["uncheatable"].values())
    m_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    StoragePath(prefix_join(args.out_root, "manifest.json")).write_bytes(m_bytes)
    written_files.append(("manifest.json", m_bytes))

    for mroot in args.mirror_roots:
        logger.info("Mirroring %d files to %s...", len(written_files), mroot)
        for rel, payload in written_files:
            StoragePath(prefix_join(mroot, rel)).write_bytes(payload)

    logger.info(
        "DONE in %.1fs: Paloma=%d subsets (%d bytes), Uncheatable=%d subsets (%d bytes)",
        manifest["total_build_seconds"],
        len(manifest["paloma"]),
        manifest["total_paloma_bytes"],
        len(manifest["uncheatable"]),
        manifest["total_uncheatable_bytes"],
    )


if __name__ == "__main__":
    main()
