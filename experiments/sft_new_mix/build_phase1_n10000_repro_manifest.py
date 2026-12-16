# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and CPU-verify the Phase 1 n10000 reproduction LmDataConfig manifest."""

import argparse
import hashlib
import json
import logging

import draccus
import numpy as np
from haliax import Axis
from levanter.data.text.datasets import (
    ChatDataset,
    LmDataConfig,
    dataset_for_component,
    load_lm_dataset_cache_from_ledger,
)
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, CacheLedger
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.sft_mixes import SFT_MIX_TOKENIZER
from experiments.sft_new_mix.scan_packed_snowball import PHASE1_TOKENIZED_ROOT

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/phase1-n10000-repro-manifest"
PACK = 256
SEQ_LEN = 262_144
MIXTURE_BLOCK_SIZE = 64_000
MASK_CHECK_ROWS = 20

N10000_CHAT_FORMAT = {
    "type": "chat",
    "chat_template": MARIN_CHAT_TEMPLATE,
    "mask_user_turns": True,
    "pack": PACK,
    "slice_strategy": "left",
}


def resolve_phase1_dose(tokenized_root: str, dose: int) -> str:
    """Locate the single Phase 1 tokenized cache directory for ``dose``."""
    prefix = str(dose)
    matches = sorted(
        str(p)
        for p in StoragePath(tokenized_root).ls()
        if StoragePath(str(p)).name == prefix or StoragePath(str(p)).name.startswith(f"{prefix}_")
    )
    candidates: list[str] = []
    for m in matches:
        if StoragePath(prefix_join(m, "train")).exists():
            candidates.append(m)
        else:
            for sub in sorted(str(p) for p in StoragePath(m).ls()):
                if StoragePath(prefix_join(sub, "train")).exists():
                    candidates.append(sub)
    if len(candidates) != 1:
        raise ValueError(f"Expected 1 Phase 1 n{dose} cache under {tokenized_root}, found {candidates}")
    return candidates[0]


def build_n10000_manifest(
    cache_root: str, catalog_path: str, tokenizer: str = SFT_MIX_TOKENIZER
) -> tuple[dict, CacheCatalog, dict]:
    split_path = prefix_join(cache_root, "train")
    ledger = CacheLedger.load(split_path)
    if not ledger.is_finished:
        raise ValueError(f"Unfinished ledger at {split_path}")
    if "assistant_masks" not in ledger.field_counts:
        raise ValueError(f"Missing assistant_masks in ledger at {split_path}")

    comp_name = "ot-agent-top4"
    manifest = {
        "tokenizer": tokenizer,
        "cache_catalog": catalog_path,
        "auto_build_caches": False,
        "components": {
            comp_name: {
                "type": "cached",
                "cache_dir": split_path,
                "flat_cache": True,
                "format": N10000_CHAT_FORMAT,
                "pack": PACK,
            }
        },
        "train_weights": {comp_name: 1.0},
        "mixture_block_size": MIXTURE_BLOCK_SIZE,
        "stop_strategy": "restart",
        "block_cross_document_attention": True,
    }
    draccus.decode(LmDataConfig, manifest)
    catalog = CacheCatalog(splits={"train": {comp_name: CacheCatalogEntry(cache_dir=split_path, ledger=ledger)}})
    summary = {
        "source_cache": split_path,
        "rows": int(ledger.total_num_rows),
        "input_ids_tokens": int(ledger.field_counts["input_ids"]),
        "assistant_masks_entries": int(ledger.field_counts["assistant_masks"]),
        "mixture_block_size": MIXTURE_BLOCK_SIZE,
        "pack": PACK,
    }
    return manifest, catalog, summary


def verify_n10000_cpu(manifest: dict, catalog: CacheCatalog, *, seq_len: int = SEQ_LEN) -> dict:
    decoded = draccus.decode(LmDataConfig, manifest)
    tokenizer = decoded.the_tokenizer
    pos = Axis("position", seq_len)
    comp_name = "ot-agent-top4"
    comp = decoded.components[comp_name]
    entry = catalog.entry("train", comp_name)
    assert entry is not None
    cache = load_lm_dataset_cache_from_ledger(entry.cache_dir, entry.ledger, comp.format, tokenizer, decoded.enforce_eos)

    ds = dataset_for_component(
        comp, pos, cache, eos_id=tokenizer.eos_token_id, block_cross_document_attention=True, remainder="drop"
    ).as_sync_dataset()
    n_seqs = min(8, len(ds))
    seg_counts, non_pad_shares, loss_shares = [], [], []
    for idx in range(n_seqs):
        ex = ds[idx]
        seg = ex.attn_mask.segment_ids
        seg_arr = np.asarray(seg[0] if isinstance(seg, tuple) else seg)
        lw = np.asarray(ex.loss_weight, dtype=np.float32)
        non_pad = seg_arr >= 0
        seg_counts.append(len(np.unique(seg_arr[non_pad])) if np.any(non_pad) else 0)
        non_pad_shares.append(float(np.mean(non_pad)))
        loss_shares.append(float(np.mean(lw > 0)))

    sync_cache = cache.as_sync_dataset()
    single_ds = ChatDataset(
        cache, pos, max_segments_per_example=1, slice_strategy="left", mask_user_turns=True
    ).as_sync_dataset()
    n_check = min(MASK_CHECK_ROWS, len(sync_cache))
    matched = 0
    for idx in range(n_check):
        stored = np.asarray(sync_cache[idx]["assistant_masks"], dtype=np.int32)
        row_len = min(len(stored), seq_len)
        expected = np.zeros(seq_len, dtype=np.float32)
        if row_len > 1:
            expected[: row_len - 1] = stored[1:row_len].astype(np.float32)
        trained = np.asarray(single_ds[idx].loss_weight, dtype=np.float32)
        if not np.array_equal(trained, expected):
            raise ValueError(f"Stored-mask mismatch on n10000 row {idx}")
        matched += 1

    return {
        "sequences_sampled": n_seqs,
        "mean_docs_per_seq": float(np.mean(seg_counts)),
        "non_padding_share": float(np.mean(non_pad_shares)),
        "loss_share": float(np.mean(loss_shares)),
        "rows_checked": n_check,
        "rows_exact_match": matched,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", default=PHASE1_TOKENIZED_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    configure_logging()
    configure_coreweave_s3()

    cache_root = resolve_phase1_dose(args.phase1_root, 10000)
    catalog_path = prefix_join(args.output_dir, "cache_catalog.json")
    data_path = prefix_join(args.output_dir, "data.json")
    summary_path = prefix_join(args.output_dir, "summary.json")

    manifest, catalog, summary = build_n10000_manifest(cache_root, catalog_path)
    summary["cpu_verification"] = verify_n10000_cpu(manifest, catalog)
    data_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    summary["data_json_sha256"] = hashlib.sha256(data_bytes).hexdigest()

    catalog.write(catalog_path)
    StoragePath(data_path).write_bytes(data_bytes)
    StoragePath(summary_path).write_text(json.dumps(summary, indent=2, sort_keys=True))
    logger.info("Wrote %s, %s, and %s", catalog_path, data_path, summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
