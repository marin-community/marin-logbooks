# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the unified 4-slice Packed Snowball LmDataConfig manifest and verify all token/pass counts."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import draccus
from levanter.data.text.datasets import LmDataConfig
from levanter.store.cache import CacheCatalog, CacheCatalogEntry, CacheLedger
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.post_training.sft_mixes import SERIALIZED_CHAT_FORMAT, SFT_MIX_TOKENIZER

logger = logging.getLogger(__name__)

PHASE3_DECONTAM_MANIFEST = (
    "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/phase3-decontaminated-manifest.json"
)
DECONTAM_1005_MANIFEST = "s3://marin-us-east-02a/marin/grug_sft/stores/1005-decontaminated-2026.12.08.json"
V10_REPLAY_MANIFEST = "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1/data.json"
DEFAULT_OUTPUT_DIR = "s3://marin-rno2a/marin/experiments/sftscale134/packed-snowball-v1/manifest"

TOTAL_UPDATES = 655
BATCH_SIZE = 256
SEQ_LEN = 262_144
TOTAL_POSITIONS = TOTAL_UPDATES * BATCH_SIZE * SEQ_LEN  # 43,956,305,920 (~44.0B)
PACK = 256
PACK_LOOKAHEAD = 128

SMALL_SOURCES_SHARE = 0.80
SFT_1005_SHARE = 0.10
REPLAY_SHARE = 0.10
LEDGER_WORKERS = 32


def _ledger_counts(ledger: CacheLedger) -> tuple[int, int]:
    return int(ledger.total_num_rows), int(ledger.field_counts.get("input_ids", 0))


def _load_ledgers_parallel(paths: dict[str, str]) -> dict[str, CacheLedger]:
    ledgers: dict[str, CacheLedger] = {}
    with ThreadPoolExecutor(max_workers=min(LEDGER_WORKERS, max(1, len(paths)))) as pool:
        futures = {pool.submit(CacheLedger.load, path): key for key, path in paths.items()}
        for fut in as_completed(futures):
            key = futures[fut]
            ledger = fut.result()
            if not ledger.is_finished:
                raise ValueError(f"Unfinished cache ledger for {key} at {paths[key]}")
            ledgers[key] = ledger
    return ledgers


def _extract_replay_weights(v10_data: dict, replay_keys: list[str]) -> dict[str, float]:
    tw = v10_data["train_weights"]
    if isinstance(tw, dict):
        raw = {k: float(tw.get(k, 0.0)) for k in replay_keys}
    elif isinstance(tw, list) and tw:
        # Mean relative weight across schedule stages.
        acc = dict.fromkeys(replay_keys, 0.0)
        for _, stage_w in tw:
            stage_sum = sum(float(stage_w.get(k, 0.0)) for k in replay_keys)
            if stage_sum > 0:
                for k in replay_keys:
                    acc[k] += float(stage_w.get(k, 0.0)) / stage_sum
        raw = {k: v / len(tw) for k, v in acc.items()}
    else:
        raise ValueError(f"Unexpected train_weights format in V10 manifest: {type(tw)}")
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("Non-positive total replay weight in V10 manifest")
    return {k: v / total for k, v in raw.items()}


def build_manifest(
    phase3_manifest_path: str,
    decontam_1005_path: str,
    v10_replay_path: str,
    catalog_output_path: str,
    tokenizer: str = SFT_MIX_TOKENIZER,
) -> tuple[dict, CacheCatalog, dict]:
    """Assemble the 4-slice Packed Snowball LmDataConfig manifest, unified CacheCatalog, and summary."""
    p3_raw = json.loads(StoragePath(phase3_manifest_path).read_text())
    s1005_raw = json.loads(StoragePath(decontam_1005_path).read_text())
    v10_raw = json.loads(StoragePath(v10_replay_path).read_text())

    # 1 & 2: Phase 3 pooled nmax (decontaminated) and Phase 1 OT-Agent n31623
    p3_cache = prefix_join(p3_raw["stores"]["phase3-pooled-nmax"]["cache_path"], "train")
    p1_cache = prefix_join(p3_raw["stores"]["phase1-n31623"]["cache_path"], "train")

    # 3: Decontaminated 10/05 SFT stores (216 stores, no replay, 10% total share)
    s1005_stores = s1005_raw["stores"]
    s1005_total_packed = sum(int(rec["packed_sequences"]) for rec in s1005_stores.values())
    if s1005_total_packed <= 0:
        raise ValueError("10/05 manifest has zero packed_sequences")

    sft_paths: dict[str, str] = {
        "sft/packed/phase3-pooled-nmax": p3_cache,
        "sft/packed/phase1-n31623": p1_cache,
    }
    for name, rec in sorted(s1005_stores.items()):
        sft_paths[f"sft/1005/{name}"] = prefix_join(rec["cache_path"], "train")

    logger.info("Loading %d SFT cache ledgers in parallel...", len(sft_paths))
    sft_ledgers = _load_ledgers_parallel(sft_paths)

    p3_rows, p3_tokens = _ledger_counts(sft_ledgers["sft/packed/phase3-pooled-nmax"])
    p1_rows, p1_tokens = _ledger_counts(sft_ledgers["sft/packed/phase1-n31623"])
    small_total_tokens = p3_tokens + p1_tokens
    w_p3 = SMALL_SOURCES_SHARE * (p3_tokens / small_total_tokens)
    w_p1 = SMALL_SOURCES_SHARE * (p1_tokens / small_total_tokens)

    components: dict[str, dict] = {}
    weights: dict[str, float] = {}
    catalog_entries: dict[str, CacheCatalogEntry] = {}

    for comp_name, weight in (
        ("sft/packed/phase3-pooled-nmax", w_p3),
        ("sft/packed/phase1-n31623", w_p1),
    ):
        split_path = sft_paths[comp_name]
        components[comp_name] = {
            "type": "cached",
            "cache_dir": split_path,
            "flat_cache": True,
            "format": SERIALIZED_CHAT_FORMAT,
            "pack": PACK,
            "pack_lookahead_window": PACK_LOOKAHEAD,
        }
        weights[comp_name] = weight
        catalog_entries[comp_name] = CacheCatalogEntry(cache_dir=split_path, ledger=sft_ledgers[comp_name])

    s1005_rows = 0
    s1005_tokens = 0
    for name, rec in sorted(s1005_stores.items()):
        comp_name = f"sft/1005/{name}"
        split_path = sft_paths[comp_name]
        ledger = sft_ledgers[comp_name]
        rows, tokens = _ledger_counts(ledger)
        s1005_rows += rows
        s1005_tokens += tokens
        components[comp_name] = {
            "type": "cached",
            "cache_dir": split_path,
            "flat_cache": True,
            "format": SERIALIZED_CHAT_FORMAT,
            "pack": PACK,
            "pack_lookahead_window": PACK_LOOKAHEAD,
        }
        weights[comp_name] = SFT_1005_SHARE * (int(rec["packed_sequences"]) / s1005_total_packed)
        catalog_entries[comp_name] = CacheCatalogEntry(cache_dir=split_path, ledger=ledger)

    # 4: V10.1/V10.2 pretraining replay (384 components, V10.x relative weights, 10% total share)
    v10_catalog_path = v10_raw.get("cache_catalog")
    if not v10_catalog_path:
        raise ValueError(f"Expected cache_catalog in V10 manifest {v10_replay_path}")
    logger.info("Loading V10 replay cache catalog from %s", v10_catalog_path)
    v10_catalog = CacheCatalog.load(v10_catalog_path)

    replay_keys = sorted(k for k in v10_raw["components"] if not k.startswith("sft/"))
    replay_rel_weights = _extract_replay_weights(v10_raw, replay_keys)
    replay_rows = 0
    replay_tokens = 0
    for key in replay_keys:
        comp = v10_raw["components"][key]
        entry = v10_catalog.entry("train", key)
        if entry is None:
            raise KeyError(f"V10 cache catalog {v10_catalog_path} missing train/{key}")
        rows, tokens = _ledger_counts(entry.ledger)
        replay_rows += rows
        replay_tokens += tokens
        components[key] = {
            "type": "cached",
            "cache_dir": entry.cache_dir,
            "flat_cache": True,
            "format": comp["format"],
            "pack": PACK,
            "pack_lookahead_window": PACK_LOOKAHEAD,
        }
        weights[key] = REPLAY_SHARE * replay_rel_weights[key]
        catalog_entries[key] = entry

    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 1e-6:
        raise ValueError(f"Manifest weights sum to {total_weight}, expected 1.0")

    manifest = {
        "tokenizer": tokenizer,
        "cache_catalog": catalog_output_path,
        "auto_build_caches": False,
        "components": components,
        "train_weights": weights,
        "stop_strategy": "restart",
        "block_cross_document_attention": True,
    }
    # Validate schema against Levanter's LmDataConfig before writing.
    decoded = draccus.decode(LmDataConfig, manifest)
    if len(decoded.components) != len(components):
        raise ValueError(f"Decoded component count mismatch: {len(decoded.components)} != {len(components)}")

    catalog = CacheCatalog(splits={"train": catalog_entries})
    summary = {
        "total_updates": TOTAL_UPDATES,
        "batch_size": BATCH_SIZE,
        "seq_len": SEQ_LEN,
        "total_positions": TOTAL_POSITIONS,
        "component_count": len(components),
        "cache_catalog": catalog_output_path,
        "slices": {
            "phase3_pooled_nmax": {
                "components": 1,
                "rows": p3_rows,
                "unique_tokens": p3_tokens,
                "weight": w_p3,
                "scheduled_positions": TOTAL_POSITIONS * w_p3,
                "passes": (TOTAL_POSITIONS * w_p3) / p3_tokens,
            },
            "phase1_ot_agent_n31623": {
                "components": 1,
                "rows": p1_rows,
                "unique_tokens": p1_tokens,
                "weight": w_p1,
                "scheduled_positions": TOTAL_POSITIONS * w_p1,
                "passes": (TOTAL_POSITIONS * w_p1) / p1_tokens,
            },
            "decontaminated_1005_sft": {
                "components": len(s1005_stores),
                "rows": s1005_rows,
                "unique_tokens": s1005_tokens,
                "weight": SFT_1005_SHARE,
                "scheduled_positions": TOTAL_POSITIONS * SFT_1005_SHARE,
                "passes": (TOTAL_POSITIONS * SFT_1005_SHARE) / s1005_tokens,
            },
            "v10_2_pretraining_replay": {
                "components": len(replay_keys),
                "rows": replay_rows,
                "unique_tokens": replay_tokens,
                "weight": REPLAY_SHARE,
                "scheduled_positions": TOTAL_POSITIONS * REPLAY_SHARE,
                "passes": (TOTAL_POSITIONS * REPLAY_SHARE) / replay_tokens,
            },
        },
        "sources": {
            "phase3_manifest": phase3_manifest_path,
            "decontam_1005_manifest": decontam_1005_path,
            "v10_replay_manifest": v10_replay_path,
            "v10_replay_cache_catalog": v10_catalog_path,
        },
    }
    return manifest, catalog, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3-manifest", default=PHASE3_DECONTAM_MANIFEST)
    parser.add_argument("--decontam-1005", default=DECONTAM_1005_MANIFEST)
    parser.add_argument("--v10-replay", default=V10_REPLAY_MANIFEST)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    configure_logging()
    configure_coreweave_s3()

    catalog_path = prefix_join(args.output_dir, "cache_catalog.json")
    manifest, catalog, summary = build_manifest(args.phase3_manifest, args.decontam_1005, args.v10_replay, catalog_path)
    data_path = prefix_join(args.output_dir, "data.json")
    summary_path = prefix_join(args.output_dir, "summary.json")
    catalog.write(catalog_path)
    StoragePath(data_path).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    StoragePath(summary_path).write_text(json.dumps(summary, indent=2, sort_keys=True))
    logger.info("Wrote %s, %s, and %s", catalog_path, data_path, summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
