# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Merge all CPU-collected loop corpus shards into a deduplicated, tier-separated corpus on S3.

Reads s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus/shards/*.jsonl.gz
and *_summary.json, deduplicates by (tier, checkpoint, family, sample_id, onset_tok, period_tok),
splits cleanly into:
  - sft2_primary_real.jsonl.gz (PRIMARY SFT2 real runaway loops — training/eval onset set)
  - sft2_primary_benign.jsonl.gz (PRIMARY SFT2 benign legitimate repeats — false-positive shield)
  - auxiliary_real.jsonl.gz (AUXILIARY non-SFT2 real loops — ONLY for SFT2 text-replay onset probing)
  - auxiliary_benign.jsonl.gz (AUXILIARY benign repeats)
  - corpus_summary_v1.json (complete breakdown by tier, checkpoint, family, period bucket, detector agreement,
    hits per million tokens, and logprob availability)
"""

from __future__ import annotations

import gzip
import json
import time
from collections import Counter, defaultdict
from typing import Any

import rigging.filesystem.factory as fs_factory

CORPUS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop_corpus"


def main() -> int:
    t0 = time.monotonic()
    fs, pfx = fs_factory.url_to_fs(CORPUS_PREFIX)
    shard_dir = f"{pfx}/shards"
    files = sorted(fs.ls(shard_dir, detail=False))
    jsonl_files = [f for f in files if f.endswith(".jsonl.gz")]
    sum_files = [f for f in files if f.endswith("_summary.json")]

    print(f"[merge] Found {len(jsonl_files)} jsonl.gz shards and {len(sum_files)} summary files", flush=True)

    # Aggregate scanned trace/token totals from shard summaries
    scanned_totals = Counter()
    scanned_by_shard: dict[str, Any] = {}
    for sf in sum_files:
        with fs.open(sf, "rb") as f:
            sd = json.loads(f.read().decode("utf-8"))
        sname = sd.get("shard_name", sf.split("/")[-1])
        scanned_by_shard[sname] = {
            "tier_filter": sd.get("tier_filter", "rl_runrecords"),
            "totals": sd.get("totals", {}),
            "elapsed_sec": sd.get("elapsed_sec"),
        }
        for k, v in (sd.get("totals") or {}).items():
            if isinstance(v, (int, float)):
                scanned_totals[k] += int(v)

    # Stream & deduplicate records
    seen: set[tuple[Any, ...]] = set()
    buckets: dict[str, list[dict[str, Any]]] = {
        "sft2_primary_real": [],
        "sft2_primary_benign": [],
        "auxiliary_real": [],
        "auxiliary_benign": [],
    }
    dup_count = 0

    by_tier_class = Counter()
    by_ckpt_class = Counter()
    by_fam_class = Counter()
    by_tier_bucket = Counter()
    by_det_class = Counter()
    by_det_combo = Counter()
    by_reason = Counter()
    logprob_counts = Counter()
    native_tok_counts = Counter()

    for jf in jsonl_files:
        with fs.open(jf, "rb") as f:
            raw = gzip.decompress(f.read()).decode("utf-8")
        for line in raw.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tier = r.get("tier", "auxiliary")
            cls = r.get("classification", "benign_legitimate_repeat")
            key = (
                tier,
                r.get("checkpoint"),
                r.get("family"),
                r.get("sample_id"),
                r.get("period_tok"),
                r.get("onset_tok"),
                r.get("response_tokens"),
            )
            if key in seen:
                dup_count += 1
                continue
            seen.add(key)

            bkey = f"{tier}_{'real' if cls == 'real_runaway_loop' else 'benign'}"
            if bkey not in buckets:
                bkey = "auxiliary_real" if cls == "real_runaway_loop" else "auxiliary_benign"
            buckets[bkey].append(r)

            by_tier_class[(tier, cls)] += 1
            by_ckpt_class[(tier, r.get("checkpoint", "unknown"), cls)] += 1
            by_fam_class[(tier, r.get("family", "unknown"), cls)] += 1
            by_reason[(cls, r.get("classification_reason", "unknown"))] += 1
            if cls == "real_runaway_loop":
                by_tier_bucket[(tier, r.get("period_bucket", "unknown"))] += 1
            dets = r.get("detectors") or {}
            combo = []
            for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char"):
                if (dets.get(dname) or {}).get("hit"):
                    by_det_class[(dname, cls)] += 1
                    combo.append(dname.split("_")[0])
            by_det_combo[(cls, "+".join(combo) or "none")] += 1
            if r.get("has_logprobs"):
                logprob_counts[(tier, cls)] += 1
            if r.get("has_native_token_ids"):
                native_tok_counts[(tier, cls)] += 1

    # Write merged split files
    out_uris: dict[str, str] = {}
    for bkey, recs in buckets.items():
        data = gzip.compress("\n".join(json.dumps(r) for r in recs).encode("utf-8"), compresslevel=5)
        out_path = f"{pfx}/{bkey}.jsonl.gz"
        with fs.open(out_path, "wb") as f:
            f.write(data)
        out_uris[bkey] = f"{CORPUS_PREFIX}/{bkey}.jsonl.gz"

    tot_tokens = max(1, scanned_totals.get("n_tokens", 0))
    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_shards_merged": len(jsonl_files),
        "scanned_totals": dict(scanned_totals),
        "dedup_dropped": dup_count,
        "unique_records_total": sum(len(v) for v in buckets.values()),
        "split_counts": {k: len(v) for k, v in buckets.items()},
        "split_uris": out_uris,
        "hits_per_Mtok_unique": {
            dname: {
                "real": round(1e6 * by_det_class[(dname, "real_runaway_loop")] / tot_tokens, 2),
                "benign": round(1e6 * by_det_class[(dname, "benign_legitimate_repeat")] / tot_tokens, 2),
                "total": round(1e6 * (by_det_class[(dname, "real_runaway_loop")] + by_det_class[(dname, "benign_legitimate_repeat")]) / tot_tokens, 2),
            }
            for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char")
        },
        "by_tier_class": {f"{t}|{c}": v for (t, c), v in sorted(by_tier_class.items())},
        "by_checkpoint_class": {f"{t}|{ck}|{c}": v for (t, ck, c), v in sorted(by_ckpt_class.items())},
        "by_family_class_top40": {
            f"{t}|{f}|{c}": v
            for (t, f, c), v in sorted(by_fam_class.items(), key=lambda kv: -kv[1])[:40]
        },
        "real_by_tier_period_bucket": {f"{t}|{b}": v for (t, b), v in sorted(by_tier_bucket.items())},
        "detector_class_counts": {f"{d}|{c}": v for (d, c), v in sorted(by_det_class.items())},
        "detector_agreement_combos": {f"{c}|{cb}": v for (c, cb), v in sorted(by_det_combo.items())},
        "classification_reasons": {f"{c}|{r}": v for (c, r), v in sorted(by_reason.items())},
        "with_native_logprobs": {f"{t}|{c}": v for (t, c), v in sorted(logprob_counts.items())},
        "with_native_token_ids": {f"{t}|{c}": v for (t, c), v in sorted(native_tok_counts.items())},
        "shards": scanned_by_shard,
    }
    payload = json.dumps(summary, indent=2)
    with fs.open(f"{pfx}/corpus_summary_v1.json", "wb") as f:
        f.write(payload.encode("utf-8"))
    print("CORPUS_MERGE_SUMMARY_BEGIN")
    print(payload)
    print("CORPUS_MERGE_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
