# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Merge harvested loop shards into a versioned, deduplicated corpus with manifest on 08a S3.

Writes to s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v{N}/:
  - manifest.json (complete breakdown: checkpoint x family x period_bucket, detector agreement,
    hits per million tokens, benign vs real counts, native token ID / logprob coverage, SHA-256)
  - summary_tables.md (human-readable markdown report)
  - sft2_unmodified_real.jsonl.gz
  - sft2_unmodified_benign.jsonl.gz
  - sft2_unmodified_clean_ctrl.jsonl.gz (stratified family-matched clean non-loop SFT2 controls)
  - sft2_edited_real.jsonl.gz
  - sft2_edited_benign.jsonl.gz
  - auxiliary_real.jsonl.gz
  - auxiliary_benign.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

SHARDS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/shards_v2"
OUT_ROOT = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus"


def _upload_gz_file(fs: Any, remote_path: str, local_path: Path, n_records: int) -> dict[str, Any]:
    h = hashlib.sha256()
    n_bytes = 0
    with open(local_path, "rb") as src, fs.open(remote_path, "wb") as dst:
        while chunk := src.read(4 * 1024 * 1024):
            dst.write(chunk)
            h.update(chunk)
            n_bytes += len(chunk)
    return {
        "n_records": n_records,
        "bytes_gz": n_bytes,
        "sha256_gz": h.hexdigest(),
    }


def _write_gz_jsonl(fs: Any, path: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    raw = gzip.compress("\n".join(json.dumps(r) for r in recs).encode("utf-8"), compresslevel=5)
    with fs.open(path, "wb") as f:
        f.write(raw)
    return {
        "n_records": len(recs),
        "bytes_gz": len(raw),
        "sha256_gz": hashlib.sha256(raw).hexdigest(),
    }


def _render_markdown_tables(manifest: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Mochi Loop Corpus `{manifest['version']}`",
        "",
        f"- **Root URI:** `{manifest['out_uri']}`",
        f"- **Shards merged:** `{manifest['n_shards_merged']}`",
        f"- **Scanned turns / tokens:** `{manifest['scanned_totals'].get('n_turns', 0):,}` turns, "
        f"`{manifest['scanned_totals'].get('n_tokens', 0):,}` tokens",
        f"- **Unique loop instances:** `{manifest['unique_records_total']:,}` "
        f"(dedup dropped `{manifest['dedup_dropped']:,}`)",
        "",
        "## Split Counts",
        "",
        "| Split | Records | Size (MB gz) |",
        "|---|---:|---:|",
    ]
    for split, meta in manifest["splits"].items():
        lines.append(f"| `{split}` | {meta['n_records']:,} | {meta['bytes_gz'] / 1e6:.2f} |")

    lines += [
        "",
        "## Detector Hits per Million Tokens & Agreement",
        "",
        "| Detector | Real | Benign | Total | Hits / Mtok (Real / Total) |",
        "|---|---:|---:|---:|---:|",
    ]
    for dname, dinfo in manifest["hits_per_Mtok_unique"].items():
        r_cnt = manifest["detector_class_counts"].get(f"{dname}|real_runaway_loop", 0)
        b_cnt = manifest["detector_class_counts"].get(f"{dname}|benign_legitimate_repeat", 0)
        lines.append(
            f"| `{dname}` | {r_cnt:,} | {b_cnt:,} | {r_cnt + b_cnt:,} | {dinfo['real']:.2f} / {dinfo['total']:.2f} |"
        )

    lines += [
        "",
        "## Real Runaway Loops by Tier x Checkpoint x Period Bucket",
        "",
        "| Tier | Checkpoint | <=64 | 65-2048 | >2048 | char_only | Total Real | Benign |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in sorted(manifest["by_checkpoint_bucket"].items()):
        tier, ckpt = key.split("|", 1)
        lines.append(
            f"| `{tier}` | `{ckpt}` | {row.get('le_64', 0):,} | {row.get('65_2048', 0):,} | "
            f"{row.get('gt_2048', 0):,} | {row.get('char_only', 0):,} | "
            f"{row.get('total_real', 0):,} | {row.get('total_benign', 0):,} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-prefix", default=SHARDS_PREFIX)
    parser.add_argument("--out-root", default=OUT_ROOT)
    parser.add_argument("--version", required=True, help="e.g. v1 or v2")
    parser.add_argument(
        "--shard-prefixes",
        default="",
        help="Comma-separated shard name prefixes to include (empty = all shards in shards-prefix)",
    )
    parser.add_argument("--max-controls", type=int, default=600)
    args = parser.parse_args()

    t0 = time.monotonic()
    sfs, spfx = fs_factory.url_to_fs(args.shards_prefix.rstrip("/"))
    all_files = sorted(sfs.ls(spfx, detail=False))
    prefixes = [p.strip() for p in args.shard_prefixes.split(",") if p.strip()]

    def _matches(path: str) -> bool:
        fname = path.rsplit("/", 1)[-1]
        if not prefixes:
            return True
        return any(fname.startswith(p) for p in prefixes)

    jsonl_files = [f for f in all_files if f.endswith(".jsonl.gz") and not f.endswith("_controls.jsonl.gz") and _matches(f)]
    ctrl_files = [f for f in all_files if f.endswith("_controls.jsonl.gz") and _matches(f)]
    sum_files = [f for f in all_files if f.endswith("_summary.json") and _matches(f)]

    print(
        f"[merge:{args.version}] shards={len(jsonl_files)} ctrl_shards={len(ctrl_files)} summaries={len(sum_files)}",
        flush=True,
    )

    scanned_totals = Counter()
    scanned_by_shard: dict[str, Any] = {}
    for sf in sum_files:
        with sfs.open(sf, "rb") as f:
            sd = json.loads(f.read().decode("utf-8"))
        sname = sd.get("shard_name", sf.rsplit("/", 1)[-1])
        scanned_by_shard[sname] = {
            "region_filter": sd.get("region_filter"),
            "tier_filter": sd.get("tier_filter"),
            "totals": sd.get("totals", {}),
            "elapsed_sec": sd.get("elapsed_sec"),
        }
        for k, v in (sd.get("totals") or {}).items():
            if isinstance(v, (int, float)):
                scanned_totals[k] += int(v)

    split_names = (
        "sft2_unmodified_real",
        "sft2_unmodified_benign",
        "sft2_edited_real",
        "sft2_edited_benign",
        "auxiliary_real",
        "auxiliary_benign",
    )
    tmp_dir = Path(f"/tmp/merge_{args.version}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {k: tmp_dir / f"{k}.jsonl.gz" for k in split_names}
    split_counts: Counter[str] = Counter()
    seen: set[tuple[Any, ...]] = set()
    dup_count = 0

    by_tier_class = Counter()
    by_ckpt_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    by_ckpt_fam_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    by_tier_bucket = Counter()
    by_det_class = Counter()
    by_det_combo = Counter()
    by_reason = Counter()
    logprob_counts = Counter()
    native_tok_counts = Counter()
    pre_onset_ge_256 = Counter()

    writers = {k: gzip.open(p, "wt", encoding="utf-8", compresslevel=5) for k, p in split_paths.items()}
    try:
        for jf in jsonl_files:
            with sfs.open(jf, "rb") as raw_f, gzip.GzipFile(fileobj=raw_f, mode="rb") as gzf:
                for raw_line in gzf:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    tier = r.get("checkpoint_tier", "auxiliary")
                    cls = r.get("classification", "benign_legitimate_repeat")
                    ckpt = r.get("checkpoint", "unknown")
                    fam = r.get("family", "unknown")
                    pb = r.get("period_bucket", "char_only")

                    dedup_key = (
                        tier,
                        ckpt,
                        fam,
                        r.get("prompt_id"),
                        r.get("turn_idx", 0),
                        r.get("onset_tok"),
                        r.get("period_tok"),
                        r.get("n_resp_tokens"),
                    )
                    if dedup_key in seen:
                        dup_count += 1
                        continue
                    seen.add(dedup_key)

                    bkey = f"{tier}_{'real' if cls == 'real_runaway_loop' else 'benign'}"
                    if bkey not in writers:
                        bkey = "auxiliary_real" if cls == "real_runaway_loop" else "auxiliary_benign"
                    writers[bkey].write(line + "\n")
                    split_counts[bkey] += 1

                    by_tier_class[(tier, cls)] += 1
                    by_reason[(cls, r.get("classification_reason", "unknown"))] += 1
                    ck_key = f"{tier}|{ckpt}"
                    cf_key = f"{tier}|{ckpt}|{fam}"
                    if cls == "real_runaway_loop":
                        by_tier_bucket[(tier, pb)] += 1
                        by_ckpt_bucket[ck_key][pb] += 1
                        by_ckpt_bucket[ck_key]["total_real"] += 1
                        by_ckpt_fam_bucket[cf_key][pb] += 1
                        by_ckpt_fam_bucket[cf_key]["total_real"] += 1
                    else:
                        by_ckpt_bucket[ck_key]["total_benign"] += 1
                        by_ckpt_fam_bucket[cf_key]["total_benign"] += 1

                    dets = r.get("detectors") or {}
                    combo = []
                    for dname in ("skyrl_suffix_8", "exact_198", "jais_4copy_char"):
                        if (dets.get(dname) or {}).get("hit"):
                            by_det_class[(dname, cls)] += 1
                            combo.append(dname.split("_")[0])
                    if (dets.get("skyrl_suffix_4") or {}).get("hit"):
                        by_det_class[("skyrl_suffix_4", cls)] += 1
                    by_det_combo[(cls, "+".join(combo) or "skyrl4_only")] += 1

                    if r.get("has_logprobs"):
                        logprob_counts[(tier, cls)] += 1
                    if r.get("has_native_token_ids"):
                        native_tok_counts[(tier, cls)] += 1
                    if (r.get("pre_onset_n_tokens") or 0) >= 256:
                        pre_onset_ge_256[(tier, cls)] += 1
    finally:
        for w in writers.values():
            w.close()

    # Merge & stratify clean non-loop SFT2 controls across families
    ctrl_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ctrl: set[tuple[Any, ...]] = set()
    for cf in ctrl_files:
        with sfs.open(cf, "rb") as raw_f, gzip.GzipFile(fileobj=raw_f, mode="rb") as gzf:
            for raw_line in gzf:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                c = json.loads(line)
                ckey = (c.get("checkpoint"), c.get("family"), c.get("prompt_id"))
                if ckey in seen_ctrl:
                    continue
                seen_ctrl.add(ckey)
                ctrl_by_fam[c.get("family", "unknown")].append(c)

    rng = random.Random(203)
    stratified_ctrls: list[dict[str, Any]] = []
    if ctrl_by_fam:
        per_fam = max(10, args.max_controls // max(1, len(ctrl_by_fam)))
        for fam in sorted(ctrl_by_fam):
            pool = ctrl_by_fam[fam]
            rng.shuffle(pool)
            stratified_ctrls.extend(pool[:per_fam])
        stratified_ctrls = stratified_ctrls[: args.max_controls]

    out_uri = f"{args.out_root.rstrip('/')}/{args.version}"
    ofs, opfx = fs_factory.url_to_fs(out_uri)

    splits_meta: dict[str, Any] = {}
    for bkey in split_names:
        info = _upload_gz_file(ofs, f"{opfx}/{bkey}.jsonl.gz", split_paths[bkey], split_counts[bkey])
        splits_meta[bkey] = {**info, "uri": f"{out_uri}/{bkey}.jsonl.gz"}

    ctrl_info = _write_gz_jsonl(ofs, f"{opfx}/sft2_unmodified_clean_ctrl.jsonl.gz", stratified_ctrls)
    splits_meta["sft2_unmodified_clean_ctrl"] = {
        **ctrl_info,
        "uri": f"{out_uri}/sft2_unmodified_clean_ctrl.jsonl.gz",
        "by_family": dict(Counter(c["family"] for c in stratified_ctrls)),
    }

    tot_tokens = max(1, scanned_totals.get("n_tokens", 0))
    manifest = {
        "schema_version": 2,
        "version": args.version,
        "out_uri": out_uri,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_shards_merged": len(jsonl_files),
        "scanned_totals": dict(scanned_totals),
        "dedup_dropped": dup_count,
        "unique_records_total": sum(split_counts.values()),
        "splits": splits_meta,
        "hits_per_Mtok_unique": {
            dname: {
                "real": round(1e6 * by_det_class[(dname, "real_runaway_loop")] / tot_tokens, 2),
                "benign": round(1e6 * by_det_class[(dname, "benign_legitimate_repeat")] / tot_tokens, 2),
                "total": round(
                    1e6
                    * (by_det_class[(dname, "real_runaway_loop")] + by_det_class[(dname, "benign_legitimate_repeat")])
                    / tot_tokens,
                    2,
                ),
            }
            for dname in ("skyrl_suffix_8", "skyrl_suffix_4", "exact_198", "jais_4copy_char")
        },
        "by_tier_class": {f"{t}|{c}": v for (t, c), v in sorted(by_tier_class.items())},
        "real_by_tier_period_bucket": {f"{t}|{b}": v for (t, b), v in sorted(by_tier_bucket.items())},
        "by_checkpoint_bucket": {k: dict(v) for k, v in sorted(by_ckpt_bucket.items())},
        "by_checkpoint_family_bucket": {k: dict(v) for k, v in sorted(by_ckpt_fam_bucket.items())},
        "detector_class_counts": {f"{d}|{c}": v for (d, c), v in sorted(by_det_class.items())},
        "detector_agreement_combos": {f"{c}|{cb}": v for (c, cb), v in sorted(by_det_combo.items())},
        "classification_reasons": {f"{c}|{r}": v for (c, r), v in sorted(by_reason.items())},
        "with_native_logprobs": {f"{t}|{c}": v for (t, c), v in sorted(logprob_counts.items())},
        "with_native_token_ids": {f"{t}|{c}": v for (t, c), v in sorted(native_tok_counts.items())},
        "with_pre_onset_ge_256_tokens": {f"{t}|{c}": v for (t, c), v in sorted(pre_onset_ge_256.items())},
        "shards": scanned_by_shard,
    }

    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/manifest.json", "wb") as f:
        f.write(manifest_bytes)

    md = _render_markdown_tables(manifest)
    with ofs.open(f"{opfx}/summary_tables.md", "wb") as f:
        f.write(md.encode("utf-8"))

    print("CORPUS_MANIFEST_SUMMARY_BEGIN")
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("by_checkpoint_family_bucket", "shards")},
            indent=2,
        )
    )
    print("CORPUS_MANIFEST_SUMMARY_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
