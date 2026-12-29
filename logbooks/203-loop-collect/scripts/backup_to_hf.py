# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Back up a versioned Mochi loop corpus (v1/v2/...) from 08a S3 to a private HF dataset.

Runs strictly inside an in-region cw-us-east-08a Iris CPU job using OpenBao secret ref
`secret/tasks/users/me/hf-write` (key `HF_RESTRICTED_WRITE_TOKEN`). Never prints tokens.
Uploads all files under s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/{version}/
plus a generated dataset card README.md, tags the commit as `{version}`, and verifies:
  1. Repo is private (`repo_info.private is True`);
  2. File count and total bytes on HF match S3 exactly;
  3. Downloaded HF `manifest.json` SHA-256 matches S3 `manifest.json` byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from huggingface_hub import HfApi, hf_hub_download
from rigging.secrets import get_secret, require_secret

S3_CORPUS_ROOT = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus"
DEFAULT_REPO_ID = "open-athena/mochi-loop-corpus-v1"
ISSUE_URL = "https://github.com/marin-community/marin-logbooks/issues/203"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _filer_url(s3_uri: str) -> str:
    return f"https://filer.marina.oa.dev/#{urllib.parse.quote(s3_uri, safe='')}"


def _build_dataset_card(
    *,
    repo_id: str,
    version: str,
    s3_prefix: str,
    manifest: dict[str, Any],
    summary_md: str,
) -> str:
    scanned = manifest.get("scanned_totals") or {}
    splits = manifest.get("splits") or {}
    det_hits = manifest.get("hits_per_Mtok_unique") or {}
    det_counts = manifest.get("detector_class_counts") or {}
    det_combos = manifest.get("detector_agreement_combos") or {}
    shards = manifest.get("shards") or {}

    shard_lines = []
    for sname, sinfo in sorted(shards.items()):
        t = sinfo.get("totals") or {}
        shard_lines.append(
            f"- `{sname}` (region={sinfo.get('region_filter')}, tier={sinfo.get('tier_filter')}): "
            f"{t.get('n_turns', 0):,} turns, {t.get('n_tokens', 0):,} tokens, "
            f"{t.get('n_real', 0):,} real / {t.get('n_benign', 0):,} benign"
        )

    split_rows = []
    for sname, sinfo in splits.items():
        split_rows.append(
            f"| `{sname}.jsonl.gz` | {sinfo.get('n_records', 0):,} | "
            f"{sinfo.get('bytes_gz', 0) / 1e6:.2f} MB | `{str(sinfo.get('sha256_gz', ''))[:12]}` |"
        )

    det_rows = []
    for dname, dinfo in det_hits.items():
        r_cnt = det_counts.get(f"{dname}|real_runaway_loop", 0)
        b_cnt = det_counts.get(f"{dname}|benign_legitimate_repeat", 0)
        det_rows.append(
            f"| `{dname}` | {r_cnt:,} | {b_cnt:,} | {r_cnt + b_cnt:,} | "
            f"{dinfo.get('real', 0):.2f} / {dinfo.get('total', 0):.2f} |"
        )

    combo_rows = []
    for k, v in sorted(det_combos.items()):
        cls, combo = k.split("|", 1)
        combo_rows.append(f"| `{cls}` | `{combo}` | {v:,} |")

    bucket_rows = []
    for k, row in sorted((manifest.get("by_checkpoint_bucket") or {}).items()):
        tier, ckpt = k.split("|", 1)
        bucket_rows.append(
            f"| `{tier}` | `{ckpt}` | {row.get('le_64', 0):,} | {row.get('65_2048', 0):,} | "
            f"{row.get('gt_2048', 0):,} | {row.get('char_only', 0):,} | "
            f"{row.get('total_real', 0):,} | {row.get('total_benign', 0):,} |"
        )

    card = f"""---
language:
  - en
license: apache-2.0
pretty_name: Mochi Loop Corpus ({version})
tags:
  - marin
  - mochi
  - loop-detection
  - mechanistic-interpretability
---

# Mochi Loop Corpus (`{version}`)

Private backup of the Marin Mochi loop-instance corpus collected from **existing** evaluation and RL rollout traces (zero new generation) for [`marin-community/marin-logbooks#203`]({ISSUE_URL}).

- **Dataset repo:** `https://huggingface.co/datasets/{repo_id}` (private, revision tag `{version}`)
- **Canonical S3 root:** `{s3_prefix}` ([Filer]({_filer_url(s3_prefix)}))
- **Manifest:** `{s3_prefix}/manifest.json` ([Filer]({_filer_url(f"{s3_prefix}/manifest.json")}))
- **Tracking issue:** {ISSUE_URL}
- **Created (UTC):** `{manifest.get("created_utc", "unknown")}`
- **Consumers:** F2 pre-onset probe training (`mochi-loop-v2`) and F1 sparse autoencoder feature training (`loop-sae`) on Mochi **SFT2 `step-404731`** activations. Non-SFT2 (`auxiliary`) records are intended solely for text replay through SFT2.

## Summary Statistics

- **Scanned turns:** `{scanned.get("n_turns", 0):,}` (`{scanned.get("n_tokens", 0):,}` tokens, `{scanned.get("n_errors", 0)}` read errors)
- **Unique loop instances:** `{manifest.get("unique_records_total", 0):,}` (dedup dropped `{manifest.get("dedup_dropped", 0):,}`)
- **Native onset logprobs:** `{sum((manifest.get("with_native_logprobs") or {}).values()):,}` records
- **Pre-onset window `>= 256` tokens:** `{sum((manifest.get("with_pre_onset_ge_256_tokens") or {}).values()):,}` records

### Split Files

| File | Records | Size (gz) | SHA-256 (prefix) |
|---|---:|---:|---|
{chr(10).join(split_rows)}

## Detector Definitions

Every assistant turn is scanned side-by-side with three deterministic detectors plus the `#115` lexical strict-loop signal:

1. **SkyRL suffix detector (`skyrl_suffix_8`, `skyrl_suffix_4`)**: exact port of `vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/loop_detection.py::detect_tail_loop` (`max_period_tokens=512`, `tail_tokens=4096`, evaluated at both `minimum_occurrences=8` strict tail and `minimum_occurrences=4` SkyRL default).
2. **`#198` exact-period detector (`exact_198`)**: `loop_onset.py::detect_strict_loop`, scanning anywhere in `response_ids` for exact verbatim periodic runs across primitive token periods `1..8,192` (`min_repeats=3.0`, `min_run_tokens=64`), covering short (`<=64`), medium (`65..2,048`), and global-attention long (`>2,048`) periods.
3. **Jais-3 4-copy character detector (`jais_4copy_char`)**: exact 4 consecutive copies of any primitive character period `P` in `1..1,024` chars anywhere in the response text (requiring `>=32` repeated characters for `P <= 10` to exclude trivial whitespace/punctuation runs).

### Benign vs. Real Runaway Classification

Calibrated on the 56 finished ARC-AGI-2 grids from `#203` Phase 1C (`42` short `P<=64` + `14` medium `P=67..90`, up to 16 repeated rows on clean stops). Any hit with `is_length_stop`, `P > 2,048`, `#115` lexical strict trigger, non-grid 8-copy tail, non-grid tail exact repeat, or sustained `>=5x` non-grid exact repeat is labeled `real_runaway_loop`; finished grids, markdown/table dividers, and low-copy clean stops are labeled `benign_legitimate_repeat`.

### Detector Hits per Million Tokens

| Detector | Real | Benign | Total | Hits / Mtok (Real / Total) |
|---|---:|---:|---:|---:|
{chr(10).join(det_rows)}

### Detector Agreement Matrix

| Classification | Detectors Firing | Count |
|---|---|---:|
{chr(10).join(combo_rows)}

## Counts by Tier x Checkpoint x Period Bucket

| Tier | Checkpoint | <=64 | 65-2048 | >2048 | char_only | Total Real | Benign |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(bucket_rows)}

## Harvested Source Shards

{chr(10).join(shard_lines)}

## Record Schema

Each line of the `.jsonl.gz` loop splits contains:
- **Provenance:** `record_id`, `source`, `uri`, `checkpoint`, `checkpoint_tier` (`sft2_unmodified` | `sft2_edited` | `auxiliary`), `policy_step`, `family`, `prompt_id`, `task_id`, `turn_idx`
- **Stop & lengths:** `stop_reason`, `is_length_stop`, `n_prompt_tokens`, `n_resp_tokens`
- **Loop coordinates:** `proto_start_tok`, `onset_tok`, `period_tok`, `period_bucket` (`le_64` | `65_2048` | `gt_2048` | `char_only`), `copies`, `reaches_end`
- **Detectors & classification:** `detectors` (`skyrl_suffix_8`, `skyrl_suffix_4`, `exact_198`, `jais_4copy_char`), `cheap_115_strict`, `classification`, `classification_reason`
- **Spans & replay tokens:** `pre_onset_n_tokens`, `pre_onset_token_ids` (`>=256` tokens), `pre_onset_window`, `loop_span`, `replay_prompt_len`, `replay_onset_resp_offset`, `replay_token_ids` (bounded `<=24,576`, centered to preserve onset, populated for both real and benign)
- **Archive availability flags:** `has_native_token_ids`, `has_reconstructed_token_ids`, `has_logprobs`, `onset_logprobs_offset`, `onset_logprobs`
"""
    return card.strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True, help="Corpus version, e.g. v1 or v2")
    parser.add_argument("--s3-root", default=S3_CORPUS_ROOT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = parser.parse_args()

    t0 = time.monotonic()
    # Read write token from OpenBao secret/tasks/users/me/hf-write; NEVER log or print token material.
    token = get_secret("HF_RESTRICTED_WRITE_TOKEN") or require_secret("HF_TOKEN")
    api = HfApi(token=token)

    s3_prefix = f"{args.s3_root.rstrip('/')}/{args.version}"
    fs, s3_path = fs_factory.url_to_fs(s3_prefix)

    stage_dir = Path(f"/tmp/hf_stage_{args.version}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    remote_entries = sorted(fs.ls(s3_path, detail=True), key=lambda e: e["name"])
    s3_files: dict[str, dict[str, Any]] = {}
    for entry in remote_entries:
        if entry.get("type") == "directory":
            continue
        rpath = entry["name"]
        fname = rpath.rsplit("/", 1)[-1]
        local_path = stage_dir / fname
        with fs.open(rpath, "rb") as src, open(local_path, "wb") as dst:
            while chunk := src.read(4 * 1024 * 1024):
                dst.write(chunk)
        sz = local_path.stat().st_size
        s3_files[fname] = {"size": sz, "sha256": _sha256_file(local_path)}
        print(f"[hf-backup] Staged {fname}: {sz:,} bytes", flush=True)

    assert "manifest.json" in s3_files, f"manifest.json missing under {s3_prefix}"
    assert "summary_tables.md" in s3_files, f"summary_tables.md missing under {s3_prefix}"

    manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
    summary_md = (stage_dir / "summary_tables.md").read_text(encoding="utf-8")
    readme_text = _build_dataset_card(
        repo_id=args.repo_id,
        version=args.version,
        s3_prefix=s3_prefix,
        manifest=manifest,
        summary_md=summary_md,
    )
    (stage_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # Ensure private dataset repo exists.
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=True, exist_ok=True)

    # Upload all files as a single atomic commit; replace old corpus files cleanly when updating v1 -> v2.
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=f"Upload Mochi loop corpus {args.version} from {s3_prefix} (#203)",
        delete_patterns=["*.jsonl.gz", "manifest.json", "summary_tables.md"],
    )
    commit_oid = commit_info.oid
    print(f"[hf-backup] Uploaded commit {commit_oid} to {args.repo_id}", flush=True)

    # Tag the revision with the version (v1, v2, ...).
    api.create_tag(
        repo_id=args.repo_id,
        tag=args.version,
        revision=commit_oid,
        repo_type="dataset",
        exist_ok=True,
    )
    print(f"[hf-backup] Tagged {commit_oid} as '{args.version}'", flush=True)

    # Verification: (a) private=True, (b) exact file count & total bytes vs S3, (c) manifest.json SHA-256 match.
    repo_info = api.repo_info(repo_id=args.repo_id, repo_type="dataset", revision=commit_oid)
    assert repo_info.private is True, f"SECURITY VIOLATION: repo {args.repo_id} is NOT private!"

    hf_tree = list(api.list_repo_tree(repo_id=args.repo_id, repo_type="dataset", revision=commit_oid))
    hf_corpus_files: dict[str, int] = {}
    for item in hf_tree:
        p = getattr(item, "path", "")
        sz = getattr(item, "size", None)
        if sz is None or p in (".gitattributes", "README.md"):
            continue
        hf_corpus_files[p] = int(sz)

    s3_file_count = len(s3_files)
    hf_file_count = len(hf_corpus_files)
    s3_total_bytes = sum(v["size"] for v in s3_files.values())
    hf_total_bytes = sum(hf_corpus_files.values())

    assert s3_file_count == hf_file_count, f"File count mismatch: S3={s3_file_count} vs HF={hf_file_count}"
    assert set(s3_files) == set(hf_corpus_files), f"File set mismatch: S3={sorted(s3_files)} vs HF={sorted(hf_corpus_files)}"
    for fname, meta in s3_files.items():
        assert meta["size"] == hf_corpus_files[fname], (
            f"Size mismatch for {fname}: S3={meta['size']} vs HF={hf_corpus_files[fname]}"
        )
    assert s3_total_bytes == hf_total_bytes, f"Total byte mismatch: S3={s3_total_bytes} vs HF={hf_total_bytes}"

    verify_dir = Path(f"/tmp/hf_verify_{args.version}")
    verify_dir.mkdir(parents=True, exist_ok=True)
    downloaded_manifest = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            filename="manifest.json",
            repo_type="dataset",
            revision=commit_oid,
            token=token,
            local_dir=str(verify_dir),
            force_download=True,
        )
    )
    hf_manifest_sha = _sha256_file(downloaded_manifest)
    s3_manifest_sha = s3_files["manifest.json"]["sha256"]
    assert hf_manifest_sha == s3_manifest_sha, (
        f"manifest.json SHA-256 mismatch: S3={s3_manifest_sha} vs HF={hf_manifest_sha}"
    )

    report = {
        "repo_id": args.repo_id,
        "repo_url": f"https://huggingface.co/datasets/{args.repo_id}",
        "version": args.version,
        "tag": args.version,
        "commit_oid": commit_oid,
        "private": repo_info.private,
        "s3_prefix": s3_prefix,
        "s3_file_count": s3_file_count,
        "hf_corpus_file_count": hf_file_count,
        "has_readme": any(getattr(x, "path", "") == "README.md" for x in hf_tree),
        "s3_total_bytes": s3_total_bytes,
        "hf_total_bytes": hf_total_bytes,
        "manifest_sha256_s3": s3_manifest_sha,
        "manifest_sha256_hf": hf_manifest_sha,
        "manifest_sha256_match": hf_manifest_sha == s3_manifest_sha,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print("HF_BACKUP_VERIFICATION_BEGIN")
    print(json.dumps(report, indent=2))
    print("HF_BACKUP_VERIFICATION_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
