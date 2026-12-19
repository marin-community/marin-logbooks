---
title: "Cross-repository dependency-linked code contexts for long-context training"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/161"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/134"
research_branch: "codex/161-crossrepo-longctx"
marin_base_revision: "27aef8fe570184f97748a5da5446d9f11137d3c2"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# Cross-repository dependency-linked code contexts for long-context training

## Question and decision criteria

- Goal and why it matters:
  OctoLong (arXiv 2608.05141) reported strong MRCR and AA-LCR gains from mid-training on dependency-rich cross-repository code contexts (up to millions of tokens) replacing ~12% of a context-extension corpus. Both Snowball and Mochi ran LCE stages yet remain weak on MRCR (Snowball 10/05 base: 18% overall, 3.9% at 64k–131k). We want to determine whether Marin's existing Stack v3 repository corpus (`HuggingFaceCode/stack-v3-train@bb2fa95033c00931906761bed7bc37b525155db6`) supports building high-resolution cross-repository dependency-linked code contexts at scale, prototype a Python + Go builder, generate ~1,000 sample contexts (64k–1M tokens) with quality metrics, survey permissively licensed natural long-context HF datasets, and design a concrete Snowball LCE evaluation plan (written only; no training launches).
- Baseline and alternatives:
  - Baseline LCE mix: `experiments/grug/moe_hero_ep/harrier_long_context_mix.py` (Harrier cooldown weights with 4x upweighting on documents > 65,536 tokens) and single-repo Stack v3 (`natural_headers_directory_block_dfs_v2` in `lib/marin/src/marin/datakit/download/stack_v3.py`).
  - Alternative: Replace ~12% of the LCE mix with cross-repo dependency-linked code contexts (topological definitions-before-uses across pinned repos), optionally combined with permissively licensed natural long-context data.
- Evidence needed to choose:
  1. Per-language resolvability census on Stack v3 (same-repo vs cross-repo-in-Stack-v3 vs unresolved; dependency depth; total tokens) for Go, Rust, Python, JS/TS.
  2. Working Python + Go builder prototype with strict per-file license filtering and commit pinning.
  3. Quality report over ~1,000 generated contexts across 64k / 128k / 256k / 1M buckets (depth, repos/context, cross-repo token fraction, dedup overlap vs plain repo-level docs).
  4. Natural long-context HF dataset survey (permissive licenses only).
  5. Concrete Snowball LCE ablation & evaluation plan with compute estimate.
- Constraints and unresolved questions:
  - In-region Iris CPU jobs on `cw-us-east-02a` or `cw-rno2a` at `BATCH` priority; no bulk data transfer or bulk listing from Mac.
  - Strict license policy: keep only files whose per-file license is permissive (or allowed by repo rules); ban when in doubt; record every included file's license.
  - No training launches in Phase 1.
  - Note: local `marina.oa.dev` Cloudflare Access token is not present on this machine, so Echo CLI searches were unavailable; codebase + GitHub searches were used for prior work.

## Baseline

- Date: 2026-12-19
- Published source revision: `27aef8fe570184f97748a5da5446d9f11137d3c2`
- Configuration, command, and external inputs:
  - `lib/marin/src/marin/datakit/download/stack_v3.py` (`HuggingFaceCode/stack-v3-train@bb2fa95033c00931906761bed7bc37b525155db6`)
  - `experiments/datakit/hero_data_paths.json` (`normalized/stack-v3`: `normalized/stack-v3_32b6fa6f`)
  - `experiments/grug/moe_hero_ep/harrier_long_context_mix.py` & `launch_h100_ladder_lce.py`
  - `experiments/evaluation/benchmarks/long_context.py` (MRCR, GraphWalks) & `longbench.py` (LongBench v2)
- Environment and hardware when relevant: Iris `marin` federation hub with `cw-us-east-02a` and `cw-rno2a` peers reachable.
- Result and evidence: Snowball 10/05 base MRCR baseline: 18% overall, 3.9% at 64k–131k (from brief / #134).
- Limitations: Phase 1 is measurement, prototyping, and evaluation design only.

## Entries

### 2026-12-19 22:15 UTC - Initialize research archive and inspect Stack v3 layout

- Question or hypothesis and reason for trying it:
  Establish the research archive (#161, linked to #134) and verify where raw/processed Stack v3 parquet files live in CoreWeave S3 before launching the resolvability census job.
- Published source revision: `27aef8fe570184f97748a5da5446d9f11137d3c2` (initial archive commit pending push).
- Command or material configuration:
  Inspected `lib/marin/src/marin/datakit/download/stack_v3.py`, `experiments/datasets/starcoder.py`, `experiments/datasets/starcoder2_extras.py`, `experiments/datakit/hero_data_paths.json`, `experiments/grug/moe_hero_ep/harrier_long_context_mix.py`, and `experiments/grug/moe_hero_ep/launch_h100_ladder_lce.py`.
- External inputs and artifact references:
  - `HuggingFaceCode/stack-v3-train@bb2fa95033c00931906761bed7bc37b525155db6`
  - `normalized/stack-v3_32b6fa6f` (in `experiments/datakit/hero_data_paths.json`)
- Environment and hardware when relevant: `marin` Iris hub reachable; `cw-us-east-02a` and `cw-rno2a` peers online.
- Result, including failure or restart:
  Echo CLI failed due to missing local Cloudflare Access token for `marina.oa.dev`; proceeded with codebase and GitHub search per security rules (never running login commands).
- Evidence:
  - `stack_v3.py` downloads raw HF parquets to `raw/stack-v3` (hashed StepSpec path) with one row per repo containing `repo_path`, `repo_id`, `commit_id`, `github_metadata`, `num_files`, `files[]` (`content_id`, `content`, `detected_licenses`, `file_path`, `file_timestamp`, `is_vendor`, `language`, `license_type`, `size_bytes`).
  - Note: `deduplicate_files` in `stack_v3.py` documents that raw Stack v3 rows commonly list identical `(file_path, content_id)` entries ~10x per file; our census and builder MUST deduplicate `(file_path, content_id)` per row!
- Interpretation and limitations:
  We need to locate the exact `s3://marin-us-east-02a/raw/stack-v3*` (or `marin-rno2a`) path via an in-region Iris CPU probe job (since Mac has no local CoreWeave S3 keys and must not bulk-list).
- Decision and next action:
  Push initial archive branch, then launch a small in-region discovery + sample resolvability census job on `cw-us-east-02a` (or `cw-rno2a`) at `BATCH` priority.

## Final decision

- Selected approach and evidence: Pending Phase 1 results.
- Rejected alternatives and why: Pending Phase 1 results.
- Marin contribution PRs: None yet.
- Reproduction instructions: Pending Phase 1 results.
- Remaining uncertainty: Exact raw Stack v3 S3 bucket/prefix and cross-repo resolvability rates per language.
