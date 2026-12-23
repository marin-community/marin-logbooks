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
  OctoLong (arXiv 2608.05141) reported strong MRCR and AA-LCR gains from mid-training on dependency-rich cross-repository code contexts (up to millions of tokens) replacing ~12% of a context-extension corpus. Both Snowball and Mochi ran LCE stages yet remain weak on MRCR (Snowball 10/05 base: 18% overall, 3.9% at 64k–131k). We measure whether Marin's existing Stack v3 repository corpus (`HuggingFaceCode/stack-v3-train@bb2fa95033c00931906761bed7bc37b525155db6`) supports building high-resolution cross-repository dependency-linked code contexts at full-corpus scale for a new LCE mix, build a scalable Python & Go prototype, generate sample contexts (64k–1M) with a quality/dedup report, and project usable token yield per length bucket.
- Scope split (user/coordinator update 2026-12-19):
  - This lane (`agy`) owns the cross-repo dependency resolvability census, scalable Python/Go builder prototype, sample contexts + quality report, and full-corpus token-yield projections.
  - Peer lane `lce-mix-natural` owns the natural long-context HF survey, pretraining-mix inventory, and full LCE mix / ablation proposal (`MIX-PROPOSAL.md`).
- License policy (user decision 2026-12-19):
  - **Primary (`stack_v3_pretraining`)**: matches Marin's existing Stack v3 pretraining policy (`permissive` + `no_license`, banning any copyleft/non-commercial/unlisted restrictive license).
  - **Secondary (`permissive_only`)**: explicit `license_type == "permissive"` in SPDX allowlist; per-file license labels are preserved in every emitted manifest (`included_files_json`) so a permissive-only subset remains trivially buildable.

## Baseline

- Date: 2026-12-19
- Published source revision: `27aef8fe570184f97748a5da5446d9f11137d3c2`
- External inputs:
  - Raw Stack v3 in CoreWeave S3: `s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a` (8,196 parquet shards, 2,579.39 GiB, `172,898,790` repos, `2,269,557,990` deduplicated files)
  - Existing single-repo serialization: `lib/marin/src/marin/datakit/download/stack_v3.py` (`natural_headers_directory_block_dfs_v2`)
- Baseline metric: Snowball 10/05 base MRCR: 18% overall, 3.9% at 64k–131k.

## Entries

### 2026-12-19 22:17 UTC - In-region Stack v3 layout & schema probe

- Question: Where does raw Stack v3 live in CoreWeave S3, what is its exact shard count/size, and what do `repo_path`, `commit_id`, and per-file license fields look like?
- Published source revision: `d9ab43839a7b526e2337f595faac5a2fe43b4ce4`
- Execution: `/benfeuer/crossrepo-probe-v2` on `cw-us-east-02a` (`BATCH`, 4 CPU / 16GB, SUCCEEDED 46.8s)
- Artifact: `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/probe_report.json`
- Result:
  - Located `s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a`: **8,196 shards**, **2,579.39 GiB** compressed.
  - `repo_path` is `owner/repo` (no `github.com/` prefix); `commit_id` is a 40-char git SHA.
  - First 3 shards held 63,336 repos / 815,962 dedup files (`1.16x` raw-to-dedup ratio); 97.2% `no_license`, 2.8% `permissive`, 0% copyleft.

### 2026-12-19 22:25 UTC - 1% stratified resolvability census (82/8,196 shards)

- Question: Validate license distribution across the full shard range and test the 2-stage map/reduce census pipeline on a 1% stratified sample before scaling to all 8,196 shards.
- Published source revision: `ec879607e9` (extract), `e6ac3bfc56` (reduce)
- Execution: `/benfeuer/crossrepo-census-sample-extract-v1` (8×8 CPU, SUCCEEDED 8/8 in 2m23s) + `/benfeuer/crossrepo-census-sample-reduce-v1` (8 CPU, SUCCEEDED 34.2s)
- Artifact: `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/census_sample_v1/report.json`
- Result & lessons:
  - Confirmed uniform license distribution across all shards: `1.77%` of repos (`30,553 / 1,727,668`) and `3.07%` of files (`691,616 / 22.5M`) are `permissive`; `96.9%` are `no_license`; `0%` copyleft.
  - Demonstrated why a 1% sample severely understates Go cross-repo resolvability (`0.85%` in 1% sample, because 99% of target Go modules live in unsampled shards) and caught generic Python directory-name collisions (`utils`, `config`, `models`) when indexing without requiring a manifest (`pyproject.toml`/`setup.py`/`setup.cfg`).

### 2026-12-19 23:43 UTC - Full 8,196-shard Stack v3 resolvability census & global package index

- Question: Measure exact corpus-wide per-language resolvability (same-repo, cross-repo in Stack v3, neither), dependency depth, and projected token yields across all 8,196 shards (~173M repos).
- Published source revision: `c292ec700893a4823eca260cd0279028bad6441c`
- Execution:
  - `/benfeuer/crossrepo-census-full-extract-v5` on `cw-us-east-02a` (`BATCH`, 48×8 CPU / 32GB, **SUCCEEDED 48/48 in ~16m, 0 failures**).
    - Earlier full-scale attempts surfaced and fixed 3 real-world 173M-repo edge cases: (1) catastrophic regex backtracking in `_JS_IMPORT_RE` on minified JS files (`v1`/`v2` → bounded linear-time regex + minified-JS skip + 512KB parse cap in `9c324cfd04`), (2) `Cargo.toml` with `[[lib]]` array-of-tables (`v3` → `isinstance(..., dict)` TOML guards in `24c1daa184`), (3) `MemoryError: Parser stack overflowed` inside `ast.parse()` on deeply nested Python (`v4` → `(SyntaxError, ValueError, MemoryError, RecursionError)` fallback in `c292ec7008`).
  - `/benfeuer/crossrepo-census-full-reduce-v1` on `cw-us-east-02a` (`BATCH`, 16 CPU / 64GB, **SUCCEEDED in 4m47s**).
- Artifact:
  - `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/census_full_v5/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fcensus_full_v5%2Freport.json))
  - Global index tables: `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/census_full_v5/{providers,repo_edges}/`
- Corpus totals (8,196 / 8,196 shards):
  - **172,898,790 repos** (`3,054,028` = `1.77%` with permissive files; `2,936,722` all-permissive)
  - **2,269,557,990 deduplicated files** (`79,091,564` = `3.48%` strict permissive pass; `2,189,997,820` `no_license`; `0` copyleft)
  - Deduplicated files in target languages (pretraining / permissive-only): JS/TS `372.0M` / `5.79M`, Python `159.5M` / `5.09M`, Go `22.7M` / `2.17M`, Rust `9.25M` / `1.21M`.

#### Non-stdlib import resolvability (Full 8,196-shard global index)

| Language | Indexed Pkgs (Pretrain / Perm) | Pretrain: Same-Repo | Pretrain: **Cross-Repo in Stack v3** | Pretrain: Neither | Pretrain: Total Resolved | Perm-Only: Same-Repo | Perm-Only: **Cross-Repo** | Perm-Only: Neither |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Go** | 873,245 / 108,095 | 31.74% | **44.80%** | 23.46% | **76.54%** | 30.57% | **18.35%** | 51.09% |
| **Rust** | 699,218 / 88,573 | 51.32% | **45.09%** | 3.59% | **96.41%** | 55.03% | **32.60%** | 12.37% |
| **Python** | 981,383 / 80,513 | 20.29% | **67.34%** | 12.37% | **87.63%** | 26.01% | **29.27%** | 44.71% |
| **JS/TS** | 5,727,131 / 161,231 | 28.20% | **50.85%** | 20.95% | **79.05%** | 35.84% | **23.83%** | 40.32% |

#### Dependency depth & addressable supply by length bucket (Primary: `stack_v3_pretraining`)

| Language | Repos w/ Cross-Repo Dep | Depth (p50 / p90 / p99 / max) | 32k–64k Docs (Est Tok) | 64k–128k Docs (Est Tok) | 128k–256k Docs (Est Tok) | 256k–1M Docs (Est Tok) | 1M+ Addressable Root Repos |
|---|---:|---|---:|---:|---:|---:|---:|
| **Go** | 64.32% | 1 / 2 / 6 / 10 | 117k (5.7B) | 365k (30.3B) | 279k (49.9B) | 176k (75.5B) | 93k |
| **Rust** | 82.55% | 2 / 3 / 4 / 5 | 5.6k (0.3B) | 26.7k (1.9B) | 5.6k (0.8B) | 0.5k (0.2B) | 664k |
| **Python** | 77.55% | 2 / 4 / 5 / 6 | 186k (9.0B) | 1.20M (86.9B) | 442k (68.9B) | 44k (13.7B) | 14.7M |
| **JS/TS** | 65.13% | 2 / 3 / 4 / 7 | 280k (13.4B) | 951k (72.1B) | 338k (56.6B) | 129k (50.9B) | 26.0M |

- **Deduplication caveat on `1M+` raw sums:** Millions of leaf repos share popular upstream libraries (`numpy`, `requests`, `serde`, `tokio`, `react`, `gin`), so raw closure sums repeat shared library files. Bounded by unique source tokens (~563M source files across these 4 languages ≈ 500B+ unique tokens), Stack v3 under `stack_v3_pretraining` easily supports **25B–200B+ deduplicated cross-repo LCE tokens** across 32k–1M at <1 epoch. Under `permissive_only` (1.11M repos, 14.3M files across the 4 languages), deduplicated supply is **~10–30B+ tokens**.

### 2026-12-20 00:32 UTC - Python & Go builder prototype + sample contexts & quality report

- Question: Validate AST/symbol-level recursive cross-repo resolution, topological definitions-before-uses ordering, commit pinning, per-file license manifests, and dedup overlap on real Stack v3 data.
- Published source revision: `19ed15d6c18e677d2d41c50c0d07b687f0aee235`
- Unit tests: `uv run pytest -o addopts="" logbooks/161-crossrepo-longctx/crossrepo/ -v` → **7/7 PASSED** (`test_parsers.py`, `test_builder.py`).
- Execution:
  - `/benfeuer/crossrepo-sample-1000-v4` (`a4266f9aab`, SUCCEEDED 4m51s): 493 contexts (155.2M tok). Preview inspection caught a real-world data hygiene issue: vendored virtualenv repos claiming >5 packages won provider ranking over canonical upstream repos (e.g., `fastapi`, `pydantic`).
  - `/benfeuer/crossrepo-sample-1000-v5` (`19ed15d6c1`, 16 CPU / 64GB, `BATCH`, **SUCCEEDED 6m49s**): added anti-vendored-bundle canonical provider ranking (`<=5` claimed packages + repo-name match + stars) and widened Go shard prefetching (306 shards, 2,658 repos cached in 127s using C++ `pyarrow.compute.is_in` filtering + `ProcessPoolExecutor(spawn)` + memoized imports in `ParsedRepo`).
- Artifacts:
  - `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/sample_1000_v5/contexts.parquet` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fsample_1000_v5%2Fcontexts.parquet))
  - `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/sample_1000_v5/quality_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fsample_1000_v5%2Fquality_report.json))
  - `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/sample_1000_v5/sample_preview.txt` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fsample_1000_v5%2Fsample_preview.txt))
- Quality & deduplication metrics (`sample_1000_v5`, `stack_v3_pretraining` policy):
  - **Total emitted:** `531` deduplicated contexts (`157.58M` tokens) across **395 Python** (`137.09M` tok) + **136 Go** (`20.48M` tok), with `778` overlapping candidate subgraphs rejected (`Jaccard > 0.50` on `content_id` sets).
  - **Overall:** mean depth `3.02` (p50 `3`, p90 `4`, max `12`), mean `4.70` repos/context (p50 `4`, p90 `7`, max `15`), mean `57.7` files/context, mean **`81.1%` cross-repo token fraction** (p50 `91.9%`), mean **`9.7%` 5-line shingle containment** in the plain root single-repo doc (p50 `3.8%` — >90% genuinely new cross-repo context!).
  - **By length bucket:**
    - `64k-128k`: 275 contexts (`31.74M` tok), mean depth `2.74`, `4.00` repos/ctx, `77.8%` xrepo tok, `11.3%` root-doc overlap
    - `128k-256k`: 174 contexts (`42.84M` tok), mean depth `2.88`, `4.60` repos/ctx, `83.9%` xrepo tok, `8.6%` root-doc overlap
    - `256k-1M`: 30 contexts (`15.57M` tok), mean depth `4.63`, `5.93` repos/ctx, `81.4%` xrepo tok, `9.2%` root-doc overlap
    - `1M+`: 52 contexts (`67.43M` tok), mean depth `3.98`, `7.94` repos/ctx, `89.6%` xrepo tok, `5.3%` root-doc overlap
  - **License audit:** `23,180` `no_license` + `7,484` explicit permissive SPDX files (`Apache-2.0`: 7,066, `CC0-1.0`: 218, `MIT`: 84, `Unlicense`: 56, etc.); **0 copyleft / banned files**.
  - **Preview verification:** `pydantic/pydantic@d156ba08` cleanly resolved to canonical upstream repos `python/typing_extensions@9471a44f`, `Textualize/rich@9c9b0111`, `numpy/numpy@d02611ad`, and `pytest-dev/pytest@81b6451d`, ordered leaf definitions before uses.

### 2026-12-20 11:01 UTC - Phase 2 production build: 25.04B tokens across 64k–256k and 4 languages

- Question: Build the production cross-repository dependency-linked code corpus (~20–30B tokens across `64k-128k` and `128k-256k`) over all 8,196 shards of Stack v3 (`172.9M` repos) under `stack_v3_pretraining` for the new 200B LCE mix (all languages, code emphasis).
- Published source revision: `c951dc4147a45fe0a01f603510b686bcd834ea14` (tree `3ef3642079df2250d2e3580344107ed21c6ce3d7`)
- Unit tests: `uv run pytest -o addopts="" logbooks/161-crossrepo-longctx/crossrepo/ -v` → **8/8 PASSED** (`test_parsers.py`, `test_builder.py`, extended to Python, Go, Rust, JS/TS with `max_cross_file_uses` repetition capping and lazy on-demand AST parsing).
- Execution (4-stage pipeline on `cw-us-east-02a`, `BATCH`, `--secret-behavior isolate`):
  1. **Stage 1 — Canonical 4-language index & hot upstream selection:** `/benfeuer/crossrepo-prod-index-v1` (16 CPU / 64GB, **SUCCEEDED 3m38s**, `9f62a8e49c`) → selected 4,000 canonical hot upstream repos (`1,200` Python, `1,200` JS/TS, `800` Go, `800` Rust covering `14,495` packages across `3,184` shards).
  2. **Stage 2 — Parallel hot-dep extraction:** `/benfeuer/crossrepo-prod-hotdeps-v2` (16×8 CPU / 32GB, **SUCCEEDED 16/16 in ~3m22s**, `9ab85c0e80`; fixed `v1` PyArrow nested chunked array error via `batch_size=64` safe row-group iteration) → materialized `3,930` hot upstream repos to `prod_v1/hot_deps_v2/`.
  3. **Smoke validation:** `/benfeuer/crossrepo-prod-smoke-v2` (4×8 CPU, **SUCCEEDED 4/4 in 1m09s–1m26s**, `c951dc4147`) + `/benfeuer/crossrepo-prod-smoke-reduce-v2` (**SUCCEEDED 11.5s**) → verified lazy on-demand AST parsing (19.3s load time), 50/50 bucket split, and 4-language split (`421` contexts, `60.6M` tokens).
  4. **Stage 3 — 48-replica full-corpus streaming build:** `/benfeuer/crossrepo-prod-build-v1` (48×8 CPU / 32GB / 25GB disk, `--max-retries 1`, **SUCCEEDED 48/48 in ~30–34m, 0 failures, 0 retries**, `c951dc4147`).
  5. **Stage 4 — Manifest aggregation:** `/benfeuer/crossrepo-prod-reduce-v1` (4 CPU / 16GB, **SUCCEEDED ~20s**).
- Production Artifacts (in-region CoreWeave `cw-us-east-02a`):
  - **64k–128k Parquet shards (601 zstd files, 13.177B tokens):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1/data/64k-128k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1%2Fdata%2F64k-128k%2F))
  - **128k–256k Parquet shards (336 zstd files, 11.865B tokens):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1/data/128k-256k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1%2Fdata%2F128k-256k%2F))
  - **Aggregated manifest & quality report:** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1%2Freport.json))
- Parquet schema (ready for direct Marin tokenization with `text_key="text"`, `id_field="id"`):
  `id`, `text`, `source`, `language`, `length_bucket`, `est_tokens`, `root_repo_id`, `root_repo_path`, `root_commit_id`, `root_file_path`, `dependency_depth`, `num_repos`, `num_files`, `cross_repo_tokens`, `cross_repo_token_fraction`, `included_repos_json`, `included_files_json`, `serialization_format`.
- Production Metrics (`prod_v1/report.json`, 48/48 replicas, 8,196/8,196 shards, `172,898,790` repos scanned):
  - **Total emitted:** **`181,082`** deduplicated contexts, **`25,041,966,934` tokens (`25.042B`)**, with **`998,560`** overlapping candidates rejected (`Jaccard > 0.50` on `content_id` sets) and upstream cross-file repetition strictly capped at `<=120` uses/replica.
  - **Context structure:** mean `138,291` tokens/context, mean dependency depth **`4.57`**, mean **`10.35`** repos/context, mean `69.39` files/context, mean **`92.07%` cross-repo token share**.
  - **License audit:** `11,260,525` `no_license` + `1,304,357` explicit permissive SPDX file inclusions (`Apache-2.0`: 842,477, `Unlicense`: 228,308, `Apache-2.0+MIT`: 120,384, `MIT`: 67,994, `CC0-1.0+MIT`: 15,537, `MIT+Unlicense`: 12,220, `CC0-1.0`: 6,673, `WTFPL`: 6,191, etc.); **0 copyleft / banned files**; per-file licenses preserved in `included_files_json`.

| Language | Contexts | Total Tokens | Share | `64k-128k` Tokens | `128k-256k` Tokens |
|---|---:|---:|---:|---:|---:|
| **Python** | 58,629 | **9.753B** | 38.9% | 4.875B | 4.878B |
| **JS/TS** | 67,414 | **8.359B** | 33.4% | 4.179B | 4.180B |
| **Rust** | 30,425 | **4.183B** | 16.7% | 2.091B | 2.092B |
| **Go** | 24,614 | **2.748B** | 11.0% | 2.033B | 0.715B |
| **Total** | **181,082** | **25.042B** | **100%** | **13.177B** (601 files) | **11.865B** (336 files) |

### 2026-12-20 13:35 UTC - Phase 2 Go-weighted top-up (`prod_v1_topup`): +3.470B → 28.512B combined

- Question: Top up `prod_v1` (`25.042B`, Go at 11.0% / `0.715B` in `128k-256k`) toward `~30B` total and `35 / 30 / 20 / 15` language balance, deduplicated against `prod_v1` (exact ID, root key, and exact inverted-index `Jaccard > 0.50`), writing to `prod_v1_topup`.
- Published source revision: `9f51e6da852547d9101aa4eb4179f4588f7387e8` (tree `cb19dfaf1b51da23da6d4942ef53dda0010ec809`)
- Go hot-pool diagnosis & fix:
  - In `prod_v1`, Go only had `800` hot upstream repos covering `800` Go modules (out of `873,245` indexed Go modules), vs. `7,207` JS/TS packages and `4,613` Rust crates. Combined with `max_cross_file_uses=120`, the 800-repo pool saturated before filling Go `128k-256k`.
  - Widened `--hot-go` **5.6×** (`800` → **`4,500`** canonical Go upstream repos; total `7,700` hot repos across 4 languages, `7,413` materialized), enabled `--dedup-against-prefix prod_v1` + `--seed-cross-file-uses-from-prior` (`--max-cross-file-uses 150`), and set exact per-`(language, bucket)` quotas targeting `+4.957B` (`+3.252B` Go, `+0.747B` Python, `+0.641B` JS/TS, `+0.317B` Rust).
- Execution (`cw-us-east-02a`, `BATCH`, `--secret-behavior isolate`):
  1. `/benfeuer/crossrepo-topup-index-v1` (16 CPU / 64GB, **SUCCEEDED 3m06s**) → `7,700` hot repos (`4,500` Go, `18,195` pkg entries across `5,024` shards).
  2. `/benfeuer/crossrepo-topup-hotdeps-v1` (24×8 CPU / 32GB, **SUCCEEDED 24/24 in ~6m30s, 0 failures**).
  3. `/benfeuer/crossrepo-topup-build-v1` (48×8 CPU / 32GB / 25GB disk, **SUCCEEDED 48/48 in ~27–31m, 0 failures, 0 retries**).
  4. `/benfeuer/crossrepo-topup-reduce-v1` (4 CPU / 16GB, **SUCCEEDED ~15s**).
- Top-up Artifacts (`cw-us-east-02a`):
  - **`64k-128k` (144 zstd Parquet files, 1.834B tokens):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_topup/data/64k-128k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_topup%2Fdata%2F64k-128k%2F))
  - **`128k-256k` (96 zstd Parquet files, 1.635B tokens):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_topup/data/128k-256k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_topup%2Fdata%2F128k-256k%2F))
  - **Standalone report:** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_topup/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_topup%2Freport.json))
  - **Combined (`prod_v1 + prod_v1_topup`) report:** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_topup/combined_report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_topup%2Fcombined_report.json))
- Top-up Standalone Metrics (`prod_v1_topup/report.json`):
  - **Emitted:** **`26,073`** deduplicated contexts, **`3.470B` tokens** (`3,469,761,467`), after loading all **`181,082`** `prod_v1` contexts and rejecting **`623,015`** overlaps vs. `prod_v1` + `9,633` within-topup overlaps.
  - **Quality & license:** mean `133,079` tok/ctx, mean depth **`3.85`**, mean **`8.80`** repos/ctx, mean `62.07` files/ctx, **`89.52%`** cross-repo token share, combined cross-file repetition `<=150`/replica, **0 copyleft / banned files**.
  - **Remaining Go `128k-256k` note:** Python, JS/TS, Rust, and Go `64k-128k` all hit **100%** of their exact top-up quotas; Go `128k-256k` more than doubled (`0.715B` → **`1.482B`**, `+0.767B`), bounded at `1.482B` by Stack v3's smaller total Go corpus (`22.7M` files vs. `159.5M` Python / `372.0M` JS/TS), the 4-file/dir cap in `_select_go_dir_files`, and the `<=150` combined cross-file reuse cap.

#### Combined Production Corpus (`prod_v1` + `prod_v1_topup`, `combined_report.json`)

| Language | Combined Contexts | `prod_v1` Tok | `topup` Tok | **Combined Tok** | **Share** | Combined `64k-128k` | Combined `128k-256k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Python** | 63,125 | 9.753B | +0.757B | **10.510B** | 36.86% | 5.253B | 5.257B |
| **JS/TS** | 72,426 | 8.359B | +0.648B | **9.006B** | 31.59% | 4.503B | 4.504B |
| **Rust** | 32,687 | 4.183B | +0.329B | **4.511B** | 15.82% | 2.254B | 2.258B |
| **Go** | 38,917 | 2.748B | +1.736B | **4.484B** | 15.73% | 3.002B | 1.482B |
| **Total** | **207,155** | **25.042B** | **+3.470B** | **28.512B** | **100%** | **15.011B** (52.65%, 745 files) | **13.500B** (47.35%, 432 files) |

### 2026-12-23 01:17 UTC - LCE band top-up (`prod_v1_band_topup`): +6.605B in `32k-64k` & +3.275B `est_tokens` (~3.57B BPE) in `128k-256k` from fresh repos

- Question: Eliminate B2 resampling in the 200B LCE mix (`#162`, where `(32k, 64k]` had `0.87B` vs. `6.0B` target [6.9 passes] and `128k` had `6.81B` vs. `10.0B` [1.47 passes]) by generating `>= 6.0B` unique tokens in `(32k, 64k]` and `>= 3.5B` more in the `128k` band from fresh root repos never used in `prod_v1` or `prod_v1_topup`.
- Published source revision: `06a695ea1edc8f22bae473aa614a058acb3dce7c` (tree `d4f9cab7fef78c8463b1c1d05bb95f6957cb26cb`)
- Calibration & strict non-overlap:
  - Measured `lcemix-b2tok` ratio on `prod_v1 + prod_v1_topup`: `31.05B / 28.512B = 1.089×` real Marin BPE tokens per `est_tokens` (`chars//4`).
  - Enabled `--bpe-safe-bounds`: `32k-64k` constrained to `est_tokens ∈ [33,500, 56,500]` (~`36.5k–61.5k` real BPE, strictly inside `(32,768, 65,536]`) and `128k-256k` constrained to `est_tokens ∈ [131,072, 225,000]` (~`142.7k–245.0k` real BPE, strictly inside `(131,072, 262,144]`, preventing upper-tail spill into 256k).
  - Enabled `--dedup-against-prefix prod_v1,prod_v1_topup --exclude-prior-root-repos`: loaded all `207,155` prior contexts across 48 replicas, skipped every prior `root_repo_id` (0% root repo reuse), and enforced exact ID + exact inverted-index `Jaccard > 0.50` dedup (`1,796,022` overlaps vs. prior builds rejected + `251,684` within-topup overlaps rejected).
- Execution (`cw-us-east-02a`, `BATCH`, `--secret-behavior isolate`):
  1. `/benfeuer/crossrepo-band-topup-v1` (48×8 CPU / 32GB / 25GB disk, `--max-retries 1`, **SUCCEEDED 48/48 in ~44–48m, 0 failures, 0 retries**).
  2. `/benfeuer/crossrepo-band-topup-reduce-v1` (4 CPU / 16GB, **SUCCEEDED ~15s**).
- Artifacts (`cw-us-east-02a`, same Parquet schema, `text_key="text"`, `id_field="id"`, `stack_v3_pretraining`, 0 copyleft files):
  - **`32k-64k` (672 zstd Parquet files, `127,316` contexts, `6.605B` est_tokens ≈ `~7.19B` BPE):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup/data/32k-64k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_band_topup%2Fdata%2F32k-64k%2F))
  - **`128k-256k` (96 zstd Parquet files, `16,186` contexts, `3.275B` est_tokens ≈ `~3.57B` BPE):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup/data/128k-256k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_band_topup%2Fdata%2F128k-256k%2F))
  - **Manifest & quality report:** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_band_topup%2Freport.json))
- Metrics (`prod_v1_band_topup/report.json`, 48/48 replicas, 8,196/8,196 shards):
  - **Total emitted:** **`143,502`** fresh deduplicated contexts, **`9.880B` `est_tokens`** (~**`10.76B`** real BPE tokens).
  - **Quality & license:** mean `68,850` tok/ctx, mean depth **`3.42`**, mean **`5.86`** repos/ctx, mean `33.27` files/ctx, **`86.34%`** cross-repo token share, `<=120` cross-file uses/replica, **0 copyleft / banned files**.

| Band | Contexts | `est_tokens` | Est. Real Marin BPE (`×1.089`) | Parquet Files | Python | JS/TS | Go | Rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`32k-64k`** (`(32k, 64k]`) | 127,316 | **6.605B** | **~7.19B** | 672 | 2.311B | 1.981B | 1.321B | 0.991B |
| **`128k-256k`** (`(128k, 256k]`) | 16,186 | **3.275B** | **~3.57B** | 96 | 1.406B | 1.205B | 0.059B | 0.605B |
| **Total (`prod_v1_band_topup`)** | **143,502** | **9.880B** | **~10.76B** | **768** | **3.717B** | **3.187B** | **1.380B** | **1.597B** |

### 2026-12-23 03:34 UTC - Second LCE band top-up (`prod_v1_band_topup_v5`): +1.156B exact Marin-tokenized tokens in `(131,072, 262,144]`

- Question: Close the remaining `0.67B` Marin-tokenized deficit in the `128k` band (`(131,072, 262,144]`, after `prod_v1_band_topup` yielded `5.34B` in `32k-64k` [total `6.21B` >= `6.0B`, done] and `2.52B` in `128k-256k` [total `9.33B` vs. `10.0B`]) by generating `~1.0B+` fresh unique tokens measured directly with `marin-community/marin-tokenizer`.
- Published source revision: `3c79a9e28078d76dd66c215b1f217eeda6b57b5e` (tree `7709f65d37f21ce8c16be829eef1f3c86fe0bd19`)
- Exact Marin tokenizer selection & non-overlap:
  - Enabled `--measure-with-marin-tokenizer` (`levanter.tokenizers.load_tokenizer("marin-community/marin-tokenizer")`, `len(tok.encode(text, add_special_tokens=False))`), moving exact `Jaccard > 0.50` dedup ahead of tokenization (`535785a336a`) and setting `build_max_tok = 0.90 × 262,144` (`3c79a9e2807`).
  - Selected ONLY contexts strictly inside `(131,088, 262,128]` (16-token margin inside `(131,072, 262,144]` for any BOS/EOS) → **0.000B spillover** into any other band.
  - Enabled `--dedup-against-prefix prod_v1,prod_v1_topup,prod_v1_band_topup --exclude-prior-root-repos`: loaded all `350,657` prior contexts across 48 replicas, skipped every prior `root_repo_id` (0% root repo reuse), and rejected `465,577` overlaps vs. prior builds + `4,697` within-topup overlaps.
- Execution (`cw-us-east-02a`, `BATCH`, `--secret-behavior isolate`, `--no-wait`):
  1. `/benfeuer/crossrepo-band-topup-v5` (48×8 CPU / 32GB / 25GB disk, **SUCCEEDED 48/48 in 7m07s, 0 failures, 0 retries**).
  2. `/benfeuer/crossrepo-band-topup-v5-reduce` (4 CPU / 16GB, **SUCCEEDED in 21s**).
- Artifacts (`cw-us-east-02a`, same Parquet schema, `text_key="text"`, `id_field="id"`, `stack_v3_pretraining`, 0 copyleft files):
  - **`128k-256k` (96 zstd Parquet files, `5,803` contexts, `1.156B` measured Marin tokens):** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup_v5/data/128k-256k/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_band_topup_v5%2Fdata%2F128k-256k%2F))
  - **Manifest & quality report:** `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup_v5/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcrossrepo-longctx%2Fprod_v1_band_topup_v5%2Freport.json))
- Measured Marin Token Counts (`prod_v1_band_topup_v5/report.json`):
  - **`(131,072, 262,144]` (`128k-256k`):** **`1,156,265,679` measured Marin tokens (`1.156B`)** across `5,803` contexts — Python **`0.549B`** (`2,821` ctx), JS/TS **`0.508B`** (`2,504` ctx), Rust **`0.100B`** (`478` ctx), Go `0.000B`.
  - **All other bands (`<=32k`, `32k-64k`, `64k-128k`, `>256k`):** **`0.000B`** (`0` contexts).
  - **Combined `#162` 128k band supply:** `6.81B + 2.52B + 1.156B` = **`10.49B`** vs. `10.0B` target (**`<1` epoch, 0 resampling**).
  - **Quality & license:** mean `199,253` measured Marin tok/ctx, mean depth `5.07`, mean `21.20` repos/ctx, mean `136.94` files/ctx, `97.77%` cross-repo token share, max cross-file uses/replica `46`, **0 copyleft / banned files**.

## Final decision (Phase 1 & Phase 2)

- Selected approach and evidence:
  Phase 1 proved full-corpus cross-repo resolvability (`76.5%–96.4%` non-stdlib import resolution across Go, Rust, Python, JS/TS). Phase 2 materialized **`25.042B` tokens** (`181,082` deduplicated contexts across `64k-128k` and `128k-256k`, 4 languages, `92.07%` cross-repo token share, mean depth `4.57`, 0 copyleft files) in ~40 minutes total wall-clock across 4 in-region `BATCH` stages on `cw-us-east-02a`.
- Next steps (pending coordinator / user LCE mix sign-off):
  1. Wire `prod_v1/data/{64k-128k,128k-256k}/` into the 200B LCE tokenization & mix pipeline once `lce-mix-natural` finalizes target bucket/language weights in `MIX-PROPOSAL.md` / `#162`.
  2. If more Go `128k-256k` volume or `256k-1M` contexts are needed later, widen the hot Go pool from 800 to 2,000 repos (adds ~15s to Stage 2).
  3. Upstream `crossrepo` into a clean Marin PR (`lib/marin/src/marin/datakit/`) if the LCE ablation confirms MRCR / AA-LCR gains.
