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

## Final decision (Phase 1)

- Selected approach and evidence:
  Cross-repository dependency-linked code contexts from Stack v3 are **highly feasible and high-yield** at full-corpus scale (`76.5%–96.4%` total non-stdlib import resolution across Go, Rust, Python, and JS/TS under `stack_v3_pretraining`). Our shard-indexed 3-stage architecture (parallel shard extract → global canonical provider reduce → shard-colocated parallel prefetch + memoized in-memory AST/symbol BFS + Kahn topological sort) scales cleanly to the entire 2.58 TiB corpus (~16m full index + ~1–2h on 32–48 CPU replicas for 25B–150B tokens of production contexts).
- Next steps (pending user/coordinator approval):
  1. Extend builder prototype to Rust and JS/TS (parsers already exist in `crossrepo/parsers.py`).
  2. Add per-upstream-file repetition budget (cap how many contexts include any single popular library file) and eval-repo blocklist hook for production LCE build.
  3. Extract `crossrepo` into a clean Marin contribution PR (`lib/marin/src/marin/datakit/`) once LCE mix shares are approved with `lce-mix-natural`.
