---
title: "New long-context-extension mix: natural long data, licensing, reporting"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/162"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/161", "https://github.com/marin-community/marin/issues/134"]
research_branch: "codex/162-lce-mix-natural"
marin_base_revision: "27aef8fe570184f97748a5da5446d9f11137d3c2"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# New long-context-extension mix: natural long data, licensing, reporting

## Question and decision criteria

- Goal and why it matters: Snowball and Mochi both trained long-context stages and still
  retrieve poorly at length. The Snowball 10/05 base scores 18% on MRCR overall and 3.9% at
  64k-131k. Decide the data recipe for a new long-context-extension (LCE) mix whose long
  tokens come from genuinely long documents rather than short documents packed to length.
- Baseline and alternatives: Snowball's 64k stage trained ~211B tokens of the ordinary
  datakit phase-1 mix with no long-document selection. Mochi's cooldown ran ~5.2T tokens at
  16k, ~835B at 65k and ~148B at 262k over the Harrier cooldown weights with documents above
  65,536 tokens upweighted 4x. Alternatives: repeat those recipes at a larger budget; replace
  only a small slice with new long data; build a new mix (the user's choice).
- Evidence needed to choose: measured long-token supply per source above 32k/64k/128k/256k;
  license-clean natural long data on Hugging Face; license and availability of synthetic
  long-instruction sets; a decontamination recipe against the long-context evals; and an
  evaluation plan that can actually measure retrieval above 64k.
- Constraints and unresolved questions: no training launches before user approval;
  in-region batch CPU jobs only; "when in doubt, ban" for licenses.
  Open: whether the cross-repo component may keep unlicensed Stack v3 files that pretraining
  already contains; whether the 23T Harrier store should be rebuilt.

## Baseline

- Date: 2026-12-19.
- Published source revision: Marin `27aef8fe57`.
- Configuration, command, and external inputs: `experiments/grug/moe_hero_ep/launch_h100_ladder_lce.py`
  for Mochi's phase shares; `experiments/grug/moe_hero_ep/harrier_long_context_mix.py` for the
  `LengthSkewDatasetComponent(threshold=65_536, long_weight=4)`; issue #162 for the reported
  MRCR and GPQA numbers.
- Environment and hardware when relevant: prior runs are H100 and TPU production runs; this
  notebook's measurements are in-region batch CPU jobs on `cw-us-east-02a`.
- Result and evidence: Snowball 18% MRCR overall / 3.9% at 64k-131k. SFT replay evidence on
  #134: without long-data replay MRCR collapses past 32k; with raw pretraining replay
  (V10.2 gt_64k) MRCR at 64k-131k recovers from 9.1% to 22.2% but GPQA length stops rise from
  2% to 43%.
- Limitations: the two baselines differ in budget, length schedule and model, so the MRCR gap
  is not attributable to the data recipe alone.

## Entries

### 2026-12-19 22:20 UTC - Store inventory attempt: the Harrier store is gone

- Question or hypothesis and reason for trying it: the brief asks for exact long-token totals per
  Harrier cell. `experiments/grug/moe_hero_ep/harrier_length_stats.py` already implements the
  offset scan, so reusing published statistics was the cheapest path.
- Published source revision: none; the inventory code first ran from an uncommitted worktree on
  Marin `27aef8fe57` (recorded here as a process deviation: the source was not pushed before the
  first runs; the same source is published in this commit).
- Command or material configuration: `python -m experiments.lce_mix_natural.inventory probe`,
  submitted through the `marin` hub with `--target-cluster=cw-us-east-02a`, batch CPU, 8 CPU /
  32GB.
- External inputs and artifact references: `HARRIER_MIX_2026_08_18_STORE` adopts
  `s3://marin-us-east-02a/marin/datakit/store_4d2e363d`; named path
  `s3://marin-us-east-02a/marin/datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16/2026.08.18`.
- Result, including failure or restart: the adopted prefix does not exist. The named path holds
  only `.artifact.json` (record with `result: null`), `.executor_info` and `.executor_status`, and
  no `cluster=*/quality=*` cells. `datakit/store/harrier-all-sources-k40-q5{,-fuzzy-dedup{,-exempt16}}`
  and `datakit-mixture-3-recompute` are all in the same stub state. The only materialized store is
  `datakit/store/harrier-oss-v1-0.6b-50m-k40-q5-v1` (40 clusters x 5 qualities, the small OSS
  mixture store), plus small hashed stores (`store_0829cf8d` 29.9B tokens over 40 buckets).
- Evidence: Iris job logs for `/benfeuer/lcemix-probe`, `/benfeuer/lcemix-ls{,2,3,4,5}`;
  jobs are tagged `data-processing` and tracked to #162.
- Interpretation and limitations: exact per-cell long-token totals cannot be reproduced today,
  and any run that adopts that store cannot rebuild it without a full store build. The deletion
  also means no published `length_stats.json` survives, so the reused-statistics path is closed.
- Decision and next action: measure per-source instead, from the 292 per-source datakit
  tokenized caches listed in `experiments/datakit/hero_data_paths.json`, and express the mix over
  per-source caches plus Longmino's length buckets. Ask the coordinator whether the store should
  be rebuilt.

### 2026-12-19 22:40 UTC - Per-source long-token supply, sampled

- Question or hypothesis and reason for trying it: rank which pretraining sources actually supply
  documents above 32k/64k/128k/256k tokens, which is what a long-document-selective mix needs.
- Published source revision: `experiments/lce_mix_natural/inventory.py` in this commit.
- Command or material configuration: `python -m experiments.lce_mix_natural.inventory sources
  --shards-per-source 4 --documents-per-shard 4096`; batch CPU 16 CPU / 64GB on `cw-us-east-02a`;
  job `/benfeuer/lcemix-sources`.
- External inputs and artifact references: `s3://marin-us-east-02a/marin/datakit/tokenize/<source>_<hash>/train/*.parquet`;
  output `s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/sources/`.
- Result, including failure or restart: smoke test on three sources (1 shard x 2,000 documents)
  gave `cp/project_gutenberg` 5.1B estimated total tokens with 4.87B above 32k, 4.30B above 64k,
  2.78B above 128k and 1.10B above 256k; `cp/arxiv_papers` 0.9B total and 0.35B above 32k;
  `common_corpus/english` 104.7B estimated total with only 1.45B above 64k and nothing above 128k.
- Evidence: logs for `/benfeuer/lcemix-srcsmoke`, `/benfeuer/lcemix-sources`.
- Interpretation and limitations: the sample is a contiguous prefix of a few shards per source,
  scaled by shard count. It estimates shares, not exact totals; sources whose shards are not
  homogeneous (URL-ordered crawls, per-language subsets) carry the most error. Document lengths are
  measured on the Marin tokenizer's tokenization of the datakit cache, not on the Llama-3 counts in
  the source registry, so totals differ from `rough_token_count_b`.
- Decision and next action: use the ranked results for component shares, with the sampling caveat
  stated in the proposal.

### 2026-12-19 22:45 UTC - Surveys: natural data, synthetic sets, eval and decon coverage

- Question or hypothesis and reason for trying it: the mix needs license-clean inputs and an
  evaluation plan that can detect an improvement.
- Published source revision: same commit; surveys are in `logbooks/162-lce-mix-natural/`.
- Command or material configuration: metadata-only Hugging Face API reads plus dataset cards;
  no dataset downloads and no object listing outside the region.
- External inputs and artifact references: see the three survey files.
- Result, including failure or restart: permissively licensed natural long text on HF is almost
  entirely books. `PleIAs/English-PD@0d45147` (736,214 public-domain books, ~87k-token median) is
  the only large natural corpus whose median already exceeds 64k tokens, and it probably overlaps
  `common_corpus/english`. The non-English `PleIAs/*-PD` sets are clean and currently excluded by
  the English-only filter. Papers, legal and QA datasets cluster at 5-15k tokens. Long multi-turn
  dialogue with a clean license does not exist above ~16k tokens.
  On the synthetic side, LongAlign-10k has no data license (only its code repo is Apache-2.0),
  ChatQA2 is CC-BY-NC, LongAlpaca is CC-BY-NC, and WildLong has no published artifact; LongAlign's
  measured median is 12.6k tokens with almost nothing above 64k, so the well-known "long" SFT sets
  are mostly short. `LumiOpen/synth-long-context-SFT` is Apache-2.0 with 25.5% of rows at 128-256k
  but its card never says how the long inputs were built.
  Eval coverage: MRCR is in the catalog pinned to `openai/mrcr@f4c69fa` but with a 73,728-token
  protocol window, so bins above 64k are dropped as `group_filter` even on a 262k model. LongBench
  v2, GPQA and IMO AnswerBench exist; RULER is absent entirely; AA-LCR exists only as a
  decontamination source whose report documents are not indexed.
- Evidence: `hf-natural-long-survey.md`, `synthetic-long-instructions.md`,
  `eval-and-decon-audit.md` in this directory.
- Interpretation and limitations: length figures in the HF survey are marked measured (M),
  card-derived (C) or inferred (I); only the M entries support quantitative weighting. The
  cross-repo lane's supply numbers arrive separately and are preliminary.
- Decision and next action: build the mix from long-document selection over existing sources plus
  a small set of new license-clean books and Longmino buckets, add a procedural MRCR-style
  generator, and treat adding a >64k MRCR variant as part of the proposal rather than an
  afterthought.

## Final decision

- Selected approach and evidence: pending user approval of the proposal in
  `MIX-PROPOSAL.md` (task directory).
- Rejected alternatives and why: repeating Mochi's 4x skew (evidence above: both baselines are
  weak at 64k+); LongAlign-10k and ChatQA2 as long-context instruction data (no data license /
  non-commercial); sourcing natural 256k+ mass from new corpora (only books qualify today).
- Marin contribution PRs: none yet.
- Reproduction instructions: `python -m experiments.lce_mix_natural.inventory probe|sources`
  submitted as a batch CPU job to `cw-us-east-02a` through the `marin` hub.
- Remaining uncertainty: store rebuild decision; cross-repo license policy; whether
  `PleIAs/English-PD` survives deduplication against `common_corpus/english`; whether a synthetic
  MRCR-style generator transfers to the real MRCR distribution.

### 2026-12-19 23:05 UTC - Mix proposal drafted

- Question or hypothesis and reason for trying it: turn the three surveys and the supply
  measurement into a concrete recipe with shares, curriculum, budgets, decontamination and an
  evaluation plan.
- Published source revision: this commit.
- Command or material configuration: no compute; synthesis of the entries above.
- External inputs and artifact references: `hf-natural-long-survey.md`,
  `synthetic-long-instructions.md`, `eval-and-decon-audit.md`, issue #162 status, and the #161
  lane's schema/license report.
- Result, including failure or restart: `mix-proposal.md` proposes 55% natural long documents,
  15% cross-repo contexts, 15% synthetic long instructions and 15% short-data replay, over a
  32k/64k/128k/256k curriculum at 25/30/30/15 of the LCE budget, with 100B/200B/500B options and
  a 100B small-model diagnostic first. It lists five decisions for the user (store rebuild,
  cross-repo licensing, budget, languages, eval prerequisites).
- Evidence: `mix-proposal.md` in this directory.
- Interpretation and limitations: the shares depend on the #161 census, which is still running, and
  on the user's licensing decision. The proposal explicitly refuses to claim any gain above 64k
  until the MRCR protocol window is extended.
- Decision and next action: send the coordinator a summary and post a milestone comment; hold all
  builds pending approval.

### 2026-12-19 23:20 UTC - Surviving-copy search and user decisions on licensing and the store

- Question or hypothesis and reason for trying it: the user decided not to rebuild the 23T store and
  asked for a surviving-copy search before falling back to per-source caches, and for the cross-repo
  lane to use the pretraining license policy.
- Published source revision: this commit; probes ran from the same inventory code.
- Command or material configuration: existence probes submitted through the `marin` hub to
  `cw-us-east-08a`, `cw-rno2a` and `cw-us-east-02a`; jobs `/benfeuer/lcemix-findstore-08a`,
  `-rno2a`, `-08b`, `lcemix-herotok`, `lcemix-mochicfg`, `lcemix-ablation`.
- External inputs and artifact references: `s3://marin-us-east-08a/marin/datakit/`,
  `s3://marin-rno2a/marin/datakit/`, `s3://marin-us-east-02a/marin/datakit/hero_tok`,
  `s3://marin-us-east-02a/marin/experiments/longctx-ablation/`.
- Result, including failure or restart: no surviving hashed store on 08a, rno2a or 02a;
  `datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16` is a stub on 08a as well as 02a.
  02a `datakit/hero_tok` survives but holds sequence-packed caches (`v16384`, `v32768`, `v65536`,
  `v131072`), not `(cluster, quality)` cells, so document provenance is not recoverable from them.
  The GCS mirror was not probed. An existing `mix25` long-context ablation
  (`control` vs `lctx50`, three seeds at d512/d1024/d1536) was found under
  `experiments/longctx-ablation/`.
- Evidence: logs for the jobs above; proposal §2.2.
- Interpretation and limitations: the store is unrecoverable from this lane's access. The
  `hero_tok` caches prove what the trainer read but cannot reconstruct cell-level weights.
- Decision and next action: express the mix over per-source caches with length bands (user
  decision), use the pretraining license policy for Stack v3 in the cross-repo build (user
  decision), record the reproducibility gap in #162, and scope the three eval prerequisites without
  building them.

### 2026-12-20 00:15 UTC - Longmino tokenization approved and started; cross-repo census folded in

- Question or hypothesis and reason for trying it: the user approved tokenizing Longmino in region
  as an LCE component (decision D6), and the cross-repo lane published its full Stack v3 census.
  Both change what the proposal can commit to.
- Published source revision: this commit (`experiments/datasets/longmino_marin.py`,
  `experiments/lce_mix_natural/inventory.py`, `mix-proposal.md`).
- Command or material configuration: `python -m experiments.datasets.longmino_marin --run
  --max-concurrent 2`, submitted as batch CPU job `/benfeuer/lcemix-longmino-build` on
  `cw-us-east-02a`; five buckets, Marin tokenizer, raw pin
  `allenai/dolma3_longmino_pool@bb7828777019d4a2a0bfd81412a11395d09f705f` (license tag `odc-by`,
  verified through the HF API). Existing llama3-tokenizer handles are untouched; the Marin family
  is a separate module with version `2026.12.19`.
- External inputs and artifact references: output root
  `s3://marin-us-east-02a/marin/dolma3_longmino_marin/<bucket>/2026.12.19`; raw download artifact
  `dolma3_longmino_pool/2026.06.28`; cross-repo census report
  `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/census_full_v5/report.json`.
- Result, including failure or restart: the build is downloading the pinned dataset (22,233 shards)
  and has started the tokenize stages. Cross-repo census: under the pretraining license policy the
  addressable supply is ~28.4B tokens at 32k–64k, ~191B at 64k–128k, ~176B at 128k–256k and ~140B at
  256k–1M, with resolvability Go 76.5%, Rust 96.4%, Python 87.6%, JS/TS 79.1%; permissive-only
  falls to ~10–30B tokens.
- Evidence: logs for `/benfeuer/lcemix-longmino-build`; proposal §2.5 and §5.1.
- Interpretation and limitations: the census counts popular libraries repeatedly, so unique
  deduplicated tokens are lower; even so the 15% cross-repo share (~30B tokens at the 200B budget)
  fits inside one bucket at well under an epoch.
- Decision and next action: after the build completes, measure exact per-bucket totals above
  32k/64k/128k/256k from document offsets and fold them into the proposal's supply table.

### 2026-12-20 00:35 UTC - Per-source supply measured; supply is concentrated, not scarce

- Question or hypothesis and reason for trying it: which pretraining sources actually contain long
  documents, so the mix can select sources instead of upweighting by length over everything.
- Published source revision: `experiments/lce_mix_natural/inventory.py` in this commit.
- Command or material configuration: `python -m experiments.lce_mix_natural.inventory sources
  --shards-per-source 4 --documents-per-shard 4096`; job `/benfeuer/lcemix-sources`, batch CPU
  16 CPU / 64 GB on `cw-us-east-02a`; 1h46m.
- External inputs and artifact references: `experiments/datakit/hero_data_paths.json`;
  output `s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/sources/`. Full table archived as
  `per-source-long-supply.md`.
- Result, including failure or restart: 257 of 292 sources produced measurements, 147 with any
  supply above 32k. Estimates above 128k tokens: `institutional_books` 222B, `ghalogs/public` 147B,
  `sec-edgar` 138B, `dolma4pdfs` 133B, `swe-rebench-contree` 108B, `finepdfs` 54B, then a long tail.
  By category above 128k: "other" 485B, books 231B, code 112B, legal 4.5B, papers 0.6B, web 0.2B.
- Evidence: job logs and `per-source-long-supply.md`; proposal §2.1.
- Interpretation and limitations: this reverses the early smoke-test impression that only books
  carry long text. It also shows the sampling error plainly — `common_corpus/english` estimated
  104.7B from one shard and 221B from four — so totals are ±2x and only band shares per source are
  trustworthy.
- Decision and next action: components select these sources explicitly; papers and web enter for
  diversity only. Re-run with more shards only if a specific source's weight depends on its exact
  total.

### 2026-12-20 01:10 UTC - Longmino build progress; a new generator lane takes component C

- Question or hypothesis and reason for trying it: track the approved Longmino build and hand the
  procedural-generator implementation to the lane that was started for it.
- Published source revision: this commit.
- Command or material configuration: `iris --cluster=marin job describe /benfeuer/lcemix-longmino-build`.
- External inputs and artifact references: `dolma3_longmino_pool` is a 639B-token pool
  (card: 22.3M docs; 128k-256k 60.8B, 256k-512k 35.1B, 512k-1M 21.5B, 1M+ 26.9B).
- Result, including failure or restart: the download stage reached 4,917/22,233 shards after 51
  minutes (~22%), so the whole job will run for hours before the tokenize stages finish. A new
  OpenCode lane, `longctx-synth-gen` (`ses_d6f188b4fffeTsEH80UCRNV0pz`), now owns implementation of
  component C from `MIX-PROPOSAL.md` §5.3; I answered its four coordination questions (haystack
  source, cache registry, frozen eval manifests, Iris submission path).
- Evidence: build logs; proposal §5.1/§5.3.
- Interpretation and limitations: the raw download is the whole pool rather than the five buckets,
  because the shared `dolma3_longmino_pool` download artifact is unfiltered; it is in-region and was
  already the artifact the llama3 family references, so the alternative would have been a second
  download with a different identity.
- Decision and next action: when the build completes, run `/benfeuer/lcemix-longmino-stats`
  (`inventory.py caches`) for exact per-bucket totals above 32k/64k/128k/256k and update proposal
  §2.1; coordinate generator-family sizing with `longctx-synth-gen` rather than duplicating it.

### 2026-12-20 06:00 UTC - Four Longmino buckets built, 1M+ failed on worker preemption

- Question or hypothesis and reason for trying it: complete the approved Longmino build and measure
  the exact length bands.
- Published source revision: this commit (`experiments/datasets/longmino_marin.py`,
  `lib/marin/src/marin/experiment/data.py`).
- Command or material configuration: `python -m experiments.datasets.longmino_marin --run
  --max-concurrent 2`, job `/benfeuer/lcemix-longmino-build`, batch CPU on `cw-us-east-02a`.
- External inputs and artifact references: `s3://marin-us-east-02a/marin/dolma3_longmino_marin/`.
- Result, including failure or restart: the raw download finished (22,233 shards, ~3h45m), and four
  buckets built with records and `train/` shards: `64k-128k`, `128k-256k`, `256k-512k`, `512k-1M`.
  The job failed after 5h26m on the fifth step, `dolma3_longmino_marin/1M+_3e819810`, with
  `ZephyrWorkerError: Worker job terminated permanently (all retries exhausted)`. The logs show
  shards 72 and 53 requeued six times for worker heartbeat/preemption before that, so the fanout's
  worker job died of infra churn rather than a single shard exhausting its retries.
- Evidence: job logs; bucket listings with `.artifact.json` and `train/`.
- Interpretation and limitations: the 1M+ bucket holds single documents of millions of tokens, which
  is exactly where the default 10 GiB tokenize worker and 16,384-record flush batch are weakest. I
  added optional `worker_resources`/`levanter_batch_size` passthroughs to
  `marin.experiment.data.tokenized()` (defaults untouched, so the four finished buckets keep their
  fingerprints) and gave the 1M+ bucket 48 GiB workers with a 128-record batch.
- Decision and next action: rebuild only `1M+` as `/benfeuer/lcemix-longmino-build2`. The rebuild is
  prepared but **not submitted**: the rhizome binding for this session dropped mid-run, and the
  program rules require registering a root with the coordinator before waiting on it. Next live turn
  registers and submits it, then runs the stats job.

### 2026-12-20 06:45 UTC - Longmino complete: OOM cause confirmed, 1M+ rebuilt, exact bands measured

- Question or hypothesis and reason for trying it: the coordinator asked for the OOM cause, a lossless
  1M+ rerun, and the exact length bands; also to apply the 21:40 addendum.
- Published source revision: this commit.
- Command or material configuration: rebuild `python -m experiments.datasets.longmino_marin --run
  --only 1M+ --max-concurrent 1` as `/benfeuer/lcemix-longmino-build2` (32 GiB workers, flush batch 8,
  batch CPU, cw-us-east-02a); stats `python -m experiments.lce_mix_natural.inventory caches --cases
  experiments/lce_mix_natural/longmino_caches.json` as `/benfeuer/lcemix-longmino-stats`.
- External inputs and artifact references: `s3://marin-us-east-02a/marin/dolma3_longmino_marin/`;
  stats under `s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/caches/`.
- Result, including failure or restart: the cause was **OOM**, confirmed from k8s container events:
  worker 12 of the 1M+ fanout was `OOMKilled` on attempts 0-8 (nine times) before
  `JobFinalizedTaskKilled` (failures=11, limit=10). The worker log shows 1,745,939 mean tokens per
  document with a 16,384-record flush batch, i.e. ~200M tokens (~7 GB) buffered inside a 10 GiB
  limit. The rebuild finished in 7m35s with no OOM, losslessly. Exact measured supply:
  64k-128k 539,110 docs / 48.7B tokens (48.0B >64k); 128k-256k 206,251 / 35.4B (34.6B >128k);
  256k-512k 57,205 / 19.7B (19.3B >256k); 512k-1M 18,986 / 13.0B; 1M+ 6,410 / 11.3B. Totals:
  128.1B tokens, 827,962 docs, 126.6B above 64k, 78.6B above 128k, 43.6B above 256k.
- Evidence: job logs, `iris task events` OOMKilled records, cache summary markdown.
- Interpretation and limitations: the measured totals are ~54% of the dataset card's 239.9B / ~1.53M
  docs for the same five buckets, while the download (22,233 files) and per-bucket file counts match
  the remote tree exactly. Either the card counts the pool before its own filtering, or our tokenize
  drops documents. Unresolved, recorded in the proposal as a risk and as the next check.
- Decision and next action: size the mix against the measured caches; verify with a raw-shard document
  count before weighting. Addendum 21:40 applied: component C family weights chosen
  (0.40/0.15/0.15/0.15/0.15), smoke run cited, haystacks point at Longmino for >=256k, AA-LCR document
  availability corrected in the audit.

### 2026-12-20 08:10 UTC - Raw-shard audit: the card counts a pre-filter pool, our tokenize is faithful

- Question or hypothesis and reason for trying it: the coordinator required the 46% shortfall against
  the dataset card (128.1B measured vs 239.9B) to be explained before the mix is final, and asked
  whether our tokenize drops documents or the card counts a pre-filter pool.
- Published source revision: this commit (`experiments/lce_mix_natural/longmino_audit.py`).
- Command or material configuration: `/benfeuer/lcemix-raw-audit`, three passes: 3 shards/bucket, then
  12 shards/bucket with per-shard detail, then `--exact` over every shard of `512k-1M` and `1M+`.
  Batch CPU, cw-us-east-02a; tokenizer `marin-community/marin-tokenizer`, chunk ceiling imported from
  `marin.processing.tokenize._core.MAX_TOKENS_PER_RECORD`.
- External inputs and artifact references: `s3://marin-us-east-02a/marin/dolma3_longmino_pool/data/*-2eXX/*.jsonl.zst`;
  outputs under `s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/raw_audit/`.
- Result, including failure or restart: 12-shard cache/raw ratios 1.04 / 0.93 / 1.10 / 1.56 / 2.79
  (documents) for 64k-128k / 128k-256k / 256k-512k / 512k-1M / 1M+, with zero empty texts and zero
  parse errors everywhere. The exact pass over every shard: `512k-1M` 1,784 shards -> 18,986 raw docs
  and 18,986 cache docs (1.0000); `1M+` 627 shards -> 6,408 raw vs 6,410 cache (1.0003). Cache is the
  raw corpus. Card documents for those buckets are 30,200 and 12,200 (raw/card 0.629 and 0.525).
- Evidence: `raw_audit/SUMMARY.md`, `raw_audit/exact_counts.json`, `raw_audit/EXACT.md`.
- Interpretation and limitations: one earlier pass failed on `io.UnsupportedOperation` iterating the
  zstd stream reader; the fix reads the stream in 8 MiB blocks and splits lines manually. The 2-document
  excess in the 1M+ cache is a boundary artifact of line counting, not a filter. Conclusion: the release
  holds ~half the card's per-bucket totals because the card sums a pre-filter pool; nothing in the
  tokenize path drops documents, so no rebuild is needed.
- Decision and next action: MIX-PROPOSAL 2.1 and the risk table record the resolution with this table as
  evidence; mix shares stay sized against the measured caches (126.6B/78.6B/43.6B above 64k/128k/256k).

### 2026-12-20 09:00 UTC - Final 200B mix: D3/D4 decided, code raised to 30%, synthetic budget computed

- Question or hypothesis and reason for trying it: the user fixed the budget at 200B, opened all
  languages, asked for a clearly larger code share than Snowball/Mochi, and kept component C at 15%
  with the existing family weights. The proposal had to become a single final table with tokens,
  bands, sources and licenses, plus a generation budget and a cross-repo sizing figure.
- Published source revision: this commit (`mix-proposal.md`).
- Command or material configuration: no compute; arithmetic over the measured supplies in §2.1 and the
  cross-repo pilot's ~297k tokens per context.
- External inputs and artifact references: Longmino caches (measured), cross-repo census and pilot,
  generator smoke run (`lcsynth/smoke-2026.12.19c`).
- Result, including failure or restart: final mix is 45% natural long prose (90B), 15% natural long
  code (30B), 15% cross-repo code contexts (30B), 15% synthetic (30B), 10% short replay (20B). Code is
  30% of the mix in every band (60B total), roughly triple the long-code emphasis of the prior LCE
  stages. Multilingual is 22.5B (11.3%) inside component A. Bands 32k/64k/128k/256k take 50/60/60/30B.
  Component C is 30B tokens ≈ 280,374 samples at the smoke's ~107k tokens/sample, split by family
  12.0/4.5/4.5/4.5/4.5B and by band 5/9/10/6B. Cross-repo Phase 2 must deliver 30B tokens ≈ 101k
  contexts (~297k tokens each), staged 1B then 29B.
- Evidence: `mix-proposal.md` §3 (final table), §4 (budget), §5.2 (cross-repo sizing), §5.3 (family
  weights and generation budget), §9 (D3/D4 decided).
- Interpretation and limitations: the generation wall-clock table is expressed per core-hour at
  1,000/2,000/5,000 tokens/s and must be recalibrated from the smoke run's measured rate; the
  multilingual share is a first-run choice because the eval suite is English-only; the code share
  assumes the pretraining license policy holds for both code components.
- Decision and next action: publish the table, report to the coordinator, and wait for approval before
  any build or training launch.

### 2026-12-22 22:00 UTC - 200B data build: A, B1, B2, C and Longmino are built; D is mid-pass; manifest publication pending

- Question or hypothesis and reason for trying it: the coordinator directed the 200B mix that the user
  decided on 2026-12-20 to be built as data (no training). The open question was whether the supplies
  the plan assumed would actually materialise as band caches at 32k/64k/128k/256k, and at what cost in
  cluster time.
- Published source revision: Marin branch `lce-mix-natural`, `af49268a0e9` (`mix.py preflight`) on top
  of `5049bfecefb` (AA-LCR name matching); the band builder and `mix.py` were landed earlier in this
  branch.
- Command or material configuration: in-region BATCH CPU on `cw-us-east-02a`, 48 zephyr workers per build job, `mix.py` statistics from `build_band_cache.py --plan`.
  Jobs: `lcemix-build-a0`/`a1` (A band 0), `lcemix-build-b10`/`b11` (B1, stride halves),
  `lcemix-build-d0` (D), `lcemix-b2tok`, `lcemix-ctok-{32k,64k,128k,256k}`, `lcemix-cutpreflight`.
- External inputs and artifact references: hero tokenized caches under
  `s3://marin-us-east-02a/marin/datakit/tokenize/`; Longmino buckets under
  `dolma3_longmino_marin/<bucket>/2026.12.19/train`; crossrepo `prod_v1` + `prod_v1_topup`; C from
  `lcsynth/component-c-2026.12.22`. Outputs under `s3://marin-us-east-02a/marin/lcemix/caches/{a,b1,b2,c,d}/`.
- Result, including failure or restart: A done (`a0` 15:38, `a1` 15:58 UTC). B1 done: `b11` 13:05,
  `b10` 19:31:46, 14 cells each; the 32k band cells alone carry 441,066 rows from
  `eai-taxonomy-code-w-dclm` and 88,822 from `swe-rebench-contree`. B2 done at 11:47 with 207,155
  documents. C done from its own lane: 393,001 samples / 30.306B tokens, 0 decon hits. D at 19:18 had
  4/19 sources built (institutional_books 1,832 shards/43.5 min; dolma4pdfs 8,683/4h12m; finepdfs
  9,244/2h52m; sec-edgar 923/47 min), 7,322 shards left at a measured 40.2 shards/min.
- Evidence: build-step lines in each job's coordinator log (`built {...'rows': N...'shards': N}`); the
  per-cut existence check in `/benfeuer/lcemix-cutpreflight` (87 cuts, 73 present, and the only 14
  missing were exactly the not-yet-started D-replay cuts).
- Interpretation and limitations: the replay component is expensive because it must read every shard of
  19 sources to keep <=32k documents; B1's cost is a design cost — the 5,872-shard
  `eai-taxonomy-code-w-dclm` source is read once per band, ~6h20m of reading for ~1h40m of unique data,
  and one pass emitting four bands would have avoided it. Measured supply is not yet token parity: that
  needs `mix.py stats`, which is blocked.
- Decision and next action: let D finish rather than restart (a one-pass builder would cost more than
  the remaining 26 minutes of b10 and would lose 8h34m of D reading); then run `lcemix-stats` for
  `length_stats.json`, `data.json`, `data-262k.json` and the parity table. Publication was pending at 19:50 UTC. Recorded gaps: A's 22.5B multilingual share unsourced, D is a structural substitution, and the
  §6.2 step-2 decon scan over the LCE components is not run.

### 2026-12-22 23:32 UTC - Manifests published: 199.99B of 200B, and the one cut that runs seven times

- Question or hypothesis and reason for trying it: the approved mix had to stop being a plan. The question
  was whether the caches the build produced land on the decided shares, and which supplies are thin enough
  to change a training run's behaviour.
- Published source revision: `lce-mix-natural` at `3d2e5cbff27` (band-builder single-source glob fix);
  `mix.py` stats/preflight modes as committed earlier in the branch.
- Command or material configuration: `/benfeuer/lcemix-stats` (16 CPU / 64 GB, batch, `mix.py stats`), then
  `/benfeuer/lcemix-mixman` (`mix.py plan`) for the parity table. Both in-region on `cw-us-east-02a`.
- External inputs and artifact references: `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22/`
  (`length_stats.json`, `data.json`, `data-262k.json`, `mix/SUMMARY.md`); per-cut table in
  `mix-parity-2026-12-22.md`.
- Result, including failure or restart: planned totals A 90.01B / B1 29.99B / B2 30.00B / C 30.00B /
  D 19.99B = 199.99B; stages 49.99 / 60.00 / 60.01 / 29.99 against the 50/60/60/30 curriculum. Supply
  measured 382.37B overall. The mix has exactly one build warning: `crossrepo_prod_v1_topup__32k` at
  **6.90 passes** (0.87B supply vs a 6.0B target). B2's 128k cut is 1.47 passes. Multilingual planned is
  0.00B against 22.5B.
- Evidence: `mix/SUMMARY.md` and `mix-parity-2026-12-22.md` (144 cut-stage rows), plus the mixman log.
- Interpretation and limitations: the 6.90-pass cut is not corruption — the same short cross-repo contexts
  are sampled about seven times because the (32,768, 65,536] population is under 1B tokens. It is a
  diversity risk for S0 and a decision for the user: cap the cut or ask #161 for a short-context topup.
  A, B1 and D have 0.47 / 0.37 / 0.40 passes of headroom, so a 300B or 400B budget needs new caches only
  in C and B2's short band.
- Decision and next action: publish the manifests as the deliverable; record the B2 32k warning, the
  multilingual gap and the unrun mix-level decon scan in STATUS rather than papering over them. No
  training launch.

### 2026-12-23 02:00 UTC - r2: the B2 band top-up removes the seven-pass cut and leaves the 128k cut 0.67B short

- Question or hypothesis and reason for trying it: r1 measured B2's 32k stage at 6.90 passes and its 128k
  stage at 1.47. The user rejected resampling that short band, so #161 built a fresh top-up; the question
  was whether fresh contexts, added as disjoint cuts, bring every B2 stage to one pass or less without
  touching the decided band shares.
- Published source revision: Marin branch `lce-mix-natural` at `63b0ec1565c` (three extra B2 cuts from a
  second cache; `mix.py` target re-split by measured supply).
- Command or material configuration: in-region BATCH CPU on `cw-us-east-02a`, no job timeouts:
  `lcemix-b2tok-band` (`build_caches.py crossrepo` over `prod_v1_band_topup/data/{32k-64k,128k-256k}/*.parquet`),
  `lcemix-bandcheck` (read-only band distribution of the new cache), `lcemix-stats-r2` (`mix.py stats`),
  `lcemix-mixman-r2` (`mix.py plan`).
- External inputs and artifact references: `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup/`;
  cache `s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_band_topup@2026.12.22`; published
  `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r2/` (`length_stats.json`, `data.json`,
  `data-262k.json`, `mix/SUMMARY.md`).
- Result, including failure or restart: the top-up cache holds 143,502 documents and 8.446B tokens (the two
  source directories tokenized completely: 127,316 + 16,186). B2 by stage: 32k supply 0.87 → 6.21B and
  passes 6.90 → 0.97; 64k unchanged at 0.55; 128k supply 6.81 → 9.33B and passes 1.47 → 1.07; 256k supply
  6.86 → 9.39B and passes 0.73 → 0.53. One submission failed before running (`lcemix-mixman-r2` without
  `--enable-extra-resources`); resubmitted, no data effect.
- Evidence: `mix-parity-2026-12-22-r2.md` (147 cut-stage rows), `mix/SUMMARY.md`, the `lcemix-bandcheck`
  line `{"documents": 143502, "total": 8445797089, "tokens_above": {"32768": 8129393218, "65536": 2789529022,
  "131072": 2530081806, "262144": 8243428}}`.
- Interpretation and limitations: the 32k warning is genuinely gone. The 128k cut stays above one pass by
  7% because the top-up measures ~28% below the lane's own figures (7.19B → 5.34B; ≥3.5B → 2.52B), so
  contexts they labelled 128k sit just under our 131,072-token threshold: 0.26B land in (65,536, 131,072]
  and 0.32B below 32,768, where no cut wants them. Planned tokens are unchanged (199.99B; stages 49.99 /
  60.00 / 60.01 / 29.99), so this is a supply fact, not a weight change. The alternative fixes were both
  rejected: capping the cut dilutes the cross-repo signal the component exists for, and reading shorter
  contexts at the 128k stage would blur the band the component is defined by.
- Decision and next action: publish r2 as the mix of record; request about 0.7B more unique
  (131,072, 262,144] tokens from #161 to bring the last stage to one pass; keep the 22.5B multilingual gap
  and the unrun mix-level decon scan recorded rather than papered over. No training launch.

### 2026-12-23 04:45 UTC - r3: the second B2 top-up brings every cut to one pass or less, and corpus v8 seals

- Question or hypothesis and reason for trying it: r2 closed B2's 32k stage to 0.97 passes but left its
  128k stage at 1.07, 0.67B short of the 10.0B target. #161 then published a second top-up (`v5`,
  1.156B measured Marin tokens, 5,803 contexts, all in (131,072, 262,144]). The question was whether
  adding it as disjoint cuts alone brings the whole mix to one pass or less, with the decided shares
  untouched.
- Published source revision: Marin branch `lce-mix-natural` (two extra B2 cuts from the third cross-repo
  cache; `mix.py` target re-split by measured supply, output prefix r3).
- Command or material configuration: in-region BATCH CPU on `cw-us-east-02a`, every submission
  `--no-wait` and no job timeouts: `lcemix-b2tok-v5` (`build_caches.py crossrepo` over
  `prod_v1_band_topup_v5/data/128k-256k/*.parquet`), `lcemix-stats-r3` (`mix.py stats`),
  `lcemix-mixman-r3` (`mix.py plan`), `lcemix-decon-v8-seal` (`prepare_eval_corpus.py` with the
  read-only gated-dataset secret reference and `--secret-behavior isolate`).
- External inputs and artifact references: `s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/prod_v1_band_topup_v5/`;
  cache `s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_band_topup_v5@2026.12.22`;
  published `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r3/`.
- Result, including failure or restart: the v5 cache tokenized completely (5,803 documents, 96 input
  files, 4 min 53 s), and `lcemix-stats-r3` measured 92 cuts / 149 cut-stage rows in 5 min 13 s. B2 by
  stage: 32k 0.97 (unchanged), 64k 0.55 (unchanged), 128k supply 9.33 → 10.49B and passes 1.07 → 0.95,
  256k supply 9.39 → 10.55B and passes 0.53 → 0.47. Component totals are unchanged: A 90.01B, B1
  29.99B, B2 30.00B, C 30.00B, D 19.99B = 199.99B; stages 49.99 / 60.00 / 60.00 / 29.99.
- Evidence: `mix-parity-2026-12-22-r3.md` (149 rows), `mix/SUMMARY.md`, and the `lcemix-mixman-r3` log
  read back from the published `length_stats.json`.
- Interpretation and limitations: the highest pass count in the mix is now 0.97 (B2's 32k cut and all
  five C cuts), so r3 has no supply warning at all. Because the planned tokens did not move, r3 is a
  supply fix, not a policy change. Two gaps survive from r1: the 22.5B multilingual share is still
  0.00B (the A band plan predates the `finepdfs` language subsets), and the mix-level decon scan over
  the components has not been run, so A, B1, B2 and D are unmeasured against the eval corpus.
- Decision and next action: r3 is the mix of record; publish it and report parity. The corpus v8 seal
  runs as a separate in-region job so the decontamination corpus finally carries the full required
  suite. No training launch.

### 2026-12-23 05:15 UTC - Eval corpus v8 is sealed: AA complete, uncheatable complete, lm-eval complete_with_failures

- Question or hypothesis and reason for trying it: the mix-level decontamination step needs a sealed
  eval corpus, and `aa-index-v4.1.1-v8` could not be sealed without the gated GPQA records that
  `leaderboard_gpqa` reads. The question was whether an in-region job can seal all three levels end to end.
- Published source revision: Marin branch `lce-mix-natural` at `ee20bbb0b5d`.
- Command or material configuration: in-region BATCH CPU on `cw-us-east-02a`, `--no-wait`, no timeout:
  `/benfeuer/lcemix-decon-v8-seal2` (`prepare_eval_corpus.py`, 8 CPU / 64 GB, CPU and lm-eval extras), then
  the read-only `/benfeuer/lcemix-decon-v8-check` (prints each manifest's status and corpus version).
- External inputs and artifact references: `s3://marin-us-east-02a/marin/datakit/decontam/evals/aa-index-v4.1.1-v8/`
  (`_manifest.json`, `aa/_manifest.json`, `uncheatable/_manifest.json`, `lmh/_manifest.json`).
- Result, including failure or restart: the first attempt (`lcemix-decon-v8-seal`, 4 CPU / 32 GB) ran
  23 min 56 s and was recorded failed with `exit=0 failures=1` and no traceback or memory sample,
  after it had already sealed the AA (11/11) and uncheatable (7/7) manifests and written 546 lm-eval
  tasks. The resumption finished the remaining lm-eval tasks in 20 min 26 s: 254 staged, 558 already
  present, 116 failures. Verified statuses: AA `complete`, uncheatable `complete`, lm-eval
  `complete_with_failures`, top-level manifest present with corpus version `aa-index-v4.1.1-v8`.
- Evidence: the `lcemix-decon-v8-check` lines naming each manifest with its status; the `lmh summary`
  line "254 succeeded, 558 skipped (existing), 116 failed".
- Interpretation and limitations: `complete_with_failures` is the expected shape here, not a partial
  corpus — the 116 failures are all tasks the loader lists as best-effort (IFEval and
  `leaderboard_ifeval` on a missing `langdetect`, logiqa-style loading scripts, `include_base_44`, and
  bare-name HF ids such as `truthful_qa`), and the script refuses to seal when a *required* task is
  incomplete, so its success is the assertion that all 223 required tasks have artifacts. The
  first attempt's failure is recorded as an infrastructure-level task death rather than a data
  problem: same script, same inputs, only the memory request changed.
- Decision and next action: the sealed v8 corpus is the input the mix-level decon scan was missing, so
  that scan is now implementable as a binding over the flat band caches plus this corpus. The mix of
  record remains r3. No training launch.

### 2026-12-23 18:55 UTC — r4 build and 262K continuation preparation

- Question: can the natural long-context mix reach the 22.5B multilingual target and be screened against the sealed v8 evaluation corpus before a controlled continuation from Snowball step 157,000?
- Method: the r4 cache scan decodes the original Marin token IDs, partitions each original shard into contiguous batches of up to 4M tokens, and persists a completion marker per batch. The original shard-level scan artifacts feed the existing score, mark, and drop stages. The final cache ledger includes only completed, retained records. All data work runs in CoreWeave us-east-02a.
- Source: `adce350b581` (batch scan split), `6bb85b61e1b` (mark-file and shard delivery correctness), `f50ed57e81b` (fixed-length manifest verification and multilingual quota allocation). The inventory completed all 18 finepdfs languages after resolving the normalized text artifact's `outputs/main` path. The separate language builds select a deterministic subset of shards, tokenize each selected shard once, and emit all four length bands. A first set of language roots failed before processing data because actor names contained a path separator; the replacement set uses language codes. No counts or hit rates are available until the builds and scans finish.
- Decision: adopt the #13740 continuation from the pinned Snowball step-157,000 export. The fixed protocol is 1,000 updates, batch size 256, sequence length 262,144, attention scale 1.75, and 16 H100 nodes with eight H100s per node. Placement is us-east-02a, where r4 resides. The source revision for the preset is `766ade8b608`; its dry run and training submission depend on the measured r4 manifest and complete decontamination reports. The 67.1B positions measure further long-context training from an already-extended checkpoint. Compare the final checkpoint with the start using MRCR by length bucket, RULER, LongBench v2, AA-LCR, and reasoning/length-stop guards.

### 2026-12-23 19:31 UTC — bounded locator recovery and scan launch

- The original key-table build completed candidate windows and counted reference samples for 86 caches, then exceeded its 16 GiB worker memory limit during locator construction. The recovery reuses those chosen keys and emits durable 64-item batches, merging the exact eval-wide shared-prefix and shared-suffix bounds. The recovered work completed all 854 item files with peak worker memory 6.42 GB; the final locator table has 1,856,137 rows for 1,572,479 keyed items (1.05 GB compressed). A regression test compares the batch construction to the original eval-wide implementation.
- Source: `5b3b76b37e2` (bounded recovery), `4b3ba5a934b` (retained row and mark count validation), `0fb8e040821` (descriptor path resolution). The recovered locators were published at `s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4/keys-bounded/recovered-locators/`. All 18 finepdfs language builds completed. In-region batch scans were submitted as 18 ordinary component slices plus 18 separate multilingual language slices against the same corpus. Their progress is still underway; drop counts and r4 parity will be recorded after completion.

### 2026-12-23 19:51 UTC — CPU scoring throughput and paired evaluation design

- At 19:50 UTC, the first Longmino scan had completed 734/1,173 batches on A-0 and 662/1,160 on A-3, about 0.8 batches/s per slice with 12 live workers. B1-0, B2-0, natural-language and synthetic cuts had reached scoring. For B1-0's first cache the scan generated 4,483 pairs over 56 pair files. The original CPU policy grouped 16 files per task and selected one worker. Its first group of 1,303 pairs had been running for over 12 minutes. The Polish 32k cache generated 11,132 pairs, and C-0 document QA 128k generated 42,941 pairs split between two workers. Profiling showed the encoder executing model forward calls, with 64 default intra-op threads despite an eight-CPU worker request.
- Source `ef8076ce2c9` prepares smaller score tasks (one pair file and one worker per roughly 500 pairs up to 16, eight intra-op threads). The same two encoders and 0.6 cutoff apply. A focused test exercises both old and new grouping. `/benfeuer/lcemix-score-perf` measures throughput and cutoff agreement on 128 persisted pairs in-region. The 36 decontamination roots are still running on the original configuration.
- Source `463d7e509dd` defines an exact paired evaluation campaign: original step 157,000 and final step 158,000, both with the pinned Marin tokenizer, training chat template, 262,144-token serving context, and eight H100s using expert parallelism. The same ten curated selections cover MRCR 32k/65k/128k/256k, RULER 202k/256k, LongBench v2, AA-LCR, GPQA Diamond, and IMO AnswerBench. The start checkpoint's regional mirror was verified to contain the Grug MoE configuration with 262,144 positions. `/benfeuer/lcemix-eval-plan` checks both configurations without inference. Actual evaluation follows training.

### 2026-12-23 20:08 UTC — switched score stage to production H100 encoder workers

- The CPU benchmark scored 128 persisted pairs at 1.676 pairs/s with eight threads, 3.212 with 64, then 1.645 with eight. Maximum absolute score difference was 4.47e-8 and all cutoff decisions agreed. In-region canonical receipts at 20:04 UTC showed 5,747,148 candidate pairs across the currently scanned caches, with 25,258 scored (0.44%). A accounted for 5,326,632 pairs from 22 of its 88 caches. The uncompleted scans mean this is a lower bound on total scoring work.
- Decision: use the production H100 scoring implementation in us-east-02a at batch priority. Source `ce0982d4f8d` selects the device-specific worker configuration; source `88189686421` overlaps the next cache's scan with the previous cache's score, mark and delivery. The original 36 roots had all reached scoring. They were cancelled after authorization, then their exact slices were resumed in 36 `lcemix-decon-*-gpu` roots at 20:07–20:08 UTC, preserving all completed scan, score and delivery artifacts. Each scoring worker requests one H100; up to four per slice/current cache, depending on the measured pair count. The scan/mark/drop workers remain regional CPUs. The production score rate is about 425 pairs/s per H100, or 3.76 H100-hours for the observed pairs alone.
- `/benfeuer/lcemix-eval-plan-r2` resolved both paired evaluation configurations at 19:54:30 UTC. This confirms the exact checkpoint locations, ten selected curated protocols, 262K serving window and eight-H100 geometry. Actual inference awaits the continuation.

### 2026-12-23 20:55 UTC — C finalized, multilingual stragglers recovered

- Component C's two slices completed the 20 synthetic caches. The finalization job `/benfeuer/lcemix-decon-final-c` reconciled 393,001 scanned documents, 301,912 candidate pairs, zero marked documents and zero shards with hits. All 957 delivered shards were consolidated into the r4 cache ledgers. Report: `s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4/final-C/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fdecon%2F2026.12.23-r4%2Ffinal-C%2Freport.json)).
- Thirteen of eighteen multilingual slices had succeeded by 20:41 UTC, with 331,143 scanned documents, 380,636 candidate pairs and seven removals. The other five had complete scans, but their retried score coordinators had no live worker group; the existing workers were terminal. After terminating the stale coordinator children and finding the parent drivers still stuck, the five affected parent roots were checkpoint-resumed. By 21:00 UTC all five replacement roots had active score workers on the same persisted pairs. [Operational incident](https://marina.oa.dev/echo/wiki/1189).
- The regional progress inventory at 20:39 UTC measured exact source ledger tokens and estimated unfinished decode tasks from the per-shard token counts, with partial shard progress excluded. A's slowest slice had about 6,281 estimated remaining tasks / 18.15B tokens, and D's about 13,907 estimated remaining tasks / 24.94B tokens. Observed scan rates around 0.9 tasks/s for A and 2.1 tasks/s for D imply about two more hours of scan work at those rates, with GPU scoring and cache delivery overlapping it. B2 was scanning its final cache. C and the language caches had finished the scans.


### 2026-12-23 21:23 UTC — B2 and multilingual supply verified after decontamination

- B2's two slices and finalizer reconciled 150 shards from the three cross-repo caches, 356,460 scanned documents, 938,329 candidate pairs, and 197 removals across 100 shards. The stage supply check read back the retained token ledgers. All four cut targets remain within the available unique tokens.
  
  | Stage | Retained supply (B tokens) | Target (B tokens) | Passes |
  |---|---:|---:|---:|
  | 32k | 6.2116 | 6 | 0.965930 |
  | 64k | 16.4966 | 9 | 0.545567 |
  | 128k | 10.4762 | 10 | 0.954546 |
  | 256k | 10.5367 | 5 | 0.474533 |

  Report: `s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4/final-B2/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fdecon%2F2026.12.23-r4%2Ffinal-B2%2Freport.json)). Evidence: [retained supply check](https://github.com/marin-community/marin-logbooks/issues/162#issuecomment-8009165261).
- All 18 multilingual slices succeeded, including the five checkpoint resumptions. The regional supply check reconciled all 72 language-band ledgers: 467,109 scanned documents, 674,891 candidate pairs, 16 removals, 467,093 retained documents and 45,389,867,263 retained Marin tokens. Each band has enough unique tokens to support its share of the 22.5B target.

  | Stage | Retained supply (B tokens) | Quota (B tokens) | Retained docs |
  |---|---:|---:|---:|
  | 32k | 11.9480 | 5.0 | 263,675 |
  | 64k | 11.2305 | 6.0 | 124,361 |
  | 128k | 9.7169 | 7.0 | 54,114 |
  | 256k | 12.4945 | 4.5 | 24,943 |

  Evidence: [72-ledger parity check](https://github.com/marin-community/marin-logbooks/issues/162#issuecomment-8009376526).
- Next: finish the fourteen ordinary slices (A: eight; B1: four; D: two), finalize their caches, measure the complete r4 manifest, and dry-plan and submit the approved Snowball continuation.


### 2026-12-23 21:45 UTC — remaining scan and scoring backlog

- The 21:31 regional inventory (canonical shard receipts and exact source ledgers) showed A with 3,565–3,612 estimated decode batches remaining per ordinary slice (7.82–7.91B tokens per slice), D with 6,398–6,405 (8.776B tokens per slice), and B1 with 1,160 (4.146B tokens) only on slice 1. Estimates count entire shards lacking a canonical receipt, including completed individual batches awaiting the end-of-cache merge. At 21:34, A0/A3 were already 1,925/1,996 and 1,965/1,992 through their active cache scans, at 2.0–2.2 batches/s. D0/D1 had completed 2,574/4,622 and 2,604/4,622 at 2.3–2.4 batches/s.
- The separate receipt inventory measured 23,807,397 canonical candidate pairs and 13,035,144 scored for A at 21:37; 2,040,855 and 2,012,184 for B1 at 21:39; and 4,397,070 and 2,810,091 for D at 21:40. For A, 7.42M of the pending pairs come from Longmino 64–128k, and 2.79M from the partially scanned 32k PDF cache. These are partial totals until all canonical receipts exist.
- B1 slice 1's shared CPU worker group exceeded its cumulative failure limit (11 failures and 30 preemptions). The failed root resumed at 21:40 with the same slice identity, preserving scan, score and delivery receipts. B1 slice 2 completed at 21:45. At that time 23 of 36 slice slots had succeeded; 13 remain before final component consolidation and manifest publication.


### 2026-12-23 21:59 UTC — all A and D scan receipts present

- A third regional ledger inventory (`/benfeuer/lcemix-r4-progress-inventory-r3`) reconciled all 23,389 ordinary A source shards and all 27,787 D shards against canonical scan receipts. Their per-slice remaining shard, token and estimated batch counts are all zero. B1 slice 1 alone has remaining scan work (240 source shards, 4.146B tokens, approximately 1,160 decode batches). All other B1 scans, both B2 and C components, and all 18 multilingual language scans are complete. Scoring, marking and delivery remain in flight.
- A6's preempted score pool had 3/4 groups complete and no live workers for 22 minutes. The exact slice resumed from durable receipts and restored one worker for the single missing score group, which completed before the next score cache began. [Incident](https://marina.oa.dev/echo/wiki/1190). B1-3's retried score coordinator and B1-1's retried shared CPU coordinator were both stuck with no live workers and terminal child pools ([previous incident](https://marina.oa.dev/echo/wiki/1189)). Both exact slices resumed from receipts.
- Two of four B1 slices have final reports (554,037 scanned documents, 1,030,489 candidate pairs, 497 removals, 10,464 shards). The other two are running through their recovered stage pipelines. Total completed slices: 24/36. A, B1 and D finalizers and the complete r4 parity still await the remaining stage outputs.


### 2026-12-23 22:18 UTC — score backlog and one-document B1 scan recovery

- The third score receipt inventory measured all 88 A caches (ordinary and multilingual), 25,665 shards, 2,683,038 scanned documents and 28,255,622 candidate pairs. 19,295,411 pairs were scored at 22:10 UTC. The remaining pairs were concentrated in the two 32k PDF caches (7.16M) and the Longmino 64–128k cache (1.52M). D's 19 caches covered 27,787 shards and 15,904,318 scanned documents, with 7,485,082 candidate pairs, 3,563,252 scored at 22:14 UTC, and 3,921,830 unscored. B1's canonical receipts then covered 20,677 of 20,917 source shards, with all 2,040,855 known candidate pairs scored.
- B1-3 checkpoint resume succeeded at 22:04 UTC (272,131 docs, 510,157 pairs, 232 removals). Three B1 slices now have complete reports accounting for 826,168 docs, 1,540,646 pairs, and 729 removals.
- B1-1's shared scan pool repeatedly failed on the same 256k+ stage work item while its other 439 batches had durable receipts. A regional batch probe found exactly one missing marker for `swe-rebench-contree` shard `part-00117-of-00318`, batch 1 of 7, rows [1,2). The original worker memory allocation was 16GB. After terminating the exact affected root, the single missing batch was run with 8 CPUs and 64GB using the identical scan function, keys, input bounds and output paths. It completed in 65 seconds of computation and emitted one candidate record (316,462,393 decoded characters), ten candidate pairs and the normal completion marker. The regular slice resumed at 22:18 UTC to merge the receipts, score and deliver using the same thresholds. 


### 2026-12-23 22:41 UTC — B1 natural-code caches finalized

- B1-1 completed after the single-batch repair, with 275,659 scanned documents, 508,506 candidate pairs and 237 removals. All 36 slice scans are complete.
- Regional finalization job `/benfeuer/lcemix-decon-final-b1` verified the ledger and delivery counts across all 28 B1 caches. The four slice reports cover 20,917 source shards, 1,101,827 scanned documents, 2,049,152 candidate pairs and 966 removals (0.0877%). The reconciled report counts 908 shards with hits. Report: `s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4/final-B1/report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fdecon%2F2026.12.23-r4%2Ffinal-B1%2Freport.json)).
- The C, B2 and B1 component finalizers succeeded. The remaining ten slices (ordinary A and D) have complete scans and are draining scores, marking, and delivery. After their finalizers, measure the r4 curriculum and fixed 262K manifest and dry-plan the approved training continuation.


### 2026-12-23 23:51 UTC — all r4 decontamination ledgers reconciled

All 36 slice reports and five component finalizers completed. A5 recovered one unscored file (338 pairs) from its persisted checkpoint after a score-future failure. A6's recovered score pools completed Longmino and both PDF caches. The last A6 slice report was complete at 23:47 UTC; the A finalizer succeeded at 23:50:48. D finalized at 23:42:48.

| Component | Caches | Source shards | Scanned docs | Candidate pairs | Removed docs | Hit shards |
|---|---:|---:|---:|---:|---:|---:|
| A, including multilingual | 88 | 25,665 | 2,683,038 | 28,255,622 | 2,369 | 1,498 |
| B1 | 28 | 20,917 | 1,101,827 | 2,049,152 | 966 | 908 |
| B2 | 3 | 150 | 356,460 | 938,329 | 197 | 100 |
| C | 20 | 957 | 393,001 | 301,912 | 0 | 0 |
| D | 19 | 27,787 | 15,904,318 | 7,485,082 | 1,736 | 1,652 |
| **Total** | **158** | **75,476** | **20,438,644** | **39,030,097** | **5,268** | **4,158** |

The overall document removal rate is 0.0258%. The 18 multilingual language builds contribute 467,109 of A's scanned documents and 16 removals. Each reconciled component report resides at `s3://marin-us-east-02a/marin/lcemix/decon/2026.12.23-r4/final-<component>/report.json` ([A](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fdecon%2F2026.12.23-r4%2Ffinal-A%2Freport.json), [D](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fdecon%2F2026.12.23-r4%2Ffinal-D%2Freport.json)). The [final decontamination table](https://github.com/marin-community/marin-logbooks/issues/162#issuecomment-8013578618) is recorded on #162.

Regional `/benfeuer/lcemix-stats-r4` began at 23:51 UTC to preflight the completed ledgers, measure post-drop length stats, and publish the four-stage and fixed-262K manifests. The validated parity and preset plan follow.


### 2026-12-23 23:58 UTC — r4 manifest published, validated and training submitted

- `/benfeuer/lcemix-stats-r4` succeeded at 23:57 UTC. Preflight found all 164 expected cuts. Regional artifacts: `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/` (length_stats.json, data.json, data-262k.json, mix/SUMMARY.md). The [fixed-length manifest](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Flcemix%2Fmix%2F2026.12.23-r4%2Fdata-262k.json) validated with 164 funded cuts and weight 1.0.
- `/benfeuer/lcemix-snowball-plan-r4` succeeded. Exact measured parity comprises 221 cut-stage rows, 200B planned tokens, and maximum individual cut pass count 0.97023649. All rows are at or below one pass. A/B1/B2/C/D planned totals are 90/30/30/30/20B, and curriculum stages are exactly 50/60/60/30B. The measured multilingual allocation is exactly the required 22.5B (5/6/7/4.5B). See [full parity](mix-parity-2026-12-23-r4.md).
- The successful dry plan resolved the approved `snowball-lce-mix-262k-16node` preset, regional r4 manifest, and pinned Snowball step-157,000 start. At 23:58:46 UTC the training root [`/benfeuer/lcemix-snowball-lce-r4`](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-snowball-lce-r4) was submitted on 02a, batch priority, using `python -m experiments.post_training.snowball_sft --preset snowball-lce-mix-262k-16node --run`. The [actual Levanter child](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-snowball-lce-r4%2Frun_levanter_train_lm-fb2c47a5) submitted at 23:59:31 with 16 node tasks assigned; the controller telemetry shows all 16 are batch priority on cw-us-east-02a. The 16×8 H100 run is queued for placement. It uses 1,000 updates, batch size 256, sequence length 262,144 (67.108864B positions). Output: `s3://marin-us-east-02a/marin/checkpoints/snowball/snowball-lce-mix-262k-16node/2026.12.23.1`. Final versus step-157,000 paired evaluation follows training.

### 2026-12-24 01:29 UTC — training initialization failure and length-statistics repair

The first r4 training attempt failed at 00:03 UTC in `DocumentLengthSegmentIndex` with `ValueError: Length statistics are missing the 0-token threshold`. All 16 co-scheduled tasks terminated. The length-statistics publisher measured thresholds 32,768, 65,536, 131,072 and 262,144; the parity calculation used its own shortcut for zero. The 20 synthetic instruction caches use the exclusive lower bound of zero and need the corresponding aggregate and per-chunk statistics.

The [regional audit and regeneration job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-stats-r4-zero) confirmed that all 164 length-statistics keys (158 distinct cache paths) were missing the zero threshold. The directly affected synthetic cuts span five families (instance recall, state tracking, aggregation, document QA, structure queries) and four length buckets each. The source fix derives statistics thresholds from actual component bounds, delegates parity token accounting to Levanter's `DocumentLengthSegment`, and calls the real training cache and token dataset constructors in the CPU fixed-262K manifest validation. The 18 focused tests passed. The regional job is regenerating statistics from document offsets and verifies the zero-threshold counts against totals and all previously published nonzero counts against the old artifact.

### 2026-12-24 01:36 UTC — corrected r4 stats and training retry

- The [stats repair](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-stats-r4-zero) succeeded. At 01:33:47 UTC, it verified all 164 zero-threshold rows, including their per-chunk arrays, and exact equality of the original nonzero statistics. The fixed manifest and stats were regenerated in the existing r4 prefix.
- The [CPU validation and plan](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-snowball-plan-r4-zero) succeeded. At 01:35:17 UTC it reported 164 constructed training length-band datasets at 262,144 tokens and total weight 1.0. The exact parity remained 221 cut-stage rows, 200B planned tokens, 22.5B multilingual, and maximum cut passes 0.9702364897094253. The approved Snowball preset plan passed.
- The [new training root](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-snowball-lce-r4-r2) was submitted at 01:36:11 UTC, with the same approved preset, 16 nodes of 8 H100s, in us-east-02a at batch priority. It continues the 157,000 checkpoint for 1,000 updates at batch size 256 and sequence length 262,144.
- The [actual Levanter child](https://iris.oa.dev/#/job/%2Fbenfeuer%2Flcemix-snowball-lce-r4-r2%2Frun_levanter_train_lm-e751ae7a) submitted at 01:36:56 UTC. The executor acquired the lock on the previously failed training step. Controller telemetry confirmed all 16 node tasks on cw-us-east-02a with batch priority, awaiting gang admission with zero failures or preemptions at 01:37 UTC.
