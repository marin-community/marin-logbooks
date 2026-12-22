# STATUS — longctx-synth-gen (OpenCode lane)

Started 2026-12-19. Worktree `~/Documents/marin-worktrees/longctx-synth-gen`, branch
`benfeuer/longctx-synth-gen` off `origin/main` (merged `origin/main` on 2026-12-22).
Program issue: marin-logbooks#162, component C of `MIX-PROPOSAL.md` (synthetic long instructions,
15% of the LCE mix). Draft PR: https://github.com/marin-community/marin/pull/13710.

**Smoke, final reviewed code: 5,005 samples, 534,341,195 tokens, 0 decon hits, 24 of 25 shards
inside the ±7% length tolerance; 1 duplicate rejected (structure_queries-32k).** Output
`s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.20/` (job `/benfeuer/lcsynth-smoke6`,
24 workers on 32 cpu, 4m06s). The proposal cites the earlier `smoke-2026.12.19c` run of the same
generator; the `.20` run is the one on the reviewed commits.

## Component C production build (2026-12-22, per the 06:00 section)

**Status: complete.** 30B synthetic tokens at the
MIX-PROPOSAL §5.3 weights, split over the four curriculum bands of §3. Root (registered with the
coordinator before launch): `s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-2026.12.22/`.

| band | tokens (planned / realized) | samples | chunks | realized family split |
| --- | --- | --- | --- | --- |
| 32k | 5.050B / **5.0625B** | 154,118 | 160 | instance_recall 2.029B; others 0.740–0.766B |
| 64k | 9.090B / **9.0941B** | 138,705 | 286 | instance_recall 3.658B; others 1.307–1.379B |
| 128k | 10.100B / **10.0948B** | 77,059 | 319 | instance_recall 4.069B; others 1.438–1.532B |
| 256k | 6.061B / **6.0551B** | 23,119 | 192 | instance_recall 2.444B; others 0.859–0.919B |
| total | 30.301B / **30.3065B** | 393,001 | 957 | 12.199B instance_recall, 4.34–4.60B each other |

The rows were generated at commit `74cfc06acd3`; later commits on the PR are review fixes to
planning, aggregation and docs, and do not change the data (the run manifest records the generating
commit).

Realized parity is **1.0002** of the plan (30.3065B against 30.3011B planned). By family: 12.199B
instance_recall, 4.583B aggregation, 4.343B doc_qa, 4.585B state_tracking, 4.595B
structure_queries — the §5.3 weights at 0.40/0.15/0.15/0.15/0.15 with the floor rounding of
sample counts. Realized mean length per band: 32.85k, 65.56k, 131.00k, 261.91k. **0 decontamination
hits in 30.3B tokens.**

Canonical outputs, written by `/benfeuer/lcsynth-c-aggregate4` (read back by
`/benfeuer/lcsynth-c-report2`, which prints the stored `SUMMARY.md`):
`.../component-c-2026.12.22/SUMMARY.json` (run manifest: per-cell exact p50/p90/max token and answer
lengths, planned vs realized tokens, chunk files, decon result) and `SUMMARY.md`. Per-cell manifests
are under `cells/<family>/<bucket>/manifest.json`; the rows are under
`data/<family>/<bucket>/train-<family>-<bucket>-<NNN>.parquet`.

Duplicate audit: **0 duplicate sample ids**; 2,135 samples (0.54%) share a question plus 96-token
answer prefix with another sample *in the same cell*. They are concentrated in `doc_qa` (681 of
23,118 at 32k; 170 of 11,559 at 128k; 12 of 3,468 at 256k) and `structure_queries` (346 / 286 / 90 /
4), and fall away as documents get longer. The cause is a finite question space (entry ids and
fields; service names and relation questions) over *different* documents, appendices and graphs, so
the record is not a repeated training sample; `instance_recall` and `aggregation` have none. A
consumer wanting strict uniqueness can drop 0.54% by that key, but it would remove distinct contexts.

- Jobs, all `cw-us-east-02a`, BATCH, in region, one per band so no two jobs write the same file,
  32 cpu / 96GB / 200GB, 24 workers, `--resume`: `/benfeuer/lcsynth-c32k-b`, `-c64k-b`, `-c128k-b`,
  `-c256k-b` (generator commit `74cfc06acd3`). The first submission (`-c32k` … `-c256k`) failed in
  every band on the `doc_qa` excerpt-count bug below; the resubmission resumes the chunks that run
  finished, so only `doc_qa` and the unstarted cells were rebuilt.
- Decontamination reuses the frozen 13-gram manifests at
  `s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19/decon` (mrcr, longbench-v2,
  aa-lcr, ruler); the run summary records that prefix and any surviving hit fails the build.
- Haystack switch per the §5.3 addendum: the 256k `doc_qa` cell reads
  `dolma3_longmino_marin/256k-512k` and `512k-1M` (Levanter cache shards, `odc-by`); 32k–128k keep
  `institutional_books`. Longmino documents are 256k+ tokens, so the excerpt pool is genuinely
  long-document text; shorter bands decode 40M tokens of books into 21,370 excerpts (94 excerpts
  dropped at pool build for matching an eval shingle).
- License-clean sets (`LongCite-45k`, `LongWriter-6k`, `LongReward-10k`, Nemotron transduction) are
  **not** allocated inside component C: §5.3 makes them a fallback, and spending mix share on them
  would be a new weight decision. Recorded here so the mix lane does not assume they are present.

Code added for the build (commit `6177d3a8ce8`, on PR #13710):

1. `build.component_plan` + `chunk_tasks`: counts from the family weights times the band budgets,
   split into ~32M-token chunks whose sample indexes tile the cell.
2. Resumable chunks: each chunk writes its parquet then a `.stats.json` sidecar, which is the commit
   marker; `--resume` reuses finished chunks and rebuilds the job summary from them.
3. A per-cell manifest (`cells/<family>/<bucket>/manifest.json`) and an `aggregate` run manifest
   (`SUMMARY.json` + `SUMMARY.md`) with exact token/answer distributions, token parity, duplicate
   counts and the decon manifest set, computed from the written columns.
4. `haystack.sources_for`: Longmino for the 256k band, books below it; the reader now handles both
   datakit parquet caches and Levanter cache shards, one document at a time.
5. `excerpt_chunks` splits an over-long paragraph at line/sentence bounds, so a Longmino document
   cannot become one giant "excerpt"; out-of-band retries rise from 4 to 10, because a 32k `doc_qa`
   sample missed the band on ~25% of attempts and four attempts would have failed the cell at
   production scale.
6. `--git-sha` is passed explicitly: an Iris workspace has no git metadata, so the recorded
   generator commit would otherwise be `unknown`.

Realized totals per family and band, and the aggregate report, are filled in below when the four
jobs finish.

## Rules I operated under (from BRIEF.md)

- No personal credentials read or used: no `gh auth`, no `iris auth`/`login`, nothing under
  `~/.config/marin/credentials/`, no sourcing credential files. Iris submissions went through the
  `marin` hub with `--secret-behavior isolate`, so no local secret was forwarded.
- No bulk data through the Mac. Generation, tokenization and decon manifests ran in region in jobs
  named `/benfeuer/lcsynth-*`, BATCH. The Mac only read job logs and launched jobs.
- Every job root was registered with the coordinator (`b610073d-…`) before waiting.
- No tool call blocked longer than 20 minutes; the coordinator was messaged hourly.
- No training launches, no `pkill`/`killall`, no tmux. Draft PR only, `agent-generated`, no
  reviewers, no merges.

## Deliverables

| Brief item | Where |
| --- | --- |
| 1. Generator codebase survey | `research/generator-survey.md` (+ `survey-benchmark-generators.md`, `survey-synthetic-pipelines.md`): 13 candidates, repo@commit, license, families, 128k–1M scaling, eval overlap, verdict |
| 2. Contamination rules + decon check | `research/contamination-policy.md`; `experiments/lce_synth/decon.py`, `eval_corpora.py`; frozen manifests under `smoke-2026.12.19/decon` |
| 3. Generator module | `experiments/lce_synth/` — 5 families, 13 sub-families, deterministic seeds, per-sample manifest + derivation record, hard-fail verifiers, 67 tests |
| 4. Smoke | `/benfeuer/lcsynth-smoke6`; table below |
| 5. Records | this file, `research/generator-design.md`, logbooks branch `codex/162-longctx-synth-gen` (commit `c03941fce`), draft PR #13710, #162 comment |

## Smoke results (32k/64k/128k/256k/1M, ~1000 samples per family, reviewed code)

| family | samples | tokens | p50 length per bucket (32k→1M) | answer p50 / p90 / max |
| --- | --- | --- | --- | --- |
| instance_recall | 1001 | 104.1M | 32.7k / 65.2k / 130.1k / 266.9k / 1.08M | 132 / 218 / 252 |
| state_tracking | 1001 | 104.0M | 32.6k / 65.4k / 130.3k / 261.0k / 1.08M | 1 / 11 / 12 |
| aggregation | 1001 | 108.1M | 33.1k / 65.6k / 131.5k / 263.2k / 1.08M | 3 / 25 / 29 |
| doc_qa | 1001 | 102.1M | 32.0k / 63.0k / 124.7k / 247.7k / 987k | 2 / 9 / 11 |
| structure_queries | 1001 | 106.1M | 33.4k / 66.6k / 134.9k / 260.9k / 1.04M | 1 / 35 / 71 |

- Decontamination: **0 hits** against MRCR (568,416 grams over 555.8M tokens), LongBench v2, AA-LCR
  (questions, answers and report documents) and RULER (366 grams, exhaustive).
- Duplicates: 1 conversation rejected (`structure_queries`-32k). Out-of-band retries concentrated in
  `doc_qa` at 32k (137) and 64k (20), from excerpt granularity; no sample was lost.
- Haystack: `institutional_books` (real book text) for `doc_qa`; generated operational records for
  the other families. Natural excerpts that matched an eval shingle were dropped at pool build.

## Defects found and fixed during the run (all with tests)

1. Slot counts were sized from needles instead of filler → 32k samples rendered at 130k.
2. One filler probe instead of the mean of eight → ±20% length error.
3. The question turn was charged outside the budget → several families crossed +7%.
4. Metric names and units were sampled independently → "p99_latency_ms: 988 events/min".
5. `DeconChecker.load` still unpacked a bare array after per-manifest moduli were added → the first
   smoke failed twice on it before a round-trip test caught it.
6. Fillers could reproduce the needle's own `(subject, kind)`, renumbering the instances a question
   counts; structure-query fillers could add edges to the planted graph.
7. Sample ids hashed the manifest after the run timestamp was added, so ids changed every rerun.
8. Self-inflicted: taking review advice to narrow the git fallback except broke the job, because an
   Iris workspace is a bundle without git metadata. Production passes `--git-sha` explicitly.
9. The smoke's 4-attempt out-of-band ceiling would have failed production cells: a 32k `doc_qa`
   sample misses on ~25% of attempts, so ~80 of its 23k samples would exhaust four attempts. Raised
   to 10 attempts for the production build.
10. **Aggregation, after the review refactor:** the split-out manifest module built a
    `hashlib.blake2b` object and compared the objects instead of calling `.digest()`, so one
    aggregate pass recorded zero duplicates for a run with 2,135. A unit test now pins a repeated
    question/answer pair to one duplicate; `SUMMARY.json` was reassembled.
11. **Production-only:** `doc_qa` sized its excerpt count from `excerpts[0].tokens`; the production
    pool mixes a few long excerpts with many short ones, so a document could come out at a fraction
    of the target length. Every band's `doc_qa` chunk 0 missed the band on all 10 attempts and the
    four jobs failed. `NaturalPool.fill` now draws excerpts until the token budget is met, and a
    regression test uses one long excerpt among short ones. Chunks written before the failure were
    valid and were resumed, not regenerated.

## Jobs

| Job | Purpose | Status |
| --- | --- | --- |
| `/benfeuer/lcsynth-decon` | first manifest attempt | failed: HF anonymous API 429 |
| `/benfeuer/lcsynth-decon2` | manifests via CDN | succeeded; superseded |
| `/benfeuer/lcsynth-decon3` | manifests, batched encoding | succeeded (MRCR 568,416 grams) |
| `/benfeuer/lcsynth-decon4`, `decon5` | RULER manifest, exhaustive | succeeded (366 grams) |
| `/benfeuer/lcsynth-smoke` | first smoke | failed on the load bug |
| `/benfeuer/lcsynth-smoke2` | smoke v1 | succeeded, 534.2M tokens |
| `/benfeuer/lcsynth-smoke3` | smoke v2 after the unit fix | succeeded, 534.0M tokens |
| `/benfeuer/lcsynth-smoke4` | smoke on reviewed code | failed: narrowed git fallback |
| `/benfeuer/lcsynth-smoke5` | smoke on reviewed code | succeeded, 534.0M tokens |
| `/benfeuer/lcsynth-smoke6` | smoke at `smoke-2026.12.20` | succeeded, 534,341,195 tokens, 0 decon |
| `/benfeuer/lcsynth-report*` | print stored summaries | succeeded |
| `/benfeuer/lcsynth-probe`, `probe2`, `hayprobe` | decon/Longmino path probes | succeeded |
| `/benfeuer/lcsynth-c32k`, `-c64k`, `-c128k`, `-c256k` | component C production, first attempt | failed: `doc_qa` excerpt-count bug (all bands) |
| `/benfeuer/lcsynth-c32k-b`, `-c64k-b`, `-c128k-b`, `-c256k-b` | component C production, fixed code | succeeded |
| `/benfeuer/lcsynth-c-aggregate` | first run manifest | succeeded; duplicate count was global, not per cell |
| `/benfeuer/lcsynth-c-aggregate2` | per-cell duplicate counts | succeeded (2,135 duplicates) |
| `/benfeuer/lcsynth-c-aggregate3` | manifest module refactor | succeeded but recorded 0 duplicates: digest bug |
| `/benfeuer/lcsynth-c-aggregate4` | after the digest fix | final run manifest |
| `/benfeuer/lcsynth-c-report` | read `SUMMARY.json` back | succeeded (393,001 / 30,306,491,078) |

## Open items

- RULER coverage is by construction (no shared templates or haystacks) plus a phrase denylist, not
  by a rendered-set manifest, because no rendered RULER task set is published.
- `doc_qa` length control at small buckets is coarse (±2-3%); at production the 10-attempt ceiling
  absorbs it, but the output is not exact-band rows.
- The 256k `doc_qa` haystack is Longmino text, which is also component A of the mix; that is
  intentional (it is our own `odc-by` supply) and is not eval contamination, but it does mean the
  two components share prose.
- Component C rows are text, not a tokenized Levanter cache; the mix lane tokenizes them and can
  reconcile against `actual_tokens` (already measured with the Marin tokenizer).
