# STATUS — longctx-synth-gen (OpenCode lane)

Started 2026-12-19. Worktree `~/Documents/marin-worktrees/longctx-synth-gen`, branch
`benfeuer/longctx-synth-gen` off `origin/main`. Program issue: marin-logbooks#162, component C of
`MIX-PROPOSAL.md` (synthetic long instructions, 15% of the LCE mix).

**Smoke passed on the final reviewed code: 5,005 samples, 534,031,217 tokens, 0 decon hits, every
shard inside the ±7% length tolerance.** Output:
`s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19c/` (job `/benfeuer/lcsynth-smoke5`).
Draft PR: https://github.com/marin-community/marin/pull/13710 · Milestone comment:
https://github.com/marin-community/marin-logbooks/issues/162#issuecomment-7878898442

## Rules I operated under (from BRIEF.md)

- No personal credentials read or used: no `gh auth`, no `iris auth`/`login`, nothing under
  `~/.config/marin/credentials/`, no sourcing credential files. Iris submissions went through the
  `marin` hub with `--secret-behavior isolate`, so no local secret was forwarded.
- No bulk data through the Mac. Generation, tokenization and decon manifests ran in region in jobs
  named `/benfeuer/lcsynth-*`, BATCH. The Mac only read job logs.
- Every job root was registered with the coordinator (`b610073d-…`) before waiting.
- No tool call blocked longer than 20 minutes; the coordinator was messaged hourly.
- No training launches, no `pkill`/`killall`, no tmux. Draft PR only, `agent-generated`, no
  reviewers, no merges.

## Deliverables

| Brief item | Where |
| --- | --- |
| 1. Generator codebase survey | `research/generator-survey.md` (+ `survey-benchmark-generators.md`, `survey-synthetic-pipelines.md`): 13 candidates, repo@commit, license, families, 128k–1M scaling, eval overlap, verdict |
| 2. Contamination rules + decon check | `research/contamination-policy.md`; `experiments/lce_synth/decon.py`, `eval_corpora.py`; frozen manifests under the run prefix |
| 3. Generator module | `experiments/lce_synth/` — 5 families, 13 sub-families, deterministic seeds, per-sample manifest + derivation record, hard-fail verifiers, 38 tests |
| 4. Smoke | `/benfeuer/lcsynth-smoke3`; table below |
| 5. Records | this file, `research/generator-design.md`, logbooks branch `codex/162-longctx-synth-gen` (commit `c03941fce`), draft PR #13710, #162 comment |

## Smoke results (32k/64k/128k/256k/1M, ~1000 samples per family)

| family | samples | tokens | p50 length per bucket (32k→1M) | answer p50 / p90 / max |
| --- | --- | --- | --- | --- |
| instance_recall | 1001 | 104.0M | 32.7k / 65.2k / 130.1k / 266.9k / 1.08M | 132 / 218 / 252 |
| state_tracking | 1001 | 104.1M | 32.6k / 65.4k / 130.3k / 261.0k / 1.08M | 1 / 11 / 12 |
| aggregation | 1001 | 108.9M | 32.7k / 65.7k / 129.9k / 261.6k / 1.04M | 3 / 25 / 30 |
| doc_qa | 1001 | 102.1M | 32.0k / 63.0k / 124.7k / 247.7k / 987k | 2 / 9 / 11 |
| structure_queries | 1001 | 108.1M | 33.4k / 66.6k / 134.9k / 260.9k / 1.04M | 1 / 35 / 71 |

- Decontamination: **0 hits** against MRCR (568,416 grams over 555.8M tokens), LongBench v2, AA-LCR
  (questions, answers and report documents) and RULER (366 grams, exhaustive).
- Duplicates: 0 rejected conversations. Out-of-band retries only in `doc_qa` at 32k (137) and 64k
  (20), from chunk granularity; no sample was lost.
- Haystack: `institutional_books` (real book text) for `doc_qa`; generated operational records for
  the other families. Natural excerpts that matched an eval shingle were dropped at pool build
  (none did).

## Defects found and fixed during the run (all with tests)

1. Slot counts were sized from needles instead of filler → 32k samples rendered at 130k.
2. One filler probe instead of the mean of eight → ±20% length error.
3. The question turn was charged outside the budget → several families crossed +7%.
4. Metric names and units were sampled independently → "p99_latency_ms: 988 events/min".
5. `DeconChecker.load` still unpacked a bare array after per-manifest moduli were added → the first
   smoke failed twice on it before a round-trip test caught it.
6. Fillers could reproduce the needle's own `(subject, kind)`, renumbering the instances a question
   counts; structure-query fillers could add edges to the planted graph.
7. Sample ids hashed the manifest after the run timestamp was added, so ids changed every rerun
   (found by the second review pass).
8. Self-inflicted: taking review advice to narrow the git fallback except broke the job, because an
   Iris workspace is a bundle without git metadata.

## Jobs

| Job | Purpose | Status |
| --- | --- | --- |
| `/benfeuer/lcsynth-decon` | first manifest attempt | failed: HF anonymous API 429 |
| `/benfeuer/lcsynth-decon2` | manifests via CDN | restarted; superseded |
| `/benfeuer/lcsynth-decon3` | manifests, batched encoding | succeeded (MRCR 568,416 grams) |
| `/benfeuer/lcsynth-decon4`, `decon5` | RULER manifest, exhaustive; CN-3 fixed the modulus | succeeded (366 grams) |
| `/benfeuer/lcsynth-smoke` | first smoke | failed on the load bug |
| `/benfeuer/lcsynth-smoke2` | smoke v1 | succeeded, 534.2M tokens, 0 decon hits |
| `/benfeuer/lcsynth-smoke3` | smoke v2 after the unit fix | succeeded, 534.0M tokens, 0 decon hits |
| `/benfeuer/lcsynth-smoke4` | smoke on reviewed code | failed: narrowed git fallback (my error applying review advice) |
| `/benfeuer/lcsynth-smoke5` | final smoke | succeeded, 534,031,217 tokens, 0 decon hits |
| `/benfeuer/lcsynth-report3` | print final summary | succeeded |
| `/benfeuer/lcsynth-report`, `report2` | print stored summaries | succeeded |

## Open items

- Longmino tokenized buckets are the natural haystack for 256k/1M once that lane's build lands;
  the current smoke uses books, which are shorter per document but re-split at paragraph boundaries.
- RULER coverage is by construction (no shared templates or haystacks) plus a phrase denylist, not
  by a rendered-set manifest, because no rendered RULER task set is published.
- `doc_qa` length control at small buckets is coarse (±2-3%); fine for training, worth tightening if
  the mix needs exact 32k rows.
