---
title: "Synthetic long-context instruction generators for the LCE mix (component C)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/162"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/161"]
research_branch: "codex/162-longctx-synth-gen"
marin_base_revision: "27aef8fe570184f97748a5da5446d9f11137d3c2"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# Synthetic long-context instruction generators (component C)

## Question and decision criteria

- Goal and why it matters: no released dataset trains multi-turn instance recall at 128k+.
  Snowball's MRCR at 64k–131k is 3.9%, while the same models summarize and extract long documents
  competently, which says the skill is absent rather than weak. Component C of the LCE mix
  (`MIX-PROPOSAL.md`) is 15% of the mix, and 10 of those points are a procedural generator we build.
- Baseline and alternatives: (a) use released long-context SFT sets — surveyed, mostly short,
  several unlicensed, none trains instance recall; (b) adapt an existing generator —
  three candidates are evals we run and the two judge-free designs have no public code; (c)
  procedural generation with mechanically verified answers.
- Evidence needed to choose: a generator whose answers are exactly derivable and verifiable at build
  time, whose text and templates are disjoint from MRCR/RULER/LongBench-v2/AA-LCR, that reaches 1M
  tokens with measured length control, and whose smoke output looks like training data.
- Constraints: no LLM in the loop where avoidable (so answers are checkable), in-region generation
  only, short terminated answers to avoid teaching the looping behaviour that raw replay caused.

## Baseline

- Date: 2026-12-19
- Published source revision: `docs`/proposal only; no code baseline existed.
- Baseline numbers that motivate the work: MRCR 64k–131k 3.9% (Snowball base), MRCR 64k–131k 22.2%
  after raw replay but GPQA length-stop 2% → 43%.
- Limitations: the 3.9% figure predates MRCR's 2025-12-05 card fix; treat it as directional.

## Entries

### 2026-12-19 ~19:45 UTC — survey of candidate generator codebases

- Hypothesis: something usable exists off the shelf; at minimum the permissive ones can be vendored.
- Method: two parallel research passes over thirteen candidates (RULER, BABILong, NeedleBench,
  LongProc, HELMET, Nemotron transduction and PG19 translation, LongAlign, LongWriter, LongPO,
  QwenLong-L1, LongMagpie, Michelangelo), reading repos at pinned commits and dataset cards.
- Evidence: `research/generator-survey.md` with the comparison table, plus the two detail files.
- Result: nothing usable. Three candidates are evals we run or will run (RULER, LongProc, HELMET);
  Michelangelo's MRCR family *is* our eval and has no public code; of thirteen candidates only two
  are judge-free, and neither has public code that produces licensed 128k–1M data.
- Correction to the brief: LongProc is `princeton-pli/LongProc` (arXiv 2501.05414); LongPO is
  2502.13922; Michelangelo is 2409.12640.
- Decision: reimplement; record which *ideas* were adapted and their licenses (survey §2).

### 2026-12-19 ~19:50 UTC — module design and build

- Design decisions: five families (instance recall, state tracking, aggregation, document QA,
  structure queries); generator text only as answer targets, natural document excerpts non-quotable;
  deterministic per-sample seeds and a per-sample manifest carrying the derivation record; hard-fail
  verifiers (answer recomputed from the spec, answer inside needle text, hash prefix absent from the
  haystack, no position leak in the question, answer caps, banned-register gate).
- Evidence: `research/generator-design.md`; `experiments/lce_synth/`; 35 tests.
- Length control: measured with the marin tokenizer at 32k and 262k for every family, ±5% after
  fixing two mistakes — slot counts were sized from needles instead of filler (130k-token samples),
  and the filler estimate came from one probe instead of eight.

### 2026-12-19 ~19:53 UTC — decontamination manifests, first attempt failed

- Question: can we freeze token-level 13-gram manifests for the four evals in region?
- Command: `python -m experiments.lce_synth decon --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19` as `/benfeuer/lcsynth-decon`.
- Result: failed. Hugging Face's anonymous `api/datasets` rate limit returned 429 before any data
  was read. `/benfeuer/lcsynth-decon2` replaced the `datasets` library with direct CDN downloads at
  pinned revisions.
- Learning: AA-LCR does publish its report documents (`extracted_text/AA-LCR_extracted-text.zip`),
  so its manifest can cover documents as well as questions — this closes a gap the earlier decon
  audit reported.

### 2026-12-19 ~19:58 UTC — manifest job restarts under single-document tokenization

- Result: `decon2` restarted once and spent its time tokenizing MRCR's 1.4 GB one document at a
  time. `/benfeuer/lcsynth-decon3` batch-encodes (the fast tokenizer parallelizes inside a batch) and
  logs progress every 200 documents; `decon2` was left running because manifest writes are
  deterministic and a duplicate write is identical.

### 2026-12-19 ~20:29 UTC — smoke, first attempt failed on a manifest-loading bug

- Question: does the module build 25 shards in region and pass its own verifiers at scale?
- Commands: `/benfeuer/lcsynth-smoke` and then `/benfeuer/lcsynth-smoke2`, each
  `python -m experiments.lce_synth generate --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19 --samples-per-family 1000 --workers 24` on 32 cpu / 96 GB at BATCH priority.
- Result: the first failed twice inside `DeconChecker.load`, which still unpacked a bare `np.ndarray`
  after manifests gained a per-file sampling modulus. A round-trip test (`build_manifest` → `load` →
  `check_ids`, three seconds) now covers that path.
- Learning: the failure was reachable only in the job because every manifest test bypassed `load`.

### 2026-12-19 ~20:45 UTC — smoke v1 succeeded; previews exposed a unit bug

- Result: 5,005 samples, 534.2M tokens, **0 decon hits** in every shard, 0 duplicate rejects, every
  shard inside the ±7% length tolerance. Answer lengths p90: 25–223 tokens by family.
- Evidence: job `/benfeuer/lcsynth-smoke2`, summary printed by `/benfeuer/lcsynth-report`; output
  under `s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19/`.
- Defect found in the readable previews: metric names and units were sampled independently, so
  artifacts read "p99_latency_ms: 988 events/min". Units now follow the metric
  (`vocab.METRIC_UNITS`, `vocab.unit_for`) with a test that every filler record's unit matches its
  metric. This is exactly the kind of defect that only a human-readable preview catches.

### 2026-12-19 ~20:48 UTC — smoke v2 (final smoke evidence)

- Command: `/benfeuer/lcsynth-smoke3`, same spec, output moved to
  `s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19b/`, reusing the frozen decon
  manifests from the earlier prefix through a new `--decon-prefix` flag.
- Result: 5,005 samples, 534.0M tokens, 0 decon hits, 0 duplicates, all shards within tolerance.
- Token-length distribution (p50 per bucket, 32k → 1M):
  instance_recall 32.7k / 65.2k / 130.1k / 266.9k / 1.08M; state_tracking 32.6k / 65.4k / 130.3k /
  261.0k / 1.08M; aggregation 32.7k / 65.7k / 129.9k / 261.6k / 1.04M; doc_qa 32.0k / 63.0k /
  124.7k / 247.7k / 987k; structure_queries 33.6k / 67.0k / 134.8k / 264.0k / 1.04M.
- Answer-length distribution (p50 / p90 / max): instance_recall 132 / 218 / 252 (quoted artifacts, by
  design); structure_queries 1 / 35 / 71; aggregation 3 / 25 / 30; doc_qa 2 / 9 / 11;
  state_tracking 1 / 16 / 19.
- Decontamination: 0/hit against every frozen manifest — MRCR (568,416 grams over 555.8M tokens),
  LongBench v2, AA-LCR (questions, answers and the extracted report documents), RULER (366 grams,
  exhaustive because its literals are short).
- Out-of-band retries: only `doc_qa` at 32k (137) and 64k (20), from coarse chunk granularity; no
  sample was lost.
- Readings of the previews: `aggregation/max_record` asks "which metric record for svc-vatvisk
  reports the highest p99_latency_ms", answer `TKT-F7C952 p99_latency_ms: 988 ms (record TKT-F7C952)`;
  `structure_queries/closure_size` at 1M asks for a reachable component count with an integer answer.
  Both are short, terminated and mechanically derived.

### 2026-12-19 ~21:20 UTC — advisory lint review, fixes applied

- Question: does an independent review of this open-source diff find anything the tests miss?
- Command: `./infra/pre-commit.py --review --calling-agent=codex`.
- Result: about seventy advisory findings, mostly small. Substantive ones fixed: per-family
  `SUBFAMILIES` was a second registry that could disagree with `SUBFAMILY_WEIGHTS` (now derived);
  metric names duplicated the keys of the metric-to-unit table (now derived); the tokenizer name
  was duplicated in two modules (now one constant); eval corpus metadata and loaders were two
  registries (now one `EvalCorpus.loader`); storage paths were string-concatenated (now
  `prefix_join`); worker state was a module dict with three type suppressions (now a dataclass).
  Also deleted unused helpers, and corrected docstrings that contradicted their code.
- Declined: converting the derivation records from JSON-ready dicts to dataclasses. They are the
  serialized manifest, and a second representation would be a translation layer with no consumer.
- Evidence: commit `fad4ecb0fd` in the Marin branch, 38 tests still green.

### 2026-12-19 ~21:15 UTC — final smoke on the reviewed code

- Question: do the smoke numbers still hold after two review passes changed RNG consumption, the
  distractor pools and the derived-at-revision derivation?
- Command: `/benfeuer/lcsynth-smoke5` (same 25-shard spec, output
  `s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19c/`), summary printed by
  `/benfeuer/lcsynth-report3`.
- Result: 5,005 samples, 534,031,217 tokens, 0 decon hits, 0 duplicate rejects, all shards inside the
  ±7% length tolerance. `state_tracking` answers became 1 / 11 / 12 (p50/p90/max) after the
  derived-at-revision fix; the other families are unchanged.
- One job (`/benfeuer/lcsynth-smoke4`) failed because I applied a review finding too literally:
  narrowing `generator_git_sha`'s except to `FileNotFoundError` broke in an Iris workspace, which is a
  bundle without git metadata, so `git rev-parse` exits 128. The correct handler catches both. The fix
  shipped in commit `8c706049b0` after the first smoke, so the PR branch and the smoke agree.
- Decision and next action: open the Marin draft PR and the #162 milestone comment.

### 2026-12-19 ~21:25 UTC — PR and issue comment

- Marin draft PR: https://github.com/marin-community/marin/pull/13710 (`agent-generated`, draft).
- Milestone comment on #162: https://github.com/marin-community/marin-logbooks/issues/162#issuecomment-7878898442
- The lce-mix-natural lane was told the output path, the frozen decon prefix, the untested family
  weights, and the AA-LCR document-indexing correction.


### 2026-12-22 ~11:50 UTC — component C production build: 30.3B tokens

- Question: does the generator scale from the 534M-token smoke to the 30B component at the chosen
  weights, with length control, decontamination and token parity intact?
- Plan (MIX-PROPOSAL §3 band tokens, §5.3 weights 0.40/0.15/0.15/0.15/0.15, 1% headroom):
  5.05 / 9.09 / 10.10 / 6.06B across 32k / 64k / 128k / 256k; 957 chunks; one job per band.
- Code added on the PR branch: a component plan from weights times band budgets, chunks that write
  a stats sidecar as their commit marker and resume, per-cell manifests, and an `aggregate` run
  manifest computed from the written columns. `--git-sha` is passed explicitly because an Iris
  workspace has no git metadata. 256k `doc_qa` reads `dolma3_longmino_marin/256k-512k` and `512k-1M`
  through the Levanter cache reader; shorter bands keep `institutional_books`.
- Incident: the first launch failed in all four bands on a production-only `doc_qa` bug. The excerpt
  count was derived from `excerpts[0].tokens`; the 40M-token pool mixes long and short excerpts, so
  documents could come out far below target and every attempt missed the ±7% band. Fixed with
  `NaturalPool.fill`, which draws to the token budget, plus a regression test using one long excerpt
  among short ones (commit `74cfc06acd3`). The failure also exercised resume: the resubmitted jobs
  reused 91–101 finished chunks each and regenerated only `doc_qa` and unstarted cells.
- Result (generator commit `74cfc06acd3`, aggregate job `/benfeuer/lcsynth-c-aggregate2`):
  393,001 samples, **30,306,491,078 tokens**, planned 30,301,093,888 (parity 1.0002). By band:
  5.0625B at 32k (p50 32,685–33,598), 9.0941B at 64k, 10.0948B at 128k, 6.0551B at 256k. By family:
  12.199B instance_recall, 4.583B aggregation, 4.343B doc_qa, 4.585B state_tracking, 4.595B
  structure_queries. Answer p50 is 1–5 tokens except instance_recall (145), whose answer is a quoted
  span plus justification; maximum answer is 262 tokens.
- Decontamination: **0 hits in 30.3B tokens** against the frozen mrcr, longbench-v2, aa-lcr and
  ruler manifests from `smoke-2026.12.19/decon`; the build fails on a single surviving hit, so zero
  is the only possible recorded value.
- Duplicates: 0 duplicate sample ids; 2,135 samples (0.54%) repeat a question plus 96-token answer
  prefix within a cell, concentrated in `doc_qa` and `structure_queries` at 32k–128k and vanishing
  at 256k. These are finite question spaces over different documents, appendices and graphs, not
  repeated training records.
- Post-run defect: one review refactor compared `blake2b` objects instead of their digests, so an
  aggregate pass wrote a SUMMARY.json with zero duplicates for a run that has 2,135. A unit test now
  pins a repeated question/answer pair to one duplicate; the final manifest was reassembled
  (`/benfeuer/lcsynth-c-aggregate4`) and read back (`/benfeuer/lcsynth-c-report2`).
- Decision: Longmino is the 256k haystack, which closes the notebook's open question about
  books-versus-Longmino at length. The 1M band is not part of component C this run (§3 bands end at
  256k); the generator still supports it.
- Next action: hand `SUMMARY.json` to the LCE mix lane (component A–D consumer), keep the license-clean
  off-the-shelf sets as fallback per §5.3, and leave the MRCR-transfer question to the training
  ablation — this lane produces data, not runs.

## Final decision

- Selected approach: procedural generation, five families, no LLM in the loop, mechanical answers,
  frozen eval shingle manifests plus an eval-phrase denylist as the contamination backstop.
- Rejected alternatives: vendoring or adapting a public generator (three are evals we run; the two
  judge-free designs have no public code); released long-context SFT sets (short, several
  unlicensed, and none trains the target skill).
- Marin contribution PRs: draft PR with `experiments/lce_synth/`.
- Reproduction: `python -m experiments.lce_synth decon` then `generate --samples-per-family 1000
  --workers 24`, both in region on `cw-us-east-02a` at BATCH priority.
- Remaining uncertainty: whether procedural instance recall transfers to MRCR at 128k+, which is a
  training question. Resolved 2026-12-22: the 256k haystack is Longmino; the 1M band is out of scope
  for component C this run.

