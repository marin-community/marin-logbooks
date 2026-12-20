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

### 2026-12-19 ~20:05 UTC — smoke

- Command, counts and observed distributions: see the next entry after the run completes.

## Final decision

- Selected approach: procedural generation, five families, no LLM in the loop, mechanical answers,
  frozen eval shingle manifests as a backstop.
- Rejected alternatives: vendoring or adapting a public generator (contamination on three of them,
  no code on the two judge-free ones); relying on released long-context SFT sets (short, several
  unlicensed, and none trains the target skill).
- Marin contribution PRs: draft PR with `experiments/lce_synth/` (pending smoke).
- Remaining uncertainty: whether procedural instance recall transfers to MRCR at 128k+, which is a
  training question, not a data question; and whether natural haystacks at 256k/1M should come from
  the Longmino buckets instead of books.
