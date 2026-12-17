---
title: "Mochi closure-compiler token-local penalties for structural and schema failures"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/115"
related_issues: ["https://github.com/marin-community/marin/pull/12849"]
research_branch: "codex/115-mochi-closure-penalty"
marin_base_revision: "7d71bb4b46967dcde718feefa603ca48c31a8258"
archive_template_revision: "0e03e3668ce100a834f47acde3cbcc2b025113f2"
status: active
---

# Mochi closure-compiler token-local penalties for structural and schema failures

## Question and decision criteria

- Goal and why it matters: extend Mochi Arm B beyond malformed reasoning spans,
  so delimiter, JSON syntax, tool-envelope and advertised-schema failures in
  sampled text can carry token-local penalties on failed trajectories.
- Baseline: `verifyit.reasoning_markup` marker charges, which localize one
  malformed reasoning span from single-token marker IDs.
- Evidence needed to choose: failed-only violation counts by class, the penalty
  mass they imply, and calibration of the per-layer weights.
- Constraints and unresolved questions: class 3 measures envelope checks and
  class 4 has zero advertised-schema coverage, so the 0.25/0.25/0.15/0.10
  weights and the 1.0 trajectory cap stay provisional.

## Entries

### 2026-12-17 - Archive the replay tooling from marin#12849

- Question or hypothesis and reason for trying it: the replay and oracle
  scripts behind the numbers reported on
  [marin#12849](https://github.com/marin-community/marin/pull/12849) are
  one-shot evidence tooling, so they move out of that pull request and into
  this archive.
- Published source revision: the scripts are copied unchanged from
  `marin#12849` head `d21ec48911de55e3b755c1438edfecf837c1373b`.
- Command or material configuration: both run on CPU.
  `closure_replay.py` takes one of `--retained-root`, `--science-taxonomy`,
  `--native-records` or `--discover-root` plus `--weights-json` and
  `--output-uri`; it reads retained records through the FineStore reader and
  writes one compact summary. `closure_oracle.py` takes `--plugin` (the pinned
  vLLM parser wheel) and `--output`, and checks the compiler against the
  production reasoning and Hermes parsers on synthetic fixtures.
  Run them from a checkout of the pull-request branch, which supplies the
  `verifyit.closure_compiler`, `skyrl_train.config.closure_compiler` and
  `finestore.rl.rollouts` imports they depend on.
- External inputs and artifact references: the pinned Science archive and
  taxonomy digest are constants in `closure_replay.py`; parser assets come from
  the `104-mochi-structure-closure` logbook branch. Reports:
  `s3://marin-us-east-08a/marin/users/benfeuer/mochi-closure-compiler-115/replay/2026.12.03.v1/retained.json`
  and
  `s3://marin-us-east-02a/marin/users/benfeuer/mochi-closure-compiler-115/replay/2026.12.03.v2/science.json`
  with its `.oracle.json` companion.
- Environment and hardware when relevant: CPU only; run in the input bucket's
  region because the retained read is large and only the summary should leave
  it.
- Result, including failure or restart: the tooling reproduced the counts
  recorded on the pull request. It is archived here for reuse, not re-run for
  this entry.
- Evidence: the report objects above and the pull-request body.

### 2026-12-17 - Diagnostic and charge definitions used by the tooling

- Question or hypothesis and reason for trying it: the replay has to agree with
  the live charge path, so record the definitions it reads.
- Published source revision: `marin#12849` head `8629485dc9`.
- Command or material configuration: none; this entry records behavior.
- External inputs and artifact references: none.
- Environment and hardware when relevant: none.
- Result, including failure or restart: a violation reports one class, and a
  raw JSON submission reports class 4 rather than also counting under its
  structural class. The reasoning stop-reason predicate comes from
  `verifyit.reasoning_markup`, so a server-parsed tool call counts as a
  completed reply and an unclosed span charges there. Configs that enable both
  marker-target reasoning charges and compiler charges are rejected, because
  both would charge the same span.
- Result addendum: the replay counts each error under `reporting_class`, the same
  class live shaping reports, so its coverage flags cannot credit class 3 with a
  raw-submission schema error.
- Evidence: `verifyit.closure_compiler.StructuralViolation.reporting_class`,
  `verifyit.reasoning_markup.span_cut_short`.
