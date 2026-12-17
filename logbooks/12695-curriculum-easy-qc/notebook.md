---
title: "curriculum_easy grader repair for launch27"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin/issues/12695"
related_issues:
  - "https://github.com/marin-community/marin/pull/13496"
  - "https://github.com/marin-community/marin-logbooks/issues/48"
research_branch: "codex/12695-curriculum-easy-qc"
marin_base_revision: "62b2414817fbc98f68df098982881a72717a1047"
archive_template_revision: "0e03e3668ce100a834f47acde3cbcc2b025113f2"
status: complete
---

# curriculum_easy grader repair for launch27

## Question and decision criteria

- Goal and why it matters: launch27 (run `abc4bd0253f4`) could not grade 25 `curriculum_easy`
  task IDs. Every verifier verdict failed closed as an invalid task, so 25 selected tasks were
  unusable for training. The lane asked whether each failure is a repairable grader defect or a
  task that must be excluded, and how to publish a corrected release that selection can consume.
- Baseline and alternatives: keep the pinned release and its lock unchanged (25 unusable tasks),
  repair the environment only (leaves the module-contract and bootstrap defects), or repair the
  task specs and the grader environment together (chosen).
- Evidence needed to choose: the pinned environment must reproduce each observed verdict; a
  repaired task must score 0.0 on an empty submission and 1.0 on a reference solution; an
  unrecoverable task must carry fail-closed evidence for its exclusion.
- Constraints and unresolved questions: the pinned verifier lock predates `EXCLUDE_NEWER`
  2026-10-14 and is shared across the whole source, so environment changes must keep one lock
  for both Linux architectures. Rows that are not repaired must stay byte-identical to the
  pinned source so the release is auditable row by row.

## Baseline

- Date: 2026-12-15.
- Published source revision: `open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261116-v1`
  @ `7a71017f7c78bfc7938a42e28709467fa0b08908` (505 rows), lowered with the daytona verifier
  docker build to `s3://marin-us-east-02a/marin/users/benfeuer/atlas-repair/curriculum-easy-daytona-20261212-v4/tasks.parquet`
  (sha256 `42860414cc00406f6a0a6faeadad51e2936d9ef4e77369ddfdc9679866bb5794`).
- Configuration, command, and external inputs: the consumed form grades through a verifyit pytest
  `GraderMachine` on lock `s3://marin-us-east-02a/marin/images/env-278169f50750da36/2026.10.08/requirements.lock`,
  which is the environment every launch27 verdict came from.
- Environment and hardware when relevant: Iris, in-region `cw-us-east-02a`, CPU, interactive.
- Result and evidence: reproduced all 25 verdicts on the pinned environment with empty
  submissions (job `qc-curriculum-repro-empty-20261215-v4`): 23 `invalid_task` (missing
  module: `solution` ×11, torch ×4, tensorflow ×2, pymc3, rasterio, whatlies, spacy, ebbef2p,
  pyarrow), one Django task scoring 0.0 on an empty submission, one autolamella `infra_error`
  from the trusted loader crash.
- Limitations: reproduction ran the production entrypoint per task, not through the selection
  pipeline, so it shows grader behaviour only.

## Entries

### 2026-12-15 09:00 UTC - Classification of the 25 task IDs

- Question or hypothesis and reason for trying it: split the 25 failures into repairable defects
  and irreducible tasks, using the pinned reproduction as the control.
- Published source revision: `62b2414817fbc98f68df098982881a72717a1047` (Marin), pinned release as above.
- Command or material configuration: `scripts/repro_driver.py` over the pinned rows.
- External inputs and artifact references: the pinned 505-row release and its lock.
- Result: 22 repairable, 3 excluded.
  - Import-contract repairs: the hidden test imports a `solution` module the prompt never
    declares. Each repair changes one import line per test to the prompt-declared deliverable;
    every assertion stays byte-identical.
  - `candidate_modules` corrections where the list omitted the declared deliverable.
  - Two tests-directory conftest bootstraps: Django settings configured before the model module
    import, and a spaCy pre-E966 `add_pipe` shim (no spaCy wheel installable on Python 3.12
    accepts the trusted test's own bare-callable `add_pipe`).
  - Two candidate-fail-closed loader guards: autolamella missing-file, and the `py` task whose
    pytest shim shadowing scored 1.0 on an empty submission.
  - Exclusions: pymc3 (Theano-PyMC 1.1.2 cannot build on the pinned Python 3.12 and conflicts
    with the environment's numpy 2.x stack), conky_manager (the prompt declares a bash script,
    the test drives an undeclared Python generator), gather_tree (the prompt's stated traversal
    contradicts both the hidden tests and the real TensorFlow-Addons kernel).
- Evidence: `scripts/repro_driver.py` verdicts and per-task repair notes; both are archived here
  as procedure, the per-task test and reference content stays in the release.
- Interpretation and limitations: the exclusion set is a judgement about inventing semantics the
  spec does not state, not a claim that the tasks are unsolvable.
- Decision and next action: build the release.

### 2026-12-15 11:00 UTC - Build, validate, and publish the repaired release

- Question or hypothesis and reason for trying it: does the repaired cohort pass a two-sided
  gate (empty → 0.0, reference → 1.0) in the extended grader environment?
- Published source revision: this branch, commit as published.
- Command or material configuration:
  - `scripts/build_release.py` writes the repaired rows from the pinned parquet plus the repair
    records and the new lock, and emits a receipt that lists every changed and excluded ID.
  - `scripts/build_validation_rows.py` and `scripts/build_r2_rows.py` assemble empty and
    reference submissions per changed task for the validation driver.
  - `scripts/repro_driver.py` grades them.
  - `scripts/publish_qc_release.py` uploads the parquet, card, and manifest to the private
    dataset repository and verifies the committed bytes by read-back hash.
- External inputs and artifact references: the extended grader lock
  `s3://marin-us-east-02a/marin/images/env-fc2c155fd0c2eb6c/2026.10.08/requirements.lock`, built
  by job `qc-curriculum-grader-env-20261215-v1`. It adds rasterio 1.5.2, gensim 4.4.0,
  spacy 3.8.16, and pscript 0.8.1 to the declared pins; `EXCLUDE_NEWER` stays 2026-10-14.
- Result: the release
  `open-athena/task-trove-curriculum-easy-qc-20261215-v1` @
  `02b5efb80f2cb814a42a3d1cdb148d1d7ac0657f` holds 502 rows (480 byte-identical to the pinned
  source, 22 repaired, 3 excluded with evidence in `manifest.json`). Validation jobs
  `qc-curriculum-validation-repaired-20261215-v1` and
  `qc-curriculum-validation-riocogeo-20261215-v1` score all 22 repaired tasks 0.0 on
  an empty submission and 1.0 on an authored reference solution. Empty submissions of valid
  tasks now score a covered 0.0 instead of failing as invalid tasks.
- Evidence: `tasks.parquet` sha256
  `3cb118b64c6bde0bed6c92ffbfc1879f801d5bf160d12bbfaf0ae5273d386fb1`, read back after upload.
- Interpretation and limitations: the reference solutions were authored by the lane, so the gate
  proves the graders accept a correct deliverable and reject an empty one; it does not measure
  what a policy would score.
- Decision and next action: hand the release pin and the extended lock to the coordinator for the
  next selection, and record the pin in Marin (PR #13496).

## Final decision

- Selected approach and evidence: repair the task specs and the grader environment together, keep
  the unrepaired rows byte-identical, and exclude three tasks with fail-closed evidence. The
  two-sided validation gate is the evidence.
- Rejected alternatives and why: an environment-only change leaves 11 module-contract defects and
  the two bootstrap defects failing closed; a spec-only change cannot install the missing grader
  dependencies; re-pinning the whole source would lose the launch27 comparison baseline.
- Marin contribution PRs: `marin-community/marin#13496`.
- Reproduction instructions: from the pins above, run the scripts in `scripts/` in this order —
  `build_release.py`, `publish_qc_release.py`, then `build_r2_rows.py` (or
  `build_validation_rows.py`) and `repro_driver.py` for the gate. The build needs the repair
  records under `<repairs>/<batch>/<short id>/`, which hold the replacement verifier test, any
  tests-directory conftest, and the reference solution for each repaired task. Those files are
  task content from a dataset that is private pending release, so they are not published here;
  the release itself carries the resulting specs and `manifest.json` names every changed ID with
  its reason.
- Remaining uncertainty: the extended lock adds four packages to a source-wide lock, so tasks
  outside the 25 also move to the new environment on the next curation run.
