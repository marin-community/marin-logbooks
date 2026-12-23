---
title: "Frontier open-model rollouts on the v4 seed-task pool: runnable source set and reproduction code"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/155"
related_issues: ["https://github.com/marin-community/marin/issues/12649"]
research_branch: "codex/155-seed-task-rollouts"
marin_base_revision: "27aef8fe570184f97748a5da5446d9f11137d3c2"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# v4 seed-task pool

## Question and decision criteria

- **Goal and why it matters.** Issue #155 runs eight H100 teacher models over a
  pool of seed tasks to produce graded rollouts for SFT and distillation. Before
  spending that compute, we need a pool whose rows are answerable, whose agentic
  rows build and run in a real sandbox, and whose answers can be graded. This
  record covers the pool and the code that rebuilds it; the rollout program
  itself is the issue.
- **Baseline and alternatives.** A per-source dump would not have full context,
  a uniform harness assignment, or gradeable answers. The alternative we
  rejected was routing builds through Atlas; the task asked for a quick,
  clean unification of the incoming formats instead.
- **Evidence needed to choose.** For every source: a pinned upstream revision, a
  rendered `TASK` with all needed context, an environment for agentic rows, and
  a live check where the row's own grader returns a real score. "Green" is that
  live check passing; "unfixable" needs a concrete, evidenced cause.
- **Constraints.** One row per task; `MODEL` and `RESPONSE` empty; seeded random
  `pi`/`opencode` harness on Daytona DATA for agentic rows, none for
  non-agentic; 5,000-row seeded subsets for large sources (later raised to
  20,000); eval benchmarks enter only as fuzzed variants.

## Baseline

- **Date:** 2026-12-17.
- **Published source revision:** per-source pins in `repro/sources.json`, each
  repeated in the parquet `REVISION` column.
- **Configuration, command, and external inputs:** `repro/README.md` lists every
  stage command, its Iris job names, and its output prefix. Fuzzing uses
  `rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef`.
- **Environment:** each stage ran as an in-region Iris CPU job on `cw-rno2a`
  (8 CPU, 32 GB RAM, 100 GB disk) writing to `s3://marin-rno2a`. Live checks ran
  agentic rows on Daytona DATA and non-agentic rows as plain chat calls, both
  with `zai-org/GLM-5.3-Flash`.
- **Result:** v4 is 747,523 rows from 68 sources in one 13-column parquet,
  published to `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/`
  and to the private dataset
  `open-athena/seed-tasks-frontier-rollouts-20261217` @
  `eb53685e31c0d690e3b579b0b4d2c942f61e5288`.
- **Limitations:** five of the seven fuzzed families use a reference-free rubric
  judge rather than a stored answer; their scores are weaker evidence. The environment proof is per source, and several sources needed a
  source-specific repair that is recorded in the row.

## Entries

### 2026-12-17 22:00 UTC - Source resolution and the v1 build

- **Question.** Can every requested source be resolved to an authoritative,
  pinned copy and rendered into one schema?
- **Material command.** `build_seed_tasks.py` over `sources.json`
  (`--public-only --skip-evals`, then the four private open-athena releases),
  followed by `fuzz_evals.py` and `merge_validate.py`.
- **Result.** 68/68 requested sources resolved. v1 merged to 247,448 rows from
  67 sources: 105,935 agentic rows (`pi`/`opencode` about 50/50) and 141,513
  non-agentic rows. The seven eval families were fuzzed to 1,622 rows from 2,372
  generated candidates, with 85 candidates dropped by decontamination and no
  original item included.
- **Interpretation.** Resolving names to pinned releases was most of the work;
  four releases were private and WebUniverse-Env was gated.
- **Decision and next action.** The schema is settled; next is an environment
  for every agentic row.

### 2026-12-18 00:19 UTC - Environments and the v2 pass

- **Question.** What does Daytona need to build each agentic task, and does each
  row carry it?
- **Material command.** `build_v2_envs.py`, then `merge_v2.py`, then the patch
  scripts and `fold_goedel_and_manifest.py`.
- **Result.** `ENVIRONMENT`, `ENVIRONMENT_FILES`, and `WORKDIR` were added. Of
  30 agentic sources, 13 reached 100% coverage immediately and 16 shipped no
  upstream Dockerfile or image. Repairs fixed the flattened OpenSWE-OSS
  multi-stage Dockerfile, the SWE-Rebench binary `.zlib` setup file, per-task
  six-gym databases, the minimal public runtime for math_tir, terminal-grade and
  spreadsheet sources, and the UltraCyber executable subset. The goedel_v3
  rebuild put the frozen theorem into `TASK` for 335 rows and dropped 4,665 rows
  with no statement. v2 settled at 238,452 rows.
- **Interpretation.** The failed sources were mostly missing build context, not
  broken tasks.
- **Decision and next action.** Grow the sample sizes per the 05:15 decision.

### 2026-12-18 10:54 UTC - v3 raise and the source rebuilds

- **Question.** Can the sources cut below their available size be raised, and
  can the hard agentic sources be made runnable?
- **Material command.** `build_v3_raises.py`, `fuzz_webuniverse.py`,
  `merge_v3.py`, then `livecheck_and_build_facet.py` and a second `merge_v3.py`.
- **Result.** Ricardo Stage 3 went to 50,000 rows and three other sources were
  raised to their available size. OfficeRL-500, CUA-Gym, ScaleCUA, the four NeMo
  Gym sources, and FACET-Terminal were rebuilt with decoded per-task files and
  working environments; their six-task live checks returned deterministic
  scores. v3 merged to 293,605 rows.
- **Interpretation.** Source-specific repairs, not a generic converter, were
  what moved these sources to green.
- **Decision and next action.** Grow every source to `min(20,000, available)`
  for the rollout program.

### 2026-12-18 12:38 UTC - v4: 747,523 rows

- **Question.** What changes when the cap is 20,000 per source?
- **Material command.** `build_v4_special.py` and `merge_v4.py`; six task images
  built with `build_push_batch1.py`.
- **Result.** 39 sources grew to `min(20,000, available)`. v4 is 747,523 rows
  (618.0 MB zstd), with six digest-pinned images published to
  `cr.hf.co/open-athena/seedtasks-envs` and recorded in the affected rows. Live
  checks for the grown sources (`seedtasks-livecheck-v4-nonagentic-v3`,
  `-v4-agentic-v2`, `-crhf-local-v4`) exercised three tasks each.
- **Interpretation.** Row growth did not change the set of runnable sources.
- **Decision and next action.** Publish v4 and hand the pool to the rollout
  program.

### 2026-12-18 15:00 UTC - Live-check program and local backend

- **Question.** Which sources actually build, run, keep context, and grade?
- **Material command.** `livecheck_agentic.py`, `livecheck_nonagentic.py`, the
  source-specific live checks, and the toolchain graders (`lean_job.py`,
  `toolchain_grade.py`, `envcommons_grade.py`, `solve_and_agree.py`).
- **Result.** In `v4-manifest.csv`, 62 sources are GREEN, 4 are GREEN-NOGRADER
  (SFT only, nothing to grade), 1 is YELLOW, and 1 is UNFIXABLE. The YELLOW is
  Open-DeepResearch, whose BM25 corpus lacked the facts its tasks ask for; the
  separate keyless-web-search lane then graded it GREEN (5/6 ran, mean 0.60), so
  the live board shows 63 GREEN. The UNFIXABLE is FineEnvs/geoguesser-tasks:
  rows carry panorama metadata but no imagery, and Mapillary access needs a
  registered key. `local_livecheck.py` additionally proved an off-Daytona
  bubblewrap/OCI path for most agentic rows.
- **Interpretation.** The pool supports a graded rollout for every GREEN source,
  with weaker graders flagged. The manifest and the board differ on
  Open-DeepResearch because the board was updated after the manifest was cut.
- **Decision and next action.** Keep the manifest as the v4 record; use the
  board for current state; run the rollouts.

### 2026-12-22 22:45 UTC - Research archive

- **Question.** Can the pool be rebuilt from a clean checkout?
- **Material command.** None run. The scripts, `sources.json`, and the build
  inputs were copied unchanged to `logbooks/155-seed-task-rollouts/repro/` and
  scanned for secret material and personal data before committing.
- **Result.** This branch carries the full chain, the README with commands and
  job names, and no data files. The notebook records the results.
- **Interpretation.** The archive is sufficient to rebuild v4; the published
  artifacts stay in S3 and the private HF dataset.
- **Decision and next action.** Hand the branch and the issue comment to the
  coordinator.

## Final decision

- **Selected approach and evidence.** One 13-column parquet, one row per task,
  seeded harness assignment for agentic rows, fuzzed-only eval families, and a
  per-source live check. v4 is 747,523 rows from 68 sources.
- **Rejected alternatives and why.** Atlas-based builds (not requested, heavier),
  raw per-source dumps (no context or gradeable answer), and shipping original
  benchmark items (contamination risk) were rejected.
- **Marin contribution PRs.** None. The code is research tooling; selected
  pieces can be promoted separately if the rollout program keeps using them.
- **Reproduction instructions.** `logbooks/155-seed-task-rollouts/README.md`
  lists the ordered stages, commands, job names, pins, and output prefixes.
- **Remaining uncertainty.** Five of the 7 fuzzed families depend on a rubric
  judge; two needed solve-and-agree reference keys; the local backend proof is not the production path; and the manifest and
  board disagree on Open-DeepResearch's state.

## Seed-rollout program (2026-12-22)

### 2026-12-22 23:26 UTC - Pool filter and the eight-pass shard manifest

- **Question.** Does the v4 parquet contain only fuzzed eval variants, what Atlas
  license verdict and lineage does each source carry, and what is the exact
  task-by-teacher shard assignment for the rollout program?
- **Pins and inputs.** v4 pool
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/seed_tasks.parquet`
  (sha256 `af8f55779cde0d07b82c8038f916af7cf19d7394d7c14bafc0e69bab8e6da807`),
  live Atlas `https://atlas.oa.dev/api/sources` (snapshot
  `assembly-atlas-2026.11.29-d9b58e3e0d61`), and the #13659 serving configs at
  `4308e862ae4921209fb2fa90a465f8145ea10e90`. `filter_pool.py` revision
  `b00195df091092c06674371cf9de405dc40a5c05`.
- **Material command.** One in-region Iris CPU job on `cw-rno2a`, root
  `/benfeuer/seedtasks-pool-filter-20261222-r5`, 16 CPU / 64 GB / 100 GB. Earlier
  roots r1 (failed on duplicate task ids), r2 and r3 (cancelled for contract
  fixes), and r4 (cancelled for the special-runner rule) wrote nothing.
- **Result.** The eval rule passed with zero removals: all 8 fuzzed sources carry
  their fuzz markers, no original-label rows are present, and re-running the
  fuzzer's 8-gram / CJK-12-character shingle and Jaccard>=0.40 checks against
  the 7 originals flagged zero rows (MEDEC 3,360 originals loaded, BeyondAIME
  100, DiscoX 200, AdTEC 4,993, AdvancedIF 1,645, and the remaining two
  families likewise checked). Nine pool sources map to Atlas source ids; only
  Calibforge carries a live Atlas license receipt (cc-by-4.0, permissive). The
  other eight mapped entries have no receipt in the 2026-11-29 catalog, so they
  keep the pool LICENSE and leave the Atlas verdict and lineage null; the other
  59 sources have no Atlas entry and carry the pool LICENSE with
  `atlas_source_id = null`. The manifest has 744,071 runnable tasks, 5,952,568
  (task, teacher) pairs in eight passes, and 7,616 shards; every teacher has 952
  shards and 744,071 pairs. Standard shards cover 737,393 tasks; SysBench keeps
  `runner=sysbench-default` (1,010) and Open-DeepResearch keeps
  `runner=odr-live-search` (2,216) because upstream ships no image; geoguesser
  (3,452) is the only excluded source.
- **Data defect and resolution.** `TASK_ID` is not unique in v4: 747,523 rows
  carry 702,936 unique ids, 16,385 ids repeat, and 60,972 rows share an id with
  a different task (for example 44 ScaleCUA instructions under one id). The
  filtered parquet therefore carries `POOL_TASK_KEY` (the TASK_ID when unique,
  otherwise `TASK_ID#<content-hash>`), and shards carry `task_ids` for
  provenance and unique `task_keys` for resume and coverage.
- **Interpretation.** The pool is clean on the eval rule, the Atlas join is
  honest about the catalog's missing receipts, and the assignment covers the full
  cross product without context or agentic exclusions. The 7,616-shard count is
  higher than a two-thousand-task target because each (source, teacher, pass)
  group is sharded on its own; small sources necessarily produce small shards.
- **Decision and next action.** Hand the prefix
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/` to the
  rollout driver and the agentic runner. The standard driver skips
  `runner=shard` only; the two special runners go to the agentic-runner's special
  manifest. No rerun is needed unless the Atlas catalog gains receipts for the
  eight mapped sources without one.
### 2026-12-22 23:55 UTC - Atlas license relink by upstream repo id

- **Question.** The first pass mapped only nine pool sources to Atlas ids from a
  hand-written table, and only one of them had a license receipt. Does matching
  by upstream repo id against the live Atlas raise that count, and can the
  license verdict and lineage be copied for the rest?
- **Inputs and method.** The live Atlas payload
  (`https://atlas.oa.dev/api/sources`, 389 rows, snapshot
  `assembly-atlas-2026.11.29-d9b58e3e0d61`) and the published catalog
  (`s3://marin-us-east-02a/marin/rl-data/catalog/production`, 222 admitted
  declarations) are read in one in-region job on `cw-rno2a`
  (`/benfeuer/seedtasks-atlas-relink-20261222-r8`, revision `c0d710972`). Each
  pool source is matched by upstream repo id: the exact owner/name, the upstream
  subset or revision when one repo publishes several declarations, the
  declaration name when it drops the owner, the upstream subset for hub repos
  such as TaskTrove, or an explicit release mapping with its evidence.
  `repro/atlas_relink.py` rewrites only the license columns of
  `sources_license.parquet`, `assignments.parquet`, `shards.parquet`, the shard
  manifest and the README; shard composition is untouched.
- **Result.** Nine sources map to an Atlas id: OpenSWE-OSS
  (`TaskTrove:GAIR__OpenSWE__openswe_oss`, drifted), SWE-rebench v2.1
  (`SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124`), Calibforge
  (`TaskTrove:smartie-calibforge-rebuilt-v1`), the four TaskTrove subsets
  (toolscale-v4, instruction-following citation-v2 and freeform-v2, arc-agi
  python-inductive-v2), FACET Terminal (`FACET-Terminal:.../FACET-Terminal-Tasks-6k`,
  drifted) and ProofNet-Verified (`marcusm117:ProofNet-Verified`). Two more take
  a repo-level receipt without an id: math_tir, from the 56 Nemotron Ultra blend
  declarations that all carry `cc-by-4.0, cc-by-sa-4.0`, and Nemotron Cascade
  IF-RL, from the two Cascade declarations that both carry `odc-by`. Goedel v3
  stays ambiguous: Atlas splits `PrincetonPLI/Goedel-Prover-V3-train` into
  `iter1` and `iter2`, and the pool's opaque `t-<hash>` ids do not say which
  iteration each row came from. Five sources now carry an Atlas license: one
  direct receipt (Calibforge), two from a collapsed declaration's canonical
  parent (TaskTrove citation and freeform), and two repo-level receipts.
  Fifty-six sources have no entry in the live Atlas payload at all, including
  CLI-Gym, BIRD six-gym, ADME, UltraCyber, WebUniverse and MEDEC.
- **Verification.** The rewrite is checked against a backup: shard ids,
  `n_tasks` and `task_keys_sha256` digests are unchanged
  (`dda78a26ce6db0c1`), and the `(pool_task_key, teacher, shard_id)` digest over
  all 5,952,568 assignment rows is unchanged (`2f359c1182b397e9`). Per-source
  methods, basis, candidate lists and collapsed parent ids are in
  `sources_license.parquet`, `license_by_source.json` and
  `atlas/pool_source_matches.json`.
- **Limitation.** The public Atlas endpoint reports 68 pending, 78 excluded and
  20 deprecated rows but does not expose them; the catalog root holds only
  admitted declarations. A source absent from both therefore cannot be checked,
  and the six sources that keep the pool LICENSE do so because Atlas records no
  receipt for them, not because a resolver disagreed.
- **Decision and next action.** The license columns are final for this program.
  If the coordinator can read the pending or excluded Atlas rows, the 56 absent
  sources and the Goedel split are the first candidates to recheck;
  `atlas_relink.py --mode apply` re-runs the join and rewrites only these
  columns.

### 2026-12-23 03:00 UTC - Setup files inlined into a new pool revision

- **Question.** The rollout driver builds each agentic sandbox from the row's own
  Dockerfile plus `ENVIRONMENT_FILES`, and accepts only a JSON object of path to
  file content. Many pool rows instead name their build context externally. Which
  of those contexts can be inlined into the pool, and what does the rest cost?
- **Pins and inputs.** The pre-inline filtered pool
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.parquet`
  (sha256 `0504b6a5f4aa84a28286a8ac4ca0cc93048f44c4915f0adb644e72071b4177f9`).
  Every reference is resolved at its own pinned revision: an HF dataset directory
  at `@<commit>`, an HF archive plus subpath, a FACET zip plus task directory, a
  GitHub `tar.gz/<commit>`, or a seed-file pointer's parquet row.
  `inline_env_files.py` at `35b00c406`; the apply ran revision `2011f4be2` and
  the verify `3ac956ce9`.
- **Material command.** In-region Iris CPU jobs on `cw-rno2a`:
  `/benfeuer/seedtasks-env-inline-survey`, `-survey-r2`, `-survey-r4` (classify
  and cost), `-apply-r2` (write; the first apply was cancelled before any write
  because it began downloading DataWorld's several hundred thousand tiny files),
  `-verify-r2` (read back), `-report-r2` (rebuild the docs).
- **Result.** 9,057 rows across 6 sources were inlined (782 MB of files): FACET
  6,020 at 15 files per task, OfficeRL-500 83 seed files uploaded at their
  absolute `/workspace/...` paths, automation-adapter 1,372, termgrade 1,004,
  six-gym-pg 460, ProgramGym 115 and DataWorld 3. 23,995 rows already carried an
  inline map. The new pool is
  `seed_tasks.filtered.v2.parquet` (747,523 rows, 1.0 GB, sha256
  `ddf26a496444c46074f49055e7b156a0bbd1f0c0297f72c792b0c62df97949c9`). 15,730
  rows keep their external reference because their context does not fit any
  budget one row per teacher can hold: six-gym-sqlite 5,000, six-gym-pg 4,540,
  WebUniverse 4,044, ProgramGym 1,533, DataWorld 586, automation-adapter 25 and
  OfficeRL 2. Measured full-context cost is 212 GB (six-gym-sqlite), 200 GB
  (DataWorld), 129 GB (six-gym-pg) and 74.6 GB (ProgramGym) rows weighted, with a
  336 MB largest single file; WebUniverse is 1-8 MB of web-app files per task and
  most of its references name a subpath its archive does not contain.
- **Verification.** Same row count, identical `POOL_TASK_KEY` and `TASK_ID` order,
  published sha256 equal to the recorded revision, exactly 9,057 changed rows as
  the report counts, no held row changed, and unchanged `shard_id`, `n_tasks`,
  `task_keys_sha256`, source, teacher, agentic flag and harness on all 7,616
  shards. The 5,952,568 `(pool_task_key, teacher, shard_id)` triples are
  unchanged (digest `23ccf5a6`), so resume and coverage identities survive
  the revision. `execution_region` now equals `region` (teacher home) on every
  shard and assignment row, per the 19:00 ruling.
- **Limitation.** A context is inlined whole or not at all: a build context missing
  one file would run the task broken and score a failure that belongs to the
  environment. 896 of 7,616 shards (11.8%) therefore contain at least one held
  row and cannot be dispatched until one of these exists: a prebuilt image per
  source, a fetch-once-per-shard setup-file store, or a dedicated runner. The
  held keys are in `env_inline_unresolved.parquet`, which the driver can subtract
  from a shard's `task_keys`.
- **Decision and next action.** The pool revision is final for this program;
  `seed_tasks.filtered.parquet` and `env_inline/backup/` stay as the rollback
  point. The four large sources need driver-side resolution, which the
  coordinator ruled out for now, so the driver holds them; OfficeRL is blocked
  only on the two rows whose seed file exceeds 32 MB.

## 2026-12-22 23:10 EST — non-agentic runner dispatched (lane 6)

- **Question.** Get every non-agentic (task, teacher) pair into rollouts, in the region where the
  teacher has replicas, keeping every replica busy without waiting on a human between shards.
- **Design.** One slot per serving replica; one long-lived Iris job per slot that works its own queue of
  shards. The driver's per-shard parquet is the resume point, so a preemption loses only the shard in
  flight. 33 slots for 3,776 shards and 3,921,440 pairs: rno2a 4 (deepseek, ergo, mistral, kimi), 02a 2
  (muse, inkling), west-01a 27 (glm 6, hy4 4, inkling-west 4, mistral-west 2, deepseek-west 1,
  muse-w1..w3, ergo-w1..w3, kimi-w1..w4).
- **Placement.** Each teacher's shards split between its home region and west-01a by teacher-fleet's
  node share (inkling 1:4, muse 2:6, ergo 2:6, kimi 2:8, deepseek 1:1, mistral 1:2, glm/hy4 all west),
  spread evenly across every prefix of the pass order so pass 1 lands at its share immediately. Within
  a region, shards are dealt to slots by cumulative task count. 16 in-flight attempts per slot, the
  calibration's batched setting; 3600 s rollout deadline.
- **Smoke, then scale.** Three one-shard roots first. Inkling 3/3 rows in 120 s, hy4 3/3 rows and 15.8k
  completion tokens in 139 s, and the ledger and state records read back correctly, then 33 roots.
- **Findings.** (1) The six home-region teacher jobs were killed externally at 02:38-02:44 UTC and
  resubmitted by teacher-fleet once asked; the 843k home pairs were held rather than re-placed onto
  west. (2) In-cluster probes are the only way to see endpoint registration: the hub lists neither
  rno2a nor 02a nor west endpoints, while each cluster's own controller lists its own. Endpoint names
  are literal `/serve/<name>`. (3) A configuration fault burns a queue fast: Kimi failed all 378 of its
  west shards in two minutes because the driver's `execute_shard` pins `trust_remote_code=False` and
  Kimi's tokenizer ships custom code. The lane's worker now mirrors `execute_shard` with the flag from
  the slot queue and stops a slot after three consecutive fast failures. 373 bogus `failed` records
  were deleted so the ledger reports those shards as pending.
- **Evidence.** Marin `benfeuer/nonagentic-runner` commit `695ec85cd1e` (tree `df2e5b7d089a`), run code
  in `logbooks/155-seed-task-rollouts/nonagentic_runner/`, lane ledger at
  `experiments/active/seed-rollouts/nonagentic-runner/ledger.parquet`, roots in `roots.json`.

## 2026-12-22 23:45 EST — non-agentic runner handed over (lane 6)

- **Change since dispatch.** #13782 grew two fixes the lane needed: `ModelIdentity.trust_remote_code`
  (`4469e0231fa`) and a shard row merge keyed on `pool_task_key` (`a5fb5dcac3e`). The lane dropped its
  own `execute_shard` mirror and declares the tokenizer setting on Kimi's model identity in the run
  config, then resubmitted the 33 slots on `f8c2a37de16` (tree `7a104e6b93c`). The merge-key fix
  matters for data: the pool repeats `task_id` across rows, so the old merge kept one of two tasks
  sharing an id and left the other pending forever. Only Kimi's config identity changed, so the other
  seven teachers resumed their archives.
- **Validation.** Sampler across all eight teachers (one real production shard each, 3-19 tasks, west
  endpoints): every row written, zero failures, including Kimi (3/3, 14,352 completion tokens). First
  real-work rate: DeepSeek rno2a's 1,250-task VeriSciQA shard in 274 s for 144,798 completion tokens
  (528 tok/s on one node). At handover: 18 shards complete across 12 sources, 5,383 rows, zero failed
  shards, every completed parquet's row count equal to its `n_tasks`.
- **Findings handed to the coordinator.** (1) Inkling runs at `max_tokens = 16,384` and 30 of its 126
  finished rows stop exactly at the cap, so a quarter of its data is a truncated answer; three options
  proposed, the calibration setting held pending the ruling. (2) The archive layout costs about six
  small objects per finished rollout (3.7 GB in 114,319 objects for 5,381 rows), a program-level
  storage and listing cost.
- **Durable operation.** 30-minute supervisor (ledger refresh, requeue of a slot whose root is
  terminal with shards that have no complete record) and a 3-hourly per-teacher throughput report, both
  armed as automations; the supervisor's first run was clean. Lane `DONE` written with the ledger,
  roots and status beside it.

## 2026-12-23 02:00 EST — output cap and packed evidence (non-agentic runner)

- **Ruling applied.** Every teacher whose window is at least 131k now runs `max_tokens = 32,768`
  (Inkling, Muse, GLM were at `context//8 = 16,384`). Hy4 stays at 12,288 until its length-stop rate
  passes 5%, and it measured 0 of 45 finished rows. Inkling's truncation was the reason: 30 of its 126
  finished rows stopped exactly at 16,384. After the change, Inkling is 0 of 130 and Muse 0 of 1,111;
  the teachers that already had the cap sit at about 1% (Ergo 0.64, Deepseek 0.95, Mistral 1.00). The
  38 truncated rows were removed so those tasks re-ran under the new cap, and the Muse cap-check shard
  produced an 18,516-token reply the old cap would have cut.
- **Evidence packing.** Moved the fleet to #13782's packing revision (`a8f6ef69c4d`, branch head
  `12f04aa040d`). A shard's finished attempts now pack into one `evidence.parquet` under
  `<archive-root>/<shard_id>/` and the per-attempt archive is dropped. Measured after the first packed
  shard: exactly one object per shard, against 10.7 GB in 315,468 objects for 42 finished shards
  before, roughly 7,500 archive objects per finished shard. The worker and ledger read the packed
  object, with the rollout parquet as the fallback for pre-move shards.
- **Boundary handoff.** The worker carries its submission revision and compares a `handoff.json` marker
  between shards, so later revision moves cost a slot only its boundary and the 30-minute supervisor
  resubmits it. This first move needed a direct resubmission because the running workers predated the
  marker; a code-only change leaves shard identity untouched, so in-flight shards resumed their
  finished attempts from the same archive.
- **State.** 33/33 slots running, 42 shards complete, 27,145 rows, one partial shard on a transient 504
  from a serving endpoint (recorded and retried, never scored zero). DONE rewritten with the evidence,
  the roots, the automations and the open items.
