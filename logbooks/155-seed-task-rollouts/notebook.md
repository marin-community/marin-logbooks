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

### 2026-12-23 04:00 UTC - Repairing the 15,730 held setup references

- **Question.** The inlining pass held 15,730 rows because their build context did not fit
  one row's budget. What does each held task actually need, and what is the smallest faithful
  way to make its sandbox runnable under the 10 GB Daytona disk cap?
- **Pins and inputs.** The pool revision v2
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v2.parquet`
  (sha256 `ddf26a49...`, 747,523 rows) and its `env_inline_unresolved.parquet` (15,730 keys).
  `env_repair.py` at `2af5885be` (inspect and measure), `0de71fc35` (archive/recipe resolution
  in the build pass), `85a88bd35` (umoci transport), `9e917a505` (chroot fallback).
- **Measurement (Iris `/benfeuer/seed-envrepair-inspect`, revision `2af5885be`).** Per-task
  subset and unique-by-sha256 content, not rows-weighted totals:

  | source | rows | per-task min/median/max | unique content |
  |---|---:|---|---|
  | six-gym-sqlite | 5,000 | 184 KB / 7.7 MB / 257 MB | 578.9 MB in 13 files |
  | six-gym-pg | 4,540 | 188 KB / 6.5 MB / 141 MB | 327.8 MB in 134 files |
  | automation-adapter | 25 | 1.6 MB / 4.6 MB / 47 MB | 111.6 MB in 115 files |
  | ProgramGym | 1,533 | 70 KB / 63 MB / 337 MB | 14.47 GB in 4,592 files |
  | DataWorld | 586 | 289 KB / 64 MB / 5.89 GB | 86.5 GB in 272,855 files |

  The rows-weighted costs reported by the inlining pass (212 GB six-gym-sqlite, 200 GB DataWorld,
  129 GB six-gym-pg, 74.6 GB ProgramGym) were 2.3-3.7x the unique content because one reference
  repeats across tasks and teachers. WebUniverse is one 1-8 MB app archive per task.
- **A correction that changes the fix.** Both six-gym recipes end in `COPY . /workspace/`, so a
  task's database files land flat in `/workspace`, not under the `database/` or `databases/`
  directory the reference names. A shared image that kept the source layout would have run every
  six-gym task with an empty workspace.
- **Decision.** One digest-pinned image per task for DataWorld, ProgramGym, automation-adapter,
  OfficeRL and WebUniverse, and one image per database directory for six-gym (13 sqlite, 15
  postgres). Each image adds one deterministic layer to a pinned base: the task's own files at the
  destinations its recipe copies to, the declared CPU/memory/disk unchanged, and `ENVIRONMENT_FILES`
  emptied. Sources that share a whole toolchain or apt layer build it once per distinct recipe
  variant (ProgramGym's five Go/rust toolchains, WebUniverse's node recipe variants).
- **Limitation.** The image repository is `cr.hf.co/open-athena/seedtasks-envs`. A fine-grained
  read-only token is the one mounted for this lane, so the push is blocked on a write-capable
  token or another pullable registry; that request went to the coordinator.

### 2026-12-23 05:40 UTC - v3: staged setup paths moved under the Dockerfile's context root

- **Question.** The agentic runner found 13,017 rows whose staged setup files sit where their own
  Dockerfile cannot copy them: the inlining pass kept the Hugging Face layout (`environment/...`)
  while the recipe copies from the build-context root. Which rows, and what is each source's real
  context root?
- **Pins and inputs.** Pool v2 (`ddf26a49...`), `env_repair.py` at `5fd20d318` (audit) and
  `d2c33936b` (apply). The runner's counts are at `/benfeuer/seed-agentic-setup-paths-r2`; the
  affected set was recomputed from the pool and each row's `ENVIRONMENT` Dockerfile rather than
  trusted from the count.
- **Result.** 6,019 FACET-Terminal, 4,048 `TaskTrove:laion__toolscale-v4` and 115 ProgramGym rows
  have at least one `COPY` source missing from their staged map as written. All 10,182 are repaired
  by stripping the one extra `environment/` level: FACET copies `task_file/` and `build_scripts/`,
  Toolscale copies `toolscale_runtime.py`, ProgramGym copies `download.sh`, `workspace.tar.gz`,
  `executable` and the harbor scripts. One FACET task also copies a slash-less directory name;
  counting a copied directory as its contents repairs it.
- **WebUniverse's 2,374.** These are an external-reference false positive: the runner's audit
  parsed the archive pointer's JSON keys (`archive`, `decontam`, ...) as staged file paths. The
  honest no-image repairs are the 1,670 rows whose archive carries no setup files (the dead
  reference is cleared) and the rows whose context fits the inline budget (it is carried with
  context-relative keys). The rest need v4 images.
- **Unfixable.** `zhanli_li_dataworld_train_2k_part1:dataworld-p000360-cause-3` and its
  `-consequence-3` twin share a 5.9 GB asset set; with the 5.26 GB `seedtasks-dataworld` base they
  need 11.2 GB, above the 10 GiB sandbox disk. Recorded, not changed.
- **Verification.** Same row count, `POOL_TASK_KEY` and `TASK_ID` order, published sha256 equal to
  the recorded revision, every changed row's map satisfying every `COPY` source of its own
  recipe, unchanged shard identity columns and unchanged assignment triples.
- **Limitation.** Image-based repairs (the other 14,696 held rows' 6,163 images) wait on registry
  write authorization; the build is validated end to end in dry run but stops before the push.

### 2026-12-23 19:45 UTC - v4: digest-pinned environment images for the held rows

- **Question.** With v3's staged-path and no-image repairs published, how do the remaining held
  rows get their setup files inside the 10 GB Daytona disk cap?
- **Pins and inputs.** Pool v3 (`bb4ae0f9...`), staged image set built on cw-us-east-02a with
  `env_repair.py --mode stage` (revision `4f1ce1ab4`; stage store
  `s3://marin-us-east-02a/.../rollouts-20261222/env_repair/stage/`), push job
  `/benfeuer/seed-envrepair-push-3` (revision `7e3f2be9e`, authorized once by the user), apply
  `/benfeuer/seed-envrepair-apply-v4`, verify `/benfeuer/seed-envrepair-verify-v4`.
- **Result.** 4,023 images pushed to `cr.hf.co/open-athena/seedtasks-envs`, each landing on its
  recorded manifest digest. Pool v4 is
  `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v4.parquet`
  (747,523 rows, sha256 `5d470e6f...`). 13,499 held rows now point at a digest-pinned image with
  `ENVIRONMENT_FILES` empty: six-gym-sqlite 5,000 (13 shared database images, files flat in
  `/workspace`), six-gym-pg 4,540 (12 database images), ProgramGym 1,533 (one image per task on a
  shared Go/Rust/CMake toolchain base; 10 toolchain variants built once), DataWorld 572 (one image
  per task over the declared scipy image, data at `/app/data`), automation-adapter 25, OfficeRL 2
  and WebUniverse 1,827 (per-task recipe executed on a real workspace, so the git baseline,
  `add_dev_script.py` and `npm install` results are in the image). Together with v3's 2,024
  no-image repairs, 15,523 of the 15,730 held rows run; 207 are unfixable with evidence.
- **Verification.** Same row count, `POOL_TASK_KEY` and `TASK_ID` order, published sha256 equal to
  the recorded revision, unchanged shard identity columns on 7,616 shards and unchanged 5,952,568
  assignment triples (`23ccf5a6...`).
- **Limitation.** 193 WebUniverse recipes copy `/templates/<stack>/` from the private
  `ghcr.io/webuniverse-nsl/webuniverse-*` base that no longer exists and is absent from the
  archive; two DataWorld rows need 11.2 GB (over the 10 GiB cap); twelve DataWorld rows remain
  unstaged because the 5.26 GB base pull stalled after repeated Hub 429s. All 207 keep their
  original reference and are listed with reasons in `env_repair_report.json`.
- **Decision and next action.** Pool v4 is final for this lane. A follow-up could retry the 12
  DataWorld rows and, if the private WebUniverse base or its `/templates` assets surface, rebuild
  those 193.
