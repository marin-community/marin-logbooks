# Rebuilding the v4 seed-task pool

The v4 seed-task pool is 747,523 task rows from 68 pinned sources, published as a
13-column parquet. Agentic rows carry a declarative Daytona environment and a
seeded-random `pi` or `opencode` harness; non-agentic rows carry neither. `MODEL`
and `RESPONSE` are empty in every row: these are seeds for rollouts, not
rollouts.

This directory holds every script needed to rebuild the pool from the source
pins, the live-check runners used to prove each source works, the board
generator, and the task-image builder. The notebook beside this README records
the results and the decisions.

The coordinating issue is
<https://github.com/marin-community/marin-logbooks/issues/155>.

## What is committed, and what is not

Committed here:

- source scripts and their small build inputs (`sources.json`, image overrides,
  live-check state);
- no task data, no parquet, no run outputs, no logs, no secret material.

All task data, traces, and reports stay in `s3://marin-rno2a` and the private
Hugging Face dataset listed under [Outputs](#outputs). `sources.json` is the
pinned registry: one entry per source with `repo`, `revision`, license, agentic
flag, and grader. `livecheck_states.tsv` is the board's live-check input, and
`partner_env_overrides.json` / `image_overrides.json` are environment overrides
used by the local-backend checks. Everything else is code.

## Pins

| item | pin |
| --- | --- |
| Marin base | `27aef8fe570184f97748a5da5446d9f11137d3c2` |
| logbooks template revision | `56c182b3c3229220e2b28ff4c418ca331cb7b12f` |
| eval fuzzer | `rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef` |
| fuzz model, 7 eval families | `deepseek/deepseek-chat-v3-0324` |
| fuzz model, WebUniverse-Env | `zai-org/GLM-5.3-Flash` |
| live-check model | `zai-org/GLM-5.3-Flash` (Together) |
| master seed | `20261217` |
| rows per source | `min(20,000, available)`; `ricardo_stage_3` keeps 50,000 |
| task-image registry | `cr.hf.co/open-athena/seedtasks-envs` (six digest-pinned images, below) |

Individual source revisions are in `sources.json` and repeated in each row's
`REVISION` column. The v4 parquet also records the published image digest for
the six sources whose environment is a task image.

## Outputs

| version | location | rows |
| --- | --- | ---: |
| v1 | `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1/` | 247,448 |
| v2 | `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/` | 238,452 |
| v3 | `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3/` | 293,605 |
| v4 | `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/` | 747,523 |

Each prefix holds `seed_tasks.parquet`, `manifest.json`, and `manifest.csv`; v4
also holds `growth_report.json`. The v4 parquet is 618.0 MB zstd with
`row_group_size=10000`.

Private Hugging Face copy:
`open-athena/seed-tasks-frontier-rollouts-20261217` @
`eb53685e31c0d690e3b579b0b4d2c942f61e5288`.

Published task images, all `cr.hf.co/open-athena/seedtasks-envs`:

| source | digest |
| --- | --- |
| `envcommons_enigmadecrypt` | `sha256:550d7d2716c99c4a12765e7097646075fb4c23dbdd68caea9e700bbb943098fa` |
| `baidu_frontier_research_officerl_500` | `sha256:bd79703174d2789671fdf521a813f69d60310b7bebea211d090e2bd10324c9d5` |
| `silicon_evol_silicongym_data` | `sha256:0bd8edb50c2a8c0f997b6116be37318dc1fbf784334775984bdb7c6bcaa00006` |
| `nvidia_nemotron_rl_litmus_bench_v0_3`, `litefold_retroenv_curated` | `sha256:1250ffd9bb5121f91a80210430c4aa279bdd0c5d30405f598ab9d2cc4b795de7` |
| `nvidia_nemotron_rl_agentic_finance_v1`, `nvidia_nemotron_rl_finance_tool_calling_v1` | `sha256:6da210319635bcc9094acb90e1ecc7fb9927f7bfc94cce697417a9c1f3805408` |
| `zhanli_li_dataworld_train_2k_part1` | `sha256:08b5f47a1c4dd8c63e59faa37c6fbadd74f5f10c5fb9d9b6f6bfee859a496e59` |

## Script map

| file | job |
| --- | --- |
| `build_seed_tasks.py` | read a pinned source, render one `TASK` with full context, assign `pi`/`opencode`, extract `ENVIRONMENT`, cap rows, write a per-source parquet |
| `fuzz_evals.py` | build the 7 eval families' fuzzed variants with the pinned `synth-data` method and decontaminate against the originals |
| `fuzz_webuniverse.py` | the same method for WebUniverse-Env instruction rows |
| `merge_validate.py` | merge v1 per-source parquets, write the manifest, assert schema invariants |
| `build_v2_envs.py` | extract `ENVIRONMENT`, `ENVIRONMENT_FILES`, `WORKDIR` for the containerized agentic sources |
| `patch_v2_fixes.py`, `patch_openswe_uc_ss.py`, `patch_sixgym_dbs.py`, `patch_swe_rebench_zlib.py`, `patch_lean_rows.py` | per-source row repairs (Dockerfile flattening, per-task files, binary setup files, Lean theorem text) |
| `merge_v2.py`, `fold_goedel_and_manifest.py` | v2 merge and the goedel/UltraCyber row corrections |
| `build_v3_raises.py` | raised v3 shards: Ricardo Stage 3 to 50k, rebuilt OfficeRL/CUA-Gym/ScaleCUA/NeMo/LiteFold/Spreadsheet rows |
| `merge_v3.py` | v3 merge, including FACET-Terminal rows |
| `build_v4_special.py` | v4 grown shards for Three.js, CUA-Gym and FACET-Terminal |
| `merge_v4.py` | v4 merge: grown shards, the v3 tree, and the published image digests |
| `livecheck_agentic.py`, `livecheck_agentic_partner.py`, `livecheck_nonagentic.py` | live check: seeded tasks, harness or plain chat, grade every answer |
| `livecheck_v4_grown_agentic.py`, `livecheck_v4_grown_nonagentic.py` | live checks for the sources that grew in v4 |
| `livecheck_cuagym.py`, `livecheck_scalecua.py`, `livecheck_nemo_4.py`, `livecheck_officerl.py`, `livecheck_webuniverse.py`, `livecheck_and_build_facet.py`, `livecheck_odr_openresearcher.py`, `livecheck_odr_searxng.py` | source-specific live checks and environment builders |
| `livecheck_crhf_images.py`, `livecheck_crhf_local.py` | check the published task images by pull + unpack, and run three tasks in them |
| `local_livecheck.py`, `local_probe.py`, `local_inventory.py` | local bubblewrap/OCI execution path for agentic rows, used to test off-Daytona runtimes |
| `lean_job.py`, `toolchain_grade.py`, `envcommons_grade.py`, `solve_and_agree.py`, `derive_eval_keys.py`, `regrade_agentic.py`, `report_livecheck.py`, `audit_agentic_livecheck.py`, `audit_counts.py`, `audit_upstream_sizes.py`, `audit_env.py` | graders that need a toolchain or an external ground truth, reference-key derivation, and the audit/report helpers |
| `build_push_batch1.py` | build and push the six task images and write `batch1_digests.json` |
| `gen_board.py` | regenerate `SOURCES-BOARD.md` from `sources.json` + `livecheck_states.tsv`, preserving hand edits |
| `build_readme_and_upload.py`, `publish_v2_hf.py` | build the dataset README and upload parquet/manifest/README to the private HF repo |

## Running a stage

Every stage ran as an in-region Iris CPU job on `cw-rno2a`, wrote only to
`s3://marin-rno2a`, and used this submission form:

```bash
uv run iris --cluster=marin job run --target-cluster cw-rno2a \
  --job-name <job-name> --cpu 8 --memory 32GB --disk 100GB \
  --egress-policy egress_policy_cluster --no-wait \
  -- uv run --no-project --with pyarrow --with fsspec --with s3fs \
       --with huggingface_hub --with pyyaml \
     python <script> <args>
```

Live checks and toolchain graders add the packages they need (`daytona`,
`rdkit`, `numpy`, `Pillow`, `zstandard`, `psycopg`, and the toolchain binaries).
The scripts read runtime service settings from the job environment; nothing of
that kind is stored in this repository.

## Stage commands

The commands below are the argument sets each stage ran with. Job roots are
under `s3://marin-rno2a/marin/users/benfeuer/seedtasks/`.

### 1. v1 extraction

```bash
# 56 public non-eval sources, 5,000-row cap (later raised), v1 per-source shards
python build_seed_tasks.py --sources sources.json \
  --s3-prefix s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1 \
  --public-only --skip-evals --workers 6

# the four private open-athena releases
python build_seed_tasks.py --sources sources.json \
  --s3-prefix s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1 \
  --only OpenSWE-OSS "SWE-Rebench v2.1" Calibforge math_tir --force

# sources that needed a paginated/tree fix (DataWorld, ScaleCUA, ADME, BioActive)
python build_seed_tasks.py --sources sources.json \
  --s3-prefix s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1 \
  --only Zhanli-Li/DataWorld-Train-2k-part1 extreme1228/ScaleCUA \
         EnvCommons/ADME EnvCommons/BioActive --force
```

### 2. Eval fuzzing

```bash
python fuzz_evals.py --sources sources.json \
  --s3-prefix s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1 \
  --model deepseek/deepseek-chat-v3-0324 --workers 24
```

### 3. v1 merge

```bash
python merge_validate.py sources.json \
  s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1
```

### 4. v2 environments

```bash
python build_v2_envs.py --sources sources.json \
  --s3-v2-prefix s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2 \
  --only <14 containerized agentic slugs> --workers 4
python merge_v2.py sources.json \
  s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v1 \
  s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2
```

### 5. v2 row repairs

Each patch script rewrites the v2 parquet and manifest in place; run them in
this order:

```bash
python patch_v2_fixes.py
python patch_openswe_uc_ss.py
python patch_sixgym_dbs.py
python patch_swe_rebench_zlib.py
python patch_lean_rows.py --shipped s3://.../20261217-v2/seed_tasks.parquet \
  --slug goedel_v3 --out s3://.../20261217-v2-goedel
python fold_goedel_and_manifest.py
```

### 6. v3 raised shards

```bash
python build_v3_raises.py
python fuzz_webuniverse.py
python merge_v3.py
```

### 7. FACET-Terminal and the v3 close-out

```bash
python livecheck_and_build_facet.py   # builds rows and runs 6 live tasks
python merge_v3.py                    # second pass, FACET rows included
```

### 8. v4 grown shards and merge

```bash
python build_v4_special.py            # Three.js, CUA-Gym, FACET grown shards
python merge_v4.py                    # grown shards + v3 tree + image digests
```

### 9. Live checks

```bash
python livecheck_agentic.py --s3-v2-prefix s3://.../20261217-v2 --workers 3 --n-tasks 3
python livecheck_nonagentic.py --sources sources.json \
  --out s3://.../seedpartner-livecheck/20261217-v12 --per-source 3
python livecheck_v4_grown_agentic.py
python livecheck_v4_grown_nonagentic.py
python livecheck_crhf_local.py        # three tasks in each published image
```

### 10. Board

```bash
python gen_board.py
```

### 11. Task images

```bash
python build_push_batch1.py           # writes 20261217-v3/published_images/batch1_digests.json
```

### 12. Publish

```bash
python publish_v2_hf.py               # parquet + manifest + README
python build_readme_and_upload.py     # README only
```

## Job names

Recorded job names, in order of the stages above:

| stage | job names |
| --- | --- |
| v1 public extraction | `seedtasks-build-public-v1`, `-v2`, `-v3`, `seedtasks-build-public-fix-v1`, `-v2`, `-v3`, `seedtasks-inspect-v1` |
| v1 private extraction | `seedtasks-build-private-v1`, `-v2` |
| eval fuzzing | `seedtasks-fuzz-evals-v1` |
| v1 merge | `seedtasks-merge-v1` |
| v2 environments | `seedtasks-v2-env-private-v1`, `seedtasks-v2-env-public-v1`, `seedtasks-v2-fix-merge-v2`, `seedtasks-audit-env-v1` |
| v2 repairs | `seedtasks-patch-v2-v4`, `seedtasks-fold-goedel-v1` |
| v3 raises and merge | `seedtasks-build-raises-v1`, `seedtasks-fuzz-webuniverse-v3`, `seedtasks-merge-v3`, `-v3-r2` |
| v3 live checks | `seedtasks-facet-livecheck-v1`, `seedtasks-facet-extract-0..5`, `seedtasks-officerl-livecheck-v11`, `seedtasks-cuagym-livecheck-v9`, `seedtasks-scalecua-livecheck-v9`, `seedtasks-nemo-livecheck-v9`, `seedtasks-webuniverse-livecheck-v8`, `seedtasks-odr-openresearcher-v7` |
| v1/v2 live checks | `seedtasks-livecheck-agentic-v1`, `-v3`, `-v6`, `seedtasks-regrade-agentic-v2`, `seedtasks-livecheck-pg-3600s`, `-pg-6tasks` |
| v4 grown shards and merge | `seedtasks-merge-v4-v4` |
| v4 live checks | `seedtasks-livecheck-v4-nonagentic-v3`, `seedtasks-livecheck-v4-agentic-v2`, `seedtasks-livecheck-crhf-local-v4` |
| images | `seedtasks-build-images-batch1-v6`, `seedtasks-crhf-public-v1` |
| publish | `seedtasks-upload-hf-v1`, `-v2`, `-v2-r5`..`-r7`, `-v2-final`, `-v3-r3`, `-v3-r4`, `-v4-v2`, `seedtasks-readme-v1` |

The non-agentic and toolchain live checks ran under `seedpartner-*` roots
(`seedpartner-livecheck-nonagentic-v2`..`v13`,
`seedpartner-livecheck-agentic-v5`, `seedpartner-solve-agree-v1`,
`seedpartner-local-live-v1`..`v4`, `seedpartner-local-v6`..`v22`).

## Order of operations

v4 is a merge of three inputs: the v3 tree, the v4 grown shards, and the six
published image digests. A from-scratch rebuild therefore goes v1 -> fuzz ->
merge -> v2 (environments, repairs) -> v3 (raises, FACET, merge) -> v4 (special
shards, merge). `merge_validate.py` enforces the v1 invariants (no empty `TASK`,
no non-empty `MODEL`/`RESPONSE`, a valid `HARNESS` on every agentic row, an
empty `HARNESS` on every non-agentic row, and fuzzed-only eval sources);
`merge_v4.py` asserts no null `TASK` and records each source's before/after row
count in `growth_report.json`.
