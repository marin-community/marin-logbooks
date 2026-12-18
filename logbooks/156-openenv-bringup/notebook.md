---
title: "OpenEnv environment bring-up on H100s"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/156"
related_issues: []
research_branch: "codex/156-openenv-bringup"
marin_base_revision: "23173fb11957548fcc3e6bf265294d5162a41bbc"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# OpenEnv environment bring-up on H100s

## Question and decision criteria

- Goal and why it matters: establish whether seven
  [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environments (pin
  `5aa41a884fae11344a83667fc8c3bd1284f595b1`) can be brought up on Marin's
  H100 fleet, whether their graders are sound on real model rollouts, and which
  are candidates for Marin's RL stack (Atlas/verifyit integration).
- Baseline and alternatives: the prior GLM synthesis pool serving recipe on
  `cw-rno2a` H100 nodes (TP8, upstream vLLM 0.34.0) versus the model catalog's
  4xGB200 TP4 entry; per-environment Docker/Spaces runtimes versus local
  `uvicorn` servers driven from an Iris job.
- Evidence needed to choose: about 20 graded trajectories per environment with
  rewards, read end to end; task-source and license review; throughput; failure
  modes and fixes.
- Constraints and unresolved questions: no object-storage access from a laptop;
  secrets only from `~/Documents/secrets.env`; no modifications to `main`.

## Baseline

- Date: 2026-12-18
- Published source revision: Marin `23173fb11957548fcc3e6bf265294d5162a41bbc`, OpenEnv `5aa41a884fae11344a83667fc8c3bd1284f595b1`
- Configuration, command, and external inputs: see the entries below.
- Environment and hardware when relevant: `cw-rno2a` (H100), `marin` hub.
- Result and evidence: work in progress.
- Limitations: single model (GLM-5.3-Flash), one sample size per environment.

## Entries

### 2026-12-18 11:40 UTC - Task setup and environment survey

- Question or hypothesis and reason for trying it: whether the seven requested
  environments have usable task sources and programmatic graders, which
  determines whether 20 graded samples per environment are meaningful.
- Published source revision: OpenEnv pin `5aa41a8`; this branch is based on the
  Marin revision above.
- Command or material configuration: inspected `envs/<name>/README.md`,
  `openenv.yaml`, server and task modules at the pin.
- Result: the repository is BSD-3-Clause. The seven environments differ in task
  provenance:

  | Environment | Tasks | Reward |
  | --- | --- | --- |
  | `agent_world_model_env` | `Snowflake/AgentWorldModel-1K` (only downloaded), 1,000 SQLite/MCP scenarios x 10 tasks | deterministic DB-delta code verifier through the `verify` tool; optional LLM-judged SQL mode needs an external judge endpoint |
  | `kernrl` | 89 bundled CUDA/Triton problems, levels 1-10 | compile/correctness/speedup against a PyTorch baseline; GPU required |
  | `data_analysis_env` | `FineEnvs/SmolDataEnvs` v1.1 (MIT), `eval` 144 / `test` 250 / verified subsets, files fetched from a public HF bucket | dataset grader: exact, numeric with tolerance, list, `math_verify`; binary 0/1 |
  | `calendar_env` | one bundled demo scenario with SQL seed and SQL verifiers; no task suite | per-step shaped tool reward; task success only via `state(verify_queries=...)` |
  | `finqa_env` | `snorkelai/finqa-data`, 290 questions (downloaded by `download_data.sh`) | fuzzy numeric match, 1% relative / 0.01 absolute, binary 0/1 |
  | `ortools_env` | seven generated problem classes with reproducible instances; `build_dataset` freezes references/baselines | `(naive - objective)/(naive - reference)`; infeasible/crash/timeout -1 |
  | `sql_optim_env` | five bundled tasks over a seeded DuckDB database | composite: speedup 35%, correctness 20%, issue detection 25%, approval 8%, summary 7%, severity 5% |

- Evidence: files cited above in the OpenEnv checkout at the pin.
- Interpretation and limitations: `calendar_env` has no task suite, so its
  sample will repeat one scenario and should be reported as such. `kernrl` is
  the only environment whose server needs a GPU. `agent_world_model_env` and
  `finqa_env` need a one-time data download, which must run in-region.
- Decision and next action: open the coordinating issue
  ([#156](https://github.com/marin-community/marin-logbooks/issues/156)),
  publish this archive branch, then serve GLM-5.3-Flash on `cw-rno2a`.
