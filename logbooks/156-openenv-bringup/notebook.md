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

### 2026-12-18 12:00 UTC - GLM-5.3-Flash on 8xH100 and local environment servers

- Question or hypothesis and reason for trying it: the model catalog pins
  GLM-5.3-Flash to 4xGB200 with an FP8 KV cache. The prior GLM synthesis pool
  ran the same weights on `cw-rno2a` H100 nodes, so an 8xH100 TP8 layout with
  its validated flags should serve the model for rollout collection.
- Published source revision: Marin `23173fb11957548fcc3e6bf265294d5162a41bbc`.
- Command or material configuration: submitted through the maintained path,
  `marin-serve iris s3://marin-rno2a/marin/users/benfeuer/models/glm-5.3-flash/46a050bec13002ad29ee795c16e61cf4fa3c4a9c`,
  federated to `cw-rno2a` with `--gpu H100x8 --tensor-parallel-size 8`,
  upstream vLLM 0.34.0, `--max-model-len 262144`, `--max-num-batched-tokens
  16384`, `--gpu-memory-utilization 0.90`, `--kv-cache-dtype auto`,
  `--disable-flashinfer-autotune`, prefix caching, the `glm47` tool/reasoning
  parsers, `--limit-mm-per-prompt '{"image":0,"video":0}'`, interactive
  priority, non-preemptible, 12 h lifetime. Iris job
  `/benfeuer/glm53-openenv`, endpoint `/serve/glm53-openenv`, served model name
  `glm-5.3`. The weights were staged in-region by the prior pool work; a Mac
  dry run validated the shape before submission.
- External inputs and artifact references: public weights
  `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c`. No secret is
  needed; the job reads S3 with Iris-minted CoreWeave credentials.
- Environment and hardware when relevant: one `cw-rno2a` H100x8 node. The
  endpoint is reached through a capability URL minted with
  `iris endpoints mint`, plus a Cloudflare Access user token from the local
  `cloudflared` session; an unauthenticated capability URL returns a 302.
- Result: server registered at 16:51:40 UTC, about 13 minutes after submit
  (DeepGEMM and FlashInfer kernel warmup dominates). `/v1/models` reports
  `glm-5.3` with `max_model_len=262144`. A first chat request with tool schemas
  succeeds. Startup log notes `--kv-cache-dtype auto` on H100 MLA, matching the
  pool's H100 recipe rather than the catalog's FP8 KV cache.
- Evidence: job `/benfeuer/glm53-openenv`; endpoint `/serve/glm53-openenv`.
- Interpretation and limitations: the catalog hardware hint (GB200) does not
  prevent serving on H100 when the KV cache is not FP8; the tokenizer mode,
  parser and vLLM version still come from the catalog entry. Capability URLs
  are Cloudflare-gated, so clients must send `cf-access-token` from a
  `cloudflared` user token (or run inside the cluster).
- Decision and next action: keep TP8 for the sample collection; revisit FP8 KV
  and MTP speculative decoding only if throughput becomes the limit.

### 2026-12-18 12:05 UTC - Local environment bring-up and rollout driver

- Question or hypothesis and reason for trying it: whether each environment
  server starts unmodified at the pin, and what a single generic tool-calling
  client needs per environment.
- Published source revision: OpenEnv `5aa41a8`; the drivers live in
  `experiments/openenv_bringup/` on this branch.
- Command or material configuration: two local venvs: one with OpenEnv plus
  `data_analysis_env`, `finqa_env`, `ortools_env`, `sql_optim_env` and the
  calendar requirements; a second for `agent_world_model_env`. Servers run
  under `uvicorn` on loopback ports. `finqa_env` data comes from
  `snorkelai/finqa-data`; `data_analysis_env` and `agent_world_model_env`
  download their datasets on first use.
- Result:
  - `data_analysis_env`, `finqa_env`, `ortools_env`, `sql_optim_env` and
    `calendar_env` start and reset unmodified.
  - `agent_world_model_env` is broken at the pin with its own lock:
    `fastapi_mcp==0.4.0` calls `mcp.server.lowlevel.Server(name, description)`
    positionally, while the locked `mcp==2.3.0` makes `version` keyword-only,
    so every scenario subprocess dies with `TypeError`. Its persistent MCP
    client also unpacks three values from `streamable_http_client`, which now
    returns two. Local patch: generate each scenario server with
    `FastMCP.from_fastapi(app)` mounted at `/mcp`, chain the MCP app lifespan
    into the FastAPI app, connect to `/mcp/`, and take the first two streams.
    Scenario tools are only reachable through `step(ListToolsAction())`, not
    `client.list_tools()`.
  - The calendar environment has no task suite; its one demo scenario's
    kickoff verifier expects an event on `2026-01-15`, which is stale relative
    to the current date, so that verifier cannot pass as shipped.
- Evidence: `experiments/openenv_bringup/roller.py`,
  `experiments/openenv_bringup/run_env.py`, and the local server logs.
- Interpretation and limitations: local servers are development scaffolding
  for reading rollouts; the production collection runs the same drivers inside
  an in-region Iris job so trajectories are written to S3 from the cluster.
- Decision and next action: smoke one episode end to end, then collect 20 per
  environment.

### 2026-12-18 12:10 UTC - Smoke rollout

- Question or hypothesis and reason for trying it: verify the full path
  (environment tool call -> GLM -> grader) before a batch.
- Published source revision: `experiments/openenv_bringup/` at this commit.
- Command or material configuration: one `data_analysis_env` episode on
  `eval_verified`, seed 0, GLM `reasoning_effort=low`, temperature 0.6,
  `max_tokens` 8192.
- Result: reward 1.0 in three tool calls and 33 s. The model read the CSV with
  pandas, fitted the requested random forest, and submitted
  `concave points_mean`; the dataset grader accepted it. Trajectory shows the
  reasoning-free assistant turns and full tool outputs.
- Evidence: local smoke trajectory, summarized in the issue.
- Interpretation and limitations: the tool loop and reward plumbing work. The
  assistant content is empty on tool-call turns while `reasoning_content`
  carries the model's thinking, which the driver preserves in each record.
- Decision and next action: launch the six CPU-environment batches in parallel
  and prepare the GPU job for `kernrl`.

### 2026-12-18 12:20 UTC - Batch results, part 1: data analysis, FinQA, calendar

- Question or hypothesis and reason for trying it: how GLM-5.3-Flash scores on
  each grader, and whether a low score reflects the model or the grader.
- Published source revision: driver at the next commit in this branch. All
  runs use GLM `reasoning_effort=low`, temperature 0.6, `max_tokens` 8192, with
  the environment prompts as shipped unless noted.
- Result:

  | Environment | Episodes | Score | Reading |
  | --- | --- | --- | --- |
  | `data_analysis_env` (`eval_verified`, seeds 0-19) | 20 | 19/20 = 0.95 | one miss: the model submitted `53.32%` where the prompt asked for a bare number; the grader recorded `miss` |
  | `finqa_env`, shipped interaction | 20 | 4/20 = 0.20 | prose answers score 0 even when they contain the exact gold value |
  | `finqa_env`, bare-number protocol | 20 (seeds 20-39) | 17/20 = 0.85 | two wrong values and one episode with no submission remain |
  | `calendar_env` demo scenario | 20 | 4/5 verifiers = 0.80 each | the model does the task; one verifier expects a stale date |

- Evidence: trajectories in `s3://marin-rno2a/marin/users/benfeuer/openenv/runs/glm53-20261218/`
  (gzipped JSONL with messages, reasoning, tool results, rewards, state).
- Interpretation and limitations:
  - FinQA's grader only accepts a bare number or `\boxed{...}`; any prose answer
    fails `parse_number` even when the value is right. In the shipped
    interaction, 10 of the 16 failures contain the gold number inside a
    sentence. The dataset and reward are otherwise sound: with a bare-number
    protocol the score is 0.85, and the remaining failures are unit errors
    (percent versus fraction) and one missing submission.
  - Calendar has no task suite; the demo scenario is graded by five SQL checks.
    All 20 episodes satisfy four. The kickoff check requires an event on
    `2026-01-15`, which was "next Thursday" when the scenario was written but is
    in the past now, so it can never pass. The model creates the kickoff on the
    current next Thursday (`2026-12-24` in the sampled trajectory). This is a
    stale fixture, not a model failure.
  - Data analysis is the cleanest of the three: the dataset grader is exact or
    tolerance-based, and the only miss is the model ignoring the format rule.
- Decision and next action: report both grader defects in the issue and keep
  the bare-number FinQA variant as the useful measurement.

### 2026-12-18 12:25 UTC - Batch results, part 2: agent world model, and driver fixes

- Question or hypothesis and reason for trying it: whether AWM's 1,000
  synthetic scenarios and its code verifier produce usable rewards.
- Result: 7 of 20 episodes complete with reward 1.0; 12 score 0.0 and one
  scores -1.0. Two environment defects were confirmed by reading the
  trajectories and the generated verifier code:
  - Read-only tasks (for example, "return the top 5 listings") cannot pass the
    code verifier: it compares initial and final database state, so a task whose
    deliverable is an answer has no state delta. One sampled episode searched
    and answered correctly, and still scored 0.
  - At least one scenario's tools and verifier disagree. For
    `booking_and_appointments_1`, `create_service` stores `requires_room` and
    `requires_table` columns, while the verifier requires rows in
    `service_required_resources` for resource ids 1 and 2. The model called the
    tool correctly and the verifier still returned `others`.
- Evidence: trajectory `agent_world_model_env` episodes 1 and 2, and
  `gen_verifier.pure_code.jsonl` for `booking_and_appointments_1`.
- Interpretation and limitations: the verifier is deterministic and its
  feedback is inspectable, but the scenario corpus mixes answer-only tasks with
  state-change tasks and the tool/verifier schemas can drift. AWM needs a
  per-task applicability check before it can serve as an RL environment.
- Driver fixes found by reading the records:
  - AWM scores the episode at `verify` and returns 0.0 at `done`; the driver
    took the last reward, so all outcomes were recorded as 0.0. It now prefers
    the `verify` reward. The already-collected JSONL was re-scored from its
    stored events (7/20 instead of 0/20), and the summary file was rewritten.
  - The SQL-optim driver imported `sql_optim_env.server.tasks` to list task
    ids, which seeds the million-row DuckDB database in the client process;
    task ids are now hard-coded.
  - OR-Tools steps can exceed the client's 60 s message timeout; all clients
    now use 900 s, and the OR-Tools prompt tells the model to submit within
    about eight tool calls.
- Decision and next action: continue with OR-Tools, SQL optimization, and the
  GPU kernel environment; report AWM's defects with the read-only-task and
  tool/verifier examples.

### 2026-12-18 12:30 UTC - SQL optimization results

- Result: 20 episodes over the five bundled tasks (four episodes each), mean
  reward 0.68. Per task: `task_1_basic_antipatterns` 0.90 (four times),
  `task_2_correlated_subqueries` 0.90/0.83/0.83/0.75,
  `task_3_wildcard_scan` 0.69 (four times),
  `task_4_implicit_join` 0.50/0.42/0.50/0.50,
  `task_5_window_functions` 0.50 (four times).
- Reading: the model rewrites the queries and keeps results correct, but the
  composite reward is dominated by non-execution terms. Issue detection (0.25),
  summary quality (0.07), severity labels (0.05) and approval (0.08) give a
  0.45 floor, while measured speedup contributes little because the DuckDB
  tables are small (1.3-5x on millisecond queries). The five tasks are fixed and
  deterministic, so 20 episodes are four repeats of each.
- Interpretation: as a benchmark this measures an LLM's SQL-review prose more
  than its execution-grounded optimization. As an RL environment it offers five
  tasks, a partly heuristic reward, and little headroom; it would need more
  tasks, larger data, and reward weight moved to measured speedup and
  correctness.
- Evidence: `s3://marin-rno2a/marin/users/benfeuer/openenv/runs/glm53-20261218/sql_optim_env.jsonl.gz`.

### 2026-12-18 12:40 UTC - kernrl harness fixes

- Result: the first 20-episode `kernrl` run scored -0.25 on every episode, with
  "Torch not compiled with CUDA enabled" in the correctness step. The task
  image exports `UV_TORCH_BACKEND=cpu` for Marin's CPU workers, so the isolated
  `uv pip install torch` produced a CPU wheel even on the H100 node. The job
  now passes `--torch-backend cu128`, and a second run collects the samples.
  The first run is preserved only as evidence of this harness failure; its
  trajectories are overwritten by the corrected run.
- Also fixed: the environment's `enable_nsys=True` default wedged the request
  thread. NSight Systems spawns children that inherit its pipes, so killing the
  timed-out parent leaves `communicate` waiting forever; a py-spy dump showed
  the worker blocked inside `GPUProfiler.run_nsys`. The job's server now
  constructs `KernelOptEnvironment(enable_nsys=False, enable_ncu=False)`.
- Evidence: Iris job `/benfeuer/iris-run-job-20261218-170608` and the
  `inspect_runs` digest job `/benfeuer/iris-run-job-20261218-172146`.

### 2026-12-18 13:00 UTC - Final samples and per-environment verdicts

- Result: 20 episodes per environment (20 for each FinQA protocol), all with
  GLM-5.3-Flash on the 8xH100 server. Every trajectory, its reasoning, tool
  results, rewards and environment state are in
  `s3://marin-rno2a/marin/users/benfeuer/openenv/runs/glm53-20261218/`
  (gzipped JSONL plus summary files).

  | Environment | Mean score | Reading |
  | --- | --- | --- |
  | `data_analysis_env` | 0.95 (19/20) | clean; one ignored format rule |
  | `finqa_env` shipped | 0.20 (4/20) | prose answers score 0 |
  | `finqa_env` bare number | 0.85 (17/20) | unit errors and one no-submission remain |
  | `calendar_env` | 0.80 (4/5 checks) | stale-date verifier fails every episode |
  | `agent_world_model_env` | 0.35 (7/20) | read-only tasks and schema drift |
  | `ortools_env` | 0.35 (13/20 positive) | nine reference matches, seven infeasible/no-submission |
  | `sql_optim_env` | 0.68 | correctness holds, speedup headroom small |
  | `kernrl` | -0.02 (6/20 positive) | six correct kernels beat 1x; conv/norm init signatures fail |

- OR-Tools protocol: smallest instance of each of the seven problem classes
  (`jobshop 6x6`, `rcpsp j10`, `cvrp n20`, `cvrptw n25`, `tardiness n10`,
  `rostering 4x1`, `timetabling c10`), 90 s and 8 Python calls, then one
  forced "submit now" turn after the fifth model turn. Without the forced turn
  the model never submitted: it spent every call on local search. This is a
  protocol intervention in the harness, recorded here, not a change to the
  environment.
- `kernrl`: the model writes correct and faster kernels for level-1 matmul,
  softmax, batched matmul and layer norm (1.1-2.2x), and fails on conv/norm
  problems where its `Model.__init__` signature does not match the reference.
  Two harness problems found: the task image's `UV_TORCH_BACKEND=cpu` produced
  a CPU torch wheel on the H100 node, and the default `enable_nsys=True` wedged
  the request thread when nsys timed out.
- Verdicts:
  - `data_analysis_env`: candidate for RL and evaluation. 5,000 train tasks,
    a deterministic grader, real pandas work. Needs in-region task-file caching
    and one sandboxed CPython session per rollout. Atlas can wrap the reward
    channel directly; verifyit can run the vendored grader.
  - `finqa_env`: evaluation only. The dataset says not to train on it, and the
    grader requires a bare-number protocol. Useful as a tool-use eval with a
    fixed answer format.
  - `calendar_env`: not an environment as shipped. No task suite, one demo
    scenario, a dense per-call reward, and a stale verifier. Needs a scenario
    corpus and fresh SQL fixtures.
  - `agent_world_model_env`: promising scale, not usable yet. Filter to
    state-change tasks, validate each scenario's tools against its verifier,
    and fix the seed SQL before RL use.
  - `ortools_env`: candidate. The reward is objective and reference-grounded;
    precompute references and baselines (`build_dataset`) so each episode costs
    only the agent's compute. Needs a CPU sandbox with numpy/scipy and a
    harness that forces a submission.
  - `sql_optim_env`: limited. Five fixed tasks; 45% of the reward is prose and
    issue labels. Move weight to measured speedup/correctness and enlarge the
    task set before RL use.
  - `kernrl`: candidate for GPU-kernel RL. Real speedup reward and 89 problems.
    Expensive (compile plus 100-run benchmarks per submission), requires a GPU
    per server, and submitted code runs unsandboxed in the server container.
    Atlas would need a GPU-backed runtime and process isolation; verifyit can
    call the evaluator's reward.

### 2026-12-18 13:10 UTC - Trajectory dataset and code links

- Result: the complete archive is published as the private Hugging Face dataset
  `open-athena/openenv-bringup-glm53-20261218` at commit
  `85a70e9ac346f075bdc34cb6b2adba7f246cc458`. It holds the eight trajectory
  files (seven environments plus the bare-number FinQA variant), their summary
  files, the `kernrl/kernrl.jsonl` traces, a dataset card, and a manifest.
  Publication ran in an Iris task on `cw-rno2a` with
  `--secret-ref secret/tasks/users/me/hf-write`; the job read the S3 prefix
  there and verified `private == true` after upload.
- Evidence: Iris job `/benfeuer/iris-run-job-20261218-180425`; the dataset's
  file list is 19 paths including `.gitattributes`, `README.md` and
  `manifest.json`.
- Interpretation: the archive never passed through the laptop, and the dataset
  stays private under the `open-athena` namespace.
- Decision and next action: link the pinned dataset, the code tree, and the S3
  prefix from the issue body, then report the links.

## Final decision

- Selected approach: the served GLM-5.3-Flash 8xH100 endpoint plus one generic
  rollout driver with per-environment interaction adapters; trajectories are
  archived in-region.
- Rejected alternatives: the catalog's 4xGB200 FP8-KV layout (the H100 pool
  recipe with an auto KV cache is validated and available), per-environment
  bespoke agents (they would confound environment behaviour with harness
  behaviour), and running environment servers on the laptop with a later
  upload (the archive would still have to leave the laptop, so the collection
  jobs are in-region for `kernrl` and the uploads are in-region for everything).
- Reproduction: `experiments/openenv_bringup/` on
  `codex/156-openenv-bringup`, papered by the commands and job identities in
  the entries above. Environment servers follow the OpenEnv READMEs; the two
  AWM and one kernrl patches are described in their entries.
- Remaining uncertainty: sample sizes are 20 per environment and single-model;
  `calendar_env` has only one task; the OR-Tools and FinQA numbers depend on
  the answer protocol; `kernrl` timing depends on the H100 node's state.
- Marin contribution PRs: none yet. The reusable pieces (answer-format
  handling, in-region rollout archive, verify-reward handling) are candidates
  for an Atlas/verifyit integration after the environment defects are fixed
  upstream.
