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
