# Seed-task rollout program: plan

Tracking issue: marin-community/marin-logbooks#155. Reproduction branch: marin-logbooks `codex/155-seed-task-rollouts` (`logbooks/155-seed-task-rollouts/`). Every lane in this program reads this file first. The coordinator owns it; lanes propose changes over rhizome and never edit it.

## Goal

Every teacher sees every runnable task in the v4 seed-task pool at least once: the full task × teacher cross product, eight rollouts per task. The work runs in passes so that usable data lands early (see Task assignment). Grade every rollout that has a grader, and publish the traces privately to open-athena as SFT and distillation data.

## Inputs

- Pool: `s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/seed_tasks.parquet`, with `manifest.csv` alongside. 747,523 rows, 68 sources. The private HF copy is `open-athena/seed-tasks-frontier-rollouts-20261217@eb53685e`.
- Runnable: the 62 GREEN sources (631,855 rows) and Open-DeepResearch (2,216, live search). The 4 GREEN-NOGRADER sources (110,000 rows, Ricardo Stage 3 among them) also get rollouts but no grade. FACET geoguesser (UNFIXABLE, 3,452) is out.
- Teachers: the serving configs in marin PR #13659 (`experiments/evaluation/serve/models/`). Use those configs as they are: maximum reasoning effort, with compilation and CUDA graphs on.

| Teacher | Layout per replica | Max context | KV tokens | Context class |
|---|---|---|---|---|
| DeepSeek V4.1 Flash 1214 | 1 node, TP8 | 262,144 | 7.3M | 262k |
| Amazon Ergo 1.0 | 2 nodes, DP2 x TP8 | 262,144 | 5.5M | 262k |
| Mistral 5 Flash Preview | 1 node, TP8 | 262,144 | 4.4M | 262k |
| Kimi K3.1 Pro REAP-50 | 2 nodes, TP8 x PP2 | 262,144 | 1.2M | 262k |
| Muse Spark Open NVFP4 | 2 nodes, TP8 x PP2 | 131,072 | 5.9M | 131k |
| Inkling 2 Small | 1 node, TP8 | 131,072 | 0.23M | 131k |
| GLM-5.3 AWQ INT4 | 1 node, TP8 | 131,072 | 0.25M | 131k |
| Tencent Hy4 NVFP4 | 1 node, TP8 | 98,304 | 0.11M | 96k |

## Rules for the data (user rulings, 2026-12-22)

1. **No license bans in this program.** Record the license in the data instead:
   - every rollout row carries the task's license and license lineage;
   - it also carries the teacher model's repo, revision and license.
2. **License lineage comes from the Atlas.** Map each pool source to its Atlas source id and copy that source's license verdict and lineage from the live catalog (`https://atlas.oa.dev/api/sources` and the Atlas receipts). Do not run a license resolver in this program. A source with no Atlas entry carries the pool's own `LICENSE` value and `atlas_source_id = null`.
3. **Evals:** only the fuzzed variants of the 7 eval families are in the pool, never the originals (`rdolmedo/synth-data@d1498ae`). The pool-filter lane verifies this on the parquet. If any original item is present, it removes it and records the count.
4. **Sandboxes:** each agentic task runs in the environment its own spec declares (the `ENVIRONMENT` column: image or Dockerfile, with its CPU, memory and disk). Do not resize them. Fit concurrency to the quotas, not the other way round.
5. **Teachers stay in their own regions** as far as possible. Each teacher is served in one region. Copy weights to another region only when a teacher's queue needs more nodes than its home region can give, and record each copy.

## Capacity

| Resource | Amount | Use |
|---|---|---|
| cw-rno2a H100 | 512 GPUs (64 nodes), interactive | Agentic driver jobs (Daytona secrets run here) and four teachers |
| cw-us-east-02a H100 | 256 GPUs (32 nodes), interactive | Non-agentic generation |
| cw-us-west-01a H100 | 312 GPUs (39 nodes), BATCH | Non-agentic generation in preemptible shards |
| GB200 | batch spot only | Short opportunistic non-agentic shards; nothing large |
| Daytona RL org | at most half | Agentic sandboxes |
| Daytona Data org | at most three quarters | Agentic sandboxes |
| OpenCode lanes | up to 10 | The lanes below plus 2 spare |

Never preempt production jobs. Interactive and BATCH priorities as listed. No artificial job timeouts.

## Teacher placement (home regions)

| Region | Teachers |
|---|---|
| rno2a (64 nodes) | DeepSeek V4.1 Flash, Ergo, Mistral 5 Flash, Kimi REAP-50 (weights already staged) |
| 02a (32 nodes) | Muse Spark Open, Inkling 2 Small (one weight copy each from rno2a) |
| west-01a (39 nodes, BATCH) | GLM-5.3 AWQ, Hy4 (one weight copy each from rno2a) |

Every teacher serves both agentic and non-agentic tasks. Agentic driver jobs run on rno2a, where the Daytona secret refs work, and call the teacher endpoints in whichever region serves them. Set replica counts inside each region from the calibration (below), in proportion to each teacher's outstanding output tokens divided by its measured tokens per second per node.

## Task assignment

- **Coverage target:** every (task, teacher) pair, once. No task is skipped for a teacher because of context length. A rollout that runs out of context is recorded with `stop_reason = context_length` and kept, and it is never retried as an infra failure.
- **Passes.** Pass 1 gives each task one teacher, by a seeded balanced assignment (seed `20261222`) within each source, so a complete one-rollout-per-task dataset exists early. Passes 2 to 8 each give every task one more teacher it has not had yet, until all eight are done. Within a pass, the order of the shards is seeded and random.
- **Teacher queues.** Each teacher works through its own shard queue at its own speed. A fast teacher may run ahead into later passes. Pass numbers order the queues but never block them.
- Use the harness the pool already assigned (`pi` or `opencode`) for every teacher, so harness differences do not confound teacher comparisons.
- Shards hold about 2,000 tasks, from one source and one teacher. Each shard writes one output parquet, named by its id. A rerun skips (task, teacher) pairs already written, so preemption only loses the shard in flight.
- The shard ledger tracks coverage per (source, teacher), and #155 reports it.

## Pipeline

1. **Pool filter.**
   - Check the eval rule (only fuzzed variants are present).
   - Join the Atlas license and lineage data.
   - Write the shard manifest: one row per shard, with source, teacher, task ids, region, and agentic or not.
2. **Calibration.**
   - Give each teacher a 500-task mixed sample from its own assignment.
   - Measure batched throughput (tokens per second per node), mean rollout length, and failure rate.
   - Feed the results into the replica counts. The smoke numbers in #155 were measured at 3 concurrent requests and are not a planning basis.
3. **Generation.**
   - Agentic: run on rno2a with Daytona sandboxes.
   - Non-agentic: run on 02a and west-01a.
   - No secrets are needed for non-agentic generation.
4. **Grading.** A separate pass after generation:
   - programmatic graders run on CPU;
   - LLM judges run on the Together GLM-5.3-Flash judge, per the standing source-judge-substitution ruling;
   - graders fail closed.
5. **Publication.** Upload the graded rollouts privately to open-athena per source family, then add a progress and results table to #155.

## Rollout row schema (minimum)

`task_id, source, atlas_source_id, task_license, license_lineage, teacher_repo, teacher_revision, teacher_license, harness, environment_spec, sandbox_org, transcript, stop_reason, prompt_tokens, completion_tokens, turns, wall_seconds, error_class, grade, grader_version, shard_id, run_id`

Every infra failure is recorded with its class and retried in a later shard. It is never scored as zero.

## Code

Build on main's existing rollout and eval path (`lib/marin/src/marin/rollouts/`, `lib/marin/src/marin/evaluation/task_worker.py`, the Harbor and Pi/OpenCode harnesses, and the shellbox Daytona backend). Do not write a parallel rollout system. The driver change goes in one compact PR to main. Run code for this program lives on the logbooks research branch.

## Throughput expectations (to be replaced by calibration)

The cross product is about 5M rollouts: about 2M agentic and 3.9M non-agentic.

- **Agentic.** Daytona concurrency is the bottleneck: at most half the RL org and three quarters of the Data org, with each sandbox sized by its task spec. At about 1,000 concurrent sandboxes and about 15 minutes per task, one pass over the 257k agentic tasks takes two to three days, and all eight passes take about three weeks. Keep the sandbox quota saturated from day one.
- **Non-agentic.** At about 15k output tokens and about 2k tokens per second per node, one pass is about half a day on the H100 fleet, and eight passes take about four to five days.
- Calibration replaces these numbers. If the agentic side is still about three weeks after calibration, the coordinator asks the user about adding Daytona or Iris sandbox capacity.

## Lanes

| # | Lane | Owns |
|---|---|---|
| 1 | seed-rollout-repro | Done: the reproduction branch and the #155 pool post. Next: commit this PLAN to the branch and open the logbooks index PR. |
| 2 | pool-filter | Eval-original check, the Atlas license and lineage join, and the shard manifest |
| 3 | rollout-driver | Driver on main's rollout path (resumable shards, output schema above), calibration runs, one main PR |
| 4 | teacher-fleet | Weight copies to 02a and west-01a, the replica fleets per region, throughput reports |
| 5 | agentic-runner | rno2a and Daytona agentic shards, quota adherence, idle-sandbox purge |
| 6 | nonagentic-runner | 02a and west-01a shards, requeueing preempted BATCH shards |
| 7 | grader | The grading pass and per-source pass rates |
| 8 | pr-babysitter | The driver and fleet PRs |

Lanes 9 and 10 are spare, for repairs.

## Lane rules

- Security block: binding. It is in every brief.
  - Never read personal credentials.
  - Never print key material or credential-bearing variables.
  - Never discuss auth in public posts; token needs go to the coordinator over rhizome.
- No sleep loops; wait with blocking `iris job wait`.
- Register every Iris root with the coordinator.
- Commit and push before submitting a job; record the commit and tree.
- Progress goes on #155 at milestones only. Coordinator check-ins read the shard ledger.
