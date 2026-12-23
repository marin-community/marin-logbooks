---
title: "How should Big Mochi 2 allocate GPUs and schedule rollouts?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/174"
related_issues:
  - "https://github.com/marin-community/marin/issues/12798"
  - "https://github.com/marin-community/marin/issues/13731"
  - "https://github.com/marin-community/marin/issues/13515"
  - "https://github.com/marin-community/marin/issues/13560"
  - "https://github.com/marin-community/marin/issues/13569"
  - "https://github.com/marin-community/marin/issues/13613"
  - "https://github.com/marin-community/marin/issues/13252"
  - "https://github.com/marin-community/marin/issues/13218"
  - "https://github.com/marin-community/marin-logbooks/issues/140"
  - "https://github.com/marin-community/marin-logbooks/issues/142"
research_branch: "codex/174-prime-rl"
marin_base_revision: "3e96f12aa9ef043191a67baa3f514c9143df6941"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# How should Big Mochi 2 allocate GPUs and schedule rollouts?

[Learner and serving layouts](geometry.md) · [Implementation experiments](geometry-experiments.md) · [Why the learner waits](baseline.md) · [Prime-RL adoption review](adoption.md) · [Scheduling and adoption experiments](experiments.md) · [Reproduce the checks](probes/README.md)

## Question and decision criteria

**Keep MarinSkyRL and Levanter for Big Mochi 2.** Test which GPU allocation and rollout schedule reach a fixed held-out score in fewer GPU-hours. The learner updates the model. Inference engines generate the responses it learns from. Giving more GPUs to the learner can leave it waiting longer for the next batch.

[Big Mochi update 67](https://github.com/marin-community/marin/issues/12798#issuecomment-7779141548) spent 19.4 of 25.1 minutes waiting for a batch. The last required group came from SWE-rebench. The other eight task families had been ready for at least 37 minutes. Each update needs 128 groups in fixed proportions. One group contains eight responses to a prompt.

Start two comparisons in parallel.

* [GPU layouts](geometry-experiments.md). Make the learner mesh, inference engine size and weight transfer plan explicit. Test how the learner orders packed sequences before moving GPUs between roles. For a 500B–2T mixture of experts, check which layouts fit and recover before comparing speed.
* [Rollout scheduling](experiments.md#1-can-we-prevent-the-last-missing-group-from-holding-up-a-batch). Measure what delays the last required group. Test starting slow tasks earlier and limiting concurrency with [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/concurrency.py#L403-L461), separately and together. Keep [completion refill](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L713-L766) and the family quotas fixed.

[The proposed adoption rule](experiments.md#4-would-a-broader-orchestration-change-repay-its-cost) requires a change of orchestration to save at least 20% of GPU-hours to the same held-out score compared with the best Marin-only change. Require equivalent recovery and an upgrade path without a permanent fork. The matched training comparisons are pending.

## Baseline

[Big Mochi finished 200 updates](https://github.com/marin-community/marin/issues/12798#issuecomment-7840461170) on 64 Levanter learner GPUs and 576 rollout GPUs. At [checkpoint 190](https://github.com/marin-community/marin/issues/12798#issuecomment-7836185209), 668 saved groups had payloads. Only seven were ready for the 16 SWE-rebench slots. Aggregate queue depth cannot predict when this batch will be ready.

The [public training record](https://github.com/marin-community/marin/issues/12798) describes the actual run. [Marin main at 3e96f12](https://github.com/marin-community/marin/tree/3e96f12aa9ef043191a67baa3f514c9143df6941) supplies the archived source and CPU tests. [The Levanter run branch](https://github.com/marin-community/marin/pull/13398) is separate. The exact final production launch revision still needs verification before a paired run.

## Entries

### 2026-12-23 14:17 UTC - Preserve the comparison inputs

[Issue #174](https://github.com/marin-community/marin-logbooks/issues/174) tracks the adoption decision. The initial investigation and CPU checks predate this archive. The [reproduction instructions](probes/README.md) identify the original source versions, test selections and synthetic inputs. The scripts preserve those fixtures and reconstruct the public PR analysis without publishing contributor identities. No live training job or integration is attached to this branch.

### 2026-12-23 14:18 UTC - Check what an adapter would change

These observations came from the December 23 investigation before #174 opened. [The archived scripts](https://github.com/marin-community/marin-logbooks/tree/05b9a780ae59de18aa3c685f8cd60c81877cd29f/logbooks/174-prime-rl/probes) preserve the fixtures with formatting changes. [The test instructions](probes/README.md) identify the two original checkouts, dependencies and commands. Each probe ran separately on Linux CPU with Python 3.12. No checkpoint or accelerator was involved.

| Question | Observed result | Consequence |
|---|---|---|
| Can we request a cap without surrendering admission? | [The controller probe](probes/cap_probe.py) supplied 256 active episodes, 64 waiting requests and 12 synthetic polls. The proposed cap fell to 217. Pausing prevented further recommendations. After 50 finishes, 206 active plus eight new responses fit. | The callbacks support observation without cancelling work. The numbers are invented inputs. No Marin speedup follows from 217. |
| Do the same rewards lead to the same credit? | A [Marin group](probes/marin_probe.py) had one pass, six graded failures and one masked infrastructure failure. RLOO-N assigned +1, −1/6 each and 0. [Prime GRPO](probes/prime_probe.py) saw the same seven eligible rewards and assigned +6/7 and −1/7 each. | Scaling differs even with identical eligibility. Keep Marin’s leave-one-out computation for the comparison. |
| Is a mask enough to reconstruct a batch? | A prompt, two actions at version 7, a tool observation and two actions at version 8 gave mask `011011`, RL weights `001001` and ages `−1,2,2,−1,1,1` at version 9 in [Prime’s conversion](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/payload.py#L565-L608). The fixture gave two of four actions zero advantage. All four retained their mask, while only two kept positive RL weights. | Fetch raw tokens, masks, versions, rewards and sampling probabilities before conversion. Preserve the global mask denominator independently of nonzero weights. |

Prime’s orchestrator and transport CPU suites passed 379 tests with one skipped vision test. Four MarinSkyRL test files passed 131. Initial missing inference imports and socket restrictions were resolved before those measurements. The smaller preliminary Prime run is excluded. [Coverage by module](evidence/coverage.csv) and [the comparison](adoption.md) identify the branches still needing direct integration and failure tests.

### 2026-12-23 14:19 UTC - Reconstruct public adoption evidence

At [source commit 05b9a78](https://github.com/marin-community/marin-logbooks/tree/05b9a780ae59de18aa3c685f8cd60c81877cd29f/logbooks/174-prime-rl/probes), `probes/cohorts.py` aggregates public PR metadata. Replaying the aggregation on the original 1,324 PRs and the 105 fork discussions reproduced 663/1,219 same-repository merges and 14/105 fork merges within 21 days. In the narrower outside group, 6/93 merged and 7/93 met the public response proxy in that period. Branch origin and GitHub association are imperfect indicators of contributor status.

The [monthly counts](evidence/cohorts.csv) omit account identities and source text. The [research milestones](evidence/paper_milestones.csv) compare 12 public merges for three techniques. Each had at least one earlier implementation elsewhere. Check the totals, dates and coverage arithmetic from this directory with `uv run --no-project --python 3.12 python probes/summarize.py`. A fresh run of `probes/cohorts.py` against GitHub returned identical aggregate rows and 506/688 merges by the top five authors. The [adoption review](adoption.md) explains why these observations favor a small pinned integration and two upgrade rehearsals.

### 2026-12-23 14:22 UTC - Choose the first comparison

[The production timeline](baseline.md) identifies the last missing family. It leaves the cause of each delay unresolved. [The proposed experiment](experiments.md) records that cause and compares a fixed or adaptive concurrency limit crossed with two ways to choose the next family. It retains the nine quotas and measures the complete cost through evaluation and recovery.

Only move to a larger Prime integration if it offers additional value over the best Marin-only change. The [replay checks](experiments.md#2-can-a-prime-sample-reproduce-a-marin-update) must pass before changing how batches reach Levanter. A separate memory experiment can proceed when profiling shows that payload movement is costly.

### 2026-12-23 14:41 UTC - Check how one policy can span racks

The [equal-traffic replay](https://github.com/marin-community/marin-logbooks/blob/ac42632e71e492fca07fd00e02a0c1b8f4c2e21c/logbooks/140-mochi-levanter/notebook.md#L2310-L2354) changed the priority of [the original scale experiment](experiments.md#5-will-it-fit-at-1t-or-2t). At fixed total GPUs and clients, two smaller engines lost to one larger engine on that trace. The better per-GPU result from a different workload cannot select an engine width. Address layout feasibility alongside the first scheduling experiment.

Published [the CPU probe at 3f54d68](https://github.com/marin-community/marin-logbooks/blob/3f54d6808c75ac8ca03914902daf2d3d9b605817/logbooks/174-prime-rl/probes/geometry.py) before execution. Ran [the placement, packing and publication command](https://github.com/marin-community/marin-logbooks/blob/3f54d6808c75ac8ca03914902daf2d3d9b605817/logbooks/174-prime-rl/probes/README.md#placement-packing-and-publication) twice on Linux CPU with Python 3.12.3, NumPy 2.3.5 and Pydantic 2.14.0. Standard output matched byte for byte. No checkpoint, network transfer or device allocation entered these synthetic cases.

* The NVLink role planner rejected 128 and 256 learners as single claims. Domain-sized claims fit arithmetically. [Two 128-GPU shapes](geometry.md#two-ways-to-spend-128-learner-gpus) separate the cost of cross-domain expert traffic from the cost of replicated state.
* The splitter reconstructed four replay channels in 20 cases. This leaves global gradient weighting and optimizer equivalence untested.
* With two identical 64-way banks and 32 serving engines of width 16, [rotating which copy advertises each layer](geometry.md#which-rank-should-send-each-expert) increased expert senders from 64 to 128. It also raised maximum group membership per receiver from five to nine. Compare memory and verified pause time before adopting a source rule.

### 2026-12-23 14:46 UTC - Check Prime’s pack assignment under two synchronization assumptions

[INTELLECT-4](https://www.primeintellect.ai/papers/intellect-4.pdf#page=8) motivates balancing total work per data rank. Published [the order probe at c9101b5](https://github.com/marin-community/marin-logbooks/blob/c9101b587141ec780a6bd04185947f08685faaba/logbooks/174-prime-rl/probes/pass_order.py) and ran [the reproduction command](https://github.com/marin-community/marin-logbooks/blob/c9101b587141ec780a6bd04185947f08685faaba/logbooks/174-prime-rl/probes/README.md#does-the-order-of-packs-within-a-lane-matter) twice on Linux CPU, Python 3.12.3, NumPy 2.3.5 and msgspec 0.21.1. Both runs printed identical results. The external inputs were the pinned [Prime planner](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/trainer/rl/planner.py) and [type definitions](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/batch/types.py). All lengths are synthetic.

On the uneven eight-lane fixture, Prime’s partition reduced the median maximum lane total from 1.64 to 1.23 times the mean, but the median sum of pass maxima held at 2.46 times the same mean. Sorting the assigned packs by cost within each lane lowered the latter to 1.33. [The example](geometry.md#when-do-lanes-have-to-wait) shows why the point at which ranks wait matters. Measure pass-level stalls on real batches before treating this proxy as predictive.

### 2026-12-23 14:49 UTC - Set the next comparison

[The implementation sequence](geometry-experiments.md) separates configuration, serving, replay order, placement, publication and recovery. Restore the original layout exactly in the first change. Compare a wider single learner with two synchronized copies only after validating tensor ownership. Retain fixed fleet cost and held-out learning as the decision criteria.

### 2026-12-23 14:52 UTC - Keep completion refill in the control

A cross-check against [the five-family study](https://github.com/marin-community/marin-logbooks/blob/6f18bc185a767a364d72f5d3d7ed0d78e7118d5d/logbooks/142-mochi-refill/notebook.md#L738-L755), [the draft preset](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_rl.py#L457-L465) and [the actual capacity check](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L713-L766) corrected the proposed DeepSeek comparison. Marin already releases slots as individual responses finish. Preserve that behavior in both arms. Test which eligible family receives the next group and separate capacity waits from eligibility waits. The earlier five-family age comparison found 24.3% more normally graded tokens with nonzero advantage per second overall and 18.7% more on shared prompts. Neither figure estimates a scheduling gain on the nine-family run.

## Final decision

**Pending a matched live comparison.** A whole-stack migration would combine changes to the software, objective, task mix and recovery in a single comparison. Measure the scheduling hypothesis in parallel with the layout work. Resolve the learner, serving and weight transfer plans before deciding whether to replace any part of MarinSkyRL. There is no Marin contribution PR, upstream request or new training run.

Next, pin the production launch, verify the resolved plan for both supported sizes and identify the last missing family through complete evaluation cycles. If sandbox availability or grading accounts for the wait, test that constraint before changing inference concurrency.
