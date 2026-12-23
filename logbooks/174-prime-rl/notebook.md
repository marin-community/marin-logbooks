---
title: "Can Prime-RL reduce rollout waits for Big Mochi with Levanter?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/174"
related_issues:
  - "https://github.com/marin-community/marin/issues/12798"
  - "https://github.com/marin-community/marin/issues/13731"
  - "https://github.com/marin-community/marin/issues/13515"
  - "https://github.com/marin-community/marin/issues/13560"
  - "https://github.com/marin-community/marin/issues/13569"
  - "https://github.com/marin-community/marin/issues/13613"
  - "https://github.com/marin-community/marin-logbooks/issues/140"
  - "https://github.com/marin-community/marin-logbooks/issues/142"
research_branch: "codex/174-prime-rl"
marin_base_revision: "3e96f12aa9ef043191a67baa3f514c9143df6941"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Can Prime-RL reduce rollout waits for Big Mochi with Levanter?

[Why the learner waits](baseline.md) · [Prime-RL adoption review](adoption.md) · [Six proposed experiments](experiments.md) · [Reproduce the checks](probes/README.md)

## Question and decision criteria

At [update 67](https://github.com/marin-community/marin/issues/12798#issuecomment-7779141548) Big Mochi spent 19.4 of 25.1 minutes waiting for a batch. One family of coding tasks supplied the last group. Eight other families had been ready for at least 37 minutes. Would changing how many tasks run at once help, or should we start slow tasks earlier?

Each update requires 128 groups in fixed proportions across nine task families. A group is eight responses to the same prompt. Marin starts work several updates ahead, so some groups can be ready before an update even begins.

Keep MarinSkyRL for Big Mochi 2 while we measure those alternatives. Test [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl/tree/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c) one component at a time. Keep Levanter, the task mix, grading, replay and weight publication fixed. The target is a 500B–2T mixture of experts (MoE) model.

Compare the current stack, the best small Marin change and a pinned Prime integration. For a change in orchestration, propose requiring at least 20% fewer GPU-hours than the improved Marin control at matched held-out quality. Require equivalent recovery and a way to upgrade without maintaining a permanent fork. No speedup has been measured.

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

## Final decision

**Pending a matched live comparison.** The recommendation for Big Mochi 2 is to keep MarinSkyRL and Levanter. A whole-stack migration would combine changes to the software, objective, task mix and recovery in a single comparison. The isolated controller can test the scheduling hypothesis while preserving those controls. There is no Marin contribution PR, upstream request or new training run.

The next entry should pin the production launch and telemetry coverage, identify the last missing family through complete evaluation cycles and report where its time went. If sandbox availability or grading accounts for the wait, test that constraint before changing inference concurrency.
