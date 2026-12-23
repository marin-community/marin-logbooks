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

## Question and decision criteria

At [update 67](https://github.com/marin-community/marin/issues/12798#issuecomment-7779141548) Big Mochi spent 19.4 of 25.1 minutes waiting for a batch. One family of coding tasks supplied the last group. Eight other families had been ready for at least 37 minutes. Would changing how many tasks run at once help, or should we start slow tasks earlier?

Keep MarinSkyRL for Big Mochi 2 while we measure those alternatives. Test [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl/tree/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c) one component at a time. Keep Levanter, the task mix, grading, replay and weight publication fixed. The target is a 500B–2T mixture of experts (MoE) model.

Compare the current stack, the best small Marin change and a pinned Prime integration. For a change in orchestration, propose requiring at least 20% fewer GPU-hours than the improved Marin control at matched held-out quality. Require equivalent recovery and a way to upgrade without maintaining a permanent fork. No speedup has been measured.

## Baseline

[Big Mochi finished 200 updates](https://github.com/marin-community/marin/issues/12798#issuecomment-7840461170) on 64 Levanter learner GPUs and 576 rollout GPUs. At [checkpoint 190](https://github.com/marin-community/marin/issues/12798#issuecomment-7836185209), 668 saved groups had payloads. Only seven were ready for the 16 SWE-rebench slots. Aggregate queue depth cannot predict when this batch will be ready.

The [public training record](https://github.com/marin-community/marin/issues/12798) describes the actual run. [Marin main at 3e96f12](https://github.com/marin-community/marin/tree/3e96f12aa9ef043191a67baa3f514c9143df6941) supplies the archived source and CPU tests. [The Levanter run branch](https://github.com/marin-community/marin/pull/13398) is separate. The exact final production launch revision still needs verification before a paired run.

## Entries

### 2026-12-23 14:17 UTC - Preserve the comparison inputs

[Issue #174](https://github.com/marin-community/marin-logbooks/issues/174) tracks the adoption decision. The initial investigation and CPU checks predate this archive. The [reproduction instructions](probes/README.md) identify the original source versions, test selections and synthetic inputs. The scripts preserve those fixtures and reconstruct the public PR analysis without publishing contributor identities. No live training job or integration is attached to this branch.

## Final decision

Open. Start with observation of the scheduler. There is no Marin contribution PR yet.
