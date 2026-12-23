# What would we gain by adopting Prime-RL?

[Back to the notebook](notebook.md) · [Marin’s baseline](baseline.md) · [Experiment design](experiments.md)

[Prime-RL’s architecture](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/overview.md#L11-L15) separates a vLLM fleet, a CPU orchestrator running Verifiers environments and a PyTorch FSDP2 learner. Environment workers retain token arrays. The orchestrator sends references over ZeroMQ so trainer ranks can plan their microbatches and fetch their own data. The clearest opportunities for Marin are a controller that adjusts concurrency to observed demand and a way to reduce memory spent moving long trajectories. Swapping all three processes would also change training, sampling and failure behavior.

[Prime’s trillion-parameter report](https://www.primeintellect.ai/blog/rl-at-1t-scale) describes GLM-5 on software engineering tasks, contexts up to roughly 131K, batch 256 and steps under five minutes on 28 H200 nodes. That is evidence of experience at scale. Different models, context distributions, learners, hardware and grading make it unsuitable as a prediction of Big Mochi step time.

## What can an outside contributor expect?

Prime publishes under [Apache 2.0](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/LICENSE), [invites contributions](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/README.md#contributing) and documents its [test suite](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/docs/development.md#test-suite). Outside changes have landed, including [Dynamo integration](https://github.com/PrimeIntellect-ai/prime-rl/pull/3491), [NFS handshake validation](https://github.com/PrimeIntellect-ai/prime-rl/pull/4081), [NIXL wire types](https://github.com/PrimeIntellect-ai/prime-rl/pull/3740) and [separate training and inference dependencies](https://github.com/PrimeIntellect-ai/prime-rl/pull/4688). The [GPU workflow](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/.github/workflows/gpu.yml#L19-L38) restricts PR runs to same-repository branches. A fork author should agree on a way to exercise accelerator changes before investing in one.

A [GitHub sample](evidence/cohorts.csv) retrieved December 23, 2026 includes every PR opened in September (267), October (589) and November (468). Each had at least 21 days of follow-up. The dataset includes drafts. The same-repository and fork rows sum to 1,324. The last row is a subset of forks.

| Source of PR | Opened | Merged in 21 days | Merged by snapshot | Response proxy in 21 days |
|---|---:|---:|---:|---:|
| Branch in the project | 1,219 | 663 (54.4%) | 671 | Unmeasured |
| All forks | 105 | 14 (13.3%) | 17 | 14 |
| Fork with GitHub association `NONE` or `CONTRIBUTOR` | 93 | 6 (6.5%) | 9 | 7 |

The narrower definition excludes submissions with a recorded repository role. Excluding current drafts leaves 6/73. Requiring no same-repository PR by that author during the sample again yields 6/93. Five authors account for 506 of 688 merges by the snapshot (73.5%). [The collection script](probes/cohorts.py) aggregates without writing names.

The response proxy counts a public issue comment or a review by another user with member, owner or collaborator status. It uses GitHub’s `createdAt` field. A review created before the cutoff and submitted later can count. This misses private discussion, some inline feedback, work moved into another PR and reviewers with other roles. Association and draft status reflect the snapshot. Branch origin does not establish employment. Quality, scope, internal coordination and selection into drafts differ. **The observed merge rate cannot predict the fate of a Marin contribution.** It does justify keeping a training launch independent of the timing of upstream review.

## Does Prime ship research faster?

The [milestone table](evidence/paper_milestones.csv) dates selected implementation merges from the first public arXiv date in UTC calendar days. These are identifiable public changes. They differ in scope, backend and sometimes loss variant. They cannot establish first internal use or rank all research output.

| Technique | Prime-RL | Other public implementation milestones, days from preprint |
|---|---:|---|
| [Rollout routing replay](https://arxiv.org/abs/2510.11370) | [136 days](https://github.com/PrimeIntellect-ai/prime-rl/pull/1807) | [slime 31](https://github.com/THUDM/slime/pull/715), [verl 116](https://github.com/verl-project/verl/pull/5185), [SkyRL 152](https://github.com/skyrl-project/SkyRL/pull/1273) |
| [IcePop](https://arxiv.org/abs/2510.18855) | [327 days](https://github.com/PrimeIntellect-ai/prime-rl/pull/3526) | [verl 154](https://github.com/verl-project/verl/pull/5722), [TRL 233](https://github.com/huggingface/trl/pull/4732) |
| [Score centering](https://arxiv.org/abs/2609.20807) | [33 days](https://github.com/PrimeIntellect-ai/prime-rl/pull/4012) | [slime 6](https://github.com/THUDM/slime/pull/2405), [verl 14](https://github.com/verl-project/verl/pull/8010), [SkyRL 39](https://github.com/skyrl-project/SkyRL/pull/2484), [TRL 39](https://github.com/huggingface/trl/pull/7760) |

Prime had all three techniques and another library merged a related implementation earlier in each case. Marin already had [a score-centering prototype](https://github.com/marin-community/MarinSkyRL/pull/700) and [a study](https://github.com/marin-community/marin/pull/9291) three days after the preprint. These are PR opening dates, distinct from the merge dates in the table. [The Mochi loss](https://github.com/marin-community/marin/pull/13402) makes the correction optional. [The refill study](https://github.com/marin-community/marin-logbooks/blob/6f18bc185a767a364d72f5d3d7ed0d78e7118d5d/logbooks/142-mochi-refill/notebook.md#L738-L755) found no reason to enable it for throughput. Keep the ability to test research ideas directly in Levanter.

Prime’s most relevant recent work is specific to rollout scheduling. [Queued share and marginal throughput](https://github.com/PrimeIntellect-ai/prime-rl/pull/4403), [estimating trainer demand](https://github.com/PrimeIntellect-ai/prime-rl/pull/4496) and [using it to size the cap](https://github.com/PrimeIntellect-ai/prime-rl/pull/4495) address a question Marin can measure on the existing stack. The [subsequent bound fix](https://github.com/PrimeIntellect-ai/prime-rl/pull/5072) gives a concrete regression case for an upgrade test.

## How much of the relevant code did the CPU tests exercise?

On Python 3.12 with coverage.py 7.18.0, the Prime orchestrator and transports suites had **379 passes and one skip**. The missing local Qwen3-VL snapshot prevented the vision test. Four MarinSkyRL files covering rollout buffering, archives, batch assembly and RLOO had **131 passes**. The runs used different scopes. There is no repository-wide coverage comparison here.

| Code under test | Statements executed | Branches taken |
|---|---:|---:|
| Prime orchestrator and transports combined | 5,333/7,772 (68.6%) | 1,165/2,270 (51.3%) |
| [Prime concurrency](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/concurrency.py) | 92.1% | 77.4% |
| [Prime dispatcher](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/dispatcher.py) | 54.5% | 28.8% |
| [Prime orchestrator entry point](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/orchestrator.py) | 24.5% | 8.1% |
| [Prime training sink](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/train_sink.py) | 92.8% | 85.9% |
| [Prime payload conversion](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/payload.py) | 88.5% | 82.5% |
| [Marin rollout buffer](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py) | 92.6% | 77.3% |
| [Marin batch assembly](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/batch_assembly.py) | 89.3% | 72.0% |
| [Marin payload storage](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/payloads.py) | 71.9% | 29.2% |

[All reported modules and denominators](evidence/coverage.csv) · [Environment and commands](probes/README.md)

The isolated controller has an explicit callback interface and tests that exercise most of its branches. There is less direct evidence here about transitions across evaluation, missing workers and checkpoints. Distributed or integration tests can cover paths this selection never enters. A passing CPU suite gives no estimate of generation speed, optimizer equivalence or resilience under real network faults.

## Which abstractions are reusable?

| Boundary | Useful part of Prime | Why a direct substitution changes the experiment |
|---|---|---|
| Demand | [Controller callbacks](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/concurrency.py#L403-L461) and [trainer capacity](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/trainer_capacity.py) | [Marin’s leases](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L713-L766) reserve an entire prompt group and release individual responses. [Prime’s dispatcher](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/dispatcher.py#L1-L28) shares permits across training and evaluation and can hold finished work. Keep units and release points explicit. |
| Task choice | [TrainSource](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/train_source.py#L64-L74) and [dispatch](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/dispatcher.py) | Weighted random draws do not enforce the nine exact per-update quotas. Marin owns the family cursors, leasing and retry rules. |
| Credit | [Prime’s GRPO](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/algo/grpo.py#L57-L139) and [training sink](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/train_sink.py#L630-L649) | Mean subtraction, removal of empty samples and per-token staleness can change the denominator. Keep [Marin’s RLOO-N](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/utils/advantage_estimators.py#L251-L316) and [token mean](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/mochi_levanter/objective.py#L82-L115) fixed. |
| Data | [SampleBody, SampleRef and plans](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/batch/types.py#L15-L116) | Fetch raw columns before [weight and freshness processing](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/payload.py#L565-L608). [Packing](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/batch/materialize.py#L119-L126) can turn off route replay for a whole microbatch if one sample lacks routes. Require complete routes for the selected path. |
| Recovery | [Rank plan digest and synchronized fetch status](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/trainer/rl/train.py#L782-L819) | Prime can drop individual failed microbatches and continue. [Checkpointing](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/orchestrator.py#L1315-L1337) can warn about omitted arrays. Marin needs an explicit reject, retry or abort before updating, with every admitted group accounted for. |

## What maintenance burden would we accept?

[Prime’s compatibility policy](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/AGENTS.md#L11-L14) protects checkpoint and run-directory reads for three release cycles while allowing Python APIs, configs and CLI flags to change. Between [0.11.0](https://github.com/PrimeIntellect-ai/prime-rl/tree/4cec52773becb94f8717e34be5ad0d61de53b762) and [0.12.0](https://github.com/PrimeIntellect-ai/prime-rl/tree/0c846e03b025a65b3c9a62a439f547a48ecc938a), the [configuration split](https://github.com/PrimeIntellect-ai/prime-rl/pull/4899) moved `ConcurrencyConfig`, and [worker-local storage](https://github.com/PrimeIntellect-ai/prime-rl/pull/4743) and [rank-side planning](https://github.com/PrimeIntellect-ai/prime-rl/pull/4748) changed the batch boundary, including `StepBatch`. Repeat the exercise through [0.13.0](https://github.com/PrimeIntellect-ai/prime-rl/tree/cb83403b1770bbf43717e9014091e3eef3d5dbd5) before depending on these interfaces.

[Marin’s original framework review](https://github.com/marin-community/marin/issues/6162#issuecomment-4622553408) already noted Prime’s replay support and the Verifiers dependency. Marin pursued [router replay and importance sampling](https://github.com/marin-community/marin/issues/6335) in SkyRL. [A later fork audit](https://github.com/marin-community/marin/issues/8048#issuecomment-5243952047) found that upstream had moved or deleted 684 of the 718 files Marin touched. Of 50 open PRs inventoried during the [SkyRL cutover](https://github.com/marin-community/marin/pull/10306#issuecomment-6300221663), 28 were ported, 20 deferred and two omitted. Keep Prime dependencies in a separately pinned process with a small versioned message format. Require evidence that the adapter can be upgraded before making it operationally essential.
