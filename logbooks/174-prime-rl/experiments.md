# How to compare Prime-RL with MarinSkyRL

[Notebook](notebook.md) · [Production evidence](baseline.md) · [Adoption and maintenance](adoption.md)

First measure why each family is late. Log the limit Prime would have chosen at the time. No Prime dependency belongs in a Levanter worker. Stop after the first experiment if a small Marin change captures the benefit and there is no independently measured memory or recovery problem to address.

These are proposed changes and decision thresholds. No accelerator comparison has run. Pin the source, rendered configuration, task selection and evaluator for each arm before launch. Record both a source SHA and an execution identity. Keep a separate log of every failed attempt.

| Stage | Smallest useful result | Rough engineering time |
|---|---|---:|
| 1. Dispatch | Attribute the waits and compare four scheduler choices | 1 week |
| 2. Replay | Demonstrate identical learning inputs and updates | 1–2 weeks |
| 3. Transport | Measure where memory and checkpoint time go | 1–2 weeks |
| 4. Orchestration | Measure cost to quality with matched controls | 2–3 weeks |
| 5. Scale | Establish memory fit, placement and update pauses | 3–4 weeks |
| 6. Maintenance | Rehearse two upgrades and establish ownership | 1–2 weeks |

These are planning estimates, excluding queue time, hardware availability and upstream review. Start the maintenance check early. It can rule out a broad migration before the expensive stages.

## 1. Can we prevent the last missing group from holding up a batch?

### Instrument the existing path

1. At [dispatch](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L483-L535), record run, restart, update, policy version, lease and attempt IDs, family, prompt ID and sibling index. Carry those keys through [worker completion](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L445-L461), grading, group commit, expiry, retry and [ordered admission](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L368-L410). Reuse the [worker timing](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L612-L657) and [FineStore rollout fates and update health work](https://github.com/marin-community/marin/pull/13560).
2. Measure queue, sandbox acquisition, model calls, tool execution, grade and commit times with a consistent clock per duration. Distinguish waiting for a free response slot from waiting for an eligible family slot. Record per-engine waiting and running requests, generated tokens, KV cache pressure, trainer requests and evaluation windows. Count a slot returned by a response separately from a group ready for training.
3. For each update, reconstruct when each quota first became satisfiable. Attribute the critical delay to the last required group and the reason it was late. Include cancelled, censored, failed, expired and retried work. Reconcile counts with the trainer. If trace coverage is incomplete, report the missing fraction and leave unsupported causes unknown.

### Add a controller that can only propose a limit

Use the [pinned controller](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/concurrency.py#L403-L461) in a separate CPU process. The local transport only needs timestamped engine snapshots, episode and call completions, active response count, trainer requests and a monotonically numbered limit recommendation. Sample at a fixed interval. Do not call a remote process under the buffer lock.

* Bind `get_inflight` to pending responses, `get_train_finished` to the measured training completion counter and `set_limit` to a recorder. Feed [engine measurements](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/orchestrator.py#L443-L485), `record_call(context, call)` and `record_episode(tokens, calls)`. Calibrate episode units against outstanding siblings before using the cap.
* Match [TrainerCapacity](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/trainer_capacity.py) to actual requests. Call `capacity.shipped(..., requested_at=..., now=...)` and `controller.trainer_shipped()` once per delivered optimizer batch. Check clock domains, warmup, partial groups and zero-work intervals. Pause the controller across pauses that do not represent demand, then resume with current load. Log training dispatched during evaluation separately.
* Keep Prime cancellation and permit retention disabled for this test. A delayed, missing or invalid recommendation should trigger a logged return to the fixed limit. Reject out-of-order updates and reset controller state on restart until save/restore has been tested.

Only after the observation run, allow one optional limit in [`_has_generation_capacity`](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L713-L718). This sketch applies only to completion refill. The actual buffer remains the sole writer of leases.

```python
# Under the buffer's existing condition lock, with units in responses.
size = self.config.samples_per_prompt
hard = self.config.generation_capacity_groups * size
limit = hard if self._soft_limit is None else min(hard, self._soft_limit)
active = sum(map(len, self._pending_responses.values()))
return active + size <= limit
```

The controller can only reduce concurrency below the fixed ceiling. This tests whether easing contention can get the last family ready sooner. Increasing the fleet or hard cap would require a separate experiment.

Validate the soft limit before installing it. Require at least one full group and notify waiters on `_changed`. A decrease below current use lets existing work drain. [`finish_response`](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L751-L766) frees a response while the lease retains its family reservation. Do not change the hard bound, retry budget, [quota checks](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L912-L925), age limit or [rolling eligibility](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L609-L633).

### Separate concurrency from dispatch order

| Dispatch among eligible families in the earliest batch | Fixed generation capacity | Adaptive generation capacity |
|---|---|---|
| Current rotation in [`_lease_slot`](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L720-L739) | A. Existing Marin | C. Prime cap only |
| Start the predicted slowest missing family first | B. Marin priority only | D. Combined |

For B and D estimate the time each family needs to fill its remaining slots using its recent p90 completion time, eligible ready count and outstanding work. Choose the family predicted to finish last. Use only prior observations, break ties by the current rotation and bound starvation. Never substitute a different family to fill an update. Record which choices differ and why.

Extend [the refill simulator](https://github.com/marin-community/marin-logbooks/blob/6f18bc185a767a364d72f5d3d7ed0d78e7118d5d/logbooks/142-mochi-refill/replay.py#L32-L110). Its four-batch generation capacity differs from the later 384/128 = three batches of active responses. Keep the eight-batch dispatch horizon separate. Reproduce the late nine-family mix, 128 × 8 batch, age 16, measured sandbox capacity, per-turn policy changes, retries, barriers and refill during evaluation. Sample identical incoming per-family prompt streams across arms. Simulate new completion times and contention. Replaying fixed output timestamps would hide the effect of changing order.

Calibrate against held-out windows of the current policy, including the last family, admission p50/p95, distribution of ages and pauses. A trace cannot predict changes in GPU contention or generated length with certainty. Validate candidate rankings online. Compare paired windows covering whole evaluation cycles. Report the main effects and interaction. The proposed screen is **20% more normally graded, nonzero-advantage loss tokens per allocated GPU-hour** with quotas intact and no worse recovery, age tails or quality. This screen alone cannot justify migration.

## 2. Can a Prime sample reproduce a Marin update?

Keep [Marin’s task failure policy](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/docs/dev-guide/skyrl.md#L90-L127), [group admission](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/group_admission.py), [RLOO-N](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/utils/advantage_estimators.py#L251-L316), [batch assembly](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/batch_assembly.py#L161-L174) and [PPO objective](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/mochi_levanter/objective.py#L82-L115). Feed the same recorded groups to both paths in isolation. First run the existing path twice to measure numerical variation.

Build one conversion function at the raw [`SampleBody` and `SampleRef`](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/batch/types.py#L15-L116) boundary before [`build_sample`](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/transports/payload.py#L565-L608) or [loss-based pruning](https://github.com/PrimeIntellect-ai/prime-rl/blob/c55ee5ba49d6b2e069126a6e0f19b825c9730f5c/src/prime_rl/orchestrator/train_sink.py#L630-L649). Pair the arrays with a manifest supplied by Marin. Use existing Marin group and batch types downstream.

| Preserve | Check before training |
|---|---|
| Prompt, family, batch, group, attempt, branch, sibling and turn offsets | Stable original order, group boundaries and exact quotas after retry and packing |
| Rewards, eligibility, grading cause, mask, baseline exclusion | Masked infrastructure failures, real agent failures and equal-reward groups remain distinguishable |
| Token IDs, sampled positions, training mask, behavior and old log probabilities, sampler support, temperature and correction weights | Tool observations stay in context. A zero advantage cannot silently remove an action from the denominator. |
| Lease version, actual action version and installed receiver version | Preserve context sentinels. Reject missing or future action versions before age clamping. Keep whole-group admission fixed. |
| Route IDs and their positions, shape and dtype | Replay every captured expert choice, including masked model tokens. Preserve route gaps on tool observations and [predictor ownership across shards](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/mochi_levanter/replay_online.py#L151-L177). |

Use the [multi-turn path](https://github.com/marin-community/marin/blob/7d8c8eeed2a207dda0855a44a0bf8d24865f868c/experiments/post_training/mochi_levanter/replay_online.py#L133-L209) after finalizing advantages. An [earlier six-family window](https://github.com/marin-community/marin/issues/13515#issuecomment-7750895495) had 729 of 7,168 admitted rows spanning policies. The [expired-group replay](https://github.com/marin-community/marin/issues/13515#issuecomment-7751909799) found that an eight-step action mask would recover mostly capped responses. Track per-token ages without changing the expiry rule.

Test all-win, all-fail, one-pass, mixed grading failure, interrupted tool call, two-policy, capped, expired, duplicate and incomplete-route groups. First require exact discrete arrays and matching denominator, reward eligibility and importance ratios within the baseline’s floating-point envelope. Then replay at least five consecutive updates from the same state. Compare per-group losses, gradients by layer and expert, parameter and optimizer deltas and post-restore state. Require no unaccounted missing samples or dropped routes. [Two routing implementations](https://github.com/marin-community/marin/pull/13421) matched first loss with zero drops on 64 GB200s at 262K context, yet by update four the gradient norms were 0.01981 and 0.00661. A first-step loss check would have missed that divergence.

## 3. Does moving payloads save enough memory to matter?

Use [`PayloadStore` and `RolloutReader`](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/rollouts/payloads.py#L47-L129). Compare current driver assembly, references fetched by the driver and references fetched by the consuming learner ranks. Keep the same lease selection, batch plan and route format in all three. Concretely, compare `RolloutReader.read()` with `share()` followed by `read_shared()` on either the driver or learner. Exercise the store’s `checkpoint()` and `restore()` in each arm. Use [Prime’s rank-side planning](https://github.com/PrimeIntellect-ai/prime-rl/pull/4748) as a reference. Measure driver, worker and learner peak resident memory, Ray object-store occupancy, transient copies, bytes on the network, fetch p50/p95, save duration, restore duration and end-to-end GPU-hours. [Marin’s existing decentralized dispatch](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/vendor/skyrl/skyrl-train/skyrl_train/distributed/dispatch.py#L99-L134) explains why the driver can still see a temporary copy.

At [48 layers and eight experts per token](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/grug/moe_hero_ep/heuristic.py#L85-L100), a [dense uint16 route array](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/mochi_levanter/replay.py#L130-L145) alone costs 768 bytes per token. A fully populated 32, 64, 128 or 256 Ki-token row therefore costs 24, 48, 96 or 192 MiB. This is arithmetic before sparsity, padding, replication, compression or other columns. Measure actual bytes and separately reproduce the [shared-host pressure at checkpoint 160](https://github.com/marin-community/marin/issues/12798#issuecomment-7825756729) under isolated test conditions.

Persist a manifest of admitted IDs, lengths, versions, content digests and locations. Verify identical plans across ranks. Retain arrays through fetch acknowledgements and a durable checkpoint or reproducible replay point. Inject worker loss before and after admission, a missing array, duplicate delivery, timeout after fetch, failure mid-save, missing routes and a full driver restart. Compare the next update with an uninterrupted run on the identical batch. Stop all ranks together on unrecoverable mismatches. Never silently reduce the batch. A proposed screen is 30% less peak driver memory or checkpoint time without moving the bottleneck to another host or regressing throughput.

## 4. Would a broader orchestration change repay its cost?

Keep task selection, TaskCompendium, RolloutEngine, Shellbox/Daytona, graders and retry authority in Marin. If a Verifiers adapter is necessary, have it execute a Marin task and return the raw trajectory. Exactly one component should own each retry, cancellation, quota and policy version. Levanter advances the optimizer. Marin publishes the new version only after receiver verification. Keep compiled vLLM, CUDA graphs, session affinity, cache resets and evaluation timing fixed.

1. Test scheduling and tool traffic cheaply on a representative mix. [Snowball’s three domains](https://github.com/marin-community/marin/issues/13787) are useful for exercising this path. [The Snowball Levanter draft](https://github.com/marin-community/marin/pull/12085) still describes a pending composed accelerator launch. This cannot qualify 535B learning.
2. Use 48+16 GB200s for identical-batch checks, restarts and a short online smoke test. Verify deployed versions and the effective recipe before comparing rates.
3. At 64+128, compare unchanged Marin, best Marin-only fix and best Prime-assisted variant on three paired seeds over 50–100 updates each if capacity permits. Use the same start, prompts, quotas, evaluation schedule and maximum cost. Keep generation capacity, dispatch horizon and prompt supply explicit. Run the controller alone first. Add the dispatcher or payload path only to answer an unresolved question from stages 1–3.
4. At 64+576, revalidate the survivors for at least 30 updates spanning three complete evaluation cycles, with a restart and one failure recovery. Extend to the agreed quality target if those windows are too short. Never infer cost to quality from fewer waits alone.

For each attempt sum allocated GPUs × elapsed hours. Start from [the native lineage accounting](https://github.com/marin-community/marin/blob/3e96f12aa9ef043191a67baa3f514c9143df6941/experiments/post_training/rl_measurements.py#L64-L105), then include failed branches, provisioning within the allocation, warmup, evaluation, drains, checkpoints, restart and recovery. Count overlapping allocations once per GPU. Report sandbox cost and engineering effort separately. Preserve machine type and topology.

Freeze the [23 evaluations](https://github.com/marin-community/marin/issues/13731) and predeclare the target as the improved control’s end-of-budget mean. Use the first scheduled evaluation reaching that threshold, without extrapolating past the budget. Mark arms that never reach it. Estimate paired uncertainty across seeds and tasks. At matched budget, require a one-sided 95% lower confidence bound above −1 point on the 0–100 mean, and inspect family regressions. If the data cannot exclude a material loss, extend the comparison or retain Marin. Three seeds may be insufficient.

The adoption threshold is **at least 20% fewer GPU-hours to target than the improved Marin control**, full correctness and recovery, and an integration that repays its cost within two planned runs. A 20% throughput increase alone reduces time at fixed work by only 16.7%. If dispatch priority alone wins, keep that change. If only the controller wins, retain the controller alone. Replacing orchestration requires a further advantage over retaining just the effective components.

## 5. Will it fit at 1T or 2T?

**December 23 update.** Start the [layout checks](geometry.md) alongside dispatch. The [revised experiments](geometry-experiments.md) cover placement, pack order, expert ownership and recovery before any broader orchestration change.

The [current layout check](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/validation.py#L15-L85) assumes 16-way expert and data parallelism for each inference replica with tensor and pipeline parallelism of one. [Learner placement](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/learner_process.py#L29-L34) lists 48 or 64 GPUs. [Publication](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/publication.py#L49-L90) requires a whole number of experts per sender. [Initialization](https://github.com/marin-community/marin/blob/4204fa9ad59c228ef764cc1636bd2b91cf0a8593/experiments/post_training/mochi_levanter/initialization.py#L117-L132) uses FP32 parameters. Supporting alternative layouts is engineering work.

| GPUs per serving replica | 535B | 1T | 2T | Replicas with 576 GPUs |
|---:|---:|---:|---:|---:|
| 16 | 66.9 GB | 125 GB | 250 GB | 36 |
| 32 | 33.4 GB | 62.5 GB | 125 GB | 18 |
| 64 | 16.7 GB | 31.3 GB | 62.5 GB | 9 |

These are optimistic BF16 weight-only estimates in decimal GB per GPU, assuming even sharding, two bytes per parameter and no duplication. [GB200 NVL72](https://www.nvidia.com/en-gb/data-center/gb200-nvl72/) lists 13.4 TB of GPU memory per 72 GPUs, roughly 186 GB each. At 2T, 16-way serving already exceeds that estimate. Dense replication, graphs, KV cache, communication buffers and fragmentation narrow the remaining choices. Training needs a separate budget for gradients, optimizer, activations and master weights.

Measure feasibility first for 64/128/256 learner GPUs and 16/32/64 serving GPUs per replica. Check expert divisibility and per-rank memory before allocation. Sweep observed lengths and 32K–256K stress cases. Keep the [verified NCCL expert-block path](https://github.com/marin-community/marin/issues/13613) as control. Compare NIXL or ModelExpress only after confirming support for live JAX updates. Time generation pause, transfer, installation, verification and first resumed token separately. Delay a receiver, interrupt an install and check the policy version served on every rank. The scheduler cannot fix an infeasible memory layout.

## 6. Can Marin maintain this without a second fork?

Before depending on upstream changes, propose three small design discussions, each useful without a Levanter dependency. No external request has been sent.

* A controller contract with explicit units, pause/resume, telemetry freshness, restart state and a conformance fixture.
* A strict retention mode for missing payloads, incomplete route arrays and checkpoint failures. Return an explicit status to all ranks before an optimizer step.
* A versioned trainer-neutral manifest for raw bodies, acknowledgements and retry semantics, with a tiny multi-turn fixture.

Rehearse [0.11 → 0.12 → 0.13](adoption.md#what-maintenance-burden-would-we-accept) in isolated environments. Record incompatibilities, adapter edits, dependency footprint, failed tests, review time and engineer-days. Check whether upstream will exercise the boundary on GPU and who owns failures on both sides. Establish a maintainer, an upgrade cadence and a rollback to fixed-cap Marin before deployment. If the cost assumes indefinite upstream changes or a permanent vendor fork, retain a Marin implementation of the useful idea.
