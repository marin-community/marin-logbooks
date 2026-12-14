---
title: "Mochi learning with Levanter and fixed-work vLLM decoding"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/140"
related_issues: ["https://github.com/marin-community/marin/issues/13305"]
research_branch: "codex/140-mochi-levanter"
marin_base_revision: "7f4a552647bf4de65d9ca376f7fa9c57e2ae5363"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Mochi learning with Levanter and fixed-work vLLM decoding

## Question and decision criteria

Can [SkyRL with Levanter](https://github.com/marin-community/marin/issues/13305)
train Mochi as effectively as Megatron at a 262,144-token context limit?
How much faster can inference deliver complete groups of eight trajectories?

Use the same starting checkpoint, training recipe and evaluation panel.
Check numerical agreement, router replay, expert assignment drops, restore
behavior and weight publication. Target 145,000 nonpadding input tokens/s
on warmed full-context learner updates. For online training compare trained
loss tokens per GPU-hour alongside changes in held-out scores.

Compare tensor parallelism (TP1 and TP2) with and without DSpark speculative
decoding at a fixed 16 inference GPUs. Require 20% lower completion time
on the same token budgets before investing in TP-aware publication.
Smaller gains may justify changing a configuration. An online comparison
must still establish the effect on learning and cost.

## Baseline

The [Marin base](https://github.com/marin-community/marin/commit/7f4a552647bf4de65d9ca376f7fa9c57e2ae5363)
precedes the study changes. The runs began before this archive.
Source snapshots below identify which code each run used.
The archive omits inherited CI workflows, private inputs, deployment
locations, prompts, generated text and raw telemetry.

## 2026-12-13 · Learner and publication baselines

On 64 GB200s, the 262,144-token learner used 16 full rows per update,
context parallelism 4, expert parallelism 16, BF16 compute and FP32 master
weights. The fixed replay had 262,144 response targets per update. Its
16,384-token response cap and full-length rows are benchmark choices.
Online trajectories can end early or contain several turns.

| Frozen PPO replay | Warm updates | Input tokens | Synchronized seconds | Input tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Uncentered, long PPO 10 | 2–8 | 29,360,128 | 204.082 | 143,864 |
| Top-8 score centering 01 | 2–16 | 62,914,560 | 423.373 | 148,603 |

Both ran without expert assignment drops. Centered replay reaches the
target with this timer. Across all 16 updates including inputs and
compilation it reached 117,749 tokens/s. The runs have different horizons
and objectives. They cannot establish that centering improves speed.
The two source manifests share SHA-256
`91dfd044fe8e4c09599fb8fce4c4d776d312d09b4c105e31de7430f8e2133917`.

A separate 48+16 GB200 run, train 02, completed 25 rolling updates.
All 48 senders participated and verification covered 16 receivers on one
replica. It provides no cross-replica comparison. Binding took 5.55 seconds
before publication. The 24 warm samples exclude the first update.

| Seconds | Cold | Warm p50 | Warm p95 |
| --- | ---: | ---: | ---: |
| Install | 13.253 | 1.239 | 1.440 |
| Verify | 1.475 | 1.720 | 1.910 |
| Full SkyRL `sync_weights` | 14.842 | 3.384 | 3.952 |

Install and verification have separate timers. The outer timer includes
coordination. Restoring the step 13 checkpoint reproduced the uninterrupted
step 14 learner digest `f3b4329fa219162c7d63889df3c5ac868c8c293896da09ab380f8d0f107a45d8`.
The train 02 source manifest SHA-256 is
`eff7bd5ef4e09df33306bb05291d5f40dcda22119825188d4a5e5271399c01cf`.

### Failure and recovery checks

- A controlled driver interruption after checkpoint 1 required a fresh
  launch. The restored digest matched, including 36 parameter entries and
  56 optimizer entries. The resumed driver consumed all four inherited
  groups. Its second update replayed 29,769 prior actions and 352,595 new
  ones with zero assignment drops. This tests durable recovery. In-flight
  work can regenerate.
- Local ShellSim exercised multi-turn credit and masking. On the first
  update 127 multi-turn rows trained, eight received nonzero credit,
  and 319,726 sampled positions matched trained and replayed positions.
  The loss excluded 21,819 observation tokens. This leaves the hosted
  sandbox path untested.
- The first ten-update Megatron attempt failed before evaluation. A
  diagnostic used FP32 storage size for BF16 router transfers. Tracking
  wire and installed sizes separately fixed the diagnostic. The tables
  below use the corrected source on both backends.

## 2026-12-13 · Frozen expert routing

The MoE comparison held routes fixed over 48 layers, 16 full rows, CP4 and
EP16 on 64 GB200s. Each row used 245,759 prompt predictor positions,
16,384 response routes and one masked position. Sweep time covers
dispatch, expert computation, combine, checkpointed backward and per-layer
synchronization. It excludes routing, attention, the optimizer and rollout.

| Transport | Initial factor | Extra rounds | Sweep seconds | XLA total GiB |
| --- | ---: | ---: | ---: | ---: |
| Pooled waves | 1.125 | — | 8.928 | 46.89 |
| [Shared](https://github.com/marin-community/marin/pull/12771) | 1.625 | 231 | 9.223 | 48.82 |
| Shared and [backward reorder](https://github.com/marin-community/marin/pull/12867) | 1.625 | 231 | 9.247 | 41.50 |
| Shared, 4× overflow | 1.625 | 78 | 8.742 | 43.51 |
| Both, 4× overflow | 1.625 | 78 | 8.784 | 41.50 |

Both larger buffers beat pooled on all four paired sweeps. At 1.125,
the shared variants took 9.482 and 9.575 seconds with 364 extra rounds.
Prefer the shared path with 4× overflow for a whole-learner trial.
The 1.5–2% isolated timing differences need confirmation. XLA sizes
are compiler estimates. [Route replay](https://github.com/marin-community/marin/pull/13368)
is independent of transport.

## 2026-12-13 · Online learning and throughput

Use [the qualification preset](../../experiments/post_training/mochi_levanter/qualification.py)
with Mochi SFT step 400407, 32 groups of eight per update and Eval Lite
2026.11.25.1. Synchronous runs allow 32 groups in flight and zero policy
lag. The pipelined run allows 128 in flight and three updates of lag.
All four used ordinary PPO without score centering.

| Backend and training + inference GB200s | Eval steps | Equal-family scores (%) | Task pass counts / 100 |
| --- | --- | --- | --- |
| Megatron 48+16 | 0 / 5 / 10 | 72.02 / 75.37 / 79.04 | 80 / 82 / 84 |
| Levanter 48+16 | 0 / 5 / 10 | 75.88 / 77.86 / 82.83 | 82 / 84 / 88 |
| Levanter 64+128 | 0 / 5 / 10 | 71.55 / 77.80 / 82.70 | 78 / 82 / 87 |
| Levanter 64+128 pipelined | 0 / 10 / 20 | 73.68 / 73.85 / 79.20 | 80 / 81 / 84 |

Match tasks by ID, digest and family. Count one verified answer per task.
Average within agents (11 tasks), competitive coding (18), general (17),
scientific reasoning (35) and structural (19), then give each family
equal weight. On one rack the gain difference was −0.07 points
(Levanter minus Megatron). Resampling task rows within each family,
paired across arms and steps, gave a 95% interval of −14.83 to +14.75
points in 10,000 draws with seed 20261213. This captures task variability,
with only one trajectory per task and one training seed. Eleven of 100
initial grades changed even across two Megatron evaluations. The short
runs show improvement on both backends and leave equivalence unresolved.

| Warm run | Updates | Loss tokens | Seconds excluding eval | Tokens/s | Tokens/s with eval | Tokens/GPU-hour excluding eval | Sync p50 / p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Megatron 48+16 | 9 | 12,392,728 | 7,560.55 | 1,639 | 1,441 | 92,201 | 12.17 / 12.27 |
| Levanter 48+16 | 9 | 12,010,550 | 4,732.51 | 2,538 | 2,185 | 142,756 | 3.31 / 3.52 |
| Levanter 64+128 | 9 | 12,050,789 | 3,712.63 | 3,246 | 2,729 | 60,860 | 4.16 / 4.53 |
| Levanter 64+128 pipelined | 19 | 25,971,596 | 2,139.79 | 12,137 | 7,199 | 227,577 | 5.14 / 5.57 |

[Recompute](warm_steps.py) with `python logbooks/140-mochi-levanter/warm_steps.py METRICS.json`
on a per-step SkyRL metrics export including step zero. Sum consumed loss
tokens and divide by summed `timing/step` from update 2 onward. Subtract
`timing/step_wall/evaluation` only in columns excluding evaluation.
Use both training and inference GPU counts, and inclusive quantiles of
`timing/sync_weights`. These windows omit startup, update one and gaps
between steps. Include buffer waits, training and publication. Different
generated lengths, horizons and lag rules limit direct speed comparisons.

On the pipelined run the learner waited 1,685.20 of 2,139.79 warm seconds
(78.8%). Four long waits lasted 376–421 seconds. Mean active requests per
data-parallel worker fell from 4.11 to 1.58 from the first to last minute
of those waits. High GPU activity alone missed the thinning decode batch.
About 75.9% of packed learner positions were occupied. Optimize rollout
completion before making another learner-only speed claim.

### Source identities

The archived [score-centering source](https://github.com/marin-community/marin-logbooks/tree/7ff14c68266c911ce0313e35825d8a807ded965c)
reproduces 82 of 84 changed files byte for byte against the measured
manifest. It obtains the original checkpoint location from the hashed
export request and accepts a caller-supplied DA7 bank root or
`MOCHI_REPLAY_BANK`. These changes remove restricted locations from
`initialization.py` and `replay_bank.py`. The following SHA-256 values
identify the original workspace manifests, including uncommitted source.
Earlier runs predate the archived revision. Do not attribute their results
to an integration branch assembled later.

| Run | Original source manifest SHA-256 |
| --- | --- |
| Both 48+16 ten-update runs | `b8cb42446356d66c8ee49e3417e7f5a35286ec2c040e73814184a91d161d7bf2` |
| 64+128 synchronous | `ef12572df2b1ffd51d6ace78c99239b8f51187b63a4526b49c8fa22802ac8398` |
| 64+128 pipelined | `ea729661e5c3afe8c473f72a0a82a185c2608e1fe57ee224deabad32ccfb4297` |
| 64+128 pipelined with top-8 centering | `e6aa23a2d71472280b3f60904f88c0325d319b76499eafdff4c26fa0ffa37687` |

For an authorized same-region environment, render a plan from the checkout
root with a fresh `VERSION`. The active study uses this fourth configuration.

```bash
python -m experiments.post_training.mochi_levanter.qualification \
  --racks 3 --backend levanter --updates 20 --rollouts pipelined \
  --score-top-k 8 --version "$VERSION"
```

Omit `--score-top-k 8` for the pipelined control. Use `--updates 10` and
`--rollouts synchronous` for the synchronous control. Select `--racks 1`
for the 48+16 comparison and vary `--backend` between `megatron` and
`levanter`. The study used a batch coordinator with 48 or 16 four-GPU hosts
reserved respectively, zero retries and `--run` after a successful dry run.
Reproduction requires the locked training and evaluation panels and the
model export. The public record contains no raw prompts or credentials.

## 2026-12-14 · Fixed-length decode

[Harness and instructions](https://github.com/marin-community/marin-logbooks/tree/d9546bb88e64f095dd686901d6feef4151abcf46/logbooks/140-mochi-levanter)
preserve the experiment with parameterized storage paths and an overlay
patch for the pinned vLLM fork. The first selection had just 372,296 output
tokens and 12 capped requests. A window closer to the pipelined workload
gave 684,645 tokens and 28 capped requests across 128 sequences.
Use the latter throughout. Every request uses its archived prompt IDs and
output length. The benchmark fixes work by ignoring EOS. It tests speed
and next-token probes, with no live updates or router recording.

Hold EP16, BF16, FlashInfer, Triton MoE, V2 runner, CUDA graphs, disabled
prefix caching and a 2,048-token scheduling budget fixed on four hosts of
four GB200s. Compare end-to-end completion of the timed HTTP requests after
warm-up. Each group ends with its eighth response. Each row is one trial.

| TP × DP | Draft | Seconds | Output tokens/s | Sequence p50 / p95 (s) | Group p50 (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 16 | None | 389.93 | 1,756 | 58.72 / 389.86 | 136.84 |
| 2 × 8 | None | 379.38 | 1,805 | 57.93 / 379.34 | 135.09 |

TP2 saved 10.54 seconds (2.70%). It passed the limited next-token probe,
but the result falls short of the 20% threshold. Keep TP1 as the default.
Finish the four-proposal DSpark comparisons before considering other
proposal counts or expert-parallel layouts. The remaining decision depends
on sustained trained tokens per GPU-hour and learning.

## 2026-12-14 08:10 UTC · Learner duty and interim score centering

The 64+128 pipelined control spent 268.55 seconds on synchronized
learner updates in 2,139.79 seconds of warm step time excluding evaluation.
That is **12.55% update duty**. Sum `policy/update_seconds` across steps 2–20.
Each value uses the slowest rank after the update barrier. The broader
`timing/train_critic_and_policy` includes packing, dispatch and compilation
and totals 306.86 seconds (14.34%). Neither timer measures GPU utilization.

Including 1,467.78 seconds for evaluation and an estimated 19.16 seconds
between steps gives 7.40% update duty. Estimate gaps from successive
rollout-wait start times minus the earlier step duration. Exclude startup,
the initial evaluation, update 1, its following gap and teardown. Four
waits account for about 1,595 of 1,685 seconds spent admitting rollouts.
Profile these tails before attributing the delay to weight publication,
which took 95.01 seconds across the 19 updates.

The next target is **50% update duty on 64 learner and 192 inference GB200s**
without a material regression in learner speed. This is a proposed four-rack
test. All duty measurements here used 128 inference GPUs. For scale, at
the control's observed update and other costs, 50% duty would allow about
63 seconds of waiting across 19 steps including gaps and excluding evaluation.

The interim top-8 run used seed 20261020 and the same pipeline settings.
Through steps 2–9, top-8 trained 10,495,599 loss tokens in 1,021.07 seconds
(10,279/s, 11.27% update duty). The control trained 10,812,505 in 996.83
seconds (10,847/s, 11.46%). Top-8 requested eight candidate log probabilities
and recorded zero rejections for missing candidates. Its initial equal-family
score was 71.25%, 2.43 points below the control with 14 changed grades.
The snapshot predates a common post-update evaluation. Defer conclusions
about learning.

## 2026-12-14 08:19 UTC · Four-proposal DSpark and follow-up selection

The first TP1 + DSpark result warrants a proposal-count comparison.
Use the [original harness](https://github.com/marin-community/marin-logbooks/tree/d9546bb88e64f095dd686901d6feef4151abcf46/logbooks/140-mochi-levanter)
with `tp1ds` and its two-layer interleaved draft checkpoint. The report
matches the TP1 baseline panel digest and all 684,645 generated tokens.

| TP1, EP16 | Seconds | Output tokens/s | Sequence p50 / p95 (s) | Group p50 (s) |
| --- | ---: | ---: | ---: | ---: |
| Plain | 389.93 | 1,756 | 58.72 / 389.86 | 136.84 |
| DSpark, 4 proposals | 307.65 | 2,225 | 35.96 / 290.74 | 88.25 |

Completion time fell by 21.10% on this one paired workload. The server
accepted 340,036 of 1,378,268 draft tokens (24.67%) over 344,567 draft
calls, or 0.987 accepted tokens per call. TP1 + DSpark and plain TP2
each matched 32 of 32 greedy choices. Mean absolute reference-token log
probability differences were 0.00827 and 0.00777 respectively. TP2 with
DSpark had no completed report in this snapshot. Fixed lengths, one trial
and the absence of online weight updates preclude a learning or production
throughput claim.

The [follow-up harness](https://github.com/marin-community/marin-logbooks/tree/c26dbdc454c37cf9ed01344a1d79d7d32005539b/logbooks/140-mochi-levanter)
adds TP1 with two, four or eight proposals, EP8 against EP16 and optional
FlashInfer CUTLASS. All 13 command variants passed CPU setup checks.
The new configurations have no GPU results here. Select a subset using
the measured completion time and GPU-seconds. CUTLASS can only test
standalone serving if supported. The current publication path requires
Triton. This result gives no reason to implement TP2 weight publication.

## 2026-12-14 08:47 UTC · Complete grid and proposal sweep

With the same panel, deployment settings and output counts, TP1 with
DSpark finished first. The last row completes the [initial grid](https://github.com/marin-community/marin-logbooks/tree/d9546bb88e64f095dd686901d6feef4151abcf46/logbooks/140-mochi-levanter).

| TP × DP | Draft | Seconds | Output tokens/s | Group p50 (s) | Accepted tokens / round |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 16 | None | 389.93 | 1,756 | 136.84 | — |
| 2 × 8 | None | 379.38 | 1,805 | 135.09 | — |
| 1 × 16 | DSpark 4 | 307.65 | 2,225 | 88.25 | 0.987 |
| 2 × 8 | DSpark 4 | 328.13 | 2,086 | 79.08 | 0.953 |

TP2 with DSpark accepted 334,060 of 1,402,208 proposals in 350,552
rounds (23.82%). Sequence p50 and p95 were 37.73 and 277.15 seconds.
The median group finished 9.17 seconds earlier than TP1 with DSpark,
yet the whole workload took 20.48 seconds longer (+6.66%). The final
group determines the fixed-work result. Defer TP-aware publication.

The [second sweep](https://github.com/marin-community/marin-logbooks/tree/f26d29cb245b61f26ec2324aa2bb351c8c46bf9a/logbooks/140-mochi-levanter)
uses TP1, DP16 and EP16 on 16 GB200s. The run
`mochi-decode-sweep-1214-02` requests `tp1ds4 tp1ds2 tp1ds8` in that
order with suffix `02`. Keep the earlier panel digest and baseline probes.
Check the draft manifest identity and collect accepted prefix counts by
position to decide whether the target spends time scoring rarely accepted
tokens. The measured worker and coordinator source digests are
`9b633a58b8387e3ed3d2fefe8f7c108b98ae6281cbe0a4dad6c7fb6bb6d4c302` and
`c6a73010aac8ec7dcd484426a6838a78840e31e5e0f9ab2cfecf41ad835c5ff3`
respectively. The archive parameterizes private inputs. Synthetic counter
checks passed for widths 2, 4 and 8, including zero conditional denominators
and inconsistent totals. Measurements are pending.

The [integration draft](https://github.com/marin-community/marin/pull/13398)
collects current changes. Independent contributions include
[route replay](https://github.com/marin-community/marin/pull/13368),
[distributed shutdown](https://github.com/marin-community/marin/pull/13316),
[the dashboard](https://github.com/marin-community/marin/pull/13399) and
[SkyRL observability](https://github.com/marin-community/marin/pull/13405).

## 2026-12-14 09:04 UTC · Score centering after 20 updates

Both [control](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-parity-levanter-3rack-pipelined-20-1213-01)
and [top-8 score centering](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-parity-levanter-3rack-sc8-20-1213-01)
completed 20 online updates with 64 learner and 128 inference GB200s.
Both used seed 20261020, 32 groups of eight per update, up to 128 groups
in flight and a maximum policy age of three. The sampler requested zero
or eight candidate log probabilities. Online outputs and lengths differed.

Eval Lite matched 100 distinct tasks by ID, digest and family with one
verified answer each. Each family contributes equally to the mean.

| Arm | Step 0 | Step 10 | Step 20 | Gain at step 20 |
| --- | ---: | ---: | ---: | ---: |
| Control | 73.68% | 73.85% | 79.20% | +5.52 pp |
| Top-8 | 71.25% | 81.54% | 82.90% | +11.65 pp |

Top-8 started 2.43 points lower and finished 3.70 points higher. Grades
differed on 14 tasks at step 0 and 10 at step 20. The difference in gains
was +6.13 percentage points. The paired 95% bootstrap interval, resampling
tasks within families, spans −4.22 to +17.67 points. This remains inconclusive.
One run per arm and one draw per task leave training and decoding variance
unmeasured.

For updates 2–20 use the same timers as the 08:10 entry. The denominator
sums in-step wall time excluding evaluation and includes later compilation.
Full sync covers pause, verified transfer and resume. Times are seconds.

| Arm | Loss tokens | Wall | Tokens/s | Learner update | Update duty | Admission wait | Full sync p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 25,971,596 | 2,139.79 | 12,137 | 268.55 | 12.55% | 1,685.20 | 5.14 / 5.57 |
| Top-8 | 26,232,949 | 2,254.24 | 11,637 | 268.20 | 11.90% | 1,811.89 | 4.43 / 5.09 |

Including evaluation and estimated gaps gives 7.40% and 7.04% update
duty respectively. Both arms waited over a minute at steps 5, 9, 14 and
18. Neither rejected stale groups. Every included step applied one update,
with full replay coverage and zero dropped expert assignments. The top-8
arm recorded zero missing-candidate rejections. It requires behavior
scores to construct the centering term. These checks support execution
of that branch but do not quantify the term’s magnitude.

## 2026-12-14 09:04 UTC · Two-update integration smoke

The [48+16 GB200 smoke](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-integration-smoke-1214-01)
succeeded on [d8cb19a874](https://github.com/marin-community/marin/commit/d8cb19a8741535ec953e8b79384579971f360dba).
Each step applied one update with full route coverage, zero dropped
assignments and maximum rollout age zero. The two steps trained 1,918,844
and 1,250,891 loss tokens. Full sync took 3.93 and 2.91 seconds. Both
steps compiled for about 30 seconds. The 100-task equal-family score
moved from 78.31% to 82.64%. This short smoke checks execution only.
Checkpointing was disabled. The [later integration revision](https://github.com/marin-community/marin/commit/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1)
needs separate verification.

## 2026-12-14 09:17 UTC · Two proposals reduced fixed-work time

Two proposals finished 9.88% sooner than four in the
[second sweep](https://github.com/marin-community/marin-logbooks/tree/f26d29cb245b61f26ec2324aa2bb351c8c46bf9a/logbooks/140-mochi-levanter).
Use two for the standalone sustained-load measurement. The 20% hurdle
for changing the publication path does not apply to a proposal-count
setting on the same TP1 engine.

The `decode-tp1ds4-02` and `decode-tp1ds2-02` children of
`mochi-decode-sweep-1214-02` succeeded in that order. They ran the same
128 fixed-length requests in 16 groups on one compiled TP1 DP16 EP16
server with Triton experts and [vLLM V2](https://github.com/marin-community/vllm/tree/36cef9c0caf3).
Each arm's generation counter increased by exactly 684,645 tokens.
The timer started at simultaneous dispatch after 32 greedy probes and
64 warm-up requests. It ended when the last response returned. Group
time is the slowest of eight responses. All times below are seconds.
GPU-seconds charge 16 GB200s over the timed interval.

| Proposals | Wall | GPU-seconds | Output tokens/s | Sequence p50 / p95 | Group p50 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 318.59 | 5,097.47 | 2,149 | 41.55 / 311.68 | 87.73 |
| 2 | 287.10 | 4,593.62 | 2,385 | 38.72 / 279.88 | 81.82 |

| Proposals | Rounds | Accepted / proposed | Accepted per round | Fraction of rounds accepting through each position |
| ---: | ---: | ---: | ---: | --- |
| 4 | 344,128 | 340,495 / 1,376,512 | 0.989 | 58.65%, 26.32%, 10.50%, 3.48% |
| 2 | 374,567 | 310,021 / 749,134 | 0.828 | 57.81%, 24.96% |

Four proposals saved rounds, but only 3.48% of calls accepted all four.
Conditional on accepting every earlier proposal, acceptance was 58.65%,
44.87%, 39.88% and 33.12% for four and 57.81% and 43.18% for two.
The greedy probes matched the reference argmax on 31/32 and 32/32
inputs respectively. Mean absolute log-probability differences at the
reference choice were 0.00455 and 0.00498.

Each setting ran once in this order. The earlier four-proposal trial took
307.65 seconds. The 10.94-second spread at width four illustrates how
placement or run order might matter. The harness ignores EOS and holds
lengths fixed. Generated text can differ. This comparison includes drain,
omits training, weight publication and route recording, and cannot
establish sustained serving rates or learning per GPU-hour.

## 2026-12-14 09:25 UTC · Optional serving diagnostics

The [parameterized launchers and checks](https://github.com/marin-community/marin-logbooks/blob/5135409680248db048ceef9665a9cf43576b1517/logbooks/140-mochi-levanter/README.md#run-one-optional-inference-diagnostic)
separate two questions. Both use one TP1 DP16 EP16 engine.

- Could an extra draft choice recover more tokens than the fourth position?
  The four-proposal observer samples one in 64 verifier rows in expectation.
  It estimates residual sampling at depths one to three on reached prefixes
  and compares draft temperatures at fixed target temperature. It leaves
  sampling unchanged. The estimate omits tree verification cost and
  subsequent prefix changes.
- Can the server sustain higher output rates with 128 clients than with 85?
  The two-proposal driver replenishes requests from one cyclic permutation
  and counts partial responses across both measurement windows. Each
  follows at least 120 seconds, 128 new requests and 684,645 output tokens
  at that concurrency. Verify the total against HTTP completions after one
  final drain. The order is fixed, so report carryover and block variation.

CPU checks covered 2,000 finite-vocabulary distributions, 512 cases
using the pinned verifier chunking routine and a loopback server with
exact final token accounting. These checks qualify the measurement
code only. The source manifests for the original private drivers are
`260d90b191a04e4c12a387d4ebdb714a7d8d47124010bebf3b19a84c13dd6332`
and `46b434d5116523df1394229194422c41349705e21b9c245520faa86ad0d94e39`
respectively. The public launchers take private inputs at invocation.

## 2026-12-14 09:32 UTC · Two proposals led the completed sweep

All three children and the parent `mochi-decode-sweep-1214-02`
succeeded. Keep two proposals for the TP1 sustained-load diagnostic.
They finished 9.88% sooner than four and 37.50% sooner than eight.
Testing a larger chain has low priority given the small number of calls
that accepted the fifth proposal and the cost of scoring all eight tokens.

The [same fixed-work harness](https://github.com/marin-community/marin-logbooks/tree/f26d29cb245b61f26ec2324aa2bb351c8c46bf9a/logbooks/140-mochi-levanter)
ran four, two and eight proposals in that order. Each processed 684,645
output tokens across 128 requests on 16 GB200s. The 09:17 timer and
limitations apply to all three rows. Each arm ran once in this sweep.

| Proposals | Wall seconds | Output tokens/s | Sequence p50 / p95 (s) | Group p50 (s) | Accepted per round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 318.59 | 2,149 | 41.55 / 311.68 | 87.73 | 0.989 |
| 2 | 287.10 | 2,385 | 38.72 / 279.88 | 81.82 | 0.828 |
| 8 | 459.37 | 1,490 | 42.95 / 343.41 | 91.28 | 0.971 |

`decode-tp1ds8-02` accepted 337,197 of 2,779,224 proposals in 347,403
rounds. Fractions accepting through positions one to eight were 56.61%,
25.07%, 10.22%, 3.58%, 1.13%, 0.34%, 0.09% and 0.03%. Conditional on
accepting the earlier positions the rates were 56.61%, 44.29%, 40.78%,
35.01%, 31.45%, 29.96%, 25.85% and 31.35%. The last percentages have
very small denominators. Greedy choices matched on 31/32 inputs, with
mean absolute log-probability difference 0.00514 at the reference choice.

The [four-proposal observer](https://github.com/marin-community/marin-logbooks/blob/5135409680248db048ceef9665a9cf43576b1517/logbooks/140-mochi-levanter/README.md#estimate-the-value-of-a-second-draft-choice)
was submitted as `mochi-decode-tree-1214-01`, child
`decode-tree-tp1ds4-01`. Results are pending.

## 2026-12-14 09:33 UTC · Online generation after the initial evaluation

A single 16-GPU engine averaged **5,644 generated tokens/s** with an
average of 124.36 running requests in this three-minute window.
Average concurrency fell in each successive minute. This provisional observation
cannot establish sustained capacity, trained throughput or learner duty.

The [one-rack qualification](https://github.com/marin-community/marin/blob/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1/experiments/post_training/mochi_levanter/README.md#experimental-inference-configurations)
used 48 learner and 16 inference GPUs in `mochi-integration-dspark-1214-01`,
child `rl-mochi-levanter-qualification-levanter-dspark-2-2026.12.14.1-abcbd3cb2d27`.
The “2” after “dspark” counts the planned learner updates. The draft made four proposals per round.

| UTC minute on Dec 14 | Generated tokens/s | Running | Waiting | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| 09:24 | 7,074.88 | 154.58 | 0 | 221,550 / 820,296 |
| 09:25 | 5,249.88 | 115.25 | 0 | 161,991 / 617,140 |
| 09:26 | 4,608.61 | 103.25 | 0 | 140,414 / 549,316 |

Take reports timestamped from 09:24:00 inclusive to 09:27:00 exclusive
after initial evaluation. Each minute had 12 five-second reports for
each of 16 ranks. Sum rates and request counts over ranks, then average
the 12 samples. Across 576 speculative reports, vLLM accepted 523,955
of 1,986,752 proposals (26.37%). Weighting its rounded per-position
rates by proposed counts gave approximately 61.13%, 28.91%, 11.50%
and 3.96% accepting through each position. Conditional rates were
61.13%, 47.29%, 39.78% and 34.42%.

### How much output would 50% learner duty require?

For the separate 64+192 GPU target, hold the control's 25,971,596 trained
loss tokens, 268.554995 update seconds and 95.007115 sync seconds fixed
over updates 2–20. At 50% duty outside evaluation, wall time could be
537.109990 seconds. If sync fully pauses all twelve 16-GPU engines and
they generate throughout the remaining time, each has 442.102875 active
seconds. With equal load and every generated token used for training,
each engine would need to supply **4,895 trained tokens/s** while active.

```text
25,971,596 / (12 × (268.554995 / 0.50 − 95.007115)) = 4,895.47
```

This is an optimistic requirement under those assumptions. Unused tokens
or additional idle time raise the generation rate needed. The three-minute
window includes no accounting of loss masks, policy age or admission.
Measure sustained serving separately at 85 and 128 clients using two
proposals, then validate actual learner duty in the training loop.

## 2026-12-14 09:51 UTC · Faster two-step run, lower final score

Keep speculative decoding opt-in for online training. Four DSpark
proposals accompanied 21.15% higher trained tokens/s over two steps
outside evaluation. The final equal-family score was **16.04 points
lower** than in the earlier plain run. We cannot attribute the score
difference to the sampler or to training from this pair.

Both runs succeeded with 48 learner and 16 inference GB200s. Compare
`mochi-integration-smoke-1214-01` on
[d8cb19a874](https://github.com/marin-community/marin/commit/d8cb19a8741535ec953e8b79384579971f360dba)
with `mochi-integration-dspark-1214-01` on
[be5c52f7a2](https://github.com/marin-community/marin/commit/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1).
The resolved recipes differ only in speculative decoding after excluding
names, IDs and storage locations. Both use seed 20261020 and synchronous
batches of 256 sequences. The second uses the frozen two-layer draft
and four proposals. The [source revisions differ](https://github.com/marin-community/marin/compare/d8cb19a874...be5c52f7a2)
in optimizer configuration handling, replay, checkpointing and publication,
among other changes. These were separate online trajectories.

### Paired Eval Lite comparison

Each cell covers the same 100 tasks, matched by ID, digest and family.
One verified answer per task gave binary scores. Family rows show passes.
Average each family's pass rate with weight 1/5. Relative gain is the
change with DSpark minus the change with plain decoding.

| Family | Tasks | Plain 0 → 2 | DSpark 0 → 2 | Relative gain (pp) |
| --- | ---: | ---: | ---: | ---: |
| Agents | 11 | 5 → 7 | 6 → 2 | −54.55 |
| Competitive coding | 18 | 16 → 16 | 16 → 15 | −5.56 |
| General | 17 | 12 → 13 | 13 → 13 | −5.88 |
| Scientific reasoning | 35 | 34 → 35 | 34 → 34 | −2.86 |
| Structural | 19 | 17 → 16 | 15 → 11 | −15.79 |
| All tasks | 100 | 84 → 87 | 84 → 75 | −12.00 |
| Equal-family score | | 78.31% → 82.64% | 79.20% → 66.60% | −16.93 |

At step 0, DSpark scored higher on five tasks, lower on five and tied
on 90. At step 2 the counts were 4, 16 and 80. Gains were higher on
5 tasks, lower on 14 and tied on 81. Agents and structural tasks together
accounted for −14.07 points of the equal-family relative gain.

| Difference in percentage points | Estimate | Paired 95% task interval |
| --- | ---: | ---: |
| Initial, DSpark minus plain | +0.89 | −8.27 to +10.03 |
| Final, DSpark minus plain | −16.04 | −26.34 to −5.27 |
| Plain gain | +4.33 | −4.25 to +13.19 |
| DSpark gain | −12.59 | −22.22 to −2.85 |
| Relative gain, equal families | −16.93 | −32.46 to −1.28 |
| Relative gain, equal tasks | −12.00 | −23.00 to −1.00 |

Use 10,000 paired bootstrap draws within families, retaining each family's
size and all four scores together per sampled task. Sort families by name
and tasks by SHA-256 of Python's default JSON encoding of
`[task_id, task_digest, family]`. Draw one index array of shape
`(10000, family_size)` per family with NumPy's `default_rng(20261214)`.
Use percentiles 2.5 and 97.5 of the resulting contrasts. The intervals
describe task resampling conditional on these answers. They omit seed,
run, decoding and training variance. There is one run per arm and one
answer per task per endpoint. Family findings are exploratory.

### Finish reasons and scoring

Join the evaluation summaries to the matching rollout attempts by rollout
ID or task within the evaluation step. Each had one matching finish,
zero retries and no reported answer error. The first three columns of
results show passes over answers by recorded finish reason. Lengths are
the evaluation response token counts.

| Arm / step | stop | tool_calls | length | Mean | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 0 | 79/87 | 5/9 | 0/4 | 2,173 | 916 | 8,837 |
| Plain 2 | 80/86 | 7/11 | 0/3 | 2,377 | 1,178.5 | 11,426 |
| DSpark 0 | 78/85 | 6/10 | 0/5 | 2,327 | 1,218.5 | 9,608 |
| DSpark 2 | 73/83 | 2/9 | 0/8 | 3,064 | 1,078.5 | 16,384 |

Every length stop reached 16,384 tokens and scored zero. The only
`submission_failure` among 400 records was an initial DSpark coding
answer that reached this limit. The task scored zero in all four cells.
Removing it gives a relative gain of −16.99 points. All 200 final answers
were graded. No final submission failure explains the difference.

Of 16 paired losses at step 2, five ended at the length cap with DSpark.
Five pairs ended in `stop` on both sides, four in `tool_calls` on both
sides and two changed from `tool_calls` to `stop`. No agent task hit
the cap. Four of 19 final DSpark structural responses capped versus two
with plain decoding. Excluding every task that capped in any cell leaves
89 tasks and a relative gain of −11.98 points. This post-hoc restriction
selects on model behavior and only describes the retained tasks.

### Training and timing checks

Both runs applied one update per step, reported 100% route replay coverage and
recorded zero sentinel routes, dropped assignments, stale tokens or
rejected groups. The maximum policy age was zero. Policy and Adam learning
rates were 0.00001 and about 0.00000230769 throughout. All loss tokens
had finite staleness-zero mismatch statistics. No correction weight was
masked. The table reports the rollout versus learner mismatch metrics
and the fraction of truncated importance weights in parts per million.

| Arm / step | Gradient norm | K3 KL | Mean absolute log ratio | ESS fraction | Mean weight | Truncated ppm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 1 | 0.13359 | 0.000748 | 0.01286 | 0.99851 | 0.999992 | 13.55 |
| Plain 2 | 0.08884 | 0.000673 | 0.01165 | 0.99865 | 1.000026 | 7.99 |
| DSpark 1 | 0.13363 | 0.000739 | 0.01271 | 0.99852 | 1.000033 | 11.14 |
| DSpark 2 | 0.06367 | 0.000702 | 0.01202 | 0.99859 | 1.000044 | 5.43 |

For each run separately, sum `timing/step` over steps 1 and 2, subtract
`timing/step_wall/evaluation` and divide the total trained loss tokens by
that duration. This includes both compilations. It excludes startup, initial
evaluation, gaps outside the two steps and shutdown. No common wall-clock
origin is assumed. Durations are seconds.

| Arm | Step sum | Evaluation | Remaining | Trained tokens | Tokens/s | Buffer wait | Compile | Update | Full sync |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 1,507.73 | 386.97 | 1,120.76 | 3,169,735 | 2,828 | 999.45 | 60.66 | 47.99 | 6.85 |
| DSpark 4 | 1,217.06 | 290.56 | 926.50 | 3,174,562 | 3,426 | 782.16 | 83.92 | 48.34 | 6.36 |

Wait time was 217.29 seconds shorter and compilation 23.26 seconds longer
with DSpark. Of 512 consumed training sequences per arm, 149 plain and
145 DSpark sequences stopped for length. The speed comparison covers
these two cold steps. It cannot establish steady-state speed or equivalent
policy updates. A replay hit confirms availability. It leaves open whether every
accepted or corrected token used the intended expert IDs and log
probabilities. Before adoption, compare both decoders on identical frozen
policy states with repeated seeds. Separate that from replicated training
on a common source revision evaluated with a common decoder.

## 2026-12-14 09:53 UTC · Small modeled benefit from a second draft choice

Defer a tree verifier for this workload. The best single sibling on the
observed four-token chain raised expected yield by 2.70% per round.
At two proposals, two root choices lost to a two-token chain. Neither
estimate predicts end-to-end throughput.

Both `mochi-decode-tree-1214-01` and `decode-tree-tp1ds4-01` succeeded.
Use the [observer and reducer](https://github.com/marin-community/marin-logbooks/blob/5135409680248db048ceef9665a9cf43576b1517/logbooks/140-mochi-levanter/README.md#estimate-the-value-of-a-second-draft-choice)
and the original tree source digest from 09:25. The 684,645-token panel
produced 349,078 draft calls. The worker sampled with a random offset per batch and a
stride of 64 local verifier rows. The analysis kept 5,540 eligible rounds
across 16 prompt groups and 16 ranks. It skipped 53 outside-panel samples,
two prefills or partial rows and six rows near the response limit. Local
decoding concurrency ranged from one to ten, with 74.8% of eligible rounds
at four or fewer requests. All 32 greedy probes matched the reference
choice. Use the separate uninstrumented sweep for speed.

The sampled rounds emitted 1.967 tokens on average including the target
token. Counts accepting zero through four proposals were 2,245, 1,941,
835, 329 and 190. At the first rejection, estimate the expected recovery
from the overlap of the normalized target residual and the draft after
excluding the rejected token. Subtract the accepted chain positions
forgone by each alternative. The paired intervals resample whole prompt
groups 4,000 times.

| Alternative | Reference chain | Extra tokens per round | 95% group interval |
| --- | ---: | ---: | ---: |
| Replace position 4 with a sibling at depth 1 | 4 | +0.0531 | +0.0302 to +0.0687 |
| Sibling at depth 2 instead | 4 | +0.0221 | +0.0050 to +0.0315 |
| Sibling at depth 3 instead | 4 | −0.0056 | −0.0176 to +0.0016 |
| Two root choices | 2 | −0.1570 | −0.2092 to −0.1167 |
| Two-token chain plus siblings at both depths | 4 | +0.0158 | −0.0280 to +0.0446 |

The best point estimate breaks even at 1.027 times the original
four-proposal round cost, holding everything else fixed. These estimates
reuse prefixes reached by the original chain. The worker did not execute
alternative branches or measure extra verification, state management
or communication costs.

### Draft temperature sensitivity

Keep the target temperature at 0.7. Compare observed conditional acceptance
with the overlap of target and draft probabilities on each reached prefix.
The multiplier scales draft temperature only. Support is the target
probability mass where the draft logits are finite. Figures are percentages.

| Depth | Reached | Observed | Support | ×0.6 | ×0.8 | ×1.0 | ×1.2 | ×1.5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,540 | 59.48 | 96.41 | 60.34 | 60.03 | 59.28 | 57.92 | 54.12 |
| 2 | 3,295 | 41.09 | 97.22 | 42.65 | 42.35 | 41.61 | 40.25 | 36.55 |
| 3 | 1,354 | 38.33 | 97.14 | 40.64 | 40.23 | 39.34 | 37.77 | 33.67 |
| 4 | 519 | 36.61 | 97.04 | 36.15 | 35.30 | 34.10 | 32.44 | 28.56 |

The ×0.6 multiplier had the highest estimated overlap of those tested.
At the root the change was +1.06 percentage points (paired group interval
+0.79 to +1.42). This is a hypothesis about proposal quality on existing
prefixes. A real test would have to sample and verify with exactly the
same modified draft probabilities. No temperature changed in this run.

## 2026-12-14 09:58 UTC · Freeze the CP4 MoE transport comparison

The [paired patches and reproduction procedure](https://github.com/marin-community/marin-logbooks/tree/7c2f329a93feed74035ce51f954749cc9e17fe7f/logbooks/140-mochi-levanter/cp4)
compare pooled receiver waves at 1.125 with shared overflow at 1.625
and four rows per local token. Use the patched control as the reference.
Both arms use the same 32,768-token
halo, deferred dQ, deterministic SM100 attention and full-context capture.
Each of six updates uses 16 full documents on 64 GB200s, CP4 and EP16,
with score centering disabled.

The control was submitted before these sources were published. The
[manifest](https://github.com/marin-community/marin-logbooks/blob/7c2f329a93feed74035ce51f954749cc9e17fe7f/logbooks/140-mochi-levanter/cp4/sources.json)
binds both patched trees to the local freeze. Reconstructing from the
pinned commit and patches matched all three source hashes. Both CPU
plans matched the originals except for the substitute capture location.
The offline checker reproduced the historical dQ fixture's 148,220 and
151,187 input tokens/s and rejected 14 modified fixtures. Those rates
are arithmetic checks only. The historical comparison used a single
allocation, pooled transport in both arms and a different training horizon.

Compare steps 2–5 with a 145,000 nonpadding input tokens/s target,
check peak memory, stepwise loss and gradient norm deltas, and inspect
the speed difference after omitting each warm pair. Prefer the shared
implementation if correctness, memory and speed hold up. The two jobs
use separate allocations, so a small difference could reflect placement
or launch order. No measurements from this pair are included here.

## 2026-12-14 10:02 UTC · CP4 pooled control

The control coordinator and worker succeeded. The
[receipt checker](https://github.com/marin-community/marin-logbooks/blob/7c2f329a93feed74035ce51f954749cc9e17fe7f/logbooks/140-mochi-levanter/cp4/compare.py)
verified six steps, including zero drops. Steps 2–5 took 27.783, 27.494,
27.502 and 27.527 seconds. The pooled arm reached **152,097 input tokens/s**
(16,777,216 inputs in 110.306 seconds), 9,506 target tokens/s and a
117.51 GiB reported peak. The cold and profiled steps took 49.469 and
27.482 seconds. Total staging and compilation took 12.62 and 227.72
seconds outside the warm timer. Receipt SHA-256
`3105ad2e8c6c3679efbe6f63423225eaf60584f8baabf37cd8c8fd15ab6ec66b`.

The candidate used the regional controller at 10:01:21 UTC after
authentication expired before hub submission. Use a Marin checkout
when retrieving private receipts so the storage reader finds the cluster
configuration. Compare arms only after both terminal success and validation.

## 2026-12-14 10:03 UTC · Matched pilots and prefix scores

The four-proposal run scored 66.60% at step 2 on the same 100 Eval Lite
tasks as the two earlier pilots. It won 2 tasks and lost 13 against the
Levanter pilot (80.12%), and won 1 and lost 9 against Megatron (76.74%).
The newer plain control scored 82.64%. Across six non-speculative step-zero
evaluations the equal-family score ranged from 68.78% to 78.31%
(sample SD 3.17 points). DSpark started at 79.20%. All panels matched by
task ID, digest and family. The six observations include both two-step
pilots, the ten-step Megatron run, the plain smoke and the 20-step control
and top-8 runs. They span different setups and may be correlated.

The CPU job `mochi-prefix-audit-1214-01` succeeded on
[7f4a552647](https://github.com/marin-community/marin/commit/7f4a552647bf4de65d9ca376f7fa9c57e2ae5363).
The [parameterized audit](https://github.com/marin-community/marin-logbooks/blob/ae197df85d8d9f36472153d0b5f52d3bb549dc82/logbooks/140-mochi-levanter/prefix_audit.py)
takes each run root and attempt ID privately via `--pilot`, `--plain`
and `--ds4`. Original script SHA-256
`b914e2b36aeccd6e720d9c7c85041c88675346253823a5e75bdfd42d3270120c`.
It matched 32 training prompts with eight rollouts each at policy step 1
in all three Levanter runs. Pair all samples within each prompt, giving
896 pairs within each run and 2,048 per cross-run comparison.

At equal histories, exponentiate the recorded log probabilities of the two
sampled actions. Subtract their mean from the match indicator. Include the
first disagreement. With independent draws from accurately scored laws
`p` and `q`, the expected residual is `−‖p−q‖²/2`. Intervals below
resample the 32 prompts 4,000 times. Residuals use reached positions
six onward and weight longer shared prefixes more heavily.

| Pair | Prefix p99 | Positions | Residual (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Pilot within | 36 | 1,906 | +0.54 | −0.48 to +1.58 |
| Plain within | 62 | 2,576 | −0.48 | −1.80 to +0.42 |
| DSpark within | 42 | 2,210 | −0.09 | −0.92 to +0.67 |
| Pilot / plain | 197 | 16,497 | +9.30 | +7.57 to +10.94 |
| Pilot / DSpark | 36 | 4,423 | +0.07 | −0.75 to +0.79 |
| Plain / DSpark | 48 | 5,323 | +0.21 | −0.38 to +0.84 |

Within DSpark, residuals at position one and positions two through five
were +0.014 and +0.72 points. The p99 absolute log-probability difference
on matching tokens was 0.141 versus 0.146 and 0.133 in the plain runs.
This check found no large DSpark-specific mismatch on shared histories.
It cannot validate scores on diverging continuations or identify accepted
versus corrected tokens. The large excess agreement between plain runs
cautions against assuming independent replicates. The data alone do not
identify the cause or establish how much the evaluations were correlated.

## 2026-12-14 10:09 UTC · Hold shared overflow pending gradient agreement

Both arms exceeded 145,000 nonpadding input tokens/s. Shared overflow
was 0.69% slower, and its peak was 1.03 GiB higher. The first gradient
norm differed by **+7.88% before any optimizer update**. Keep pooled
transport as the reference until the discrepancy is explained.

The [regional candidate](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-ppo-cp4-overflow-1214-01)
coordinator and GPU child succeeded, as did the control. The
[paired checker and source pins](https://github.com/marin-community/marin-logbooks/tree/7c2f329a93feed74035ce51f954749cc9e17fe7f/logbooks/140-mochi-levanter/cp4)
verified the same capture digest, packed token digest, model export,
step numbers, full-context shapes and action counts in both receipts.
All six updates per arm reported zero dropped assignments.

| CP4 EP16 arm | Warm seconds | Input tokens/s | Target tokens/s | Peak GiB | Total staging (s) | Total compile (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled 1.125 | 110.306 | 152,097 | 9,506 | 117.51 | 12.62 | 227.72 |
| Shared 1.625, four overflow rows per token | 111.069 | 151,052 | 9,441 | 118.54 | 10.88 | 62.30 |

Divide 16,777,216 inputs or 1,048,576 targets by summed synchronized
update seconds on steps 2–5. Exclude staging, compilation, cold step 1
and profiled step 6. Shared overflow was slower on all four warm steps
by a median 0.184 seconds. Leaving out each warm pair in turn gives
throughput differences from −0.74% to −0.62%. Each arm ran in a
separate allocation. Placement, cache state and order remain confounded.

| Step | Pooled (s) | Shared (s) | Pooled grad norm | Shared grad norm | Relative change | Shared minus pooled loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49.469 | 52.313 | 0.006138 | 0.006622 | +7.88% | +3.32e−7 |
| 2 | 27.783 | 27.928 | 0.007129 | 0.006086 | −14.62% | +1.82e−7 |
| 3 | 27.494 | 27.660 | 0.006541 | 0.006072 | −7.17% | −2.91e−7 |
| 4 | 27.502 | 27.751 | 0.006608 | 0.008030 | +21.52% | −1.07e−7 |
| 5 | 27.527 | 27.730 | 0.006542 | 0.006385 | −2.40% | +4.54e−7 |
| 6 | 27.482 | 27.723 | 0.006720 | 0.007628 | +13.50% | +1.08e−7 |

Relative change uses the pooled gradient norm as denominator. The first
loss was −2.49e−7 pooled and +8.31e−8 shared. Small absolute loss
differences and zero drops cannot establish correct gradients or
equivalent routing. The benchmark does not independently count executed
route replays. After the first update, the trajectories may already
differ. First compare the two transports at frozen initial weights
on the same devices, with repeats per arm. Check expert IDs, assignments,
forward activations and per-layer gradients before interpreting later
steps. The current scalar receipts cannot isolate the cause.

The control receipt digest is recorded at 10:02. Candidate receipt SHA-256
`d312d34b56d5960652bacb5a9598a8c84494e0ca1c2fdbb9f4a5f4524fb26ded`.

## 2026-12-14 10:15 UTC · Capacity startup failure and revised accounting

The leader of `mochi-decode-capacity-1214-01 / capacity-tp1ds2-01`
failed at 10:01:50 UTC before issuing requests. The cold Prometheus
snapshot lacked all 16 running-request gauge samples. The failure receipt
records zero load requests and zero completed HTTP tokens. There is no rate estimate.

The pinned [running and waiting gauges](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/metrics/loggers.py#L498-L516)
and [KV gauge](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/metrics/loggers.py#L566-L574)
use multiprocess mode `mostrecent`. They [receive values with scheduler statistics](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/metrics/loggers.py#L1025-L1040).
With prometheus-client 0.24.1, a fresh multiprocess registry exported
every labeled counter but no unset gauges. Explicit zero updates exposed
the missing series. This reproduces the observed failure on CPU.

[Revision 02](https://github.com/marin-community/marin-logbooks/blob/254318830f24d1c5cbf1c5d30ebfe6a1bd1dfb31/logbooks/140-mochi-levanter/README.md#measure-steady-output-with-partial-responses)
uses all six counter families on all 16 ranks to reconcile exactly 2,080
tokens before load. All load and drain scrapes require every gauge and
counter on every rank. Missing gauges never count as zeros. Schema errors
include metric names and series counts without label values. CPU checks
rejected 15-rank data, accepted 16 explicit zeros and reconciled both
sustained windows with a single drain against a loopback service withholding
gauges until load. The revised private manifest SHA-256 is
`3c381434d0e7261597cb45092263796ef1dc2eef027212addacf603602228e78`.
The workload and GPU budget are unchanged.

## 2026-12-14 10:21 UTC · Profile and frozen-policy validation sources

The [parameterized reproductions](https://github.com/marin-community/marin-logbooks/blob/fa36e707c019a3ab051a1f71dc3c811b90fbf8e8/logbooks/140-mochi-levanter/README.md#select-a-profiler-plain-ep8-or-frozen-validation-run)
use the same panel, model and pinned vLLM as the fixed-work sweep.

- The TP1 profile was submitted as `mochi-decode-profile-tp1-1214-01`.
  TP2 uses a separate regional submission. Each profiles ordinary EP16
  decode with a 1,660-second parent limit. The worker configuration
  remains 2,400 seconds. Original source manifest
  `cf71f3c0d25e06e744af191b6f93d48a8fec4192a313d6a342400df8143ab346`.
- The ordinary TP1 EP8 arm needs the main model and the baseline probes.
  Its coordinator skips the draft manifest and draft configuration
  when every selected arm uses plain decoding. Private coordinator
  SHA-256 `d54811f56656849d6d17dedb301549f01c40991cf61335a3fe574a2047278f30`.
  Worker SHA-256 `9b633a58b8387e3ed3d2fefe8f7c108b98ae6281cbe0a4dad6c7fb6bb6d4c302`.
- `mochi-decode-validation-1214-01` failed its CPU preflight on draft
  manifest permissions before any GPU allocation. It provides no
  decoding evidence. Restore normal hub access before retrying. The
  validation parent limit was 1,680 seconds and the configured worker
  limit was 2,800 seconds. Original source manifest
  `bfbc2e6b915910bad8c7e3b2c5784531ba2568eb015b41a905375d72dbecfcfb`.

The public reproductions matched both original profile and both validation
server argument lists after accounting for script locations and module
names. Six CPU validation tests passed, as did 200 reference timeline
checks, rank and graph checks and CPU Kineto capture. These checks do
not establish CUDA behavior, GPU timing or policy equivalence.

### Limits on adaptive depth

On [vLLM 36cef9c0caf3](https://github.com/marin-community/vllm/tree/36cef9c0caf3),
[data parallelism above one disables the batch-size depth schedule](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/config/vllm.py#L991-L1008).
Separately, [adaptive verification requires target graph support ALWAYS](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py#L481-L497).
[FlashInfer](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/attention/backends/flashinfer.py#L977-L1012)
reports only uniform-batch or uniform single-token decode support here.
[ShortConv](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/attention/backends/short_conv_attn.py#L50)
inherits [uniform-batch support](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/attention/backends/mamba_attn.py#L93).
Configuration alone cannot enable either mechanism in these layouts.

## 2026-12-14 10:30 UTC · Decoder profiler failure and plain EP8 budget

The `profile-tp1-01` worker in `mochi-decode-profile-tp1-1214-01`
failed at 10:21:21 UTC. The reducer found 30 forward spans where it
expected ten. There is no usable kernel-share result. The first
[reducer](https://github.com/marin-community/marin-logbooks/blob/fa36e707c019a3ab051a1f71dc3c811b90fbf8e8/logbooks/140-mochi-levanter/profile_math.py)
selected by name across all categories. The Kineto revision pinned by
PyTorch 2.11 [distinguishes CPU and GPU markers](https://github.com/pytorch/kineto/blob/7a731b6ae01cfc2b1fc75d83a91f84e682e43fd7/libkineto/src/ActivityType.cpp#L22-L23)
and [projects the same name onto GPU streams](https://github.com/pytorch/kineto/blob/7a731b6ae01cfc2b1fc75d83a91f84e682e43fd7/libkineto/src/CuptiActivityProfiler.cpp#L497-L529).
Ten host calls with two projections each reproduce the observed count.
The temporary trace was discarded, so the actual category split remains unknown.

The [revised TP1 and TP2 profiler](https://github.com/marin-community/marin-logbooks/blob/3b67525ccd9f8f328809fe727ac5f1779179448e/logbooks/140-mochi-levanter/README.md#profile-tp1-or-tp2)
counts categories, requires ten host forwards and identifies sampler
launches by host annotations. It retains the middle six steps and the
same device, rank, graph and sampling checks. CPU tests reproduced
the 30-marker case, including an unrelated kernel overlapping a GPU
sampler projection. They rejected nine or eleven host calls, GPU-only
markers and an extra device. The real CPU trace used PyTorch 2.14 and
synthetic GPU events. CUDA qualification remains open. Revision 02
manifest SHA-256 `e84caac7099208084fc1dec8dc5a4c667b0a4fc1e67121b3595eb00502072270`.

The [plain EP8 arm](https://github.com/marin-community/marin-logbooks/blob/3b67525ccd9f8f328809fe727ac5f1779179448e/logbooks/140-mochi-levanter/README.md#plain-ep8)
launched as `mochi-decode-tp1ep8-1214-03` at 10:25:37 UTC. The
coordinator is unchanged. The submitted worker supersedes the 10:21
worker pin with SHA-256
`6f7770d2d8dc96f7fa57509c96b0106460ec5c43597ffd02c107a2429121dddc`.
Only plain TP1 EP8 raises GPU memory utilization from 0.90 to 0.97.
The parameterized commands matched all ten arm configurations after
normalizing the launcher path.

TP1 DP16 startup reported 70.62 GiB for 960,019 KV tokens on a
184.30 GiB GPU at 0.90. Linear scaling gives 19.28 GiB for one
262,144-token context. Halving EP adds 24 experts per rank per layer,
or 48 × 24 × 3 × 3,072² × 2 bytes = 60.75 GiB of BF16 weights.
If other allocations stay constant, this leaves 9.87 GiB at 0.90
or 22.77 GiB at 0.97. These are planning estimates. EP8 capacity,
graph overhead and room for speculation need separate measurements.

## 2026-12-14 10:44 UTC · Single-combine routing variants

Combining once restored the first scalar loss in .403 and .404.
**Keep pooled as the reference.** The first gradient norms still differ
and later updates diverge. The earlier .402 comparison used
the same pooled control.

The [three overlays, manifest and receipt checker](https://github.com/marin-community/marin-logbooks/tree/8ddbb127ee30ad192b78c67536edcecd1a1208b1/logbooks/140-mochi-levanter/cp4)
rebuild each candidate independently from .402 at the same 1.625
capacity and four overflow rows per token. All three full tree hashes
matched, and all three CPU plans matched the frozen plans except for
a placeholder capture location. The .405 verifier includes the 19th
changed file `ep_common.py` missing from the original difference list.
This correction leaves the executed tree unchanged.

All three jobs used the regional 08a controller, 16 hosts of four
GB200s, batch priority, a 1,660-second parent limit and zero retries.
Each configuration replays six CP4 EP16 PPO updates from the same
SFT export on the same full-context capture. Versions below omit the common prefix
`2026.12.14`.

- [.403](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-ppo-cp4-combine-1214-01)
  restores the original top-eight order before one weighted reduction.
- [.404](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-ppo-cp4-paired-combine-1214-01)
  also returns input gradients to sorted slots before transposing dispatch.
- [.405](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-ppo-cp4-direct-combine-1214-01)
  advances direct input and return offsets by rows sent in prior rounds.

Both coordinators and GPU children succeeded for .403 and .404. All
six updates per arm matched the .401 input fingerprint and action
count with zero reported drops. The .405 submission at 10:35:06 UTC
awaits a verified receipt.

| Variant | Warm seconds | Input tokens/s | Change vs .401 | Peak GiB | First loss change |
| --- | ---: | ---: | ---: | ---: | ---: |
| .401 pooled | 110.306 | 152,097 | — | 117.51 | — |
| .402 original shared | 111.069 | 151,052 | −0.69% | 118.54 | +3.32e−7 |
| .403 one combine | 112.959 | 148,525 | −2.35% | 118.54 | 0 |
| .404 paired combine | 117.271 | 143,064 | −5.94% | 118.17 | 0 |

| Gradient norm vs .401 | Update 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| .402 | +7.88% | −14.62% | −7.17% | +21.52% | −2.40% | +13.50% |
| .403 | +0.33% | −10.89% | −1.71% | −5.84% | +5.42% | +178.29% |
| .404 | +0.30% | −15.65% | +69.18% | +65.62% | −6.94% | +17.56% |

Divide 16,777,216 input tokens by summed synchronized update time on
steps 2–5. Exclude cold step 1, profiled step 6, staging and compilation.
Separate allocations leave order and placement confounded. Only update
1 compares the same starting weights. Later measurements include the
effects of previous optimizer steps. A matching scalar loss gives no
guarantee of matching states. Only 16,384 of 262,144 predictor positions
per row have recorded routes. The remaining 93.75% route live and
can change experts if their inputs drift.

### What the CPU checks isolate

The [portable probe](https://github.com/marin-community/marin-logbooks/blob/8ddbb127ee30ad192b78c67536edcecd1a1208b1/logbooks/140-mochi-levanter/cp4/numerics.py)
ran 20 cases per shared variant plus four repeated-prompt cases each.
In a four-round BF16 skew case the original .402 differed from pooled
by 0.3515% relative L2 in output and 0.3336% in input gradients. One
combine removed the output discrepancy. Paired and direct also removed
the input-gradient discrepancy. Expert gradients remained different in
each arm at 0.2346% for W13 and 0.2516% for W2. Relative to a single
receiver pass, the changed experts were exactly those split across
passes in each scheme.

With eight hot rows per sender across 16 simulated ranks, .402 produced
123 unequal BF16 values among 4,096 when each copy was compared with
its group's first copy. All three overlays restored equal outputs.
These synthetic probes use dense all-gather emulation and portable
ragged-dot kernels. They demonstrate an effect of rounding and per-expert
splits. They cannot identify which mechanism drove the PPO gradient
changes. A useful next check would compare layerwise activations,
executed routes and expert gradients before any optimizer step.

## 2026-12-14 10:44 UTC · Capacity required when a group retains all eight slots

The [offline calculation](https://github.com/marin-community/marin-logbooks/blob/9f7c05b6f7ea2050803a90b67f1201287a4e9447/logbooks/140-mochi-levanter/README.md#estimate-group-occupancy-and-draft-overlap-offline)
suggests that even DS2 has little room for wasted work. Use the 64+192
thought experiment above. At 50% learner duty the 19 warm control
updates allow 28.269 seconds per update. Charging the full sync pause
leaves 23.269 seconds for generation. The target is 32 groups of eight
per update. A budget of 128 groups allows four such intervals per
group on average, or 93.074 active seconds.

Apply Little’s law with the fixed-work HTTP completion times. If a group
keeps all eight slots until the last completion, multiply mean group
maximum by 32 / 23.269. If each trajectory occupies one slot only until
it finishes, multiply mean request duration by 256 / 23.269. Both means
include queue and prefill time from the same dispatch start.

| Archived arm | Mean group maximum (s) | Mean request (s) | Groups required of 128 | Individual requests required of 1,024 |
| --- | ---: | ---: | ---: | ---: |
| TP1 plain 01 | 186.10 | 132.48 | 255.9 | 1,457.5 |
| TP1 DS2 02 | 125.43 | 89.81 | 172.5 | 988.1 |
| TP1 DS4 02 | 140.12 | 97.60 | 192.7 | 1,073.7 |
| TP1 DS8 02 | 160.81 | 106.89 | 221.2 | 1,176.0 |

In DS2 the summed request durations filled 71.6% of eight times the
summed group maxima. Half the groups took longer than four ideal
intervals, and the slowest took 12.34. The 28 of 128 responses forced
to the 16,384-token cap accounted for 67.01% of output across five
groups. Those tails matter even if most requests are short.

These are conditional mean requirements. There was no steady stream
in this test. An initial wave of 128 on one engine drains to zero,
whereas the 12-engine target averages about 85 simultaneous requests
per engine. Real stopping, queuing, synchronization and re-prefill,
rejected or delayed groups, policy drift and engine imbalance can all
change the calculation. Four intervals are an average capacity budget.
They do not predict policy age or count stale samples.

### A third verification node and the long groups

The DS4 observer sampled 5,540 eligible rounds on these same lengths.
Retaining the first two proposals gives 1.8392 emitted tokens per
observed round including the target token. Adding a third sequential
proposal yielded another 0.0937 on these prefixes. For a second root
choice, expected recovery at first rejection adds 0.0874. The paired
difference was −0.0063 tokens per round, with an exploratory 95%
interval of −0.0396 to +0.0167 over 4,000 prompt-group bootstrap
resamples. This gives little reason to add a tree verifier. The
comparison holds sampled prefixes fixed and excludes changes to
verification cost and downstream trajectories.

| Responses at cap in each group | Groups | Forced output tokens | Sampled rounds | First-proposal overlap | Target mass in draft support |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eight | 3 | 393,216 | 3,198 | 56.42% | 98.03% |
| Some | 2 | 139,905 | 1,160 | 62.40% | 93.88% |
| None | 11 | 151,524 | 1,182 | 63.97% | 94.54% |

At each sampled round, overlap sums the smaller of the target and draft
probabilities at each token. Support sums target mass where draft logits
are finite. The three all-capped groups supply 57.43% of panel output
and have lower overlap despite high support. This motivates a check
of draft calibration on long rollouts. Task mix, prompt and response
lengths vary together. These aggregates cannot show whether overlap
decays within a response.

Including the prompt, 269,330 of 684,645 forced output positions (39.34%)
lie beyond absolute position 8,192, counting from one. The
[Mochi recipe](https://github.com/marin-community/marin/blob/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1/experiments/post_training/drafting/dspark_sft.py#L222-L243)
at the integration pin sets `max_sequence_length=8192` for
`--preset mochi-agentic-50m --draft-size two-layer`. This describes
the recipe. The archived draft's actual training history remains
unverified.

## 2026-12-14 10:45 UTC · Direct offsets match first loss and nearly match throughput

The [.405 direct-offset replay](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-ppo-cp4-direct-combine-1214-01)
coordinator and GPU worker both succeeded. The
[paired checker](https://github.com/marin-community/marin-logbooks/blob/8ddbb127ee30ad192b78c67536edcecd1a1208b1/logbooks/140-mochi-levanter/cp4/compare.py)
verified all six updates against .401 with matching input and action
counts, capture and token digests, and zero reported drops. Use the same
timing boundaries as above. The four warm updates took 110.393 seconds
for **151,977 input tokens/s** (−0.079% vs pooled). Direct offsets won
two warm pairs out of four. Omitting one warm pair at a time gave
−0.119% to −0.025%. Peak was 119.059 GiB, about 1.55 GiB above pooled.

The first scalar loss matched exactly. Gradient norms were 0.00613837503
for pooled and 0.00613837643 for direct, a relative difference of
+2.276e−7 before the first optimizer update. Later steps differed sharply.

| .405 vs .401 | Update 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Relative gradient norm change | +0.000023% | −18.79% | −9.21% | +199.78% | −6.33% | +3.25% |
| Loss difference | 0 | −2.25e−7 | −7.80e−7 | −6.30e−7 | −6.96e−7 | −4.45e−7 |

Keep pooled for the learner. The first norm is close, yet it says
nothing about the direction of the gradient. Compare the first
per-layer gradient tensors and the next optimizer state before
attributing subsequent drift to any one transport detail.

## 2026-12-14 10:45 UTC · Plain TP1 EP8 improves output per GPU-hour

Both the coordinator and worker of
[EP8 03](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-tp1ep8-1214-03)
succeeded. The [plain EP8 worker](https://github.com/marin-community/marin-logbooks/blob/3b67525ccd9f8f328809fe727ac5f1779179448e/logbooks/140-mochi-levanter/README.md#plain-ep8)
and EP16 01 used the same TP1 panel with 128 concurrent requests,
684,645 forced output tokens and no drafter. Time runs from the common
dispatch start after warm-up to the last validated response, including
drain. GPU-hours count this interval only.

| Arm | GPUs | Memory fraction | Seconds | Output tokens/s | Output tokens/GPU-hour | Median group (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EP16 01 | 16 | 0.90 | 389.928 | 1,755.82 | 395,060 | 136.84 |
| EP8 03 | 8 | 0.97 | 489.080 | 1,399.86 | 629,939 | 183.90 |

EP8 took 25.43% longer on one engine. Normalizing by devices gives
59.45% more output per GPU-hour. EP8 matched 31 of 32 greedy TP1 probe
choices. Mean absolute change in reference-choice log probability was
0.00597 and maximum change was 0.12589. The fixed-work counters showed
no positive preemption delta. Counter subtraction omits nonpositive
entries and cannot independently prove full telemetry coverage.

The EP8 startup log on rank zero reports 181.92 GiB free of 184.30 GiB
before launch, 149.42 GiB of weights and 25.33 GiB for 344,292 KV tokens.
The latter exceeds the earlier estimate and fits a single 262,144-token
context. It establishes neither room for speculative decoding nor
steady-state concurrency. Both the EP size and memory fraction changed.
Each arm ran once. Two concurrent EP8 replicas, real stopping, route
capture, publication and end-to-end training remain unmeasured here.

## 2026-12-14 11:00 UTC · TP1 profile, archived suffix lookup and split serving windows

### TP1 cadence and trace gaps

The [revised TP1 profile](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-profile-tp1-1214-02)
from 10:44:08 UTC supplied four host receipts covering 16 EP ranks
and 16 DP schedulers. The [rank checker](https://github.com/marin-community/marin-logbooks/blob/15bfbf164815daa79a70e711ec4821c3c2d54d73/logbooks/140-mochi-levanter/profile_report.py)
verified the panel and ten CPU forward annotations per worker. Each
also had 20 GPU projections. That reproduces the original count of
30 without recovering the earlier trace. All 96 interior forwards
used full CUDA graph replay. Each local batch of 7–9 active requests
dispatched at size 16. Every rank had sampler correlations.

The median of the worker medians over **624 unprofiled intervals was
28.536 ms**. Rank medians ranged from 28.524 to 28.557 ms. The scheduler
interval median across ranks was 28.536 ms, with medians of 0.357 ms
for scheduling and 0.043 ms for updates. Those host times can overlap
other work.

Profiled wall time averaged over six steps per rank ranged from 28.315
to 254.871 ms with a rank median of 32.074 ms. Ranks 5, 7, 9 and 10
each had 225.566–225.735 ms per step with no classified device activity
in the traced window. They dominate any pooled idle fraction. The trace
windows start independently. The gaps could reflect instrumentation
or scheduling and do not establish sustained GPU idleness.

| Traced category | Median over ranks of ms per interior step |
| --- | ---: |
| Unclassified kernel activity | 10.790 |
| Expert compute | 8.947 |
| Gather, scatter or all-to-all candidates | 3.980 |
| No recorded activity | 3.803 |
| Other matmuls | 1.843 |
| Mixed overlap | 1.653 |
| Attention | 0.760 |
| Routing | 0.380 |
| Sampler | 0.036 |
| Copy or set | 0.025 |

Categories use kernel names and launch correlations. Separate medians
do not sum to a representative step. These traces cannot isolate a
critical path, prove collective bandwidth limits or predict throughput
at another concurrency. The TP2 comparison submitted at 10:54:48 UTC
requires its own receipts.

### CPU suffix lookup

The [regional CPU job](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-lookup-1214-01)
submitted at 10:52:46 UTC succeeded. Its
[reproduction and oracle](https://github.com/marin-community/marin-logbooks/blob/15bfbf164815daa79a70e711ec4821c3c2d54d73/logbooks/140-mochi-levanter/README.md#screen-deterministic-suffix-lookup-on-cpu)
use 4 vCPUs, 16 GB memory, 48 GB disk, a 1,200-second limit and zero
retries. Local validation passed 3,072 comparisons to a direct search
and a full-size synthetic panel. The checker reconciled all 36 returned
aggregates, including 28 responses at the cap and 100 below. The original
staged simulator SHA-256 is
`2da31de412dc54932022aa98c52c97ebaf0d3eb58e7941dff9f304f674cd7fd9`.

Each cell divides 684,645 archived response tokens by target rounds,
including initial tokens, misses and terminal truncation. Search the
current prefix for the longest repeated suffix of length two to four
with a known continuation. K is the maximum number of proposed tokens.

| Tie rule | K = 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| Earliest | 1.3088 | 1.4414 | 1.5109 | 1.5515 |
| Latest | 1.3311 | 1.4776 | 1.5535 | 1.5996 |
| Latest with last-token fill | 1.3311 | 1.4776 | 1.5536 | 1.5996 |

The upstream-style three-slot simulation took 440,679 rounds,
including 184,613 searches without a match. Only 22 of 553,684 fill
slots were accepted. Capped responses yielded 1.5284 tokens per round,
others 1.6074. In the independent DS2 02 fixed-work run, the proxy of
one target token plus accepted tokens per draft was
1 + 310,021 / 374,567 = 1.8277. This proxy differs from the exact
generated count by 57 tokens across the panel. The three-slot lookup
would need an average round cost below about **85.0% of DS2** to win
at comparable batching. Even four slots would need below 87.5%.

The CPU study replays realized training responses. Their prompts and
lengths match the decode panel, but the panel digest does not cover
the response content. Matching a deterministic draft to the realized
target path estimates copy opportunity. The study measures neither GPU timing nor policy quality.

### Split serving plan

The [split driver](https://github.com/marin-community/marin-logbooks/blob/15bfbf164815daa79a70e711ec4821c3c2d54d73/logbooks/140-mochi-levanter/README.md#measure-steady-output-with-partial-responses)
supports separate plain TP1 windows at 128 and 85 clients, in that
order with a new allocation and full drain for each. Plain TP1 needs
no draft. Prefer separate windows under the 1,660-second parent cap.
The deadline reserves 420 seconds for drain and 35 for counters, leaving
1,035 seconds from Python coordinator start for scheduling, setup,
warm-up and admissions. This includes at least 120 seconds, 128 new
requests and 684,645 emitted tokens before each measured window.

The staging manifest SHA-256 is
`2acedc175532401c5b548f86c9daf7efd3bf4ff9b19ebb3d8d3ec24efb237702`.
Both server argument lists matched staging. All six CPU loopback modes
passed across plain TP1 and DS2 with 85, 128 or the combined ramp.
Tests checked uninitialized gauges, complete counters, load coverage
on all 16 ranks, four blocks per window and exact reconciliation after
drain. This entry reports no sustained GPU measurement.

## 2026-12-14 11:03 UTC · Active experts on archived response routes

The [regional CPU job](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-expert-occupancy-1214-01)
submitted at 10:57:17 UTC succeeded. The
[reproduction](https://github.com/marin-community/marin-logbooks/blob/32bcc8622306e64dc32217f05174082087d935eb/logbooks/140-mochi-levanter/README.md#estimate-expert-matrices-touched-in-one-decode-step)
uses the .401 capture with SHA-256
`01344eca1636c95b6013a7cfbf8e94e3e32b1f774d64b05707fe8cc24d487cd3`.
These are 16 full responses to two long prompts, separate from the
128-response panel. The original source SHA-256 was
`ecb9eea0df3e978bd88f2ae53727f5de46e493007bb98beee464670a2acd34ac`.

For each client count, draw 256 synthetic batches of independent
response windows with replacement. Count the union of top-eight expert
IDs separately at each of 48 layers. Reuse starts for widths 1, 3, 5
and 9. The [Hero geometry](https://github.com/marin-community/marin/blob/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1/experiments/grug/moe_hero_ep/heuristic.py#L85-L118)
uses 384 routed experts and a 3,072-wide latent projection. Each
routed expert contributes three BF16 matrices, or
3 × 3,072² × 2 bytes = 54 MiB. The denominator for active fraction
is 48 × 384 layer-expert pairs. The maximum is taken across ranks
within each draw before averaging.

| Layout | Clients per engine | Width | Mean active fraction | Mean GiB/rank | Mean max GiB/rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 85 | 1 | 46.39% | 28.18 | 31.91 |
| EP16 | 85 | 3 | 61.38% | 37.29 | 41.68 |
| EP16 | 128 | 1 | 52.76% | 32.05 | 36.08 |
| EP16 | 128 | 3 | 66.57% | 40.44 | 44.91 |
| EP16 | 128 | 5 | 71.80% | 43.62 | 48.03 |
| EP16 | 128 | 9 | 76.76% | 46.63 | 50.82 |
| EP8 | 64 | 1 | 41.89% | 50.90 | 56.55 |
| EP8 | 64 | 3 | 57.50% | 69.87 | 76.94 |

At 128 total slots, splitting into two EP8 engines with 64 clients
each touches fewer experts per engine but more distinct weight bytes
per rank than one EP16 engine. This uses the single-engine estimate
for each half. TP2 here keeps EP16 and therefore the same expert
partitioning. The earlier EP8 latency test used 128 clients on one
engine, a different comparison.

At EP16 and 128 clients, tripling the width raised the distinct routed
weight footprint by about 26%. Width three uses consecutive **recorded**
tokens as a proxy for an ideal two-proposal verification step. Rejected
and speculative branches can visit different experts. These figures
exclude shared experts, activations, cache behavior and repeated reads.
They do not measure HBM traffic or explain observed latency by themselves.

All 40 aggregate rows passed grid, monotonicity, rank and byte checks.
The CPU implementation matched 96 independent layerwise unions with
repeated and boundary starts. The samples reflect reuse within just two
prompts and cannot establish production routing diversity.

## 2026-12-14 11:08 UTC · TP2 profile and fine TP1 graph sizes

The [TP2 02 profile](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-profile-tp2-1214-02)
coordinator and GPU child succeeded. The
[rank checker](https://github.com/marin-community/marin-logbooks/blob/2703418d168b2173ef64252410764b7b0abcf33a/logbooks/140-mochi-levanter/profile_report.py)
verified the same panel, four hosts, 16 EP ranks and all DP schedulers.
Both arms replayed full graphs on 96 of 96 interior forwards and
correlated sampler activity on 16 ranks. Both had ten CPU and 20
projected GPU forward markers per rank.

**TP2 shortened the median unprofiled worker interval by 5.16%** on the
short decode profile. This statistic takes the median over the 16 rank
medians from 39 intervals each. The 624 observations include simultaneous
rank work and do not represent 624 independent steps. Both single-engine
arms used 16 GB200s and 128 concurrent 320-token responses after warm-up.

| Measurement | TP1 DP16 EP16 | TP2 DP8 EP16 |
| --- | ---: | ---: |
| Unprofiled worker interval (ms) | 28.536 | 27.065 |
| Range of rank medians (ms) | 28.524–28.557 | 27.044–27.077 |
| Median scheduler interval (ms) | 28.536 | 27.068 |
| Median scheduling time (ms) | 0.357 | 0.656 |
| Median scheduler update time (ms) | 0.043 | 0.063 |
| Local requests (all ten calls per rank) | 7–9 | 15–17 |
| Full graph dispatch size | 16 | 24 |
| Median traced wall per step (ms) | 32.074 | 43.053 |
| Median traced active union per step (ms) | 28.203 | 26.215 |

TP2 ranks 0–3 averaged 211–219 ms of idle gaps per traced step. TP1
also had four affected ranks. This makes the traced wall comparison
unreliable. The active union counts time covered by one or more recorded
device activities in each interior window. Disjoint category medians
include 8.947 vs 8.571 ms in expert compute and 3.980 vs 3.287 ms in
gather, scatter or all-to-all candidates (TP1 vs TP2). TP2 also had
1.108 ms in the candidate TP reduction category.

| Substring of kernel name | TP1 ms per step | TP2 ms per step |
| --- | ---: | ---: |
| `nvjet` | 6.617 | 4.271 |
| `fused_moe_kernel` | 8.977 | 8.571 |
| `ReduceScatter` | 2.943 | 1.955 |
| `AllGather` | 1.082 | 0.957 |
| `oneshotAllreduce` | 0.000 | 1.250 |

These are **partial, inclusive** medians. For each rank, sum matching
activity in its 24 retained kernel entries and divide by six interior
steps. A missing entry contributes zero. Durations can overlap, and
the retained lists omit less frequent names. These figures cannot be
summed or used to attribute the interval change. TP2 also changes local
batch size, graph padding and communication. This diagnostic excludes
long-generation drain, learner updates and weight synchronization.
The earlier whole-panel measurement remains the comparison for fixed
work.

The [TP1 03 profile](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-profile-tp1-1214-03)
was submitted at 11:05:44 UTC. The
[one-line overlay and invocation](https://github.com/marin-community/marin-logbooks/blob/2703418d168b2173ef64252410764b7b0abcf33a/logbooks/140-mochi-levanter/README.md#profile-the-fine-tp1-capture-grid)
change only the capture grid to sizes 1–16 and 24–256 in steps of eight.
The original fine-grid manifest SHA-256 is
`141d7cdbc1a7ea121217248e6a47d7b52661b61e37ee007ca01b89450e618b57`.
CPU profiler checks passed and the public TP1 server arguments matched
the frozen submission after normalizing launcher and module paths.
GPU timing for the fine grid is pending at this entry.

## 2026-12-14 11:18 UTC · Fine TP1 graph sizes reduce padding in the short profile

The [TP1 03 coordinator and worker](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-profile-tp1-1214-03)
both succeeded. The [four-host check](https://github.com/marin-community/marin-logbooks/blob/2703418d168b2173ef64252410764b7b0abcf33a/logbooks/140-mochi-levanter/profile_report.py)
verified the same panel, 16 EP ranks, 16 DP schedulers and 96 of 96
interior full graph replays. Every rank reported sampler correlations.
The **unprofiled median interval fell 7.42%** from TP1 02 to 03.

| TP1 DP16 EP16 | 02 default | 03 fine |
| --- | ---: | ---: |
| Median of worker interval medians (ms) | 28.536 | 26.419 |
| Range of worker medians (ms) | 28.524–28.557 | 26.375–26.459 |
| Scheduler median interval (ms) | 28.536 | 26.419 |
| Local active request range | 7–9 | 7–10 |
| Full graph size on all 160 recorded calls | 16 | 10 |
| Active / dispatched request slots | 1,280 / 2,560 | 1,280 / 1,600 |
| Padded request slots | 1,280 | 320 |

For each run the unprofiled statistic uses 39 intervals per worker,
624 in all, with concurrent workers sharing the load. Slot counts use
ten recorded calls per worker. The occupied fraction rose from 50% to
80%. This is a graph padding measure. It says nothing about the GPU's
compute utilization or token packing in the learner.

The fine grid had six ranks with more than 200 ms of idle gaps per
traced step. The median traced wall was 38.182 ms per step while the
median active union was 27.170 ms. Use the unprofiled intervals for
cadence. The two jobs ran separately with different local request
distributions. There is one comparison, with no long drain, policy
publication or end-to-end speed measurement.

### Plain TP1 capacity at 128 clients

The [128-client job](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-plain-capacity-1214-01)
was submitted at 11:17:06 UTC. Its
[capacity-specific overlay and command](https://github.com/marin-community/marin-logbooks/blob/70f8ee5febc2df8428069fdbca2837f4207d8700/logbooks/140-mochi-levanter/README.md#measure-steady-output-with-partial-responses)
set sizes 1–16 and 24–256 in steps of eight on plain TP1. The overlay
retains the DS2 defaults. Use a clean source copy separate from the
profiling overlay. The original capacity manifest SHA-256 is
`9d3928442aefcaba08fa95abba5563648ba7cf08f877ff8916d6e7a146f72d21`.

The decode worker and capacity validator were the only code changes from the
previous plain capacity stage. Both launch argument lists matched the
private stage after normalizing the wrapper path. All six CPU loopback
combinations passed for TP1 and DS2 at 85, 128 and the combined ramp,
including the graph-size and argument checks. The 128-client GPU
result is pending at this entry.

## 2026-12-14 12:03 UTC · One-engine capacity with continuous replacement

The [128-client job](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-plain-capacity-1214-01)
and [85-client job](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-plain-capacity-1214-02)
each ran a separate plain TP1 EP16 engine on 16 GB200s with the fine
capture grid. Both used the same shuffled 128-request tape, fixed
lengths and HTTP seeds. Each client requested another item as soon as
its current response completed. The workload did not collect rollout
log probabilities or routes, install policies, or train.

The [receipt checker](https://github.com/marin-community/marin-logbooks/blob/f0ec4ee93afce2c2abdbdc14da53d28fd2ed2393/logbooks/140-mochi-levanter/capacity_report.py)
checks each window on its own timeline. Divide the total generated
counter delta on all 16 DP ranks by seconds between scrape midpoints.
Include replacement prefills, waiting and partial responses. Exclude
compilation, probes, warm-up, lead-in and final drain. Each measurement
starts after the lead-in has admitted 128 requests, spent at least 120
seconds and generated at least 684,645 tokens. It ends at the first
qualifying scrape after another 684,645 tokens. Blocks are consecutive
slices of this same window and share long-running requests.

Both coordinators and GPU workers succeeded. The
[fine-grid setup](https://github.com/marin-community/marin-logbooks/blob/70f8ee5febc2df8428069fdbca2837f4207d8700/logbooks/140-mochi-levanter/README.md#measure-steady-output-with-partial-responses)
used manifest SHA-256
`9d3928442aefcaba08fa95abba5563648ba7cf08f877ff8916d6e7a146f72d21`.
Both windows verified order digest
`a705fa9b55761be862787cd5782e1d6a7a31b4eced32385d30548e9f46dc3ae6`
and matched 32 of 32 initial greedy probes.

| Plain TP1, one engine | 128 clients | 85 clients |
| --- | ---: | ---: |
| Lead-in (s) | 177.887 | 232.433 |
| Sustained window (s) | 159.180 | 213.743 |
| Generated tokens | 690,081 | 687,832 |
| Generated tokens/s | **4,335.24** | **3,218.03** |
| Generated tokens/s/client | 33.87 | 37.86 |
| Replacement prefill tokens | 78,381 | 55,820 |
| HTTP completions in window | 101 | 70 |
| Four successive block rates (tokens/s) | 4,244 / 4,264 / 4,475 / 4,366 | 3,187 / 3,158 / 3,276 / 3,252 |
| Second-half rate / first-half rate | 1.039 | 1.029 |
| Mean running / waiting | 127.95 / 0 | 84.98 / 0 |
| Mean slots assigned 16,384 output tokens | 83.42 | 64.25 |
| Busiest observed rank KV fraction | 13.24% | 12.09% |
| Final drain (s) | 377.760 | 324.173 |
| Full load requests after drain | 426 | 322 |
| Full load generated tokens after drain | 2,252,311 | 1,728,529 |

All 16 ranks emitted tokens and no request errors or preemptions
were recorded. HTTP completions alone omit tokens on unfinished
responses. At 128, completed responses in the measured window returned
260,549 tokens. Unreturned output rose from 456,963 to 886,495,
so 260,549 + 886,495 − 456,963 = 690,081. At 85 the corresponding
identity is 216,285 + 913,121 − 441,574 = 687,832. Complete HTTP
output and generation counters matched exactly after each drain.

The 128-client engine generated 34.72% more tokens per second and
fewer per client. The share of clients with cap-length work differed
between the windows. One allocation per arm and four dependent blocks
leave length mix, timing drift and placement confounded.

### What the rates imply under an optimistic duty model

The 64+128 control trained 25,971,596 loss tokens across updates 2–20.
Hold its learner update time at 268.555 seconds and its synchronization
pauses at 95.007 seconds. Time excluding evaluation and waiting was
454.587 seconds. Assume linear fleet scaling, uniform loading, every
generated token useful and full overlap outside sync. Divide the learner
time by the larger of 454.587 seconds and sync plus token generation
time. Count all learner and inference GPUs in the GPU-hour denominator.

| Hypothetical fleet | Total clients | Projected generated tokens/s | Duty at 100% / 90% / 80% useful | Trained tokens/GPU-hour at 100% |
| --- | ---: | ---: | ---: | ---: |
| 8 × 128 | 1,024 | 34,682 | 31.82% / 28.97% / 26.05% | 577,072 |
| 12 × 85 | 1,020 | 38,616 | 34.99% / 31.88% / 28.70% | 475,826 |
| 12 × 128 | 1,536 | 52,023 | 45.19% / 41.33% / 37.35% | 614,608 |

At roughly equal client counts, twelve engines project 11.34% more
aggregate output than eight, but about 17.54% fewer trained tokens per
GPU-hour when the extra rack is charged. Neither measured per-engine
rate reaches 4,895 useful tokens/s, the minimum for 50% learner duty
with twelve engines under these assumptions. The third row also needs
512 more slots than the current budget. Group completion, policy lag,
true stopping, rejected samples, route capture and re-prefill can
change both the useful fraction and the rates. No multi-engine online
duty improvement was measured.

### 192-client sensitivity in progress

The [192-client overlay](https://github.com/marin-community/marin-logbooks/blob/f0ec4ee93afce2c2abdbdc14da53d28fd2ed2393/logbooks/140-mochi-levanter/README.md#stage-the-192-client-sensitivity)
builds on the plain TP1 fine-grid capacity patch. It adds `192` as
a single-window option and increases the client socket limit from
160 to 224 for measurement and validation. The wider manifest SHA-256
is `a40193a60b27079667e795d147d4637fa54d60c747fb3c144796ba60de2ee78c`.
The [plain TP1 run](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-plain-capacity-1214-04)
was submitted at 12:02:26 UTC. All eight CPU loopback
combinations passed. The receipt checker rejected twelve corrupted
versions of the 128-client result.

Eight engines at 192 and twelve at 128 share a total of 1,536 clients,
512 above the current 1,024. Twelve at 192 would require 2,304 clients.
The 192-client result is pending at this entry. The diagnostic
leaves online scheduling unchanged.

## 2026-12-14 12:28 UTC · 192-client serving sensitivity

The [192-client coordinator and worker](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-plain-capacity-1214-04)
succeeded. One plain TP1 EP16 engine on 16 GB200s generated **5,478.03
tokens/s** over 127.206 seconds. This is 26.36% above 128 clients.
Throughput per client fell from 33.87 to 28.53 tokens/s. The
[three-receipt reproduction](https://github.com/marin-community/marin-logbooks/blob/d1319319389bff88bd8a9acbb839e28cb3b274f8/logbooks/140-mochi-levanter/README.md#check-split-receipts-and-estimate-learner-duty)
uses [the fine grid](https://github.com/marin-community/marin-logbooks/blob/d1319319389bff88bd8a9acbb839e28cb3b274f8/logbooks/140-mochi-levanter/capacity-fine.patch)
followed by [the wider client patch](https://github.com/marin-community/marin-logbooks/blob/d1319319389bff88bd8a9acbb839e28cb3b274f8/logbooks/140-mochi-levanter/capacity-wide.patch).
Both applied to a clean source copy in that order. The private receipt
SHA-256 was `4d0d98fbeff768be950561790861f563662062f1cb5db50b19f66f0ad290ca8e`.
The submitted manifest digest was
`a40193a60b27079667e795d147d4637fa54d60c747fb3c144796ba60de2ee78c`.

### What the window measured

After probes and warm-up the lead-in generated 688,253 tokens in
146.002 seconds. The sustained window generated 696,837 tokens and
counted 104,416 replacement prefill tokens. All 16 ranks contributed.
The 136 completed requests returned 320,695 output tokens. Unreturned
tokens rose from 497,637 to 873,779. The difference reconciles the
window exactly. Four consecutive blocks delivered 5,232, 5,615,
5,367 and 5,706 generated tokens/s. The second-half rate exceeded the
first by 2.31%. The preceding lead-in and 412.874-second drain are
outside the sustained timer.

The engine averaged 191.92 running and zero waiting. Peak KV fraction
on the busiest rank was 15.99%. All 549 requests finished, with
2,915,879 output tokens matching the generation counter after drain,
zero errors and zero reported preemptions. The initial greedy check
matched 31 of 32 reference choices.

**The length mix was still changing.** The number of active requests
with a 16,384-token cap rose from 91 to 120 of 192 during measurement.
Their mean was 106.47 slots, or 55.45%. Those responses account for
67.01% of the fixed panel's output tokens. Slot share and output share
have different denominators, and request rates can vary by length.
The lead-in did not demonstrate stable cap residency. This single short
window cannot establish long-run throughput. The driver cycled through
one shuffled panel of 128 requests, so some prompts occurred concurrently.

### Equal client counts and the 50% duty target

The [projection code](https://github.com/marin-community/marin-logbooks/blob/d1319319389bff88bd8a9acbb839e28cb3b274f8/logbooks/140-mochi-levanter/capacity_report.py)
holds 64 learner GPUs and the 19 warm control updates fixed, charges
each 16-GPU replica, and assumes linear scaling. A useful token is a
generated token that contributes to trained loss. Synchronization
pauses generation for the full measured duration. GPU-hour figures
charge all learner and inference devices.

| Replicas × clients | Total clients | Projected output tokens/s | Duty at 100% / 90% / 80% useful | Trained tokens/GPU-hour at 100% |
| --- | ---: | ---: | ---: | ---: |
| 8 × 192 | 1,536 | 43,824 | 39.05% / 35.64% / 32.13% | 708,174 |
| 12 × 128 | 1,536 | 52,023 | 45.19% / 41.33% / 37.35% | 614,608 |
| 12 × 192 | 2,304 | 65,736 | 54.80% / 50.29% / 45.61% | 745,215 |

At 1,536 clients the twelve-engine layout projects 18.71% more
aggregate output than eight engines. At 100% useful output the extra
rack costs 13.21% in trained tokens per GPU-hour. Both layouts miss
50% duty even at 100% useful output. Both need 512 more simultaneous
clients than the current 1,024.

At 2,304 clients, twelve engines would need 89.37% useful output to
reach 50% duty at the original 95.007 seconds of synchronization.
At 90% useful, only 3.117 seconds remain across 19 updates, or
**164 ms per update**. Increasing synchronization time by 25% to
118.759 seconds raises the minimum useful fraction to 94.44% and
reduces the 90% case to **48.15% duty**. This charges the longer pause
both in generation time and in the floor excluding wait. All 36
combinations of three client counts, two fleet sizes, three useful
fractions and two sync durations matched an independent calculation.

The 2,304-client scenario exceeds the current budget by 1,280 clients.
The experiment changed neither admission nor policy-age rules. It
measured one serving engine with forced lengths and no policy updates.
The four-rack target remains unverified. A capacity decision would
need a longer stable mix and actual accounting for useful tokens and
sync pauses. There is no learning or quality result from this probe.

## 2026-12-14 12:46 UTC · Receiver verification and learner duty audit

### Synthetic receiver verification

The [coordinator and compare worker](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-verify-bytes-1214-01)
succeeded on one four-GB200 host with zero retries and a 1,140-second
parent timeout. PyTorch was 2.14.1+cu132 and NCCL was 2.30.7.
The [reproduction](https://github.com/marin-community/marin-logbooks/blob/84159a4be595f10859c76fa2b40ca2b0c758caf4/logbooks/140-mochi-levanter/README.md#replay-receiver-byte-checks-on-one-host)
restores the four scripts used on top of integration `8f189baff8`.
The archive patch was made after submission and matched the staged
scripts byte for byte. Regenerating the shape plan on CPU matched SHA-256
`47da22f4a59a27427989ce5f1eb2942580dd89ca7d7b707c1cc7d7a5f27b273b`.
The baseline and int32 reductions also passed the small CPU fault tests.
The GPU receipt confirmed fault checks over 92,507,013,120 bytes and
3,734 tensors per receiver. All seven recorded medians were recomputed
from the trial vectors in the private JSONL, SHA-256
`797a8ca733642ce8ada426d33343bbe5b493bfa3fc63ed3fdc8d36ac4e62d3cc`.

Each median uses the maximum rank time per rotating trial after warm-up.
Incremental peak allocation is the maximum over ranks and trials.

| Arm | Local median, 6 trials (ms) | Broadcast median, 8 trials (ms) | Peak extra (MiB) |
| --- | ---: | ---: | ---: |
| Transfer only | — | 426.90 | 4.50 |
| Original chunked sum | 487.37 | 1,049.12 | 144.01 |
| Int32 chunked sum | 467.54 | 1,019.34 | 80.00 |
| Fused counter | 121.90 | 612.43 | 4.50 |

Fusing the byte comparison and count reduced median local time by
74.99% and broadcast time by **41.62%**. It won all six local and eight
broadcast pairs. The slowest fused broadcast (620.80 ms) beat the
fastest original broadcast (1,041.90 ms). Int32 chunks alone reduced
the broadcast median by 2.84%. The next useful check is a matched live
publication with byte verification enabled. Transfer and comparison
can overlap. This synthetic replay cannot measure cross-host traffic,
trainer replica checks, actual installed parameters or end-to-end sync.

### Online control audit

The [checker](https://github.com/marin-community/marin-logbooks/blob/42be1744554e0df3622cc56fb5c04cebecd2c13e/logbooks/140-mochi-levanter/audit_duty.py)
and [reproduction](https://github.com/marin-community/marin-logbooks/blob/42be1744554e0df3622cc56fb5c04cebecd2c13e/logbooks/140-mochi-levanter/README.md#audit-an-online-64192-run-against-the-64128-control)
compare a completed 64+192 run with the
[original 64+128 control](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-parity-levanter-3rack-pipelined-20-1213-01).
Only the control was available. All 600 previously selected metric
values matched FineStore. The new 28-field digest for the 20 updates is
`b3353893bfb7bac5b4d2d9b18054d868523b21b3d46286d67f0ab98484a00efb`.
Attempt `a90adef5b8cf` matched its successful child receipt and the
metric writer for every selected field. Its commit and tree fields were
empty. Retain source manifests separately.

Every step had 64 configured learner GPUs, 128 configured rollout GPUs
and 128 vLLM DP reports, matching eight EP16 replicas. These counts
cannot establish physical rack placement. All 20 steps applied one
update to 256 sequences with complete route replay and zero dropped
assignments. The largest reported age was three. The checker rejected
37 local corruptions including partial steps, mixed metric writers,
wrong GPU counts, missing replay, bad timers and skipped updates.
A synthetic change to 256 total GPUs at identical work and time left
duty unchanged and reduced trained tokens per GPU-hour by 25%, as expected.

| Metric over control updates 2–20 | Measured value |
| --- | ---: |
| Nonpadding inputs / update seconds | 29,441,724 / 268.555 = 109,630 per second |
| Trained tokens / in-step seconds excluding evaluation | 25,971,596 / 2,139.789 = 12,137 per second |
| Trained tokens per GPU-hour on 192 GPUs | 227,577 |
| Update duty / training duty | 12.55% / 14.34% |
| Buffer wait / training / full sync / other in-step work | 1,685.201 / 306.864 / 95.007 / 52.717 seconds |
| Update / compile / other training | 268.555 / 27.857 / 10.452 seconds |
| Install / verify / other sync | 32.958 / 50.171 / 11.879 seconds |

In-step evaluation added 1,467.777 seconds, reducing update duty to
7.44% and trained tokens per GPU-hour to 134,985. The 18 estimated
internal gaps added 19.157 seconds. With gaps, update duty was 12.44%
excluding evaluation or 7.40% including it. This window excludes
startup, update one and teardown.

The online learner rate depends on the length mix. The 145,000 input
tokens/s target uses a separate full-context replay. Report relative
speed changes without assuming a slowdown tolerance. Check held-out
quality independently. No observed four-rack duty result is available.

## 2026-12-14 12:53 UTC · Speculative round sensitivity

The [calculator](https://github.com/marin-community/marin-logbooks/blob/fe736297d03f336eeaf48c41357e929f905124e2/logbooks/140-mochi-levanter/speculator_budget.py)
and [reproduction](https://github.com/marin-community/marin-logbooks/blob/fe736297d03f336eeaf48c41357e929f905124e2/logbooks/140-mochi-levanter/README.md#estimate-speculative-decoding-budgets)
combine four fixed-work receipts and the three plain TP1 capacity
windows. All 27 combinations of cost, concurrency and useful fraction
matched the original calculation, as did the width-four and width-eight
comparisons. The 192-client receipt was the one audited at 12:28 UTC,
SHA-256 `4d0d98fbeff768be950561790861f563662062f1cb5db50b19f66f0ad290ca8e`.

DS2 recorded 374,567 request-rounds, 216,532 first acceptances and
93,489 second acceptances. Conditional rates were 57.81% and 43.18%.
The resulting mean was 1.82768 tokens per request-round using one
target token plus accepted drafts. The actual output exceeded that
accounting by 57 tokens across 128 requests. The fixed-panel proxy
for cost per DS2 request-round was 1.34582 plain token times, from
1,755.82 plain tokens/s divided by 1,304.65 DS2 request-rounds/s.
A batched decode iteration can serve many request-rounds.

Keep 19 control updates, 95.007 seconds of synchronization, twelve
replicas, 50% update duty and 90% useful output fixed. Each replica
would need 5,439 generated tokens/s or 2,976 DS2 request-rounds/s
at the observed yield.

| Clients per replica | Plain tokens/s | Required ratio to plain | Maximum cost at observed yield | Required yield at proxy cost | Equal lift to both conditional rates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 85 | 3,218 | 1.6903 | 1.0813 | 2.2748 | +20.21 pp |
| 128 | 4,335 | 1.2547 | 1.4567 | 1.6886 | 0 pp |
| 192 | 5,478 | 0.9929 | 1.8407 | 1.3363 | 0 pp |

At 85 clients the required lift ranges from 9.53 points at relative
cost 1.20 to 30.57 points at 1.50. At 128 clients the higher cost
would require a 2.67-point lift. Even at the proxy cost, reducing the
useful fraction to 80% requires 3.52 points at 128 clients. In the
fixed-work comparison, widths four and eight yielded 1.9894 and 1.9706.
To tie the DS2 output rate at their respective observed round rates,
they would need 2.2077 and 3.1533.

**The proxy cost is hypothetical under steady load.** Fixed panels
include prefill, length imbalance and drain. Plain capacity uses a
different capture grid and excludes lead-in and drain. The 192-client
length mix was changing. No continuous DS2 measurement enters this
calculation. Twelve engines with 85 clients each fit near the current 1,024
slots, while 128 and 192 per engine require 1,536 and 2,304 slots.
A zero modeled lift establishes neither sufficient online capacity nor
quality.

### Separate live publication protocol

The [publication overlay and regional recipe](https://github.com/marin-community/marin-logbooks/blob/fe736297d03f336eeaf48c41357e929f905124e2/logbooks/140-mochi-levanter/README.md#compare-verified-publication-on-live-weights)
archive the source submitted for
[the 16+16 diagnostic](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-verify-live-1214-01)
with version `2026.12.14.1` on integration `8f189baff8`.
[The patch](https://github.com/marin-community/marin-logbooks/blob/fe736297d03f336eeaf48c41357e929f905124e2/logbooks/140-mochi-levanter/verify-live-01.patch)
has SHA-256 `a15aa930a3cd406990abda61d36ae5a901d6a44ec84189e6ee7400eb5dbeee8c`.
It was archived after submission. All seven patched files matched
the submitted files byte for byte and the CPU plan matched the intended
layout. This entry preserves the protocol only.

## 2026-12-14 13:04 UTC · Live publication comparison

**Keep the stock verifier.** Triton won three of six paired verification
measurements and four of six pauses. Its median full pause was 35 ms
shorter than stock. This single 16+16 allocation did not show a consistent
benefit that would justify a change to the published training code.

The [coordinator](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-verify-live-1214-01)
and [GPU child](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-verify-live-1214-01%2Frl-mochi-levanter-publication-2026.12.14.1-a7ca0092b072)
both succeeded, including teardown. The
[protocol](https://github.com/marin-community/marin-logbooks/blob/fe736297d03f336eeaf48c41357e929f905124e2/logbooks/140-mochi-levanter/README.md#compare-verified-publication-on-live-weights)
used 16 Levanter senders and 16 vLLM receivers on disjoint GB200s with
a 262,144-token context. Startup took 542.05 seconds. The independent
export preflight took 6.62 seconds. Preflight and each of the 24
post-install verifications covered 92,507,013,120 wire bytes on each
of 16 receivers, or 1,480,112,209,920 total per pass. No receiver byte
mismatches were reported. The Levanter trainer has no interchangeable
data-parallel roots in this configuration, so no trainer replica byte
comparison occurred.

All 24 versions passed the post-resume probes on every receiver.
The first greedy token alternated as expected after swapping two output
rows. The sampled responses each had four tokens and four finite log
probabilities. These checks establish limited behavioral coverage.
They do not establish log-probability parity or training quality.

After excluding the first six versions, six consecutive blocks covered
all six arm orders. Each cell is the median in seconds over six warm
installs per arm. Receiver replay is nested in verification. Pause
includes installation, verification and pause/resume overhead.
The probes and output-row swap are outside the timer.

| Byte counter | Install | Receiver replay | Verification | Full pause | Verification wins vs stock | Pause wins vs stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock chunked sum | 2.398 | 2.436 | 2.449 | 5.037 | — | — |
| Fused Triton | 2.423 | 2.409 | 2.424 | 5.002 | 3/6 | 4/6 |
| PyTorch count_nonzero | 2.449 | 2.485 | 2.499 | 5.160 | 2/6 | 3/6 |

Relative to stock, Triton's marginal medians were 1.03% lower for
verification and 0.70% lower for the full pause. The corresponding
median within-block differences were 18.6 and 114.7 ms in Triton's
favor. The 41.62% broadcast improvement from the synthetic one-host
probe did not carry over at that scale. This experiment cannot isolate
the cause or predict performance under concurrent rollout traffic.

The [checker](https://github.com/marin-community/marin-logbooks/blob/14efd15f82336f52c7ede30c56033584e7e00a5b/logbooks/140-mochi-levanter/audit_install.py)
and [usage guide](https://github.com/marin-community/marin-logbooks/blob/14efd15f82336f52c7ede30c56033584e7e00a5b/logbooks/140-mochi-levanter/README.md#audit-completed-publication-receipts)
pin the private receipt for attempt `a7ca0092b072` to SHA-256
`22b7cd2e043f0d871aa435dbc5280e306ecb9db5d0b4baa5a8b23ddd068be079`.
The archived checker reproduced the original timing output exactly.
It rejected 14 corrupted inputs and a wrong file hash. The successful
job statuses confirm shutdown separately from the receipt, which is
written before teardown.

## 2026-12-14 13:14 UTC · HTTP route and score protocol

The [regional 16-GB200 submission](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-routes-capacity-1214-05)
used suffix `05` at 13:10:35 UTC. Relative to plain run 04, it enabled
expert routing returns, processed sampled scores and token IDs through
the HTTP API, and moved JSON parsing and response checks to threads.
It retained TP1 DP16 EP16, the fine graph grid, 192 clients, fixed
work order, 1,660-second parent timeout and zero retries. Each completed
request must pass validation before its client issues a replacement.
Counter checks include the drain, even though drain time is outside
the measured window.

The [portable reproduction](https://github.com/marin-community/marin-logbooks/blob/ac2fb79270a260cad190d3c85c020cb85e0b9cbf/logbooks/140-mochi-levanter/README.md#measure-http-capacity-with-full-routes-and-sampled-scores)
and [overlay](https://github.com/marin-community/marin-logbooks/blob/ac2fb79270a260cad190d3c85c020cb85e0b9cbf/logbooks/140-mochi-levanter/capacity-routes.patch)
were archived after submission. The run used Marin `7f4a552647` and
vLLM `36cef9c0caf3`. The 11 files in the staged manifest matched its
entries. The manifest SHA-256 was
`7b1161451900925344a21f789764bffb4a99a55347b52ed1d8d55a2557adad5f`.
The portable version uses explicit private arguments. Its vLLM options,
request and validation logic matched the submitted version.

On CPU the wide baseline passed eight loopbacks before applying the
route overlay. The submitted and archived route tests passed the counter
checks and targeted HTTP loopback up to 16,384 output tokens and rejected
11 malformed payloads. This is a protocol record only. The test covers
response structure, excluding numerical equivalence, Ray transport,
training and eligibility for online use.

## 2026-12-14 13:22 UTC · Generation accounting and evaluation drain

**Including rollout drain changes the observed warm duty materially.**
The [control](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-parity-levanter-3rack-pipelined-20-1213-01)
and [top-8 score centering](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-parity-levanter-3rack-sc8-20-1213-01)
runs each used 64 learner and 128 inference GB200s. The
[counter analysis](https://github.com/marin-community/marin-logbooks/blob/d644eb7c2dfa6dd6a949b7e15f2e00b37a558177/logbooks/140-mochi-levanter/generation_balance.py)
and [reproduction](https://github.com/marin-community/marin-logbooks/blob/d644eb7c2dfa6dd6a949b7e15f2e00b37a558177/logbooks/140-mochi-levanter/README.md#reconcile-generation-and-evaluation-drain)
read the same attempts as the [earlier timing comparison](https://github.com/marin-community/marin-logbooks/blob/d644eb7c2dfa6dd6a949b7e15f2e00b37a558177/logbooks/140-mochi-levanter/notebook.md#2026-12-14-0904-utc--score-centering-after-20-updates).
Fresh FineStore and regional Finelog reads matched the saved extracts
on both arms. Twelve altered inputs per arm were rejected, including
resets, missing steps and inconsistent execution IDs.

### Warm learner time over updates 2–20

Use summed `policy/update_seconds` over each wall denominator. The first
row retains our historical convention of removing all in-step evaluation.
The second restores only `timing/eval_drain` at 10 and 20. The final row
uses full `timing/step`, which already includes the drain. Startup,
initial evaluation, update one, inter-step gaps and teardown remain out.
Rates use 25,971,596 and 26,232,949 warm trained tokens, respectively.

| Included time | Control seconds | Duty | Trained tokens/s | Top-8 seconds | Duty | Trained tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exclude evaluation | 2,139.79 | 12.55% | 12,137 | 2,254.24 | 11.90% | 11,637 |
| Restore drain only | 2,892.81 | 9.28% | 8,978 | 3,079.09 | 8.71% | 8,520 |
| All in-step time | 3,607.57 | 7.44% | 7,199 | 3,793.80 | 7.07% | 6,915 |

Update time totaled 268.555 and 268.197 seconds. The two drains took
375.41 and 377.61 seconds for control, 419.14 and 405.72 for top-8,
or 51.30% and 53.58% of recorded evaluation time. These are accounting
choices on the same executions. They do not measure the counterfactual
cost of changing evaluation frequency.

### Full-attempt output including update one

Finelog `telemetry_v1.marinskyrl` on `cw-us-east-08a` had one execution
and 128 distinct vLLM reporter IDs per attempt for each of three
cumulative counters. There were no observed resets. For each series,
add its first observed value to subsequent increments. Summing the
snapshots themselves would count tokens many times. The last observed
value can miss later emissions.

| Count | Control | Top-8 |
| --- | ---: | ---: |
| Initial generation count | 110 | 4,169 |
| Subsequent increase | 32,722,161 | 32,840,630 |
| Observed generation | 32,722,271 | 32,844,799 |
| Evaluation response tokens at 0, 10, 20 | 749,500 | 735,858 |
| Observed generation less evaluation | 31,972,771 | 32,108,941 |
| Trained loss tokens at 1–20 | 27,890,137 | 28,084,321 |
| Unmatched difference | 4,082,634 | 4,024,620 |
| Trained share after evaluation subtraction | 87.23% | 87.47% |

All 20 updates per run had 256 one-turn tasks with matching rollout
and trained counts. Each evaluation had 100 known stops and no unknown
stops. Completed-request counters separately reported 32,689,645 and
32,795,832 tokens over 6,202 and 6,201 completions. Those totals differ
from emission counters. We cannot assign the unmatched balance to
specific requests, retries, policy ages or other causes.

### After the final training sync

Use the finish of the step-20 `weight_sync` phase in the same execution,
after the training phase. Start 15 seconds later and stop 15 seconds
before that finish time plus the measured final drain duration. This
is a conservative interior interval based on the sync timestamp,
not a directly timestamped drain boundary. Sum each reporter's last
minus first generation snapshot *inside* this interval. Do not credit
its first value again.

| Arm | Sync finish (Unix ms) | Interval [start, end) in Unix ms | Increasing reporters | Additional observed tokens |
| --- | ---: | --- | ---: | ---: |
| Control | 1797230248426 | [1797230263426, 1797230611040) | 104 / 128 | 1,911,729 |
| Top-8 | 1797237695638 | [1797237710638, 1797238086354) | 103 / 128 | 1,812,290 |

Samples arrive at different times across reporters and may lag production.
Output actually generated after update 20 cannot train another update
in these attempts. The observed changes are already inside the attempt
totals. They are neither an additional charge nor an exact waste estimate.

The [frozen full-batch policy](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L525-L529)
permits leases from the current step through three steps ahead, including
batch IDs 20–23 at step 20, subject to available capacity. The
[trainer stops publishing after 20](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1378-L1380).
Its [evaluation session](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1676-L1686)
[pauses dispatch and waits for submitted groups](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L301-L305)
before evaluating. This is a possible explanation for outstanding work.
The aggregates cannot establish which batches were leased or the effect
of a scheduling change. These three files matched both
[measured source manifests](https://github.com/marin-community/marin-logbooks/blob/d644eb7c2dfa6dd6a949b7e15f2e00b37a558177/logbooks/140-mochi-levanter/notebook.md#source-identities)
byte for byte. The 20-update balances do not predict a longer run.

## 2026-12-14 13:33 UTC · HTTP capture results

The [coordinator](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-routes-capacity-1214-05)
and [GPU worker](https://iris-cw-us-east-08a.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-routes-capacity-1214-05%2Fcapacity-tp1-05)
both succeeded. On one 16-GB200 engine at 192 clients, the
[HTTP capture protocol](https://github.com/marin-community/marin-logbooks/blob/ac2fb79270a260cad190d3c85c020cb85e0b9cbf/logbooks/140-mochi-levanter/README.md#measure-http-capacity-with-full-routes-and-sampled-scores)
sustained **5,602.955 generated tokens/s**. The
[plain run](https://github.com/marin-community/marin-logbooks/blob/01492563cc511a407cbfd32413497c0df15748d0/logbooks/140-mochi-levanter/notebook.md#2026-12-14-1228-utc--192-client-serving-sensitivity)
measured 5,478.027. The 2.28% difference describes one short window per
configuration. It cannot establish whether capturing routes and scores
changes serving speed.

| Metric | Plain 04 | Capture 05 |
| --- | ---: | ---: |
| Measured seconds | 127.206 | 123.156 |
| Measured generated tokens | 696,837 | 690,039 |
| Mean active requests | 191.92 | 191.74 |
| Mean active slots at 16,384 tokens | 55.45% | 55.42% |
| Peak KV fraction | 15.99% | 16.12% |
| Requests through drain | 549 | 547 |
| Generated tokens through drain | 2,915,879 | 2,907,552 |
| Errors / preemptions | 0 / 0 | 0 / 0 |

Run 05's four successive blocks produced 5,403, 5,712, 5,676 and
5,633 tokens/s. The 134 completed requests in the window accounted for
318,361 tokens. Unreturned output rose from 495,072 to 866,750 tokens,
reconciling the 690,039-token counter delta. Replacement prefills
consumed 104,189 tokens. The 137.80-second lead-in and 419.18-second
final drain were outside the window. Both arms used the same cyclic
tape. In both, active cap-length requests rose from 91 to 120 of 192.
The service mix was still changing.

By the end of the drain the client had verified all 547 responses and
2,907,552 sampled action scores with corresponding route rows. Its
checks cover score and token alignment, finite values, shape, range
and uniqueness of expert IDs at prediction positions. It did not
recompute log probabilities or compare expert choices against a
reference router. The probe omitted Ray transport, training, policy
updates and rollout scheduling.

### Sensitivity at twelve replicas

With 64 learner and 192 inference GPUs, twelve replicas at this load
require **2,304 concurrent clients** versus 1,024 today. Assuming
linear scaling, the original 19 warm control updates, generation
paused during sync, and 90% of emitted tokens contributing to loss,
the model projects 51.23% learner duty. A 25% longer sync shifts the
projection to 49.01%. The useful fractions required to reach 50%
would be 87.37% and 92.33%, respectively. This convention excludes
the entire evaluation interval, including the rollout drain.

The [historical 87.23% control ratio](https://github.com/marin-community/marin-logbooks/blob/c953c556460b9773238bcb4a15641f5bb2ea5106/logbooks/140-mochi-levanter/notebook.md#2026-12-14-1322-utc--generation-accounting-and-evaluation-drain)
includes startup and end effects over a finite 20-update attempt.
It compares trained tokens with observed generation after subtracting
evaluation responses. It cannot supply a stationary useful fraction
for this projection. Four-rack duty and learning remain unmeasured.

### Receipt checks

The [checker](https://github.com/marin-community/marin-logbooks/blob/01492563cc511a407cbfd32413497c0df15748d0/logbooks/140-mochi-levanter/check_routes.py)
and [offline procedure](https://github.com/marin-community/marin-logbooks/blob/01492563cc511a407cbfd32413497c0df15748d0/logbooks/140-mochi-levanter/README.md#check-the-http-route-receipts)
pin both private receipts. Run 05 SHA-256 was
`e0ca993b43dc280787052c26ecda635660bb8e381676d082c30b6cf88c376246`.
The original checker and the archived reader agreed on both rates.
Independent calculations reproduced all six duty projections. The
reader rejected eight corruptions and a mismatched digest.

## 2026-12-14 13:46 UTC · Time available for rollout waits and drains

The [comparison reader](https://github.com/marin-community/marin-logbooks/blob/72eba5b299affebea8372cb6dcc837f499f4ce78/logbooks/140-mochi-levanter/audit_duty.py)
now measures the time spent finishing training rollouts before evaluation
at steps 10 and 20. This matters for the 50% learner duty goal. Even with
zero buffer wait, the control would spend just **22.24%** of warm wall
time updating if both drains and all other measured costs stayed fixed.

### Historical 64+128 attempts

The [audit](https://github.com/marin-community/marin-logbooks/blob/72eba5b299affebea8372cb6dcc837f499f4ce78/logbooks/140-mochi-levanter/README.md#audit-an-online-64192-run-against-the-64128-control)
used the archive CPU environment, the original FineStore attempts
and the Finelog wait starts for both [20-step runs](https://github.com/marin-community/marin-logbooks/blob/c953c556460b9773238bcb4a15641f5bb2ea5106/logbooks/140-mochi-levanter/notebook.md#2026-12-14-1322-utc--generation-accounting-and-evaluation-drain).
Both arms used `analyze` with 128 inference GPUs.
All previously extracted values matched the stored rows.
Both drain timers came
from the expected attempt. Recomputing each denominator from the
individual steps reproduced the rates below.

| Warm steps 2–20 | Control | Top-8 |
| --- | ---: | ---: |
| Update seconds | 268.55 | 268.20 |
| Duty excluding evaluation | 12.55% | 11.90% |
| Duty restoring rollout drain | 9.28% | 8.71% |
| Duty restoring drain and estimated inter-step gaps | 9.22% | 8.66% |
| Trained tokens per GPU-hour restoring drain, excluding gaps | 168,337 | 159,744 |
| Observed buffer wait in seconds | 1,685.20 | 1,811.89 |
| Observed rollout drain in seconds | 753.02 | 824.85 |
| Maximum combined wait and drain seconds for 50% at fixed other costs | 82.52 | 94.04 |

For that last row, subtract wall time excluding evaluation and buffer
wait from twice the update time. In the control, the remaining
82.52 seconds allow an average of 41.26 seconds per drain if there
is no buffer wait. This calculation holds sync, compilation, training
and other costs fixed. It excludes inter-step gaps. Removing waits
would also change which trajectories are in flight at evaluation.
A scheduler speedup requires an online run.

### What to measure on four racks

The [12-engine projection](https://github.com/marin-community/marin-logbooks/blob/3dc706e9e148bdc88faa38b170c7e2d579118186/logbooks/140-mochi-levanter/check_routes.py)
at 90% useful output leaves only 0.679 seconds per update, or 12.90
seconds over the 19 updates, for additional uncovered time. This is
the margin after paying for generation and sync. The 82.52 seconds
above include buffer wait. Do not add the two allowances. Count time
spent generating useful tokens only once. Compare both duty windows
and learner input rate on the real run before attributing a gain to
continuous dispatch. The projection assumes a full request window and
linear scaling. Neither has been demonstrated in online training.

### Reader validation

The control SHA-256 now includes both drain timers and is
`ab9cc11eb78cc8962b644bce23acccbace398289a5c320cef532774daeffa3ad`.
Changing either timer in isolation changed the digest. The reader
rejected 52 malformed inputs including foreign, missing, misplaced
and oversized drains. A synthetic change from 192 to 256 total GPUs
at fixed timing reduced trained tokens per GPU-hour by 25% under
both conventions and left learner duty unchanged.

## 2026-12-14 13:57 UTC · Which rollout groups could still train?

**Work leased in the last three steps explains most of the observed
gap between generated and trained tokens on these finite runs.**
The latest lease used for training was step 17 in both attempts.
The 95 recorded groups per run leased after that point returned
4.06M and 3.88M response tokens. None could contribute to an update
in these runs. This changes the interpretation of the earlier
[87% trained share](https://github.com/marin-community/marin-logbooks/blob/c953c556460b9773238bcb4a15641f5bb2ea5106/logbooks/140-mochi-levanter/notebook.md#2026-12-14-1322-utc--generation-accounting-and-evaluation-drain).
It says little about sustained waste away from the end of a run.

### Why the lease matters

Each [training call](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L483-L490)
records its lease step. SkyRL [computes group age](https://github.com/marin-community/marin-logbooks/blob/7ff14c68266c911ce0313e35825d8a807ded965c/vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1827-L1831)
as the update number minus the lease step. Subtract the minimum
group age in each update from that update number and take the maximum
over updates 1–20. Both runs used groups three steps old on all of
updates 18–20. A group may span weight syncs, so individual tokens
can have newer policy stamps than the group lease.

| Recorded work over the entire attempt | Control | Top-8 |
| --- | ---: | ---: |
| Successful group calls | 730 | 731 |
| Consumed group events out of 640 | 608 | 640 |
| Generation less evaluation and trained tokens | 4,082,634 | 4,024,620 |
| Whole response tokens in calls leased at 18–20 | 4,061,629 | 3,882,238 |
| Late call tokens divided by the gap | 99.49% | 96.46% |
| Two fully masked groups per run | 12,224 | 18,833 |
| Residual after subtracting both categories | 8,781 | 123,549 |

The two token counts come from different instruments. The percentage numerator
sums complete responses on successful training calls. The gap uses
the last observed vLLM counters and the recorded evaluation and loss
counts. Missing calls and delayed counter snapshots limit reconciliation.
Finelog lacks the 32 consumed dispositions for control step 18.
FineStore still records the lease-age extrema and 1,010,140 trained
tokens for that step. The observed late calls are a lower bound.
The residual cannot identify another category of waste.

### Intermediate and final drains

| Calls active when sync finished | Control step 10 | Top-8 step 10 | Control step 20 | Top-8 step 20 |
| --- | ---: | ---: | ---: | ---: |
| Calls | 24 | 31 | 51 | 42 |
| Whole response tokens | 2,031,681 | 2,051,709 | 2,555,191 | 2,447,295 |
| Seconds from sync end to last call return | 376.11 | 419.80 | 378.31 | 406.43 |
| Recorded drain seconds | 375.41 | 419.14 | 377.61 | 405.72 |

At step 10 each observed pair of lease step and response length fits
in the groups trained at steps 11–13, including multiplicities.
There is no shared call ID to prove individual matches. At step 20
every observed pending call had a lease newer than 17. The recorded
drain starts shortly after sync. Some tokens in a pending call were
already generated before sync. Do not add these token counts to the
late calls above or infer the time saved by removing them.

For a fixed 20-update full-batch run, the first question for the
scheduler owner is whether to stop issuing work for batches beyond 20.
Check rejection replacements and checkpoint continuation before doing
so. Stopping all work before step 10 risks moving the wait to later
updates. Neither change was made or timed here.

### Reproduction

The [reader](https://github.com/marin-community/marin-logbooks/blob/9da4e63d2674a776e61c0a5fb77e40554c3ea74d/logbooks/140-mochi-levanter/drain_groups.py)
ran in the archived CPU environment with the [two commands](https://github.com/marin-community/marin-logbooks/blob/9da4e63d2674a776e61c0a5fb77e40554c3ea74d/logbooks/140-mochi-levanter/README.md#identify-completed-groups-that-could-never-train).
FineStore and regional `cw-us-east-08a` Finelog reads matched the
private extracts. The queries used `telemetry_v1.marinskyrl` and
the [original time bounds](https://github.com/marin-community/marin-logbooks/blob/9da4e63d2674a776e61c0a5fb77e40554c3ea74d/logbooks/140-mochi-levanter/generation_balance.py#L16-L20).
All seven source files governing leases, age, training and event
accounting matched both measured source manifests. The offline reader
rejected 13 altered inputs per arm, including duplicate calls, mixed
executions, invalid sizes, changed ages and incomplete intermediate batches.

## December 14 · Frozen validation restart and precision comparison

Validation 02 stopped during startup on one of four hosts before its
vLLM pin confirmation. Three hosts had verified the runtime. The
original filter hid the failed host's cause. No samples were taken.
For attempt 03, run the source checks with the isolated serving Python,
report preflight diagnostics and filter both vLLM output streams.
Keep the panel, seeds, score thresholds and routing checks unchanged.

The [prior FP8 comparison](https://github.com/marin-community/vllm/pull/136)
used 64 sessions with a different workload. Test whether its mixed
expert recipe helps with 192 continuously replaced requests, action
scores and routes. The regional CPU preflight found the pinned wheel.
The [matched comparison](README.md#compare-bf16-and-block-fp8-for-generation)
uses a fresh BF16 control on the same build. Treat throughput as
exploratory until we can verify log probabilities under load, publish
updated weights with fresh scales and compare learning.

## December 14 · What occupied the unclassified decode kernels?

The TP1 02 profiler attributed 10.79 ms of median step wall time to
unclassified kernels. Regrouping [the retained names](kernel_names.py)
on 16 ranks yielded the following arithmetic means in milliseconds per
step. Each rank contributes six interior forwards. These sums can
overlap. They cannot be subtracted from the earlier median wall time.

| Profile | All retained unclassified | nvjet | Activation and multiply | Flip and index | Copy | Short convolution |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TP1 02 | 10.215 | 6.585 | 0.771 | 0.915 | 0.739 | 0.386 |
| TP1 03 | 10.469 | 6.964 | 0.577 | 0.909 | 0.805 | 0.379 |
| TP2 02 | 7.789 | 4.293 | 0.638 | 0.898 | 0.717 | 0.401 |

The [SM100 nvjet name](https://mlc.ai/modern-gpu-programming-for-mlsys/appendix/benchmarking_gpu_kernels.html)
suggests matrix multiplication. The saved names alone cannot identify
the caller. Keep these separate from known fused expert kernels. The
remaining retained entries include selection, sorting and RMSNorm.

The [capacity sweep](README.md#compare-capacity-after-the-initial-requests-finish)
compares early throughput with a second window after turnover of every
initial request. This checks for bias from changing lengths before
scaling the client count. The [cohort test](README.md#screen-same-prompt-placement-with-archived-expert-routes)
is a separate offline estimate of expert reuse and load imbalance.
Neither changes SkyRL dispatch.

## December 14 · Prompt grouping shifts work toward the busiest rank

The [regional CPU screen](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-expert-cohorts-1214-01)
finished with all 20 aggregate rows. It ran the [paired script](https://github.com/marin-community/marin-logbooks/blob/a0c8bba1aa0524bf306adae66f665d511ece71cd/logbooks/140-mochi-levanter/expert_cohorts.py)
using [the pinned .401 input](https://github.com/marin-community/marin-logbooks/blob/a0c8bba1aa0524bf306adae66f665d511ece71cd/logbooks/140-mochi-levanter/README.md#screen-same-prompt-placement-with-archived-expert-routes)
with `--capture "$CAPTURE"`. The CPU-only job used four cores, 16 GB
memory and a 600-second cap on 08a. All three placements used the
same 16 recorded responses at the same depths across two replicas.

| EP16 placement, width one | Distinct GiB, both engines | Mean engine maximum GiB | Maximum GiB across ranks | Layer assignment peak / mean |
| --- | ---: | ---: | ---: | ---: |
| Same prompt per engine | 147.95 | 5.73 | 9.03 | 4.08 |
| Random eight per engine | 182.24 | 6.96 | 7.55 | 3.04 |
| Four from each prompt | 182.99 | 6.98 | 7.17 | 2.94 |

The table weights each depth stratum by eligible start count. Relative
to random assignment, grouping saved 18.82% of distinct expert bytes,
while raising the busiest rank's footprint 19.59% and mean per-layer
assignment skew 34.02%. Beyond depth 4,096 the busiest rank still
rose 19.92%. At width three the pooled changes were −22.39%, +14.34%
and +29.40%, respectively. Width three represents recorded continuations
and omits rejected proposals.

Hold off on changing dispatch. The engines can progress independently,
so neither a total across both nor the largest rank alone determines
throughput. The two prompts cannot establish performance at hundreds
of concurrent requests. Reordering the same requests within one
expert group leaves its set of touched experts unchanged.

## December 14 · Mixed FP8 failed twice during graph profiling

[09](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-precision-tp1fp8-1214-09)
and [15](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-precision-tp1fp8-1214-15)
ran the [matched recipe](https://github.com/marin-community/marin-logbooks/blob/6b4d32314cb96c140e8c499c3c0307e8f7fe09fd/logbooks/140-mochi-levanter/README.md#compare-bf16-and-block-fp8-for-generation)
on separate 16-GB200 allocations. Each host verified the wheel
`e9dfdd2b9482`. All 16 ranks checked the 48 expert layers including
12 packed layers. Routed matrices occupied 53.15625 GiB per rank
versus 60.75 GiB for BF16, excluding scales. Both jobs hit CUDA
error 226 during the warmup forward in `profile_cudagraph_memory`.
Multiple ranks reported invalid NVLink peer access or hardware error.
The reporting operation cannot establish which kernel caused the
fault. Neither attempt reached timed requests.

The [BF16 control](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-precision-tp1-1214-10)
passed GPU execution on the same wheel. Its 192-client receipt
`26c7303bc955da3f9f7d54eab369f6cf32067b7e76900e83b923bf07027e441a`
records 695,894 output tokens over 125.607 seconds (5,540/s) across
four blocks (5,292, 5,680, 5,440 and 5,774/s). It checked 2,932,263
actions over 550 requests with zero preemptions, 16.70% peak KV and
4,230/s including the 428.68-second drain. The number of cap-length
requests rose from 91 to 121. The reference screen passed with 31/32
greedy matches, one near-tie and mean absolute logprob change 0.0028.

Try the [published piecewise configuration](README.md#repeat-the-precision-comparison-with-piecewise-cuda-graphs)
once per arm. Use the mixed arm first. Compare only matching graph
configurations. The earlier control cannot measure the gain from FP8
under piecewise graphs.

## December 14 · Route and score validation stopped at the first teacher pass

[Validation 03](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-validation-1214-03)
completed both generations on the archived [03 source](https://github.com/marin-community/marin-logbooks/blob/6b4d32314cb96c140e8c499c3c0307e8f7fe09fd/logbooks/140-mochi-levanter/validation/decode_worker.py)
with private inputs staged at submission. DS4 emitted 15,120 tokens
and the plain control emitted 15,136. The scheduler receipts reconciled
all 128 DS4 draws. Of 8,338 rounds with four proposals, 4,121 accepted
the first, 1,860 the second, 593 the third and 187 the fourth. These
are cumulative counts over all rounds on the short validation panel.

The plain HTTP server disconnected two seconds into replay at
17:01:35 UTC. The worker wrote no aggregate score, routing or
calibration report. The disconnect does not identify the failing
component. In attempt 04 retain the panel, seeds, sampler, routing
and numerical gates. Isolate the teacher connection, verify the two
extreme lengths first and cap teacher concurrency at four. Preserve
the sampling aggregates immediately after generation. Test the
disconnect and exact ordering over loopback before using the GPUs.

## December 14 · Piecewise graph profiling also hit CUDA 226

[Attempt 16](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-precision-pw-tp1fp8-1214-16)
used the [published graph settings](https://github.com/marin-community/marin-logbooks/blob/cfbb909047a14db5ae44b334857e68ded120a5bb/logbooks/140-mochi-levanter/README.md#repeat-the-precision-comparison-with-piecewise-cuda-graphs)
after all 16 ranks verified precision. It failed in
`profile_cudagraph_memory` again. A cuBLASLt warning reported
M=6144, N=168 and K=3072. CUDA error 226 followed. Changing graph
mode and capture sizes did not resolve the failure. Skip control
17. No mixed FP8 throughput or score comparison is available.

### Dec 14 • Is the BF16 MoE backend limiting decode?

Compare a single explicit FlashInfer CUTLASS arm at 192 clients with Triton
05 on the same panel. Use the same graph sizes, TP1 EP16 layout, vLLM pin,
scores and routes. Check backend selection in the server log. Record the
first failure if the backend cannot run at DP16. Measure generated tokens
per second with replacement and separately over all requests including
drain. Inspect occupancy and coverage before attributing a difference to
the backend. This experiment leaves the learner and publication unchanged.

### Dec 14 • Turnover, backend startup and rollout checks

[Run 11](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-knee-192-knee-1214-11)
completed at 192 clients. Early throughput was 5,589 generated tokens/s.
After the initial cohort finished, 690,477 tokens in 130.144 seconds gave
5,305 tokens/s with 191.45 running requests on average, no queue, 21.60%
peak KV use and no preemptions. The share of active requests with the
longest cap rose from 55.5% to 61.2%. The complete run took 1,113.76
seconds including 416.38 seconds of drain, or 4,611 tokens/s across 959
verified requests and 5,135,365 actions. Receipt SHA-256
`251026f973bfcf88b6b1fb55c2bbc2ad3fa403221f631ba7f5295d60e2b7063f`.

[Run 12](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-knee-256-1214-12)
failed binding port 29500 before serving. Isolate rendezvous ports for
the next 256-client trial and the matched two-engine EP8 run. The fixed
EP16 reference took 680.134 seconds for 2,907,552 generated tokens and
426,436 prefill tokens including drain. Compare against this complete
interval even if the two replicas finish at different times.

[Run 18](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-cutlass-1214-18)
verified the four pins and explicitly selected FlashInfer CUTLASS.
Workers reported compilation complete. The API server hit the 600-second
engine startup timeout before the first measurement. No throughput
comparison is available. Keep the Triton publication path unchanged.

[Validation 04](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-decode-validation-1214-04)
completed both teacher passes. The parent rejected both arms' first-token
mean and p95 log-odds gaps. DS4 measured 0.346 and 0.919, plain 0.388
and 1.004 against limits of 0.25 and 0.85. All-position route overlap was
97.90% and 97.88% respectively. Sampling checks raised no alerts. Keep
the thresholds and hold DS2 pending investigation. This shared discrepancy
does not explain the earlier learning difference. Receipt SHA-256
`d9aeb81305f5bf233e58687cf79fc7f1b856eebdf852573e592ccdd4034954a8`.

The DA7 s2 offline screen compared 64 paired placements per cell with
the same response positions. The first 16 depths covered 128 groups.
Later slices used 55 groups of eight that survived 2,048 positions.
At 2 × 96 EP8, intact groups reduced distinct expert bytes by 7.24%
early and 1.85% later. The busiest rank saved just 0.57% later while
mean per-layer assignment skew rose 1.45%. At 2 × 192 EP16 the later
busiest-rank saving was 0.20%. Deprioritize this approach. Reconstructed
Megatron routes estimate weight traffic only. Cache reuse and serving
speed remain unmeasured.

## December 14 · Matching total traffic across one EP16 and two EP8 engines

Use EP16 at 192 total clients. [Paired run 20](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-ep8-match-1214-20)
used the [paired replay procedure](README.md#replay-equal-work-on-two-ep8-engines)
at `9bc26dfe322f9deb7c60e0dddc29c305c86153ab`. Both coordinator pairs started,
verified warmup counters, progressed and drained. All four hosts used the
same vLLM build. Both configurations used 16 GB200s, BF16 Triton, the same
547 seeded requests, 426,436 prefill tokens and 2,907,552 verified actions
with scores and routes. Neither preempted. Elapsed time includes drain
and counter reconciliation and excludes worker setup and warmup.

| Layout | Clients | Memory fraction | Elapsed seconds | Generated tokens/s |
| --- | --- | --- | --- | --- |
| EP16 control 05 | 192 | 0.90 | 680.134 | 4,275 |
| Two EP8 replicas | 2 × 96 | 0.97 | 758.483 | 3,833 |

EP8 delivered 10.33% fewer tokens/s in this pair. The earlier 59.45%
per-GPU gain held clients per engine constant. Here each GPU served 12
clients initially. The replicas started 8.2 ms apart and ran for 758.475
and 749.552 seconds. Their respective 274 and 273 requests covered each
control ID once. The probes matched 31/32 and 32/32 reference choices,
with mean absolute log-probability errors 0.00892 and 0.00557. Peak
sampled KV fractions at full concurrency were 42.88% and 47.93%.
The common busy interval covered only 639,644 of the required 684,645
tokens. This pair cannot establish a steady-state throughput difference.

The [DA7 screen](cohorts_da7.py) also reports `DA7_PAIRED` for the same
192 shuffled responses either split across replicas or combined into
one engine. Over 64 draws of 16 positions in the later slice, each EP8
replica touched 197 experts per layer on average versus 245 for EP16.
Average distinct routed weights per GPU rose from 38.80 to 62.44 GiB
per step and assignments per active expert fell from 6.26 to 3.89.
The estimate counts each active expert once per replica. It uses other
prompts and reconstructed routes. Measure traffic and timings on the
serving workload before attributing the performance gap to bandwidth.

Private receipt SHA-256 values for 05 and 20 respectively are
`e0ca993b43dc280787052c26ecda635660bb8e381676d082c30b6cf88c376246`
and `05fc093a07785114f74ca18df610b92fd20595d4f6e4d3302b6dc19629d133af`.

[EP16 run 21](https://iris.oa.dev/#/job/%2Fdlwh%2Fmochi-knee-256-1214-21)
used the same source with only the port overlay after the two-window
setup. The leader passed the vLLM version guard but failed the
`grugmoe.py` digest check. No requests started. The actual digest was
not recorded. Keep the guard and isolate the package used by the next run.
