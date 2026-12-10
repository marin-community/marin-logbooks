---
title: "FP8 rollouts and score centering on Mochi"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/118"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/17"
  - "https://github.com/marin-community/marin-logbooks/issues/13"
  - "https://github.com/marin-community/marin/pull/11066"
  - "https://github.com/marin-community/marin/pull/10893"
  - "https://github.com/marin-community/vllm/pull/132"
research_branch: "codex/118-mochi-fp8-score-centering"
marin_base_revision: "903e922c77218d5cef899fad874a51e3877bbb77"
archive_template_revision: "a8f6a82c2984e9359220d611fb86e98c2d4a3348"
status: complete
---

# FP8 rollouts and score centering on Mochi

## Question and decision criteria

- Goal and why it matters: decide whether the Mochi RL loop can sample rollouts from a vLLM engine with FP8-quantized expert weights while the trainer stays in bf16, and whether score centering (SC) is needed or useful for that. FP8 engines are cheaper to serve; the risk is that the sampler and the trainer then disagree on token probabilities, and that the off-policy correction no longer covers the gap.
- Baseline and alternatives:
  - Baseline: the Mochi recipe in `experiments/post_training/mochi_rl.py` with a bf16 sampler, truncated importance sampling (TIS, cap 2), router replay and speculative decoding.
  - A: the same recipe with experts-only online FP8 in the sampler. Expert MoE weights are quantized per tensor; all other weights stay bf16.
  - B: A plus score centering with 128 candidates, ported from [marin#11066](https://github.com/marin-community/marin/pull/11066).
- Evidence needed to choose:
  - A against the baseline: same-seed pairs with held-out evaluation and per-update sampler–trainer mismatch.
  - B against A, with a readout fixed before the run. An effect is a held-out difference of at least 0.03 at the last evaluation, or a whole-run training-reward difference of at least 0.015 with the same sign over the second half. Anything inside both bands is "no difference". A collapse or a failed run counts against B.
- Constraints and unresolved questions:
  - GPU time allowed two seeds at 120 updates for A against the baseline and one seed at 60 updates for B.
  - Experts-only FP8 needs [vllm#132](https://github.com/marin-community/vllm/pull/132) and a port of [marin#10893](https://github.com/marin-community/marin/pull/10893). Both are applied on this branch and are not on Marin `main`.
  - This archive was published after the runs. The source ran from local commits; the commits on this branch are those commits, unchanged. This departs from the archive rule to publish source before running.

Terms used below:

- **KL**: the logged `policy/mismatch/pooled/kl_k1`, an estimate of the KL divergence between sampler and trainer token distributions on the sampled tokens.
- **d**: the trainer's log-probability minus the sampler's for one sampled token.
- **Held-out score**: pass@1 on a fixed panel of 100 tasks from nine public benchmark families, 8 samples per task (`eval-lite-8` preset). Differences are paired per task; SE is the standard error of the paired difference over tasks.
- **Same-seed pair**: two arms with the same training seed see the same tasks in the same order. Sampling is not bitwise reproducible, so single-update differences are noise.

## Baseline

- Date: 2026-12-04 to 2026-12-05.
- Published source revision: `2441433804b81663dc37554bb50e73a692b531fb` on this branch (Marin `903e922c772` plus ten local commits: the #10893 port, experts-only FP8 support with the vllm#132 runtime patch, and presets).
- Configuration, command, and external inputs: presets `train-long-120-s3` and `train-long-120-s4` in `experiments/post_training/mochi_rl.py`, each run once with a bf16 sampler and once with experts-only FP8. 120 updates, held-out evaluation at updates 30, 60, 90 and 120, per-update training-batch dumps for the mismatch analysis. Seeds 20261022 ("seed 3") and 20261023 ("seed 4"). The policy is the Mochi SFT checkpoint the preset names.
- Environment and hardware when relevant: one 60-GPU GB200 layout per arm, 48 trainer GPUs (TP1/PP12/CP4/EP4) and 12 engine GPUs (one DP12/EP12 engine group).
- Result and evidence:

  Held-out score, FP8 arm minus bf16 arm of the same seed ([summary](evidence/heldout/final-summary.txt); one `paired-*.txt` file per cell in [evidence/heldout](evidence/heldout)):

  | Seed | Update 30 | Update 60 | Update 90 | Update 120 |
  | --- | --- | --- | --- | --- |
  | 3 | −0.009 (SE 0.014) | −0.004 (SE 0.012) | +0.007 (SE 0.012) | +0.001 (SE 0.015) |
  | 4 | −0.005 (SE 0.014) | +0.000 (SE 0.014) | +0.006 (SE 0.011) | −0.004 (SE 0.014) |

  Each arm against its untrained base model at update 120: seed 3 FP8 +0.007 (SE 0.017), seed 3 bf16 −0.001 (SE 0.016), seed 4 FP8 +0.016 (SE 0.017), seed 4 bf16 +0.013 (SE 0.017). No arm moved 0.03.

  Training reward and mismatch over all 120 updates ([whole-run means](evidence/mismatch/whole-run-means.txt), [10-update windows](evidence/mismatch/d-windows-all-u120.txt)):

  | Arm | Mean reward | Mean KL | KL, updates 1–10 | KL, updates 111–120 |
  | --- | --- | --- | --- | --- |
  | Seed 3 bf16 | 0.6212 | 0.000612 | 0.00058 | 0.00067 |
  | Seed 3 FP8 | 0.6145 | 0.001011 | 0.00089 | 0.00133 |
  | Seed 4 bf16 | 0.6097 | 0.000584 | 0.00056 | 0.00060 |
  | Seed 4 FP8 | 0.6150 | 0.000911 | 0.00089 | 0.00094 |

  Paired per-update reward, FP8 minus bf16: seed 3 −0.0067 (SEM 0.0023), seed 4 +0.0052 (SEM 0.0021). The signs are opposite, so there is no consistent FP8 effect on training reward. These SEMs treat updates as independent and understate the uncertainty.

  Training reward rose by about 0.11 to 0.14 from the first to the best 10-update window in every arm. Held-out score did not follow. The fraction of samples that stop on the length limit fell from about 0.05 to between 0.013 and 0.025 in all four arms.

  GPU time: 3,777.6 GB200-hours for the four arms, including earlier incomplete attempts of three of them.
- Limitations:
  - The mismatch in the seed-3 FP8 arm widened during the run. The fraction of tokens with |d| above 0.5 grew from 3.1e-4 to 1.12e-3 and KL rose by about half, starting after update 60. It is a broad shift, not a growing tail: tokens with |d| above 2 number 3 to 25 per window through update 90 and 16 to 18 per window after. The seed-4 FP8 arm and both bf16 arms stayed flat. The cause is unknown. That arm kept no checkpoint, so its weights cannot be inspected.
  - Two seeds. The held-out panel has 100 tasks, so a paired SE near 0.014 is the resolution of every comparison here.
  - An earlier 30-update pair (seed 2) is in [evidence/heldout-seed2](evidence/heldout-seed2): FP8 minus bf16 +0.021 (SE 0.014) at update 30. A first 30-update pair used a one-sample evaluation and is not preserved here.

## Entries

### 2026-12-09 18:00 UTC - Port score centering onto the control

- Question or hypothesis and reason for trying it: the baseline shows FP8 rollouts cost nothing with TIS alone. Does adding score centering change anything? Expected answer: no, because the measured mismatch (KL about 0.0009, effective sample size 99.8%) leaves almost nothing to correct. The run was requested to replace that inference with a measurement.
- Published source revision: `11016561c0b15439e64ac3749b9a4b93e749a440` (experiment) and `d67b88ec462698e9fa367fca174dc7d866ccc3dc` (the tree that was submitted; it adds current `lib/iris`, `lib/rigging` and `lib/finelog` so the job could be submitted to the cluster hub).
- Command or material configuration: nine commits on the control revision.
  1. `71d6ec01292`: the cumulative diff of marin#11066 at `60ddfad6cbe`, restricted to `vendor/skyrl`. Eight files conflicted with the newer base; the trainer batch assembly and the Megatron chunked-forward branch were ported by hand.
  2. `5838165b5c9`: training dumps leave out the three SC tensors, so dumps stay comparable with the control.
  3. `e26956b8cde`: recipe fields and SC presets.
  4. `747e587e22f`: driver-side `score_centering/*` metrics. The PR logs none.
  5. `0eacf9d1735`: the PR's test-harness update.
  6. `9522fe75e64`: preset `train-long-60-s3-sc`.
  7. `2d8b80ef4f4`: an 11-hour job timeout on that preset; the control had 48 hours.
  8. `30180f270f8`: `RUNAI_STREAMER_NO_BOTO3_SESSION=0` (see the next entry).
  9. `11016561c0b`: fix for a variable the hand port left undefined (see the next entry).
- External inputs and artifact references: none beyond the control's.
- Environment and hardware when relevant: CPU only for this entry.
- Result, including failure or restart: the resolved plan of `train-long-60-s3-sc` differs from the control's by `score_centering_enabled`, `max_steps` 120 to 60, `eval_interval` 120 to 60, the streamer variable, and the run name ([plan diff](evidence/sc-arm/plan-diff-60.txt)). The SC CPU tests pass. The compatibility of SC with PP12 was established by reading the code: scoring and loss run on the last pipeline stage. The PR had not been run with more than one pipeline stage.
- Evidence: the commits named above; [plan diff](evidence/sc-arm/plan-diff-60.txt).
- Interpretation and limitations: the port is not a clean cherry-pick. The CPU tests did not execute the trainer's policy-forward path, which is why a smoke run came next.
- Decision and next action: run a 2-update smoke on GPUs before the 60-update arm.

### 2026-12-09 23:12 UTC - Three smoke runs

- Question or hypothesis and reason for trying it: does the port run on the Mochi layout, and is SC active?
- Published source revision: smoke 1 at `9522fe75e64`, smoke 2 at `30180f270f8`, smoke 3 at `11016561c0b`, each with the submit commit on top.
- Command or material configuration: preset `train-medium-sc`, seed 20261020, 2 updates, no evaluation.
- External inputs and artifact references: none beyond the control's.
- Environment and hardware when relevant: the 60-GPU GB200 layout.
- Result, including failure or restart:
  - Smoke 1 failed before any update, 9.1 GB200-hours. Every vLLM engine failed to stream weights from object storage with "File access error". The job's storage credentials are delivered as an AWS `credential_process` profile in the shared credentials file. Python clients read that. The C++ SDK inside `runai-model-streamer` 0.16.1 does not, and SkyRL's task runtime overwrites `AWS_CONFIG_FILE` with an addressing-only file. Reproduced on CPU with the same streamer version: `credential_process` in the credentials file fails with the same error; the same line in the AWS config file works; static keys work. Fix on this branch: commit `30180f270f8` makes the streamer resolve keys through boto3. The control did not need this, because it ran with static keys.
  - Smoke 2 failed at update 1, 31.5 GB200-hours: `NameError: name 'fwd_keys' is not defined` in `trainer.fwd_logprobs_values_reward`. The hand port kept a block from the PR that used a local variable the newer base no longer defines. Fix: commit `11016561c0b`.
  - Smoke 3 succeeded, 49.0 GB200-hours. SC was active in both updates: `coefficient_l1_mean` 2.1e-5 and 1.4e-5, `correction_abs_mean` 8.4e-6 and 1.9e-6. The collation check that the sampler's top-K log-probabilities agree with the sampled-token log-probabilities within 1e-4 passed, under speculative decoding and experts-only FP8.
- Evidence: [smoke 3 against the no-SC run of the same preset and seed](evidence/sc-arm/smoke3-compare.txt).
- Interpretation and limitations: at update 2 the SC run took 249 s against 177 s for the no-SC run of the same preset, all on the training side. The 60-update arm did not reproduce a slowdown at run level (next entry), so this is two updates of one run and not a cost estimate.
- Decision and next action: submit the 60-update arm.

### 2026-12-10 01:02 UTC - 60-update arm: experts-only FP8 with TIS and score centering

- Question or hypothesis and reason for trying it: B against A, with the readout fixed in the first section.
- Published source revision: `d67b88ec462698e9fa367fca174dc7d866ccc3dc`.
- Command or material configuration: preset `train-long-60-s3-sc`: seed 20261022, 60 updates, SC with 128 candidates, TIS cap 2, held-out evaluation at updates 30 and 60, no checkpoints, dumps every update. Controls: the first 60 updates of the seed-3 FP8 and seed-3 bf16 arms of the baseline, and their update-30 and update-60 evaluations.
- External inputs and artifact references: run `train-long-60-s3-sc-77e24cb70bd-in-563dfe69`; FP8 control run `train-long-120-s3-ad49b2f13f6-in-563dfe69`. Training dumps, evaluation outputs and run records remain in the project's object storage under those run names and are not public.
- Environment and hardware when relevant: the 60-GPU GB200 layout. The control ran five days earlier on other nodes of the same cluster and was submitted directly; this arm was submitted through the cluster hub.
- Result, including failure or restart: succeeded on the first attempt, 60 updates, 445.8 GB200-hours, 7.43 hours wall.

  Held-out score, SC arm minus control ([evidence/heldout](evidence/heldout), files `paired-sc-*.txt`):

  | Against | Update 30 | Update 60 |
  | --- | --- | --- |
  | Seed 3 FP8, TIS only | −0.013 (SE 0.012) | +0.004 (SE 0.014) |
  | Seed 3 bf16, TIS only | −0.021 (SE 0.012) | +0.000 (SE 0.014) |
  | Untrained base, FP8 engine | −0.006 (SE 0.010) | +0.010 (SE 0.015) |

  Scores at update 60: SC arm 0.823, FP8 control 0.819, bf16 control 0.823.

  Training reward and mismatch over updates 1–60 ([reward pairs](evidence/sc-arm/reward-pairs-sc60.txt), [10-update windows](evidence/mismatch/d-windows-sc60.txt)):

  | | FP8 + SC | FP8, TIS only | bf16, TIS only |
  | --- | --- | --- | --- |
  | Mean reward | 0.5748 | 0.5746 | 0.5835 |
  | Mean reward, updates 31–60 | 0.6024 | 0.5949 | 0.6122 |
  | Mean KL | 0.00091 | 0.00090 | 0.00058 |

  Paired per-update reward, SC arm minus FP8 control: +0.0002 (SEM 0.0034) over updates 1–60 and +0.0075 (SEM 0.0044) over updates 31–60.

  Score-centering quantities ([per-window summary](evidence/mismatch/sc-metrics-sc60.txt)): the correction was non-zero on all 60 updates and small. `coefficient_l1_mean` is 1.5e-5 to 3.4e-5 per window and `correction_abs_mean` 3.4e-6 to 5.4e-6, with no trend. The 128 candidates hold all but about 1e-6 to 2e-6 of the sampler's probability mass on average; the lowest single token is 0.230.

  Cost: the sum of update times is 7.18 hours against 7.57 hours for the FP8 control's first 60 updates. The runs were on different days and nodes, so this rules out a large slowdown and does not show a speedup. The driver process held 31.6 GB at update 1, peaked at 68.6 GB at update 52 and held 63.6 GB at update 60; the control held 7.2 GB to 11.3 GB. Growth flattened after about update 30.

  Three tracebacks were logged at 08:27:30 UTC, after update 60 and its evaluation had finished. They are one chain in a single vLLM engine process during teardown: a read error from a peer engine that had just been killed, then "process group is not initialized", then `EngineDeadError`. They affected neither training nor evaluation, and the job exited successfully.
- Evidence: the files linked above; [analysis/reward_pairs.py](analysis/reward_pairs.py), [analysis/d_windows.py](analysis/d_windows.py), [analysis/mochi_dump_d.py](analysis/mochi_dump_d.py) and [analysis/engsplit_paired.py](analysis/engsplit_paired.py) produced the tables from run outputs.
- Interpretation and limitations:
  - Under the readout fixed beforehand the result is "no difference": +0.004 held-out at update 60 against a 0.03 band, and +0.0002 whole-run reward against a 0.015 band.
  - SC does not change the measured mismatch. That is expected: mismatch is measured on the sampled tokens before the loss is formed.
  - One seed and 60 updates. The baseline's seed-3 mismatch widening began after update 60, so this arm does not test whether SC helps once mismatch grows.
  - The arm differs from its control in more than SC: 60 updates, the 11-hour timeout, the streamer variable, newer job-submission libraries, SC tensors left out of dumps, and SC metric logging. None of these changes training or sampling code paths outside SC.
  - Not exercised: SC with checkpoint save and resume; SC beyond 60 updates; a request retry that accumulates candidate log-probabilities across attempts (no test covers it, and the run does not show whether one occurred).
- Decision and next action: none planned. See the final decision.

## Final decision

- Selected approach and evidence: experts-only FP8 rollouts with TIS alone are viable on Mochi at the horizons tested. Across two seeds and 120 updates the FP8 arm ends within 0.004 of the bf16 arm on held-out score (SE 0.014 to 0.015), and paired training reward shows no consistent effect.
- Rejected alternatives and why: score centering is not needed for FP8 rollouts on Mochi. With it enabled, held-out score and training reward match the FP8 control inside the bands fixed beforehand, and the correction it applies is of order 1e-6 per token. It ran correctly on the Mochi layout and did no harm, at the cost of about 50 GB more driver memory. This is one seed over 60 updates; it is evidence of no benefit at the present mismatch level, not evidence about larger mismatch.
- Marin contribution PRs: none from this task. Shipping experts-only FP8 needs the content of [marin#10893](https://github.com/marin-community/marin/pull/10893) with the receiver change in commit `55cf3842f8e`, and [vllm#132](https://github.com/marin-community/vllm/pull/132) in a built wheel in place of the runtime patch used here. The streamer credential gap described in the smoke entry was still present on Marin `main` at `64c14038a4c`. marin#11066 logs no score-centering metrics; commit `747e587e22f` adds them.
- Reproduction instructions: check out `d67b88ec462698e9fa367fca174dc7d866ccc3dc` and launch `experiments/post_training/mochi_rl.py` with preset `train-long-60-s3-sc` for the SC arm, or check out `2441433804b81663dc37554bb50e73a692b531fb` and use `train-long-120-s3` or `train-long-120-s4` for the baseline pairs, on a 60-GPU GB200 layout. Evaluate with preset `eval-lite-8` and pair two evaluation outputs with `analysis/engsplit_paired.py`. Summarize a training dump with `analysis/mochi_dump_d.py` and window the summaries with `analysis/d_windows.py`.
- Remaining uncertainty:
  - The cause of the mismatch widening in one of two 120-update FP8 arms, and whether it continues past 120 updates. A production-length run should alarm on KL.
  - Whether score centering helps once mismatch is larger. Related evidence exists outside this branch and is not reproduced here: on a smaller dense model with noise injected into the sampler's weights, TIS alone collapsed at lower mismatch than TIS with score centering, and [#17](https://github.com/marin-community/marin-logbooks/issues/17) compared score-centering defaults on Snowball with a bf16 sampler and was inconclusive.
  - Driver memory with score centering over more than 60 updates.
  - GPU time for the score-centering work: 535.4 GB200-hours (three smokes and the arm).
