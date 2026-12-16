---
title: "Adam vs MuonH on Snowball expert weights in Exp7 SFT"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/128"
related_issues:
  - "https://github.com/marin-community/marin/pull/12914"
  - "https://github.com/marin-community/marin/pull/12626"
  - "https://github.com/marin-community/marin/issues/12610"
  - "https://github.com/marin-community/marin/issues/11337"
research_branch: "codex/128-exp7-adam-expert-banks"
marin_base_revision: "fbb2adf69401c475dce343b20ab0fb7b1bdabe09"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Adam vs MuonH on Snowball expert weights in Exp7 SFT

## Question and decision criteria

- Goal and why it matters: Exp7 (marin#12626) trains Snowball's routed expert
  weights ("banks") with MuonH, like every other matrix. marin#12610 tracks
  whether a different optimizer or learning-rate ratio for the banks helps SFT.
  This task trains the banks with Adam and keeps everything else fixed.
- Baseline and alternatives: the MuonH arm is the Exp7 preset
  `exp7-262k-32node`. The Adam arm is `exp7-adam-banks-262k-32node`
  (marin#12914). Both run 1,680 updates on the V10.1 mix with assistant-only
  loss on 32 H100 nodes, starting from the same base checkpoint.
- Evidence needed to choose: held-out SFT loss, the marin-2026-11-30 mini
  (chat and agent halves), and a short `train-long-rno2a` RL continuation.
- Constraints and unresolved questions: the mini's items per evaluation are
  small (30–100), so single-evaluation gaps below about 0.2 are within noise.

## Baseline

- Date: SFT finished 2026-12-07 (MuonH arm, run by a separate session).
- Published source revision: branch `scratch/exp7-smoke` (marin#12626 preset).
- Configuration, command, and external inputs: preset `exp7-262k-32node`.
  W&B run `marin-community/marin-long-loop/exp7-262k-32node-2026.12.04-8d8d268fc3b9`.
  HF export `s3://marin-us-east-08a/marin/checkpoints/snowball/exp7-262k-32node/2026.12.04/hf/step-1679`.
- Environment and hardware: cw-rno2a, 32 × 8 H100.
- Result and evidence: final `eval/loss` 0.462, macro loss 0.399. Its RL
  continuation (`train-long-rno2a`, 100 updates) is W&B
  `marin-community/marin-rl/snowball-train-long-rno2a-dml-7cae2dbe`; marin#11337
  reports EvalLite 0.63 → 0.77 at RL update 90.
- Limitations: none beyond the shared ones below.

## Entries

### 2026-12-04 - Build the Adam-bank variant

- Question or hypothesis and reason for trying it: does Adam on the expert
  weights beat MuonH for SFT, as some ladder results in marin#12610 suggest?
- Published source revision: `63695720e5` adds the preset;
  `06fc318a16` makes the `bank_optimizer` routing also catch per-layer 3-D
  expert weights, not only stacked 4-D ones. Both sit on `1b335c65c0` (the
  Exp7 preset) over Marin `fbb2adf694`. This research branch starts at
  `06fc318a16`.
- Command or material configuration: `SnowballSftMuonHConfig` with
  `bank_optimizer=ADAM`. Everything else matches Exp7: `learning_rate` 5e-5,
  `adam_lr` 1.1538e-5 (now also used for the banks), `weight_decay` 0.1,
  `warmup` 30, linear schedule to `min_lr_ratio` 0.1.
- Decision and next action: launch the SFT on Reno.

### 2026-12-05 to 2026-12-11 - Run the Adam-bank SFT

- Command or material configuration: the SFT launcher (`experiments/sft/launcher.py`)
  with preset `exp7-adam-banks-262k-32node`, coordinator and training on
  cw-rno2a, `MARIN_PREFIX=s3://marin-us-east-08a/marin`.
- Result, including failure or restart: completed all 1,680 updates on
  2026-12-11 08:05 UTC. Successful coordinator:
  `/dml/exp7-adam-banks-262k-32node-coord-20261211-0453`. Earlier attempts
  stopped for infrastructure reasons and each resumed from the latest temporary
  checkpoint: W&B key errors, a first-collective compile hang (marin#11793),
  12-hour storage-key expiry, a Cloudflare Access token expiry, and repeated
  Kueue preemption at interactive priority (fixed by running at production).
  Per-step losses after resumption matched the pre-restart run at the same
  steps.
- Evidence: W&B run
  `marin-community/marin-long-loop/exp7-adam-banks-262k-32node-2026.12.04-fab83829a549`.
  HF export
  `s3://marin-us-east-08a/marin/checkpoints/snowball/exp7-adam-banks-262k-32node/2026.12.04/hf/step-1679`
  (125 GB, 39 shards; temporary checkpoints were deleted on success).
  Executor fingerprint of the SFT step: `e0a74767`.

### 2026-12-11 - Compare SFT losses

![Train and eval loss](figures/exp7_train_val.png)

| Step | MuonH `eval/loss` | Adam `eval/loss` | MuonH ppl | Adam ppl |
|---|---|---|---|---|
| 499 | 0.469 | 0.458 | 1.60 | 1.58 |
| 999 | 0.460 | 0.468 | 1.58 | 1.60 |
| 1499 | 0.460 | 0.482 | 1.58 | 1.62 |
| 1679 | 0.462 | 0.492 | 1.59 | 1.64 |

| Final, step 1679 | MuonH | Adam |
|---|---|---|
| Train loss, mean of last 20 updates | 0.622 | 0.553 |
| Eval macro loss (unweighted mean over sources) | 0.399 | 0.427 |

- Evidence: `scripts/plot_train_val.py` reads both W&B runs.
- Interpretation and limitations: Adam leads on held-out loss at step 499 and
  then gets worse at every evaluation while its training loss keeps falling.
  Adam on the banks overfits the SFT mix at this learning rate. MuonH's
  held-out loss stays flat near 0.46.
- Decision and next action: held-out loss alone favors MuonH; run the
  downstream mini before deciding.

### 2026-12-12 00:52–01:13 UTC - Run the marin-2026-11-30 mini

- Command or material configuration: `experiments.evaluation.cli launch` with
  `experiments/evaluation/configs/mini_2026_11_30/{chat,agent}.yaml`, one model
  config per arm copied from the Snowball catalog entry with
  `max_model_len: 131072`, `--records-prefix s3://marin-rno2a/evals`.
- Environment and hardware: one H100x4 server per arm per half.
- Result, including failure or restart:
  - Chat half first ran on cw-rno2a and failed: building a sandbox image
    writes its artifact record under the cluster's default prefix, which on
    Reno is the write-suspended `marin-us-east-08a` bucket. The launcher drops
    any caller `MARIN_PREFIX`. Relaunched on cw-us-east-02a at interactive
    priority (groups `20261212-011315-…adam…` and `20261212-011330-…muonh…`).
  - Six judged chat evaluations failed for both arms: SimpleQA Verified,
    FACTS Grounding v2, FrontierScience Olympiad and Research, IMO-AnswerBench,
    and MultiChallenge. Their judge, `openai/gpt-oss-120b` through OpenRouter
    pinned to Together, returns "Unable to access non-serverless model".
  - Agent half (cw-rno2a): every episode failed at sandbox start; see the next
    entry.
- Evidence: records under `s3://marin-rno2a/evals/20261212-0113*`;
  `scripts/okscores.py` prints them.

![Mini chat deltas](figures/exp7_mini_chat.png)

| Evaluation | Items | Metric | Adam | MuonH | Adam − MuonH |
|---|---|---|---|---|---|
| GPQA Diamond | 30 | accuracy | 0.567 | 0.367 | +0.200 |
| LiveCodeBench (sample) | 30 | accuracy | 0.700 | 0.533 | +0.167 |
| LongBench v2 | 100 | accuracy | 0.370 | 0.310 | +0.060 |
| PDBThink | 30 | score | 0.183 | 0.133 | +0.050 |
| IMO-ProofBench | 30 | score | 0.238 | 0.195 | +0.043 |
| PHYSICS-Verified | 30 | accuracy | 0.467 | 0.433 | +0.033 |
| SuperGPQA | 30 | accuracy | 0.333 | 0.300 | +0.033 |
| ARC-AGI-2 | 60 | accuracy | 0.000 | 0.000 | 0 |
| MRCR | 30 | accuracy | 0.262 | 0.267 | −0.005 |
| IFBench | 100 | loose prompt accuracy | 0.370 | 0.390 | −0.020 |
| GenomeQA | 100 | accuracy | 0.250 | 0.380 | −0.130 |

- Interpretation and limitations: Adam scores higher on 7 of 11. With 30
  items, a 95% interval on a gap is about ±0.25, so only GenomeQA (Adam lower)
  approaches significance. ARC-AGI-2 replies hit the length limit 88% of the
  time for Adam. Downstream scores point the opposite way from held-out loss,
  but this sample cannot separate the arms.

### 2026-12-12 05:10–05:40 UTC - Diagnose the agent-evaluation failures

- Question: why does every Daytona agent episode fail at start?
- Result:
  - First launch (00:52 UTC): `MachineOperationFailed` caused by
    `DaytonaAuthorizationError`, HTTP 403, operation `start`.
  - A CPU job on cw-rno2a under the same egress allowlist as the evaluation
    jobs (`scripts/daytona_job_probe.py`, job `/dml/daytona-probe-allowlist-051803`)
    created and ran sandboxes from a snapshot, a public image, and a
    declarative image with an uploaded file. All succeeded, so the egress
    allowlist is not the cause.
  - Relaunch (05:27 UTC): every episode failed again, now with
    `DaytonaValidationError`, HTTP 400, operation `start`. Cancelled both
    groups.
  - The submitter's `DAYTONA_EVAL_API_KEY` and `DAYTONA_RL_API_KEY` held the
    same key. Its Daytona organization caps each sandbox at 4 vCPU, 8 GiB
    memory and 10 GiB disk; `scripts/daytona_size_probe.py` shows larger
    requests are rejected with HTTP 400.
- Interpretation and limitations: the agent tasks need the evaluation
  account's key, which allows larger sandboxes. I did not confirm the
  requested sizes per task. OpenBao holds no Daytona keys readable without the
  `operator-admin` role, and GCP Secret Manager access was denied.
- Decision and next action: obtain the evaluation-account key and relaunch the
  agent half on cw-rno2a.

### 2026-12-12 - RL continuation blocked

- Result: `train-long-rno2a --sft exp7-adam-banks-262k-32node` plans to reuse
  the SFT step (`e0a74767`) and write to
  `s3://marin-us-east-08a/marin/users/dml/checkpoints/snowball-rl/…`. That
  bucket rejects writes ("Account is write suspended for this availability
  zone"); an earlier attempt failed this way on 2026-12-11. Changing
  `MARIN_PREFIX` would re-run the 32-node SFT.
- Decision and next action: wait for the us-east-08a quota fix, then run 100
  RL updates to match the MuonH baseline.

### 2026-12-14 03:19–04:00 UTC - Correct the agent-evaluation diagnosis

- Question: the 2026-12-12 entry blamed per-sandbox size limits. Is that right?
- Published source revision: evaluation launched from the Adam branch rebased
  onto Marin `95314059c7` (group `20261214-031859-…adam…`, cw-rno2a).
- Result, including failure or restart: every episode failed again with
  `DaytonaValidationError`, HTTP 400, operation `start`; cancelled.
  `scripts/daytona_shellbox_repro.py` calls `DaytonaMachineFactory.create`
  locally with the same key and prints the provider message:
  - `image_build=SNAPSHOT` (the default): `DaytonaAuthorizationError` 403,
    "Failed to create snapshot: Access denied". The key may not create
    snapshots. This is the 403 from the first launch.
  - `image_build=DECLARATIVE`: `DaytonaValidationError` 400, "Failed to create
    sandbox: Total memory limit exceeded. Maximum allowed: 10GiB". The
    organization's total running memory is capped at 10 GiB, and two sandboxes
    from the run (2 GiB and 8 GiB) already filled it.
- Interpretation and limitations: this corrects the 2026-12-12 entry. The
  per-sandbox limits are not the cause: SWE-bench tasks request exactly
  4 vCPU, 8 GiB and 10 GiB (`SWEBENCH_ENVIRONMENT` in
  `experiments/evaluation/benchmarks/agentic.py`). The key belongs to an
  organization with no snapshot permission and a 10 GiB total memory quota, so
  it cannot run evaluations at concurrency 16–32. Marin changes #13236 and
  #13274 did not affect this.
- Decision and next action: unchanged. Obtain the evaluation-account key.

### 2026-12-14 — Judged chat evaluations and RL continuation launched

- Question: do the six judged chat evaluations and the RL continuation run now
  that current Marin uses a different judge and `marin-us-east-08a` accepts
  writes again?
- Change from previous attempt: rebased the run branch onto Marin `95314059c7`.
  The mini's chat config now judges with `meta/muse-spark-open` on Fireworks
  through OpenRouter. A write probe to `s3://marin-us-east-08a/tmp/` succeeded
  at 06:38 UTC.
- Launches (cw-rno2a, production, 06:40 UTC):
  - RL, `--preset train-long-rno2a --sft exp7-adam-banks-262k-32node`, 100
    updates, 5 nodes: coordinator
    `/dml/users-dml-checkpoints-snowball-rl-train-long-rno2a-4e4cbb3498-in-6863c57a-2026.11.25-coordinator-5e5d5c0b`,
    run `snowball-train-long-rno2a-dml-03b6ad93`. It reuses the finished SFT
    (model fingerprint `e0a74767`). At 07:13 UTC it was at update 7 of 100.
  - Judged chat evaluations: groups `20261214-064152-…` (Adam) and
    `20261214-064202-…` (MuonH); records under `s3://marin-rno2a/evals/`.
- Result (all evaluations scored every selected item):

  | Evaluation | Items | Metric | Adam | MuonH |
  |---|---|---|---|---|
  | FACTS Grounding v2 | 30 | factuality | 0.567 | 0.300 |
  | FrontierScience Olympiad | 30 | accuracy | 0.300 | 0.133 |
  | FrontierScience Research | 20 | rubric points | 2.38 | 1.86 |
  | IMO-AnswerBench | 30 | accuracy | 0.400 | 0.400 |
  | MultiChallenge | 30 | accuracy | 0.133 | 0.133 |
  | SimpleQA Verified | 30 | accuracy | 0.100 | 0.100 |

- Interpretation and limitations: Adam leads on three and ties on three. With
  20–30 items each, a gap needs about 0.25 to clear the noise; FACTS (+0.267)
  is the only one that does. MuonH hit the length limit more often on
  FrontierScience Olympiad (60% against 40%) and Research (40% against 25%),
  and 13% of its FACTS answers were ineligible. The RL run uses 2026-12-13
  Marin code; the MuonH RL baseline ran on 2026-12-07 code.
- Decision and next action: read the RL result against the MuonH baseline
  (`snowball-train-long-rno2a-dml-7cae2dbe`). Agent evaluations still need the
  evaluation-organization Daytona key: the workstation login cannot read the
  `hai-gcp-models` secrets or OpenBao secret paths.

### 2026-12-14 — RL continuation from the Adam SFT finished

- Question: after 100 RL updates, does the Adam-expert-weights SFT checkpoint
  end ahead of or behind the MuonH one on EvalLite?
- Runs (W&B `marin-community/marin-rl`): Adam
  `snowball-train-long-rno2a-dml-03b6ad93` (id `a7ba0b991331`, 2026-12-14);
  MuonH baseline `snowball-train-long-rno2a-dml-7cae2dbe` (id `ae2c7734c882`,
  2026-12-07). Both finished 100 updates.
- Result, `eval/all/pass_at_1` (100 held-out EvalLite tasks, greedy):

  | Update | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Adam | 0.62 | 0.68 | 0.75 | 0.78 | 0.81 | 0.77 | 0.77 | 0.78 | 0.84 | 0.79 | 0.80 |
  | MuonH | 0.63 | 0.62 | 0.65 | 0.65 | 0.68 | 0.68 | 0.76 | 0.74 | 0.75 | 0.77 | 0.72 |

  Training `reward/avg_pass_at_4`, mean of the first and last ten updates:
  Adam 0.652 → 0.758; MuonH 0.559 → 0.764. Figure: `figures/exp7_rl.png`.
- Interpretation and limitations: both start at the same EvalLite score. Adam
  is ahead at every later evaluation, by 0.01 to 0.13, and peaks at 0.84
  against 0.77. One evaluation of 100 tasks has a standard error near 0.04, so
  a single gap is within noise; the consistent sign across ten evaluations is
  the evidence. Training pass@4 converges to the same level by update 60. One
  seed per arm, and the two runs used Marin code a week apart.
- Decision and next action: on downstream measures (mini chat scores, EvalLite
  during RL) Adam on the expert weights is at least as good as MuonH, despite
  the higher held-out SFT loss. A second seed per arm would settle whether the
  EvalLite gap is real. Agent evaluations remain blocked on the Daytona key.

### 2026-12-14 — Mini chat evaluations on the post-RL checkpoints

- Question: does the mini still separate the arms after RL?
- Launches (cw-rno2a, production, 17:55 UTC): the mini's 17 chat evaluations
  on each run's best RL export, `exports/global_step_80/policy` for Adam and
  `exports/global_step_90/policy` for MuonH. Groups `20261214-175533-…` and
  `20261214-175545-…`; records under `s3://marin-rno2a/evals/`.
- Result (every selected item scored; figure `figures/exp7_mini17_rl.png`,
  SFT counterpart `figures/exp7_mini17_sft.png`):

  | Evaluation | Items | Adam | MuonH |
  |---|---|---|---|
  | FrontierScience Olympiad | 30 | 0.367 | 0.133 |
  | LiveCodeBench (sample) | 30 | 0.700 | 0.567 |
  | IMO-AnswerBench | 30 | 0.500 | 0.400 |
  | PHYSICS-Verified | 30 | 0.467 | 0.367 |
  | MRCR | 30 | 0.348 | 0.253 |
  | PDBThink | 30 | 0.216 | 0.122 |
  | IFBench (loose prompt) | 100 | 0.520 | 0.440 |
  | GenomeQA | 100 | 0.340 | 0.290 |
  | GPQA Diamond | 30 | 0.600 | 0.567 |
  | FrontierScience Research (rubric points) | 20 | 2.76 | 2.63 |
  | IMO-ProofBench | 30 | 0.152 | 0.152 |
  | ARC-AGI-2 | 60 | 0.000 | 0.000 |
  | LongBench v2 | 100 | 0.440 | 0.460 |
  | FACTS Grounding v2 | 30 | 0.467 | 0.500 |
  | SimpleQA Verified | 30 | 0.067 | 0.100 |
  | MultiChallenge | 30 | 0.133 | 0.200 |
  | SuperGPQA | 30 | 0.267 | 0.433 |

- Interpretation and limitations: Adam is ahead on 10, level on 2 and behind
  on 5. The unweighted mean of the 17 scores (FrontierScience Research as
  points / 10) is 0.345 against 0.309; at the SFT checkpoints it was 0.322
  against 0.268. Only FrontierScience Olympiad (+0.233) approaches the
  roughly 0.25 a 30-item gap needs. One seed per arm, and the checkpoints are
  each run's best by EvalLite, at different updates.
- Decision and next action: the mini agrees in direction with EvalLite and
  with the SFT-checkpoint mini. A second seed is undecided.

### 2026-12-16 — Mini agent evaluations on all four checkpoints

- Question: do the mini's six agent evaluations separate the arms, at the SFT
  checkpoints or after RL?
- Change from previous attempt: the Daytona failures of 2026-12-12 and
  2026-12-14 came from a key created in a personal Daytona organization
  (10 GiB total memory, no snapshot permission). A key from the team's
  evaluation organization starts sandboxes past 10 GiB and creates snapshots.
  Marin `8e3776865b` (#13458) gates plaintext job secrets, so the launches
  pass `--secret-ref secret/tasks/users/me/{daytona-eval,hf,openrouter}`.
- Launches (cw-rno2a, production, `agent.yaml`, 2026-12-16 UTC): groups
  `20261216-042104-…` (Adam after RL), `20261216-055701-…` (MuonH after RL),
  `20261216-055712-…` (Adam SFT), `20261216-055723-…` (MuonH SFT); records
  under `s3://marin-rno2a/evals/`.
- Result, reward (every selected item scored; figure
  `figures/exp7_mini_agent.png`):

  | Evaluation | Items | Adam SFT | MuonH SFT | Adam RL | MuonH RL |
  |---|---|---|---|---|---|
  | ds-1000 | 40 | 0.250 | 0.250 | 0.425 | 0.425 |
  | ot-tblite | 18 | 0.278 | 0.278 | 0.333 | 0.389 |
  | swebench-multilingual | 8 | 0.500 | 0.500 | 0.375 | 0.375 |
  | tb2 | 18 | 0.111 | 0.000 | 0.167 | 0.056 |
  | swebench-pro-hard | 6 | 0.000 | 0.000 | 0.000 | 0.000 |
  | swebench-science | 8 | 0.000 | 0.000 | 0.000 | 0.000 |
  | Tasks solved, of 98 | | 21 | 19 | 29 | 28 |

- Interpretation and limitations: the arms are indistinguishable on the agent
  half. Four of six evaluations are identical at both stages; the differences
  are two tb2 tasks for Adam at each stage and one ot-tblite task for MuonH
  after RL. RL adds 8 or 9 solved tasks to each arm, mostly on ds-1000. With
  6 to 40 items per evaluation these runs cannot resolve a gap smaller than
  several tasks. Timeouts end 28–56% of tb2 and ot-tblite episodes.
- Combined figures for all 23 evaluations: `figures/exp7_mini23_sft.png` and
  `figures/exp7_mini23_rl.png` (`scripts/plot_mini23.py`). Unweighted mean of
  the 23 scores: 0.288 vs 0.243 at SFT, 0.311 vs 0.282 after RL (Adam vs MuonH).
- Episodes ended by the agent timeout, of 98 (Adam vs MuonH): 20 vs 29 at SFT,
  19 vs 24 after RL. Ended by the length limit: 1 vs 8 at SFT, 1 vs 3 after RL.
  Every episode was still scored, so equal rewards are real ties; MuonH stalls
  more often, mostly on ds-1000 and tb2, without that changing tasks solved
  beyond the tb2 gap.
- Change from RL on each evaluation, per arm: `figures/exp7_mini_gain.png`
  (`scripts/plot_mini_gain.py`, scores in `scripts/mini_scores.py`). Mean
  change over the 17 chat evaluations is +0.022 for Adam and +0.040 for MuonH;
  over the 6 agent evaluations, +0.027 and +0.036. MuonH gains more from RL
  because it starts lower; Adam stays ahead after RL.
- Decision and next action: the mini is complete for all four checkpoints.
  Across it, Adam on the expert weights is modestly ahead on the chat half and
  level on the agent half. A second seed remains undecided.

### 2026-12-16 — Held-out SFT loss by source, with identity-data excluded

- Question: is MuonH's lower held-out SFT loss broad, or carried by a few
  sources, and does identity-data distort the macro loss?
- Method: per-source `eval/sft/source/*` losses from both W&B runs
  (`scripts/eval_sources.py`). Token weights were recovered exactly from the
  logged micro losses: nemotron_sft_v3 91.5%, agenttrove 7.8%, identity-data
  0.7%. Figure `figures/exp7_token_loss.png` (`scripts/plot_token_loss.py`).
- Result, held-out loss (Adam / MuonH):

  | Update | Token-weighted, no identity-data | Macro, 6 sources | Macro, all 7 |
  |---|---|---|---|
  | 499 | 0.461 / 0.470 | 0.443 / 0.451 | 0.394 / 0.435 |
  | 999 | 0.471 / 0.462 | 0.465 / 0.442 | 0.408 / 0.396 |
  | 1499 | 0.485 / 0.463 | 0.478 / 0.448 | 0.418 / 0.397 |
  | 1679 | 0.495 / 0.464 | 0.489 / 0.451 | 0.427 / 0.399 |

  At update 1679 by source (Adam / MuonH): competitive_programming_v2
  0.743 / 0.630, agenttrove 0.507 / 0.334, science_v2 0.556 / 0.571,
  finance_v1 0.484 / 0.510, math_v3 0.472 / 0.482, math_proofs_v1
  0.172 / 0.180, identity-data 0.054 / 0.086.
- Interpretation and limitations: Adam's held-out loss is lower on four of the
  six non-identity sources and rises only on competitive_programming_v2
  (0.630 to 0.743 from update 499) and agenttrove (0.291 to 0.507). Those two
  sources carry the whole held-out gap. Identity-data is 0.7% of tokens, so it
  barely moves the token-weighted loss, but as one of seven equal sources it
  lowers the macro loss by about 0.05 and made MuonH look worse at update 499,
  when its identity-data loss was still 0.338. Train loss is over the training
  mix and is not comparable in level to the held-out loss.

## Final decision

- Selected approach and evidence: pending. Held-out SFT loss favors MuonH; the
  mini chat scores lean toward Adam within noise.
- Rejected alternatives and why:
- Marin contribution PRs: marin#12914 (draft).
- Reproduction instructions: preset `exp7-adam-banks-262k-32node` from this
  branch; mini launch as in the 2026-12-12 entry.
- Remaining uncertainty: one seed per arm.
