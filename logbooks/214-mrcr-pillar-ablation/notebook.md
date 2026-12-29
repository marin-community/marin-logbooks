---
title: "MRCR data pillars on Snowball 67B and Mochi 535B"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/214"
related_issues: ["https://github.com/marin-community/marin/issues/13942", "https://github.com/marin-community/marin/issues/13683", "https://github.com/marin-community/marin/issues/13158", "https://github.com/marin-community/marin/issues/12772"]
research_branch: "codex/214-mrcr-pillar-ablation"
marin_base_revision: "ddec0854c33e5afa41adbcee2adc69c70f7fe43d"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: complete
---

# MRCR data pillars on Snowball 67B and Mochi 535B

This notebook was written on 2026-12-29, after the runs. Entries follow the order of the work and rest on recorded results. The source was not published before the runs, as this archive normally requires. The branch now holds the exact Mochi training commit.

## Question and decision criteria

- **Goal:** find which of three kinds of MRCR practice data gives an MRCR gain, on Snowball 67B and on Mochi 535B.
- **Baseline and alternatives:** `control` has no MRCR data. `all3` has all three pillars. `p1-p2`, `p1-p3` and `p2-p3` each leave one out.
- **Evidence needed on Mochi:** `all3` minus each pair arm, thinking off, pooled over both lengths. These three comparisons were fixed before any pair arm was scored. All other comparisons are context.
- **Constraint:** one training run per arm and model.

| Pillar | Data | Packed sequences |
|---|---|---:|
| P1 | MRCR conversations written from scratch | 130 |
| P2 | MRCR questions built on real conversations | 2,776 |
| P3 | Long-context rows with agent rationales (ACC) | 1,178 |

## Baseline

This is the Mochi baseline. The Snowball control is part of the first entry.

- **Date:** evaluated 2026-12-26.
- **Checkpoints:** `control` is [`d9de8729df36`](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/tree/d9de8729df36772ee4812bc66e60584794e6d6b6). `all3` is [`7681f3ae1b14`](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B/tree/7681f3ae1b1489d06f34ae3ea1087e34f12e0ed3). marin#13158 describes both training runs.
- **Result:** `all3` minus `control`, pooled, is +2.98 pp [+0.99, +4.97] with thinking off and +35.15 pp [+31.60, +38.70] with thinking on. [marin#13942](https://github.com/marin-community/marin/issues/13942) reports it.
- **Limitation:** with thinking on, `control` recorded no reasoning on 1,131 of 1,503 answers. The large gap mixes a change in whether the model reasons with any change in recall.

## Entries

### 2026-12-18 to 2026-12-23 - Run the ablation on Snowball 67B first

- **Reason:** Snowball is smaller, so a full five-arm ablation costs less.
- **Source:** Marin commit [`aa61dfd7e2d3`](https://github.com/marin-community/marin/commit/aa61dfd7e2d306c0011911416d81e03769670d3e), `experiments/post_training/snowball_bridge_mrcr.py`.
- **Settings:** five arms, 1,500 updates each at batch 64 × 262,144 tokens, on 64 H100 per arm. [marin#13683](https://github.com/marin-community/marin/issues/13683) lists the base checkpoint, mixtures and optimizer.
- **Method:** the comparison plan was written before any evaluation ran. It uses the same 901 questions and the same kind of paired bootstrap as the Mochi readout.

| Difference, pooled over 901 questions | Snowball, off | Mochi, off | Snowball, on | Mochi, on |
|---|---:|---:|---:|---:|
| `all3` − `control` | −0.1 [−1.7, +1.4] | **+2.98 [+0.99, +4.97]** | **−3.6 [−5.9, −1.3]** | **+35.15 [+31.60, +38.70]** |
| `p1-p2` − `control` | **−2.8 [−4.3, −1.2]** | **+3.96 [+2.00, +5.95]** | −1.0 [−3.9, +1.8] | **+25.59 [+21.91, +29.29]** |
| `p1-p3` − `control` | +1.1 [−0.3, +2.5] | **+1.88 [+0.14, +3.62]** | −0.6 [−2.0, +0.9] | **−6.51 [−9.67, −3.31]** |
| `p2-p3` − `control` | −0.9 [−2.4, +0.5] | **+3.27 [+0.99, +5.53]** | **−2.5 [−5.1, −0.1]** | **+29.34 [+25.86, +32.82]** |
| `all3` − `p1-p2` | **+2.6 [+1.2, +4.0]** | −0.98 [−2.66, +0.66] | **−2.6 [−5.0, −0.2]** | **+9.56 [+6.57, +12.55]** |
| `all3` − `p1-p3` | −1.2 [−2.9, +0.4] | +1.09 [−0.72, +2.92] | **−3.1 [−5.3, −0.9]** | **+41.66 [+38.23, +45.05]** |
| `all3` − `p2-p3` | +0.8 [−0.5, +2.0] | −0.29 [−1.92, +1.34] | −1.1 [−3.2, +1.1] | **+5.82 [+2.87, +8.71]** |

Values are percentage points with nominal 95% intervals. "Off" and "on" refer to thinking. Bold means the interval excludes 0.

The table is copied from the published readouts. For Snowball, the last three rows are the published differences with the sign reversed.

- **Other evals:** LongBench-v2 showed no clear change for any arm against `control`. The [full readout](https://github.com/marin-community/marin/issues/13683#issuecomment-7974094612) also covers the mini evals.
- **Limitations:** the plan has no correction for many comparisons. 19 of 210 intervals exclude 0, and about 10 would by chance.
- **Cost:** 184.4 H100-hours for all evaluations, including evals other than MRCR.
- **Interpretation:** the full data gave no MRCR gain on Snowball, so there was no gain to trace to a pillar.
- **Decision:** run the pair arms on Mochi, where `all3` did beat `control`.

### 2026-12-27 05:42 UTC - Train the three pair arms on Mochi 535B

- **Reason:** `all3` cannot show which pillar matters.
- **Source:** Marin commit `53fd88869d50c6918ae3987d66b77068912ccb34`, an ancestor of this branch. The presets are in `experiments/post_training/mochi_sft.py`.
- **Command, per arm:** `python -m experiments.post_training.mochi_sft --preset mixture-1226-bridge-mrcr-ARM-1500-262k-64node --export --run`, with `ARM` set to `p1-p2`, `p1-p3` or `p2-p3`.
- **Fixed settings:** 1,500 updates from Mochi pretraining step 393491, batch 64 × 262,144 tokens, seed 0, and the `all3` optimizer and schedule. Hardware was 256 GB200 on `cw-us-east-08a`.
- **What changes:** the pillar data and its weights. `p1-p2` also uses a mixture block of 62,720 sequences, not 62,656, to keep pretraining replay at the same share.

| Arm | Iris job | Training time (UTC) | GB200-hours | Export id |
|---|---|---|---:|---|
| `p1-p2` | `/karan/mochi-loo-p1-p2-v4` | 12-27 05:42 to 18:07 | 3,178.5 | `044193123554` |
| `p1-p3` | `/karan/mochi-loo-p1-p3-v4` | 12-27 21:13 to 12-28 09:29 | 3,138.6 | `9ff25f2bc581` |
| `p2-p3` | `/karan/mochi-loo-p2-p3-v4` | 12-28 21:41 to 12-29 09:53 | 3,120.3 | `0eee4c48ddcf` |

The three exports are in `s3://marin-us-east-02a/marin/grug/mochi-sft-1226-bridge-mrcr-ARM-4-rack-1500-hf/2026.12.26/hf/`. Reading them needs Marin storage access.

**The arms do not get equal doses.** The recipe keeps the number of MRCR sequences about the same and repeats the remaining pillars to fill the gap. The amount of trained text and the number of repeats therefore differ between arms. We did not measure the exact doses.

- **Decision:** keep this sequence-matched design and report the dose as a confound.

### 2026-12-28 to 2026-12-29 - Evaluate Mochi on MRCR with thinking off and on

- **Source:** Marin commit [`29657e305389`](https://github.com/marin-community/marin/commit/29657e305389c02301ec4e04be089a54696b100e) for all five arms.
- **Settings:** full MRCR-32k (602 questions) and MRCR-65k (901), one answer each, seed 0, at most 4,096 new tokens. vLLM ran on 16 GB200 with data parallel 16 and a 73,728-token window.
- **Method:** a paired bootstrap over question sources, 100,000 resamples, seed 0, shared by all comparisons. A question that appears at both lengths is averaged first.
- **Run health:** all 20 runs had 0 failed submissions, 0 leaked chat headers and 0 retried questions.

**Thinking off.** The pooled values of the first three rows are the main result.

| Difference (pp) | Pooled, 901 questions | 32k, 602 | 65k, 901 |
|---|---:|---:|---:|
| `all3` − `p1-p2` | −0.98 [−2.66, +0.66] | −3.11 [−5.42, −0.85] | −0.62 [−2.43, +1.16] |
| `all3` − `p1-p3` | +1.09 [−0.72, +2.92] | +0.50 [−1.86, +2.86] | +1.06 [−0.84, +2.95] |
| `all3` − `p2-p3` | −0.29 [−1.92, +1.34] | −1.76 [−3.93, +0.38] | −0.13 [−1.89, +1.62] |
| `p1-p2` − `control` | +3.96 [+2.00, +5.95] | +5.58 [+3.08, +8.15] | +3.61 [+1.52, +5.73] |
| `p1-p3` − `control` | +1.88 [+0.14, +3.62] | +1.97 [−0.25, +4.20] | +1.94 [+0.12, +3.75] |
| `p2-p3` − `control` | +3.27 [+0.99, +5.53] | +4.24 [+1.28, +7.20] | +3.13 [+0.79, +5.47] |

No arm gave an empty answer or reached the token cap. All three main intervals include 0. `all3` is below `p1-p2` at 32k alone, but that is one of many unadjusted side comparisons.

**Thinking on, context only.**

| Difference (pp) | Pooled, 901 questions | 32k, 602 | 65k, 901 |
|---|---:|---:|---:|
| `all3` − `p1-p2` | +9.56 [+6.57, +12.55] | +9.62 [+5.65, +13.60] | +9.55 [+6.07, +13.05] |
| `all3` − `p1-p3` | +41.66 [+38.23, +45.05] | +44.23 [+39.80, +48.62] | +41.34 [+37.50, +45.10] |
| `all3` − `p2-p3` | +5.82 [+2.87, +8.71] | +5.20 [+1.25, +9.15] | +7.45 [+4.09, +10.77] |
| `p1-p2` − `control` | +25.59 [+21.91, +29.29] | +28.55 [+23.76, +33.34] | +26.03 [+22.01, +30.05] |
| `p1-p3` − `control` | −6.51 [−9.67, −3.31] | −6.05 [−10.61, −1.50] | −5.76 [−9.14, −2.37] |
| `p2-p3` − `control` | +29.34 [+25.86, +32.82] | +32.98 [+28.32, +37.58] | +28.12 [+24.37, +31.89] |

| Arm | Empty answers, 32k / 65k | Stopped at the token cap, 32k / 65k |
|---|---:|---:|
| `control` | 103 / 111 | 8 / 11 |
| `all3` | 36 / 75 | 38 / 81 |
| `p2-p3` | 71 / 128 | 70 / 123 |
| `p1-p2` | 105 / 178 | 112 / 192 |
| `p1-p3` | 302 / 388 | 35 / 40 |

- **Restart:** the first `p1-p3` thinking-on evaluation was preempted after 1,158 of 1,503 answers. Its partial answers are not used. The rerun started after the other `p1-p2` and `p1-p3` scores were known.
- **Order:** the `p2-p3` evaluations started after all `p1-p2` and `p1-p3` scores were known. The comparisons were already fixed.
- **Cost:** 60.92 GB200-hours for the pair arms, including 8.11 for the preempted attempt.
- **Decision:** treat thinking off as the main measure and look into the empty answers.

### 2026-12-29 - Split the thinking-on gaps by empty answers

This split was chosen after seeing the replies, so it is descriptive. It uses the pooled weights above.

| Difference | Total (pp) | From questions where one arm was empty | From questions where neither was |
|---|---:|---:|---:|
| `all3` − `p2-p3` | +5.82 | +4.35 | +1.47 |
| `all3` − `p1-p2` | +9.56 | +8.79 | +0.77 |
| `all3` − `p1-p3` | +41.66 | +28.45 | +13.21 |
| `p1-p3` − `control` | −6.51 | −11.93 | +5.43 |

- **Extreme bound:** if every empty `p2-p3` answer were correct, `all3` − `p2-p3` would be −6.89 pp. The same bound for `p1-p3` is −1.24 pp. Nothing was regraded for these bounds.
- **Interpretation:** most of each gap comes from missing final answers. It does not show how well each arm recalls.

### 2026-12-29 - Look at why final answers are missing

We read 20 replies: 10 empty `p1-p3` answers, and 5 cut-off replies each from `p1-p2` and `p2-p3`. We then ran the same automatic checks on every such reply at both lengths.

**`p1-p3`: 631 empty answers with a normal stop.**

- 527 (84%) start the reasoning with the exact prefix MRCR requires, then an answer. Token counts show that nearly all of them never wrote `<|end_think|>`, so the parser found no final answer.
- The other 104 mostly start with a misspelled prefix, which MRCR scores as 0.
- Scored with the MRCR grader, 195 of the 527 (37%) reach 0.9 or higher. The mean is 0.42.
- **So the format failure explains only part of the low score.** Many of these answers are also wrong.

**`p1-p2` and `p2-p3`: replies that hit the 4,096-token cap.**

| Check | `p1-p2`, 304 replies | `p2-p3`, 193 replies |
|---|---:|---:|
| Ends in an exact repeating loop | 3 | 12 |
| Repeats some 50-character passage 10 or more times | 197 (65%) | 131 (68%) |
| Contains pieces from the start, middle and end of the correct answer | 195 (64%) | 107 (55%) |

- **Definitions:** the checks use the reasoning and the final answer together. An exact loop means the last three or more periods, at least 120 characters, repeat exactly, with a period of at most 1,199 characters. The pieces are 40 to 60 characters each. Their order is not checked.
- **Typical pattern:** the model finds the item, copies it, doubts itself and copies it again until the cap.
- **Not tested:** whether a higher token cap would rescue these replies.

## Final decision

- **Selected approach:** none. The evidence does not support dropping a pillar or crediting one.
- **What holds on Mochi:** with thinking off, all four arms with MRCR data score above `control`, by 1.88 to 3.96 pp pooled. The lowest, `p1-p3`, only just excludes 0.
- **What holds on Snowball:** the full data gave no gain with thinking off, and a lower score with thinking on.
- **Marin contribution PRs:** none from this study. [marin#13091](https://github.com/marin-community/marin/pull/13091) holds the pillar data caches and is open.
- **Remaining uncertainty:** variation between training runs, the unequal dose, and thinking-on scores under one regrading rule for all arms. The cause of the difference between the models is unknown.

### Reproduce the Mochi tables

`mochi-readout.json` holds the audited scores, comparisons and intervals (SHA-256 `a0a279360c66ef1812149aea113a0db4a3fd7d5d2203e9f87bfcbb1476ba2bdb`). `analyze_mochi.py` recomputes them from per-question scores:

```bash
python analyze_mochi.py SCORES_DIR --check mochi-readout.json
```

It matched all 36 comparisons and all 20 run scores. It does not cover Snowball or the reply checks in the last entry. The per-question scores are not in this repository. Each run's records are in `s3://marin-us-east-02a/marin/evals/RUN_ID/results` and need Marin storage access.

| Arm | Thinking | Length | Run id |
|---|---|---|---|
| `control` | off | 32k | `mochi-mrcr-control-nothink-v2-mrcr-32k-572f78ed7b5256c4afc0fa6a93ef4cfe` |
| `control` | off | 65k | `mochi-mrcr-control-nothink-v2-mrcr-65k-2c911598f7c85e0b813eeb2c1b660c7c` |
| `control` | on | 32k | `mochi-mrcr-control-think-v2-mrcr-32k-7ac6a71c9b9f52d1833e77e7f8f2e8b2` |
| `control` | on | 65k | `mochi-mrcr-control-think-v2-mrcr-65k-b97a3f04bda652538099e5544d6e2d77` |
| `all3` | off | 32k | `mochi-mrcr-all3-nothink-v2-mrcr-32k-95f30eb692bf5148883cfb651b09b3ba` |
| `all3` | off | 65k | `mochi-mrcr-all3-nothink-v2-mrcr-65k-5309823e3244546b886bc859e8afd7fa` |
| `all3` | on | 32k | `mochi-mrcr-all3-think-v3-mrcr-32k-485ccfa017a555feb85e9f7ed66630e1` |
| `all3` | on | 65k | `mochi-mrcr-all3-think-v3-mrcr-65k-3e3a9ea39020504aafdaf43281ea18ae` |
| `p2-p3` | off | 32k | `mochi-loo-p2-p3-nothink-v4-mrcr-32k-746df26e80e053e49bd4fb0c0cc2ae2d` |
| `p2-p3` | off | 65k | `mochi-loo-p2-p3-nothink-v4-mrcr-65k-0fa9242f974b5d8f92f5ec53da88d185` |
| `p2-p3` | on | 32k | `mochi-loo-p2-p3-think-v4-mrcr-32k-d5935b2a951d5a7ca95b8592e144542b` |
| `p2-p3` | on | 65k | `mochi-loo-p2-p3-think-v4-mrcr-65k-d5f07f42b7925d8587894b54c7fbad03` |
| `p1-p2` | off | 32k | `mochi-loo-p1-p2-nothink-v2-mrcr-32k-ba94d4df9dda5c4ea7139b4a9bbcce3a` |
| `p1-p2` | off | 65k | `mochi-loo-p1-p2-nothink-v2-mrcr-65k-95a918c3e75b507b9f54346b8764827a` |
| `p1-p2` | on | 32k | `mochi-loo-p1-p2-think-v2-mrcr-32k-85b77d9bfc56549da15ea2b55e10f361` |
| `p1-p2` | on | 65k | `mochi-loo-p1-p2-think-v2-mrcr-65k-725f2ffe0cbe543eac4d28f532e66a5a` |
| `p1-p3` | off | 32k | `mochi-loo-p1-p3-nothink-v2-mrcr-32k-6bb8bef1758c5b3eb7fc1bd0cc849e37` |
| `p1-p3` | off | 65k | `mochi-loo-p1-p3-nothink-v2-mrcr-65k-e8a54a74fd185cf5b53394c14f48c134` |
| `p1-p3` | on | 32k | `mochi-loo-p1-p3-think-v3-mrcr-32k-075acad220c35cb189ed92f680ca855c` |
| `p1-p3` | on | 65k | `mochi-loo-p1-p3-think-v3-mrcr-65k-1eee019aa412537bbfa68f1d09056d44` |
