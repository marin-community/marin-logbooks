---
title: "Forecasting large-checkpoint SFT recipe results from small-width ladders"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/125"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/119"
  - "https://github.com/marin-community/marin-logbooks/issues/121"
  - "https://github.com/marin-community/marin-logbooks/issues/122"
  - "https://github.com/marin-community/marin/issues/11783"
  - "https://github.com/marin-community/marin/issues/11858"
  - "https://github.com/marin-community/marin/issues/12610"
  - "https://github.com/marin-community/marin/issues/12677"
  - "https://github.com/marin-community/marin/pull/13190"
research_branch: "codex/125-ladder-forecast"
marin_base_revision: "c17ed49ac41bd59bb93efa9a3df14692aca735ed"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: complete
---

# Forecasting large-checkpoint SFT recipe results from small-width ladders

Status on 2026-12-16: complete. A ladder of small models forecasts the level of a short SFT pilot at Snowball's scale and is not a way to choose among recipes, and at Mochi's scale the forecast is not established. For Snowball, with each rung reading its Snowball pilot's own rows, the forecast's mean absolute error is 0.038 on 20 of 21 recipes with nothing fitted on Snowball, against 0.063 for guessing the average (0.048 against 0.072 on all 21). One recipe family supplies 87% of that gain. On the 15 other recipes the forecast is no better than guessing their average (0.043 against 0.031), except with Snowball's own 32-row update, which ran on 11 pilots (0.025 against 0.038 on eight recipes). For Mochi, exact-row pilots on two of nine recipes forecast 0.641 and 0.580 on all SFT sets against 0.627 and 0.575 measured, by per-set errors of opposite sign, with the forecast 0.40 high on finance. Three held-out sets carry 87% of the difference between Snowball's pilots and 82% between Mochi's, and in finance and interactive agent about 65% of the scored tokens repeat passages in a Mochi pilot's training rows. The [verdict entry](#2026-12-16-0530-utc---verdict-what-the-ladder-can-decide-and-what-the-pilot-metric-rewards) and the [final decision](#final-decision) hold the conclusion. The [exact-row entry](#2026-12-15-2330-utc---exact-row-pilots), the [identical-update entry](#2026-12-16-0045-utc---identical-update-pilots) and the [Mochiko exact-row entry](#2026-12-16-0420-utc---mochiko-exact-row-pilots) hold the results behind it.

## Terms

- **Recipe.** One choice of supervised fine-tuning (SFT) settings: the optimizer of the expert banks (the per-expert weights of the mixture-of-experts layers), the learning rates, and the share of pre-training data replayed beside the SFT data. [#125](https://github.com/marin-community/marin-logbooks/issues/125) numbers Snowball's recipes S1 to S35 and Mochi's M1 to M9. The base optimizer is Muon-H: [Muon](https://kellerjordan.github.io/posts/muon/) orthogonalizes each weight matrix's momentum update, and the H variant takes a norm-preserving step. "Adam banks" means the expert banks are trained with Adam. "At 10x" means a learning-rate multiplier of 10 on the named weights, relative to the recipe's base rate.
- **SFT budget.** The number of training tokens in a model's full SFT run. A pilot uses a share of it.
- **Pilot.** A short SFT run from the pre-trained checkpoint with a fresh optimizer state. A Snowball pilot is 150 updates of 32 training sequences of 262,144 tokens. A training sequence is called a row here, so a Snowball pilot reads 4,800 rows. A Mochi pilot is 1,000 updates of 32 rows.
- **Loss ratio.** Held-out SFT loss after the run divided by the same loss before it. The held-out documents are 8 sequences from each of 10 sources plus a pooled set from the smaller sources, 11 sets in all. Lower is better.
- **All SFT sets.** The token-weighted loss over all 11 held-out sets.
- **Without identity-data.** The loss ratio of the unweighted mean loss over the 9 source sets other than `identity-data`, a set of conversations about the model's own identity. It also leaves out the pooled set. identity-data holds 9.4% of the held-out tokens and 23% to 40% of the held-out loss.
- **Ladder and rung.** A ladder is a set of small models pre-trained the way the large model was, and each model is a rung. Snowflake (hidden widths 512, 768 and 1024) is the ladder for Marin 67B-A2B "Snowball" (hidden width 2560). Mochiko (512, 768, 1024 and 1536) is the ladder for Marin "Mochi" 535B-A23B (hidden width 6144).
- **Forecast.** A power law of the loss ratio in hidden width, fitted over the rungs and read at the large model's width.
- **In-ladder check.** The same fit over all rungs but the widest, read at the widest rung and compared with that rung's measured ratio. It needs no large run.
- **The guess.** Predicting each recipe as the average of the other measured recipes. It needs no ladder, and a forecast has to beat it.
- **Set aside.** The ladder gives no forecast for a recipe when one of its rungs ends above its starting loss (a loss ratio above 1). The rule uses only ladder measurements. We introduced it with the same-count pilots on 2026-12-15, after S23 and S27 ended above their starting loss on rungs, and applied it unchanged to the exact-row pilots. It does not apply to the short pilots, where the narrowest rungs often end above 1 after 10 to 13 updates. Results are also given for all 21 recipes.
- **√8 rule.** Dividing the learning rate by √8 when an update holds 8 times fewer rows (4 in place of 32), the square-root scaling rule for adaptive optimizers ([Malladi et al., 2022](https://arxiv.org/abs/2205.10287)).
- **Mochi rule, 10.05 mix.** The Mochi rule sets both SFT learning rates to 1% of a model's peak pre-training Muon rate. The 10.05 mix is the SFT data mix dated 10.05 that the full SFT runs use.

## Question and decision criteria

- Goal and why it matters: decide how far a ladder forecast can replace a large-scale SFT arm when screening recipes. One Snowball pilot costs about 160 H100-hours and a Mochi pilot far more. A ladder forecast of a Snowball recipe costs 6 to 32 H100-hours.
- Baseline and alternatives: the comparison point is the guess. Its mean absolute error is 0.064 on Snowball's 19 recipes and 0.026 on Mochi's nine. The alternatives are pilot designs for the rungs: short pilots sized as a share of each rung's SFT budget, same-count pilots (the large pilot's row count), exact-row pilots (the large pilot's own rows) and identical-update pilots (the large pilot's rows and update size).
- Evidence needed to choose: per-recipe forecast against the measured loss ratio, summarized as mean error, mean absolute error against the guess, and rank correlation. A design also has to pass the ladder's own check, which forecasts the widest rung from the rungs below it.
- Constraints and unresolved questions: no calibration on large runs. A line fitted on the large model's results made the first forecasts match, and a new architecture has no such results, so on 2026-12-14 calibration was ruled out as a method and treated as a defect to debug. Snowflake runs have one seed per rung since 2026-12-15. The six 500-update Snowball recipes and seven of Mochi's nine recipes, the full Mochi SFT among them, have short-pilot forecasts only, with no same-count or exact-row runs.

## Baseline

- Date: 2026-12-14.
- Published source revision: Mochiko launcher at [`15e55bdda9`](https://github.com/marin-community/marin-logbooks/commit/15e55bdda9) on `dml/125-ladder-forecast-m25data`; Snowflake launcher at [`59bc10009f`](https://github.com/marin-community/marin-logbooks/commit/59bc10009f50f1c0376ea196db19a69343d68d28) on `dml/125-ladder-forecast-sf-constant-lr`. These are the branch heads when the runs were submitted. Each job's Iris bundle is the exact snapshot.
- Configuration, command, and external inputs: short pilots. Each rung runs the same share of its own SFT budget that the large run takes of the large model's. The update is the rung's own: 4 rows for Snowflake, and 16 to 24 for Mochiko, scaled down from Mochi's 32 to 64 in proportion to the rung's full-SFT update. The learning rate is held constant, as in the large pilots. Mochiko: `python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft --size d<W> --steps <N> --data-seed <seed> --lr-multiplier <M> --adam-muon-ratio 0.2308 --optimizer-state fresh --sequences-per-update 16 ...`, N = 10 / 29 / 76 / 227 for the 1,000-update pilots. Snowflake: `python -m experiments.grug_sft.snowflake_pivot --arm control --width <W> --steps <N> --seed <seed> --recipe cold --learning-rate <rate> ...`, N = 13 / 38 / 93 for the 150-update pilots. Version `2026.12.14.1`, three seeds. Replay comes from the catalog the large runs used, `experiments/post_training/snowball_sft_data/`.
- Environment and hardware when relevant: 8×H100 nodes on CoreWeave `cw-rno2a` and `cw-us-east-02a`, submitted through Iris cluster `marin`.
- Result and evidence: the forecast orders recipes and misses the level. Snowball: 0.18 too high on all SFT sets (19 recipes of 150 updates, fit read at width 2560). Mochi: mean absolute error 0.047 on nine recipes with rank correlation 0.97. A line fitted on the large runs, leaving one recipe out, lowers the error to 0.029 (Snowball, 27 recipes, fit read at width 4096) and 0.005 (Mochi, 9 recipes). Fit script: [`v3_fit.py`](../../scratch_lf125_analysis/v3_fit.py).
- Limitations: the calibrated numbers need the large runs they forecast.

## Entries

### 2026-12-12 07:00 UTC - First ladder runs

**The first runs did not match the large runs' share of the SFT budget, update size or schedule, and their forecasts were not usable.** This entry was written on 2026-12-15 from the launch files, the commits and the scores.

- **Mochiko.** Recipes M2 to M9 ran at 32% of each rung's SFT budget. Mochi's pilots are 2.6% of its budget (M9: 7.9%). The runs also used the full-SFT update size. Rank correlation with Mochi was 0.30 and every forecast read low, by 0.12 on average. M8's long-context rows were 0.81% of draws where Mochi used 3.24%.
- **Snowflake.** The runs decayed the learning rate to 0.1x over each run, where Snowball held its peak. They also ran 2.3x Snowball's budget share and drew replay with no extra weight on long documents. The uncalibrated mean absolute error was 0.090 (27 recipes, fit read at width 4096, the width in use until 2026-12-15).
- **Mixture fixes.** Levanter split each replay component's weight across length buckets and rounded the pieces down, so one d512 check drew 7% replay against 20% planned. Exact per-bucket counts ([`1a2a63afba`](https://github.com/marin-community/marin-logbooks/commit/1a2a63afba)) changed losses by 0.004 or less. Long d1536 runs crashed on a mixture block larger than 2^16 sequences until the run was split into equal blocks ([`702a7bca85`](https://github.com/marin-community/marin-logbooks/commit/702a7bca85)).
- **A loss-floor fit** with a budget correction brought these Mochiko runs to a mean error of 0.029. It did not carry over to the matched runs below (0.081 against 0.047 for the plain ratio fit), because the sign of the fit's bias changes with budget. It was dropped.

#### Record

- Question or hypothesis and reason for trying it: can a ladder rerun of each scored large-scale recipe forecast the large model's loss ratio?
- Published source revision: Mochiko launcher [`702ebd32b1`](https://github.com/marin-community/marin-logbooks/commit/702ebd32b1990ceae530497be1149ecc1552855e) (`codex/125-ladder-forecast-m25knobs`); Snowflake launcher [`55367f5732`](https://github.com/marin-community/marin-logbooks/commit/55367f573248ebe966e4a5d6edd3edaf036a736e) (`codex/125-ladder-forecast-sfknobs`).
- Command or material configuration: [analysis/m25_recipes.sh](analysis/m25_recipes.sh), [analysis/m25_run.sh](analysis/m25_run.sh) and [analysis/m25_pilot.sh](analysis/m25_pilot.sh).
- External inputs and artifact references: the tokenized Harrier store `s3://marin-us-east-02a/marin/datakit/store_4d2e363d` supplied replay. It no longer exists in that bucket (found 2026-12-14 04:30 UTC). A copy survives at `s3://marin-us-east-08a/marin/datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16/2026.08.18`.
- Environment and hardware when relevant: 8×H100 nodes on `cw-rno2a`.
- Result, including failure or restart: superseded by the matched short pilots on 2026-12-14.
- Evidence: [figures/m1_pilot.png](figures/m1_pilot.png) for the M1 budget scan; the fit comparison is [`methods.py`](../../scratch_lf125_analysis/methods.py) and [`floor_fit.py`](../../scratch_lf125_analysis/floor_fit.py).

### 2026-12-14 23:30 UTC - Matched short pilots and the calibrated forecast

**Running each rung at the large run's share of the SFT budget, with a proportionally scaled update and a constant learning rate, fixed Mochi's ordering (rank correlation 0.30 to 0.97) and left both levels off.** These are the runs described under Baseline.

![Mochiko short-pilot forecast against Mochi measured, on all SFT sets and without identity-data](figures/mochi_short_pilot_forecast.png)

| Recipe | Change | Rung ratios, all sets (d512 / d768 / d1024 / d1536) | Forecast | Measured | Error | Forecast, no identity-data | Measured | Error |
|---|---|---|---:|---:|---:|---:|---:|---:|
| M1 | Full 10.05 SFT at the Mochi rule | 0.825 / 0.742 / 0.675 / 0.648 | 0.463 | 0.506 | -0.043 | — | — | — |
| M2 | Adam banks, 20% replay | 1.007 / 0.905 / 0.897 / 0.803 | 0.618 | 0.575 | +0.043 | 0.796 | 0.667 | +0.129 |
| M3 | Adam banks, 10% replay | 1.004 / 0.903 / 0.893 / 0.786 | 0.594 | 0.561 | +0.033 | 0.793 | 0.658 | +0.135 |
| M4 | Adam banks, 5% replay | 1.003 / 0.903 / 0.893 / 0.781 | 0.588 | 0.565 | +0.023 | 0.790 | 0.654 | +0.136 |
| M5 | Muon-H banks at 1x (control) | 1.055 / 1.011 / 1.018 / 0.885 | 0.742 | 0.627 | +0.115 | 0.876 | 0.749 | +0.127 |
| M6 | Muon-H banks at 10x | 1.035 / 0.949 / 0.907 / 0.805 | 0.596 | 0.568 | +0.028 | — | — | — |
| M7 | Muon-H banks at 100x | 0.935 / 0.875 / 0.862 / 0.794 | 0.657 | 0.590 | +0.067 | 0.772 | 0.660 | +0.112 |
| M8 | Adam banks plus long-context rows | 1.007 / 0.905 / 0.897 / 0.801 | 0.616 | 0.582 | +0.034 | 0.797 | 0.666 | +0.131 |
| M9 | 12-08 cleaned mix, Muon-H banks at 10x | 0.890 / 0.806 / 0.721 / 0.700 | 0.497 | 0.536 | -0.039 | — | — | — |

- **Mochi, all SFT sets.** Mean error +0.029, mean absolute error 0.047, rank correlation 0.97. Guessing the average gives 0.026, so the level is worse than a guess. The seven pilots at 2.6% of the budget (M2 to M8) read 0.05 too high. M9 (7.9% of the budget) and M1 (the full budget) read 0.04 too low.
- **Mochi, without identity-data.** Six recipes have per-set Mochi scores. Their forecasts are 0.13 too high with rank correlation 0.77, and a line fitted between forecast and measured has slope 0.97, so the error is close to a constant offset.
- **Snowball.** The forecast is 0.18 too high on all SFT sets, with rank correlation 0.81 on the 19 recipes of 150 updates (fit read at width 2560). At the width in use at the time, 4096, these reruns moved Snowball's uncalibrated mean absolute error over 27 recipes from 0.090 to 0.113.
- **Calibration.** A line fitted on the measured large runs, leaving one recipe out, gives 0.005 for Mochi (guess 0.026) and 0.029 for Snowball (guess 0.071 on 27 recipes). Among five close Mochi recipes the calibrated error is 0.005 and the guess gives 0.008.
- **Rungs.** For Mochi the widest rung alone ranks worse than the fit: rank correlation 0.82 with d1536 alone and 0.97 with all four rungs.

#### What this does not show

- **The level without large runs.** The calibration line needs the measurements it forecasts. A model with no large runs cannot have one.
- **Full-length SFT.** 35 of the 36 large runs are pilots of 0.4% to 8% of the SFT budget.
- **Snowflake d1024 for Adam-type recipes.** Those runs need 87 to 126 GiB per GPU and do not fit an H100 node. The 16 Muon-H-bank recipes fit on one H100 node with the global gradient clip off ([`ff105a6da1`](https://github.com/marin-community/marin-logbooks/commit/ff105a6da19203bb9a16ec80ea12d6f42b65d95f)).

#### Record

- Question or hypothesis and reason for trying it: the first runs differed from the large runs in budget share, update size and schedule. Do matched runs forecast the large model?
- Published source revision: as in the baseline.
- Command or material configuration: as in the baseline. 108 Mochiko runs (M1 to M9, four rungs, three seeds) and 162 Snowflake runs (27 recipes, d512 and d768, three seeds), version `2026.12.14.1`; 48 Snowflake d1024 runs (16 recipes, three seeds), version `2026.12.14.2`.
- External inputs and artifact references: per-run held-out scores under `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fladder-forecast-125%2F)), read by [`scratch_lf125_dump.py`](../../scratch_lf125_analysis/scratch_lf125_dump.py). Snowball's per-set scores are in marin#11783, marin#11858, marin#12610 and marin#12677. Mochi's per-set scores are the `sftval-mochi-*` runs in W&B project `marin_moe_sft`.
- Environment and hardware when relevant: 8×H100 nodes on `cw-rno2a` (production priority) and `cw-us-east-02a` (interactive priority).
- Result, including failure or restart: all runs trained and were scored. The deleted Harrier store stopped every ladder run on 2026-12-14 until replay moved to the Snowball catalog ([`15e55bdda9`](https://github.com/marin-community/marin-logbooks/commit/15e55bdda9), [`4e8d220f9f`](https://github.com/marin-community/marin-logbooks/commit/4e8d220f9f0d988e6c59bcc783391da542b9f480)).
- Evidence: [`v3_fit.py`](../../scratch_lf125_analysis/v3_fit.py), [`review_checks.py`](../../scratch_lf125_analysis/review_checks.py), [`debug_identity_mochi.py`](../../scratch_lf125_analysis/debug_identity_mochi.py); the Mochi figure is drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py) from [analysis/forecast_tables.json](analysis/forecast_tables.json).
- Decision and next action: calibration was ruled out as a method on 2026-12-14. Find what the line was absorbing.

### 2026-12-15 02:30 UTC - What the calibration line was absorbing

**The calibration line was absorbing four mismatches between the rungs' pilots and Snowball's. The power-law fit passes the in-ladder check, which extrapolates 1.3 to 1.5 times in width where the forecast extrapolates 2.5 to 4 times.**

| Mismatch | Short pilots | Snowball | Effect on the forecast |
|---|---|---|---|
| Target width | fit read at 4096 | hidden width 2560 | reading at 2560 raises the mean error from +0.12 to +0.17 |
| identity-data | 2 to 6 rows from the pooled small sources, of which identity-data is 1.6% | 0 to 3 identity-data rows drawn, loss on that set roughly halves | leaving the set out cuts the mean error to +0.06 |
| Learning rate | √8 rule applied twice | 2e-5 on a 32-row update | every rung ran at 1/2.83 of the intended rate |
| Row count | 52 to 372 rows from 6 to 46 sources | 4,800 rows from about 120 sources | the rungs never train on most held-out sources |

- **Width.** `SNOWBALL_HIDDEN_DIM` is 2560. Every Snowball forecast before this entry was read at 4096. The fitted ratio falls as width grows, so the corrected forecast is higher.
- **identity-data.** At Snowball, about two-thirds of the control recipe's drop in SFT loss comes from this one set: its loss falls from 3.89 to 1.95, and the other ten sets go from 0.62 to 0.51. On the rungs the loss on this set rose under the control recipe (4.03 to 4.94 at d512).
- **The ladder's own check.** Without identity-data, each ladder forecasts its own widest rung from the rungs below. A line fitted between forecast and measured has slope 1.04 on Mochiko (0.60 with identity-data) and 1.13 on Snowflake. What remains at the large model is close to a constant offset: +0.06 for Snowball and +0.13 for Mochi.
- **Learning rate.** The short pilots ran at 0.4x each rung's planned rate. The planned rate already carried √(4/256), and Snowball's 0.4 was its own correction for a 32-row update. Moved left by 2.83, the ladder's curve of loss ratio against Muon-H learning-rate multiplier (S1, S20 to S23) lies within 0.02 of Snowball's up to a multiplier of 10.
- **Corrected-rate rerun.** 81 Snowflake short pilots at the corrected rate, one seed. Without identity-data the mean error over 25 recipes goes from +0.057 to +0.052 (fit read at width 2560). The nine Muon-H 1x recipes go from +0.077 to +0.017 (S6 to S8 within 0.002). With Muon-H banks at 300x and Muon-H on all weights at 100x (S19, S23), d512 and d768 end above their starting loss, and the rank correlation falls from 0.96 to 0.68. The rungs differ from Snowball in update size and in width, and this rerun does not separate the two.
- **Per held-out set.** On seven of ten source sets the corrected-rate forecast has mean error −0.013 and mean absolute error 0.036. identity-data, interactive agent and finance read 0.15 too high on average. The short pilots draw 0, 0 and at most 12 rows from those three sources, and a Snowball pilot draws up to 3, 20 and 150. The three sets were picked after seeing the misses.
- **Mochi.** The Mochiko short pilots trained and scored at a 65,536-token context where Mochi uses 262,144. Per held-out set, Mochi's starting loss is 17% to 48% above the value the rungs' starting losses extrapolate to at width 6144.

#### Record

- Question or hypothesis and reason for trying it: a forecast that needs a slope and offset fitted on the large model has a defect. What is it?
- Published source revision: analysis at [`857696c4ea`](https://github.com/marin-community/marin-logbooks/commit/857696c4ea) and [`7dd58c9b43`](https://github.com/marin-community/marin-logbooks/commit/7dd58c9b43); Snowflake launcher at [`f03b89a008`](https://github.com/marin-community/marin-logbooks/commit/f03b89a0086f2103df059cbc9f013aa210f55f73).
- Command or material configuration: corrected-rate reruns `python -m experiments.grug_sft.snowflake_pivot --arm control --width <W> --steps <13|38|93> --seed 0 --recipe cold --learning-rate <2.83x the earlier rate> ...`, run ids `lf125-s<N>-d<W>-u<steps>-s0-v4`, version `2026.12.15.2`. Adam-type d1024 runs add `--gpu-node GB200 --gpu-nodes 1 --context-axis-size 1 --expert-axis-size 4`.
- External inputs and artifact references: scores in `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval-snowflake/`.
- Environment and hardware when relevant: 8×H100 nodes on `cw-us-east-02a` (interactive priority); 11 Adam-type d1024 runs on one GB200 node each on `cw-us-east-08a` (interactive priority).
- Result, including failure or restart: 81 runs trained and were scored.
- Evidence: [`debug_bias.py`](../../scratch_lf125_analysis/debug_bias.py), [`debug_identity.py`](../../scratch_lf125_analysis/debug_identity.py), [`debug_abs.py`](../../scratch_lf125_analysis/debug_abs.py), [`debug_v4.py`](../../scratch_lf125_analysis/debug_v4.py).
- Decision and next action: give each rung a pilot with Snowball's row count.

### 2026-12-15 07:00 UTC - Same-count pilots forecast Snowball with nothing fitted on it

**With each rung trained on 4,800 rows at Snowball's learning rate scaled for a smaller update, the forecast's mean absolute error is 0.043 on 19 of 21 recipes, against 0.064 for guessing the average. On all 21 it is 0.057 against 0.072. Nothing is fitted on Snowball.**

![Same-count ladder forecast against Snowball measured, all SFT sets and without identity-data](figures/same_count_forecast.png)

#### Setup

A same-count pilot gives each rung Snowball's row count: 4,800 rows split across sources by their share of the Snowflake SFT mix. Sources too small for a whole row are pooled into one group, and the group's rows are drawn at random from its members. A 32-row update does not fit on an 8-GPU H100 node at these widths (98, 129 and 182 GiB per GPU at d512, d768 and d1024). Each rung instead takes 1,200 updates of 4 rows at Snowball's 2e-5 divided by √8 (the √8 rule). The rule was not tested on its own. The fit is read at width 2560.

The runs cover the 21 Snowball recipes of 150 updates among S1 to S27, which share a checkpoint and data sources. Four recipes ran first (S1, S9, S18, S22):

![Forecasts for four recipes from short pilots and the same-count pilot against Snowball measured](figures/row_count_ablation.png)

On those four, the mean error on all SFT sets falls from +0.17 for either short pilot to +0.026. For S9 (Adam banks), interactive agent goes from 0.26 too high to 0.05 too low once the rungs draw 20 of its rows, and finance from 0.26 to 0.14 too high.

#### Results

| Forecast of Snowball, no calibration | Recipes | Mean error | Mean abs. error | Rank correlation |
|---|---:|---:|---:|---:|
| Same-count pilot, all SFT sets | 19 | +0.022 | 0.043 | 0.68 |
| Same-count pilot, without identity-data | 18 | −0.031 | 0.031 | 0.88 |
| Short pilot, all SFT sets | 19 | +0.176 | 0.176 | 0.81 |
| Short pilot, without identity-data | 18 | +0.068 | 0.068 | 0.96 |
| Guessing the average of the other recipes, all SFT sets | 19 | | 0.064 | |
| Guessing the average, without identity-data | 18 | | 0.055 | |

- **The ladder's own checks.** The ladder forecasts its widest rung from the two below with a mean absolute error of 0.008. It sets two recipes aside because a rung ends above its starting loss. S23 (Muon-H on all weights at 100x) ends 39% above at d768. S27 (BF16 weights) ends above on every rung, with ratios of 1.03 to 1.07. Their forecasts are off by 0.14 and 0.24.
- **Without identity-data no forecast reads high.** 17 of 18 read low, by up to 0.128 (S16, Adam banks at 10x), and S11 matches.
- **identity-data.** On that set alone the mean absolute error is 0.10. identity-data is one of the pooled sources, so a same-count run draws its rows by chance, and the draw changes with the replay share (table below). The errors follow the mismatch with Snowball's draw. S9, S14 and S24 drew one identity-data row on the rungs where their Snowball pilots drew two or three, and they read 0.21 to 0.24 too high on that set. S11 drew three on the rungs where its Snowball pilot drew none, and it reads 0.29 too low. One of S11's three rows is among the 8 identity-data rows held out for scoring.

| Replay share | Recipes | identity-data rows, same-count rungs | identity-data rows, Snowball pilot |
|---|---|---:|---:|
| 0% | S11 | 3 (one held out for scoring) | 0 |
| 5% | S2 | 2 | 3 |
| 10% | S3, S10 | 3 | 1 |
| 20% | S1, S9, S14 to S25, S27 | 1 | 3 with seed 0, 2 with seed 2 |
| 40% | S4 | 4 | 1 |
| 60% | S5 | 0 | 0 |

- **Close recipes.** Among the 11 recipes Snowball measured below 0.60, the mean absolute error is 0.047 and guessing their average gives 0.020.
- **Ranking and cost.** Same-count pilots rank the recipes at 0.68 on all sets and 0.88 without identity-data. The first short pilots rank them at 0.81 and 0.96, with three seeds per rung and a learning rate 2.83 times below the intended one. Short pilots at the corrected rate, with one seed, rank them at 0.53 and 0.73. One seed of a short-pilot forecast costs about 5.7 H100-hours, and a same-count forecast costs 32 (49, 71 and 119 minutes on 8 H100 GPUs for the three rungs).

| Recipe | Change from the control | Replay | Rung ratios, all sets (d512 / d768 / d1024) | Forecast | Measured | Error | Forecast, no identity-data | Measured | Error |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| S1 | Muon-H banks (control) | 20% | 0.892 / 0.848 / 0.818 | 0.730 | 0.694 | +0.037 | 0.820 | 0.849 | -0.029 |
| S2 | Muon-H banks | 5% | 0.887 / 0.840 / 0.813 | 0.723 | 0.679 | +0.044 | 0.814 | 0.843 | -0.029 |
| S3 | Muon-H banks | 10% | 0.887 / 0.841 / 0.802 | 0.704 | 0.710 | -0.006 | 0.816 | 0.846 | -0.030 |
| S4 | Muon-H banks | 40% | 0.893 / 0.845 / 0.810 | 0.712 | 0.717 | -0.005 | 0.829 | 0.856 | -0.027 |
| S5 | Muon-H banks | 60% | 0.909 / 0.864 / 0.846 | 0.764 | 0.746 | +0.019 | 0.839 | 0.864 | -0.025 |
| S9 | Adam banks | 20% | 0.794 / 0.745 / 0.718 | 0.626 | 0.535 | +0.091 | 0.718 | 0.731 | -0.013 |
| S10 | Adam banks | 10% | 0.766 / 0.703 / 0.666 | 0.552 | 0.544 | +0.008 | 0.710 | 0.720 | -0.010 |
| S11 | Adam banks | 0% | 0.763 / 0.703 / 0.663 | 0.550 | 0.639 | -0.088 | 0.700 | 0.700 | +0.000 |
| S14 | Adam banks at 0.3x | 20% | 0.838 / 0.789 / 0.765 | 0.675 | 0.577 | +0.098 | 0.751 | 0.759 | -0.009 |
| S15 | Adam banks at 3x | 20% | 0.749 / 0.700 / 0.673 | 0.584 | 0.548 | +0.035 | 0.695 | 0.734 | -0.039 |
| S16 | Adam banks at 10x | 20% | 0.708 / 0.668 / 0.648 | 0.576 | 0.625 | -0.049 | 0.710 | 0.837 | -0.128 |
| S17 | Muon-H banks at 10x | 20% | 0.809 / 0.760 / 0.722 | 0.622 | 0.574 | +0.047 | 0.735 | 0.750 | -0.015 |
| S18 | Muon-H banks at 100x | 20% | 0.688 / 0.652 / 0.614 | 0.531 | 0.534 | -0.003 | 0.666 | 0.700 | -0.034 |
| S19 | Muon-H banks at 300x | 20% | 0.666 / 0.643 / 0.618 | 0.562 | 0.584 | -0.022 | 0.717 | 0.776 | -0.059 |
| S20 | Muon-H on all weights at 3x | 20% | 0.840 / 0.800 / 0.765 | 0.679 | 0.629 | +0.050 | 0.771 | 0.797 | -0.025 |
| S21 | Muon-H on all weights at 10x | 20% | 0.782 / 0.751 / 0.704 | 0.620 | 0.562 | +0.057 | 0.740 | 0.741 | -0.001 |
| S22 | Muon-H on all weights at 30x | 20% | 0.771 / 0.704 / 0.652 | 0.525 | 0.545 | -0.020 | 0.652 | 0.710 | -0.058 |
| S23 (set aside) | Muon-H on all weights at 100x | 20% | 0.875 / 1.387 / 0.686 | 0.686 | 0.550 | +0.136 | 0.912 | 0.744 | +0.168 |
| S24 | Adam on all weights | 20% | 0.788 / 0.748 / 0.706 | 0.614 | 0.531 | +0.083 | 0.714 | 0.743 | -0.030 |
| S25 | RMSProp-style banks | 20% | 0.798 / 0.748 / 0.720 | 0.628 | 0.580 | +0.048 | 0.720 | — | — |
| S27 (set aside) | Muon-H banks, BF16 weights | 20% | 1.059 / 1.034 / 1.071 | 1.069 | 0.826 | +0.243 | 0.993 | 0.926 | +0.068 |

The measured value for S1 and S9 is the mean of their two Snowball pilots. S25's per-set Snowball score had not been found when these numbers were computed; the exact-row entry includes it.

#### What this does not show

- **One seed per rung.** The seed-to-seed spread of a same-count forecast has not been measured. For Snowflake's short pilots the standard deviation of a forecast across three seeds had a median of 0.013 (0.002 to 0.064 by recipe).
- **The √8 rule is assumed.** The forecasts without identity-data read 0.03 low, which an effective rate slightly too high would produce.
- **identity-data rows.** The rungs' identity-data rows are a chance draw that matches Snowball's count for one recipe of 21 (S5).
- **Held-out rows in training.** The same-count mix does not exclude the rows held out for scoring. A check of identity-data found one held-out row among S11's training rows. The other ten sets were not checked. The exact-row pilots exclude every held-out row, and their ratios on the nine other sets are within 0.005 of the same-count runs on 58 of 63 runs.
- **Rows and updates change together.** A same-count pilot takes 13 to 92 times more updates than a short pilot and no longer matches the large pilot's share of the SFT budget. These runs do not separate the number of sources covered from the number of updates.
- **Close recipes.** The 11 recipes below 0.60 span 0.53 to 0.58 at Snowball, and the forecast does not order them.
- **Longer runs.** The six 500-update recipes (16,000 rows, about 105 H100-hours each on the ladder) and S28 to S35 were not run.

#### Record

- Question or hypothesis and reason for trying it: the short pilots draw 52 to 372 rows from 6 to 46 sources. Does a rung trained on Snowball's row count forecast Snowball without a fitted line?
- Published source revision: Snowflake launcher at [`f03b89a008`](https://github.com/marin-community/marin-logbooks/commit/f03b89a0086f2103df059cbc9f013aa210f55f73) on `dml/125-ladder-forecast-sf-constant-lr`; analysis at [`06b8c49fb6`](https://github.com/marin-community/marin-logbooks/commit/06b8c49fb6).
- Command or material configuration: `python -m experiments.grug_sft.snowflake_pivot --arm control --width <W> --steps 1200 --seed 0 --wandb-project ladder-forecast-125 --version 2026.12.15.2 --recipe cold --learning-rate 7.07e-6 --tag=-lf125-s<N>-ex1200 --bank-optimizer <muonh|adam|rmsprop> --replay-fraction <share> --run`, plus `--bank-lr-multiplier`, `--muonh-lr-multiplier`, `--optimizer-family adam` or `--param-dtype bfloat16` for the recipe. Run ids `lf125-s<N>-d<W>-ex1200-s0`; 63 runs.
- External inputs and artifact references: checkpoints under `s3://marin-us-east-02a/marin/users/dml/snowflake-lr-sweep/d<W>/`; scores `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval-snowflake/s<N>-d<W>-ex1200-s0.csv`; held-out documents `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/heldout/docs_snowball_heldout_262k.jsonl`.
- Environment and hardware when relevant: one 8×H100 node per run on `cw-rno2a` (production priority) and `cw-us-east-02a` (interactive priority); the width-1024 rung of the 8 Adam-type recipes on one GB200 node each on `cw-us-east-08a` (interactive priority).
- Result, including failure or restart: 63 runs trained and were scored. The first attempt, Snowball's exact 150 updates of 32 rows on 8 nodes, ran out of memory at every width.
- Evidence: [`debug_ex_all.py`](../../scratch_lf125_analysis/debug_ex_all.py); per-recipe numbers in [analysis/forecast_tables.json](analysis/forecast_tables.json) (`same_count`); figures drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py). The identity-data rows each run drew come from Iris job `/dml/lf125-rowcheck-samecount` (2026-12-15 23:39 UTC), which rebuilds each run's training mixture and matches the pooled rows against identity-data by token hash: [`check_same_count_rows.py`](https://github.com/marin-community/marin-logbooks/blob/fa9b42a228dc13ac217d59dfb4b2f4b8a17c8702/scratch_lrsweep/check_same_count_rows.py), output in [analysis/same_count_identity_rows.json](analysis/same_count_identity_rows.json).
- Decision and next action: use full-length pilots for the level. Two follow-ups test the remaining gaps: the rows drawn and the √8 rule.

### 2026-12-15 23:30 UTC - Exact-row pilots

**Reading each Snowball pilot's own rows lowers the forecast's mean absolute error from 0.047 to 0.038 on 20 of 21 recipes and raises its rank correlation from 0.65 to 0.82. The gain comes from identity-data. The other nine sets do not move.**

Snowball's loss on identity-data follows the number of identity-data rows its pilot happened to draw:

![Snowball identity-data loss ratio against identity-data rows drawn](figures/snowball_identity_rows.png)

A pilot that drew no identity-data row ends near 0.60 on that set, whichever optimizer trains the banks. With Muon-H banks the ratio is 0.55 after one row, 0.52 after two and 0.47 to 0.48 after three. Pilots with different replay shares and the same number of rows end close together: S3 and S4 (10% and 40% replay, one row) at 0.552 and 0.549, and S1 with seed 0 and S2 (20% and 5%, three rows) at 0.481 and 0.471. With Adam banks, S10's pilot drew one row and ended at 0.33, where S11's pilot drew none and ended at 0.59. Those two also differ in replay share (10% and 0%).

#### Setup

Snowball's data loader lays out 64,000 rows at a time. Each source gets a fixed number of those slots, and the slots are shuffled with the run's seed. A pilot reads the first 4,800. The launcher option `--data-draw snowball-pilot` gives a rung its Snowball pilot's data configuration: the same catalog in the same source order (377 sources), the same per-share slot counts, block size and seed. The configuration also carries Snowball's held-out carve-outs, so no held-out row can be drawn. Everything else matches the same-count pilots: 1,200 updates of 4 rows at 2e-5 divided by √8.

The draw was checked against the pilots' own code, recovered from the Iris bundle of a pilot job. For five (replay share, seed) cases the order of all 4,800 rows matches and every sampled row is identical token for token. The 295 training identity-data rows share nothing with the 8 held-out ones. One difference remains: the ladder trainer masks the loss on each document's last token and the pilots' trainer does not.

The pilot seeds are not all 0. Seed 0: S1, S2 to S5, S9, S10, S11, S24, S27. Seed 2: second pilots of S1 and S9, S14 to S23, S25. So the batch is 23 Snowball pilots on three rungs, 69 runs. Each forecast is compared with the pilot of the same seed, and S1 and S9 average their two pilots.

#### Results

![Exact-row ladder forecast against Snowball measured, all SFT sets and without identity-data](figures/exact_row_forecast.png)

| Forecast of Snowball, no calibration | Recipes | Mean error | Mean abs. error | Rank correlation | Guessing the average |
|---|---:|---:|---:|---:|---:|
| Exact-row pilot, all SFT sets | 20 | +0.010 | 0.038 | 0.82 | 0.063 |
| Same-count pilot, all SFT sets | 20 | +0.028 | 0.047 | 0.65 | 0.063 |
| Exact-row pilot, without identity-data | 20 | −0.040 | 0.040 | 0.80 | 0.051 |
| Same-count pilot, without identity-data | 20 | −0.022 | 0.039 | 0.77 | 0.051 |
| Exact-row pilot, identity-data alone | 20 | +0.028 | 0.068 | 0.81 | 0.095 |
| Same-count pilot, identity-data alone | 20 | +0.042 | 0.098 | 0.50 | 0.095 |

Both designs are scored on the same 20 recipes here: every recipe but S27, the one recipe where an exact-row rung ends above its starting loss. The same-count entry reports 19 recipes because that design also set S23 aside. On all 21 recipes the exact-row mean absolute error is 0.048 against 0.072 for the guess.

- **identity-data carries the gain.** On that set the mean absolute error falls from 0.098 to 0.068 and the rank correlation rises from 0.50 to 0.81. Per run, the identity-data ratio moved by a median of 0.06 against the same-count run and by up to 0.27. The mean ratio over the nine other sets moved by a median of 0.001 (63 runs, within 0.005 on 58).

![identity-data forecast error per Snowball pilot, same-count against exact-row](figures/exact_row_identity.png)

- **The rungs still learn identity-data less than Snowball.** 16 of 22 identity-data forecasts read high. The Adam-bank recipes are the largest: S10's forecast for that set is 0.53 and Snowball measured 0.33 after drawing one row; S14 is 0.52 against 0.35.
- **S23 is the largest miss and the ladder's own check catches it.** With these rows no S23 rung ends above its starting loss, so the starting-loss rule keeps it. Its rungs end at 0.97, 0.65 and 0.69, and the forecast is 0.15 too low on all sets and 0.23 too low without identity-data. The in-ladder check (d1024 forecast from d512 and d768) misses S23 by 0.195. The next largest misses are 0.050 (S22) and 0.036 (S21), and the mean over the other 21 pilots is 0.010. A rule that sets aside a recipe whose in-ladder miss exceeds 0.1 removes S23 and no other recipe. We chose that threshold after seeing S23.
- **With S23 also set aside** (19 recipes): all SFT sets +0.019 mean error, 0.032 mean absolute error, rank correlation 0.84 (same-count on those 19: +0.022, 0.043, 0.68; guess 0.064). Without identity-data: −0.030, 0.030, 0.85 (same-count: −0.032, 0.032, 0.86; guess 0.052).
- **Close recipes.** Among the 12 recipes Snowball measured below 0.60 the mean absolute error is 0.045 and guessing their average gives 0.018.
- **Seed pairs.** S1 with seeds 0 and 2: +0.032 and +0.016. S9: +0.039 and +0.059.

| Recipe, pilot seed | Identity-data rows drawn | Rung ratios, all sets (d512 / d768 / d1024) | Forecast | Measured | Error | Forecast, no identity-data | Measured | Error | identity-data forecast | Measured | Error |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1, seed 0 | 3 | 0.890 / 0.844 / 0.812 | 0.719 | 0.687 | +0.032 | 0.821 | 0.850 | -0.029 | 0.543 | 0.480 | +0.062 |
| S1, seed 2 | 2 | 0.890 / 0.845 / 0.810 | 0.716 | 0.700 | +0.016 | 0.818 | 0.848 | -0.030 | 0.543 | 0.519 | +0.024 |
| S2, seed 0 | 3 | 0.883 / 0.833 / 0.795 | 0.693 | 0.679 | +0.014 | 0.808 | 0.843 | -0.035 | 0.491 | 0.471 | +0.021 |
| S3, seed 0 | 1 | 0.890 / 0.846 / 0.818 | 0.732 | 0.710 | +0.021 | 0.817 | 0.846 | -0.029 | 0.603 | 0.552 | +0.051 |
| S4, seed 0 | 1 | 0.897 / 0.852 / 0.828 | 0.743 | 0.717 | +0.026 | 0.829 | 0.856 | -0.027 | 0.600 | 0.549 | +0.051 |
| S5, seed 0 | 0 | 0.911 / 0.867 / 0.850 | 0.770 | 0.746 | +0.024 | 0.841 | 0.864 | -0.023 | 0.656 | 0.608 | +0.048 |
| S9, seed 0 | 3 | 0.782 / 0.721 / 0.689 | 0.582 | 0.542 | +0.039 | 0.719 | 0.731 | -0.012 | 0.357 | 0.307 | +0.051 |
| S9, seed 2 | 2 | 0.780 / 0.724 / 0.690 | 0.586 | 0.528 | +0.059 | 0.714 | 0.730 | -0.016 | 0.382 | 0.270 | +0.112 |
| S10, seed 0 | 1 | 0.791 / 0.746 / 0.718 | 0.631 | 0.544 | +0.087 | 0.709 | 0.720 | -0.010 | 0.528 | 0.326 | +0.202 |
| S11, seed 0 | 0 | 0.793 / 0.756 / 0.737 | 0.668 | 0.639 | +0.029 | 0.696 | 0.700 | -0.004 | 0.696 | 0.594 | +0.102 |
| S14, seed 2 | 2 | 0.831 / 0.779 / 0.750 | 0.653 | 0.577 | +0.076 | 0.749 | 0.759 | -0.010 | 0.516 | 0.353 | +0.164 |
| S15, seed 2 | 2 | 0.726 / 0.668 / 0.632 | 0.526 | 0.548 | -0.023 | 0.688 | 0.734 | -0.047 | 0.245 | 0.317 | -0.072 |
| S16, seed 2 | 2 | 0.673 / 0.650 / 0.631 | 0.579 | 0.625 | -0.046 | 0.704 | 0.837 | -0.133 | 0.403 | 0.359 | +0.044 |
| S17, seed 2 | 2 | 0.799 / 0.751 / 0.706 | 0.604 | 0.574 | +0.030 | 0.733 | 0.750 | -0.017 | 0.391 | 0.357 | +0.034 |
| S18, seed 2 | 2 | 0.655 / 0.619 / 0.586 | 0.507 | 0.534 | -0.027 | 0.672 | 0.700 | -0.028 | 0.221 | 0.330 | -0.110 |
| S19, seed 2 | 2 | 0.636 / 0.614 / 0.607 | 0.569 | 0.584 | -0.016 | 0.724 | 0.777 | -0.053 | 0.315 | 0.345 | -0.030 |
| S20, seed 2 | 2 | 0.835 / 0.793 / 0.751 | 0.658 | 0.630 | +0.028 | 0.771 | 0.797 | -0.025 | 0.478 | 0.427 | +0.051 |
| S21, seed 2 | 2 | 0.769 / 0.738 / 0.680 | 0.588 | 0.562 | +0.025 | 0.737 | 0.741 | -0.004 | 0.335 | 0.342 | -0.007 |
| S22, seed 2 | 2 | 0.717 / 0.691 / 0.623 | 0.530 | 0.545 | -0.015 | 0.695 | 0.710 | -0.014 | 0.244 | 0.345 | -0.101 |
| S23, seed 2 | 2 | 0.969 / 0.654 / 0.690 | 0.397 | 0.550 | -0.153 | 0.515 | 0.744 | -0.228 | 0.224 | 0.307 | -0.084 |
| S24, seed 0 | 3 | 0.765 / 0.716 / 0.666 | 0.560 | 0.531 | +0.029 | 0.726 | 0.743 | -0.017 | 0.280 | 0.259 | +0.021 |
| S25, seed 2 | 2 | 0.784 / 0.729 / 0.696 | 0.595 | 0.580 | +0.015 | 0.717 | 0.763 | -0.046 | 0.401 | 0.353 | +0.048 |
| S27, seed 0 (set aside) | 3 | 1.059 / 1.033 / 1.071 | 1.069 | 0.826 | +0.243 | 0.994 | 0.926 | +0.068 | 1.213 | 0.684 | +0.529 |

S25's per-set Snowball score was found among the per-seed score files, so the rows without identity-data now count it.

#### What this does not show

- **The update.** These runs still take 1,200 updates of 4 rows with the √8 rule. The next entry tests Snowball's own update.
- **A set-aside rule fixed in advance for S23.** The in-ladder threshold of 0.1 is post hoc. The 20-recipe rows of the table use only the starting-loss rule.
- **One seed per rung.** The 12 recipes Snowball measured below 0.60 are still not ordered (rank correlation 0.40 among them).

#### Record

- Question or hypothesis and reason for trying it: identity-data carries the largest same-count misses. When these runs were launched we believed the same-count split gave that source no rows; the corrections entry gives the real counts. Does reading the pilot's own rows remove the misses?
- Published source revision: Snowflake launcher at [`e778059e91`](https://github.com/marin-community/marin-logbooks/commit/e778059e91fa186dcaa05f7c83a142869cf121e3); analysis at [`81cfbe4971`](https://github.com/marin-community/marin-logbooks/commit/81cfbe49718134a76ab48477735d9735c0e2dfdb).
- Command or material configuration: the same-count command with `--data-draw snowball-pilot --seed <pilot seed> --version 2026.12.15.3`; run ids `lf125-s<N>-d<W>-sb1200-s<seed>`. Plan: [`sf_sb1200_runs.json`](../../scratch_lf125_analysis/pilot_rows/sf_sb1200_runs.json).
- External inputs and artifact references: per-seed Snowball score files copied to `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/snowball-heldout-scores/` (the originals sit under a 30-day prefix); ladder scores `.../loss-eval-snowflake/s<N>-d<W>-sb1200-s<seed>.csv`. Row check jobs `/dml/lf125-rowcheck-ladder` and `/dml/lf125-rowcheck-pilot`, script [`check_pilot_rows.py`](../../scratch_lf125_analysis/check_pilot_rows.py).
- Environment and hardware when relevant: as for the same-count pilots.
- Result, including failure or restart: all 69 runs trained and were scored by 2026-12-15 23:20 UTC.
- Evidence: [`pilot_rows/debug_sb.py`](../../scratch_lf125_analysis/pilot_rows/debug_sb.py); per-recipe numbers in [analysis/forecast_tables.json](analysis/forecast_tables.json) (`exact_row`); figures drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py).
- Decision and next action: use exact-row pilots for the level. The rows a large run will read follow from its data configuration and seed, so a rung can read them before the large run exists. Keep the in-ladder miss as a candidate second set-aside rule and test it on recipes it was not chosen on.

### 2026-12-15 23:30 UTC - In flight: identical-update pilots and Mochiko at 262K

**Two batches are training. Neither has a forecast yet.**

- **Identical-update pilots (Snowball).** Snowball builds its 32-row update by accumulating gradients over four groups of 8 rows. The Snowflake trainer now accumulates eight groups of 4, so a rung takes Snowball's 32-row update at Snowball's 2e-5 for 150 updates, with no √8 rule. It reads the pilot's own rows. The hypothesis: 8 times more, smaller updates at a reduced rate change how much a rung learns from one to three rows of a rare source, whether BF16 updates round away (S27), and where high multipliers go unstable (S16, S23). 33 runs: S1, S5, S9, S10, S11, S16, S17, S22, S23, S24 and S27 on three rungs. d512 and d768 fit one H100 node. d1024 needs 100 GiB per GPU and runs on GB200.
- **Mochiko exact-row pilots (Mochi).** The four Mochiko rungs have checkpoints at 262,144-token context (marin#13190). Mochi's pilots M2 to M8 trained on the same data catalog as Snowball's with every mapping's keys sorted, block 64,000 and seed 0: 1,000 updates of 32 rows, 32,000 rows, 8 of them identity-data. Each rung reads those rows in the same order as 2,000 updates of 16 rows at Mochi's absolute learning rate divided by √2. A check against Mochi's own loader code found the same order over all 32,000 rows and identical tokens in all 67 rows compared. Two recipes are training on four rungs, M5 (Muon-H banks) and M2 (Adam banks), at about 300 H100-hours per recipe. Mochi measured 0.627 and 0.575 on all SFT sets, and 0.749 and 0.667 without identity-data.

A power law through the four rungs' starting losses at 262K reads 0.450 on all SFT sets at width 6144, and Mochi's own evaluation gives 0.595. Mochi starts 32% above the ladder's trend (41% on identity-data, 30% on the nine other sources). The two numbers come from different scorers, so part of the gap may be the scorer.

| Model | All SFT sets | identity-data | Mean of the 9 other sources |
|---|---:|---:|---:|
| Mochiko d512 | 1.638 | 4.13 | 1.433 |
| Mochiko d768 | 1.415 | 3.98 | 1.196 |
| Mochiko d1024 | 1.180 | 3.46 | 0.982 |
| Mochiko d1536 | 0.920 | 2.31 | 0.807 |
| Mochi | 0.595 | 1.73 | 0.499 |

#### Record

- Question or hypothesis and reason for trying it: does the remaining Snowball error come from the update (size, count and the √8 rule)? Does the pilot design that fixed Snowball's level fix Mochi's?
- Published source revision: Snowflake trainer at [`8ce8b91a53`](https://github.com/marin-community/marin-logbooks/commit/8ce8b91a5385b05497db4bd2c55dbaaf1a68ee91), with a test that accumulated gradients equal the whole-batch gradients (`experiments/grug_sft/test_gradient_accumulation.py`); Mochiko launcher at [`3eb1f3aac9`](https://github.com/marin-community/marin-logbooks/commit/3eb1f3aac94c4e1d65d0a24e98d948b34768d999) and scorer at [`e913e79f87`](https://github.com/marin-community/marin-logbooks/commit/e913e79f87).
- Command or material configuration: identical-update `python -m experiments.grug_sft.snowflake_pivot --arm control --width <W> --steps 150 --seed <pilot seed> --version 2026.12.15.5 --learning-rate 2e-5 --data-draw snowball-pilot --sequences-per-update 32 --gradient-accumulation-steps 8 --recipe cold ...`, run ids `lf125-s<N>-d<W>-xu150-s<seed>`. Mochiko `python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft --size d<W> --initialize-from-checkpoint <262K checkpoint> --steps 2000 --version 2026.12.15.4 --lr-multiplier <0.0377|0.06272|0.09736|0.16322> --adam-muon-ratio 0.23077 --optimizer-state fresh --warmup 10 --replay-fraction 0.2047 --sequences-per-update 16 --sft-context 262k --data-draw mochi-pilot ...`, run ids `lf125-<m5|m2>-d<W>-mp2000-s0`. Plans: [`sf_xu150_runs.json`](../../scratch_lf125_analysis/pilot_rows/sf_xu150_runs.json), [`mk262_runs.json`](../../scratch_lf125_analysis/pilot_rows/mk262_runs.json).
- External inputs and artifact references: Mochiko 262K checkpoints `s3://marin-us-east-02a/marin/grug/mochiko-d<W>-ctx262k/2026.12.11/checkpoints/`; Mochi pilot configuration read from the M6 job's logged hyperparameters; scores under `.../ladder-forecast-125/loss-eval-mochiko262/`. Row check jobs `/dml/lf125-rowcheck-mochiko` and `/dml/lf125-rowcheck-mochipilot2`.
- Environment and hardware when relevant: `cw-rno2a` (production priority) and `cw-us-east-02a` (interactive priority) on 8×H100 nodes, 1 to 4 nodes per Mochiko run; Snowflake d1024 identical-update runs on GB200 nodes on `cw-us-east-08a` (interactive priority).
- Result, including failure or restart: pending. 22 of 33 identical-update runs are scored (d512 and d768); the d1024 runs are training.
- Decision and next action: if the identical update moves these 11 forecasts by more than the 0.013 seed spread of the short pilots, the other 12 recipe-seeds need it too (about 250 GPU-hours). The other five Mochi pilots (M3, M4, M6, M7, M8) cost about 1,500 GPU-hours. Both extensions wait for these results.

### 2026-12-15 23:50 UTC - Corrections after a fresh-reader review

**The first published version of this notebook ([`d7345a24d7`](https://github.com/marin-community/marin-logbooks/blob/d7345a24d7d8d55e9890e841583064b5c43eb313/logbooks/125-ladder-forecast/notebook.md)) made three claims that a review and a follow-up check did not support. The entries above now carry the corrected text.**

- **identity-data rows in the same-count pilots.** The first version said the same-count split gives identity-data no rows. That belief came from the short pilots, where a run draws 2 to 6 rows from the pooled small sources and identity-data is 1.6% of that pool. It was never checked for the same-count pilots. The row check shows they drew between none and four identity-data rows depending on the replay share, and that one of S11's rows is held out for scoring. The same-count entry now gives the counts, and its identity-data errors follow the mismatch with Snowball's draw.
- **Ranking by short pilots.** The first version said short pilots rank recipes better and remain the cheaper screen. The rank correlation of 0.81 belongs to the first short pilots, which ran three seeds at a learning rate 2.83 times too low. At the corrected rate with one seed the short pilots rank the same 19 recipes at 0.53.
- **The set-aside rule.** The first version used "19 of 21" and "20 of 21" without saying when the rule was introduced or where it applies. The Terms section now states both, and the entries give the results on all 21 recipes.

The review also led to smaller changes: figure titles state the mean absolute error, the third colour family is named for every optimizer change it holds, the identity-data figure includes S27 and no longer joins different recipes with lines, and the same-count entry notes that row count and update count change together.

#### Record

- Question or hypothesis and reason for trying it: a reader with no context reviewed the notebook against the house prose checklist and recomputed its numbers from [analysis/forecast_tables.json](analysis/forecast_tables.json). The review asked why S11's same-count identity-data forecast reads 0.29 low if neither S11's rungs nor its Snowball pilot drew identity-data rows.
- Published source revision: check script at [`fa9b42a228`](https://github.com/marin-community/marin-logbooks/commit/fa9b42a228dc13ac217d59dfb4b2f4b8a17c8702) on `dml/125-ladder-forecast-sf-constant-lr`.
- Command or material configuration: `python scratch_lrsweep/check_same_count_rows.py` (replay shares 0.2047, 0.05, 0.1, 0.4, 0.6 and 0, seed 0, 1,200 updates of 4 rows), Iris job `/dml/lf125-rowcheck-samecount`.
- Environment and hardware when relevant: 4 CPUs on `cw-us-east-02a` (interactive priority).
- Result, including failure or restart: succeeded in 5 minutes.
- Evidence: [analysis/same_count_identity_rows.json](analysis/same_count_identity_rows.json).
- Decision and next action: check the other ten held-out sets for training rows in the same-count runs if those runs are used again.

### 2026-12-16 00:45 UTC - Identical-update pilots

**With Snowball's own 32-row update, the ten recipes tested forecast with a mean absolute error of 0.033 on all SFT sets and 0.020 without identity-data, against 0.048 and 0.049 for the same recipes with 4-row updates. Most of the gain is S23.**

![Forecast error per recipe with 4-row updates and with Snowball's 32-row update](figures/identical_update.png)

#### Setup

Snowball builds its 32-row update by accumulating gradients over four groups of 8 rows. The Snowflake trainer now accumulates eight groups of 4, so a rung takes Snowball's update at Snowball's learning rate, 2e-5, for 150 updates, with no √8 rule. Each rung reads its Snowball pilot's exact rows, as in the previous entry. The batch covers 11 of the 23 Snowball pilots: S1 with seed 0, S5, S9 with seed 0, S10, S11, S16, S17, S22, S23, S24 and S27.

#### Results

| 10 recipes not set aside | 4-row updates, rate / √8 | 32-row update |
|---|---:|---:|
| All SFT sets: mean error | +0.006 | +0.024 |
| All SFT sets: mean abs. error | 0.048 | 0.033 |
| All SFT sets: rank correlation | 0.65 | 0.88 |
| Without identity-data: mean error | −0.049 | −0.020 |
| Without identity-data: mean abs. error | 0.049 | 0.020 |
| Without identity-data: rank correlation | 0.65 | 0.96 |
| identity-data alone: mean abs. error | 0.075 | 0.061 |

Guessing the average of the other recipes gives 0.067 on all SFT sets and 0.057 without identity-data for these ten.

- **S23.** With Snowball's own update the rungs end at 0.654, 0.665 and 0.603, where the 4-row runs ended at 0.969, 0.654 and 0.690. The forecast is 0.011 too high where it was 0.153 too low. The instability at a whole-model multiplier of 100x came from the 4-row update.
- **Without S23** the two designs are close: 0.035 against 0.037 on all SFT sets and 0.020 against 0.029 without identity-data.
- **Muon-H banks (S1, S5, S17).** Without identity-data the forecasts are within 0.005 of Snowball. On identity-data they read 0.08 to 0.11 too high, where the 4-row runs read 0.03 to 0.06 too high.
- **Adam on the banks or on all weights (S9, S10, S24).** The identity-data forecast improves: S10 goes from 0.20 too high to 0.04 too high, and S24 from 0.02 to 0.01. S9 goes from 0.05 too high to 0.07 too low.
- **Close recipes.** Among the six recipes Snowball measured below 0.60, the error without identity-data is 0.013 against 0.015 for guessing their average, with rank correlation 0.94. On all SFT sets it is 0.022 against 0.011.
- **S27 (BF16 weights)** still ends above its starting loss: 1.050 at d512 and 1.046 at d1024. The reduced learning rate of the 4-row design does not explain it.
- **S16 (Adam banks at 10x)** still reads 0.111 too low without identity-data.

Errors are forecast minus Snowball measured.

| Recipe, pilot seed | Rung ratios with the 32-row update (d512 / d768 / d1024) | All SFT sets, 4-row | All SFT sets, 32-row | Without identity-data, 4-row | Without identity-data, 32-row | identity-data, 4-row | identity-data, 32-row |
|---|---|---:|---:|---:|---:|---:|---:|
| S1, seed 0 | 0.947 / 0.896 / 0.861 | +0.032 | +0.071 | -0.029 | -0.005 | +0.062 | +0.111 |
| S5, seed 0 | 0.963 / 0.921 / 0.892 | +0.024 | +0.059 | -0.023 | -0.004 | +0.048 | +0.095 |
| S9, seed 0 | 0.757 / 0.692 / 0.656 | +0.039 | -0.002 | -0.012 | -0.010 | +0.051 | -0.070 |
| S10, seed 0 | 0.783 / 0.723 / 0.691 | +0.087 | +0.039 | -0.010 | -0.007 | +0.202 | +0.042 |
| S11, seed 0 | 0.800 / 0.761 / 0.741 | +0.029 | +0.028 | -0.004 | -0.003 | +0.102 | +0.093 |
| S16, seed 2 | 0.672 / 0.644 / 0.636 | -0.046 | -0.037 | -0.133 | -0.111 | +0.044 | +0.028 |
| S17, seed 2 | 0.834 / 0.770 / 0.738 | +0.030 | +0.052 | -0.017 | -0.004 | +0.034 | +0.079 |
| S22, seed 2 | 0.707 / 0.661 / 0.628 | -0.015 | -0.008 | -0.014 | -0.015 | -0.101 | -0.077 |
| S23, seed 2 | 0.654 / 0.665 / 0.603 | -0.153 | +0.011 | -0.228 | -0.023 | -0.084 | -0.011 |
| S24, seed 0 | 0.737 / 0.680 / 0.652 | +0.029 | +0.022 | -0.017 | -0.020 | +0.021 | +0.006 |
| S27, seed 0 (set aside) | 1.050 / run failed / 1.046 | +0.243 | +0.214 | +0.068 | +0.053 | +0.529 | +0.466 |

#### What this does not show

- **The other 12 pilots.** S1 and S9 with seed 2, S2, S3, S4, S14, S15, S18, S19, S20, S21 and S25 have no identical-update runs. They would cost about 250 GPU-hours.
- **One seed per rung.**
- **S27's d768 rung.** That run crashed with a segmentation fault inside XLA about 10 minutes in, on all four attempts on an H100 node, and was not rerun. S27's row uses two rungs, and both end above their starting loss.
- **Why the Muon-H recipes learn identity-data less under the 32-row update.** A rung sees each identity-data row in one update of 32 rows where the 4-row runs give it one update of 4.

#### Record

- Question or hypothesis and reason for trying it: the 4-row design takes 8 times more, smaller updates at a rate divided by √8. Does that explain S23's instability, S27's failure to learn, or the identity-data misses?
- Published source revision: Snowflake trainer at [`8ce8b91a53`](https://github.com/marin-community/marin-logbooks/commit/8ce8b91a5385b05497db4bd2c55dbaaf1a68ee91) on `dml/125-ladder-forecast-sf-constant-lr`.
- Command or material configuration: `python -m experiments.grug_sft.snowflake_pivot --arm control --width <W> --steps 150 --seed <pilot seed> --wandb-project ladder-forecast-125 --version 2026.12.15.5 --learning-rate 2e-5 --tag=-lf125-s<N>-xu150 --data-draw snowball-pilot --sequences-per-update 32 --gradient-accumulation-steps 8 --recipe cold --bank-optimizer <muonh|adam> --replay-fraction <share> --run`, plus the recipe's multiplier or dtype flags; d1024 adds `--gpu-node GB200 --gpu-nodes 1 --context-axis-size 1 --expert-axis-size 4`. Run ids `lf125-s<N>-d<W>-xu150-s<seed>`. Plan: [`sf_xu150_runs.json`](../../scratch_lf125_analysis/pilot_rows/sf_xu150_runs.json).
- External inputs and artifact references: scores `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval-snowflake/s<N>-d<W>-xu150-s<seed>.csv`.
- Environment and hardware when relevant: d512 and d768 on one 8×H100 node each, on `cw-rno2a` (production priority) and `cw-us-east-02a` (interactive priority). d1024 needs 100 GiB per GPU on H100 and ran on one GB200 node each on `cw-us-east-08a` (interactive priority).
- Result, including failure or restart: 32 of 33 runs trained and were scored by 2026-12-16 00:25 UTC. The S27 d768 run (`/dml/lf125-s27-d768-xu150-s0`) failed four attempts with exit code 139, a segmentation fault inside XLA.
- Evidence: [`pilot_rows/debug_sb.py`](../../scratch_lf125_analysis/pilot_rows/debug_sb.py) in its `xu` mode; per-recipe numbers in [analysis/forecast_tables.json](analysis/forecast_tables.json) (`identical_update`); figure drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py).
- Decision and next action: prefer the large run's own update where it fits. Extending it to the other 12 pilots waits for a decision on the 250 GPU-hours.

### 2026-12-16 04:20 UTC - Mochiko exact-row pilots

**On all SFT sets the two Mochi forecasts are 0.641 and 0.580, and Mochi measured 0.627 and 0.575, with nothing fitted on Mochi. The agreement depends on errors of opposite sign: with one fit per held-out set the forecast's mean absolute error is 0.085 and 0.103, and without identity-data the forecasts read 0.06 and 0.09 high. The largest miss, +0.40 on finance, is on one of two held-out sets whose text mostly repeats the pilot's training rows.**

![Loss ratio of the Mochiko rungs after exact-row pilots, with the power-law fit read at Mochi's width](figures/mochi_exact_row_fit.png)

#### Setup

The four Mochiko rungs start from their 262,144-token checkpoints and read the 32,000 rows of Mochi's from-base pilots in the pilots' order, as 2,000 updates of 16 rows at Mochi's learning rate divided by √2. The data configuration is the pilots' own, so the rungs hold out the same 8 sequences per set. The [in-flight entry](#2026-12-15-2330-utc---in-flight-identical-update-pilots-and-mochiko-at-262k) has the row check and the commands. Two recipes ran, one seed per rung: M5 (the control, Muon-H banks at 1x) and M2 (Adam banks), both with 20% replay. No rung ends above its starting loss, so neither is set aside. The forecast is a power law of the loss ratio in hidden width over d512, d768, d1024 and d1536, read at 6144. Mochi's ratios come from its own held-out scores of the two pilots and of its base checkpoint, set by set.

One recipe costs about 300 H100-hours across the four rungs. Mochi's M6 pilot (`/karan/mochi-sft-muonh-bank10x-r20-128-8h-u1000-step393491-20261207-int`) ran 8.0 hours on 128 GB200 GPUs.

Mochi's scores and the rungs' scores come from different scoring jobs. Weighting Mochi's 11 per-set losses by the rungs' token counts gives 0.5939 for its base checkpoint, and Mochi's own all-set loss is 0.5951. For the two pilots the same comparison gives 0.3728 against 0.3730 (M5) and 0.3421 against 0.3424 (M2). The two scorers therefore weight the sets alike to within 0.2%. The held-out rows themselves were not compared.

#### Results

| Recipe | Measure | Rung ratios (d512 / d768 / d1024 / d1536) | Forecast at 6144 | Mochi measured | Error | Short-pilot forecast | In-ladder check at d1536 |
|---|---|---|---:|---:|---:|---:|---:|
| M5, Muon-H banks | All SFT sets | 0.853 / 0.801 / 0.783 / 0.752 | 0.641 | 0.627 | +0.014 | 0.742 | −0.012 |
| M5, Muon-H banks | Without identity-data | 0.911 / 0.885 / 0.874 / 0.867 | 0.810 | 0.749 | +0.061 | 0.876 | −0.016 |
| M5, Muon-H banks | identity-data alone | 0.705 / 0.621 / 0.606 / 0.465 | 0.295 | 0.358 | −0.063 |  | +0.080 |
| M2, Adam banks | All SFT sets | 0.790 / 0.718 / 0.689 / 0.699 | 0.580 | 0.575 | +0.004 | 0.618 | −0.067 |
| M2, Adam banks | Without identity-data | 0.874 / 0.846 / 0.832 / 0.820 | 0.753 | 0.667 | +0.086 | 0.796 | −0.013 |
| M2, Adam banks | identity-data alone | 0.576 / 0.423 / 0.374 / 0.384 | 0.210 | 0.380 | −0.170 |  | −0.101 |

Errors are forecast minus Mochi measured, computed before rounding. The in-ladder check is the d1536 ratio forecast from the three narrower rungs, minus the measured d1536 ratio. The short-pilot forecasts trained and scored at a 65,536-token context.

- **Level on all SFT sets.** Both forecasts are within 0.015 of Mochi. Guessing the average of the other eight recipes misses by 0.067 (M5) and 0.008 (M2), and the short pilots read 0.115 and 0.043 high.
- **Without identity-data** the forecasts read 0.061 and 0.086 high, against 0.127 and 0.129 with short pilots. Guessing the average of the other five pilots with per-set scores misses by 0.088 and 0.010, so on this measure the forecast loses to the guess on M2. Token-weighted over the ten sets other than identity-data, pooled set included, the errors are +0.039 and +0.071.
- **Signs against Snowball.** Snowball's exact-row forecasts read 0.040 low without identity-data and 0.023 high on identity-data (the 13 pilots with per-set scores). Mochi's read high without identity-data and low on identity-data (−0.063 and −0.170).
- **Rung choice.** From the three narrowest rungs the all-set forecasts are 0.622 (M5) and 0.479 (M2), and from the three widest 0.663 and 0.660. The forecast gap between the two recipes is 0.143, 0.061 and 0.003 for the three narrowest, all four and the three widest rungs, and Mochi measured 0.051. Without identity-data the two subsets give 0.783 and 0.730, and 0.832 and 0.770. The interim reading on 2026-12-16 01:36 UTC used the three narrowest rungs, before d1536 finished.
- **In-ladder check.** It misses by −0.012 (M5) and −0.067 (M2) on all sets. M2's miss is larger than every Snowball exact-row recipe's except S23's (0.195), and M2 has the smaller forecast error. On identity-data it misses by +0.080 and −0.101, without identity-data by −0.016 and −0.013, and on finance by −0.023 and +0.003. It passes the set the forecast misses most.

![Forecast against Mochi measured for each of the 11 held-out sets](figures/mochi_exact_row_sets.png)

| Held-out set | Share of Mochi's starting all-set loss | M5 forecast | M5 Mochi | M5 error | M2 forecast | M2 Mochi | M2 error |
|---|---:|---:|---:|---:|---:|---:|---:|
| identity-data | 27% | 0.295 | 0.358 | −0.063 | 0.210 | 0.380 | −0.170 |
| interactive agent | 13% | 0.567 | 0.546 | +0.021 | 0.473 | 0.267 | +0.206 |
| STEM (ja) | 12% | 0.831 | 0.816 | +0.015 | 0.799 | 0.799 | 0.000 |
| competitive coding | 9% | 0.922 | 0.904 | +0.018 | 0.902 | 0.888 | +0.015 |
| science | 9% | 0.908 | 0.871 | +0.037 | 0.880 | 0.850 | +0.030 |
| math | 9% | 0.864 | 0.793 | +0.072 | 0.844 | 0.775 | +0.069 |
| finance | 6% | 0.855 | 0.454 | +0.401 | 0.623 | 0.215 | +0.408 |
| code (zh) | 5% | 0.912 | 0.883 | +0.030 | 0.903 | 0.872 | +0.031 |
| pooled small sources | 4% | 0.311 | 0.482 | −0.171 | 0.369 | 0.481 | −0.112 |
| Lean proofs | 4% | 0.567 | 0.617 | −0.049 | 0.523 | 0.570 | −0.047 |
| agenttrove | 3% | 0.861 | 0.800 | +0.061 | 0.841 | 0.800 | +0.041 |

Each set has its own power-law fit over the four rungs. The share is the set's token count times Mochi's starting loss on it, over the sum for the 11 sets. The forecast is within 0.05 of Mochi on 6 of the 11 sets for each recipe.

| Held-out set | Share of Mochi's starting all-set loss | M5 error | M5 error × share | M2 error | M2 error × share |
|---|---:|---:|---:|---:|---:|
| identity-data | 27.2% | −0.063 | −0.017 | −0.170 | −0.046 |
| pooled small sources | 4.5% | −0.171 | −0.008 | −0.112 | −0.005 |
| finance | 5.6% | +0.401 | +0.022 | +0.408 | +0.023 |
| interactive agent | 12.6% | +0.021 | +0.003 | +0.206 | +0.026 |
| the seven other sets | 50.1% | −0.049 to +0.072 | +0.014 | −0.047 to +0.069 | +0.011 |
| Sum | 100% | | +0.014 | | +0.008 |

The weighted errors sum to +0.014 and +0.008. The fits of the all-set ratio itself miss by +0.014 and +0.004; a fit of the total is not the weighted sum of the per-set fits.

- **Low readings.** On the pooled set the widest rung ends at 0.523 (M5) and 0.510 (M2), near Mochi's 0.482 and 0.481, and the power law carries the narrower rungs' fall on to 0.311 and 0.369. M2's identity-data ratio is 0.384 at d1536 and 0.380 at Mochi, and the fit reads 0.210.
- **Finance and interactive agent at Mochi.** In five of the six Mochi pilots with per-set scores (M2, M3, M4, M7 and M8) finance falls to between 0.17 and 0.22 of its starting loss and interactive agent to between 0.23 and 0.27, further than any other set. In M5 they fall to 0.45 and 0.55. M2's rungs end at 0.870, 0.836, 0.792 and 0.752 on finance, and M5's at 0.915, 0.895, 0.886 and 0.891.
- **Starting loss.** On ten of the 11 sets Mochi's starting loss is 16% to 45% above a power law through the rungs' starting losses at 262K, read at 6144. On finance it is 6% below.
- **Finance at Snowball.** Apart from identity-data, finance is the only source set that reads high at Snowball: +0.034 with exact-row pilots (the 13 pilots with per-set scores) and +0.096 with the 32-row update (6 pilots). The eight other source sets read low in both designs. A Snowball pilot reads about 150 finance rows and 20 interactive-agent rows.

#### Held-out text that repeats the training rows

![Forecast error against the share of each held-out set's text that repeats training rows](figures/mochi_heldout_overlap.png)

A CPU job hashed every 64-token and 16-token window of each held-out set and looked it up in rows of the same source among the pilot's 32,000 training rows, sampling up to 120 rows per source at an even stride.

| Held-out set | Rows of the source in the pilot | Rows sampled | 64-token windows found in those rows | Largest share found in another source's rows | 16-token windows found | M5 error | M2 error |
|---|---:|---:|---:|---:|---:|---:|---:|
| interactive agent | 141 | 120 | 63.3% | 0.6% | 67.1% | +0.021 | +0.206 |
| finance | 997 | 120 | 57.7% | 2.7% | 72.8% | +0.401 | +0.408 |
| agenttrove | 552 | 120 | 22.5% | 11.3% | 33.5% | +0.061 | +0.041 |
| pooled small sources | 8 | 8 | 21.6% | 10.8% | 27.8% | −0.171 | −0.112 |
| science | 919 | 120 | 11.8% | 11.8% | 12.1% | +0.037 | +0.030 |
| competitive coding | 1,459 | 120 | 11.2% | 11.1% | 11.8% | +0.018 | +0.015 |
| math | 5,197 | 120 | 4.6% | 3.9% | 5.8% | +0.072 | +0.069 |
| identity-data | 8 | 8 | 3.4% | 0.0% | 56.2% | −0.063 | −0.170 |
| Lean proofs | 1,024 | 120 | 3.1% | 2.6% | 9.8% | −0.049 | −0.047 |
| code (zh) | 187 | 120 | 2.4% | 2.4% | 3.5% | +0.030 | +0.031 |
| STEM (ja) | 66 | 66 | 1.0% | 1.0% | 3.6% | +0.015 | 0.000 |

- **Two sets stand out.** 63.3% of the held-out interactive-agent windows and 57.7% of the finance windows occur in the sampled training rows of the same source. No other set is above 22.5%. For science and competitive coding the share equals the share found in another source's rows, 11.8% and 11.1%: the [verdict entry](#2026-12-16-0530-utc---verdict-what-the-ladder-can-decide-and-what-the-pilot-metric-rewards) shows that this part is padding, and gives every share with padding removed.
- **They are the sets Mochi learns furthest and the forecast misses most on.** A model can lower its loss on such a set by memorizing spans that repeat. Mochi's Adam-bank pilots take both sets to about a quarter of their starting loss, and the rungs do not. In M5, where interactive agent falls only to 0.55 at Mochi, the forecast on that set is within 0.021.
- **identity-data** repeats in short spans: 56.2% of its 16-token windows occur in the 8 training rows and 3.4% of its 64-token windows.
- **Not tested.** The repeated and the new spans were not scored separately, on the rungs or on Mochi, so memorization of repeated spans is a likely cause of the two misses and not a measured one. Finance has 997 training rows in the pilot and the job sampled 120, so 57.7% is a lower bound for that set.

#### What this does not show

- **Seven of nine recipes.** M1, M3, M4, M6, M7, M8 and M9 have no exact-row pilots. M3, M4, M6, M7 and M8 would cost about 1,500 GPU-hours.
- **One seed per rung.** The seed-to-seed spread at 262,144 tokens has not been measured. Snowflake's short pilots had a median spread of 0.013, the size of the two all-set errors here.
- **Whether the level holds for another recipe.** The two all-set errors are small because per-set errors of opposite sign cancel. Nothing here shows that they cancel for other recipes.
- **The update.** The rungs take 2,000 updates of 16 rows at the rate divided by √2. Mochi took 1,000 updates of 32 rows. The Mochiko trainer does not accumulate gradients, so Mochi's own update was not tried. At Snowball the large model's own update removed one large miss (S23).
- **Width.** The fit reads across a fourfold gap in width, from 1536 to 6144. Snowball's gap is 2.5.

#### Record

- Question or hypothesis and reason for trying it: exact-row pilots brought Snowball's forecast level within 0.04 with nothing fitted. Do they do the same for Mochi, whose short-pilot forecasts read 0.05 high on all SFT sets and 0.13 high without identity-data? After the per-set misses: does the held-out text of the missed sets repeat the training rows?
- Published source revision: Mochiko launcher at [`3eb1f3aac9`](https://github.com/marin-community/marin-logbooks/commit/3eb1f3aac94c4e1d65d0a24e98d948b34768d999) and scorer at [`e913e79f87`](https://github.com/marin-community/marin-logbooks/commit/e913e79f87), as in the in-flight entry. The overlap job ran [`pilot_rows/heldout_overlap.py`](../../scratch_lf125_analysis/pilot_rows/heldout_overlap.py) from the working tree of this commit.
- Command or material configuration: the Mochiko command in the in-flight entry, version `2026.12.15.4`, run ids `lf125-<m5|m2>-d<W>-mp2000-s0`. Score jobs `/dml/lf125-mk262-score-<m5|m2>-d<W>`; the d1536 score jobs add `--context-axis-size 4`. Overlap: `python scratch_lf125_analysis/pilot_rows/heldout_overlap.py` (replay share 0.2047, seed 0, 120 rows per source, window sizes 16 and 64), job `/dml/lf125-heldout-overlap`.
- External inputs and artifact references: Mochiko 262K checkpoints `s3://marin-us-east-02a/marin/grug/mochiko-d<W>-ctx262k/2026.12.11/checkpoints/`; rung scores under `s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval-mochiko262/`; Mochi's per-set held-out losses in [`pilot_rows/mochi_targets.json`](../../scratch_lf125_analysis/pilot_rows/mochi_targets.json), which names the W&B runs they come from; overlap shares in [`pilot_rows/heldout_overlap.json`](../../scratch_lf125_analysis/pilot_rows/heldout_overlap.json).
- Environment and hardware when relevant: training on 8×H100 nodes on `cw-rno2a` (production priority) and `cw-us-east-02a` (interactive priority), 1 to 4 nodes per run. The overlap job ran on 8 CPUs with 48 GiB on `cw-us-east-02a` (interactive priority), where the token store lives.
- Result, including failure or restart: all eight runs trained. The d512 to d1024 rungs were scored by 2026-12-16 01:36 UTC and the two d1536 rungs by 03:52 UTC. The overlap job succeeded on its first attempt.
- Evidence: [`pilot_rows/mk262_fit.py`](../../scratch_lf125_analysis/pilot_rows/mk262_fit.py); numbers in [analysis/forecast_tables.json](analysis/forecast_tables.json) (`mochi_exact_row`, `mochi_heldout_overlap`); figures drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py). An independent recomputation from the score rows reproduced the forecast numbers of this entry.
- Decision and next action: the Mochi level rests on two recipes and on errors of opposite sign, so it is not yet a result to rely on. The five other pilots (about 1,500 GPU-hours) are not launched and wait for a decision. Scoring the repeated and the new spans of the finance and interactive-agent sets separately would test the memorization reading.

### 2026-12-16 05:30 UTC - Verdict: what the ladder can decide and what the pilot metric rewards

**The ladder forecasts the level of a Snowball pilot to about 0.04 with nothing fitted on Snowball, which recovers one large effect and does not choose among recipes. At Mochi the forecast is not established. At both models three held-out sets carry 82% to 87% of the difference between recipes, and in two of them about 65% of the scored tokens repeat passages in a Mochi pilot's training rows.**

![Share of the variance between pilots that each held-out set carries](figures/verdict_variance_by_set.png)

No training ran for this entry. It uses the scores already in hand and one CPU job. An independent recomputation from the raw scores reproduced the tables below and led to the qualifications in the bullets.

#### Decision metrics at Snowball

| Snowball, all SFT sets | Exact-row pilots, 20 recipes | With Snowball's 32-row update, 10 recipes |
|---|---:|---:|
| Forecast, mean abs. error | 0.038 | 0.033 |
| Guessing the average, mean abs. error | 0.063 | 0.067 |
| Recipes where the forecast is closer than the guess | 15 of 20 | 8 of 10 |
| Error saved against the guess, 95% bootstrap interval | 0.003 to 0.047 | 0.013 to 0.056 |
| Pairs of one recipe below 0.60 and one above, ordered correctly | 94% | 96% |
| Rank correlation | 0.82 | 0.88 |
| Measured worst third found in the forecast's worst third | 6 of 6 | 3 of 3 |
| Measured top five kept in the forecast's better half | 4 of 5 | 5 of 5 |
| Forecast's top recipe, measured ratio (best measured: 0.531) | S23, 0.550 | S22, 0.545 |

These metrics describe 20 recipes already measured, with cuts chosen after seeing the results.

- **The two groups.** Snowball measured 12 of the 20 kept recipes between 0.531 and 0.584 and the other eight (S1 to S5, S11, S16 and S20) between 0.625 and 0.746. The share of pairs ordered is 94% with the cut at 0.60, 88% at 0.58 and 92% at 0.56. With no calibration and the cut at 0.60, the forecast puts 10 recipes below it, 9 of them correctly. It misplaces S10, S14 and S17 above the cut and S16 below it.
- **One family carries the result.** S1 to S5 are the control recipe (Muon-H banks at 1x) at five replay shares. They measured 0.679 to 0.746, the forecast puts them at 0.693 to 0.771, and they supply 87% of the forecast's gain over the guess. On the 15 other recipes, which span 0.531 to 0.639, the forecast's error is 0.043 against 0.031 for guessing their average, its rank correlation is 0.57, and it orders 30 of the 36 pairs across the cut.
- **The large model's own update.** With Snowball's 32-row update the eight recipes outside the family have an error of 0.025 against 0.038 for the guess, with rank correlation 0.76. The same eight with 4-row updates have 0.054 and 0.31. This design ran on 11 of the 23 pilots.
- **Inside the 12** the forecast's error is 0.045 against 0.018 for guessing their average, and its rank correlation is 0.40. With the 32-row update, the six of the 12 that it covers have an error of 0.022 on all SFT sets against 0.011 for guessing their average. With identity-data left out their error is 0.013 against 0.015 and their rank correlation is 0.94.
- **Picking a winner.** The forecast's top recipe, S23, is its largest miss: forecast 0.397, measured 0.550. With S23 set aside by the in-ladder check, the top recipe is S18, which measured 0.534, second to S24 at 0.531. A random one of the 12 measures 0.555 on average and a random one of all 20 measures 0.605.
- **The target's own noise.** Two seeds of the same Snowball pilot measured 0.687 and 0.700 (S1) and 0.542 and 0.528 (S9), gaps of 0.013 and 0.015. Of the 66 pairs among the 12, 27 are closer than 0.015.
- **Rungs.** From the two narrowest rungs alone the mean absolute error is 0.052, from the two widest 0.047, and from all three 0.038. The two-rung forecasts differ from each other by a median of 0.025, by more than 0.05 for 5 of 22 pilots, and by 0.127, 0.171 and 0.615 for S21, S22 and S23. The widest rung alone, with no fit, reads 0.111 high.
- **Without identity-data** the exact-row forecast's gain over the guess is not established on 20 recipes: 0.040 against 0.051, with a bootstrap interval of −0.018 to 0.035 for the error saved. With the 32-row update it is 0.020 against 0.057 on 10 recipes, closer on 9 of them, interval 0.012 to 0.063. The bootstrap treats the recipes as independent.
- **Cost.** A Snowball pilot is about 160 H100-hours and its three rungs about 32. A Mochi pilot ran 8.0 hours on 128 GB200 GPUs and its four rungs about 300 H100-hours.

#### Which held-out sets carry the differences between pilots

A set's share of the variance is its share of the starting loss times the covariance of its loss ratio with the all-set ratio, over that ratio's variance. The Snowball table covers the 13 pilots of 150 updates with per-set scores, with the rungs' token counts as weights. Snowball's starting loss on the pooled set, 0.577, is the value that makes the eleven sets sum to its starting all-set loss of 0.9248. Those weights reproduce each pilot's reported all-set loss from its per-set losses to within 0.3%.

| Snowball, 13 pilots, 11 sets | Share of the starting loss | Range of the ratio across pilots | Share of the variance between pilots |
|---|---:|---:|---:|
| identity-data | 39.4% | 0.324 | 63% |
| finance | 6.4% | 0.553 | 15% |
| interactive agent | 9.7% | 0.284 | 10% |
| pooled small sources | 5.8% | 0.147 | 4% |
| Lean proofs | 3.1% | 0.201 | 3% |
| STEM (ja) | 8.4% | 0.124 | 2% |
| agenttrove | 4.2% | 0.152 | 2% |
| science | 6.7% | 0.093 | 1% |
| math | 6.2% | 0.066 | 1% |
| competitive coding | 6.6% | 0.087 | 0% |
| code (zh) | 3.6% | 0.231 | 0% |

| Mochi, six pilots, 11 sets | Share of the starting loss | Range of the ratio across pilots | Share of the variance between pilots |
|---|---:|---:|---:|
| interactive agent | 12.6% | 0.321 | 58% |
| finance | 5.6% | 0.280 | 23% |
| STEM (ja) | 11.7% | 0.026 | 4% |
| science | 8.9% | 0.024 | 3% |
| Lean proofs | 4.1% | 0.065 | 3% |
| math | 8.8% | 0.024 | 3% |
| competitive coding | 9.1% | 0.020 | 3% |
| code (zh) | 4.8% | 0.021 | 1% |
| pooled small sources | 4.5% | 0.072 | 1% |
| agenttrove | 2.8% | 0.114 | 1% |
| identity-data | 27.2% | 0.084 | 0% |

- **Snowball.** identity-data, finance and interactive agent carry 87%, and between 83% and 92% when any one pilot is left out.
- **Mochi.** Finance and interactive agent carry 81% over the six pilots, and identity-data 0.3%. Nearly all of that is M5 against the five others. Without M5 the five pilots span 0.027, finance and interactive agent carry 3% of their variance and identity-data 74%.

| Snowball, 13 pilots with per-set scores | Range of the measured ratio | Forecast, mean abs. error | Guessing the average | Mean error |
|---|---:|---:|---:|---:|
| Finance | 0.553 | 0.075 | 0.135 | +0.034 |
| Interactive agent | 0.284 | 0.043 | 0.062 | −0.037 |
| identity-data | 0.324 | 0.073 | 0.071 | +0.023 |
| The seven other source sets | 0.107 | 0.051 | 0.029 | −0.051 |
| All SFT sets | 0.173 | 0.041 | 0.041 |  |

On these 13 pilots the forecast beats the guess on finance and interactive agent and on no other source set, and over all SFT sets it ties. S2 to S5, which supply most of the 20-recipe gain, have no per-set scores. On the seven other source sets the forecast is worse than the guess, with a mean error of −0.051.

#### What the repeated held-out text is

![Share of held-out windows found against the number of sampled training rows](figures/heldout_repeat_growth.png)

A second CPU job read 120 sampled training rows per source from a Mochi pilot's 32,000 and, for 64-token windows, measured how the share of held-out windows found grows with rows, how long the repeated stretches are, and in how many sampled rows a repeated window occurs. A token counts as repeated when a window that covers it is found. Padding is not scored. A set's padding share is one minus its scored tokens over its 8 × 262,144 positions, and it equals the share of windows that the first job found in other sources' rows for science (11.8%), competitive coding (11.1%), code (zh) (2.4%) and STEM (ja) (1.0%).

| Held-out set | Rows of the source in the pilot | Scored tokens that are repeated | Windows found after 1 / 8 / 64 / 120 sampled rows | Median repeated stretch, tokens | Repeated tokens in stretches of 16,384 or more | Sampled rows holding a repeated window, median (quartiles) |
|---|---:|---:|---|---:|---:|---|
| finance | 997 | 64.6% | 7.5% / 14.0% / 41.4% / 56.5% | 135 | 52% | 2 (1 to 7) |
| interactive agent | 141 | 64.5% | 5.2% / 29.3% / 61.7% / 63.0% | 2,998 | 0% | 9 (5 to 14) |
| math | 5,197 | 1.1% | 0.7% / 0.7% / 0.7% / 0.7% | 221 | 17% | 120 (120 to 120) |

- **Interactive agent.** The repeated passages are system prompts of about 3,000 tokens that list tool definitions. The longest stretch opens at a conversation boundary with `### Tools` and "You may call one or more functions to assist with the user query." The share found is nearly flat after 64 rows.
- **Finance.** The repeated passages are source documents. The longest stretch, 30,129 tokens, opens at a conversation boundary with "You are given a financial text extracted from 10-K or 10-Q files". The share found is still rising at 120 of the pilot's 997 finance rows.
- **Math** is the control. Its repeated tokens are padding, found in every sampled row.
- **The metric scores these tokens.** The rungs' scorer averages the loss over every token that is not padding, prompts and source documents included, and Mochi's all-set loss matches that weighting to within 0.2%.
- **All tokens against assistant tokens on the rungs.** On the d1536 rung the M2 pilot lowers the loss over all tokens by 30% and the loss over assistant tokens by 16%. M5 lowers them by 25% and 13%. The rungs' improvement is larger on prompt and document tokens than on the tokens the model writes. Mochi's scores carry no assistant-token loss, so this cannot be compared at Mochi.

The first job's shares, with padding removed:

| Held-out set | Windows found in same-source rows | Padding share | Net of padding |
|---|---:|---:|---:|
| interactive agent | 63.3% | 0.7% | 63.0% |
| finance | 57.7% | 2.7% | 56.5% |
| pooled small sources | 21.6% | 2.3% | 19.7% |
| agenttrove | 22.5% | 5.5% | 18.0% |
| identity-data | 3.4% | 1.1% | 2.3% |
| math | 4.6% | 3.9% | 0.7% |
| Lean proofs | 3.1% | 2.5% | 0.6% |
| competitive coding | 11.2% | 11.1% | 0.1% |
| code (zh) | 2.4% | 2.4% | 0.0% |
| STEM (ja) | 1.0% | 1.0% | 0.0% |
| science | 11.8% | 11.8% | 0.0% |

#### What this does not show

- **Cause.** The repeated and the new passages were not scored separately, on the rungs or on Mochi. That Mochi's forecast fails on finance and interactive agent because Mochi memorizes repeated passages is the likely reading and is not measured. The Mochi forecast also misses identity-data and the pooled set, in the other direction.
- **Snowball's rows.** The overlap was measured on a Mochi pilot's rows. Snowball's pilots draw from the same sources and hold out sequences the same way, with about 150 finance rows and 20 interactive-agent rows per pilot.
- **Sampling.** The jobs sampled 120 training rows per source, so the finance shares are lower bounds.
- **The 12 other pilots under the large model's own update.** The design that beats the guess outside the control family ran on 11 of 23 pilots. The rest would cost about 250 GPU-hours.

#### Record

- Question or hypothesis and reason for trying it: with one to two hours left for the task, which analyses on scores already in hand give a firm answer to the question, and what is the held-out text that repeats the training rows?
- Published source revision: analysis scripts first published at [`06ec116f41`](https://github.com/marin-community/marin-logbooks/commit/06ec116f4179dbfa264b92e994f27bdddbd149a2) and extended in the commit that adds this entry: [`pilot_rows/decision_metrics.py`](../../scratch_lf125_analysis/pilot_rows/decision_metrics.py), [`pilot_rows/set_decomposition.py`](../../scratch_lf125_analysis/pilot_rows/set_decomposition.py) and [`pilot_rows/heldout_repeats.py`](../../scratch_lf125_analysis/pilot_rows/heldout_repeats.py).
- Command or material configuration: `python decision_metrics.py` and `python set_decomposition.py` from the directory holding the refit outputs. `python scratch_lf125_analysis/pilot_rows/heldout_repeats.py` (replay share 0.2047, seed 0, 120 rows per source, 64-token windows), job `/dml/lf125-heldout-repeats`.
- External inputs and artifact references: the exact-row and identical-update refits (`debug_sb.py`), Snowball's per-set pilot scores ([`pilot_rows/sb_targets.json`](../../scratch_lf125_analysis/pilot_rows/sb_targets.json)), Mochi's per-set scores ([`pilot_rows/mochi_targets.json`](../../scratch_lf125_analysis/pilot_rows/mochi_targets.json)); results in [`pilot_rows/verdict.json`](../../scratch_lf125_analysis/pilot_rows/verdict.json) and [`pilot_rows/heldout_repeats.json`](../../scratch_lf125_analysis/pilot_rows/heldout_repeats.json).
- Environment and hardware when relevant: the repeat job ran on 8 CPUs with 32 GiB on `cw-us-east-02a` (interactive priority).
- Result, including failure or restart: the job succeeded on its first attempt in about five minutes. A first draft of this entry called the ladder "a valid coarse screen" and attributed its gain to finance and interactive agent. The independent recomputation showed that one recipe family supplies 87% of the gain and that the 13 pilots with per-set scores show no all-set gain, and the entry was rewritten before it was published.
- Evidence: tables in [analysis/forecast_tables.json](analysis/forecast_tables.json) (`verdict`); figures drawn by [analysis/notebook_figures.py](analysis/notebook_figures.py).
- Decision and next action: see the final decision. No run is in flight.

## Final decision

- Selected approach and evidence: stop here. A ladder of small models forecasts the level of a short SFT pilot at Snowball's scale and is not a way to choose among recipes. Each rung reruns the large model's own pilot: the same rows in the same order and, where it fits, the same update. With nothing fitted on Snowball the forecast's mean absolute error is 0.038 on 20 of 21 recipes against 0.063 for guessing the average. One family, the control recipe at five replay shares, supplies 87% of that gain. On the 15 other recipes the forecast is no better than guessing their average (0.043 against 0.031), it does not order the 12 recipes below 0.60, and its top pick is its largest miss. The ladder's use is as a check for gross failures: it places the control family 0.15 above the rest, where Snowball measured 0.14, and it flags a recipe that does not learn (S27).
- The one sign of more: with Snowball's own 32-row update the forecast beats the guess on the eight recipes outside the control family (0.025 against 0.038) and, with identity-data left out, orders six close recipes with a rank correlation of 0.94. That design ran on 11 of 23 pilots. Finishing it would cost about 250 GPU-hours and was not done.
- At Mochi's scale the forecast is not established. On two recipes the all-set forecast is within 0.015, by per-set errors of opposite sign. For M2 it moves by 0.18 with the choice of rungs, and without identity-data it loses to the guess. On finance it is 0.40 too high for both recipes. The five other Mochi pilots were not run, and we do not recommend running them.
- The pilot metric needs a closer look before a forecast of it ranks recipes at any scale. Three held-out sets carry 87% of the difference between Snowball's pilots and 82% of the difference between Mochi's, where one pilot accounts for nearly all of it. identity-data follows the rows a pilot draws. In finance and interactive agent about 65% of the scored tokens repeat passages in a Mochi pilot's training rows, system prompts with tool definitions and source documents, and the metric scores every token. Whether that explains the Mochi misses was not tested.
- Rejected alternatives and why: calibration on large runs (needs the runs it forecasts); a loss-floor fit (its bias changes sign with budget); fitting the gain or the absolute loss (same ordering as the ratio fit, no better level); short pilots sized by budget share (0.18 too high at Snowball, and at the corrected rate they rank recipes at 0.53); same-count pilots on a different draw (0.043 on 19 recipes, identity-data rows by chance).
- Marin contribution PRs: none. Candidates if the work resumes: the `--data-draw` pilot options and gradient accumulation in the Snowflake launcher, and held-out scores split into repeated and new text or into prompt and assistant tokens.
- Reproduction instructions: the commands in each entry's record, from the linked revisions.
- Remaining uncertainty: seed spread of an exact-row forecast, the √8 and √2 rules, whether the large model's own update gives a forecast that chooses among recipes, whether memorized repeated passages cause the Mochi misses, and whether any ladder design holds across a fourfold gap in width.
