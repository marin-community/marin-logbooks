---
title: "Learning rate for the 10%-budget, 10%-replay Mochi SFT"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/122"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/119"
  - "https://github.com/marin-community/marin/pull/13055"
research_branch: "codex/122-sft-small-mix-lr"
marin_base_revision: "67b67ab19e7fb3625318a518804fb0eb7b7608e9"
archive_template_revision: "a8f6a82c2984e9359220d611fb86e98c2d4a3348"
status: active
---

# Learning rate for the 10%-budget, 10%-replay Mochi SFT

## Question and decision criteria

- Goal and why it matters: pick the SFT learning rate for the short Mochi SFT bundles, which train 1,500 updates on 4 racks (a tenth of the 10.05 SFT budget) with 10% pretraining replay.
- Baseline and alternatives: the Mochi rule (Muon and Adam rates at 1% of the rung's peak pretraining Muon rate; 3.29e-5 on the hero) against multiples of it.
- Evidence needed to choose: held-out SFT loss and held-out replay loss on the Mix25 ladder at each candidate rate, as ratios to the pre-SFT loss, and a hero measurement where one exists.
- Constraints and unresolved questions: one seed per point; only the rule rate has been run on the hero.

## Baseline

- Date: 2026-12-10.
- Published source revision: Marin branch `dml/mix25-sft-lr-sweep` at `47270f7c666aa1781ebf0f85cb08e4fa74e0335a` (this branch's parent).
- Configuration, command, and external inputs: `python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft --size d<W> --lr-multiplier 1 --steps <N> --replay-fraction 0.10 --run`, N = 9 / 27 / 73 / 215 for d512 / d768 / d1024 / d1536, on the 10.05 SFT stores (2026.09.29).
- Environment and hardware when relevant: 8×H100 nodes on CoreWeave `cw-rno2a`.
- Result and evidence: held-out SFT loss falls to 0.96, 0.93, 0.90 and 0.86 of its pre-SFT value at d512, d768, d1024 and d1536; replay loss rises 0.3–0.5%.
- Limitations: the full-budget sweeps and the forecast check against the measured hero are in [#119](https://github.com/marin-community/marin-logbooks/issues/119).

## Entries

### 2026-12-11 01:30 UTC - The optimum at a tenth of the budget (moved from #119)

**With a tenth of the SFT data, the best learning rate is still 12× the Mochi rule.** We reran the Mix25 learning-rate sweep with the two changes planned for the short Mochi SFT bundles: a tenth of the SFT budget, and 10% pretraining replay in the mixture instead of 20%. The held-out loss minimum sits at 11–13× the Mochi rule on all four rungs, worth 0.045–0.070 nats of held-out SFT loss. At d1536, a tenth of the data at the best learning rate lands within 0.011 nats of the full budget at the rule learning rate (0.626 against 0.615).

![Held-out SFT loss against learning rate on each Mix25 rung, for the full budget and the tenth budget](figures/tenth_sweeps.png)

#### Setup

Mix25 is the small-model ladder (d512, d768, d1024, d1536) that stands in for the Mochi hero. Each rung starts from its 65K-context checkpoint and runs supervised fine-tuning (SFT) on the 10.05 mix. The models train with a hybrid optimizer: Muon updates the weight matrices, Adam updates embeddings, router and norms. The Mochi rule sets both learning rates to 1% of the rung's peak pretraining Muon learning rate. We sweep a single multiplier on that rule.

| | Full budget (first entry, [#119 report](https://github.com/marin-community/marin-logbooks/blob/4aaac9cc82a96a3273cd38d39e784aae761ac2d8/logbooks/119-sft-lr-sweep/report.md)) | Tenth budget (this entry) |
|---|---|---|
| SFT updates, d512 / d768 / d1024 / d1536 | 93 / 271 / 725 / 2,153 | 9 / 27 / 73 / 215 |
| Replay share of the mixture | 20.35% | 10% |
| Multipliers of the Mochi rule | 0.25× to 64× | 1× to 128× |

Everything else matches: batch, schedule (no warmup, linear decay to 10% of peak over the last 10% of updates), the 10.05 SFT stores, and one seed per point. The tenth budget mirrors the hero bundles, which run 1,500 updates, token-equivalent to 10% of the 10.05 Mochi SFT.

**Held-out set.** We planned two validation sets, the original and one built for the new mixture. They turned out to hold the same 2,510 documents (38.4M tokens): the documents the tenth-budget runs read are a subset of what the full-budget runs read, so excluding both leaves the same sample. The two sets differ only in how SFT and replay are weighted in the combined loss (80/20 against 90/10). Held-out SFT loss, the selection metric, is identical on both, so every tenth-budget number here compares directly with the first sweep.

#### The optimum, rung by rung

| Rung | Updates | No SFT | Rule LR (1×) | Best LR | Gain | Best LR, × rule | Best LR, absolute | Replay loss above base at best LR |
|---|---|---|---|---|---|---|---|---|
| d512 | 9 | 1.373 | 1.321 | 1.256 | 0.065 | 12× | 3.2e-3 | +0.074 |
| d768 | 27 | 1.160 | 1.077 | 1.007 | 0.070 | 11× | 1.8e-3 | +0.087 |
| d1024 | 73 | 0.943 | 0.850 | 0.801 | 0.049 | 12× | 1.3e-3 | +0.068 |
| d1536 | 215 | 0.781 | 0.671 | 0.626 | 0.045 | 13× | 7.7e-4 | +0.047 |

The loss columns are held-out SFT loss in nats per token. Each rung's best learning rate is the minimum of a parabola in log learning rate, fit to the measured points near the lowest loss. The best measured grid point is 16× on every rung.

The combined loss on the new mixture (90% SFT, 10% replay) picks the same point: 16× is the best grid point on every rung (d512 1.273 against 1.331 at the rule, d768 1.018 against 1.085, d1024 0.811 against 0.858, d1536 0.635 against 0.679).

#### What changed against the full budget

![Optimal learning rate against width, as a multiple of the Mochi rule and in absolute terms, for both budgets](figures/tenth_optimum.png)

- **The best multiplier is lower, and flat across width.** At the full budget the optimum rose from 13× at d512 to 26× at d1536. At a tenth of the budget it is 12×, 11×, 12× and 13×. That is 12% of each rung's peak pretraining learning rate, so on this ladder the Mochi rule's scaling with width holds and only its constant is off.
- **The gain is about half as large.** Moving from the rule to the optimum was worth 0.082–0.104 nats at the full budget, and is worth 0.045–0.070 here.
- **Retention costs much less.** Replay loss measures how well the model still predicts pretraining-style text. At the tenth-budget optimum it sits 0.05–0.09 nats above the base model; at the full-budget optimum it was 0.19–0.27 above. At the rule learning rate it is within 0.01 of base in both sweeps.

![Replay loss above the base model against learning rate on each rung](figures/tenth_retention.png)

Replay loss rises with the learning rate from the first step of the sweep, roughly doubling each time the learning rate doubles. One doubling beyond the best grid point (32×) costs 0.15–0.30 nats of replay and no longer improves SFT loss.

#### Forecast for the hero

![Held-out SFT loss against width at the Mochi rule and at the optimal learning rate, forecast to the hero](figures/tenth_forecast.png)

Two ways of carrying the optimum to the hero (d6144) disagree.

- **Constant fraction of peak:** 12× the hero's rule learning rate of 3.3e-5 gives **4.0e-4**. This is the reading the flat multiplier supports.
- **Power law in width:** the absolute optimum falls as width^−1.29 across the ladder, which gives **1.3e-4** at the hero, 3.9× the rule. A fit on d512–d1024 predicts 7.3e-4 for d1536 against 7.7e-4 measured. The hero's rule learning rate is about 3.4× higher than the ladder's width trend would give, which is why the two readings differ.

Both say the rule is too low for a short SFT run, by 4–12×. For held-out SFT loss, a power law in width fit to the rule-LR points forecasts 0.280 at the hero. The gain from the optimal learning rate shrinks as width^−0.39 and forecasts to 0.027 nats, giving 0.254.

The first entry forecast 5e-4 to 1e-3 for the hero at the full budget. The tenth budget moves that range down to 1.3e-4 to 4e-4.

#### What this does not show

- **One seed per point.** The four rungs agree closely on the multiplier (11–13×), which is some protection, but near the minimum the loss differences between neighbouring grid points are a few thousandths of a nat.
- **The shortest runs are very short.** d512 trains for 9 updates and d768 for 27. The d512 optimum comes from a three-point fit through 8×, 16× and 32×, because its curve is too steep above the minimum for a wider fit.
- **Budget and replay share changed together.** This sweep cannot say which of the two moved the optimum from 13–26× down to 12×.
- **Held-out loss is not a downstream eval.** The retention cost at the optimum is small but not zero, and no capability eval has been run at these learning rates.
- **The hero is a 4× extrapolation in width,** and its batch differs from the ladder's.
- **No training curves.** These runs logged nothing to W&B because the job launcher could not pass the API key. Held-out scoring is unaffected.

#### Record

- Question or hypothesis and reason for trying it: does the optimal SFT learning rate move when the SFT budget drops to a tenth and replay to 10% of the mixture, the settings of the planned hero SFT bundles?
- Published source revision: Marin branch `dml/mix25-sft-lr-sweep` at `47270f7c666aa1781ebf0f85cb08e4fa74e0335a`.
- Command or material configuration: `python -m experiments.grug.moe_hero_ep.launch_h100_ladder_sft --size d<W> --lr-multiplier <M> --steps <N> --replay-fraction 0.10 --run`, with N = 9 / 27 / 73 / 215 and M in 1, 2, 4, 8, 16, 32, 64, 128; run ids `mix25-sft10-d<W>-lr<M>x`, version `2026.12.10.1`. Submission script: [analysis/m25t_run.sh](analysis/m25t_run.sh).
- External inputs and artifact references: held-out sets `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_v1.jsonl` and `docs_v2.jsonl`; per-document scores in the sibling `loss-eval-levanter/` directory, labels `t_d<W>_lr<M>x` (original weights) and `t2_d<W>_lr<M>x` (new weights); per-run summaries in [analysis/m25t_summaries.jsonl](analysis/m25t_summaries.jsonl).
- Environment and hardware when relevant: 8×H100 nodes on CoreWeave `cw-rno2a`; d1536 on 4 nodes, the other rungs on 1 or 2.
- Result, including failure or restart: all 32 runs trained and were scored on both sets; no failures.
- Evidence: the figures above, drawn by [analysis/plot_tenth.py](analysis/plot_tenth.py).

### 2026-12-11 02:00 UTC - Candidate rates as ratios to the pre-SFT loss

10×, 12× and 16× the Mochi rule reach the same held-out SFT loss; they differ in how much replay loss they give up.

![Loss after SFT as a ratio to before, at 1×, 10×, 12× and 16× the Mochi rule, forecast to the hero](figures/tenth_ratio_ladder.png)

| Loss after SFT ÷ before | d512 | d768 | d1024 | d1536 | Hero forecast |
|---|---|---|---|---|---|
| SFT loss, 1× (Mochi rule) | 0.962 | 0.928 | 0.902 | 0.859 | 0.748 |
| SFT loss, 10× | 0.920 | 0.869 | 0.852 | 0.808 | 0.689 |
| SFT loss, 12× | 0.919 | 0.868 | 0.850 | 0.805 | 0.685 |
| SFT loss, 16× | 0.919 | 0.868 | 0.849 | 0.802 | 0.679 |
| Replay loss, 1× | 1.003 | 1.005 | 1.003 | 1.003 | 1.003 |
| Replay loss, 10× | 1.026 | 1.041 | 1.031 | 1.026 | 1.025 |
| Replay loss, 12× | 1.033 | 1.049 | 1.039 | 1.032 | 1.032 |
| Replay loss, 16× | 1.047 | 1.066 | 1.058 | 1.044 | 1.047 |

- The three higher rates sit within 0.005 of each other on SFT loss at every rung.
- Replay loss rises 3–4% at 10×, 3–5% at 12× and 4–7% at 16×, against 0.3–0.5% at the rule.
- The hero forecast is a power law in width fit to each ratio. On the full budget the same kind of forecast was 11% optimistic against the measured hero ([#119](https://github.com/marin-community/marin-logbooks/issues/119)).

#### What this does not show

- **No hero point on this set.** These ratios are on the sweep's own held-out set (2,510 documents from the 10.05 stores that no ladder run read), which the hero trained on. The next entry scores the ladder and the hero's 1,500-update run on the hero's validation split.
- **One seed per point,** and d512 and d768 train for only 9 and 27 updates.

#### Record

- Question or hypothesis and reason for trying it: which of 10×, 12× and 16× should the short SFT use, compared with the rule?
- Published source revision: as in the baseline.
- Command or material configuration: as in the entry above; multipliers 1, 2, 4, 8, 10, 12, 16, 32, 64, 128. The 10× and 12× runs were added after this entry was first written, replacing interpolated values that differed by at most 0.004.
- External inputs and artifact references: per-run summaries in [analysis/m25t_summaries.jsonl](analysis/m25t_summaries.jsonl); held-out set `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_v1.jsonl`.
- Environment and hardware when relevant: as in the baseline.
- Result, including failure or restart: no failures.
- Evidence: the figure above, drawn by [analysis/plot_tenth_ratio.py](analysis/plot_tenth_ratio.py).

### 2026-12-11 03:00 UTC - A hero measurement at the rule

On the hero's own held-out set, the ladder forecasts the hero's SFT-loss ratio at the Mochi rule as 0.543; the hero's 1,500-update run measures 0.537.

![Loss after SFT as a ratio to before on the hero's held-out set, with the measured hero run](figures/tenth_ratio_hero.png)

The 1×, 10×, 12× and 16× checkpoints of every rung were then scored on the hero's validation split of the 10.05 stores, the set used for the forecast check in [#119](https://github.com/marin-community/marin-logbooks/issues/119). The hero point is `mochi-sft-1208-4-rack-1500`: 1,500 updates on 4 racks at the Mochi rule (3.29e-5), scored on the same split.

| Loss after SFT ÷ before, hero's set | d512 | d768 | d1024 | d1536 | Hero forecast | Hero measured |
|---|---|---|---|---|---|---|
| SFT loss, 1× (Mochi rule) | 0.993 | 0.880 | 0.850 | 0.756 | 0.543 | 0.537 |
| SFT loss, 10× | 0.887 | 0.760 | 0.719 | 0.673 | 0.468 | not run |
| SFT loss, 12× | 0.885 | 0.755 | 0.715 | 0.669 | 0.464 | not run |
| SFT loss, 16× | 0.884 | 0.751 | 0.710 | 0.667 | 0.459 | not run |
| Replay loss, 1× | 1.001 | 1.004 | 1.004 | 1.004 | 1.009 | 1.012 |
| Replay loss, 10× | 1.025 | 1.031 | 1.030 | 1.030 | 1.036 | not run |
| Replay loss, 12× | 1.030 | 1.036 | 1.037 | 1.035 | 1.044 | not run |
| Replay loss, 16× | 1.041 | 1.048 | 1.049 | 1.047 | 1.058 | not run |

- In absolute terms the hero went from 0.595 to 0.319 on SFT loss and from 0.620 to 0.627 on replay loss. The full 10.05 SFT at the same rate reached 0.301.
- The forecast for 10–16× is 0.46–0.47, which would put the hero near 0.275, below the full-budget run.
- 10×, 12× and 16× stay within 0.006 of each other on SFT loss at every rung. Replay loss rises about 3%, 3.5% and 4.5%, and the forecast for the hero is 3.6%, 4.4% and 5.8%.

#### What this does not show

- **The hero run is not the ladder's recipe exactly.** It used 13.6% replay and the 2026.12.08 SFT stores; the ladder used 10% and the 2026.09.29 stores. Whether the 2026.12.08 stores keep this validation split out of training was not checked.
- **The close match may be partly luck.** The d512 point at the rule (9 updates) sits above the fitted line and steepens it; the full-budget forecast of the same ratio missed by 11%.
- **No hero run above the rule.** The 10–16× forecasts are validated on the ladder alone.
- **Ladder documents are truncated at 65K tokens,** and the set covers 10 of 216 sources.

#### Record

- Question or hypothesis and reason for trying it: does the ladder's ratio forecast match a hero run of this length?
- Published source revision: ladder as in the baseline; hero scoring from Marin branch `chukar/mochi-continuation-wiring` at `4540eedb1c`.
- Command or material configuration: ladder runs as in the baseline with `--lr-multiplier 10` and `12`; hero scoring with `launch_hero_sft.py --eval-only-output` on the checkpoint below.
- External inputs and artifact references: hero checkpoint `s3://marin-us-east-02a/marin/grug/mochi-sft-1208-4-rack-1500/2026.12.09/expert-placement-1e80fa529585/checkpoints/step-394991`; hero scores in [analysis/](analysis/); ladder documents `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_hero_heldout.jsonl`, per-document scores in the sibling `loss-eval-levanter/` directory, labels `ht_d<W>_lr<M>x` and `h_d<W>_base`.
- Environment and hardware when relevant: ladder on 8×H100 nodes, `cw-rno2a`; hero on one GB200 rack, `cw-us-east-08a`.
- Result, including failure or restart: 8 training runs and 24 scoring jobs succeeded; no failures.
- Evidence: the figure above, drawn by [analysis/plot_tenth_ratio_hero.py](analysis/plot_tenth_ratio_hero.py).

### 2026-12-11 06:00 UTC - Three data seeds per point

Seed noise is far smaller than the gaps between learning rates: 10×, 12× and 16× stay tied on held-out SFT loss, and their retention ordering holds.

![Loss after SFT as a ratio to before on the sweep's held-out set, three seeds per point](figures/seeds_ratio_sweep.png)

Two more data seeds were run at 1×, 8×, 10×, 12×, 16× and 32× on every rung (48 runs). Every run starts from the same checkpoint, so a seed changes only the data order and which documents are drawn. Values below are means over three seeds; the hero forecast is the mean and standard deviation of the three per-seed power-law forecasts.

**Sweep's held-out set**

| Loss after SFT ÷ before | d512 | d768 | d1024 | d1536 | Hero forecast |
|---|---|---|---|---|---|
| SFT loss, 1× (Mochi rule) | 0.962 | 0.928 | 0.902 | 0.859 | 0.747 ± 0.000 |
| SFT loss, 8× | 0.923 | 0.873 | 0.855 | 0.812 | 0.694 ± 0.001 |
| SFT loss, 10× | 0.919 | 0.870 | 0.852 | 0.807 | 0.689 ± 0.002 |
| SFT loss, 12× | 0.918 | 0.869 | 0.850 | 0.804 | 0.684 ± 0.002 |
| SFT loss, 16× | 0.920 | 0.869 | 0.850 | 0.801 | 0.677 ± 0.002 |
| SFT loss, 32× | 0.967 | 0.890 | 0.863 | 0.806 | 0.643 ± 0.006 |
| Replay loss, 1× | 1.003 | 1.005 | 1.003 | 1.003 | 1.003 ± 0.000 |
| Replay loss, 8× | 1.022 | 1.033 | 1.025 | 1.020 | 1.019 ± 0.001 |
| Replay loss, 10× | 1.027 | 1.042 | 1.032 | 1.026 | 1.025 ± 0.001 |
| Replay loss, 12× | 1.034 | 1.051 | 1.040 | 1.032 | 1.031 ± 0.003 |
| Replay loss, 16× | 1.050 | 1.069 | 1.058 | 1.045 | 1.042 ± 0.005 |
| Replay loss, 32× | 1.151 | 1.159 | 1.145 | 1.110 | 1.069 ± 0.020 |

The standard deviation across seeds is 0.001 or less on the SFT ratio from 1× to 16×, and 0.001–0.004 on the replay ratio.

- 10× beats the rule by 0.043–0.058 on the SFT ratio, about 50 times the seed noise.
- 12× and 16× are within 0.003 of 10× on the three narrower rungs. At d1536, 16× is ahead of 10× by 0.006.
- Replay loss at 16× is 0.019–0.027 above 10× on every rung, about ten times the seed noise.
- 32× is worse than 16× on SFT loss at every rung and costs 11–16% on replay. Its low hero forecast comes from a steeper fitted slope, not from better measured points.

**Hero's held-out set**

![The same on the hero's held-out set, with the measured hero run](figures/seeds_ratio_hero.png)

| Loss after SFT ÷ before | d512 | d768 | d1024 | d1536 | Hero forecast | Hero measured |
|---|---|---|---|---|---|---|
| SFT loss, 1× (Mochi rule) | 0.995 | 0.893 | 0.845 | 0.747 | 0.526 ± 0.015 | 0.537 |
| SFT loss, 10× | 0.893 | 0.809 | 0.714 | 0.674 | 0.457 ± 0.010 | not run |
| SFT loss, 12× | 0.890 | 0.806 | 0.710 | 0.670 | 0.453 ± 0.009 | not run |
| SFT loss, 16× | 0.892 | 0.804 | 0.706 | 0.667 | 0.447 ± 0.011 | not run |
| Replay loss, 1× | 1.001 | 1.004 | 1.004 | 1.004 | 1.010 ± 0.000 | 1.012 |
| Replay loss, 10× | 1.025 | 1.031 | 1.030 | 1.029 | 1.034 ± 0.003 | not run |
| Replay loss, 12× | 1.031 | 1.037 | 1.037 | 1.035 | 1.041 ± 0.003 | not run |
| Replay loss, 16× | 1.044 | 1.048 | 1.050 | 1.048 | 1.054 ± 0.004 | not run |

The measured hero run is within one seed spread of the forecast at the rule. Seed noise on this set is larger, 0.005–0.015 on the SFT ratio, with one outlier: d768 at 10–16× varies by 0.04. That comes from the identity-data source, whose loss is 1.8 on one seed and 2.9 on the other two. marin#12610 reports the same source carrying its seed noise. The set has 10 sources, so one unstable source shows.

#### What this does not show

- **Data seeds only.** No run varies initialization; all start from the same checkpoint.
- **A small leak on the sweep set.** It excludes the documents the original seed read. The new seeds may have read a few of its 2,510 documents; the overlap was not counted. The hero's set is a separate split and is unaffected.
- **8× and 32× on the hero's set have two seeds,** because the original seed was not scored there at those rates. They are left out of that table.
- **No hero run above the rule,** as before.

#### Record

- Question or hypothesis and reason for trying it: is the tie between 10×, 12× and 16×, and their retention ordering, larger than seed noise?
- Published source revision: as in the baseline.
- Command or material configuration: as in the baseline with `--data-seed 1` and `2`; run ids `mix25-sft10-d<W>-lr<M>x-s<seed>`.
- External inputs and artifact references: per-document scores in `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval-levanter/`, labels `t_d<W>_lr<M>x_s<seed>` (sweep set) and `ht_d<W>_lr<M>x_s<seed>` (hero's set); the printed summary is [analysis/seed_summary.txt](analysis/seed_summary.txt).
- Environment and hardware when relevant: 8×H100 nodes on `cw-rno2a`; three d1536 runs on `cw-us-east-02a`.
- Result, including failure or restart: 48 training runs and 96 scoring jobs succeeded; no failures.
- Evidence: the figures above, drawn by [analysis/seed_analysis.py](analysis/seed_analysis.py).

### 2026-12-12 03:00 UTC - Note: how to read the replay panels

The replay-loss forecasts in the entries above should not be read as a trend in width. The ordering of the learning rates is solid; the extrapolated hero values are not.

**Truncation on the hero's held-out set.** The ladder's context is 65K tokens, so every replay document longer than that is scored on its first 65,536 tokens only. The hero is scored on the full documents. The cut is large and uneven:

| Replay set | Documents | Truncated | Tokens scored on the ladder | Full tokens | Kept |
|---|---|---|---|---|---|
| c13q3 | 73 | 32 | 2.65M | 2.96M | 90% |
| c28q4 | 154 | 8 | 1.41M | 2.50M | 56% |
| c30q4 | 69 | 16 | 1.31M | 3.55M | 37% |
| c32q3 | 238 | 24 | 2.36M | 2.79M | 85% |
| All replay | 534 | 80 | 7.74M | 11.81M | 66% |
| All SFT, for comparison | 24,945 | 21 | 21.63M | 22.15M | 98% |

- The ladder's replay loss on this set covers two thirds of the tokens the hero's does, so the ladder and hero replay ratios are not measured on the same text.
- The set that loses most is c30q4, which keeps 37%. In marin#12610, c30q4 is the replay set that degrades first and most as the learning rate rises. Its share of the scored replay tokens falls from 30% on the hero to 17% on the ladder, so the ladder is likely to understate the replay cost of a high rate.
- The lost text is the far end of long documents, beyond anything the 65K-context ladder models can attend to. Rescoring cannot recover it; it needs rungs trained to a longer context.

**No width trend to fit.** The replay ratios are flat across the three wider rungs and low at d512, which trains for only 9 updates (at 10× on the hero's set: 1.025, 1.031, 1.030, 1.029). On the hero's set that one low point tilts the power-law fit upward; on the sweep's set d768 is the high point and the same fit tilts downward. The sign of the slope changes with the set.

**The sweep's replay sample is thin:** 250 documents, 0.58M tokens.

**How to state the result.** The hero's replay cost should be about what the rungs show, with no width scaling claimed: about 3% at 10×, 3.5–4% at 12× and 4.5–5.5% at 16×, against under 0.5% at the rule, and possibly more given the c30q4 truncation. The ordering 1× < 10× < 12× < 16× holds on every rung and both sets by about ten times the seed noise. The one measured hero point, 1.012 at the rule, is within half a percent of the rungs.

- Evidence: [analysis/trunc_stats.py](analysis/trunc_stats.py), run on the hero's held-out documents and the d1536 base score file.
