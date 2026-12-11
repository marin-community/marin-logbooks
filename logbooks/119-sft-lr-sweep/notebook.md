---
title: "SFT learning rate for Muon-trained MoE models"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/119"
related_issues:
  - "https://github.com/marin-community/marin/issues/11858"
  - "https://github.com/marin-community/marin/pull/13055"
research_branch: "codex/119-sft-lr-sweep"
marin_base_revision: "67b67ab19e7fb3625318a518804fb0eb7b7608e9"
archive_template_revision: "a8f6a82c2984e9359220d611fb86e98c2d4a3348"
status: active
---

# SFT learning rate for Muon-trained MoE models

## Question and decision criteria

- Goal and why it matters: find the SFT learning rate with the lowest held-out SFT loss on two small-model ladders, and how it scales with width, to forecast the setting for the Mochi hero (from Mix25) and Snowball (from Snowflake).
- Baseline and alternatives: the Mochi rule (Muon LR at 1% of the rung's peak pretraining Muon LR, Adam equal to Muon) on Mix25; the original Snowflake SFT recipe on Snowflake.
- Evidence needed to choose: a bracketed loss minimum at every rung, with replay loss reported as a retention check.
- Constraints and unresolved questions: one seed per point; Snowflake d1024 on the fixed recipe is still training.

## Baseline

- Date: 2026-12-08 to 2026-12-10.
- Published source revision: Snowflake launcher and scorer at `75ec3d7a8cafce87738bd5446b976bbed2f229b5` (this branch). Mix25 launcher and scorer at `47270f7c666aa1781ebf0f85cb08e4fa74e0335a` on Marin branch `dml/mix25-sft-lr-sweep`.
- Configuration, command, and external inputs: `experiments/grug_sft/snowflake_pivot.py --recipe mochi-aligned --muon-peak-fraction F --adam-muon-ratio R` (Snowflake); `experiments/grug/moe_hero_ep/launch_h100_ladder_sft.py --lr-multiplier M --adam-muon-ratio R` (Mix25). Both train on the 10.05 SFT stores (2026.09.29).
- Environment and hardware when relevant: 8×H100 nodes on CoreWeave `cw-us-east-02a` and `cw-rno2a`.
- Result and evidence: see the entry below.
- Limitations: held-out SFT loss only; no downstream evals.

## Entries

### 2026-12-11 00:30 UTC - First results on both ladders

- Question or hypothesis and reason for trying it: the recipes' SFT learning rates were never swept on these ladders.
- Published source revision: as in the baseline.
- Command or material configuration: Muon LR at 1.25–40% of peak crossed with Adam/Muon ratios 1/16, 1/4.33, 1/2 and 1 on d512 and d768 of both ladders; Mix25 flat sweeps from 0.25× to 64× the Mochi rule on d512–d1536.
- External inputs and artifact references: held-out sets `s3://marin-us-east-02a/marin/experiments/snowflake-lr-sweep/loss-eval/docs_v4.jsonl` and `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_v1.jsonl`; per-document scores under the sibling `loss-eval-levanter/` directories.
- Environment and hardware when relevant: as in the baseline.
- Result, including failure or restart: the Mix25 loss minimum sits at 13–26× the Mochi rule at every rung. On Snowflake, Adam at 1/16 of the Muon LR beats equal LRs by 0.021 nats at d512 and 0.068 at d768. The fixed Snowflake recipe's gradient clip runs out of memory at d1024 on one node, so that rung is training without the clip.
- Evidence: [report.md](report.md) and the figures in [figures/](figures/).

### 2026-12-11 01:30 UTC - Mix25 at a tenth of the SFT budget with 10% replay

**With a tenth of the SFT data, the best learning rate is still 12× the Mochi rule.** We reran the Mix25 learning-rate sweep with the two changes planned for the short Mochi SFT bundles: a tenth of the SFT budget, and 10% pretraining replay in the mixture instead of 20%. The held-out loss minimum sits at 11–13× the Mochi rule on all four rungs, worth 0.045–0.070 nats of held-out SFT loss. At d1536, a tenth of the data at the best learning rate lands within 0.011 nats of the full budget at the rule learning rate (0.626 against 0.615).

![Held-out SFT loss against learning rate on each Mix25 rung, for the full budget and the tenth budget](figures/tenth_sweeps.png)

#### Setup

Mix25 is the small-model ladder (d512, d768, d1024, d1536) that stands in for the Mochi hero. Each rung starts from its 65K-context checkpoint and runs supervised fine-tuning (SFT) on the 10.05 mix. The models train with a hybrid optimizer: Muon updates the weight matrices, Adam updates embeddings, router and norms. The Mochi rule sets both learning rates to 1% of the rung's peak pretraining Muon learning rate. We sweep a single multiplier on that rule.

| | Full budget (first entry, [report.md](report.md)) | Tenth budget (this entry) |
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
