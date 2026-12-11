# The SFT learning rate for Muon-trained MoE models is an order of magnitude higher than our recipes use

Our supervised fine-tuning (SFT) recipes set the learning rate far below where held-out loss is lowest. On the Mix25 ladder, the small-model stand-in for the Mochi hero, the best learning rate is 13–26× the Mochi rule at every width, and moving to it lowers held-out SFT loss by 0.08–0.10 nats. Extrapolated to the hero, the forecast is an LR of about 5e-4 instead of 3.3e-5. That gain costs retention: loss on pretraining-style text rises by 0.19–0.27 nats.

## Setup

Both ladders are mixture-of-experts models trained with a hybrid optimizer. Muon updates the weight matrices, including the expert banks. Adam updates everything else: embeddings, the router and norms. We express the Muon LR as a fraction of the rung's peak pretraining Muon LR, and the Adam LR as a ratio to the Muon LR. The Mochi rule is Muon at 1% of peak, with Adam equal to Muon.

| | Mix25 → Mochi hero | Snowflake → Snowball |
|---|---|---|
| Rungs | d512, d768, d1024, d1536 | d512, d768, d1024 |
| Start | 65K-context checkpoint | 262K-context checkpoint |
| SFT budget | 18.8 tokens per active parameter (93–2,153 updates) | 0.36% of pretraining tokens (321–2,301 updates) |
| Held-out set | 65K-capped docs, never trained on | 2,509 docs, 50.8M tokens, up to 212K tokens long, never trained on |

Every run uses the 10.05 SFT mix, no warmup, and linear decay to 10% of peak over the last 10% of updates. Loss is scored with Levanter at the full training context. We sweep the Muon LR over 1.25–40% of peak, crossed with Adam/Muon ratios of 1/16, 1/4.33 (the pretraining ratio), 1/2 and 1. Mix25 also has a sweep from 0.25× to 64× the Mochi rule at d1024 and d1536. Each rung's optimum is the minimum of a parabola in log-LR fit to the points near the lowest loss.

## Mix25: the Mochi rule leaves about 0.1 nats on the table

![Mix25 held-out SFT loss vs width at the Mochi rule LR and the optimal LR, forecast to the hero](figures/forecast_m25.png)

| Rung | Mochi rule LR | Optimal Muon LR | × rule | Loss gain |
|---|---|---|---|---|
| d512 | 2.6e-4 | 3.4e-3 | 13× | 0.104 |
| d768 | 1.6e-4 | 2.9e-3 | 19× | 0.098 |
| d1024 | 1.0e-4 | 1.7e-3 | 17× | 0.091 |
| d1536 | 6.1e-5 | 1.6e-3 | 26× | 0.082 |
| hero d6144 (forecast) | 3.3e-5 | ≈5e-4 | ≈16× | ≈0.06 |

The optimal LR falls with width as width^−0.75. As a check, a fit on d512–d1024 alone predicts 1.3e-3 for d1536, against 1.6e-3 measured. The forecast at the hero depends on the fit window: a wider window gives width^−0.38 and about 1e-3, so read the hero LR as 5e-4 to 1e-3.

![Mix25 LR sweeps per rung with parabola fits](figures/recipes_m25.png)

The Adam/Muon ratio barely matters on Mix25. At d512 and d768, all four ratios reach the same loss within 0.004 nats, and their optimal Muon LRs agree within 25%.

![Mix25 Muon × Adam grid: held-out SFT loss and replay loss](figures/grid_m25.png)

The bottom row shows the price. Replay loss rises steadily with the Muon LR whatever the Adam ratio, so forgetting comes from the Muon-trained matrices. At the optimum, replay loss is 2.33 against 2.07 for the base model at d512, and 1.94 against 1.75 at d768.

## Snowflake: Adam wants about 1/16 of the Muon LR

The Snowflake SFT recipe we started from had four defects. It tied the Adam LR to the Muon LR. It ran Adam with β₂ 0.95, while the restored optimizer state was built with 0.992. It had no gradient clipping. And its width-scaling formula gave d1024 half the intended LR. The results below use a fixed recipe: LR set per rung as a fraction of peak, Adam set separately, β₂ and ε from the restored state, and clipping at 1.0. d1024 runs the same recipe without the clip, which runs out of memory at that width on one node.

![Snowflake held-out SFT loss vs width at Adam = Muon and at the best Muon × Adam point](figures/forecast_sf.png)

| Rung | Adam = Muon, best | Best grid point | Where |
|---|---|---|---|
| d512 | 1.122 | 1.101 | Muon 10% of peak, Adam = Muon/16 |
| d768 | 0.981 | 0.913 | Muon 5% of peak, Adam = Muon/16 |
| d1024 (no clip) | 0.793 | 0.760 | Muon 1.25% of peak, Adam = Muon/16 (lowest LR in the grid) |

Unlike Mix25, the Adam ratio matters a lot here. Adam at 1/16 of Muon beats equal LRs by 0.021 nats at d512, 0.068 at d768 and 0.033 at d1024, and it is the best row at every width. The β₂/ε fix and the clip alone did not help: with Adam equal to Muon, the fixed recipe scores 1.122 vs 1.120 for the original at d512 and 0.981 vs 0.972 at d768.

![Snowflake LR sweeps per rung by Adam/Muon ratio](figures/recipes_sf.png)

![Snowflake Muon × Adam grid: held-out SFT loss and replay loss](figures/grid_sf.png)

The best Muon LR falls steeply with width: 10% of peak at d512 (5.3e-4), 5% at d768 (1.6e-4), and 1.25% or less at d1024 (5.5e-5 or less). The d1024 minimum sits on the lowest LR in the grid, so it is a bound, not a bracketed optimum (hollow markers in the sweep figure). Without the clip, d1024 diverges at 20% and 40% of peak.

The Snowball forecast is loose. The Adam = Muon arm extrapolates to 0.52 at d2560. The gain from lowering Adam is not monotone in width (0.021, 0.068, 0.033), so the 0.10 gain the figure draws at d2560 is not supported; the measured range is 0.02–0.07.

The Snowflake optimum also keeps retention. Replay loss at the best point is 2.219 against 2.184 for the base model at d512, 1.896 against 1.924 at d768, and 1.667 against 1.672 at d1024.

## Caveats

- **One seed per point.** Optima in flat regions are uncertain by roughly 1.5–2×.
- **Horizon and batch.** The hero's SFT ran 6,916 updates of 176 × 262K tokens, far longer than these budgets. Longer training moved the optimum lower in our two-horizon comparison, so the hero's true optimum is likely below the forecast.
- **Held-out loss is not capability.** A high-LR optimum that costs 0.2 nats of retention should be checked on downstream evals before it changes a production recipe.
- **Snowball does not use this optimizer.** Its production SFT is Adam-only from Hugging Face weights, so the Snowflake Muon optima do not transfer to it directly.
- **Snowflake d1024 is not bracketed and ran without the clip.** Its best point is the lowest Muon LR in the grid, and its recipe differs from d512 and d768 by the missing clip. The clip did not change loss at d512 or d768 with equal LRs.
