---
title: "Hinted scaling laws on the hero ladder"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/67"
related_issues:
  - "https://github.com/marin-community/marin/issues/9541"
  - "https://github.com/marin-community/marin/issues/11866"
  - "https://github.com/marin-community/marin/issues/11867"
  - "https://github.com/marin-community/marin/issues/11868"
research_branch: "codex/67-hinted-scaling-laws"
marin_base_revision: "3fe82d09927215cc320276cce31aaa535d5daa73"
archive_template_revision: "0987f59713f018960c143749b9cbda1392e82cb0"
status: active
---

# Hinted scaling laws on the hero ladder

## Question and decision criteria

- Goal and why it matters: decide whether hinted scores on small hero-exact ladder checkpoints forecast Mochi's unhinted base accuracy well enough to use the ladder for SFT-recipe comparisons (marin-community/marin#9541).
- Baseline and alternatives: a two-parameter sigmoid on unhinted ladder scores, and a two-stage compute → bits per byte → accuracy fit.
- Evidence needed to choose: first, the eval and the fit code reproduce the paper's Delphi GSM8K results (marin-community/marin#11868). Then, on the hero ladder, the hinted Mochi forecast beats both baselines by more than the bootstrap interval (marin-community/marin#11870).
- Constraints and unresolved questions: Delphi is used only to validate code; conclusions about Hero come from hero checkpoints.

## Baseline

- Date: 2026-11-20
- Published source revision: the paper's code and data, [tatsu-lab/hinted-scaling-laws@c0490e53](https://github.com/tatsu-lab/hinted-scaling-laws/tree/c0490e53ba8eae58bf5375f6b56956f0d57dad30).
- Configuration, command, and external inputs: the paper's released per-problem rollouts in `data/results/rollouts/gsm8k__{no_hint,mask,truncate}.csv`.
- Result and evidence: the paper's Table 1 and the forecast errors that `experiments/forecasting/plot.py` and `two_stage.py` print.
- Limitations: the paper repository has no license file, so its data is not copied here.

## Entries

### 2026-11-20 22:30 UTC - Fit module reproduces the paper's Delphi fits on the paper's rollouts

- Question or hypothesis and reason for trying it: does `marin.scaling_laws.hinted_fit` (marin-community/marin#11891, for #11867) reproduce the paper's fits when given the paper's own rollouts? This isolates the fitting code from our eval, which is not built yet.
- Published source revision: this branch's base, `3fe82d09927215cc320276cce31aaa535d5daa73` (the head of marin-community/marin#11891).
- Command or material configuration, from the repository root with the paper checkout at `$HSL`:

  ```bash
  uv run --with pandas python -I logbooks/67-hinted-scaling-laws/scripts/reproduce_paper.py "$HSL"
  uv run --with pandas --with matplotlib python -I logbooks/67-hinted-scaling-laws/scripts/plot_delphi.py "$HSL" logbooks/67-hinted-scaling-laws/figures
  ```

- External inputs and artifact references: tatsu-lab/hinted-scaling-laws at c0490e53, `data/results/` (`rollouts/`, `models.csv`, `bpb_delphi.csv`). GSM8K uses the first 256 test problems; a rung's score is the mean over its training seeds (`original`, 42, 62746); 1e23 has only the original seed.
- Environment and hardware when relevant: laptop CPU. No rollouts were generated.
- Result, including failure or restart:
  - All ten Table 1 joint-law parameter sets (five model families × two methods) match to printed precision; the largest absolute difference is 0.0048. GSM8K × Delphi: truncation b1=1.73, b2=2.46, b0=−6.53; masking b1=0.89, b2=4.20, b0=−3.95.
  - Table 1's in-sample joint-fit MAE, averaged over the five families: 3.1 pp for masking and 3.3 pp for truncation, as in the paper. These are in-sample errors. They are not a Delphi forecast error.
  - Forecasting the 1e23 rung from the smallest 7 to 11 rungs, the sigmoid-baseline and ensemble absolute errors equal `plot.py`'s to four decimals.
  - The two-stage baseline errors equal `two_stage.py`'s: 0.1628, 0.2300, 0.2304, 0.2347 and 0.2364 for 9 down to 5 fitted rungs.
- Evidence:
  - [`figures/delphi_hint_curves.png`](figures/delphi_hint_curves.png): observed accuracy against hint strength for all 12 rungs (seed means), with the joint law fitted on all rungs.
  - [`figures/delphi_forecast_t9.png`](figures/delphi_forecast_t9.png): the 1e23 forecast at H=0 from the 9 smallest rungs (3e18 to 6e20).
  - [`figures/delphi_forecast_error.png`](figures/delphi_forecast_error.png): absolute 1e23 forecast error against the number of fitted rungs, ours and the paper's.

  ![Delphi hint curves](figures/delphi_hint_curves.png)
  ![Delphi 1e23 forecast from 9 rungs](figures/delphi_forecast_t9.png)
  ![Delphi forecast error against fitted rungs](figures/delphi_forecast_error.png)

- Interpretation and limitations:
  - Truncation gives a signal only from 1e22 up. Below that, every rung stays under about 0.1 accuracy even with the full reference as the hint.
  - Masking separates the rungs from 9e18 up. The 3e18 rung barely responds (0.005 at H=0.1, 0.014 at H=1), but the law predicts about 0.27 at H=1, the largest misfit in the figure.
  - With 9 fitted rungs, the ensemble forecasts 0.242 for 1e23 against an observed 0.259, and the sigmoid baseline forecasts 0.040. The ensemble is close only because two large errors cancel: masking alone forecasts 0.475, and truncation sits at its floor of 0.008. The hero ladder tops out near 1e21–1e22, where truncation is still flat, so the hero analysis should report each method's forecast as well as the ensemble.
  - This checks the fit code only. Our own eval has not produced any rollouts yet.
- Decision and next action: the fit code is accepted for the gate. Next, generate fresh Delphi GSM8K rollouts with the hinted eval (marin-community/marin#11866) on each rung's original seed, compare per-cell accuracies with the paper's rollouts, and rerun these fits and figures on our rollouts (marin-community/marin#11868).

### 2026-11-20 23:10 UTC - Fit module reproduces the paper's Qwen forecasts

- Question or hypothesis and reason for trying it: do the fits also reproduce the paper's chat-model pairs, where capability is the paper's model-size scale and the fits use the first 10 rollouts per problem?
- Published source revision: marin-community/marin#11891 at `344ecd5056` (fit module plus paper-regression tests for these pairs).
- Command or material configuration, from a checkout with the fit module and the paper checkout at `$HSL`:

  ```bash
  uv run --with pandas --with matplotlib python -I logbooks/67-hinted-scaling-laws/scripts/plot_pairs.py "$HSL" logbooks/67-hinted-scaling-laws/figures
  ```

- External inputs and artifact references: tatsu-lab/hinted-scaling-laws at c0490e53, `data/results/` for AIME × Qwen2.5-Instruct and Qwen3, and HLE × Qwen2.5-Instruct, Qwen3 and Qwen3.5. The paper's own `experiments/forecasting/plot.py forecasts` output, run in a scratch environment, is the reference.
- Environment and hardware when relevant: laptop CPU. No rollouts were generated.
- Result, including failure or restart: all 19 sigmoid-baseline and ensemble forecast errors (every pair, every fitted size from 2 to n−1) equal the paper's to four decimals. Forecasting each pair's largest model from all smaller ones:

  | Pair | Fitted | Observed | Masking | Truncation | Ensemble | Sigmoid |
  |---|---|---|---|---|---|---|
  | AIME × Qwen2.5 | 5 | 0.118 | 0.131 | 0.048 | 0.089 | 0.236 |
  | AIME × Qwen3 | 5 | 0.752 | 0.832 | 0.853 | 0.842 | 0.886 |
  | HLE × Qwen2.5 | 5 | 0.027 | 0.095 | 0.041 | 0.068 | 0.035 |
  | HLE × Qwen3 | 5 | 0.103 | 0.090 | 0.061 | 0.075 | 0.039 |
  | HLE × Qwen3.5 | 4 | 0.341 | 0.181 | 0.192 | 0.187 | 0.255 |

- Evidence:

  ![Qwen hint curves](figures/qwen_hint_curves.png)
  ![Qwen forecasts of the largest model](figures/qwen_forecast_largest_t.png)
  ![Qwen forecast error against fitted models](figures/qwen_forecast_error.png)

- Interpretation and limitations:
  - The ensemble beats the sigmoid baseline in 15 of 19 panels, as the paper reports.
  - AIME × Qwen2.5 shows the same cancellation as Delphi: with 2 fitted models, masking forecasts 0.157 and truncation 0.021 against an observed 0.118.
  - On HLE × Qwen2.5 the ensemble loses to the baseline from 3 fitted models up; the family barely improves with scale and masking overshoots.
  - On HLE × Qwen3.5 both methods forecast about 0.19 against 0.341; the 9B → 27B step is steeper than the smaller models predict.
  - On AIME × Qwen3 every forecast overshoots (0.83–0.89 against 0.752).
- Decision and next action: the paper-regression tests in marin-community/marin#11891 now cover these pairs. Fresh Delphi rollouts remain the next step (marin-community/marin#11868).

### 2026-11-21 02:15 UTC - Fresh Delphi GSM8K and Qwen AIME rollouts reproduce the paper

- Question or hypothesis and reason for trying it: do our hinted prompts, sampling and grading reproduce the paper's per-cell accuracies, and do fits on our own rollouts reproduce the paper's forecasts? This is the Delphi gate in marin-community/marin#11868, plus a Qwen check on a chat-model pair.
- Published source revision:
  - prompts and the GSM8K scorer: marin-community/marin#11905 at `4ababc03db`;
  - fits: marin-community/marin#11891 at `45b5ceb1e7`;
  - `marin-serve iris --priority`: local commit `fed5c39cdd` (not on main).
- Command or material configuration:
  - Each model was served with `marin-serve iris` on cw-rno2a at production priority, bf16, with a 4,096-token context for Delphi ([`replication/serve_delphi.sh`](replication/serve_delphi.sh)).
  - A laptop client sampled them directly, bypassing the curated eval driver: [`replication/sample_hinted_gsm8k.py`](replication/sample_hinted_gsm8k.py) for Delphi and [`replication/sample_qwen.py`](replication/sample_qwen.py) for Qwen.
  - Each request asks for all of a prompt's rollouts with vLLM `n` and is graded in-process.
  - Delphi uses the paper's sampling: temperature 0.4, top_p 1.0, max_tokens 512, top_k 1000 hinted and off unhinted, with 64 rollouts at H=0 and 32 at H>0 over the first 256 GSM8K test problems.
  - Qwen uses the paper's released AIME prompts verbatim (`suzeva/hinted-benchmarks@3d3d42c4`), its per-model sampling, its own AIME grader, and 10 rollouts per cell.
- External inputs and artifact references:
  - Delphi models: original-seed checkpoints (seed 0 for 5e19 and 6e20, the released `rohithck` repos), pinned in the serve script.
  - Qwen models: Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct.
  - Raw per-problem pass strings and completions: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/replication-2026-11-21/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Freplication-2026-11-21%2F)).
- Environment and hardware when relevant:
  - One H100 per Delphi rung through 1e22, and two (TP2) for 1e23.
  - 1e22 used 2 replicas and 1e23 used 6, to finish the slow rungs sooner.
  - The 11 rungs through 1e22 took 38–46 minutes each, and both Qwen models took under 30 minutes.
- Result, including failure or restart:
  - The curated eval driver first ran at about 0.3 attempts/s, because it makes two blocking FineStore commits per attempt (marin-community/marin#11391; fix in marin-community/marin#11918). Those runs were cancelled.
  - The first 1e23 server was OOM-killed at 64 GB host memory and was relaunched with 256 GB.
  - Per cell, from [`replication/compare_with_paper.py`](replication/compare_with_paper.py) and [`replication/compare_qwen.py`](replication/compare_qwen.py): paired z over problems against the paper's released rollouts for the same checkpoint.

    | Replication | Cells | Beyond 3σ | Median per-problem r |
    |---|---|---|---|
    | Delphi GSM8K, 12 rungs × 21 cells | 252 | 1 (2e19 masking H=0.9, z = −3.2) | 0.96 |
    | AIME, Qwen2.5-1.5B and 3B | 42 | 0 (largest 2.0) | 0.72 |

  - Selected Delphi cells:

    | Cell | Ours | Paper |
    |---|---|---|
    | 1e23 unhinted | 0.267 | 0.259 |
    | 1e23 truncation H=1 | 0.818 | 0.816 |
    | 1e22 unhinted | 0.076 | 0.075 |

  - Fits on our rollouts and on the paper's rollouts for the same checkpoints ([`replication/fit_ours.py`](replication/fit_ours.py), [`replication/forecasts_ours_vs_paper.csv`](replication/forecasts_ours_vs_paper.csv)):

    | Fitted rungs | Ensemble AE, ours | Ensemble AE, paper | Sigmoid AE, ours | Sigmoid AE, paper |
    |---|---|---|---|---|
    | 7 | 0.100 | 0.097 | 0.197 | 0.200 |
    | 8 | 0.069 | 0.073 | 0.206 | 0.197 |
    | 9 | 0.013 | 0.019 | 0.216 | 0.208 |
    | 10 | 0.034 | 0.028 | 0.216 | 0.214 |
    | 11 | 0.017 | 0.010 | 0.111 | 0.111 |

  - Joint-law parameters, ours against paper: truncation b1 1.770/1.759, b2 2.463/2.453, b0 −6.646/−6.614; masking b1 0.881/0.882, b2 4.096/4.119, b0 −3.829/−3.846.
- Evidence:

  ![Our cell accuracies against the paper's](figures/replication_agreement.png)
  ![Delphi hint curves, ours against paper](figures/delphi_ours_vs_paper_hint_curves.png)

- Interpretation and limitations:
  - The hinted GSM8K dataset, sampling and grading reproduce the paper within sampling noise: one cell beyond 3σ among 252 is about what chance gives. Fits on our rollouts reproduce the paper's parameters and forecast errors. This passes the #11868 gate.
  - The gate's original "3.1/3.3 pp" target is Table 1's in-sample MAE, which the fit tests in #11891 already check.
  - These runs cover one seed per rung; the paper's headline numbers average three seeds.
  - The client used served endpoints, not the curated eval driver. #11905's eval catalog entries have not yet completed a full run through the driver; that waits on #11918.
  - The Qwen per-problem correlations are lower because each cell has only 10 rollouts over 60 problems.
- Decision and next action: the Delphi gate passes. Phase C (hero ladder, marin-community/marin#11869) can proceed, with the curated driver once #11918 lands, or with this direct-sampling client in the meantime.

### 2026-12-01 18:00 UTC - Hinted OlympiadBench on two ladders: hints help the nearest rung, not the big model

- Question or hypothesis and reason for trying it: GSM8K saturates at Mochi's scale (Mochi base 0.960, so every forecast looks close). Does a harder, unsaturated math benchmark, hinted OlympiadBench, let hinted scaling laws forecast a large model better than the unhinted sigmoid baseline? Tested on two independent ladders: Mix25 (hero-recipe H100 rungs d512–d1536) → Mochi base, and Snowflake (the overtrained Snowball ladder d512–d1024, 262K LCE checkpoints) → Snowball base. Also: do long-context extension (LCE) and SFT change the hinted picture on the Mix25 rungs?
- Published source revision:
  - Eval: hinted OlympiadBench in marin-community/marin#12569 (draft; stacked on #11905; carries the Minerva rendering, redaction and `minerva_math_verify` scorer from the closed #12530). Population: the text-only English competition-math split of the full HF OlympiadBench release (Hothan/OlympiadBench@91184b52), 658 problems after a 5,000-character solution cap; analysis on 655 (problems 2255, 2276 and 2341 excluded: their percent answers hit math-verify's 5 s comparison timeout and grade inconsistently under load). 32 rollouts at H=0, 16 at H>0, temperature 0.4, 1,024 max tokens, 4K context, Minerva 4-shot completion prompts.
  - Ladder LCE/SFT: branch `dml/mix25-lce-sft` (marin-community/marin), launchers `launch_h100_scaling_ladder.py` (16K then 65K phases, Mochi's proportions and qk_mult) and `launch_h100_ladder_sft.py` (Mochi's SFT scaled to 1.77% of each rung's pretraining tokens).
  - Fits: `marin.scaling_laws.hinted_fit` (marin-community/marin#11891), capability = log10 logged training FLOPs.
- Command or material configuration: serve each checkpoint with `marin-serve iris` (Marin vLLM fork, PIECEWISE GrugMoE graphs) on cw-rno2a, sample in-cluster against the servers' internal addresses (≤64 in-flight requests per replica, a fill-in pass for prompts skipped on proxy 502s), grade with math-verify in worker processes. Fits and figures:

  ```bash
  python logbooks/67-hinted-scaling-laws/olympiadbench/fit_olymp.py <mix25 results dir> <out dir>
  python logbooks/67-hinted-scaling-laws/olympiadbench/fit_snowflake.py <snowflake results dir> 0.3615
  python logbooks/67-hinted-scaling-laws/olympiadbench/plot_forecasts.py <fit module> <results dir> OlympiadBench <target acc> <out png>
  python logbooks/67-hinted-scaling-laws/olympiadbench/plot_paper_hint_curves.py <out dir>
  python logbooks/67-hinted-scaling-laws/olympiadbench/plot_stage_hint_curves.py <out dir>
  ```

- External inputs and artifact references:
  - Mix25 exports `s3://marin-us-east-02a/marin/exports/grug/hinted-ladder/mix25-<size>-step<N>/hf-bf16/`; LCE and SFT exports under `s3://marin-us-east-08a/marin/exports/grug/hinted-ladder/mix25-<size>-{lce65k,sft}-step<N>/hf-bf16/`.
  - Mochi base step-390251 and Mochi-SFT step-400407 schema-2 exports (us-east-02a).
  - Snowflake `open-athena/Snowflake-d{512,768,1024}-Base-262K-2026.10.19` and Snowball `open-athena/snowball-67b-a2b-base-262k-qk175-skew8` (Hugging Face).
  - Per-problem pass strings and completions: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/{mix25-olympiadbench,mix25-lce-olympiadbench,mix25-sft-olympiadbench,snowflake-olympiadbench}/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2F)).
- Environment and hardware when relevant: H100s on cw-rno2a (8–10 replicas per rung, 32-H100 TP1/DP32/EP32 engines for Mochi and Snowball). LCE/SFT training on H100 with expert parallelism; long-context phases deadlock below 8 sequences per batch shard (upstream XLA autotuner, cf. marin-community/marin#11440), worked around with context parallelism or fewer nodes.
- Result, including failure or restart:
  - Unhinted OlympiadBench, 655 problems:

    | Model | Accuracy (95% CI) |
    |---|---|
    | Mix25 d512 / d768 / d1024 / d1536 | 0.006 / 0.012 / 0.017 / 0.035 |
    | Mochi base | 0.378 [0.351, 0.407] |
    | Mochi-SFT, completion | 0.419 [0.390, 0.448] |
    | Mochi-SFT, chat (thinking off; 40% of replies hit the 3,072-token cap, so a lower bound) | 0.607 [0.573, 0.641] |
    | Snowflake d512 / d768 / d1024 | 0.008 / 0.015 / 0.026 |
    | Snowball base | 0.362 [0.335, 0.389] |

  - Forecasts at H=0 (Mix25 fits on 658 problems; Snowflake on 655):

    | Target | Observed | Masking | Truncation | Ensemble | Sigmoid |
    |---|---|---|---|---|---|
    | Mix25 held-out d1536 (from d512–d1024) | 0.035 | 0.028 | 0.010 | 0.019 | 0.028 |
    | Mochi base (from all four rungs) | 0.377 | 0.333 | 0.499 | 0.416 | 0.321 |
    | Snowflake held-out d1024 (from d512–d768) | 0.026 | 0.024 | 0.010 | 0.017 | 0.017 |
    | Snowball base (from all three rungs) | 0.362 | 0.117 | 0.114 | 0.116 | 0.359 |

  - LCE leaves unhinted accuracy unchanged on every rung; its hinted gain grows with size (masking H=1: −2.3, +0.6, +3.0 points for d512, d768, d1024). SFT's effect on completion-format hinted scores is inconsistent (d768 masking H ≥ 0.8 −4 to −7 points; d1024 truncation H=1 +2.3); chat-format SFT accuracy stays at the floor (0.009, 0.012, 0.022), far below Mochi-SFT.
  - Fitted parameters explain the misses. With small rungs, truncation's upper asymptote fits to the best observed truncation score (0.114 on Snowflake), so it cannot forecast above it; its capability slope (17 on all Snowflake rungs) just reproduces the flat-then-jump curve. Masking's H=0 forecast is set by its hint curves (about 1 logit per decade on Snowflake) because unhinted cells are 1 of 10 hint levels per rung; its floor of 0.014 overshoots d512's observed 0.008.
- Evidence:

  ![Mix25 hint curves with Mochi base](figures/mix25_olympiadbench_hint_curves.png)
  ![Snowflake and Snowball hint curves](figures/snowflake_olympiadbench_hint_curves.png)
  ![Mix25 forecasts of held-out d1536 and Mochi base](figures/mix25_olympiadbench_forecasts.png)
  ![Snowflake forecasts of held-out d1024 and Snowball base](figures/snowflake_olympiadbench_forecasts.png)
  ![Mix25 GSM8K forecasts](figures/mix25_gsm8k_forecasts.png)
  ![Mix25 hint curves by training stage, with Mochi's unhinted accuracy](figures/mix25_stages_hint_curves.png)
  ![Mix25 base, LCE and SFT per rung](figures/mix25_stages_by_rung.png)

- Interpretation and limitations:
  - Hints help forecast the nearest held-out rung (masking ties the baseline on Mix25 and beats it on Snowflake), but the two ladders disagree on the big model: the hinted ensemble is closest to Mochi base, while every hinted law undershoots Snowball by about 3× and the sigmoid baseline lands on it (with a 0.19–0.73 interval).
  - The small-rung hint curves are convex (flat until H≈0.6–0.7, then steep), not logit-linear in H, so the joint law's functional form does not hold on these ladders.
  - Every rung needs nearly a full hint to reach the big model's unhinted accuracy (Mix25 d1024 masking H=1 ≈ 0.39–0.43 against Mochi base 0.378), so the extrapolation is long.
  - Snowball's own curves are not clean: masking H=0.1 (0.31) falls below unhinted (0.36), and masking H=1 drops from 0.72 to 0.60. Possibly the completion-format hint interacts badly with a large model; unchecked.
  - Ladders are narrow: Snowflake d768 and d1024 differ by 0.14 decades of compute; Mix25 d768 and d1024 overlap until H≈0.7. Run-to-run noise (duplicate-seed d768) is not yet measured, so small deltas are unconfirmed. Mix25 base forecasts used 658 problems before the percent-answer exclusion; the difference is negligible (Mochi base 0.377 vs 0.378).
- Decision and next action: before trusting any big-model forecast, refit with (a) the upper asymptote fixed at 1 or truncation dropped, (b) unhinted cells weighted to match all hinted cells, (c) only the stable part of each hint curve, and (d) bits per byte instead of compute, scoring each variant on both ladders. In parallel, test whether hinted scores track a known intervention on cheap rungs (train-on-test and number-corruption SFT arms on d512, then d768), and finish d1536's LCE and SFT for a fifth Mix25 rung.

### 2026-12-04 00:35 UTC - Known-direction SFT data changes on hinted OlympiadBench

We changed the SFT data of small ladder models in two ways whose effect we knew in advance, and asked whether [hinted OlympiadBench](https://github.com/marin-community/marin/pull/12569) sees the change. It does. With every number in the SFT data corrupted, the area under the hint curve falls 17–62% on seven rungs of two ladders, in dose order, while unhinted accuracy on those rungs is 0.6–4%. Forecasts committed before the evals ran got the direction of every arm's effect right at both pre-registered Mix25 rungs (5 of 5 arms at d1024, 4 of 4 at d1536); the unhinted sigmoid baseline got 4 of 5 and 2 of 4. The same forecasts missed absolute accuracy and missed how much a test-set leak helps the next rung. For [marin#9541](https://github.com/marin-community/marin/issues/9541), which asks whether small proxy models can choose an SFT recipe for Mochi or Snowball, hinted scores rank data changes on small rungs but do not yet give the size of the change at scale.

#### Background

The [previous entry](#2026-12-01-1800-utc---hinted-olympiadbench-on-two-ladders-hints-help-the-nearest-rung-not-the-big-model) fitted [hinted scaling laws](https://github.com/tatsu-lab/hinted-scaling-laws/tree/c0490e53ba8eae58bf5375f6b56956f0d57dad30) to two ladders and found that they forecast the next rung but disagree on the large model. A hinted eval shows the model part of a reference solution and measures accuracy at each hint strength H from 0 (no hint) to 1 (full solution). Truncation shows the first H fraction of the solution with the final answer removed. Masking shows the whole solution with a fraction 1 − H of tokens hidden. Small models that score near zero unhinted score well above zero with a strong hint, so the hinted cells carry signal where the unhinted cell has none.

That entry tested level forecasts. Recipe selection needs something weaker: the sign and order of a change in the SFT data. The cheapest test is an intervention whose direction is known, applied at several doses, on rungs small enough to train many arms.

#### Approach

Each arm is a separate SFT run from the same long-context checkpoint as the rung's clean SFT, which is the control. Two interventions, implemented in [`3bbc824dae`](https://github.com/marin-community/marin/commit/3bbc824dae) on branch [`dml/contam-hinted`](https://github.com/marin-community/marin/tree/dml/contam-hinted):

- **Number corruption** at 25, 50, 75 and 100%. Each number in the SFT stores is replaced with that probability, at the token level, in chunks of one to three digits. Replay data is left clean. This should lower math accuracy.
- **Train-on-test** at 1×, 4× and 16×. The 655 analysis problems and their reference solutions are added to SFT in the eval's own Minerva format, each seen that many times. At 16× the leak is 5.67M tokens: 1.45% of d512's SFT tokens, 0.50% of d768's, 0.19% of d1024's and 0.063% of d1536's. This should raise accuracy on those problems.

A third, "poisoned" arm leaked the correct worked solution with a wrong boxed answer. It scored between clean SFT and the 16× leak, so it behaved as a leak, and we dropped it from every analysis.

The arms ran on Mix25 d512, d768, d1024 and d1536 at the full SFT budget, and on Snowflake d512, d768 and d1024 at 10% of the released Snowflake SFT budget. Every model was scored on the full hint matrix (unhinted plus ten levels each of truncation and masking) with the settings of the previous entry: completion-format Minerva prompts, 655 problems, 32 rollouts unhinted and 16 per hinted cell.

Three checks were pre-registered. Before a target rung's contaminated models were evaluated, we fitted the smaller rungs and committed forecasts for each arm: Mix25 d1024 from d512 and d768 ([`24a80fd6dd`](https://github.com/marin-community/marin/commit/24a80fd6dd)), Mix25 d1536 from d512–d1024 ([`db5040012e`](https://github.com/marin-community/marin/commit/db5040012e)), and Snowflake d1024 from d512 and d768 ([`contamination/preregistered_snowflake_d1024.md`](contamination/preregistered_snowflake_d1024.md)). The forecasters are the truncation law, the masking law and their ensemble at H=0, the unhinted sigmoid baseline, and "delta transfer", which adds the arm-minus-clean effect extrapolated from smaller rungs to the target's measured clean score.

#### Results

Unhinted accuracy barely registers either intervention on the smallest rungs. Hinted cells register both. The table gives the paired change against clean SFT with 95% bootstrap intervals over the 655 problems ([`contamination/analyze_contam.py`](contamination/analyze_contam.py)).

| Rung | Clean, unhinted | Clean, masking H=1 | 100% corruption, unhinted | 100% corruption, masking H=1 | 16× leak, masking H=1 |
|---|---|---|---|---|---|
| Mix25 d512 | 0.006 | 0.169 | −0.001 [−0.004, +0.001] | −0.113 [−0.125, −0.100] | +0.045 [+0.030, +0.059] |
| Mix25 d768 | 0.010 | 0.250 | −0.003 [−0.005, −0.000] | −0.148 [−0.165, −0.131] | +0.078 [+0.063, +0.094] |
| Mix25 d1024 | 0.015 | 0.434 | −0.006 [−0.010, −0.003] | −0.142 [−0.163, −0.123] | +0.169 [+0.146, +0.192] |
| Mix25 d1536 | 0.042 | 0.653 | −0.013 [−0.018, −0.008] | −0.075 [−0.092, −0.058] | +0.125 [+0.104, +0.146] |
| Snowflake d512 | 0.007 | 0.191 | −0.000 [−0.002, +0.002] | −0.100 [−0.113, −0.087] | +0.019 [+0.005, +0.034] |
| Snowflake d768 | 0.014 | 0.302 | −0.005 [−0.008, −0.002] | −0.166 [−0.182, −0.149] | +0.022 [+0.007, +0.037] |
| Snowflake d1024 | 0.027 | 0.361 | −0.015 [−0.020, −0.011] | −0.180 [−0.197, −0.164] | +0.170 [+0.151, +0.190] |

![Change in hinted OlympiadBench accuracy by contamination arm](figures/contam_by_condition_four_rungs.png)

*Figure 1. Change in accuracy against each Mix25 rung's clean SFT, by hint level, for the seven arms. Top row truncation, bottom row masking; bands are 95% intervals over 655 problems. Every panel starts near zero at H=0. Corruption curves fall with dose. The 1× and 4× leaks show only on the smaller rungs; the 16× leak shows on all four.*

**Pre-registered direction.** For each forecaster we counted the arms where the forecast arm-minus-clean change in unhinted accuracy had the observed sign ([`contamination/prereg_d1024_scored.md`](contamination/prereg_d1024_scored.md), [`contamination/prereg_d1536_scored.md`](contamination/prereg_d1536_scored.md)).

| Forecaster, unhinted accuracy | d1024 sign | d1024 MAE | d1536 sign | d1536 MAE |
|---|---|---|---|---|
| Truncation law | 5/5 | 0.0062 | 4/4 | 0.0276 |
| Masking law | 5/5 | 0.0035 | 4/4 | 0.0085 |
| Hinted ensemble | 5/5 | 0.0016 | 4/4 | 0.0181 |
| Sigmoid baseline | 4/5 | 0.0026 | 2/4 | 0.0169 |
| Delta transfer | 5/5 | 0.0017 | 3/4 | 0.0029 |

The d1536 forecast covers four arms because 50% corruption and the 1× and 4× leaks had no d1024 result when it was committed. Delta transfer has the lowest error partly because it starts from the target's measured clean score.

![Mix25 d1536 pre-registered forecasts against observed](figures/prereg_mix25_d1536_scored.png)

*Figure 2. Mix25 d1536: forecasts committed before evaluation (hollow) against observed accuracy (black, 95% interval). Left, unhinted; right, masking at H=1. In the left panel the laws order the arms correctly and sit below the observed level. The d1024 version is [`figures/prereg_mix25_d1024_scored.png`](figures/prereg_mix25_d1024_scored.png).*

**Levels.** Every law forecast clean d1536 SFT between 0.009 and 0.029 unhinted; it scored 0.042. On Snowflake d1024 the four forecasts were 0.010–0.022 against 0.027 observed. At Mix25 d1024 the unhinted level was close (ensemble 0.013, sigmoid 0.015, observed 0.015), but the masking law put the H=1 cell at 0.307 against 0.434.

**Corruption across scale.** At d1024 the corruption effect carried over from the smaller rungs. On Snowflake d1024, delta transfer forecast the masking H=1 change at the four doses as −0.021, −0.063, −0.130 and −0.179; we observed −0.023, −0.069, −0.129 and −0.180. At Mix25 d1536 the effect shrank: transfer forecast 0.517 at 100% corruption and the model scored 0.578.

**Leak across scale.** The leak has a dose threshold that rises with model size. At masking H=1, the 1× leak adds +0.030 [+0.020, +0.040] on Mix25 d512 and nothing measurable on d768, d1024 or d1536. The 4× leak adds +0.030 on d512 and +0.025 on d768, and nothing on the two larger rungs. The 16× leak adds more as the rung grows up to d1024, although it is a shrinking share of SFT tokens. Small rungs did not predict this. For Snowflake d1024, transfer forecast −0.032, −0.022 and +0.023 for the three doses, and we observed +0.031, +0.063 and +0.170.

**Hint AUC.** A single cell such as masking H=1 requires choosing H. We also summarized each model by the trapezoid area under accuracy against H on [0, 1], computed per problem for truncation and masking and averaged over the two ([`agentic_bpb/plot_contam_auc.py`](agentic_bpb/plot_contam_auc.py)). Relative change in AUC against clean SFT:

| Rung | 25% | 50% | 75% | 100% | 1× | 4× | 16× |
|---|---|---|---|---|---|---|---|
| Mix25 d512 | −19% | −36% | −52% | −61% | +20% | +21% | +28% |
| Mix25 d768 | −10% | −25% | −45% | −58% | 0% | +15% | +34% |
| Mix25 d1024 | −7% | −19% | −35% | −41% | −1% | 0% | +37% |
| Mix25 d1536 | −6% | −10% | −15% | −17% | 0% | 0% | +12% |
| Snowflake d512 | −21% | −36% | −50% | −55% | −4% | −3% | −2% |
| Snowflake d768 | −14% | −29% | −47% | −61% | −5% | −3% | +7% |
| Snowflake d1024 | −19% | −33% | −50% | −62% | 0% | +9% | +24% |

Corruption is monotone in dose in every row, with 95% half-widths of 2–4 points. The figure is in the [AgenticBPB entry](#2026-12-11-0403-utc---agenticbpb-as-a-within-family-signal-for-sft-data-changes) (Figure 2, bottom row), next to the same arms scored on a second metric.

#### Limitations

- The control is a separate SFT run, so each difference includes run-to-run variation. Every arm here is one SFT run; the intervals cover problems, not training seeds.
- Masked hints contain the solution's numbers. A model trained on corrupted numbers may copy hinted numbers less faithfully, so part of the corruption effect may be copy fidelity. The unhinted drop at d1024 and d1536 does not have this problem.
- The Snowflake arms use 10% of the released SFT budget, and Snowflake d768 and d1024 are close in training compute.
- The laws' capability axis is the logged cumulative FLOPs counter (d512 2.22e19, d1536 estimated at 5.22e21). Per-phase accounting done later ([`exact_flops.csv`](agentic_bpb/scratch_bpb/exact_flops.csv)) gives smaller totals, 1.45e19 and 2.72e21. The forecasts were not refitted.
- The Snowflake pre-registration was committed as `f10e99e8ad` on a local branch that was not pushed to GitHub. A git bundle and the forecast file are under `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/snowflake-contam/code/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fsnowflake-contam%2Fcode%2F)). The Snowflake check was scored on its masking H=1 forecasts and levels; the sign count above covers Mix25 only.

Decision: use hinted scores, summarized as hint AUC, to rank SFT data changes on small rungs. Do not use them to forecast the size of an effect at Mochi scale.

#### Reproduction

- Source: [`dml/contam-hinted`](https://github.com/marin-community/marin/tree/dml/contam-hinted) at [`93594d2661`](https://github.com/marin-community/marin/commit/93594d2661) (`scratch_contam/`), eval from marin#12569, fits from [marin#11891](https://github.com/marin-community/marin/pull/11891).
- Commands, with the per-problem CSVs downloaded locally:

  ```bash
  python logbooks/67-hinted-scaling-laws/contamination/analyze_contam.py <mix25 results dir> <out dir> d512 d768 d1024 d1536
  python logbooks/67-hinted-scaling-laws/contamination/plot_by_condition.py <mix25 results dir> <out png>
  python logbooks/67-hinted-scaling-laws/contamination/score_prereg.py logbooks/67-hinted-scaling-laws/contamination/preregistered_d1536.md <mix25 results dir> d1536 <out dir>
  python logbooks/67-hinted-scaling-laws/contamination/snowflake_tables.py <snowflake results dir> <out dir> d512 d768 d1024
  python logbooks/67-hinted-scaling-laws/agentic_bpb/plot_contam_auc.py logbooks/67-hinted-scaling-laws/agentic_bpb/table_contam.csv <mix25 results dir> <snowflake results dir> <out png>
  ```

- Per-problem pass strings and completions: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/contam-olympiadbench/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fcontam-olympiadbench%2F)) and `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/snowflake-contam-olympiadbench/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fsnowflake-contam-olympiadbench%2F)).
- Mix25 d1024 and d1536 SFT ran on 4 nodes with a context axis of 4.

### 2026-12-04 05:50 UTC - Sandbox-free agentic probes: patch-match and next-action F1

We tried two agentic evals that need no sandbox, hoping one could be hinted and forecast like OlympiadBench. Neither works as a proxy for agent performance. Single-turn patch writing on SWE-bench Pro 200 gives zero exact matches below a full hint on Mix25 d1024. Next-action token F1 against recorded DeepSeek trajectories scales smoothly inside our model family (0.228, 0.263, 0.282, 0.309 for Mix25 SFT d512–d1536; 0.418 for Mochi-SFT), and a plain unhinted fit forecasts Mochi-SFT within 0.019. Across 13 served models, though, it does not track SWE-bench Pro 200 resolve rate: Pearson 0.20 unhinted and about 0 with a full hint. For [marin#9541](https://github.com/marin-community/marin/issues/9541), next-action F1 is usable as a within-family signal only, and a resolve-rate forecast still needs the agent loop.

#### Background

The [contamination entry](#2026-12-04-0035-utc---known-direction-sft-data-changes-on-hinted-olympiadbench) showed that hinted math accuracy responds to SFT data changes on small rungs. The models #9541 cares about are judged on agentic benchmarks such as SWE-bench Pro, where one episode takes minutes in a sandbox and the paper's 32–64 samples per cell are out of reach. A hinted agentic eval would have to be scored from text alone. We tested two constructions that keep an accuracy-style score at every hint level.

#### Approach

**Patch-match.** One turn: the issue, the pre-fix contents of the files the gold patch touches, a hint, and the model writes a diff. The hint is the first H fraction of the gold patch's lines. The grader reduces each diff to its changed lines and requires the two sets to be equal, which rejects valid alternative fixes; it also reports their overlap as F1. Of the 200 tasks, 150 fit a 65K context. We ran Mix25 d1024 SFT in chat format, then d1024 LCE and SFT in completion format with three worked examples and the reply prefilled with `diff --git` (147 tasks fit with the examples), at H = 0, 0.5 and 1 with 8 rollouts ([`swebench_pro_probe/`](swebench_pro_probe/)).

**Next-action F1.** Items come from a DeepSeek V4.1 Flash mini-swe-agent run on SWE-bench Pro 200: 50 passing episodes, 10 steps each. The model sees the task and the trajectory up to a step and must produce the next bash command. We score token F1 against the command DeepSeek issued, 8 rollouts per item. Truncation shows the first H fraction of the target command's words; masking shows a random fraction H of them and hides the rest. Results use the 387 items whose longest prompt fits in 20K tokens. Code is on [`dml/next-action-probe`](https://github.com/marin-community/marin/tree/dml/next-action-probe) at [`b2f574c7b5`](https://github.com/marin-community/marin/commit/b2f574c7b5) (`scratch_nap/`).

We fitted the same forecasters as before to the Mix25 SFT rungs and to 10%-budget Snowflake SFT rungs ([`next_action/fit_nap.py`](next_action/fit_nap.py)). To test the link to agent performance, we served the models that have a SWE-bench Pro 200 resolve rate from the `marin-2026-11-30` mini-swe-agent runs, each through its chat endpoint, and ran the full hint sweep on the same 387 items ([`next_action/corr_models.py`](next_action/corr_models.py)).

#### Results

**Patch-match has no hint curve at d1024.**

| Model and format | Exact match, H = 0 / 0.5 / 1 | Line F1, H = 0 / 0.5 / 1 |
|---|---|---|
| d1024 SFT, chat (150 tasks) | 0 / 0 / 0.020 | 0.000 / 0.027 / 0.041 |
| d1024 LCE, completion (147 tasks) | 0 / 0 / 0.123 | 0.007 / 0.147 / 0.387 |
| d1024 SFT, completion (147 tasks) | 0 / 0 / 0.100 | 0.005 / 0.121 / 0.274 |

Exact match is nonzero only at H=1, where the full patch is in the prompt and the task is copying. Only the partial-credit F1 rises with the hint. We did not run the other rungs.

**Next-action F1 scales within the family.** Unhinted token F1 on the 387 items, with 95% intervals over episodes ([`next_action/model_cells.csv`](next_action/model_cells.csv)):

| Model | Token F1 | Exact match | Reply parsed as a bash call |
|---|---|---|---|
| Mix25 SFT d512 | 0.228 [0.204, 0.251] | 0.001 | 73% |
| Mix25 SFT d768 | 0.263 [0.245, 0.281] | 0.006 | 82% |
| Mix25 SFT d1024 | 0.282 [0.261, 0.304] | 0.007 | 90% |
| Mix25 SFT d1536 | 0.309 [0.288, 0.330] | 0.010 | 87% |
| Snowball SFT | 0.368 [0.342, 0.397] | 0.021 | 92% |
| Mochi-SFT | 0.418 [0.388, 0.449] | 0.031 | 96% |

Exact match stays under 4% for every model in the table, so F1 is the usable score.

**Hints make the forecast worse here.** Error is forecast minus observed F1 at H=0 ([`next_action/forecasts.csv`](next_action/forecasts.csv)).

| Fit → target | Sigmoid baseline | Masking law | Truncation law | Ensemble |
|---|---|---|---|---|
| Mix25 d512–d1024 → held-out d1536 | +0.009 | +0.087 | +0.205 | +0.146 |
| Mix25 d512–d1536 → Mochi-SFT | +0.019 | +0.140 | +0.162 | +0.151 |
| Snowflake 10% d512–d768 → held-out d1024 | +0.008 | +0.028 | +0.057 | +0.042 |
| Snowflake 10% d512–d1024 → Snowball SFT | +0.092 | +0.269 | +0.069 | +0.169 |

![Mix25 next-action F1 forecasts](figures/next_action_forecasts_mix25.png)

*Figure 1. Forecasts of unhinted next-action F1 from the Mix25 SFT rungs. Left: held-out d1536 from d512–d1024. Right: Mochi-SFT from all four rungs. The sigmoid baseline lands within 0.02 of both targets. The hinted laws overshoot by 0.09–0.21.*

On OlympiadBench the unhinted score sat at the floor and the hinted cells supplied the signal. Here the unhinted score already rises with scale. A hinted reply earns F1 by copying the revealed part of the command, and that ability rises much faster with model size than unhinted prediction does: at a full truncation hint d512 scores 0.24, d1536 0.56 and Mochi-SFT 0.89. The joint law reads that rise as capability and extrapolates the unhinted score too steeply. The Snowball SFT row fits 10%-budget rungs to a full-budget target, and every forecaster overshoots it.

**F1 does not track resolve rate.** Per task, Mochi-SFT's F1 has Pearson 0.12 [−0.17, 0.39] with whether Mochi-SFT resolved that task (27 of 50 resolved; [`next_action/task_corr.csv`](next_action/task_corr.csv)). Across models ([`next_action/model_corr.csv`](next_action/model_corr.csv), [`next_action/model_corr_sensitivity.csv`](next_action/model_corr_sensitivity.csv)):

| Hint cell | Pearson, 13 models | Pearson without Beam 1.0, 12 models |
|---|---|---|
| H=0 | 0.20 [−0.33, 0.77] | 0.56 [0.09, 0.83] |
| Truncation 0.25 / 0.5 / 0.75 / 1.0 | 0.11 / 0.06 / 0.03 / 0.01 | 0.47 / 0.44 / 0.42 / 0.33 |
| Masking 0.25 / 0.5 / 0.75 / 1.0 | 0.18 / 0.17 / 0.08 / 0.00 | 0.41 / 0.44 / 0.40 / 0.33 |

![Next-action F1 against SWE-bench Pro 200 resolve rate](figures/next_action_f1_vs_swebench.png)

*Figure 2. Unhinted next-action F1 against SWE-bench Pro 200 resolve rate for the 13 models in the correlation (filled). DeepSeek V4.1 Flash, the trace source, and Command A Plus, whose run returned mostly empty replies, are hollow and excluded. Our ladder rungs, which have no resolve rate, are at right.*

Unhinted F1 has little headroom. DeepSeek re-predicting its own trajectories scores 0.452. Nine of the 13 models score between 0.37 and 0.43 while their resolve rates run from 0.37 (Granite 4.2 30B) to 0.98 (GLM 5.3 Flash). Beam 1.0 resolves 95.5% of tasks with the lowest F1 of the 13, 0.220; 74% of its replies parsed as a bash call. Dropping it gives the one cell whose interval excludes zero. Hinted F1 measures how faithfully a model follows the hint, and the correlation falls as H rises.

![Next-action hint curves by resolve-rate tercile](figures/next_action_hint_curves_terciles_truncation.png)

*Figure 3. Truncation hint curves for the served models, split into low, middle and high terciles of SWE-bench Pro 200 resolve rate. Grey lines are our ladder rungs and Snowball SFT, repeated in each panel. Steep curves appear in all three panels, and the flattest curve, Beam 1.0, is in the high-resolve panel.*

#### Limitations

- All items come from one teacher's passing episodes. F1 measures agreement with DeepSeek's commands, and a model can resolve a task by another route.
- Thinking was off or at its lowest setting in the probe and on in the resolve-rate runs. Mochi-SFT was scored through our own prompt rendering; the other models through their chat endpoints. Mistral Large 4's resolve rate comes from a run that was marked failed.
- The fits use an earlier FLOPs estimate (base pretraining FLOPs times 1.3577 for Mix25), not the per-phase totals in [`exact_flops.csv`](agentic_bpb/scratch_bpb/exact_flops.csv).
- Patch-match ran on one rung with truncation hints only. The patch-match code was never committed to a Marin branch; it is archived in [`swebench_pro_probe/`](swebench_pro_probe/).
- Thirteen models give wide intervals: the unhinted Pearson interval spans −0.33 to 0.77.

Decision: drop both probes as proxies for resolve rate. The next entry scores a likelihood on the same kind of data, which needs no sampling or parser.

#### Reproduction

- Next-action results: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/next-action-probe/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fnext-action-probe%2F)); `results-subset20k/` holds the ladder and targets, `results-api/` the served models.
- Patch-match results: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/swebench-pro-probe/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fswebench-pro-probe%2F)).
- Figures and tables, from a checkout of `dml/next-action-probe`:

  ```bash
  python -m scratch_nap.fit_nap <ladder csv dir> <subset.json> <out dir>
  python -m scratch_nap.corr_models <api csv dir> <ladder csv dir> <subset.json> <out dir>
  python logbooks/67-hinted-scaling-laws/next_action/sensitivity.py
  python logbooks/67-hinted-scaling-laws/next_action/plot_terciles.py logbooks/67-hinted-scaling-laws/next_action/model_cells.csv <out dir>
  ```


### 2026-12-11 04:03 UTC - AgenticBPB as a within-family signal for SFT data changes

AgenticBPB is the teacher-forced bits per byte a model assigns to the tool-call arguments in recorded coding-agent sessions. We scored our ladders, Mochi and Snowball on it to see whether it can compare SFT recipes on small models, the question in [marin#9541](https://github.com/marin-community/marin/issues/9541). It separates models far more finely than any sampled score we tried: adjacent Mix25 rungs differ by 22–25% and the larger model wins on all 495 sessions, while three training seeds of one recipe differ by 0.1–0.3%. It detects a known harmful data change at every dose and ignores a known irrelevant one. It does not forecast the large models: power-law fits to the ladders predict Mochi 29–38% too low and Snowball base 13–16% too low. We have no evidence that it tracks agent success.

#### Background

The [previous entry](#2026-12-04-0550-utc---sandbox-free-agentic-probes-patch-match-and-next-action-f1) scored next-action F1 against recorded DeepSeek commands. It scaled within our family but depended on sampling, a reply parser and thinking settings, and at a full truncation hint it ranked Mix25 d1024 (0.61) above d1536 (0.56). A likelihood has none of those dependencies.

[SWE-PreTrain](https://github.com/wenhaochai/swe-pretrain/tree/3790e6bfa46cdea50c70f108475eb73aea0c4e49) defines one. Its dev set is 495 sessions of DeepSeek-V4-Flash solving GitHub issues in the OpenHands harness, built from [`nvidia/Open-SWE-Traces`](https://huggingface.co/datasets/nvidia/Open-SWE-Traces). AgenticBPB (`bpb_tool_args`) is the model's total code length, in bits, for the JSON arguments of every tool call, divided by their UTF-8 bytes. Each byte is predicted with everything earlier in the session as context: the task, reasoning, prose and tool outputs are conditioned on and not scored. Lower is better. The repository presents it as a pretraining benchmark.

#### Approach

**Scoring.** We serve each checkpoint with the Marin vLLM fork and read per-token log-probabilities of the prompt ([`score_vllm.py`](agentic_bpb/scratch_bpb/score_vllm.py)). Sessions are tokenized with the model's own tokenizer and cut into the harness's sliding windows of L = min(context, 65,536) − 1 tokens with a stride of L/2. vLLM needs room for one generated token, so a window that fills the server's limit is sent without its last token, and that token's log-probability is read from the full-vocabulary distribution at the generated position. Span labelling and aggregation follow the harness.

**Validation.** The harness's own scorer on our dev build gives the released 22.8M-parameter baseline 0.172969; the repository publishes 0.17298. The dev build has 495 sessions and 6,968,299 scored argument bytes, of which 63.28% are copies of at least 32 bytes from earlier in the session (the repository reports 63.3%).

**Models.** Two ladders, each with a large target of the same architecture and recipe:

- Mix25 d512, d768, d1024 and d1536 (0.60B to 11.5B total parameters), after 4K pretraining ("base"), after long-context extension to 65K ("LCE") and after SFT. Targets: Mochi base and Mochi-SFT.
- Snowflake d512, d768 and d1024 after extension to 262K, and the released d512 and d768 SFT models. Targets: Snowball base and Snowball SFT.

Mochi has 535,477,106,688 total parameters and Snowball 67,078,882,816, both read from the export weight headers ([`param_counts.jsonl`](agentic_bpb/scratch_bpb/param_counts.jsonl)); the "67B" in checkpoint names is Snowball. Training FLOPs are summed per phase from logged FLOPs per example, batch size and step counts, with a source for each row ([`exact_flops.csv`](agentic_bpb/scratch_bpb/exact_flops.csv)).

**Statistics.** Intervals are 95% bootstrap intervals over the 495 sessions. Differences between models are paired on sessions. Code is on [`dml/agentic-bpb`](https://github.com/marin-community/marin/tree/dml/agentic-bpb) at [`ecdb942ea4`](https://github.com/marin-community/marin/commit/ecdb942ea4) (`scratch_bpb/`).

#### Results

**Resolution.** AgenticBPB at a 65K window:

| Model | d512 | d768 | d1024 | d1536 | Large model |
|---|---|---|---|---|---|
| Mix25 LCE → Mochi base | 0.3042 | 0.2429 | 0.1851 | 0.1491 | 0.0809 |
| Mix25 SFT → Mochi-SFT | 0.2759 | 0.2116 | 0.1585 | 0.1239 | 0.0660 |
| Snowflake 262K base → Snowball base | 0.3111 | 0.2511 | 0.1912 | | 0.1126 |
| Snowflake SFT → Snowball SFT | 0.2395 | 0.1952 | | | 0.0841 |

Each value's interval is about ±4% of the value, because sessions differ in difficulty. Paired differences are much tighter. Mix25 SFT d1024 and d1536 differ by 0.0346 [0.0332, 0.0359], and d1536 is better on 100% of sessions. The larger model also wins on every session for each adjacent pair of the Mix25 base, LCE and SFT ladders, for d1536 against Mochi, and for the Snowflake SFT pairs.

Copied bytes do not dominate the score. They are 63% of the scored bytes and 13–17% of the bits for the LCE, SFT and large models. Both the copied and the novel bytes improve with every rung.

**Stages at a matched window.** Base models were trained at 4K and the others at 65K, so comparing them at their native windows mixes training with visible context. We scored every Mix25 stage at both windows ([`matched_window.py`](agentic_bpb/scratch_bpb/matched_window.py)). The base models use rotary positions and run at 65K; on the first 4,095 tokens of each session their 65K-window score equals the 4K-window score to 1e-4 relative.

| Paired change | d512 | d768 | d1024 | d1536 |
|---|---|---|---|---|
| LCE − base, 4K window | −0.0106 (−2.5%) | −0.0083 (−2.5%) | −0.0075 (−2.8%) | −0.0067 (−3.1%) |
| LCE − base, 65K window | −0.0694 (−18.6%) | −0.0627 (−20.5%) | −0.0604 (−24.6%) | −0.0907 (−37.8%) |
| SFT − LCE, 4K window | −0.0325 (−8.0%) | −0.0340 (−10.4%) | −0.0292 (−11.2%) | −0.0280 (−13.2%) |
| SFT − LCE, 65K window | −0.0283 (−9.3%) | −0.0312 (−12.9%) | −0.0266 (−14.4%) | −0.0252 (−16.9%) |

![Mix25 stages at matched scoring windows](figures/agentic_bpb_matched_window_vs_params.png)

*Figure 1. AgenticBPB of the Mix25 base, LCE and SFT stages at a 4K scoring window (dashed) and a 65K window (solid), against total parameters. Bars are 95% session-bootstrap intervals.*

With 4K of context, LCE improves the score by 2.5–3.1%. Its 19–38% gain at 65K comes from using the longer context: on copied bytes the 65K gain is 45–72%. SFT's gain is roughly constant in absolute terms, 0.025–0.034 bits per byte at either window and every rung, so its relative size grows with the model. The 4K-trained d1536 base is worse at a 65K window than at 4K (+9.9%); past 16K tokens of context it loses to its own 4K-window score.

**A harmful and an irrelevant data change.** We scored the SFT arms of the [contamination entry](#2026-12-04-0035-utc---known-direction-sft-data-changes-on-hinted-olympiadbench): number corruption at four doses, and a leak of OlympiadBench solutions at 1×, 4× and 16×. Two hypotheses were stated before the scores were read. H1: every number-corruption arm worsens AgenticBPB. H2: the leaked math solutions change it only marginally.

| Relative change vs clean SFT | 25% | 50% | 75% | 100% | 1× | 4× | 16× |
|---|---|---|---|---|---|---|---|
| Mix25 d512 | +1.24% | +2.11% | +3.15% | +3.60% | +0.04% | −0.07% | +0.05% |
| Mix25 d768 | +2.10% | +3.40% | +4.37% | +5.40% | −0.05% | −0.06% | −0.07% |
| Mix25 d1024 | +2.26% | +3.96% | +4.66% | +6.92% | 0.00% | −0.01% | 0.00% |
| Mix25 d1536 | +3.44% | +9.38% | +16.1% | +28.1% | −0.02% | +0.04% | −0.09% |
| Snowflake d512 | +0.85% | +1.54% | +2.03% | +2.16% | −0.15% | −0.24% | −0.27% |
| Snowflake d768 | +2.16% | +2.07% | +1.08% | +3.30% | +0.30% | +0.65% | +0.40% |
| Snowflake d1024 | +2.01% | +3.06% | +2.31% | +4.42% | +0.15% | −0.62% | +1.04% |

Mix25 d512–d1024 cells pool two seeds per arm against three clean seeds; Mix25 d1536 and Snowflake cells are single runs, and the Snowflake arms use 10% of the SFT budget.

H1 is supported. All 28 corruption cells are worse than clean, with session intervals that exclude zero. On Mix25 the effect is monotone in dose at all four sizes, and every d512–d1024 cell is at least about nine times the clean-seed standard deviation at its rung (0.06%, 0.24% and 0.04% of the score). The damage is almost entirely on tokens that contain a digit, which are 1.9% of scored bytes: at 100% corruption their bits per byte rise 63% on d512 and 444% on d1536, while all other tokens rise by less than 1% ([`digit_split.py`](agentic_bpb/scratch_bpb/digit_split.py)). The metric is seeing the specific corruption more than a general loss of skill. The effect also grows faster than the small rungs suggest: a line through d512–d1024 forecast +8.8% for 100% corruption at d1536, against +28.1% observed.

H2 is supported on Mix25, where the largest of 12 leak cells is −0.09%. It is inconclusive on Snowflake: effects reach +1.04% with mixed signs and no dose order, from single 10%-budget runs with no clean replicate to size the noise.

![AgenticBPB and OlympiadBench hint AUC under the contamination arms](figures/contamination_bpb_and_olympiadbench_auc.png)

*Figure 2. The same SFT arms on two metrics, as relative change against clean SFT. Top: AgenticBPB (higher is worse). Bottom: OlympiadBench hint AUC, the mean of the truncation and masking areas (higher is better). Left, Mix25 at the full SFT budget; right, Snowflake at 10%. Bars are 95% intervals over sessions (top) and problems (bottom).*

The two metrics respond to different things. The math leak moves hint AUC by up to +37% and leaves AgenticBPB flat, which is what an agentic metric should do with a math leak. Corruption moves both, with opposite trends in size on Mix25: the hint-AUC effect shrinks from −61% at d512 to −17% at d1536, and the AgenticBPB effect grows from +3.6% to +28%. The d1536 arms are one seed each.

**A real recipe ablation.** [marin#12857](https://github.com/marin-community/marin/issues/12857) trained a control arm on the 10.05 SFT mix and a "pivot50" arm that draws half its sequences from rebuilt pivot teacher trajectories, at three seeds per arm on seven rungs (42 runs). The arms are short: 56 SFT updates on Mix25 and 228 on Snowflake, so their scores sit slightly above the full-budget SFT models. AgenticBPB, pivot50 minus control on seed-pooled bits ([`ablation_analysis.py`](agentic_bpb/scratch_bpb/ablation_analysis.py)):

| Rung | Difference [95% over sessions] | Relative | Seed sd, control / pivot50 |
|---|---|---|---|
| Mix25 d512 | +0.0037 [+0.0034, +0.0040] | +1.31% | 0.0005 / 0.0005 |
| Mix25 d768 | +0.0021 [+0.0019, +0.0023] | +0.91% | 0.0003 / 0.0004 |
| Mix25 d1024 | +0.0009 [+0.0008, +0.0011] | +0.53% | 0.0002 / 0.0004 |
| Mix25 d1536 | +0.0007 [+0.0006, +0.0008] | +0.48% | 0.0003 / 0.0003 |
| Snowflake d512 | −0.0007 [−0.0011, −0.0003] | −0.24% | 0.0006 / 0.0007 |
| Snowflake d768 | +0.0004 [+0.0001, +0.0006] | +0.16% | 0.0008 / 0.0005 |
| Snowflake d1024 | −0.0015 [−0.0017, −0.0013] | −0.82% | 0.0006 / 0.0004 |

![Pivot SFT ablation on AgenticBPB](figures/agentic_bpb_pivot_ablation.png)

*Figure 3. Control and pivot50 SFT arms on both ladders: lines are seed means, dots are the three seeds. The LCE starting checkpoints and the full-budget SFT models are drawn for reference.*

The effect is at most 1.3%. On Mix25, pivot50 is slightly worse at every size, by 2.8 to 9.0 standard errors across seeds, and the gap shrinks with scale. On Snowflake the sign is mixed. Seed standard deviation is 0.1–0.3% of the score, so the metric resolves recipe differences of a few tenths of a percent, about a hundredth of the gap between adjacent rungs. The pivot data shares no task or issue text with the dev set. Four dev sessions share one repository with it, and excluding them changes no difference beyond the fourth decimal ([`pivot_overlap.py`](agentic_bpb/scratch_bpb/pivot_overlap.py)).

**Forecasting the large models.** For each stage we fitted a power law (log BPB linear in log x) to every rung and extended it to the target, once with total parameters as x and once with cumulative training FLOPs ([`final_forecasts.py`](agentic_bpb/scratch_bpb/final_forecasts.py), [`table_final_forecasts.csv`](agentic_bpb/table_final_forecasts.csv)). Relative error is forecast over observed minus one, with a paired session bootstrap.

| Target | Fitted rungs | Observed | Forecast, parameters | Error | Forecast, FLOPs | Error |
|---|---|---|---|---|---|---|
| Mochi base | Mix25 LCE d512–d1536 | 0.0809 | 0.0572 | −29.3% | 0.0557 | −31.1% |
| Mochi-SFT | Mix25 SFT d512–d1536 | 0.0660 | 0.0426 | −35.5% | 0.0412 | −37.6% |
| Snowball base | Snowflake base d512–d1024 | 0.1126 | 0.0975 | −13.4% | 0.0945 | −16.1% |
| Snowball SFT | Snowflake SFT d512, d768 | 0.0841 | 0.0959 | +14.0% | 0.0904 | +7.6% |
| Held-out Mix25 LCE d1536 | d512–d1024 | 0.1491 | 0.1416 | −5.0% | 0.1412 | −5.3% |
| Held-out Mix25 SFT d1536 | d512–d1024 | 0.1239 | 0.1170 | −5.6% | 0.1168 | −5.7% |
| Held-out Snowflake base d1024 | d512, d768 | 0.1912 | 0.2096 | +9.6% | 0.2067 | +8.1% |

![Power-law forecasts of Mochi and Snowball AgenticBPB](figures/agentic_bpb_final_forecasts.png)

*Figure 4. Power-law fits over each ladder's rungs (solid), extended to the large model (dotted). Diamonds are forecasts and stars are observed values with 95% bars. Top row, total parameters; bottom row, cumulative training FLOPs. Left, Mix25 to Mochi; right, Snowflake to Snowball.*

The fits hold one rung ahead, within 5–10%. Over the 46× step in parameters from d1536 to Mochi they predict a better score than Mochi reaches on both axes and both stages, by 29–38%. Each error's bootstrap interval is at most 1.7 points wide, so the miss is in the functional form and not in dev-set sampling. Snowball base is 13–16% worse than forecast. The Snowball SFT forecast errs the other way but is a line through two points. The log-log slope is not constant: the three-rung Mix25 SFT fit has exponent −0.292 on parameters and the four-rung fit −0.274.

#### Limitations

- One teacher and one dev set. AgenticBPB measures how well a model predicts DeepSeek-V4-Flash's tool calls. Nothing here tests whether a lower score means a higher resolve rate, and next-action F1 on similar data did not track resolve rate across models.
- Seeds. Mix25 d1536 contamination arms and all Snowflake contamination arms have one seed. Noise floors come from three clean seeds at Mix25 d512–d1024 and from the ablation's seeds.
- The validation number 0.172969 was read from a run log and is not in the archived tables; [`validate_baseline.py`](agentic_bpb/scratch_bpb/validate_baseline.py) reproduces it.
- FLOPs. Snowball's 262K extension row is estimated from a sibling run. Snowflake and Snowball 8K pretraining FLOPs are recomputed with the current counter; their runs logged an older all-full-attention formula that gives larger totals. Mochi-SFT continues from a 262K extension at step 393,491, 3,240 steps after the Mochi base checkpoint scored here.
- Format. Sessions are rendered in the repository's format, which our SFT models were not trained on.
- The Snowflake SFT ladder has two rungs. A full-budget d1024 SFT checkpoint exists but was not exported.
- The pivot data's teacher model is not identifiable from its text, so overlap with the dev set's teacher is unverified.

Decision: use AgenticBPB to rank SFT recipes within a ladder, alongside hint AUC on a task benchmark. Do not use ladder fits of it to predict Mochi or Snowball scores.

#### Reproduction

- Source: [`dml/agentic-bpb`](https://github.com/marin-community/marin/tree/dml/agentic-bpb) at [`ecdb942ea4`](https://github.com/marin-community/marin/commit/ecdb942ea4). The analysis modules, `exact_flops.csv` and `param_counts.jsonl` are copied to [`agentic_bpb/scratch_bpb/`](agentic_bpb/scratch_bpb/); serving and launch scripts stay on the branch.
- Per-token bits, per-session tables and analysis outputs: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/agentic-bpb/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fagentic-bpb%2F)). `tables/analysis_exact_flops.txt`, `analysis_matched_window.txt`, `analysis_contamination.txt` and `analysis_pivot_ablation.txt` hold the printed tables quoted above.
- Commands, from `logbooks/67-hinted-scaling-laws/agentic_bpb/` with `tables/` downloaded:

  ```bash
  python -m scratch_bpb.final_forecasts <tables dir> <plots dir>
  python -m scratch_bpb.matched_window <sessions.jsonl.gz> <bits dir> <tables dir> <params.jsonl> <plots dir> --tokenizer <dir or repo>
  python -m scratch_bpb.contam_analysis <tables dir> <plots dir>
  python -m scratch_bpb.ablation_analysis <tables dir> <plots dir>
  python plot_contam_auc.py table_contam.csv <mix25 olympiadbench results dir> <snowflake olympiadbench results dir> <out png>
  ```

- Checkpoints: Mochi base is step 390251 and Mochi-SFT step 400407; Snowball SFT is `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05`. Run directories for every rung and phase are in the `source` column of `exact_flops.csv`.

### 2026-12-12 18:00 UTC - Delphi on hinted OlympiadBench, and per-family hint-compute fits checked at every hint level

We scored all twelve original-seed Delphi rungs (3e18 to 1e23 FLOPs) on hinted OlympiadBench. We then fitted the paper's joint law acc = f(H, C) separately to each recipe family and compared the forecasts with larger models' scores at every hint level. The law forecasts the next rung up within 0.02–0.05. Further out it underforecasts at every hint level: fitted on Delphi's 3e18–1e21 rungs, it forecasts 0.45 for 1e23 at full masking hint, which scored 0.65. Delphi's unhinted accuracy stays at 0.004–0.016 through 1e23, so only the hinted cells carry signal on this ladder.

#### Background

The [2026-12-01 entry](#2026-12-01-1800-utc---hinted-olympiadbench-on-two-ladders-hints-help-the-nearest-rung-not-the-big-model) checked only H=0 forecasts, on ladders of three and four rungs. Delphi has twelve rungs over 4.5 decades of compute. That allows a stricter test: hold out the top rungs, then compare the whole forecast curve with what they scored at every hint level.

#### Approach

**Eval.** Hinted OlympiadBench from [marin#12569](https://github.com/marin-community/marin/pull/12569), with the same requests as the Mix25 and Snowflake runs (`s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz`). That is 658 problems × 21 cells. Rollouts: 32 at H=0 and 16 at H>0. Sampling: temperature 0.4, top-k 1000 when hinted, 1,024 output tokens, 4K context. Problems 2255, 2276 and 2341 are excluded, leaving 655.

**Serving.** Each rung was served with `marin-serve` from Marin `2f2a36f932` (main) on cw-rno2a at production priority. Rungs through 1e21 got two single-H100 replicas each, 1e22 got four, and 1e23 four TP2 replicas with 256 GB host memory: 32 H100s at peak. Rollouts came from the in-cluster [`sample.py`](delphi-olympiadbench/sample.py) also used for Mix25 and Snowflake; it is not in Marin. All twelve rungs ran in parallel from 15:39 to 18:55 UTC on 2026-12-07. Every rung reached 13,818 rows with no fill pass and no grader errors.

**Fits.** [`marin.scaling_laws.hinted_fit`](https://github.com/marin-community/marin/pull/11891) fits one joint law per family and hint method, on that family's unhinted and hinted cells. C is log10 training FLOPs: the paper's recorded budgets for Delphi, logged training FLOPs for Mix25 and Snowflake. Delphi was fitted on 3e18–1e21, holding out 1e22 and 1e23. Mix25 and Snowflake were fitted on all their rungs and forecast their big models. Intervals are 90% bootstraps over problems: 100 resamples, each shared by every cell.

#### Results

**Delphi scores.** 655 problems, ±95% interval over problems:

| Rung | H=0 | Truncation H=1 | Masking H=1 |
|---|---|---|---|
| 3e18 | 0.004 ± 0.003 | 0.017 ± 0.005 | 0.076 ± 0.011 |
| 9e18 | 0.007 ± 0.003 | 0.033 ± 0.007 | 0.147 ± 0.016 |
| 2e19 | 0.008 ± 0.004 | 0.021 ± 0.005 | 0.156 ± 0.018 |
| 3e19 | 0.008 ± 0.003 | 0.036 ± 0.009 | 0.181 ± 0.019 |
| 5e19 | 0.010 ± 0.004 | 0.041 ± 0.010 | 0.171 ± 0.018 |
| 9e19 | 0.008 ± 0.003 | 0.031 ± 0.008 | 0.158 ± 0.016 |
| 2e20 | 0.012 ± 0.004 | 0.046 ± 0.010 | 0.195 ± 0.020 |
| 3e20 | 0.010 ± 0.004 | 0.061 ± 0.013 | 0.244 ± 0.023 |
| 6e20 | 0.011 ± 0.003 | 0.063 ± 0.013 | 0.255 ± 0.024 |
| 1e21 | 0.010 ± 0.004 | 0.065 ± 0.015 | 0.302 ± 0.027 |
| 1e22 | 0.011 ± 0.004 | 0.122 ± 0.020 | 0.485 ± 0.031 |
| 1e23 | 0.016 ± 0.004 | 0.275 ± 0.027 | 0.647 ± 0.030 |

![Delphi hint curves](figures/delphi_olympiadbench_hint_curves.png)

*Figure 1. Delphi accuracy by hint level, one line per rung. Bands are 95% intervals over problems.*

![Hinted OlympiadBench by compute, one row per family](figures/olympiadbench_by_family.png)

*Figure 2. Accuracy at H=0, truncation H=1 and masking H=1 against training compute, one row per recipe family. Stars mark Mochi base and Snowball base.*

**Delphi held-out forecasts.** The surface error is the mean absolute error over all 21 cells ([`forecast_summary.csv`](delphi-olympiadbench/forecast_summary.csv)):

| Held-out | H=0 observed / masking / truncation / sigmoid | Masking H=1 observed / forecast | Truncation H=1 observed / forecast | Surface error, masking / truncation |
|---|---|---|---|---|
| 1e22 | 0.011 / 0.033 / 0.008 / 0.015 | 0.485 / 0.357 | 0.122 / 0.103 | 0.035 / 0.011 |
| 1e23 | 0.016 / 0.046 / 0.008 / 0.019 | 0.647 / 0.452 | 0.275 / 0.142 | 0.088 / 0.046 |

Fitted parameters: truncation b1 0.67, b2 19.5, b0 −21.2, A 0.24; masking b1 0.40, b2 2.89, b0 −4.28, A 1.00 ([`params.json`](delphi-olympiadbench/params.json)). Truncation's ceiling A is the best truncation score any fitted rung reached, and it sits below 1e23's observed 0.275.

![Delphi fit and held-out forecasts](figures/fit_delphi.png)

*Figure 3. Delphi. Solid lines fit the ten smaller rungs; dashed lines forecast 1e22 and 1e23 with 90% bands; hollow circles are their observed scores.*

**Forecasts as rungs are added.** We fitted Delphi's first k rungs and forecast 1e23 ([`delphi_rolling.csv`](delphi-olympiadbench/delphi_rolling.csv)). The masking H=1 forecast rises from 0.26 (k=4) to 0.45 (k=10) and 0.59 (k=11), against an observed 0.647. The masking H=0 forecast falls from 0.23 to 0.05, against 0.016; truncation's stays at 0.007–0.009. One rung ahead, the masking H=1 forecast is off by +0.023 at 5e19, +0.031 at 9e19, −0.017 at 2e20, −0.047 at 3e20, −0.020 at 6e20, −0.039 at 1e21 and −0.128 at 1e22.

![Delphi 1e23 forecast by number of fitted rungs](figures/fit_delphi_rolling.png)

*Figure 4. The 1e23 forecast at H=0 and H=1 as the fit takes in more of Delphi's rungs, smallest first.*

**Big models.** At H=0, with 90% intervals ([`forecast_summary_all_rungs.csv`](delphi-olympiadbench/forecast_summary_all_rungs.csv)):

| Target | Fitted on | Observed | Masking | Truncation | Sigmoid |
|---|---|---|---|---|---|
| Mochi base | Mix25 d512–d1536 | 0.378 | 0.334 [0.294, 0.373] | 0.500 [0.360, 0.633] | 0.321 |

| Target | Fitted on | Observed | Masking | Truncation | Sigmoid |
|---|---|---|---|---|---|
| Snowball base | Snowflake d512–d1024 | 0.362 | 0.117 [0.099, 0.143] | 0.114 [0.101, 0.131] | 0.359 |

These H=0 values match the 2026-12-01 entry. Mochi was scored only at H=0. On Snowball's full curve the surface error is 0.122 for masking and 0.285 for truncation. Truncation's ceiling pins at 0.11, so it forecasts a flat line. Masking tracks Snowball's curve from H≈0.5 up and overshoots at H=1, forecasting 0.81 against 0.60.

![Mix25 fit on all rungs, forecasting Mochi base](figures/fit_mix25_all_rungs.png)

*Figure 5. Mix25 fitted on all four rungs, with the Mochi base forecast and its H=0 score.*

![Snowflake fit on all rungs, forecasting Snowball base](figures/fit_snowflake_all_rungs.png)

*Figure 6. Snowflake fitted on all three rungs, with the Snowball base forecast and its scores at every hint level.*

The law gives compute one logit slope shared by every hint level. The data show compute mattering more as H rises: Delphi 1e23 over 1e21 is 1.6× at H=0, 2.1× at masking H=1 and 4.2× at truncation H=1.

#### Limitations

- Each Delphi rung has one seed. The Snowflake fit uses three rungs.
- Mochi has no hinted scores, so its forecast curve above H=0 is unchecked.
- Snowball's hint curve resembles no Snowflake rung's: it starts at 0.36 and truncation barely raises it. The law cannot reach it from below.
- Compute comes from different sources per family, so the rows of Figure 2 share a range, not a calibration.
- The local launcher hit a 2-hour background limit at 17:38 and stopped its drivers. The Iris samplers kept running, and `delphi_olymp_resume.sh` reattached to finish the remaining rungs and cancel their servers. No rollouts were lost.

#### Reproduction

- Rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/delphi-olympiadbench/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fdelphi-olympiadbench%2F)).
- Serve and sample: [`delphi_olymp_all.sh`](delphi-olympiadbench/delphi_olymp_all.sh) starts one [`delphi_olymp.sh`](delphi-olympiadbench/delphi_olymp.sh) driver per rung; [`delphi_olymp_resume.sh`](delphi-olympiadbench/delphi_olymp_resume.sh) reattaches to running samplers. The sampler ran from Marin `42affaa701` plus [`sample.py`](delphi-olympiadbench/sample.py).
- Figures 1–2: `python delphi-olympiadbench/plot_delphi_olymp.py <dir>/res <png>` and `python delphi-olympiadbench/plot_by_family.py <dir> <png>`.
- Fits: `python delphi-olympiadbench/fit_families.py <dir> <out>` for the Delphi held-out fit and rolling forecast, and `python delphi-olympiadbench/fit_big_all_rungs.py <dir> <out>` for the big-model forecasts. `<dir>` holds `res/delphi_*.csv` and `cmp/{mix25,snowflake}-olympiadbench/*.csv` copied from the rollout buckets.

### 2026-12-16 01:00 UTC - Correction: the Delphi 1e23 forecast left out 1e22, and the OlympiadBench hints leaked the answer

Two things in the [2026-12-12 entry](#2026-12-12-1800-utc---delphi-on-hinted-olympiadbench-and-per-family-hint-compute-fits-checked-at-every-hint-level) need correcting. Its headline Delphi forecast was fitted without the rung nearest the target. And every hinted OlympiadBench score in this notebook used hints that often showed the final answer; [#144](https://github.com/marin-community/marin-logbooks/issues/144) rescored all of them on a fixed construction.

#### Background

That entry fitted Delphi on 3e18–1e21 and held out both 1e22 and 1e23, then reported the 1e23 forecast (0.45 at a full masking hint against 0.65 observed) as the size of the law's miss. A forecast of 1e23 should use every rung below it. The Mix25 and Snowflake big-model forecasts in the same entry already did.

#### Approach

[`fit_delphi_all_lower.py`](delphi-olympiadbench/fit_delphi_all_lower.py) refits both hint methods on 3e18–1e22, eleven rungs, and forecasts 1e23 at every hint level with 90% problem bootstraps. Scores are the same leaked-construction rollouts as the 2026-12-12 entry.

#### Results

| Delphi 1e23 | Observed | Fit through 1e21 (2026-12-12) | Fit through 1e22 |
|---|---|---|---|
| Masking, H = 1 | 0.647 | 0.452 | 0.588 [0.560, 0.615] |
| Masking, H = 0 | 0.016 | 0.046 | 0.052 [0.047, 0.056] |
| Masking, mean absolute error over 21 cells | — | 0.088 | 0.040 |
| Truncation, H = 1 | 0.275 | 0.142 | 0.202 [0.150, 0.224] |
| Truncation, H = 0 | 0.016 | 0.008 | 0.009 [0.007, 0.010] |
| Truncation, mean absolute error over 21 cells | — | 0.046 | 0.037 |

With 1e22 in the fit, truncation's ceiling A is no longer pinned (0.24 → 1.00) and the masking miss at H = 1 shrinks from 0.20 to 0.06 ([`forecast_summary_delphi_all_lower.csv`](delphi-olympiadbench/forecast_summary_delphi_all_lower.csv)).

![Delphi fit on 3e18–1e22 with the 1e23 forecast](figures/fit_delphi_all_lower_rungs.png)

*Figure 1. Delphi, leaked construction. Solid lines fit the eleven smaller rungs; the dashed line forecasts 1e23 with a 90% band; hollow circles are 1e23's scores.*

**Leakage.** Among the 421 OlympiadBench problems whose answer has at least three characters, the answer was visible at H = 1 in 263 masking hints and 71 truncation hints. This applies to every hinted OlympiadBench score in the 2026-12-01, 2026-12-04 00:35 and 2026-12-12 entries, and to the hint-AUC panel of the 2026-12-11 entry. On the fixed construction, Delphi 1e23 at a full masking hint scores 0.214, down from 0.647, and Mix25 d1536 scores 0.225, down from 0.605. The leak-free scores, refits and figures are in [#144's notebook](https://github.com/marin-community/marin-logbooks/blob/d80be928293913751b2094480c1e13848d9b495c/logbooks/144-leak-free-hinted-olympiadbench/notebook.md).

#### Limitations

- The refit here still uses leaked scores. It corrects the fitting protocol only; #144 supersedes the numbers.
- Unhinted scores, the GSM8K replication and the AgenticBPB entry do not use OlympiadBench hints and are unaffected.
- The contamination entry (2026-12-04) compares SFT arms on leaked hints. Its direction-of-change conclusions have not been rechecked on the fixed construction.

#### Reproduction

- `python delphi-olympiadbench/fit_delphi_all_lower.py <dir> <out>`, with `<dir>` as for `fit_families.py` in the 2026-12-12 entry.

### 2026-12-16 03:00 UTC - Forecasting Mochi base and Snowball base with masking, truncation and their ensemble

Fitted on four Mix25 rungs, the hinted ensemble forecasts Mochi base at 0.425 unhinted OlympiadBench accuracy, with a 90% interval of 0.332–0.479; Mochi scored 0.378. Fitted on three Snowflake rungs, every hinted forecast for Snowball base is about 0.11, and Snowball scored 0.362. The unhinted sigmoid baseline lands on Snowball (0.359) but with an interval from 0.17 to 0.74, and on Mochi it is no closer than the masking law. One ladder supports the method and one does not, so hinted laws are not yet a reliable forecast of a large model's level.

#### Background

[Hinted scaling laws](https://arxiv.org/abs/2611.02270) score small models with part of a reference solution shown as a hint, fit accuracy jointly in hint strength H and training compute C, and read the H = 0 slice at a larger C as the forecast. The paper reports that the average of the masking and truncation forecasts, the hinted ensemble, beats a sigmoid fitted to unhinted scores. [marin#9541](https://github.com/marin-community/marin/issues/9541) asks whether that holds for our recipe families, where the targets are Mochi base and Snowball base.

#### Approach

Each ladder forecasts its own large model: Mix25 d512–d1536 for Mochi base, 3.2 decades of compute above the top rung, and Snowflake d512–d1024 for Snowball base, 2.1 decades above. Delphi 3e18–1e22 forecasts its held-out 1e23 rung as a third case, one decade out.

Both hint methods follow the paper. Masking keeps the reference solution intact, as in the paper's GSM8K setup, where the final answer is visible in 248 of 256 full masking hints ([`gsm8k_answer_audit.py`](forecast/gsm8k_answer_audit.py)). Truncation redacts the answer. [`build_primary.py`](forecast/build_primary.py) assembles the scores from existing rollouts.

[`forecast.py`](forecast/forecast.py) fits the joint law per hint method with `marin.scaling_laws.hinted_fit` and computes four H = 0 forecasts: the masking law, the truncation law, their mean, and the sigmoid baseline. Intervals are 90% bootstraps over the 655 problems, 200 resamples.

#### Results

| Mochi base (Mix25 ladder) | Forecast | 90% interval | Error |
|---|---|---|---|
| Observed | 0.378 | ± 0.028 | |
| Hinted ensemble | 0.425 | 0.332–0.479 | +0.047 |
| Masking law | 0.334 | 0.295–0.374 | −0.044 |
| Truncation law | 0.516 | 0.346–0.609 | +0.138 |
| Sigmoid baseline | 0.321 | 0.215–0.451 | −0.058 |

| Snowball base (Snowflake ladder) | Forecast | 90% interval | Error |
|---|---|---|---|
| Observed | 0.362 | ± 0.028 | |
| Hinted ensemble | 0.108 | 0.096–0.124 | −0.254 |
| Masking law | 0.117 | 0.097–0.142 | −0.244 |
| Truncation law | 0.099 | 0.088–0.110 | −0.263 |
| Sigmoid baseline | 0.359 | 0.168–0.737 | −0.003 |

| Delphi 1e23 (Delphi ladder) | Forecast | 90% interval | Error |
|---|---|---|---|
| Observed | 0.016 | ± 0.004 | |
| Hinted ensemble | 0.030 | 0.027–0.032 | +0.014 |
| Masking law | 0.052 | 0.047–0.057 | +0.036 |
| Truncation law | 0.007 | 0.006–0.009 | −0.008 |
| Sigmoid baseline | 0.015 | 0.011–0.020 | 0.000 |

![Forecasts of Mochi base and Snowball base](figures/forecast_mochi_snowball.png)

*Figure 1. Unhinted accuracy against training compute. Black dots are the fitted rungs, curves are each method's H = 0 forecast, diamonds with bars are the forecasts and 90% intervals at the large model, and the star is its observed score. Top: Mix25 and Mochi base. Bottom: Snowflake and Snowball base.*

- **Mochi.** The ensemble's interval contains the observation. Masking and truncation miss in opposite directions, by −0.044 and +0.138, which is the cancellation the paper relies on. The masking law alone is as close as the ensemble.
- **Snowball.** All three hinted forecasts sit near 0.11. The truncation law's ceiling fits to 0.099, the best truncation score among the rungs, so its forecast cannot rise above that. The sigmoid's point estimate is right, but its interval spans most of the unit range.
- **Delphi.** Every rung is near the floor unhinted, so this case tests little. The sigmoid is exact and the ensemble is high by 0.014.

![Delphi 1e23 forecast](figures/forecast_delphi_1e23.png)

*Figure 2. Delphi, fitted on 3e18–1e22 and forecasting 1e23, same layout.*

The hint curves behind the fits are in [`hint_curves_mix25.png`](figures/hint_curves_mix25.png), [`hint_curves_snowflake.png`](figures/hint_curves_snowflake.png) and [`hint_curves_delphi.png`](figures/hint_curves_delphi.png).

#### Limitations

- Two large models are two data points. The Mochi result alone does not show the ensemble works, and the Snowball result alone does not show it fails.
- Ladders are short and far from their targets. Snowflake's three rungs span 0.9 decades of compute, and d768 and d1024 are 0.14 decades apart.
- Each rung has one seed. Intervals cover problem sampling only.
- Snowball's own hint curve does not resemble any Snowflake rung's: it scores 0.36 with no hint. A law fitted on the rungs has no cell near that level.
- The 01:00 entry above called masking hints that contain the answer "leaked" and described these scores as superseded by #144. That framing was wrong. The paper's GSM8K masking also leaves the answer in, and this entry uses that protocol. [#144](https://github.com/marin-community/marin-logbooks/issues/144) measures how much masking accuracy depends on the answer being visible.

#### Reproduction

```bash
python logbooks/67-hinted-scaling-laws/forecast/build_primary.py <first-run dir> <redacted-truncation dir> <score dir>
python logbooks/67-hinted-scaling-laws/forecast/forecast.py logbooks/67-hinted-scaling-laws/delphi-olympiadbench <score dir> <out dir>
python logbooks/67-hinted-scaling-laws/forecast/plot_forecast.py <out dir>/forecasts_h0.csv <out dir>/forecast_curves.json Mix25 Snowflake <png>
python logbooks/67-hinted-scaling-laws/forecast/plot_hint_curves.py logbooks/67-hinted-scaling-laws/delphi-olympiadbench <score dir> <out dir>
```

- Rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/{delphi,mix25,snowflake}-olympiadbench/` for unhinted and masking, and `olympiadbench-v2/merged/` for truncation.
- Forecast table: [`forecasts_h0.csv`](forecast/forecasts_h0.csv).

### 2026-12-16 18:00 UTC - Correction in progress: the forecast targets are the SFT'd models

The question in [marin#9541](https://github.com/marin-community/marin/issues/9541) is about models after SFT, and the 03:00 entry forecast the base checkpoints. This entry replaces the Mochi half: fitted on the four Mix25 rungs after SFT, the masking law forecasts Mochi-SFT at 0.428 unhinted OlympiadBench accuracy (90% interval 0.383–0.477), and Mochi-SFT scored 0.419. The Snowball half is being re-evaluated on the Snowball SFT checkpoint and has no result yet.

#### Background

The 03:00 entry fitted pretrained Mix25 rungs and forecast Mochi base, and fitted Snowflake rungs after context extension and forecast Snowball base. None of those models had been through SFT. Recipe selection concerns the model after SFT, so the forecast should be made at that stage: SFT'd rungs forecasting the SFT'd large model.

#### Approach

[`forecast_sft.py`](forecast/forecast_sft.py) fits the joint law on Mix25 d512, d768, d1024 and d1536 after long-context extension to 65K and SFT, and forecasts Mochi-SFT (step 400407) in the same completion format. The scores are the rollouts of the 2026-12-01 entry. Capability is log10 training FLOPs with that entry's convention: pretraining FLOPs times 1.3577 for the rungs. Intervals are 90% bootstraps over 655 problems, 200 resamples.

#### Results

| Mochi-SFT (Mix25 ladder after SFT) | Forecast | 90% interval | Error |
|---|---|---|---|
| Observed | 0.419 | ± 0.029 | |
| Masking law | 0.428 | 0.383–0.477 | +0.010 |
| Hinted ensemble | 0.494 | 0.405–0.561 | +0.075 |
| Truncation law | 0.560 | 0.403–0.675 | +0.141 |
| Sigmoid baseline | 0.546 | 0.391–0.704 | +0.127 |

![Forecast of Mochi-SFT from the Mix25 ladder after SFT](figures/forecast_mochi_sft.png)

*Figure 1. Unhinted accuracy against model hidden dimension. Dots are the four SFT'd rungs, curves are each method's forecast, diamonds are the forecasts at Mochi-SFT with 90% intervals, and the star is its observed score. The laws are fitted in training FLOPs; each model is plotted at its own width.*

The masking law is within 0.01 of the observation. The ensemble's interval contains it, but the truncation law pulls the ensemble high, and the sigmoid baseline on unhinted scores is high by 0.13. Unhinted accuracy on the rungs runs from 0.006 at d512 to 0.042 at d1536, so the forecast extrapolates a tenfold rise.

**Snowball.** In progress. The Snowball SFT checkpoint, [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05), is being scored on the full hint matrix by Iris jobs `/dml/olv2-snowball-sft-r1` to `-r3` (servers) and `/dml/olv2-snowball-sft-s1` (sampler), submitted 2026-12-16. This is the checkpoint before the weight blend that produced the released Snowball. The forecast will use the SFT'd Snowflake rungs.

#### Limitations

- The rungs were extended to 65K and SFT'd with the 2026-12-01 recipe. Mochi extends to 262K before SFT; the 2026-12-17 entry repeats the forecast with rungs extended to 262K.
- The Mochi-SFT score and the rung scores are in completion format. Mochi-SFT scores 0.607 in chat format.
- One large model. The masking law's closeness here does not establish that it is the right forecaster in general: on the base checkpoints it was low by 0.044.
- Truncation hints on these rungs use the exact-spelling redaction of the 2026-12-01 runs.

#### Reproduction

```bash
python logbooks/67-hinted-scaling-laws/forecast/forecast_sft.py logbooks/67-hinted-scaling-laws/delphi-olympiadbench <dir of SFT-stage CSVs> <out dir>
python logbooks/67-hinted-scaling-laws/forecast/plot_forecast.py --by-width <out dir>/forecasts_h0_sft.csv <out dir>/forecast_curves_sft.json "Mix25 SFT" <png>
```

- Rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-sft-olympiadbench/mix25_sft_d*.csv` and `mix25-olympiadbench/mochi_sft_completion*.csv`.
- Forecast table: [`forecasts_h0_sft.csv`](forecast/forecasts_h0_sft.csv).

### 2026-12-16 19:00 UTC - AgenticBPB against SWE-bench Pro 200 resolve rate across served models

AgenticBPB tracks resolve rate across models where next-action F1 did not. Over 14 served models with a SWE-bench Pro 200 resolve rate, AgenticBPB has Pearson −0.55 [−0.93, −0.32] and Spearman −0.62 [−0.86, −0.17] with resolve rate (lower bits go with more resolved tasks). On the 13 models of the [next-action F1 figure](#2026-12-04-0550-utc---sandbox-free-agentic-probes-patch-match-and-next-action-f1) the same statistics are −0.50 and −0.57, against +0.20 and +0.16 for F1. The relation is coarse: it separates models that resolve under 55% from those above 70%, and does not order the models above 90%. Mochi-SFT is the clearest exception, scoring with the above-90% group while resolving 52%.

#### Background

The [AgenticBPB entry](#2026-12-11-0403-utc---agenticbpb-as-a-within-family-signal-for-sft-data-changes) scored only our ladders, Mochi and Snowball, and listed as a limitation that nothing tested whether a lower score goes with a higher resolve rate. The models of the next-action F1 comparison all have open weights, so they can be scored the same way.

#### Approach

Each catalog model was served from its `experiments/evaluation/serve/models` config, with `--max-logprobs=-1` added, and scored by the same client as before on the 495 dev sessions ([`serve_and_score.py`](agentic_bpb/scratch_bpb/serve_and_score.py), [`serve_and_score.sh`](agentic_bpb/scratch_bpb/serve_and_score.sh)). Sessions keep the harness rendering and are tokenized with each model's own tokenizer. The scorer now takes the BOS id and vocabulary size from the tokenizer; a model whose tokenizer adds no BOS gets none and a 65,536-token window. All 14 tokenizers cover the same 6,968,299 argument bytes.

The scorer used to require every session to decode back to its exact text. Qwen, Beam and K2 apply NFC normalization and Gemma's vocabulary reads a literal U+2581 as a space, which changes one session each. The check now also accepts a session whose decoding encodes to the same token ids ([`spans.py`](agentic_bpb/scratch_bpb/spans.py)).

Resolve rates are those of the next-action entry (mean reward over 200 tasks, `marin-2026-11-30` mini-swe-agent runs). Command A Plus was left out of the F1 correlation because its probe replies were mostly empty; a likelihood has no replies, so it is included here. DeepSeek V4.1 Flash succeeds the model that wrote the dev sessions and is drawn but excluded. Mochi-SFT's score is the one from the earlier entry. Intervals on a score are 95% bootstrap intervals over sessions; intervals on a correlation resample models ([`resolve_corr.py`](agentic_bpb/scratch_bpb/resolve_corr.py)).

#### Results

![AgenticBPB against SWE-bench Pro 200 resolve rate](figures/agentic_bpb_vs_swebench.png)

*Figure 1. AgenticBPB (log scale, axis inverted so better is up) against SWE-bench Pro 200 resolve rate. Filled points are the 14 models in the correlation; DeepSeek V4.1 Flash is hollow and excluded. Our ladder rungs, which have no resolve rate, are at right.*

| Model | Resolve rate | AgenticBPB |
|---|---|---|
| K2 Horizon | 0.915 | 0.0564 [0.0541, 0.0587] |
| DeepSeek V4.1 Flash (excluded) | 0.970 | 0.0573 [0.0548, 0.0597] |
| Qwen 3.8 27B | 0.732 | 0.0575 [0.0552, 0.0600] |
| Mistral Large 4 | 0.950 | 0.0582 [0.0556, 0.0609] |
| Inkling 2 Small | 0.945 | 0.0594 [0.0571, 0.0617] |
| Mochi-SFT | 0.519 | 0.0660 [0.0630, 0.0690] |
| GLM 5.3 Flash | 0.980 | 0.0678 [0.0651, 0.0708] |
| Beam 1.0 | 0.955 | 0.0682 [0.0652, 0.0710] |
| Nemotron 3.5 Super | 0.786 | 0.0713 [0.0683, 0.0743] |
| Muse Glimmer 30B | 0.860 | 0.0960 [0.0917, 0.1003] |
| Trinity Large Thinking | 0.510 | 0.1154 [0.1104, 0.1206] |
| Snowball v0.1 | 0.205 | 0.1171 [0.1119, 0.1226] |
| Granite 4.2 30B | 0.373 | 0.1279 [0.1226, 0.1331] |
| Command A Plus | 0.335 | 0.1450 [0.1384, 0.1513] |
| Gemma 4 31B | 0.602 | 0.2380 [0.2286, 0.2479] |

Correlation of AgenticBPB with resolve rate (`tables/resolve_model_corr.csv` in the results bucket):

| Models | Score scale | n | Pearson | Spearman |
|---|---|---|---|---|
| All scored | BPB | 14 | −0.55 [−0.93, −0.32] | −0.62 [−0.86, −0.17] |
| All scored | log BPB | 14 | −0.66 [−0.91, −0.42] | −0.62 [−0.86, −0.15] |
| Without Mochi-SFT | BPB | 13 | −0.60 [−0.95, −0.39] | −0.69 [−0.88, −0.20] |
| Without Mochi-SFT and Snowball v0.1 | BPB | 12 | −0.66 [−0.97, −0.50] | −0.65 [−0.90, −0.07] |
| Without Gemma 4 31B | BPB | 13 | −0.81 [−0.95, −0.50] | −0.63 [−0.90, −0.06] |

Every interval excludes zero. The models fall into two groups. The seven that resolve at least 73% and are not Muse score between 0.056 and 0.071. The four that resolve at most 52%, apart from Mochi-SFT, score between 0.115 and 0.145. Inside the upper group the score carries no ranking: Qwen 3.8 27B (73%) ties K2 Horizon and Mistral Large 4 (92% and 95%), and GLM 5.3 Flash, the best resolver, is seventh.

Mochi-SFT scores 0.066, between Inkling 2 Small and GLM 5.3 Flash, and resolves 52%. It predicts the teacher's tool calls as well as models that resolve over 90%. For our own models a low AgenticBPB is therefore not evidence of a high resolve rate.

Gemma 4 31B scores 0.238, near our Snowflake d512 rung, while resolving 60%. Its copied and novel argument bytes are both poor (0.048 and 0.566 bits per byte, against 0.013 and 0.134 for Qwen), its score improves with position in the session as the others do, and it was also among the lowest on next-action F1 (0.296). Scoring it with `<bos>` in front gives 0.251. We did not find a scoring fault, and did not establish the cause.

#### Limitations

- Fourteen models, one teacher and one dev set. The correlation intervals are wide, and the Spearman intervals come within 0.07 of zero when either Gemma or our two models are dropped.
- Format. Sessions use the harness's Llama-3-style rendering. Its header markers are special tokens for our tokenizer and plain text for the others, and among the outside models `<tool_call>` is a single native token for Qwen, GLM, Beam, Nemotron, Granite and Trinity only. Only argument bytes are scored, but the conditioning text is foreign to different degrees.
- BOS. Gemma, DeepSeek and Mistral take their BOS from the chat template; they were scored without one, as their tokenizers encode plain text. Only Gemma was rerun with it.
- Beam 1.0 is scored in its NVFP4 checkpoint and Mistral Large 4 in its FP8 release, the catalog configs.
- Resolve rates carry the caveats of the next-action entry; Mistral Large 4's comes from a run marked failed.

Decision: AgenticBPB can be read as a coarse cross-model signal of agent ability, and still not as a forecast of resolve rate for our models, since Mochi-SFT sits far off the trend.

#### Reproduction

- Source: [`dml/agentic-bpb-resolve`](https://github.com/marin-community/marin/tree/dml/agentic-bpb-resolve) at [`d91dc98f92`](https://github.com/marin-community/marin/commit/d91dc98f92); the changed and new modules are copied to [`agentic_bpb/scratch_bpb/`](agentic_bpb/scratch_bpb/). The scoring jobs ran from that branch at `86d8d54c67`, and at `4c4972e5dc` for the four resubmitted models; later commits add the BOS option and the plot script's final form.
- Jobs: `/dml/bpb-ext-<key>` on the `marin` hub; H100 models on cw-rno2a at production priority, GB200 models on cw-us-east-08a at interactive priority. A first submission of Qwen and Gemma stopped on the exact-decoding check; they were resubmitted, and the Beam and K2 jobs were cancelled before scoring and resubmitted with the same fix.
- Per-token bits `bits/ext_<key>.npz`, per-session tables `tables/sessions/ext_<key>.csv` (`ext_gemma.bos` is the BOS rerun), `tables/resolve_model_cells.csv` and `tables/resolve_model_corr.csv` under `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/agentic-bpb/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Fagentic-bpb%2F)).
- Commands:

  ```bash
  bash scratch_bpb/serve_and_score.sh <qwen|muse|gemma|granite|nemotron|snowball01|deepseek|glm|command|inkling|beam|k2|trinity|mistral>
  python -m scratch_bpb.resolve_corr <dir of tables/sessions CSVs> <out dir>
  ```

### 2026-12-17 02:30 UTC - Mochi-SFT is forecast within 0.014 from the Mochikos; Snowball SFT is missed by every method

Fitted on the four Mochikos after 262K extension and SFT, the masking law forecasts Mochi-SFT at 0.433 unhinted OlympiadBench accuracy (90% interval 0.387–0.488), and Mochi-SFT scored 0.419. On the Snowflake ladder the same method forecasts Snowball SFT at 0.063 against an observed 0.443, from two SFT'd rungs that both sit at the floor. This entry completes the correction opened at 18:00.

#### Background

The 18:00 entry forecast Mochi-SFT from Mix25 rungs that were extended to 65K before SFT, and left Snowball open. Mochi itself extends to 262K before SFT, so the matching rungs are the Mochikos: Mix25 d512, d768, d1024 and d1536 taken through the Mochi recipe to 262K and then SFT'd. For Snowball, the released model is a weight blend, so the target here is the SFT checkpoint before the blend, [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05).

#### Approach

- **Mochiko SFT checkpoints.** d512 and d1024 are the 2026-12-14 control runs `mochiko-d512-sft-all-s0` and `mochiko-d1024-sft-all-s0` (steps 5384 and 41848). d768 and d1536 were trained for this entry by Iris jobs `/dml/mochiko-sft-d768-c` and `/dml/mochiko-sft-d1536-c` (version `2026.12.16.1`, steps 15642 and 124326) with the same configuration: Adam rate equal to the Muon rate, and replay drawn from `grug/moe-hero/harrier-replay-sample/2026.12.14`. A field-by-field comparison of the d1024 launch config against the 2026-12-14 run shows no differences.
- **Scoring.** Each checkpoint was exported to Hugging Face format and scored on the full hint matrix (13,818 prompts; masking hints keep the reference intact, truncation hints redact the answer) in completion format. Snowball SFT was scored the same way.
- **Forecasts.** [`forecast_stage.py`](forecast/forecast_stage.py) fits the joint law on every rung of a family and forecasts the held-out large model. Configs are in [`forecast/configs/`](forecast/configs). Capability is log10 training FLOPs: pretraining FLOPs times 1.3577 for the Mochikos, as in the 18:00 entry, and extension-stage FLOPs times 1.0177 for the Snowflake rungs and Snowball. The Mochiko factor was not raised for the longer 262K extension. Intervals are 90% bootstraps over 655 problems, 200 resamples.

#### Results

**Mochi-SFT.**

| Mochi-SFT (Mochikos, 262K then SFT) | Forecast | 90% interval | Error | 65K-then-SFT rungs |
|---|---|---|---|---|
| Observed | 0.419 | ± 0.029 | | |
| Masking law | 0.433 | 0.387–0.488 | +0.014 | 0.428 |
| Hinted ensemble | 0.512 | 0.424–0.566 | +0.093 | 0.494 |
| Truncation law | 0.591 | 0.429–0.674 | +0.173 | 0.560 |
| Sigmoid baseline | 0.678 | 0.519–0.800 | +0.259 | 0.546 |

![Forecast of Mochi-SFT from the four Mochikos after SFT](figures/forecast_mochi_sft_262k.png)

*Figure 1. Unhinted accuracy against model hidden dimension. Dots are the four Mochikos after SFT, curves are each method's forecast, diamonds are the forecasts at Mochi-SFT with 90% intervals, and the star is its observed score. The laws are fitted in training FLOPs; each model is plotted at its own width.*

The masking law's interval contains the observation; the other three intervals lie above it. The Mochikos score almost the same as the 65K-then-SFT rungs:

| Rung | Unhinted, 65K then SFT | Unhinted, 262K then SFT | Full masking hint, 65K then SFT | Full masking hint, 262K then SFT |
|---|---|---|---|---|
| d512 | 0.006 | 0.005 | 0.169 | 0.170 |
| d768 | 0.010 | 0.009 | 0.250 | 0.248 |
| d1024 | 0.015 | 0.014 | 0.433 | 0.413 |
| d1536 | 0.042 | 0.046 | 0.653 | 0.699 |

d1536 carries the forecast. Fitted on d512, d768 and d1024 alone, every method forecasts Mochi-SFT between 0.15 and 0.19.

**Snowball SFT.**

| Snowball SFT (Snowflake ladder after SFT) | Forecast | 90% interval | Error |
|---|---|---|---|
| Observed | 0.443 | ± 0.031 | |
| Sigmoid baseline | 0.097 | 0.041–0.192 | −0.345 |
| Masking law | 0.063 | 0.050–0.075 | −0.380 |
| Hinted ensemble | 0.036 | 0.029–0.042 | −0.406 |
| Truncation law | 0.009 | 0.007–0.011 | −0.433 |

![Forecast of Snowball SFT from the two SFT'd Snowflake rungs](figures/forecast_snowball_sft.png)

*Figure 2. The same plot for the Snowflake ladder after SFT: two fitted rungs, d512 and d768, and Snowball SFT at d2560.*

No interval comes near the observation. The fit has two rungs, at 0.006 and 0.012 unhinted, and no SFT'd Snowflake d1024 had been exported (the 08:30 entry adds it). The fresh Snowball SFT run reproduces the 2026-12-01 `snowball_sft` scores (0.443 against 0.447 unhinted; per-problem correlation 0.97), so that earlier run was already this checkpoint.

#### Limitations

- One large model per family, and the two families disagree: the masking law is right on Mochi-SFT and low by 0.38 on Snowball SFT.
- The Mochi-SFT forecast depends on one rung. Without d1536 the masking law forecasts 0.151.
- The Snowflake fit has two rungs, both at the floor, so it tests the method weakly. The 08:30 entry refits with d1024.
- Truncation hints on the two Snowflake SFT rungs are from the 2026-12-01 runs and do not redact the answer; the masking law does not use them.
- All scores are in completion format. Mochi-SFT scores 0.607 in chat format.
- The d768 and d1536 SFT runs logged no W&B metrics; their metrics are in each run's `tracker_metrics.jsonl`.

#### Reproduction

```bash
python logbooks/67-hinted-scaling-laws/forecast/forecast_stage.py logbooks/67-hinted-scaling-laws/delphi-olympiadbench logbooks/67-hinted-scaling-laws/forecast/configs/mochiko_sft.json <out dir>
python logbooks/67-hinted-scaling-laws/forecast/plot_forecast.py --by-width <out dir>/forecasts_h0_mochiko_sft.csv <out dir>/forecast_curves_mochiko_sft.json "Mochiko SFT" <png>
```

Replace `<scores>` in each config with a local copy of the rollout CSVs; `snowflake_sft.json` and family `"Snowflake SFT"` give the Snowball plot.

- Mochiko rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/mochiko-sft/mochiko_sft_d*.p1.csv`.
- Snowball SFT rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/sft/snowball_sft.p1.csv`; Snowflake SFT rungs: `snowflake-olympiadbench/snowflake_d{512,768}_sft.csv`.
- Exported checkpoints: `s3://marin-us-east-02a/marin/exports/grug/mochiko/<size>-sft-step<N>/hf-bf16`.
- Forecast tables: [`forecasts_h0_mochiko_sft.csv`](forecast/forecasts_h0_mochiko_sft.csv), [`forecasts_h0_snowflake_sft.csv`](forecast/forecasts_h0_snowflake_sft.csv).
- SFT launch, export and scoring drivers, and the launcher patch against Marin `e6582d544a`: [`mochiko_sft/`](mochiko_sft).

### 2026-12-17 08:30 UTC - Snowball SFT from three SFT'd Snowflake rungs: the hinted laws still miss

Adding the full-budget Snowflake d1024 SFT rung does not rescue the Snowball SFT forecast. Fitted on d512, d768 and d1024 after SFT, the masking law forecasts 0.072 unhinted OlympiadBench accuracy, the truncation law 0.122 and their ensemble 0.097; Snowball SFT scored 0.443. The sigmoid on unhinted scores forecasts 0.365, with a 90% interval from 0.143 to 1.000. This fit replaces the two-rung fit of the 02:30 entry.

#### Background

The 02:30 entry forecast Snowball SFT from the two released SFT'd Snowflakes, d512 and d768, and said no SFT'd d1024 existed. One does: the full-budget control run of the 2026-12-04 contamination experiment, `users/dml/snowflake-contam/d1024/sft-clean/2026.12.03.1`. It runs the Snowflake SFT stage unchanged for all 23,006 updates from the d1024 262K-extension checkpoint (step 239142 to step 262148). That entry scored only the 10%-budget runs, and this checkpoint had not been exported.

#### Approach

- **Export.** [`export_hf.py`](snowflake_sft/export_hf.py) wrote the checkpoint in the released Snowflake format (Iris job `/dml/snowflake-sftexp-d1024-a1`). The export has hidden size 1024 and 11 layers.
- **Scoring.** All three rungs were scored on the full hint matrix with the hints used for Snowball SFT: masking keeps the reference intact and truncation redacts the answer. d512 and d768 are the released `open-athena/Snowflake-d{512,768}-Datakit-SFT-262K-2026.10.22`, rescored so that every rung uses the same hints ([`snowflake_sft.sh`](snowflake_sft/snowflake_sft.sh)).
- **Forecast.** [`forecast_stage.py`](forecast/forecast_stage.py) with [`snowflake_sft_3rungs.json`](forecast/configs/snowflake_sft_3rungs.json). Capability is log10 training FLOPs, extension-stage FLOPs times 1.0177. Intervals are 90% bootstraps over 655 problems, 200 resamples.

#### Results

| Snowball SFT (Snowflake ladder after SFT) | Forecast | 90% interval | Error | Two-rung fit |
|---|---|---|---|---|
| Observed | 0.443 | ± 0.031 | | |
| Sigmoid baseline | 0.365 | 0.143–1.000 | −0.077 | 0.097 |
| Truncation law | 0.122 | 0.103–0.145 | −0.321 | 0.009 |
| Hinted ensemble | 0.097 | 0.085–0.111 | −0.346 | 0.036 |
| Masking law | 0.072 | 0.060–0.084 | −0.371 | 0.063 |

![Forecast of Snowball SFT from three SFT'd Snowflake rungs](figures/forecast_snowball_sft_3rungs.png)

*Figure 1. Unhinted accuracy against model hidden dimension. Dots are the three SFT'd Snowflake rungs, curves are each method's forecast, diamonds are the forecasts at Snowball SFT (d2560) with 90% intervals, and the star is its observed score. The laws are fitted in training FLOPs; each model is plotted at its own width.*

The hinted laws' intervals are narrow and far below the observation. The sigmoid's point forecast is the closest, but its interval spans most of the range, so it carries little information. The truncation law's fitted ceiling is 0.122: on these rungs truncation hints never lift accuracy above 0.11, and the fit caps there.

| Rung | Unhinted | Full truncation hint | Full masking hint |
|---|---|---|---|
| d512 | 0.007 | 0.043 | 0.204 |
| d768 | 0.011 | 0.077 | 0.297 |
| d1024 | 0.022 | 0.106 | 0.402 |

The rescored d512 and d768 agree with the 2026-12-01 scores on the cells whose prompts did not change (unhinted 0.006 and 0.012 then; full masking hint 0.198 and 0.301 then).

#### Limitations

- The ladder is short and far from its target. d768 and d1024 are 0.14 decades of compute apart, and Snowball SFT is 2.1 decades above d1024. The Mochiko ladder that forecast Mochi-SFT has a rung at 0.046 unhinted; the top Snowflake rung is at 0.022.
- One large model. This is a second family in which the hinted laws' intervals exclude the observation, after the base-stage Snowball forecast.
- The d1024 rung is a rerun of the SFT stage on CoreWeave, not the original release pipeline; d512 and d768 are the released models.
- Completion format throughout.

#### Reproduction

```bash
python logbooks/67-hinted-scaling-laws/forecast/forecast_stage.py logbooks/67-hinted-scaling-laws/delphi-olympiadbench logbooks/67-hinted-scaling-laws/forecast/configs/snowflake_sft_3rungs.json <out dir>
python logbooks/67-hinted-scaling-laws/forecast/plot_forecast.py --by-width <out dir>/forecasts_h0_snowflake_sft.csv <out dir>/forecast_curves_snowflake_sft.json "Snowflake SFT" <png>
```

- Rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/snowflake-sft/snowflake_sft_d*.p1.csv` and `olympiadbench-v2/sft/snowball_sft.p1.csv`.
- d1024 checkpoint: `s3://marin-us-east-08a/marin/users/dml/snowflake-contam/d1024/sft-clean/2026.12.03.1/checkpoints/step-262148`; export: `s3://marin-us-east-02a/marin/exports/grug/snowflake/d1024-sft-step262148/hf-bf16`.
- Forecast table: [`forecasts_h0_snowflake_sft_3rungs.csv`](forecast/forecasts_h0_snowflake_sft_3rungs.csv).

### 2026-12-31 20:28 UTC - Adding d2048 raises the Mochi-SFT masking forecast from 0.433 to 0.545

Mochi-SFT scored 0.419 unhinted on OlympiadBench. Adding the fifth Mochiko increased the absolute error of every method. Masking remained closest, but its error grew from 1.4 to 12.7 percentage points. All four 90% intervals lie above the observed score.

#### Results

The columns show forecasts for the same held-out Mochi-SFT checkpoint (step 400407). The three fits end at d1024, d1536 and d2048 respectively. Error is forecast minus observed accuracy.

| Method | Three rungs | Four rungs | Five rungs | Five-rung 90% interval | Five-rung error |
|---|---:|---:|---:|---:|---:|
| Masking law | 0.151 | 0.433 | 0.545 | 0.505–0.578 | +0.127 |
| Hinted ensemble | 0.154 | 0.512 | 0.612 | 0.565–0.643 | +0.194 |
| Truncation law | 0.158 | 0.591 | 0.679 | 0.616–0.725 | +0.261 |
| Sigmoid baseline | 0.191 | 0.678 | 0.870 | 0.825–0.910 | +0.452 |

![Five-rung forecasts and observed Mochi-SFT accuracy](figures/forecast_mochiko_sft_five.png)

The four-rung laws also underestimated d2048 itself. Before reading its scores, we evaluated the four-rung fits at the d2048 compute estimate. Masking predicted 0.063, truncation 0.048, the ensemble 0.056 and the sigmoid 0.102. The observed score was **0.136**, up from 0.046 at d1536. At full hint strength d2048 scored 0.831 with masking and 0.562 with truncation. The sigmoid came closest at d2048 and missed Mochi-SFT by the most.

The new rung is still a factor of 227 below the target in estimated training FLOPs. The intervals quantify variation across problems at fixed rungs. They do not account for choosing different widths, training seeds or the compute proxy. We should keep the earlier recipe-ranking results separate and avoid using the fitted levels as calibrated forecasts of large-model accuracy.

#### Evaluation

- We used the d2048 SFT export at step 302416 after 262K context extension, under `s3://marin-us-east-02a/marin/exports/grug/mochiko/d2048-sft-step302416/hf-bf16/`. The export ID was `e92da401b1c1b1ca004f4f541374018446cdccbc970292d0fdaa60e23123a63b`.
- The first four serving jobs failed before scoring because the export lacked tokenizer files. We cancelled one queued replacement before it started. The successful jobs used the tokenizer files from the d1536 SFT step 124326 export (tokenizer.json SHA-256 `6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`). The two exports have matching generation settings.
- Iris placed all four batch jobs on cw-us-west-01a without a region constraint. Each used one H100 and a local BF16 Marin vLLM server. Jobs `mochiko67-d2048-s{0,1,2,3}-p1` ran between 19:00 and 20:15 UTC. All succeeded.
- We split the archived paper-protocol matrix by row index modulo four. It covers 658 problems with 32 unhinted completions per problem and 16 at each of ten levels for each hint method. Masking keeps the answer intact and truncation redacts it. The sampler uses completion format, temperature 0.4, top-p 1, top-k 1000 for hints and no top-k cutoff otherwise, with a 1,024-token generation budget.
- The four CSVs contain all 13,818 distinct prompt keys and 231,616 completions, with no grader errors. Excluding problems 2255, 2276 and 2341 leaves 13,755 prompts over 655 problems. We kept the original target scores, including one grader error counted as a miss.
- We used the same log10 training FLOPs convention as on December 17. The d2048 ladder configuration gives 20,072 steps at batch 11,264 and 9.20131 × 10²¹ pretraining FLOPs. Multiplying by 1.3577 gives 1.24926 × 10²². The four-rung refit reproduced all published forecasts and intervals to three decimal places. The five-rung fit uses 200 paired problem bootstrap draws with seed 0 and central 90% intervals.

#### Reproduction

Run from [Marin b84100c4d5](https://github.com/marin-community/marin/tree/b84100c4d5098b902de235dd213f27eaff0c25f8) with `BOOK` pointing to this logbook directory at [6a6e50bfd](https://github.com/marin-community/marin-logbooks/tree/6a6e50bfd1cf52e0a5c0da65d0273eb60c520448/logbooks/67-hinted-scaling-laws). Use the Marin checkout's merged fitter, which supports omitting bits per byte. The local fit used Python 3.12.12, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.2.

Copy [sample.py](https://github.com/marin-community/marin-logbooks/blob/010803c9238de1297f58fb5c369938ad116509a0/scratch_olymp/sample.py) to `scratch_olymp/sample.py`. The original launch used pass 1. Choose a fresh pass number for any rerun to preserve the archived scores.

```bash
bash "$BOOK/mochiko_sft/d2048.sh" prepare
for shard in 0 1 2 3; do
  bash "$BOOK/mochiko_sft/d2048.sh" score "$shard" "$PASS"
done
```

To reproduce the fit without generating new rollouts, use the score files under `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/`. Copy `olympiadbench-v2/mochiko-sft/mochiko_sft_d{512,768,1024,1536}.p1.csv` and `olympiadbench-v2/mochiko-sft/mochiko_sft_d2048.p1.shard{0,1,2,3}.csv` to `$SCORES/sft/mochiko262/`. Copy `mix25-olympiadbench/mochi_sft_completion{,.part2}.csv` to `$SCORES/sft/raw/`. Use only those files. The [checksums](forecast/mochiko_sft_five.sha256) also cover the prompt matrix at `olympiadbench-v2/inputs/requests_paper_protocol.json.gz`.

```bash
sed "s|<scores>|$SCORES|g" "$BOOK/forecast/configs/mochiko_sft_five.json" > five.json
uv run --frozen python "$BOOK/forecast/forecast_stage.py" "$BOOK/delphi-olympiadbench" five.json out
uv run --frozen python "$BOOK/forecast/plot_forecast.py" out/forecasts_h0_mochiko_sft_five.csv \
  out/forecast_curves_mochiko_sft_five.json "Mochiko SFT" out/forecast_mochiko_sft_five.png
```

For three and four rungs use `mochiko_sft.json` instead, deleting d1536 from both labels and FLOPs for the three-rung fit. For the intermediate d2048 prediction, evaluate the four-rung fit with `fit_ladder(ladder).forecasts(np.log10(9.20131e21 * 1.3577))`. [Five-rung estimates](forecast/forecasts_h0_mochiko_sft_five.csv).

## 2027-01-01 — Does resampling solution masks improve unhinted extrapolation?

The [four complete masks](mochiko_sft/mask_variance/results.md) give a five-model forecast of 54.99% on OlympiadBench. Mochi-SFT scored 42.20%. With the same eight decodes, subsets from the archived single mask give 54.55%. Four masks with literal answer redaction give 73.11%. The [endpoint comparison](mochiko_sft/mask_variance/first4-endpoint.png) locates the miss in the conversion from compute to hint. The [measured contours](mochiko_sft/mask_variance/first4-geometry.png) flatten across the 227-fold gap. Two retrospective corrections did not improve largest-target error across the ten benchmark and family pairs.

We froze [the protocol](mochiko_sft/mask_variance/protocol.md) and launched main and redact at a26d6fc11ca917db1e43c8ef8aefce9347cea2be. Each arm used two unpinned batch jobs per model. Run the launch commands in that protocol. The original main workers restarted at the first mask after each preemption. After confirming stalled progress, we stopped those ten jobs, kept the longest verified attempt per mask and resumed with 120,736 of 235,800 prompt pairs. Redaction completed in ten jobs. At the four-mask analysis, 181,449 main pairs were saved. Only complete matched replicates entered the fit.

To reproduce recovery on the original saved snapshots, use 409f54d34e3d69cf360aef072fe121a54a450f5b, run the prepare command again, then run the following in the prepared checkout. For analysis from the stored CSVs skip recovery. The resume driver reads base and prior attempt fragments and gives each attempt a unique name. The two stalled d768 p2 jobs were later replaced with p3 using the same command and no placement restriction.

```bash
python "$DIR/resume.py" "$SCORES" publish 2048s0 2048s1 1536s0 1536s1 1024s0 1024s1 768s0 768s1 512s0 512s1
for width in 2048 1536 1024 768 512; do
  for shard in 0 1; do bash "$DIR/launch.sh" main "$width" "$shard" p2; done
done
```

The frozen fitter check at c9dcae80fe54869aaa5723f0415c936781554304 reproduced the original masking forecasts. Interim checks at 14fa3d138, e4008cc12 and a75c6eaaa used replicates 0, 1 and 3, the first three to complete, and gave 54.96% ordinary and 73.23% redacted. The four-mask analysis used b065017032a65e9d15379db0964ecd4b5b0211a4. The additional contour, leverage, endpoint, curvature, interaction and equal-budget checks used a173261c0, 74f6561a1, 1b2b634c1, d6c68d6de, 4a435b0d8 and ddd620418 respectively. See [reproduction instructions and evidence](mochiko_sft/mask_variance/results.md#reproduction).

## 2027-01-01 — Close of the 12-hour observation window

At 20:14 UTC the ten resumable main jobs were still waiting for capacity. We verified 181,449 of 235,800 distinct main prompt pairs with zero grading errors. Of 40 model and mask combinations, 25 were complete and four masks covered every width. Remaining pairs by width were 8,986 at d512, 16,309 at d768, 13,859 at d1024, 8,424 at d1536 and 6,773 at d2048. No partial replicate entered the [four-mask comparison](mochiko_sft/mask_variance/results.md). The planned eight-mask endpoint remains unmeasured. All ten redaction jobs succeeded.

Iris enforces the launch timeout per executing attempt. It does not bound queue time or later attempts. At cutoff the jobs were still submitted as `/held/mask67-main-d{width}-s{shard}-{tag}` on marin, using p3 at d768 and p2 elsewhere. The stored fragments support later verification. To analyze the complete panel, follow the four-mask reproduction instructions with count 8, omit the first4- prefix and use archive-point.csv for the single-mask baseline.

## 2027-01-01 — Completed masks and three extrapolation tests

All ten resumable main jobs succeeded after the observation window. The [full panel and follow-up tests](mochiko_sft/mask_variance/followup.md) supersede the interim comparison for the eight-mask question. The same sixteen completions per cell give a forecast of 54.54% with one mask and 54.70% with eight. Measured unhinted accuracy is 42.20%. Redacting literal answers gives 72.98%. We verified 235,800 main and 90,840 changed redaction prompts, including key uniqueness, zero grading errors and reuse of unchanged cells.

We measured visible sequence surprisal and full-solution loss on five smaller models with two scoring passes. All ten H100 jobs succeeded on Iris. The [three tests](mochiko_sft/mask_variance/comparison.png) show no consistent improvement over the baseline across the four smaller-model cutoffs. The normalized marker-aware variant gives 51.28% on five models, but its mean absolute error rises to 21.82 points from 17.02. Cross-fitted solution loss gives 22.17% and a two-class problem mixture gives 61.13%. On matched Delphi GSM8K checkpoints, forecasting loss helps earlier cutoffs but hurts the final one. See [the commands, revisions and controls](mochiko_sft/mask_variance/followup.md#reproduction).

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs: marin-community/marin#11891 (fit module, open)
- Reproduction instructions:
- Remaining uncertainty:
