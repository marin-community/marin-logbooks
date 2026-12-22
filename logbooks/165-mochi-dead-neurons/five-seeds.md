# Proxy study across five paired seeds

Loss is nats per token on 128 Paloma excerpts with 1,023 targets each. For each seed, first average the paired differences over the same 64 web and 64 code excerpts. Then average over seeds. A positive muting penalty means removing those outputs hurt. A negative intact difference means training the intervention helped. Wins count seeds with lower intact loss than the specified reference.

Here ± gives an approximate 95% Student t interval across paired seeds at fixed documents. A seed changes initialization and data order. The interactive reports instead show document uncertainty at fixed seeds. These estimates are exploratory, with few seeds and many comparisons. The first crossing uses the mean penalty on the full 128 excerpts. Compare in the interactive report uses a matched subset of 64.

For MoE, seeds 0–2 used GB200s and seeds 3–4 used H100s. Each treatment has a baseline on the same hardware for that seed. Dense models and all continuations used GB200s. We retained earlier matching runs where all assignments were kept. Hardware, implementation revision and training seed are partly confounded. The [notebook](notebook.md) documents the original H100 norm check that missed tolerance, the repeat on GB200 and the decision to proceed. Validation repeats have zero weight here.

The prefix penalty ΔN measures the change from the intact model when layers 0 through N−1 lose their routed outputs or, in dense models, their MLP outputs. The isolated penalties keep earlier layers intact. Each table of per-seed values below a treatment table reports paired intact loss differences. The Web and Code columns average within each domain. The continuous loss changes carry more information than crossing a single threshold.

## What replicated?

- **Weak early routing.** The baseline first reaches +0.01 nats/token at N = 8, 8, 9, 8 and 8. The largest gap between its normalized curves is 12.6 percentage points at N = 16. All five first-eighth penalties are below 1% of the full penalty.
- **Early signal loss precedes most of the norm change.** From step 512 to 1,536 the mean layer 0 gain falls from 0.639 to 0.225 and the routed down gradient falls about 9.5-fold. Only 4.1% of units are below 0.3 by then, rising to 46.0% by step 5,120. Holding input gain near one reduces that count to 7.6%, yet the first-three penalty is lower than baseline in all five pairs. A small gain is a useful warning in the original recipe. These samples cannot establish that it initiated the loss of contribution.
- **Optimizer sensitivity.** Doubling Newton–Schulz iterations leaves just 0.1% below threshold in layer 0. Muting routed outputs 0–2 still costs only 0.00171 nats/token, versus 0.00134 at baseline. The intact loss change of −0.01343 ± 0.01102 is promising in this exploratory screen. Both hardware groups favor the change on average. Measure quality per unit of compute before adopting it.
- **Branch competition.** Removing the shared experts in layers 0–2 increases the penalty for muting those routed layers in every pair. The mean increase is +0.00292 ± 0.00285. Even then, the mean penalty is only +0.00426. The model can shift some work to routing. The residual weakness leaves room for other explanations.
- **Where the change occurs.** Temporary local attention plus unit gain raises the N = 9 penalty in all five pairs by +0.02212 ± 0.01171 on average. Its N = 3 penalty stays near zero. Subtracting these two cumulative penalties cannot identify which intervening layer matters. AdamH shifts reliance toward the middle. The isolated 18–23 penalty falls in all five pairs, while intact loss shows no consistent advantage.
- **Dense depth.** Doubling depth to 48 moves the first +0.01 crossing earlier in every pair. The median first-eighth share rises from 3.52% to 5.35%. Dense ablations remove whole MLPs, while the MoE proxy keeps its shared path. The dense result weakens the proposal that depth alone makes the early MLPs dispensable. It leaves open how much additional width is worthwhile.
- **Copying.** All 66,718 copies and their donors were above threshold after 300 steps. Intact loss improved by 0.00031 on average across five favorable pairs. Averaging over seeds first, a separate approximate 95% interval across the 128 paired excerpts gives −0.00031 ± 0.00032. The mean change was −0.00067 on code and +0.00004 on web. Shrinking neurons also gave a similar improvement on code. Folding the split back onto either member showed no clear penalty in either layer. The small intact change does not demonstrate additional useful capacity.

## MoE training at 5,120 steps

The reference is MuonH. All masks remove only routed outputs. The two shared-only layouts lack a routed contribution by design at layers 0–2. The reported expert count is for later layers.

| Treatment | Intact | Δ intact | Wins | Mute 0–2 | Mute 0–8 | Mute 9–11 alone | Mute 18–23 alone | First N ≥ +0.01 | Layer 0 below 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MuonH · baseline | 3.68805 | reference | — | +0.00134 ± 0.00223 | +0.01949 ± 0.00418 | +0.02574 ± 0.01500 | +0.07474 ± 0.01196 | 8 | 46.0% |
| Temporary local attention | 3.68195 | −0.00610 ± 0.01552 | 2/5 | +0.00085 ± 0.00090 | +0.04013 ± 0.02217 | +0.03110 ± 0.01511 | +0.06251 ± 0.00487 | 7 | 17.6% |
| Unit input gain | 3.68648 | −0.00156 ± 0.01296 | 2/5 | −0.00020 ± 0.00040 | +0.01700 ± 0.00363 | +0.02729 ± 0.01204 | +0.07214 ± 0.01080 | 8 | 7.6% |
| Ten Newton–Schulz iterations | 3.67462 | −0.01343 ± 0.01102 | 4/5 | +0.00171 ± 0.00204 | +0.02868 ± 0.00856 | +0.03032 ± 0.01580 | +0.06732 ± 0.00673 | 7 | 0.1% |
| Half balancing bias | 3.68515 | −0.00290 ± 0.01185 | 2/5 | +0.00560 ± 0.00596 | +0.02608 ± 0.00831 | +0.02685 ± 0.01503 | +0.07364 ± 0.01425 | 7 | 43.4% |
| Wider routed input | 3.67819 | −0.00986 ± 0.02381 | 3/5 | −0.00002 ± 0.00008 | +0.01731 ± 0.00684 | +0.03532 ± 0.01042 | +0.06497 ± 0.00912 | 9 | 32.6% |
| AdamH | 3.69021 | +0.00216 ± 0.02500 | 3/5 | −0.00007 ± 0.00009 | +0.00711 ± 0.00702 | +0.06956 ± 0.01701 | +0.01475 ± 0.01322 | 10 | 98.8% |
| AdamH + temporary local attention | 3.69483 | +0.00678 ± 0.02706 | 3/5 | +0.00007 ± 0.00022 | +0.01911 ± 0.00886 | +0.06820 ± 0.03192 | +0.01074 ± 0.00518 | 9 | 98.7% |
| Local attention + unit gain | 3.67718 | −0.01087 ± 0.01248 | 4/5 | +0.00012 ± 0.00057 | +0.04161 ± 0.01306 | +0.02770 ± 0.01899 | +0.06057 ± 0.00769 | 7 | 2.5% |
| Shallow supervision | 3.68326 | −0.00479 ± 0.01153 | 3/5 | +0.00099 ± 0.00114 | +0.02439 ± 0.00975 | +0.02628 ± 0.01250 | +0.06759 ± 0.01126 | 8 | 33.9% |
| One radius per expert | 3.68602 | −0.00202 ± 0.01318 | 2/5 | +0.00086 ± 0.00206 | +0.01452 ± 0.00454 | +0.02900 ± 0.01371 | +0.07119 ± 0.01366 | 9 | 43.1% |
| Muon without projection | 4.42560 | +0.73755 ± 0.02098 | 0/5 | +5.90018 ± 0.27296 | +5.83276 ± 0.22380 | +0.03797 ± 0.04311 | +0.16901 ± 0.01979 | 1 | 0.0% |
| Adam without projection | 3.78056 | +0.09251 ± 0.03633 | 0/5 | −0.01264 ± 0.01183 | −0.01877 ± 0.01438 | +0.01021 ± 0.01634 | −0.00302 ± 0.00192 | 14 | 0.0% |
| No early shared experts | 3.68980 | +0.00175 ± 0.01926 | 2/5 | +0.00426 ± 0.00503 | +0.01961 ± 0.00377 | +0.02249 ± 0.01430 | +0.07760 ± 0.01319 | 8 | 23.2% |
| Only shared MLPs in 0–2 | 3.68949 | +0.00144 ± 0.01341 | 2/5 | +0.00001 ± 0.00009 | +0.01638 ± 0.00366 | +0.02555 ± 0.01641 | +0.07424 ± 0.01075 | 9 | — |
| Only shared early + 440 experts later | 3.68723 | −0.00082 ± 0.01252 | 2/5 | +0.00000 ± 0.00008 | +0.01416 ± 0.00703 | +0.02335 ± 0.01408 | +0.07572 ± 0.01738 | 9 | — |

| Treatment | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Web | Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporary local attention | −0.01453 | +0.00026 | −0.02388 | +0.00440 | +0.00325 | −0.00503 | −0.00717 |
| Unit input gain | −0.00851 | +0.00895 | −0.01579 | +0.00077 | +0.00676 | −0.00231 | −0.00082 |
| Ten Newton–Schulz iterations | −0.01789 | +0.00146 | −0.02163 | −0.01315 | −0.01594 | −0.01023 | −0.01663 |
| Half balancing bias | −0.00434 | +0.00464 | −0.01872 | +0.00000 | +0.00395 | −0.00184 | −0.00395 |
| Wider routed input | −0.03105 | +0.01049 | −0.02631 | +0.00847 | −0.01088 | −0.01023 | −0.00948 |
| AdamH | −0.00497 | −0.00207 | −0.02092 | +0.03399 | +0.00477 | −0.00211 | +0.00643 |
| AdamH + temporary local attention | −0.00857 | −0.00543 | −0.01140 | +0.03795 | +0.02135 | +0.00333 | +0.01023 |
| Local attention + unit gain | −0.01626 | −0.00626 | −0.02538 | −0.00684 | +0.00039 | −0.00583 | −0.01591 |
| Shallow supervision | −0.00317 | +0.00074 | −0.02005 | −0.00551 | +0.00405 | +0.00154 | −0.01111 |
| One radius per expert | −0.00857 | +0.00100 | −0.01680 | +0.00970 | +0.00455 | −0.00299 | −0.00106 |
| Muon without projection | +0.73063 | +0.73712 | +0.71371 | +0.75762 | +0.74866 | +0.41198 | +1.06312 |
| Adam without projection | +0.08943 | +0.12155 | +0.04564 | +0.09412 | +0.11182 | +0.08523 | +0.09980 |
| No early shared experts | −0.00269 | +0.00727 | −0.02284 | +0.01745 | +0.00955 | −0.00029 | +0.00379 |
| Only shared MLPs in 0–2 | −0.00590 | +0.01513 | −0.01248 | +0.00411 | +0.00634 | −0.00008 | +0.00296 |
| Only shared early + 440 experts later | −0.00642 | +0.00525 | −0.01600 | +0.00664 | +0.00644 | −0.00174 | +0.00010 |

## Dense training at 5,120 steps

The reference is uniform width. Masks remove whole MLP outputs. Norm counts exclude padded units. Compare width changes within this family.

| Treatment | Intact | Δ intact | Wins | Mute 0–2 | Mute 0–8 | Mute 9–11 alone | Mute 18–23 alone | First N ≥ +0.01 | Layer 0 below 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform width | 3.71934 | reference | — | +0.03239 ± 0.01948 | +0.11871 ± 0.05760 | +0.03945 ± 0.02546 | +0.29453 ± 0.14291 | 2 | 47.6% |
| Narrower early MLPs | 3.72560 | +0.00626 ± 0.01198 | 1/5 | +0.16132 ± 0.28121 | +0.13853 ± 0.06361 | +0.04499 ± 0.02433 | +0.28081 ± 0.14282 | 1 | 31.1% |
| Wider early MLPs | 3.72135 | +0.00201 ± 0.00949 | 3/5 | +0.08738 ± 0.12859 | +0.15998 ± 0.06999 | +0.03934 ± 0.01713 | +0.28043 ± 0.11249 | 1 | 52.9% |

| Treatment | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Web | Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| Narrower early MLPs | −0.00685 | +0.01824 | +0.00358 | +0.01277 | +0.00355 | −0.00052 | +0.01304 |
| Wider early MLPs | −0.00166 | −0.00332 | −0.00079 | +0.01547 | +0.00039 | −0.00088 | +0.00491 |

## Matched 300-step continuations

Each seed supplies its own unchanged continuation. The same 300 batches feed all arms. Both copied units and donors count as above threshold at joint norm ≥ 0.3. A fold replaces a split pair with a single member using the sum of their down vectors. Positive loss change favors keeping both members. The fixed-index mask removes the treated positions in groups of 16. It targets the shrink and floor experiments, independently of the eligibility rule for copying.

### Step 5,121

| Treatment | Intact | Δ intact | Wins | Mute 0–2 | Mute 0–8 | Mute 9–11 alone | Mute 18–23 alone | First N ≥ +0.01 | Layer 0 below 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged continuation | 3.69036 | reference | — | +0.00026 ± 0.00062 | +0.01659 ± 0.00244 | +0.02833 ± 0.01436 | +0.07385 ± 0.01425 | 8 | 43.5% |
| Split a live neuron | 3.69039 | +0.00003 ± 0.00010 | 2/5 | +0.00020 ± 0.00062 | +0.01657 ± 0.00248 | +0.02833 ± 0.01438 | +0.07383 ± 0.01426 | 8 | 33.5% |
| Shrink selected neurons | 3.69084 | +0.00048 ± 0.00023 | 0/5 | +0.00018 ± 0.00057 | +0.01696 ± 0.00260 | +0.02955 ± 0.01470 | +0.07425 ± 0.01429 | 8 | 50.2% |
| Shrink + norm floor | 3.69077 | +0.00041 ± 0.00019 | 0/5 | +0.00021 ± 0.00066 | +0.01695 ± 0.00254 | +0.02949 ± 0.01462 | +0.07421 ± 0.01434 | 8 | 44.2% |

| Treatment | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Web | Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split a live neuron | +0.00005 | +0.00014 | −0.00007 | −0.00003 | +0.00006 | −0.00001 | +0.00007 |
| Shrink selected neurons | +0.00057 | +0.00054 | +0.00039 | +0.00022 | +0.00069 | +0.00071 | +0.00025 |
| Shrink + norm floor | +0.00055 | +0.00043 | +0.00032 | +0.00019 | +0.00054 | +0.00059 | +0.00023 |

| Layer | Split pairs | Copies ≥ 0.3 | Donors ≥ 0.3 | Fold onto donor | Fold onto copy |
|---|---:|---:|---:|---:|---:|
| 0 | 49,006 | 49,006 | 49,006 | 0.00000 ± 0.00009 | −0.00001 ± 0.00014 |
| 12 | 17,712 | 17,712 | 17,712 | −0.00002 ± 0.00009 | −0.00001 ± 0.00008 |

| Arm | Layer | Masked Δ | Live after 0.1× | Live after 0.3× | Neighbor live |
|---|---:|---:|---:|---:|---:|
| Unchanged continuation | 0 | +0.00001 ± 0.00009 | 100.00% | 100.00% | 100.00% |
| Unchanged continuation | 12 | +0.00051 ± 0.00030 | 100.00% | 100.00% | 100.00% |
| Shrink selected neurons | 0 | +0.00002 ± 0.00009 | 0.00% | 10.14% | 100.00% |
| Shrink selected neurons | 12 | −0.00002 ± 0.00007 | 0.00% | 0.00% | 100.00% |
| Shrink + norm floor | 0 | +0.00001 ± 0.00008 | 89.05% | 88.91% | 100.00% |
| Shrink + norm floor | 12 | +0.00009 ± 0.00005 | 87.19% | 89.58% | 100.00% |

### Step 5,420

| Treatment | Intact | Δ intact | Wins | Mute 0–2 | Mute 0–8 | Mute 9–11 alone | Mute 18–23 alone | First N ≥ +0.01 | Layer 0 below 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged continuation | 3.64544 | reference | — | +0.00034 ± 0.00066 | +0.01781 ± 0.00371 | +0.02957 ± 0.01507 | +0.07851 ± 0.01393 | 8 | 45.7% |
| Split a live neuron | 3.64512 | −0.00031 ± 0.00030 | 5/5 | +0.00034 ± 0.00067 | +0.01793 ± 0.00358 | +0.02952 ± 0.01519 | +0.07847 ± 0.01385 | 8 | 35.8% |
| Shrink selected neurons | 3.64534 | −0.00010 ± 0.00056 | 3/5 | +0.00034 ± 0.00075 | +0.01813 ± 0.00358 | +0.02991 ± 0.01530 | +0.07869 ± 0.01401 | 8 | 49.5% |
| Shrink + norm floor | 3.64530 | −0.00013 ± 0.00074 | 3/5 | +0.00043 ± 0.00090 | +0.01811 ± 0.00337 | +0.03007 ± 0.01520 | +0.07863 ± 0.01380 | 8 | 43.4% |

| Treatment | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Web | Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split a live neuron | −0.00058 | −0.00019 | −0.00007 | −0.00014 | −0.00057 | +0.00004 | −0.00067 |
| Shrink selected neurons | −0.00075 | +0.00008 | +0.00049 | −0.00026 | −0.00005 | +0.00046 | −0.00066 |
| Shrink + norm floor | −0.00050 | +0.00047 | +0.00055 | −0.00051 | −0.00068 | +0.00039 | −0.00066 |

| Layer | Split pairs | Copies ≥ 0.3 | Donors ≥ 0.3 | Fold onto donor | Fold onto copy |
|---|---:|---:|---:|---:|---:|
| 0 | 49,006 | 49,006 | 49,006 | −0.00001 ± 0.00009 | −0.00003 ± 0.00005 |
| 12 | 17,712 | 17,712 | 17,712 | −0.00002 ± 0.00006 | −0.00003 ± 0.00006 |

| Arm | Layer | Masked Δ | Live after 0.1× | Live after 0.3× | Neighbor live |
|---|---:|---:|---:|---:|---:|
| Unchanged continuation | 0 | −0.00003 ± 0.00006 | 100.00% | 100.00% | 100.00% |
| Unchanged continuation | 12 | +0.00055 ± 0.00019 | 100.00% | 100.00% | 100.00% |
| Shrink selected neurons | 0 | +0.00000 ± 0.00010 | 33.08% | 61.54% | 100.00% |
| Shrink selected neurons | 12 | +0.00000 ± 0.00015 | 6.18% | 27.99% | 100.00% |
| Shrink + norm floor | 0 | 0.00000 ± 0.00009 | 98.63% | 98.48% | 100.00% |
| Shrink + norm floor | 12 | +0.00015 ± 0.00008 | 99.57% | 99.61% | 100.00% |

The last three columns restrict to units initially at or above norm 0.5. For the control they refer to the same index groups without an edit. A floor at the counting threshold affects the survival metric by construction. Use mask and intact loss for functional evidence.

## Dense depth comparison at step 5,120

Use the first eighth of each stack, N = 3 at 24 layers and N = 6 at 48. Share is the penalty for muting that prefix divided by the penalty for muting all MLPs. The isolated columns give the largest penalty for a single MLP or contiguous triple wholly inside the first eighth. The last two columns measure the fraction of active hidden units below norm 0.3 in the first and final eighths.

| Seed | Layers | Intact | First eighth | Full | Share | N at +0.01 | N at 1% | Max single | Max triple | Early | Late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24 | 3.73632 | +0.00930 | 0.7804 | 1.19% | 4 | 3 | +0.00308 | +0.00930 | 46.4% | 27.4% |
| 0 | 48 | 3.70426 | +0.03363 | 0.6954 | 4.84% | 2 | 2 | +0.06815 | +0.13016 | 48.8% | 32.2% |
| 1 | 24 | 3.68769 | +0.03239 | 0.7527 | 4.30% | 3 | 3 | +0.02339 | +0.03239 | 48.7% | 26.9% |
| 1 | 48 | 3.67356 | +0.04133 | 0.7725 | 5.35% | 1 | 1 | +0.01775 | +0.02211 | 49.5% | 32.3% |
| 2 | 24 | 3.74171 | +0.05358 | 0.9415 | 5.69% | 2 | 2 | +0.00917 | +0.05358 | 42.8% | 28.1% |
| 2 | 48 | 3.70604 | +0.04693 | 0.6870 | 6.83% | 1 | 1 | +0.03417 | +0.04136 | 46.5% | 30.9% |
| 3 | 24 | 3.72255 | +0.03396 | 0.9645 | 3.52% | 3 | 3 | +0.01656 | +0.03396 | 45.3% | 26.2% |
| 3 | 48 | 3.68989 | +0.03198 | 0.7320 | 4.37% | 2 | 2 | +0.00864 | +0.01626 | 48.8% | 31.1% |
| 4 | 24 | 3.70842 | +0.03273 | 1.2073 | 2.71% | 2 | 2 | +0.05256 | +0.03273 | 43.0% | 26.0% |
| 4 | 48 | 3.68355 | +0.71852 | 0.8843 | 81.25% | 1 | 1 | +0.03140 | +0.34892 | 48.4% | 32.2% |

The 48-layer model has a smaller share on 0 of 5 seeds. The mean paired change is +17.04 percentage points. Mean intact loss changes by -0.02788 nats/token at fixed steps. The 48-layer model uses more compute per token.

**Why the mean moves so much.** At 48 layers, seed 4 reaches 81.25% at N = 6. The raw penalty is +0.71852, positive on every excerpt (+0.4989 on web and +0.9381 on code). It drops to +0.3775 at N = 7. The N = 6 penalty was +0.0373 at step 1,536 and +0.2887 at step 3,072. No single one of these first six MLPs costs more than 0.0314 when removed in isolation at step 5,120. This is strong sensitivity to a joint intervention. The other four seeds have shares between 4.37% and 6.83%. Keeping all five, the raw first-eighth penalty increases in three pairs and the normalized share increases in all five.

## Does the shared path do the early work?

The five GB200 runs used to start the continuations also measured shared-only and joint ablations before any edit. Treat them as a separate paired check. They overlap with the main training seeds and add no independent seeds. All three masks cover the same three layers. The last column subtracts the two separate penalties from the joint one. Nonzero values indicate that the two ablations interact on the loss scale.

| Step | Layers | Mute routed | Mute shared | Mute both | Joint minus sum |
|---:|---|---:|---:|---:|---:|
| 512 | 0–2 | +0.00069 ± 0.00085 | +0.01522 ± 0.00302 | +0.02207 ± 0.00534 | +0.00617 ± 0.00166 |
| 512 | 9–11 | +0.01237 ± 0.00678 | +0.00030 ± 0.00062 | +0.01454 ± 0.00820 | +0.00187 ± 0.00099 |
| 512 | 12–14 | +0.01006 ± 0.00207 | +0.00113 ± 0.00175 | +0.01241 ± 0.00368 | +0.00122 ± 0.00061 |
| 1,536 | 0–2 | +0.00016 ± 0.00041 | +0.01943 ± 0.00232 | +0.02048 ± 0.00206 | +0.00089 ± 0.00054 |
| 1,536 | 9–11 | +0.02000 ± 0.01573 | +0.00366 ± 0.00595 | +0.02798 ± 0.02546 | +0.00431 ± 0.00465 |
| 1,536 | 12–14 | +0.02691 ± 0.00503 | +0.00304 ± 0.00422 | +0.03453 ± 0.01180 | +0.00458 ± 0.00358 |
| 3,072 | 0–2 | +0.00028 ± 0.00065 | +0.02305 ± 0.00829 | +0.02453 ± 0.00875 | +0.00121 ± 0.00069 |
| 3,072 | 9–11 | +0.02219 ± 0.01325 | +0.00957 ± 0.00958 | +0.03768 ± 0.02595 | +0.00591 ± 0.00448 |
| 3,072 | 12–14 | +0.03190 ± 0.00597 | +0.00531 ± 0.00531 | +0.04376 ± 0.01250 | +0.00655 ± 0.00217 |
| 5,120 | 0–2 | +0.00021 ± 0.00041 | +0.02815 ± 0.01284 | +0.02970 ± 0.01351 | +0.00134 ± 0.00202 |
| 5,120 | 9–11 | +0.02835 ± 0.01401 | +0.01032 ± 0.00791 | +0.04563 ± 0.02434 | +0.00695 ± 0.00411 |
| 5,120 | 12–14 | +0.03829 ± 0.00663 | +0.00734 ± 0.00520 | +0.05342 ± 0.00954 | +0.00779 ± 0.00129 |

## Are the changes consistent across hardware groups?

All entries are differences from MuonH with matching seed and hardware. A negative intact change favors the treatment. A positive change in a muting penalty means the treated model relies more on those routed outputs. The counts cover all five paired differences. Hardware and seed group vary together, so a difference across groups cannot isolate a hardware effect.

| Treatment | Intact GB200 | Intact H100 | Δ3 GB200 | Δ3 H100 | Δ3 higher | Δ9 GB200 | Δ9 H100 | Δ9 higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Temporary local attention | -0.01271 | +0.00382 | -0.00001 | -0.00120 | 3/5 | +0.02341 | +0.01649 | 4/5 |
| Unit input gain | -0.00512 | +0.00377 | -0.00124 | -0.00199 | 0/5 | -0.00148 | -0.00399 | 2/5 |
| Ten Newton–Schulz iterations | -0.01269 | -0.01454 | -0.00040 | +0.00152 | 3/5 | +0.00632 | +0.01350 | 5/5 |
| Half balancing bias | -0.00614 | +0.00197 | +0.00255 | +0.00682 | 4/5 | +0.00300 | +0.01198 | 4/5 |
| Wider routed input | -0.01562 | -0.00121 | -0.00096 | -0.00197 | 0/5 | +0.00053 | -0.00625 | 1/5 |
| AdamH | -0.00932 | +0.01938 | -0.00100 | -0.00202 | 1/5 | -0.01363 | -0.01050 | 0/5 |
| AdamH + temporary local attention | -0.00847 | +0.02965 | -0.00091 | -0.00182 | 1/5 | -0.00045 | -0.00026 | 2/5 |
| Local attention + unit gain | -0.01597 | -0.00322 | -0.00109 | -0.00141 | 2/5 | +0.01864 | +0.02735 | 5/5 |
| Shallow supervision | -0.00749 | -0.00073 | +0.00036 | -0.00143 | 2/5 | +0.00146 | +0.01008 | 4/5 |
| One radius per expert | -0.00812 | +0.00712 | -0.00099 | +0.00028 | 1/5 | -0.00401 | -0.00640 | 0/5 |
| Muon without projection | +0.72715 | +0.75314 | +5.98496 | +5.76964 | 5/5 | +5.85489 | +5.75086 | 5/5 |
| Adam without projection | +0.08554 | +0.10297 | -0.01591 | -0.01108 | 0/5 | -0.03747 | -0.03945 | 0/5 |
| No early shared experts | -0.00608 | +0.01350 | +0.00254 | +0.00348 | 5/5 | +0.00160 | -0.00208 | 3/5 |
| Only shared MLPs in 0–2 | -0.00108 | +0.00523 | -0.00093 | -0.00194 | 1/5 | -0.00288 | -0.00346 | 1/5 |
| Only shared early + 440 experts later | -0.00572 | +0.00654 | -0.00094 | -0.00194 | 1/5 | -0.00494 | -0.00590 | 2/5 |

## When do the layer 0 signals separate?

Each row averages five seeds at a single training step. Gain is the RMS of the input RMSNorm weight vector after projection into the routed latent space. Output is the RMS of the combined routed branch after projecting back to model width. The gradient column gives the Frobenius norm across all routed down matrices at layer 0. Output and gradient use the sampled training step. The last column uses held-out excerpts. The threshold applies to the joint gate, up and down norm.

| Treatment | Step | Gain | Output | Down gradient | Below 0.3 | Mute 0–2 |
|---|---:|---:|---:|---:|---:|---:|
| MuonH · baseline | 512 | 0.6392 | 0.013716 | 0.003113 | 0.24% | +0.00089 |
| MuonH · baseline | 1,536 | 0.2246 | 0.001744 | 0.000327 | 4.10% | +0.00027 |
| MuonH · baseline | 3,072 | 0.0891 | 0.001442 | 0.000231 | 11.98% | +0.00099 |
| MuonH · baseline | 5,120 | 0.0394 | 0.001304 | 0.000293 | 46.02% | +0.00134 |
| Unit input gain | 512 | 1.0000 | 0.026385 | 0.006428 | 0.18% | +0.00248 |
| Unit input gain | 1,536 | 1.0000 | 0.005793 | 0.001454 | 4.11% | -0.00037 |
| Unit input gain | 3,072 | 1.0000 | 0.003710 | 0.000968 | 5.81% | -0.00004 |
| Unit input gain | 5,120 | 1.0000 | 0.003482 | 0.001100 | 7.61% | -0.00020 |
| Ten Newton–Schulz iterations | 512 | 0.6759 | 0.013446 | 0.003215 | 0.00% | +0.00138 |
| Ten Newton–Schulz iterations | 1,536 | 0.2668 | 0.003079 | 0.000615 | 0.00% | +0.00040 |
| Ten Newton–Schulz iterations | 3,072 | 0.1489 | 0.003391 | 0.000522 | 0.00% | +0.00114 |
| Ten Newton–Schulz iterations | 5,120 | 0.1060 | 0.003025 | 0.000719 | 0.11% | +0.00171 |
| Temporary local attention | 512 | 0.7816 | 0.020848 | 0.004470 | 0.00% | +0.00326 |
| Temporary local attention | 1,536 | 0.3476 | 0.006970 | 0.001158 | 1.41% | +0.00022 |
| Temporary local attention | 3,072 | 0.2186 | 0.007526 | 0.001060 | 6.39% | +0.00098 |
| Temporary local attention | 5,120 | 0.1560 | 0.006746 | 0.000786 | 17.64% | +0.00085 |
| Local attention + unit gain | 512 | 0.9999 | 0.031141 | 0.006712 | 0.00% | +0.00454 |
| Local attention + unit gain | 1,536 | 0.9999 | 0.010757 | 0.002676 | 0.64% | -0.00019 |
| Local attention + unit gain | 3,072 | 1.0000 | 0.007823 | 0.001717 | 1.66% | +0.00016 |
| Local attention + unit gain | 5,120 | 1.0000 | 0.006189 | 0.001182 | 2.52% | +0.00012 |
| AdamH | 512 | 0.3796 | 0.063787 | 0.002739 | 0.00% | +0.00757 |
| AdamH | 1,536 | 0.0375 | 0.006243 | 0.000098 | 83.32% | -0.00017 |
| AdamH | 3,072 | 0.0246 | 0.006428 | 0.000069 | 97.05% | -0.00013 |
| AdamH | 5,120 | 0.0193 | 0.004632 | 0.000049 | 98.84% | -0.00007 |

## How much of the curve repeats?

Each sequence of values follows seed order. For training runs use step 5,120 and for continuations use 5,420. Divide the muting penalty at N by that seed's penalty when all routed outputs or dense MLPs are muted. The gap is the largest range across seeds at any single N, in percentage points. The crossing is the first observed value at or above the threshold. Curves can dip again. In particular, Adam without projection has a tiny full penalty, so its normalized values exaggerate small absolute differences. Check raw penalties and intact loss before interpreting the shapes.

| Configuration | Seeds | N at +0.01 | N at 50% | Largest shape gap (pp) at N | Full penalty |
|---|---|---|---|---|---|
| MuonH · baseline | 0/1/2/3/4 | 8/8/9/8/8 | 16/17/17/17/18 | 12.6 at 16 | 0.395 / 0.434 / 0.390 / 0.397 / 0.405 |
| Temporary local attention | 0/1/2/3/4 | 7/8/7/7/9 | 16/16/16/16/16 | 15.7 at 12 | 0.406 / 0.439 / 0.427 / 0.402 / 0.397 |
| Unit input gain | 0/1/2/3/4 | 9/7/9/8/9 | 17/16/16/17/18 | 12.7 at 16 | 0.381 / 0.437 / 0.395 / 0.393 / 0.397 |
| Ten Newton–Schulz iterations | 0/1/2/3/4 | 8/8/8/6/6 | 16/16/16/17/17 | 7.8 at 16 | 0.421 / 0.456 / 0.429 / 0.432 / 0.450 |
| Half balancing bias | 0/1/2/3/4 | 8/5/8/5/3 | 16/16/16/17/17 | 9.8 at 16 | 0.395 / 0.427 / 0.387 / 0.422 / 0.433 |
| Wider routed input | 0/1/2/3/4 | 8/9/8/9/9 | 16/16/16/17/16 | 10.6 at 13 | 0.412 / 0.415 / 0.419 / 0.399 / 0.436 |
| AdamH | 0/1/2/3/4 | 10/11/9/9/10 | 14/13/13/15/15 | 34.5 at 14 | 0.241 / 0.251 / 0.255 / 0.245 / 0.247 |
| AdamH + temporary local attention | 0/1/2/3/4 | 9/9/8/9/9 | 12/13/13/12/14 | 35.6 at 14 | 0.232 / 0.250 / 0.250 / 0.203 / 0.233 |
| Local attention + unit gain | 0/1/2/3/4 | 7/8/7/7/7 | 16/16/16/16/16 | 8.0 at 10 | 0.400 / 0.447 / 0.400 / 0.398 / 0.404 |
| Shallow supervision | 0/1/2/3/4 | 9/8/6/8/7 | 16/16/16/17/16 | 10.2 at 15 | 0.395 / 0.460 / 0.395 / 0.399 / 0.422 |
| One radius per expert | 0/1/2/3/4 | 9/9/9/9/9 | 16/16/16/17/18 | 12.5 at 16 | 0.404 / 0.431 / 0.393 / 0.405 / 0.406 |
| Muon without projection | 0/1/2/3/4 | 1/1/1/1/1 | 1/1/1/1/1 | 29.3 at 21 | 5.576 / 5.691 / 5.536 / 4.810 / 4.964 |
| Adam without projection | 0/1/2/3/4 | 14/14/12/10/1 | 14/14/13/10/1 | 334.5 at 11 | 0.027 / 0.023 / 0.044 / 0.010 / 0.018 |
| No early shared experts | 0/1/2/3/4 | 6/8/8/8/6 | 17/17/17/17/18 | 11.6 at 16 | 0.406 / 0.410 / 0.396 / 0.396 / 0.399 |
| Only shared MLPs in 0–2 | 0/1/2/3/4 | 9/9/8/8/9 | 17/16/17/17/17 | 9.8 at 16 | 0.384 / 0.427 / 0.394 / 0.404 / 0.407 |
| Only shared early + 440 experts later | 0/1/2/3/4 | 9/10/8/8/10 | 17/16/17/17/18 | 15.9 at 16 | 0.373 / 0.418 / 0.394 / 0.400 / 0.405 |
| Uniform width | 0/1/2/3/4 | 4/3/2/3/2 | 21/17/20/22/23 | 23.2 at 21 | 0.780 / 0.753 / 0.942 / 0.964 / 1.207 |
| Narrower early MLPs | 0/1/2/3/4 | 3/1/2/1/2 | 18/16/19/3/23 | 50.1 at 3 | 0.753 / 0.760 / 0.910 / 1.071 / 1.318 |
| Wider early MLPs | 0/1/2/3/4 | 1/3/1/1/2 | 20/16/20/2/22 | 62.8 at 2 | 0.874 / 0.726 / 1.060 / 0.968 / 1.142 |
| 48 layers · uniform width | 0/1/2/3/4 | 2/1/1/2/1 | 37/41/35/43/6 | 76.9 at 6 | 0.695 / 0.773 / 0.687 / 0.732 / 0.884 |
| Unchanged continuation | 0/1/2/3/4 | 9/8/8/8/8 | 17/16/16/17/18 | 12.6 at 16 | 0.395 / 0.447 / 0.410 / 0.417 / 0.410 |
| Split a live neuron | 0/1/2/3/4 | 9/8/8/8/8 | 17/16/16/17/18 | 12.6 at 16 | 0.393 / 0.447 / 0.410 / 0.416 / 0.411 |
| Shrink selected neurons | 0/1/2/3/4 | 9/8/8/8/8 | 17/16/16/17/18 | 12.5 at 16 | 0.392 / 0.447 / 0.411 / 0.416 / 0.410 |
| Shrink + norm floor | 0/1/2/3/4 | 9/8/8/8/8 | 17/16/16/17/18 | 12.6 at 16 | 0.393 / 0.447 / 0.412 / 0.416 / 0.410 |
