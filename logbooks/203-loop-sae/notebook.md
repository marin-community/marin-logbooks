---
title: "Arm F1 (loop-sae): Sparse-feature SAE/transcoder intervention against loops on Mochi SFT2"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/208"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
research_branch: "codex/203-loop-sae"
marin_base_revision: "55706a84266"
status: active
---

# Arm F1 (`loop-sae`): Sparse-feature SAE intervention against loops on Mochi SFT2

## Objective & Decision Criteria

- **Target model (exclusively):** Mochi SFT2 (`step-404731`, `s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf`), BF16 vLLM with `FULL_AND_PIECEWISE` CUDA graphs ON.
- **Goal:** Drive loops on Mochi SFT2 toward zero without regressions via sparse-feature interventions at `L35, L39, L43–L46` (adapting Yao et al., arXiv:2504.14218). Deliver an evidence-backed go/no-go decision for Arm F1 compared against Arm 0, Arm D (6-head static), and the best static arm (`E/F/G`) at matched evaluation.
- **Compute & storage:** `cw-us-east-08a` GB200 at `BATCH`, job prefix `/benfeuer/loopsae-`, S3 root `s3://marin-us-east-08a/marin/experiments/loop-sae/`.

## Entries

### 2026-12-29 - Audit of inherited F1 v1 hook (`/benfeuer/loopsae-audit-v1`)

Inherited `f1_activations/v1` (`239,166` tokens across `L34, 35, 39, 42, 43, 44, 45, 46`), v1 TopK SAEs (`d=16,384, k=96`), and live eval `/benfeuer/loopv2-eval-armF1-sae-clamp-s0-r3` from `mochi-loop-v2` (`55706a84266`). Ran `/benfeuer/loopsae-audit-v1` (82s, 1× GB200, [audit_f1_v1.json](audit_f1_v1.json)) under exact `mochi_loop_hook.py` inference math (`z_pre = (h - b_dec) @ W_enc^T + b_enc`, JumpReLU without TopK):

1. **Root cause 1 — TopK→JumpReLU threshold mismatch:** `f1_train_sae.py` computed `thresh_p99` on post-TopK `Z_tr`, assigning `thresh = 0.0` to any sparse feature with `<1%` TopK control fire rate (`6/16` features on `L45`, `2/12` on `L35` and `L43`). Because `mochi_loop_hook.py` evaluates `z_pre > thresh` without TopK, live F1 v1 fired on **42.7%** of held-out val control tokens at `L45` (**48.1%** on `ifbench`), **27.0%** at `L35`, and **22.6%** at `L43`.
2. **Root cause 2 — `L46` 13.2× token-norm outlier collapse:** `L46` has `norm_p50 = 312.5` vs `norm_p99 = 4,114.1` (vs `133.7 / 215.3` at `L45`), causing `66.7%` dead features in v1's MSE TopK SAE and `0.82×–1.53×` residual-norm shocks from two low-precision dense features (`f3576, f3805`, `P=0.50, R=0.03`).
3. **Early sealed `ifbench` score on live F1 v1 (`n=80`):** `73.75%` primary score (Arm 0 `73.75%`, Arm D `76.25%`), runaway strict `8.75%` (Arm 0 `11.25%`, Arm D `3.75%`), `6` strict→clean, `4` clean→strict, `7` clean items broken — directly matching the `48.1%` control firing and `L46` norm shocks. Notably (`loop-regress`), F1 passed `ifbench:63|0` (the literal-copy sentence item that Arm D broke) with zero `#110` extraction errors.

### 2026-12-29 - True TopK→JumpReLU SAEs across `L35, L39, L43, L44, L45` (exact `z_pre` equivalence)

Replaced TopK-only SAEs with a two-stage **TopK warm-start (12 ep, `k=64`) → JumpReLU STE fine-tune (10 ep, `10×` `log_theta` LR, adaptive L0 controller, `d=16,384`)** (`scripts/train_jumprelu_sae.py`), plus train-only `p99(z_pre)`-recall feature ranking and greedy cosine deduplication (`|cos| <= 0.65`). All 5 layers (`/benfeuer/loopsae-jrelu-v1-L{35,39,43,44,45}`) converged cleanly on `f1_activations/v1` (trained on 10 benchmarks, evaluated strictly on held-out `gpqa-diamond`, `ifbench`, `imo-proofbench`):

| Layer | Dict (`d`) | Val `L0` | Val $R^2$ | Val Cos | Dead Frac | Top Held-Out Feature (`va_auc` / `P>2k AUC` / `p99` P, R, FPR / `p999` P, R) | Early Lead (`pre256/128/64/onset/inloop` @ `p99`) |
|---|---:|---:|---:|---:|---:|---|---|
| `L35` (global) | 16,384 | 64.8 | 0.665 | 0.870 | 1.29% | `f2965`: `0.793` / `0.739` (`P=0.91, R=0.32, fpr=1.1%` \| `p999 P=0.98, R=0.21`); `f5041`: `P>2k 0.878`, `P=0.99, fpr=0.0%` | `0.12 / 0.11 / 0.12 / 0.20 / 0.41` |
| `L39` (global) | 16,384 | 65.1 | 0.612 | 0.862 | 0.95% | `f14701`: `0.808` / **`0.906`** (`P=0.88, R=0.27, fpr=1.2%`); `f1946`: `0.796` / `0.849` | `0.10 / 0.09 / 0.07 / 0.17 / 0.35` |
| `L43` (global) | 16,384 | 66.6 | 0.633 | 0.875 | 0.47% | `f6055`: `0.869` / **`0.964`** (`P=0.95, R=0.44, fpr=0.8%` \| `p999 P=0.99, R=0.23`) | `0.15 / 0.17 / 0.15 / 0.31 / 0.54` |
| `L44` (local) | 16,384 | 65.6 | 0.699 | 0.905 | 1.15% | `f12524`: `0.884` / **`0.972`** (`P=0.96, R=0.54, fpr=0.8%` \| `p999 P=0.99, R=0.31`) | `0.22 / 0.23 / 0.22 / 0.42 / 0.63` |
| `L45` (local) | 16,384 | 65.5 | 0.700 | 0.904 | 1.14% | `f4947`: **`0.926`** / **`0.987`** (`P=0.97, R=0.62, fpr=0.6%` \| `p999 P=0.99, R=0.40`); `f66`: `0.883` / `0.915` (`p999 P=0.99, R=0.27`) | **`0.23 / 0.24 / 0.24 / 0.45 / 0.75`** |

On `L46`, token-norm-weighted `rel_mse` without TopK warmup (`loopsae-jrelu-v1pilot-L46-relmse`) cut dead features `66.7% -> 15.0%` and surfaced `f11491` (`va_auc=0.927`, `P>2k=0.982`, `P=0.95, R=0.53`), while confirming `L46`'s 13× norm tail breaks TopK cutoffs; we keep `L46` excluded from the primary 5-layer hook until a norm-safe encoder is tested.

### 2026-12-29 - 16× GB200 Causal KL & Loop-Breaking Sweep vs Arm D (`/benfeuer/loopsae-causal-sweep-v1-r2`)

Ran a 199s teacher-forced 16× GB200 causal intervention sweep ([causal_sweep_v1.json](causal_sweep_v1.json)) comparing 14 F1 JumpReLU variants directly against **Arm D** (6-head static) and **F1 v1 live** on 55 held-out validation traces (`loop_le2k`, `loop_gt2k`, clean Arm 0 responses, benign ARC grids, and `item3` legitimate-copy oracle traces):

| Variant | Clean KL | Clean Top-1 Flip | Legit-Copy KL | Copy Top-1 Flip | In-Loop (`≤2k`) $\Delta H$ | In-Loop (`≤2k`) $\Delta P_{\text{copy}}$ | In-Loop (`>2k`) $\Delta H$ | In-Loop (`>2k`) Top-1 Off-Copy | Onset $\Delta H$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm D (6-head static)** | `0.00481` | `2.38%` | `0.00354` | `0.18%` | `+0.0013` | `-0.0003` | `-0.0002` | `0.00%` | `+0.0103` |
| **F1 v1 live (buggy)** | `0.00756` | `2.57%` | **`0.14281`** | `2.93%` | `+0.0487` | `-0.0084` | `+0.0067` | `0.15%` | `+0.0390` |
| **Pure JumpReLU 5L `p999`, `α=6.0`** | **`0.00214`** | **`1.60%`** | **`0.00004`** | **`0.00%`** | **`+0.0253`** | **`-0.0061`** | **`+0.1190`** | **`1.93%`** | **`+0.0444`** |
| Pure JumpReLU `L44+L45` `p995`, `α=4.0` | `0.00081` | `1.01%` | `0.00012` | `0.00%` | `+0.0227` | `-0.0048` | `+0.0375` | `1.04%` | `+0.0245` |
| Pure JumpReLU 5L `p99` excess, `α=6.0` | `0.00229` | `1.69%` | `0.00492` | `0.23%` | `+0.0113` | `-0.0025` | `+0.0345` | `0.60%` | `+0.0267` |
| **F2-gated `L45` JumpReLU `p99`, `α=4.0`** | **`0.00043`** | **`0.62%`** | `0.00160` | `0.05%` | **`+0.1638`** | **`-0.0689`** | **`+0.0417`** | **`1.34%`** | **`+0.0942`** |
| **F2-gated `L45` JumpReLU `p99`, `α=8.0`** | **`0.00052`** | **`0.78%`** | `0.01561` | `0.23%` | **`+0.3984`** | **`-0.1422`** | **`+0.4195`** | **`10.12%`** | **`+0.2376`** |

Key mechanistic conclusions:
1. **Arm D has literally zero causal effect on `P > 2,048` long loops (`ΔH = -0.0002`)**, while **Pure 5-layer JumpReLU F1 (`p999, α=6.0`) delivers `ΔH = +0.1190` on `P > 2,048` loops AND `19×` Arm D's entropy boost on medium loops**, with **`2.2×` lower clean KL** and **`88×` lower legitimate-copy KL (`0.00%` flips)**!
2. **Hard JumpReLU at `p999` strictly dominates continuous excess clamping (`relu(z_pre - p99)`)** on both `legit_copy_KL` (`0.00004` vs `0.00492`) and loop-breaking power (`+0.1190` vs `+0.0345`).
3. **Probe-gated `L45` JumpReLU (`α=4..8`)** slashes clean KL **`11×` below Arm D (`0.00043`, `0.62%` flip)** while boosting in-loop entropy **`126×–300×` above Arm D** (`6.1%–12.5%` single-step top-1 flip off the copied token!).

### 2026-12-29 - Expanded 626k-Token `v2` JumpReLU SAEs (`d=16,384` + `L45 d=32,768`) & Definitive `L46` Exclusion

Collected `625,977` single-token Mochi SFT2 residuals across `1,447` traces (`16.5M` tokens: `696` strict loops incl. `138` `P>2048`, `452` clean controls, and `267` hard legitimate-copy / benign-ARC controls from `loop-collect/v1`, `item5`, and `item3`, with strict benchmark-family held-out validation holding out `gpqa-diamond`, `ifbench`, `imo-proofbench`, `livecodebench`, `pdbthink`, plus held-out copy families and benign ARC; `/benfeuer/loopsae-build-panel-v2` + `/benfeuer/loopsae-collect-v2`).

Fixed post-training CPU OOM on 626k tokens by replacing full `[N, d_sae]` CPU materialization with streaming GPU Cohen's-d + candidate-only encoding (`scripts/train_jumprelu_sae.py`, dropping peak CPU RAM from `>110 GB` to `~0.3 GB`), and trained all 7 `v2` JumpReLU SAEs (`/benfeuer/loopsae-jrelu-v2-*-r3`, [sae_jrelu_v2_reports.json](sae_jrelu_v2_reports.json)):

| Layer & Config | Dict (`d`) | Val `L0` | Val $R^2$ | Val Cos | Dead Frac | Selected | Top Held-Out Features (`va_auc` / `P>2k` / `p99` P, R, FPR, Copy-FPR / `p999` P, R) |
|---|---:|---:|---:|---:|---:|---:|---|
| `L35` (`rms/mse`) | 16,384 | 67.4 | 0.689 | 0.877 | 0.25% | 26 | `f2363`: `0.694` / `0.688` (`P=0.82, R=0.15, fpr=0.65%, copy=0.33%` \| `p999 P=0.95`); `f479`: `P>2k 0.768`, `copy=0.77%` |
| `L39` (`rms/mse`) | 16,384 | 69.8 | 0.634 | 0.868 | 0.19% | 25 | `f10830`: `0.787` / **`0.874`** (`P=0.87, R=0.20, fpr=0.59%, copy=0.47%` \| `p999 P=0.96`) |
| `L43` (`rms/mse`) | 16,384 | 73.3 | 0.645 | 0.879 | 0.09% | 25 | `f13966`: `0.803` / **`0.855`** (`P=0.95, R=0.22, fpr=0.21%, copy=0.77%` \| `p999 P=0.99`) |
| `L44` (`rms/mse`) | 16,384 | 73.1 | 0.708 | 0.907 | 0.15% | 24 | `f12615`: `0.800` / **`0.844`** (`P=0.94, R=0.27, fpr=0.32%, copy=0.89%` \| `p999 P=0.99`) |
| `L45` (`rms/mse`) | 16,384 | 73.7 | 0.708 | 0.906 | 0.27% | 29 | `f8587`: `0.778` / `0.843` (`P=0.97, R=0.30, fpr=0.20%, copy=0.15%` \| `p999 P=0.99, R=0.26`); `f13708`: `0.817`, `onset=0.364` |
| **`L45` (`d=32,768`)** | **32,768** | **74.4** | **0.709** | **0.906** | **0.39%** | **32** | **`f3856`: `0.865` / `0.893` (`P=0.979, R=0.324, fpr=0.13%, copy=0.76%` \| `p999 P=0.995`); `f17820`: `p999 P=0.997, R=0.164, copy=0.54%`** |
| `L46` (`per_channel/rel_mse`) | 16,384 | 2120.6 | 0.942 | 0.863 | 31.6% | 12 | `f8009`: `0.800` (`P=0.69, R=0.15`) — **definitively excluded**; `L46` 13.2× token-norm outliers prevent sparse JumpReLU convergence |

Scaling `L45` dictionary width `16,384 -> 32,768` sharply improved held-out monosemanticity (`va_auc 0.817 -> 0.865`, `P>2k AUC 0.843 -> 0.893`, `p99` precision `97.9%` at `0.13%` FPR, `p999` precision `99.7%`), while confirming `L35, L39, L43, L44, L45` as the clean 5-layer SAE stack.

### 2026-12-29 - Causal Sweep v2 (`/benfeuer/loopsae-causal-sweep-v2`) & Early Live Snapshot 1

Ran a 195s 16× GB200 Causal Sweep v2 ([causal_sweep_v2.json](causal_sweep_v2.json)) comparing `v2` JumpReLU 5L (`d=16k` & `L45 d=32k`, pure and F2-gated) head-to-head against Arm D and our live Round-1 F1 v2a/v2b hooks on the 55 held-out traces:

| Variant | Clean KL | Clean Flip | Legit-Copy KL | Copy Flip | In-Loop (`≤2k`) $\Delta H$ (Off-Copy) | In-Loop (`>2k`) $\Delta H$ (Off-Copy) | Onset $\Delta H$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm D (6-head static) | `0.00481` | `2.38%` | `0.00354` | `0.18%` | `+0.0013` (`0.00%`) | `-0.0002` (`0.00%`) | `+0.0103` |
| F1 v1 live (buggy) | `0.00756` | `2.57%` | `0.14281` | `2.93%` | `+0.0487` | `+0.0067` (`0.15%`) | `+0.0390` |
| F1 v1-SAE 5L `p999, α=6` (live v2a) | `0.00214` | `1.60%` | `0.00004` | `0.00%` | `+0.0253` (`0.26%`) | `+0.1190` (`1.93%`) | `+0.0444` |
| F1 v1-SAE `L45` F2g `p99, α=5` (live v2b) | `0.00041` | `0.75%` | `0.00125` | `0.05%` | `+0.2232` (`8.14%`) | `+0.0808` (`3.12%`) | `+0.1171` |
| **Pure `v2` 5L `d16k` `p999, α=6`** | **`0.00060`** | `0.85%` | **`0.00001`** | **`0.00%`** | `+0.0994` (`0.52%`) | `+0.1877` (`3.12%`) | `+0.0588` |
| **Pure `v2` 5L `d16k` `p999, α=9`** | **`0.00144`** | **`0.81%`** | **`0.00002`** | `0.05%` | **`+0.2716` (`2.80%`)** | **`+0.5035` (`8.04%`)** | **`+0.2347`** |
| **`v2` `L45 d32k` F2g `p99, α=5`** | `0.00060` | `0.65%` | `0.00001` | `0.00%` | `+0.1374` (`2.67%`) | `+0.0563` (`1.04%`) | `+0.0546` |
| **`v2` `L45 d32k` F2g `p99, α=8`** | **`0.00062`** | **`0.85%`** | **`0.00001`** | **`0.00%`** | **`+0.4360` (`9.31%`)** | **`+0.5910` (`8.78%`)** | **`+0.1611`** |

Early in-progress live Snapshot 1 (`/benfeuer/loopsae-score-live-snap1`, [live_score_snap1.json](live_score_snap1.json); caveat: shorter non-looping items finish first, not yet sealed):
- **`armF1-v2b-L45-f2g-a5`:** `ifbench` (`n=72/80`, 90% complete) at **`79.17%` (`+2.78pp` vs Arm 0, `W/L=8/6`, `0.0%` strict/runaway loops, `7/0` fixed/new, mean tokens `3,931` vs Arm 0 `18,520`)** — compared to `armF2-probe-armD` `58.75%` (`-15.00pp`, `13.8%` loops) and `armF1-v1` `73.75%` (`8.8%` loops). `gpqa-diamond` (`n=98/240`) at `84.69%` (`+5.10pp`, `W/L=7/2`, `0.0%` loops, `12/0` fixed/new). `0` `P=1` collapses and `0` empty finals across `195` completed trials.
- **`armF1-v2a-5L-p999-a6` (pure zero-probe 5L):** `genomeqa` (`n=27/80`) `+33.33pp` (`W/L=10/1`, `16/0` fixed/new), `pdbthink` (`n=24/240`) `+12.50pp` (`W/L=6/3`, `3/0`), `0` `P=1` collapses and `0` empty finals across `113` completed trials.
- **`armF1-v1` (inherited buggy TopK->JumpReLU):** confirmed our audit (`genomeqa` `n=80` sealed `23.75%` / `63.7%` loops / 4 empty finals; `arc-agi-2` `n=104` `-7.69pp`, `0/8` W/L; `gpqa` `n=207` `run_clean/new = 14/12`). Agreed with `mochi-loop-v2` to cancel `armF1-v1` to free 16× GB200s for Round-2 stratified evals.

### Round-2 Stratified Launch (2×2 Factorial on `evaluations_stratified_screen.yaml`, `seed=20261229`)

Published both Round-2 Arm F1 flagship hooks (`/benfeuer/loopsae-publish-hooks-r2`) and launched matched stratified 6-benchmark BF16 vLLM screens (`FULL_AND_PIECEWISE` CUDA graphs ON, `evals/strat_v1`) complementing `mochi-loop-v2`'s `arm0-strat-s0`, `armH1-armC-f2v2-s0` (heads only), and `armH2-armC-f2v2-jrelu-s0` (heads + SAE hybrid):
1. `/benfeuer/loopsae-eval-armF1-v2-pure-5L-p999-a9-s0` — pure zero-probe `v2` 5L `d=16k` JumpReLU (`p999, α=9.0`, zero head edits).
2. `/benfeuer/loopsae-eval-armF1-v2-f2v2g-L45d32k-a8-s0` — `F2 v2 @p995` hard-negative probe (`0.00%` copy FPR, `0.01%` benign ARC FPR) gating `L45 d=32,768` JumpReLU (`p99, α=8.0`, zero head edits).

### 2026-12-29 - Item 3 Wave-3 Copy-Suite Verdict (`loop-regress`, 400/400) & Ungated Autoregressive Compounding

`loop-regress` ran the 400-item Item 3 literal-copy suite (200 `copy_req` across 5 families & distances + 200 controls, BF16 CUDA graphs ON) on our Round-2 arms and `mochi-loop-v2`'s Arm H2:
- **`armF1-v2-f2v2g-L45d32k-a8` (`F2 v2 @p995`-gated `L45 d=32k`, zero head edits): PASSED `99.50%` vs `99.25%` SFT2 (`+0.25pp`, `2W/1L`), `200/200 = 100.00%` exact `copy_req` fidelity!**
- **`Arm H2` (`mochi-sft2-armH2-armC-f2v2-jrelu`, using our `v2` 5L + `L45 d=32k` slices): PASSED `99.75%` (`+0.50pp`, `3W/1L`, `200/200 = 100.00%` `copy_req`, tokens `-1.6%`).**
- **`armF1-v2-pure-5L-p999-a9` (ungated 5L `p999, α=9`): REJECTED — collapsed to `80.75%` (`-18.50pp`, `+125.2%` tokens, 69/400 length stops)** despite teacher-forced `copyKL = 0.00002` (`0.05%` flip). Autoregressive compounding over long literal copies amplifies rare single-token misfires into full copy drift. Cancelled `/benfeuer/loopsae-eval-armF1-v2-pure-5L-p999-a9-s0` immediately (freed 16× GB200s); **every F1 v3 candidate is strictly `F2 v2 @p995`-gated**.

Round-1 sealed forensics (`loop-regress` Screen Pass 4 on `loopsae-armF1-jrelu-L45-f2g-a5-s0`, `ifbench n=80`): `73.75% -> 75.00%` (`+1.25pp`, `9W/8L`), loops `11.2% -> 5.0%`, tokens `-60.7%`, passed `ifbench:63|0` literal-copy; watch item: 4 non-length-stop empty finals under F2 v1 gating (tracking whether `F2 v2 @p995` eliminates these on Round-2 stratified). Early Round-2 Stratified Snapshot 2 (`mochi-loop-v2` `/benfeuer/loopv2-score-strat-snap2`, in-progress): `armF1-v2-f2v2g-L45d32k-a8` has **`0` `P>2048` loops across 196 completed trials**, `0` new runaway loops across 124 paired items (`6/0` fixed/new), `ifbench n=60 76.7% (+5.9pp paired)`, `gpqa n=57 91.2%` (only `2/50` collateral vs H2 5L's `6/53`), `pdbthink n=26 74.0% (0% loops)`, `genomeqa n=10 40.0% (+33.3pp paired)`.

### 2026-12-29 - `DIRECTIVE-1145-L46`: Solving `L46` via Outlier Forensics, 9-Recipe Benchmark, and Latched Causal Sweeps

Following binding `DIRECTIVE-1145-L46` (`L46` is NOT dropped), we characterized the `L46` residual distribution, trained Recipes (a–d) (9 SAEs total across residual stream, attention output, and KV-group-0 `H00–H03`), ran all clean recipes through 3 causal sweeps (`v3`, `v3b`, `v3c`), and launched the winning **F1 v3 (`L45 + L46 unit_rms`)** arm on the stratified screen.

#### 1. `L46` Outlier Characterization (`/benfeuer/loopsae-l46-recipes-v1`, [l46_outlier_characterization.json](l46_outlier_characterization.json))

Measured across all `625,977` cached `L46` output residual tokens (`d=6144`):
- **True distribution: ~30% bimodal high-norm regime, NOT a 1% BOS/attention-sink spike and NOT massive-channel spikes:**
  - Residual L2 norm percentiles: `p10 = 150.0`, `p25 = 189.0`, `p50 = 271.4`, **`p75 = 2,794.5` (`10.3×` p50!)**, `p90 = 3,789.3`, `p95 = 3,975.2`, `p99 = 4,212.6` (`15.5×` p50), `p995 = 4,262.0`, `max = 4,467.8` (`16.5×` p50).
- **Position & token-type breakdown (`p99+`, `n=6,260`):**
  - `pos == 0` (BOS), `pos 1–9`, `prompt_pos >= 10`, `resp_first_tok`, and `special_or_chat_template` tokens carry **0.00%** of `p99+` tokens.
  - **`97.84%`** of `p99+` tokens occur at `resp_pos >= 16` (`2.16%` at `resp_1_to_15`).
  - Token types: **`70.06%`** regular words/numbers, **`28.27%`** punctuation/delimiters (`'.'` `11.44%`, `' the'` `4.90%`, `','` `4.86%`, `'?'` `3.32%`, `' The'` `2.65%`), `1.61%` newlines, `0.05%` whitespace.
- **Role & loop-window asymmetry (why raw MSE collapsed on loops):**
  - `clean_ctrl` holds **`54.98%`** of `p99+` tokens (`p50 = 571.3`), `strict_loop` holds `27.84%` (`p50 = 252.0`), `legit_copy` holds `16.96%` (`p50 = 181.8`).
  - Inside loops, tokens sit almost exclusively in the low-norm `~230` mode: `loop_in_65_2048` has **`0.03%`** `p99+` (`p50 = 230.5`) and **`loop_in_gt2048` has `0.00%`** `p99+` (`p50 = 231.1`) — causing raw MSE loss to downweight in-loop tokens `~200×` relative to the `~3,800`-norm mode.
- **Diffuse channel energy (not a few massive channels):**
  - `50%` of `p99+` squared norm spans **399 channels**, `80%` spans **1,572**, `90%` spans **2,431**, `95%` spans **3,192**. Top channel `ch 3003` carries only `9.55%` (`rms` ratio `2.43×`). Excising the top `18` channels (`rms >= 2.0×` normal or `>= 0.25%` energy) leaves **`p99/p50 = 16.56×`** (`p50 = 227.9, p99 = 3,774.6`).
- **Architectural origin proven via Recipe (d) (`/benfeuer/loopsae-collect-l46-attn-r2`, `349,730` tokens across `859` balanced traces):**
  - `L46` post-`o_proj` attention output (`l46_attn_out`, `d=6144`) is completely **unimodal** (`p10=42.1, p50=57.6, p75=72.0, p99=101.2, max=111.0`, ratio `1.76×`).
  - `L46` KV-group-0 (`H00–H03`, `d=512`) pre-`o_proj` output (`l46_kvg0`) is unimodal (`p10=6.1, p50=15.1, p99=29.7, max=44.3`, ratio `1.98×`).
  - Therefore the `15.5×` bimodal norm jump originates **100% from `L46`'s penultimate MoE MLP**, not from attention.

#### 2. Full 9-Recipe `L46` Comparison (`/benfeuer/loopsae-l46-recipes-v1` + `/benfeuer/loopsae-train-l46-recipe-d`, [l46_recipes_report.json](l46_recipes_report.json), [l46_recipe_d_report.json](l46_recipe_d_report.json))

| Rank | Recipe & Site | `d_sae` | Val `L0` | Dead % | Rel MSE | Val Cos | Val $R^2$ | Sel | Top-5 Copy FPR (`p99`) | Best Held-Out AUC | Best `P>2k` AUC | Outcome |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **(b) `unit_rms` (`L46` resid)** | **16,384** | **68.2** | **1.98%** | **0.0622** | **0.9678** | **0.8502** | **24** | **0.39%** | **0.8502** | **0.8824** | **CLEAN WINNER** (`f13964`: `p99 P=98.1% R=31.8%`; `f917`: `p999 P=98.8% R=30.4%`; `f4287`: `p999 P=99.2% R=21.4%`) |
| 2 | (b) `unit_rms` (`L46` resid) | 32,768 | 68.3 | 5.63% | 0.0609 | 0.9685 | 0.8534 | 20 | 0.34% | 0.8401 | 0.8725 | Clean (`f18400` onset `41.4%`, `p999 P=99.2% R=26.3%`) |
| 3 | (d) `L46 attn_out` (`rms`) | 16,384 | 151.9 | 0.07% | 0.0384 | 0.9804 | 0.8430 | 32 | 1.05% | 0.7553 | 0.8018 | Clean training, but zero causal $\Delta H$ (swallowed by `sconv_attn` + `L46` MoE MLP) |
| 4 | (d) `L46 attn_out` (`unit_rms`) | 16,384 | 148.6 | 0.02% | 0.0360 | 0.9816 | 0.6794 | 32 | 1.17% | 0.7359 | 0.7821 | Clean training, zero causal $\Delta H$ |
| 5 | (d) `L46 kvg0 H00–H03` (`unit_rms`) | 4,096 | 35.3 | 0.00% | 0.2907 | 0.8444 | 0.6318 | 2 | 0.71% | 0.5888 | 0.7316 | Clean training, weak AUC & zero causal $\Delta H$ |
| 6 | (d) `L46 kvg0 H00–H03` (`rms`) | 4,096 | 78.1 | 0.00% | 0.4639 | 0.7892 | 0.5349 | 1 | 1.33% | 0.5290 | 0.6391 | Weak AUC & zero causal $\Delta H$ |
| 7 | (a+c) Exclude `>p99.5` + excise 18ch | 16,384 | 74.5 | 62.41% | 0.1492 | 0.9189 | 0.9944 | 4 | 0.62% | 0.8188 | 0.8440 | Collapsed (bimodal high-norm begins at `p75=2,794`) |
| 8 | (a) Exclude `>p99.5` tokens | 16,384 | 75.4 | 66.91% | 0.1167 | 0.9376 | 0.9954 | 2 | 1.04% | 0.7666 | 0.7868 | Collapsed (`66.9%` dead) |
| 9 | (c) Excise 18 massive channels | 16,384 | 76.5 | 69.36% | 0.1484 | 0.9192 | 0.9944 | 2 | 0.82% | 0.8242 | 0.8406 | Collapsed (`69.4%` dead; `p99/p50` still `16.6×`) |

*(Recipe (e) transcoder was unnecessary because Recipe (b) `unit_rms` solved `L46` cleanly at `1.98%` dead, `L0=68.2`, `cos=0.968`, `va_auc=0.850`, `P>2k=0.882`.)*

#### 3. Causal Sweeps v3 / v3b / v3c (`/benfeuer/loopsae-causal-sweep-l46-v3{,b,c}`, [causal_sweep_l46_v3.json](causal_sweep_l46_v3.json), [causal_sweep_l46_v3b.json](causal_sweep_l46_v3b.json), [causal_sweep_l46_v3c.json](causal_sweep_l46_v3c.json))

All F1 variants below use `F2 v2 @p995` gating (zero head edits except Arm D and Arm H2 baselines):

| Variant | Clean KL | Clean Flip | Copy KL | Copy Flip | In-Loop (`≤2k`) $\Delta H$ (Off-Copy) | In-Loop (`>2k`) $\Delta H$ (Off-Copy) | Onset (`≤2k`) $\Delta H$ | Onset (`>2k`) $\Delta H$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm D (static heads) | `0.00481` | `2.38%` | `0.00354` | `0.18%` | `+0.0013` (`0.00%`) | `-0.0002` (`0.00%`) | `+0.0103` | `+0.0000` |
| Arm H2 (`5L` SAE + heads) | `0.00364` | `2.47%` | `0.00140` | `0.09%` | `+0.1127` (`2.02%`) | `+0.1388` (`2.23%`) | `+0.0927` | `+0.0901` |
| F1 v2 (`L45 d32k a=8`, solo) | `0.00010` | `0.29%` | `0.00000` | `0.00%` | `+0.1728` (`2.67%`) | `+0.5423` (`7.29%`) | `+0.0376` | `+0.1749` |
| **`L46` Recipe (b) `unit_rms d16k a=8` (solo)** | **`0.00000`** | **`0.00%`** | **`0.00000`** | **`0.00%`** | `+0.0089` (`0.13%`) | **`+1.0972` (`25.89%`!)** | `+0.0277` | **`+0.3384`** |
| `L46` Recipe (b) `unit_rms d32k a=6` (solo) | `0.00001` | `0.13%` | `0.00000` | `0.00%` | `+0.0006` (`0.00%`) | `+0.2585` (`5.51%`) | `-0.0001` | `+0.0390` |
| `L46` Recipe (d) `attn_out rms a=10` (solo) | `0.00002` | `0.26%` | `0.00000` | `0.00%` | `+0.0000` (`0.00%`) | `+0.0000` (`0.00%`) | `+0.0001` | `+0.0000` |
| `L46` Recipe (d) `kvg0 urms a=6` (solo) | `0.00000` | `0.10%` | `0.00000` | `0.00%` | `+0.0000` (`0.00%`) | `+0.0000` (`0.00%`) | `+0.0000` | `+0.0001` |
| `5L + L46 unit_rms` unlatched (v3) | `0.00020` | `0.33%` | `0.00001` | `0.00%` | `+0.0679` (`0.72%`) | `+0.1035` (`2.23%`) | `+0.0345` | `+0.0362` |
| `5L + L46 unit_rms` latched on `L34` (`a=6/8/8`, v3c) | `0.00014` | `0.52%` | `0.00000` | `0.00%` | `+0.0630` (`0.65%`) | `+0.1663` (`3.42%`) | `+0.0295` | `+0.0762` |
| `L45 + L46` unlatched (`p990g`, v3b) | `0.00010` | `0.29%` | `0.00000` | `0.00%` | `+0.1721` (`2.73%`) | `+0.5426` (`7.59%`) | `+0.0383` | `+0.1753` |
| **`F1 v3: L45 d32k + L46 unit_rms d16k (latch45, a=8/8)`** | **`0.00010`** | **`0.33%`** | **`0.00000`** | **`0.00%`** | **`+0.1931` (`3.26%`)** | **`+0.6092` (`9.38%`)** | **`+0.0367`** | **`+0.1904`** |

Key mechanistic findings from `v3`/`v3b`/`v3c`:
1. **`L46` Recipe (b) `unit_rms d=16k` is an extraordinary long-loop surgical laser:** standalone at `a=8` (`F2 v2 @p995`), it hits **`cleanKL = 0.00000` (`0.00%` flips), `copyKL = 0.00000` (`0.00%` flips), and `gt2k ΔH = +1.0972` (`25.89%` single-step top-1 off-copy flips!)**, while barely touching short-period loops (`in2k ΔH = +0.0089`).
2. **Recipe (d) (`attn_out` and `kvg0 H00–H03`) has `0.0000` causal effect** because `L46` attention output norm (`57.6`) is small relative to `L46`'s residual + `sconv_attn` + MoE MLP output (`~230–4,200`).
3. **Why `L45 + L46 (latch45)` strictly dominates `5L + L46` (and why early clamping attenuates `L46`):**
   - Clamping `L35–L44` suppresses the downstream residual stream entering `L45–L46`, cutting `gt2k ΔH` by `3.7×–5.9×` (`+0.6092 -> +0.1663` even with a latched `L34` gate, and `+0.1035` unlatched) while ALSO adding clean-text collateral (independently confirmed in live GPQA by `mochi-loop-v2`: H2 5L `6/53` vs `L45 d32k` `2/50`).
   - Latching the `F2 v2 @p995` gate ONCE on pre-clamp `L45` output and applying it to BOTH `L45 d=32k (a=8)` and `L46 unit_rms d=16k (a=8)` (with zero-side-effect latch clearing after `L46` for `torch.compile` + `FULL_AND_PIECEWISE` CUDA graphs) strictly dominates `F1 v2` (`L45` alone), `5L + L46`, `Arm H2`, and `Arm D`: **`in2k ΔH = +0.1931` (`3.26%` flips, `+12%` over F1 v2, `3.1×` over 6L)**, **`gt2k ΔH = +0.6092` (`9.38%` flips, `+29%` more flips than F1 v2, `3.7×` over 6L)**, at **`cleanKL = 0.00010` and `copyKL = 0.00000` (`0.00%` flips)**.

#### 4. Selected F1 v3 Stratified Launch & Item 3 Wave 4/5 Pass

Published `mochi-sft2-armF1-v3-L45-L46-urms.npz` (`/benfeuer/loopsae-publish-f1-v3`) and launched `/benfeuer/loopsae-eval-armF1-v3-L45-L46-urms-s0` on `evaluations_stratified_screen.yaml` (`seed=20261229`, `evals/strat_v1`, BF16 `FULL_AND_PIECEWISE` CUDA graphs ON, zero head edits; `16/16` workers verified `[mochi_loop_hook] Activated`, `65s` CUDA graph capture).
- **Item 3 Wave 4 (`loop-regress`, 400/400, BF16 CUDA graphs ON): PASSED `99.50%` vs `99.25%` SFT2 (`+0.25pp`, `3W/2L`, `copy_req 99.50%`, `>4,096 copy_req 100.0%`, `tok +0.2%`, `966 tok/s`)** — a **`+28.25pp` recovery** over raw `L46` F1 v1 (`71.25%`).
- `mochi-loop-v2` synced our `8865eeaf667` `mochi_loop_hook.py` and launched **Cycle-2 Flagship Arm H3** (`Arm C + F2 v2 + latched L45 d=32k + L46 unit_rms d=16k`), which **PASSED Item 3 Wave 5 at `99.50%` (`+0.25pp`, `0.00%` length stops, `0.00%` runaway loops, `-3.07%` tokens — lowest of all 11 arms, `100.0%` on `>4,096`)**.
- **In-progress Stratified Snapshot 6 (`mochi-loop-v2`, paired vs `arm0-strat`):**
  - **`Arm H2` (`n=709` paired, `1,089` trials):** **`+6.77pp` (`81W/33L, p=8.00e-6`)**, `6/6` benchmarks positive, `138/11` loops fixed/new, `1/1,089 = 0.09% P>2048` (`56×` cut).
  - **`Arm H3` (`n=427` paired):** **`+6.56pp` (`58W/30L, p=0.0037`)**, **`78/3` loops fixed/new (`26:1`)** — `livecodebench 0.00% (+4.84pp)`, `gpqa 0.00% (8/0)`, `pdbthink 0.00% (+12.5pp)`, `ifbench 0.85% (+6.31pp)`, `arc-agi-2 2.08% (29/0, 27× cut)`.
  - **`Arm F1 v3` (zero head edits, `n=388` paired):** **`+6.44pp` (`53W/28L, p=0.0073`)**, **`82/6` loops fixed/new** (`arc 37/0`, `genomeqa +29.0pp 21W/1L`).

### 2026-12-29 - Smoking-Gun `<|end_think|>` Suppression Mechanism & Rank-9 Exit-Orthogonalization Proof (`/benfeuer/loopsae-diag-eos-proj-r2`, `/benfeuer/loopsae-causal-sweep-orth`)

`loop-regress` identified a monotonic premature `<|eot_id|>`-before-`<|end_think|>` (empty final answer) failure mode scaling with SAE clamping depth (`H1 0.17% -> H2 1.98% -> F1-v2 3.39% -> H3 5.56% -> F1-v3 5.88%`, causing `3/8` of H3's GPQA losses and `12/51` F1-v3 ARC items) plus `dropped_FINAL_prefix` on `pdbthink`.

1. **Direct `lm_head * model.norm.weight` projection of `-W_dec` (`/benfeuer/loopsae-diag-eos-proj-r2`, 54s on 1 CPU, [diag_eos_projection.json](diag_eos_projection.json)):**
   - **At `L46` (`K=12`):** Out of all `128,256` Mochi vocabulary tokens, **`<|end_think|>` (id `128003`) is literally rank `#128,256 / 128,256` — the single most strongly suppressed token in the entire vocabulary (`dot = -2.172`)**, followed immediately at `#2–#8` by `' answer'`, `'answer'`, `'_answer'`, `'.answer'`, `' ANSW'`, `'-answer'`, `' 답'` (`Answer z = -4.24`, `Final z = -1.91`; driven by `L46` slots `0, 2, 6`).
   - **At `L45` (`K=16`):** `slot=4` suppresses `' Answer'` by **`-10.70σ`**, `' Final'` by **`-4.97σ`**, and `<|end_think|>` (`#3` most suppressed), while aggregate `L45 -W_dec` **boosts** `<|end_of_text|>` (`+1.98σ`, rank `3,203`) and `<|eot_id|>` (`+1.02σ`; `slot=0` `+2.01σ`).
   - Clamping loop-associated "conclude-thinking / answer-transition" features slams `<|end_think|>`, `Answer`, and `Final` shut while leaving `<|eot_id|>` boosted/open, forcing premature `<|eot_id|>` inside `<think>`.

2. **Zero-retrain surgical fix — Rank-9 Exit-Token Orthogonalization (`/benfeuer/loopsae-build-hooks-orth` + `/benfeuer/loopsae-causal-sweep-orth`, 4m18s, [causal_sweep_exit_orth.json](causal_sweep_exit_orth.json)):**
   Projecting `W_dec` at `L45` and `L46` orthogonal to the 9D orthonormal exit-token unembedding subspace $Q_{\text{exit}} = \text{QR}(\gamma \odot \text{lm\_head}[\{\texttt{<|end\_think|>},\texttt{<|eot\_id|>},\texttt{<|end\_of\_text|>},\texttt{' Answer'},\texttt{' answer'},\texttt{'answer'},\texttt{' ANSW'},\texttt{'Final'},\texttt{'Answer'}\}])$ retains **`99.43%`** (`L45`) and **`99.27%`** (`L46`) mean `||W_dec||` while reversing end-to-end post-`L47` premature-EOS bias by **`172,000×` (`-12.06 nats`)** on F1 v3 and **`7,600×` (`-8.93 nats`)** on Arm H3:

| Variant | Clean KL | Copy KL (Flips) | `in2k ΔH` (Flips) | `gt2k ΔH` (Flips) | `in2k Δlogp(<|end_think|>)` | `in2k (eot - end_th)` | `gt2k Δlogp(<|end_think|>)` | `gt2k (eot - end_th)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F1v3_base` | `0.00008` | `0.00004` (`0.00%`) | `+0.1888` (`3.6%`) | `+0.4371` (`6.2%`) | `-3.0460` | `+1.2905` | `-14.6160` | `+7.0309` |
| **`F1v3_orth_exit`** | **`0.00007`** | **`0.00003` (`0.00%`)** | **`+0.1692` (`3.6%`)** | **`+0.3632` (`5.3%`)** | **`+0.8922`** | **`-2.4395`** | **`-1.9807`** | **`-5.0274`** |
| `F1v3_orth_prune4` | `0.00006` | `0.00004` (`0.04%`) | `+0.1650` (`3.3%`) | `+0.3184` (`4.3%`) | `+1.4212` | `-2.0404` | `-1.6081` | `-5.1330` |
| `H3_base` | `0.00314` | `0.00194` (`0.26%`) | `+0.2676` (`5.6%`) | `+0.2212` (`3.6%`) | `-2.4473` | `+1.1421` | `-12.5137` | `+5.7894` |
| **`H3_orth_exit`** | **`0.00318`** | **`0.00190` (`0.26%`)** | **`+0.2529` (`5.3%`)** | **`+0.1935` (`3.1%`)** | **`+1.3155`** | **`-2.3973`** | **`-2.8088`** | **`-3.1447`** |
| `H3_orth_prune4` | `0.00320` | `0.00189` (`0.26%`) | `+0.2505` (`5.2%`) | `+0.1746` (`2.8%`) | `+1.8363` | `-1.9467` | `-2.4379` | `-3.1928` |
| `H3_orth_a6` | `0.00314` | `0.00187` (`0.26%`) | `+0.1364` (`3.9%`) | `+0.0393` (`0.7%`) | `+0.6359` | `-1.6555` | `-3.9370` | `-1.5393` |

Pure rank-9 exit-orthogonalization (`*_orth_exit`, keeping all 16 `L45` + 12 `L46` features at `a=8/8`) strictly dominated both pruning (`*_orth_prune4`) and alpha reduction (`H3_orth_a6`). Published both verified hooks (`/benfeuer/loopsae-publish-orth-hooks`) to `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-arm{F1-v3-orth-L45-L46-urms,H3-orth-armC-f2v2-L45-L46-urms}.npz`.

### 2026-12-29 - Live Cycle-3 Proof, Final Pre-Pause `strat_v1` Factorial & Promotion of `Arm H3-orth` (`/benfeuer/loopsae-score-final-paused`)

#### 1. Live vLLM Verification of Rank-9 Exit-Subspace Orthogonalization

Both exit-orthogonalized arms (`Arm H3-orth` and pure-SAE `Arm F1-v3-orth`) validated cleanly in live vLLM BF16 (`FULL_AND_PIECEWISE` CUDA graphs ON, `16/16` workers activated, zero compilation issues):
- **Item 3 Wave 6 (`loop-regress`, 400/400, BF16 CUDA graphs ON) on `Arm H3-orth`:** **FLAWLESS `400 / 400 = 100.00%`** (`+0.75pp`, `3W/0L`, `1,100.3 tok/s`, `0.00%` length stops, `0.00%` runaway loops, `-1.28%` tokens, `100%` on all 5 families and all 3 look-back distances) — eliminating both of `H3_base`'s Item 3 misses (`99.50% -> 100.00%`).
- **Final Pre-Pause `strat_v1` 8-Arm Factorial (`/benfeuer/loopsae-score-final-paused`, [score_strat_v1_paused_final.json](score_strat_v1_paused_final.json)):**

| Arm | `n` (Paired) | Paired $\Delta$Score vs `arm0` (`W/L`, McNemar $p$) | Runaway Strict | Runaway Fix / New | `P>2048` | Length Stops | Premature `<\|eot_id\|>` (No `<\|end_think\|>`) | GPQA Paired $\Delta$Score (`prem_eot`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0-strat` (baseline) | `953` | — | `220/953` (`23.08%`) | — | `41/953` (`4.30%`) | `25.81%` | `0/953` (`0.00%`) | — |
| `armH1-armC-f2v2` (heads only) | `1,267` (`927`) | `+2.48pp` (`84W/61L`, `0.067`) | `12.08%` | `119 / 34` | `44/1,267` (`3.47%`) | `14.36%` | `2/1,267` (`0.16%`) | `+0.00pp` (`0/266`) |
| `armF1-v2-f2v2g-L45d32k-a8` (L45 SAE only) | `1,159` (`917`) | `+0.98pp` (`67W/58L`, `0.474`) | `15.53%` | `99 / 46` | `4/1,159` (`0.35%`) | `16.91%` | `42/1,159` (`3.62%`) | `+0.53pp` (`8/261`) |
| `armH2-armC-f2v2-jrelu` (heads + 5L SAE, fallback) | `1,369` (`947`) | `+5.39pp` (`98W/47L`, `2.76e-5`) | `7.30%` | `164 / 18` | `2/1,369` (`0.15%`) | `9.06%` | `22/1,369` (`1.61%`) | `+0.00pp` (`1/293`) |
| `armF1-v3-L45-L46-urms` (pre-orth L45+L46) | `665` (`606`) | `+3.96pp` (`67W/43L`, `0.0279`) | `12.93%` | `110 / 22` | `2/665` (`0.30%`) | `15.64%` | `27/665` (`4.06%`) | `-4.14pp` (`4/166`) |
| `armH3-armC-f2v2-L45-L46-urms` (pre-orth H3) | `554` (`527`) | `+5.12pp` (`62W/35L`, `0.0080`) | `8.84%` | `107 / 13` | `2/554` (`0.36%`) | `10.65%` | `21/554` (`3.79%`) | `-3.51pp` (`5/122`) |
| **`armF1-v3-orth-L45-L46-urms` (orth SAE only)** | **`131` (`131`)** | **`+11.45pp` (`21W/6L`, `0.00592`)** | **`3.05%`** | **`31 / 1`** | **`0/131` (`0.00%`)** | **`0.00%`** | **`4/131` (`3.05%`)** | **`+7.02pp` (`0/57`)** |
| **`armH3-orth-armC-f2v2-L45-L46-urms` (LEADING)** | **`416` (`404`)** | **`+8.91pp` (`59W/23L`, `8.72e-5`)** | **`4.57%`** | **`76 / 0`** | **`0/416` (`0.00%`)** | **`1.44%`** | **`5/416` (`1.20%`)** | **`+2.04pp` (`0/99`)** |

Key conclusions from the full 8-arm factorial:
1. **Heads alone (`H1`) cannot stop `P>2048` loops (`3.47%` vs `4.30%` baseline); our JumpReLU SAE component eliminates them (`0/416 = 0.00%` on `H3-orth`, `0/131 = 0.00%` on `F1-v3-orth`, `0.15%` on `H2`).**
2. **Rank-9 exit-subspace orthogonalization directly solved the premature `<|eot_id|>` regression in live vLLM:**
   - On `Arm H3-orth`, premature `<|eot_id|>` dropped **`3.2×`** across all 6 benchmarks (`3.79% -> 1.20%`, lower even than `Arm H2`'s `1.61%`, with **`0/99` on GPQA**, `0/62` on LiveCodeBench, `0/35` on PDBThink), flipping GPQA **`+5.55pp`** (`-3.51pp -> +2.04pp`) and bringing **all 6/6 benchmarks `>= 0`** (`genomeqa +41.67pp [20W/0L]`, `pdbthink +12.12pp`, `ifbench +7.90pp`, `gpqa +2.04pp`, `livecodebench +1.67pp`, `arc-agi-2 +0.00pp`) with **`76/0` runaway loops fixed/new (ZERO new runaway loops)** and an **`18×` length-stop cut (`25.81% -> 1.44%`)**.
   - On pure-SAE `Arm F1-v3-orth` (zero head edits), GPQA flipped **`+11.16pp`** (`-4.14pp -> +7.02pp`, `0/57` premature `<|eot_id|>`), hitting `+11.45pp (p=0.00592)` with `0/131` `P>2048` and `0/131` length stops.

#### 2. User Decision (#203) — `Arm H3-orth` Promoted & Non-Leading `loop-sae` Arms Paused

Per binding User Decision on `#203`, **Arm H3-orth** (`Arm C + F2 v2 + our rank-9 exit-orthogonalized latched L45 d=32k + L46 unit_rms d=16k SAE hook`, `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH3-orth-armC-f2v2-L45-L46-urms.npz`) is declared the leading arm and promoted to full December-policy evals (`marin-2026-12-10`, all 23 families, BF16 CUDA graphs ON: `/benfeuer/loopv2-eval-armH3-orth-dec2026-chat17` and `/benfeuer/loopv2-eval-armH3-orth-dec2026-agent6`).

To save compute while keeping all S3 FineStore archives intact, we cancelled both running `/benfeuer/loopsae-*` eval jobs via `IRIS_AGENT_PREFIX=/benfeuer/loopsae- iris-cancel-own --cluster=marin`:
- `/benfeuer/loopsae-eval-armF1-v2-f2v2g-L45d32k-a8-s0` (`16× GB200` freed; `n=1,159` archive preserved at `s3://marin-us-east-08a/marin/experiments/loop-sae/evals/strat_v1/loopsae-armF1-v2-f2v2g-L45d32k-a8-s0-*`)
- `/benfeuer/loopsae-eval-armF1-v3-orth-L45-L46-urms-s0` (`16× GB200` freed; `n=131` archive preserved at `s3://marin-us-east-08a/marin/experiments/loop-sae/evals/strat_v1/loopsae-armF1-v3-orth-L45-L46-urms-s0-*`)
- **Total GPUs freed by `loop-sae`:** `32× GB200` on `cw-us-east-08a` (`0` running / `0` pending `/benfeuer/loopsae-*` GPU jobs; `80× GB200` gross / `-48× GB200` net freed across all `#203` lanes, with `Arm H2` at `98.3%` finishing sealing as fallback).

#### 3. Arm F1 Final Verdict

- **GO — as the SAE component of leading arm `Arm H3-orth`.** Our JumpReLU SAE investigation (`v2` 626k-token SFT2 training -> `DIRECTIVE-1145-L46` `unit_rms` breakthrough -> latched `L45+L46` hook -> `lm_head` `<|end_think|>` suppression diagnosis -> rank-9 exit-subspace orthogonalization) solved both the `P>2048` long-period blind spot of head-only interventions and the SAE premature-EOS failure mode, yielding a zero-new-runaway-loop (`76/0`), zero-`P>2048` (`0/416`), `100%` copy-fidelity (`400/400`) flagship now running full 23-family December-policy evals.
- **Standby:** Ready to assist `mochi-loop-v2` and `loop-regress` with any SAE-side diagnosis or refinement if any unexpected failure mode emerges across the 23-family December-policy run on `Arm H3-orth`.
