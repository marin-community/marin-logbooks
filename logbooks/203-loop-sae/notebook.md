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

### Next Steps

- Wait for Round-1 (`v2a`, `v2b`) and Round-2 stratified (`pure-5L-p999-a9`, `f2v2g-L45d32k-a8`) cells to seal; score strict + R9+G1 LLM-judge loop rates, core + held-out accuracy, exact `tok/s` overhead (`record.inference_metrics.generation_tokens_per_second`), and hand every sealed directory + regression item to `loop-regress` (and coordinate Item 3 copy-suite server reuse).
- Compare the complete 2×2 (`Arm 0`, `Arm D`, `Pure F1`, `F2v2-gated F1`, `H1`, `H2`) and deliver the final evidence-backed go/no-go decision for Arm F1.
