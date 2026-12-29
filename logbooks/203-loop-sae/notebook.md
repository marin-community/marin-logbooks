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

## Inherited Handoff State (`mochi-loop-v2` @ `55706a84266`)

- Token activations (`v1`): `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1/` (`239,166` tokens from 372 `#198` traces across `L34, 35, 39, 42, 43, 44, 45, 46`; no benign ARC grids or legitimate-copy controls yet).
- TopK SAEs (`v1`, `d=16384, k=96`): trained on `L35, L39, L43, L45, L46` (`L44` not trained yet).
- Live F1 v1 eval running: `/benfeuer/loopv2-eval-armF1-sae-clamp-s0-r3` using `mochi-sft2-armF1-sae-clamp.npz` (`L35:12, L39:12, L43:12, L45:16` at `alpha=1.5`, `L46:4` at `alpha=1.0`).
- **Two immediate bugs identified by code inspection of F1 v1:**
  1. **TopK-to-JumpReLU threshold mismatch:** `f1_train_sae.py` computed `thresh_p99` on post-TopK `Z_tr`, yielding `thresh_p99 = 0.0` for any feature with `<1%` TopK control firing rate. At inference, `mochi_loop_hook.py` runs JumpReLU on `z_pre` without TopK, causing features with `thresh=0.0` (and underestimated `thresh`) to fire heavily on normal tokens.
  2. **Layer 46 SAE collapse:** `L46` (`rms_scale=26.07`) had `66.65%` dead features and >15 duplicate dense features (`fire_ctrl=52.6%`, `mu_ctrl=60..190`), two of which (`f3576`, `f3805`) entered the F1 v1 hook.

## Entries

### 2026-12-29 - Handoff, worktree setup, and F1 v1 audit launch

- Initialized `codex/203-loop-sae` from `codex/203-mochi-loop-v2` (`55706a84266`).
- Synced via Rhizome with `mochi-loop-v2`, `loop-collect` (corpus v1 landing at `loop-corpus/v1/` with `replay_token_ids` for both real and benign loops), and `loop-regress`.
- Launching `/benfeuer/loopsae-audit-v1` to quantify F1 v1's exact `z_pre` control firing rate, perturbation norm `||delta|| / ||h||`, `L46` outlier spectrum, per-feature precision/recall/lead-time, and early `ifbench` score on live F1 v1.
