---
license: openmdw-1.1
base_model: open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21
base_model_relation: finetune
library_name: transformers
tags:
  - lean4
  - theorem-proving
  - sft
  - marin
---

# Grug-67B-A2B Lean-Snowball — Arm 1 (Goedel-Prover-V3, step 570)

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.

## Summary

This checkpoint is **Arm 1 (Goedel-only)** from the **Lean on Snowball** SFT experiment tracked in [marin-community/marin-logbooks#152](https://github.com/marin-community/marin-logbooks/issues/152).

- **Base model:** [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21) (`fe666478454e79fe6027a0bab0388d9abd68f51a`)
- **Arm / Phase:** Arm 1 (Goedel-Prover-V3 multi-turn traces)
- **Data mix:** Audited `PrincetonPLI/Goedel-Prover-V3-train` multi-turn compiler-interactive Lean 4 trajectories (`7,422` rows after excluding 4 eval-statement overlaps; `920.8M` total tokens / `501.93M` supervised assistant tokens; `5,031` packed 262k sequences; SFT registration receipts clean with 0 contaminated rows and 0 exact duplicates)
- **Training schedule:** 7.26 passes, 571 optimizer steps (exported bf16 checkpoint at 0-indexed `step-570`)
- **Recipe:** Phase 2b SFT recipe — bf16 weights, `seq_len=262,144`, `batch_size=64`, `per_device_parallelism=2`, `z_loss=1e-4`, `token_weighted_accumulation=False`, `GrugMoeAdamHConfig(lr=3e-4, adam_lr=3e-4, beta1=0.9, beta2=0.95, wd=0, grad_clip=1.0, warmup=0.03, cosine->0.1)` on 16× H100x8 nodes.

## Evaluation Results (`#12511` fixed Lean v4.34.1 kernel grader, `avg8`, `max_tokens=32,768`, 0 grader failures)

| Mode | Benchmark | avg8 pass@1 (95% CI) | pass@8 (95% CI) | Base avg8 / pass@8 |
| --- | --- | --- | --- | --- |
| Part A: One-Reply | `miniF2F` (n=244) | 21.57% `[17.52%, 25.72%]` | 38.93% (`95/244`) | 20.85% / 41.80% |
| Part A: One-Reply (131k cap) | `miniF2F` (n=244) | 21.06% `[17.11%, 25.20%]` | 36.89% (`90/244`) | 18.08% / 36.89% |
| Part A: One-Reply | `ProofNet-Verified` (n=365) | 1.54% `[0.68%, 2.60%]` | 4.66% (`17/365`) | 1.58% / 5.75% |
| Part B: Compiler-Interactive | `miniF2F-compiler` (n=244) | **48.77%** `[43.95%, 53.89%]` | **70.49%** (`172/244`) | 13.82% / 29.51% |
| Part B: Compiler-Interactive | `ProofNet-Verified-compiler` (n=365) | **21.96%** `[18.84%, 25.55%]` | **40.55%** (`148/365`) | 1.30% / 4.38% |

*Caveat:* Part B uses `mini-swe-agent` with Lean v4.34.1 + Mathlib across all models; because that tool format matches Arm 1's training traces, Arm 1 may gain in Part B partly from format familiarity. Part A one-reply is reported alongside as the format-independent check.

## License

Released under the [OpenMDW 1.1](LICENSE) license.
