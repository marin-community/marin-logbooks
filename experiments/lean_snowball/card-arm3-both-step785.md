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

# Grug-67B-A2B Lean-Snowball — Arm 3 (Goedel-Prover-V3 + Nemotron Combined, step 785)

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.

## Summary

This checkpoint is **Arm 3 (Combined agentic + whole-proof SFT)** from the **Lean on Snowball** experiment tracked in [marin-community/marin-logbooks#152](https://github.com/marin-community/marin-logbooks/issues/152).

- **Base model:** [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21) (`fe666478454e79fe6027a0bab0388d9abd68f51a`)
- **Arm / Phase:** Arm 3 (Goedel-Prover-V3 multi-turn traces + `#11648` verified Nemotron single-shot Lean proofs in one SFT)
- **Data mix:** `94,064` total rows (`7,422` audited `PrincetonPLI/Goedel-Prover-V3-train` multi-turn compiler-interactive trajectories + `86,642` `#11648` verified Nemotron whole-proof Lean 4 rows, after excluding eval statement overlaps against miniF2F, ProofNet-Verified, PutnamBench, and IMO-LeanProofBench); `1,526.6M` total tokens / `1,003.87M` supervised assistant tokens per epoch (`6,932` packed 262k sequences)
- **Training schedule:** `7.26` epochs, `786` optimizer steps (`~7.28B` supervised assistant tokens trained; exported bf16 checkpoint at 0-indexed `step-785`)
- **Recipe:** Phase 2b SFT recipe — bf16 weights, `seq_len=262,144`, `batch_size=64`, `per_device_parallelism=2`, `z_loss=1e-4`, `token_weighted_accumulation=False`, `GrugMoeAdamHConfig(lr=3e-4, adam_lr=3e-4, beta1=0.9, beta2=0.95, wd=0, grad_clip=1.0, warmup=0.03, cosine->0.1)` on 16× H100x8 nodes.

## Evaluation Results (`#12511` fixed Lean v4.34.1 kernel grader, `avg8`, `max_tokens=32,768/turn`)

| Mode | Benchmark | avg8 pass@1 (95% CI) | pass@8 (95% CI) | Base avg8 / pass@8 |
| --- | --- | --- | --- | --- |
| Part A: One-Reply | `miniF2F` (n=244) | **35.81%** `[30.99%, 40.68%]` | **57.79%** (`141/244`) | 20.85% / 41.80% |
| Part A: One-Reply | `ProofNet-Verified` (n=365) | **4.83%** `[3.25%, 6.51%]` | **12.05%** (`44/365`) | 1.58% / 5.75% |
| Part B: Compiler-Interactive | `miniF2F-compiler` (n=244) | **62.91%** `[58.15%, 67.78%]` | **82.38%** (`201/244`) | 13.82% / 29.51% |
| Part B: Compiler-Interactive | `ProofNet-Verified-compiler` (n=365) | **31.65%** `[27.98%, 35.76%]` | **52.60%** (`192/365`) | 1.30% / 4.38% |

*Caveat:* Part B uses `mini-swe-agent` with Lean v4.34.1 + Mathlib across all models; because that tool format matches the Goedel training traces, Part A one-reply is reported alongside as the format-independent check.

## License

Released under the [OpenMDW 1.1](LICENSE) license.
