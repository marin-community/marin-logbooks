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

# Grug-67B-A2B Lean-Snowball — Arm 2 (Nemotron Verified Lean Proofs, step 267)

Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. Use at your own risk in production settings.

We release our tools to the public with the intent that they are used safely, ethically, and responsibly. They are meant to contribute to the public's understanding of science, and aid in its advancement. By using this Marin model, you agree to comply with all applicable law.

## Summary

This checkpoint is **Arm 2 (Verified one-reply Lean proofs)** from the **Lean on Snowball** SFT experiment tracked in [marin-community/marin-logbooks#152](https://github.com/marin-community/marin-logbooks/issues/152).

- **Base model:** [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21) (`fe666478454e79fe6027a0bab0388d9abd68f51a`)
- **Arm / Phase:** Arm 2 (Verified single-shot Lean proofs, matched on trained tokens to Arm 1)
- **Data mix:** Marin PR #11648 verified Nemotron Lean 4 one-reply proofs (`86,642` rows after excluding 11 eval-statement overlaps; `605.8M` total tokens / `501.94M` supervised assistant tokens; `2,364` packed 262k sequences)
- **Training schedule:** 7.26 passes, 268 optimizer steps (exported bf16 checkpoint at 0-indexed `step-267`)
- **Recipe:** Phase 2b SFT recipe — bf16 weights, `seq_len=262,144`, `batch_size=64`, `per_device_parallelism=2`, `z_loss=1e-4`, `token_weighted_accumulation=False`, `GrugMoeAdamHConfig(lr=3e-4, adam_lr=3e-4, beta1=0.9, beta2=0.95, wd=0, grad_clip=1.0, warmup=0.03, cosine->0.1)` on 16× H100x8 nodes.

## Evaluation Results (`#12511` fixed Lean v4.34.1 kernel grader, `avg8`, `max_tokens=32,768`, 0 grader failures)

| Mode | Benchmark | avg8 pass@1 (95% CI) | pass@8 (95% CI) | Base avg8 / pass@8 |
| --- | --- | --- | --- | --- |
| Part A: One-Reply | `miniF2F` (n=244) | **30.38%** `[26.02%, 35.04%]` | **54.10%** (`132/244`) | 20.85% / 41.80% |
| Part A: One-Reply | `ProofNet-Verified` (n=365) | **4.66%** `[3.08%, 6.37%]` | **11.23%** (`41/365`) | 1.58% / 5.75% |
| Part B: Compiler-Interactive | `miniF2F-compiler` (n=244) | 13.06% `[10.19%, 16.29%]` | 28.69% (`70/244`) | 13.82% / 29.51% |
| Part B: Compiler-Interactive | `ProofNet-Verified-compiler` (n=365) | 1.47% `[0.82%, 2.23%]` | 5.75% (`21/365`) | 1.30% / 4.38% |

## License

Released under the [OpenMDW 1.1](LICENSE) license.
