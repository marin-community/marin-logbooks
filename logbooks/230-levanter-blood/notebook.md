---
title: "Can Blood express a Levanter training step through XLA?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/230"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/4", "https://github.com/marin-community/marin-logbooks/issues/226"]
research_branch: "codex/230-levanter-blood"
marin_base_revision: "a9e370a0e9b5387d62db5ef94c296e5eff354b26"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: active
---

# Can Blood express a Levanter training step through XLA?

## Question and decision criteria

The [fork](https://github.com/hammer/blax) starts from [blax at c8d9ddf](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/README.md). Test whether Blood can generate a real program for XLA from a traced graph, including reverse-mode derivatives. Compare with Levanter’s native array layers. Measure the cost of changing the frontend separately from kernel, hardware and model changes.

Start on a single CPU with synthetic data. Use a non-square projection to catch transposition errors and compare normalization, projection, loss, all input gradients, and several parameter updates. Use FP32 first. Test BF16 conversion points explicitly and treat any discrepancy as evidence about the missing semantics. Require a masked update to preserve the state when skipped. A pass supports another bounded trial. A production move would require sharding, reproducible checkpoint continuation, and an economic advantage over native JAX.

## Baseline

On 2026-12-30 the [upstream graph](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/graph.blood#L20-L79) represents operations, inputs and shapes. [Its derivatives](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/grad.blood#L3-L33) are graphs too. The [Metal backend](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/README.md#limits) uses FP32, the CPU interpreter FP64. Neither is the numerical control. Use [RmsNorm](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/layers/rms_norm.py#L36-L44) and [Linear](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/layers/linear.py#L44-L54) from the Marin base above, with [Native Llama defaults](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L119-L165).

On Linux x86-64 (AMD EPYC 9554P VM), [Blood 0.0.24](https://github.com/anomalyco/blood/releases/tag/v0.0.24), Clang 18.1.3, `blood pkg fetch` and `blood check` succeeded on unchanged upstream. `blood test` passed 44 tests. The remaining 29 could not link the Apple libraries, including the vDSP conversion routines. Report those separately on the fork. No accelerator jobs.

## Entries

### 2026-12-30 21:32 UTC · Choose an interface

[Levanter already emits StableHLO for inspection](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/trainer.py#L1013-L1019). Emit [StableHLO](https://openxla.org/stablehlo/spec) from Blood and give that module directly to the same XLA runtime through jaxlib. That tests a new graph producer while keeping the compiler fixed. A direct [PJRT C API](https://openxla.org/xla/pjrt) client and device-specific implementations can wait until this comparison reveals a reason to maintain them.

### 2026-12-30 21:36 UTC · Freeze the comparison

Use the [Blood emitter and examples](https://github.com/hammer/blax/tree/cbe432cbca573dce39adb0a0f293f9c9dc7846b8/hlo) built from `cbe432cbca573dce39adb0a0f293f9c9dc7846b8`. All nine emitted modules compiled with the CPU client. The [projection example](https://github.com/hammer/blax/blob/cbe432cbca573dce39adb0a0f293f9c9dc7846b8/hlo/README.md) returned a loss of 1.0 for unit inputs, identity rows and zero targets. The workspace ran 46 tests successfully including both new checks. As before, Linux could not link 28 Metal tests and one GPU Pixel test. The two new checks verify unsupported lookup and incompatible state shapes.

Compare 32 deterministic seeds per precision using `compare.py`. The FP32 norm has learned scale, epsilon 1e-5, four rows and width eight. Rows include zero and near-zero values. The projection has three outputs. Test either all FP32, or BF16 operands *and result* on forward and backward matrix products with FP32 elsewhere. Test the same strict elementwise rule on both paths, absolute error ≤ 1e-5 + 1e-5 × |reference|. Report mismatches by field and by seed. For the loop check both parameter arrays and summed loss at lengths 1, 8 and 32. Carry only those three values. Test inactive steps using NaN data. Seed 0 skips every step and seed 1 executes every step. The remaining masks skip one position out of three.

Also replay the [frozen Snowball output head](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/vendor/skyrl/skyrl-train/tests/fixtures/grug_training_oracle) using the final hidden states, output weights and five next-token labels, with the sixth row ignored. Compare all logits, mean negative log likelihood and the gradient of the output matrix. This control predates the fork. It does not run the decoder.

Time 101 alternating pairs of synchronized 32-step calls after ten warmups per module, with the same jaxlib client and arrays on the CPU. Use the JAX-lowered module as the second program. Report compilation separately. No cost estimate for a production language switch can be inferred from this small workload.
