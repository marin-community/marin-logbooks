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
