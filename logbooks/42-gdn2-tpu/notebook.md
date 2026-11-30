---
title: "Gated DeltaNet-2 TPU kernels"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/42"
related_issues: ["https://github.com/marin-community/marin/pull/9350"]
research_branch: "codex/42-gdn2-tpu"
marin_base_revision: "acd9b1193678436b3c6b714b06f297ace586c50c"
archive_template_revision: "261c88369ab6bfe81d297a2b0f78710e139c99c3"
status: complete
---

# Gated DeltaNet-2 TPU kernels

Compare a single-device Gated DeltaNet-2 Pallas candidate with Atomic Ops. Accept a timing only after the output, final state, and gradients for all six token inputs and the initial state pass an independent FP32 CPU recurrence. The comparison uses the fastest accepted baseline tile for each shape and dtype.

## September 2026 sweeps

The candidate replaced off-diagonal pairwise exponentiation and reduction with boundary-centered matrix products. The diagonal calculation masked noncausal pairs before exponentiation. TPU v4 needed a feature-first diagonal score layout because its compiler rejected the feature-last reduction. The candidate used an exact triangular solve and accepted strong negative log-decays without clipping.

The preserved source snapshots, hardware settings, seeds, tile grids, timings, and rejected configurations are in the [measurement report](measurements/README.md). At batches 4 and 8 with 4096 tokens, six 128-dimensional heads, and FP32 or BF16 input, the snapshots measured 3.05–3.27× faster forward+backward on v5e/v5p and 3.12–3.22× on v6e. The v4 baseline failed to compile, and candidate BT256 backward exceeded VMEM. BT128 won on all four devices, with MB16 on v4/v5e/v5p and MB32 on v6e. Batches 5–7 were unmeasured.

To reproduce a historical row, check out the base revision in its source manifest and restore the manifest's `files` mapping at the recorded paths. Use the hardware, flags, and command in the report. The manifests preserve the source contents and digest. Restricted bundle locations are omitted from the public archive.

## November 2026 correctness check

The refactor moved the baseline to the published `atomic-ops==0.1.0` wheel, shared the candidate's forward stages and scan, and removed an unused backward operand. The benchmark and kernel source in this branch were extracted from [Marin commit `c856c4b8d0`](https://github.com/marin-community/marin/tree/c856c4b8d0cb39a3ff1f0e1c1de9a50104814a58). The smoke test ran the same executable sources at [`c82bff30aa`](https://github.com/marin-community/marin/tree/c82bff30aa4be02ccbf1be800fe4f3b36dc8bcac), with the intervening commit changing documentation only.

The v5e smoke test used shape `[1,256,1,128]`, BT128/MB16, FP32/BF16, one warmup, two repetitions, JAX 0.11.1, and `LIBTPU_INIT_ARGS=--xla_tpu_scoped_vmem_limit_kib=50000`. All eight candidate and baseline forward and forward+backward comparisons passed the CPU oracle. All 12 stage probes passed. The local CPU interpretation matrix passed all 12 cases. See the [benchmark commands and tile guidance](benchmark.md).

## November 30, 2026 — Atomic Ops BLR baseline

The three-way rerun adds `atomic_gdn2.make_blr_trainable` from
`atomic-ops==0.2.0` at the request in [issue #42](https://github.com/marin-community/marin-logbooks/issues/42#issuecomment-7131763995).
The `atomic_ops/` files in the 0.2.0 and 0.1.0 wheels match byte for byte.
All implementations use the same seeded inputs and cotangents, `wy_eps=0`,
and the original output, final-state, and seven-gradient CPU gates. BLR
converts between the harness's token-major layout and its own head-major
layout inside the timed function. See the [benchmark commands](benchmark.md#block-local-rescaling-baseline).

The published 32-chunk BLR preset exceeded VMEM in the first v5p FP32
backward runs. The first v6e FP32 case with BT128/MB8 compiled and missed
the key-gradient tolerance. The follow-up tested BT128/MB8 with eight
chunks per call and both `bf16x3` and `highest` backward matmul precision.
On v5p, the following tiles passed with both seeds at `[B,4096,6,128]`.
Latency is the median of the two per-seed medians, with 20 synchronized
samples per seed.

| Batch | Input dtype | Backward matmul precision | Forward (ms) | Forward + backward (ms) |
| --- | --- | --- | ---: | ---: |
| 4 | FP32 | `highest` | 2.516 | 5.478 |
| 4 | BF16 | `bf16x3` | 2.418 | 4.828 |
| 8 | BF16 | `bf16x3` | 4.567 | 9.231 |

Batch-8 FP32 with `highest` passed seed 1. Seed 0 exceeded the decay-gradient
tolerance at one element, `[6,1535,5,29]` (observed 0.166424, CPU oracle
0.174494). Regenerating the seed on CPU produced a log-decay of
`−2.86e−8` there, and the last two FP32 cumulative log-decays in that chunk
rounded to the same value. BLR's backward uses strict-negative masks in
several decay terms. The rounded tie suggests a mechanism for the observed
error.

The [four row files](measurements/atomic-blr-20261130.md) preserve the
segmented v5p measurements. The representative three-way sweeps are in
progress.

### Three-way comparison at batch 4 on v5p

At `[4,4096,6,128]`, the fastest BLR configurations that passed both
seeds were 2.82× faster than the Marin candidate with FP32 inputs and 3.36×
faster with BF16 inputs in forward plus backward. The original Atomic Ops
port took 49.758 ms and 49.639 ms, respectively. The same-case comparison
and selected tiles are in the [measurement report](measurements/atomic-blr-20261130.md#v5p-batch-4).

With eight chunks per call on v6e, BLR passed both seeds at batch-4 FP32
with `highest` backward precision and at batches 4 and 8 with BF16
inputs and `bf16x3` backward precision. Both batch-8 FP32
configurations missed at least one seed, as on v5p. All tested
four-chunk BLR configurations on v4 hit an unsupported sublane gather
when compiling backward. The full sweeps and the v5p
batch-8 rerun were still in progress at this checkpoint.

### Representative rerun results

Among direct two-seed comparisons that passed both modes, Atomic BLR
was 2.13–3.38× faster than the Marin candidate in forward plus backward.
This covers batch-4 FP32 and BF16 on v5e, v5p, and v6e, and batch-8 BF16
on v5e and v5p. The same batch-8 FP32 seed-0 decay-gradient discrepancy
appeared on all three generations. BLR had no batch-8 FP32 timing that
passed both seeds.

The v4 sweep confirmed that Marin BT128/MB16 passed both batches and
both dtypes. The original Atomic Ops port and BLR produced no accepted
v4 timing pair. The v5e follow-up used a restricted BT128 grid.
On v6e, worker failures interrupted batch-8 seed-1 confirmation. Its
batch-8 BF16 three-way comparison is exploratory and uses seed 0.

The [measurement report](measurements/atomic-blr-20261130.md) includes
the source revisions, all 750 archived rows, and the two-seed
forward and forward-plus-backward summary.

## Decision

Keep the harness, tuning cache, stage probes, and measurement evidence here. [Marin #9350](https://github.com/marin-community/marin/pull/9350) carries the candidate, independent reference, parity tests, and their user-facing contract.
