# November 30, 2026 — Atomic Ops BLR rerun

The published [Atomic Ops 0.2.0 release](https://pypi.org/project/atomic-ops/0.2.0/)
supplies both `atomic_ops` and `atomic_gdn2`. The 0.2.0 wheel SHA256 is
`9b7cf98212bbc1fae6c39cc476276d39ade82d25c5241d3bbfa4d4baea59a99f`.
The 0.1.0 wheel used to verify the original module's source has SHA256
`c4ba0fbd968c9a2fc7d6be2e9673997e9f7c2e12ec4a191edd202ad613cab518`.

The [benchmark driver](../run-atomic-blr.sh) uses JAX and jaxlib 0.11.1
and libtpu 0.0.46. It compares the two published implementations and
the archived Marin candidate on one device with the CPU oracle, two
warmups, and 20 synchronized repetitions per mode. The representative
grid is `[B,4096,6,128]` for batches 4 and 8, FP32/BF16, seeds 0 and 1,
and maximum log-decay magnitude 0.01. The BLR follow-ups use BT128,
score blocks 128/32, and MB8. The other configuration details, including
compiler flags and numerical tolerances, are in the rows.

The first archived result is the v5p segmented run. It evaluated eight
chunks per call with `bf16x3` or `highest` B1/B2/B3 precision. The job
completed all 32 rows and returned a nonzero exit because five FP32
configurations missed a gradient gate.
See the [notebook](../notebook.md#november-30-2026--atomic-ops-blr-baseline)
for the selected timings and the remaining FP32 discrepancy.

| Run | Seed 0 | Seed 1 |
| --- | --- | --- |
| v5p segmented | [Rows](atomic-blr-20261130-v5p-segmented-seed0.jsonl) | [Rows](atomic-blr-20261130-v5p-segmented-seed1.jsonl) |
| v5p segmented, highest backward precision | [Rows](atomic-blr-20261130-v5p-segmented-highest-seed0.jsonl) | [Rows](atomic-blr-20261130-v5p-segmented-highest-seed1.jsonl) |

The segmented measurements use
[source `9254a5e340`](https://github.com/marin-community/marin-logbooks/tree/9254a5e340d5c104ccfc2308f10473f0e021267a).
The JSONL export preserves all timing samples and per-output error
summaries. Repeated TPU-oracle diagnostics, traceback text, and
worst-element details for passing gates have been omitted.

## v5p batch 4

The batch-4 sweep completed 56 rows per seed. The table selects the
fastest configuration for each implementation that met the [CPU
oracle tolerances](../benchmark.md#correctness-and-timing) for both
seeds. Each result is the median of two per-seed medians from 20
synchronized samples. Latency measures a full forward-plus-backward
call over 4096 tokens.

| Input dtype | Original port (ms) | Marin candidate (ms) | Atomic BLR (ms) | Marin / BLR |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 49.758 | 15.471 | 5.478 | 2.82× |
| BF16 | 49.639 | 15.430 | 4.592 | 3.36× |

Forward plus backward used BT128/MB32 for the original port and
BT128/MB16 for Marin. BLR used BT128/MB8 for both dtypes, grouping
eight 128-token chunks per Pallas call and using `highest` backward
precision for FP32. BLR's BF16 winner used 32 chunks per Pallas call
and `bf16x3` backward precision.

The v5p batch-4 files isolate completed rows from the representative
sweep at [source `372ceaa5b6`](https://github.com/marin-community/marin-logbooks/tree/372ceaa5b66dedb73f3b5bfea489fce5ed7c82a4).
Its seed-0 process hit the 24 GiB host memory limit during batch 8.
The batch-8 rerun isolates that shape in a job with a 48 GiB limit.

## v6e and v4 segmented runs

The v6e segmented run recorded 22 accepted rows. BLR took 5.457 ms
for batch-4 FP32 and 4.774/9.354 ms for batch-4/8 BF16 in forward plus
backward. The medians use the fastest configuration that passed both
seeds. The v4 segmented run rejected all 16 configurations at backward
compilation with an unsupported sublane gather.

| Run | Seed 0 | Seed 1 |
| --- | --- | --- |
| v5p batch-4 sweep | [Rows](atomic-blr-20261130-v5p-batch4-seed0.jsonl) | [Rows](atomic-blr-20261130-v5p-batch4-seed1.jsonl) |
| v6e segmented | [Rows](atomic-blr-20261130-v6e-segmented-seed0.jsonl) | [Rows](atomic-blr-20261130-v6e-segmented-seed1.jsonl) |
| v6e segmented, highest backward precision | [Rows](atomic-blr-20261130-v6e-segmented-highest-seed0.jsonl) | [Rows](atomic-blr-20261130-v6e-segmented-highest-seed1.jsonl) |
| v4 segmented | [Rows](atomic-blr-20261130-v4-segmented-seed0.jsonl) | [Rows](atomic-blr-20261130-v4-segmented-seed1.jsonl) |
| v4 segmented, highest backward precision | [Rows](atomic-blr-20261130-v4-segmented-highest-seed0.jsonl) | [Rows](atomic-blr-20261130-v4-segmented-highest-seed1.jsonl) |
