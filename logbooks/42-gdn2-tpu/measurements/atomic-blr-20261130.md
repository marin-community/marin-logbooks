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

## v4 three-way sweep

Both seeds completed all 224 rows combined. The original Atomic Ops
port failed Mosaic compilation with an unsupported sublane gather.
BLR with its 32-chunk preset exceeded the 16 MiB VMEM limit.
With four chunks per call, BLR compiled forward and hit an unsupported
sublane gather during backward compilation. Neither Atomic Ops
implementation had an accepted timing pair.

Marin passed both seeds and both modes with BT128 at both microblock
sizes. BT256 backward exceeded VMEM. The fastest passing configuration
was BT128/MB16 for every shape and dtype below.

| Input dtype | Batch 4 forward + backward (ms) | Batch 8 forward + backward (ms) |
| --- | ---: | ---: |
| FP32 | 48.131 | 95.634 |
| BF16 | 44.881 | 89.052 |

[v4 sweep seed 0](atomic-blr-20261130-v4-sweep-seed0.jsonl) and
[v4 sweep seed 1](atomic-blr-20261130-v4-sweep-seed1.jsonl).

## v5p batch 8

The isolated run completed 56 rows per seed. The original port and
Marin passed every tested configuration. BLR's 32-chunk preset ran out
of VMEM in backward on every FP32 tile. The segmented FP32 tiles
compiled, and each missed at least one gradient gate. BF16 passed
both seeds and was 3.38× faster than Marin at the fastest accepted tile.

| Input dtype | Original port (ms) | Marin candidate (ms) | Atomic BLR (ms) | Marin / BLR |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 98.562 | 30.121 | — | — |
| BF16 | 98.324 | 30.045 | 8.881 | 3.38× |

The winning tiles were BT128/MB32 for the original port, BT128/MB16
for Marin, and BT128/MB8 with 32 chunks per call and `bf16x3` backward
precision for BLR. The batch-8 rerun uses
[source `93fa50c87c`](https://github.com/marin-community/marin-logbooks/tree/93fa50c87cabb011fc176cf94fa93f33d473e365).
[v5p batch-8 seed 0](atomic-blr-20261130-v5p-sweep-batch8-seed0.jsonl) and
[v5p batch-8 seed 1](atomic-blr-20261130-v5p-sweep-batch8-seed1.jsonl).

## v5e batch 4

Both seeds passed all 40 rows in the bounded BT128 comparison. The
original port and Marin swept MB16 and MB32. BLR used MB8, four
chunks per Pallas call, and `highest` backward precision for FP32 and
BF16.

| Input dtype | Original port (ms) | Marin candidate (ms) | Atomic BLR (ms) | Marin / BLR |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 59.553 | 19.349 | 8.298 | 2.33× |
| BF16 | 58.672 | 19.135 | 7.615 | 2.51× |

The v5e confirmation uses
[source `e155200885`](https://github.com/marin-community/marin-logbooks/tree/e155200885472877c785602bb7a79a4b0727fade).
[v5e batch-4 seed 0](atomic-blr-20261130-v5e-confirm-v5e-seed0.jsonl) and
[v5e batch-4 seed 1](atomic-blr-20261130-v5e-confirm-v5e-seed1.jsonl).

## v6e confirmation

Seed 0 completed the full 112-row sweep on v6e-4. Iris lost that worker
after the sweep. The archived rows come from its retained log. The smaller seed-1
confirmation used v6e-8 with one active device, BT128/MB32 for the
original port and Marin, and the BLR BT128/MB8 preset. It completed
both batch-4 dtypes before its worker failed during batch 8. Batch-4
comparisons use the same tested tile in both seeds for each
implementation. The tested segmented BLR FP32 variant passed both
seeds at batch 4, and the 32-chunk BLR preset passed both BF16 seeds
at batch 4.

| Batch | Input dtype | Seeds | Original port (ms) | Marin candidate (ms) | Atomic BLR (ms) | Marin / BLR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 | FP32 | 0, 1 | 36.642 | 11.612 | 5.457 | 2.13× |
| 4 | BF16 | 0, 1 | 36.358 | 11.616 | 4.583 | 2.53× |
| 8 | BF16 | 0 | 72.033 | 22.391 | 8.813 | 2.54× |

The batch-8 BF16 ratio is exploratory and uses only seed 0.
BLR had no accepted two-seed timing at batch-8 FP32. The table uses
BLR BT128/MB8 with eight chunks and `highest` backward precision for
FP32 and 32 chunks with `bf16x3` for BF16.

[v6e seed-0 sweep rows](atomic-blr-20261130-v6e-sweep-seed0.jsonl) and
[v6e seed-1 confirmation rows](atomic-blr-20261130-v6e-confirm-seed1.jsonl).
The seed-1 confirmation used
[source `9d70877575`](https://github.com/marin-community/marin-logbooks/tree/9d708775754dc8b8ae14704bf5a938eeb3945cc7).

## v5e batch 8

The focused batch-8 run used the same BT128 grid as batch 4 and wrote all
40 rows. BLR's batch-8 FP32 seed 0 missed the decay-gradient gate at the
same element as on v5p and v6e. Seed 1 passed. Both BF16 seeds passed.

| Input dtype | Original port (ms) | Marin candidate (ms) | Atomic BLR (ms) | Marin / BLR |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 120.192 | 38.206 | — | — |
| BF16 | 118.699 | 37.620 | 15.055 | 2.50× |

The v5e batch-8 confirmation uses
[source `ef337d46b8`](https://github.com/marin-community/marin-logbooks/tree/ef337d46b8e5908c4b6df0636c6a688afb2932d9).
[v5e batch-8 seed 0](atomic-blr-20261130-v5e-confirm-v5e-batch8-seed0.jsonl) and
[v5e batch-8 seed 1](atomic-blr-20261130-v5e-confirm-v5e-batch8-seed1.jsonl).

The [summary CSV](atomic-blr-20261130-summary.csv) selects the fastest
configuration that passed both seeds for each timing mode. Blank
latencies indicate that no two-seed passing timing was available.
The v6e batch-8 BF16 exploratory ratio uses seed 0 only and is reported
above. The v5e confirmations cover the BT128 grid. The full v5e sweep
was still waiting for capacity.
