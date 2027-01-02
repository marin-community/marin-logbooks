---
title: "Block skipping for packed prefix attention on H100"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/249"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/248"]
research_branch: "research/249-prefix-attention"
marin_base_revision: "f921489e58320d789c1f56aff4e05336f76ef9e5"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: active
---

# Block skipping for packed prefix attention on H100

## Question and decision criteria

Can a packed decoder isolate refreshed control tokens while retaining enough of a causal kernel's speed to run the [prefix versus encoder study](https://github.com/marin-community/marin-logbooks/issues/248)? An H100 implementation must match the dense rule for values and gradients, avoid quadratic **token** masks and reduce total forward plus backward latency relative to an exact dense masked implementation. Record the gap to Marin's ordinary packed causal FA4 separately. Its semantics differ.

## Mask contract

Use unpadded, packed self-attention. Each token has a document ID, a segment ID local to that document and a control bit. Each document occupies one contiguous run and each segment starts with its controls. All IDs can change between batches. A query may read only keys in its document.

| Query | Allowed keys within the document |
|---|---|
| Ordinary causal baseline B | All positions up to and including the query |
| Isolated prefix C, control | All controls in the same segment, in both directions |
| Isolated prefix C, text | Text through the current position and all controls for the same segment |

Use one softmax per query over the union of eligible keys in C. Earlier text can carry earlier conditioning indirectly. A separately normalized pair of distributions would be a distinct experiment in the parent study.

## Baseline and precedents

At [Marin f921489](https://github.com/marin-community/marin/tree/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/grug/attention), [TPU Splash](https://github.com/marin-community/marin/blob/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/grug/attention/_core.py#L615-L669) lowers dynamic segment IDs separately from the static mask. This establishes a metadata convention. It does not establish dynamic document tile skipping on TPU.

The [FA4 backend](https://github.com/marin-community/marin/blob/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/grug/attention/_fa4_cute_backend.py#L638-L765) already classifies causal tiles and compacts full and partial lists for Hopper backward and Blackwell. The [Hopper forward loop](https://github.com/marin-community/marin/blob/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/grug/attention/_fa4_cute_kernels.py#L415-L434) can skip to a lower bound. One lower bound per query cannot express the holes created by masking controls from earlier segments. The [Triton implementation](https://github.com/marin-community/marin/blob/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/grug/attention/_triton_flash.py) provides a separate forward, dQ and dK/dV layout for causal bands.

## Experiments

1. Build a dynamic classifier using summaries of control and text runs. Compare every tile to the dense predicate. Include nonaligned boundaries, repeated segment IDs across documents, control-only tiles, multiple segments per tile and ordinary packed causal attention. Check schedule transposition for dK/dV.
2. Evaluate a tiled implementation on deterministic synthetic packed batches against an independent float32 reference. Compare outputs, dQ, dK and dV with a nonconstant upstream gradient. Report maximum and mean absolute errors. Reject leakage by perturbing excluded inputs. Check fully masked **subrows** within partial tiles for finite softmax statistics.
3. On one H100, skip empty tiles without loading K/V, skip the predicate on full tiles and apply the exact predicate on mixed tiles. Use the transposed schedule for dK/dV. Start with BF16 and FP32 accumulators. Verify parity before timing. Test head dimensions 64 and 128 and grouped query attention separately. Compare the current packed causal path for B and dense masked attention for C.
4. Sweep 64 and 128 token tiles over 1K, 2K and 4K sequences. Include short and long documents, realistic control lengths, aligned prefixes and deliberately mixed boundaries. Report measured scheduling time, forward and backward time, peak memory, tile fractions and text tokens per second. Synchronize, warm up compilation, compare repeated runs, and charge scheduling once per layout when the model shares metadata across layers.
5. If short prefixes fragment most key tiles, try grouping control K/V separately from text K/V, retaining original positional embeddings and a shared online softmax. Keep the simple implementation if extra packing, scatter and backward costs erase the gain. Promote only a validated path and preserve the reference for unsupported layouts.

A high skip fraction may reflect ordinary causality or document packing. Compare the incremental savings of C over B on each identical layout. Measure whether the partial-tile fraction increases enough to erase any advantage.

## Entries

### 2027-01-02 19:32 UTC — Initial scope

Inspected the pinned source above. The first deliverable is exact metadata and a gradient check. No GPU timing yet. Keep hardware experiments bounded to a single short H100 probe before deciding whether to integrate a larger kernel change.

## Final decision

Open. No Marin contribution yet.

### 2027-01-02 19:37 UTC — Compact schedules and initial H100 probe

[Source at 5ab3e01](https://github.com/marin-community/marin-logbooks/tree/5ab3e0167fd558bec7f0a3a6370cd3a88687bc08/logbooks/249-prefix-attention) uses the endpoints of contiguous document and segment runs to classify equal-sized tiles. It reuses the FA4 sparse list packer. The production-sized intermediates have shapes proportional to token count or tile-pair count. Only the check builds a token-pair mask.

Run from the research checkout with a CPU JAX environment.

```bash
uv sync --locked --no-dev --package marin-core
uv run --no-sync python logbooks/249-prefix-attention/probe.py
```

JAX 0.11.1 on CPU passed 48 cases (eight seeds, three widths, ordinary causal and isolated controls). Each case had two packed sequences of 512 tokens. Full and partial counts and indices agreed with the independent dense rule for both traversal orders.

| Tile width | Empty | Partial | Full | Total |
|---|---:|---:|---:|---:|
| 64 | 7,361 | 633 | 198 | 8,192 |
| 128 | 1,777 | 256 | 15 | 2,048 |

These counts use two synthetic 4,096-token sequences at seed 42. The 64-token tiles leave more fully visible work and process fewer token pairs. The document lengths and control counts deliberately stress tile boundaries. These fractions do not predict H100 time or the actual training mix.

The [TPU ragged paged attention implementation](https://github.com/marin-community/marin/blob/f921489e58320d789c1f56aff4e05336f76ef9e5/lib/levanter/src/levanter/kernels/pallas/ragged_paged_attention_v3.py#L800-L814) provides a second precedent. It bounds the KV loop by the effective sequence length. Here each query block can need a disjoint set of key blocks.

Submitted one H100 job named `prefix-tiles-249-5ab3e01` using only synthetic inputs. No credentials or datasets are needed by the kernel.

```bash
uv run --no-sync iris --cluster=marin job run --no-wait --secret-behavior isolate --enable-extra-resources --gpu H100x1 --cpu 4 --memory 32GB --extra gpu --timeout 600 --max-retries 0 --tracking-category development --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/249 --description "Compare prefix attention forward and gradients with dense JAX on synthetic packed sequences" --job-name prefix-tiles-249-5ab3e01 -- python logbooks/249-prefix-attention/probe.py --gpu
```

The prototype assumes one local device, equal Q and KV head counts, contiguous runs with unique document IDs, and lengths divisible by 64. Its 64×64 Triton programs own a query tile for output and dQ, and a key tile for dK/dV. Mixed tiles apply the exact predicate, full tiles skip it and absent tiles require no K/V dot product. The schedule test alone cannot validate these programs.

### 2027-01-02 19:39 UTC — First H100 discrepancy

Job `prefix-tiles-249-5ab3e01` ended unsuccessfully after 54.62 seconds on its only attempt. The lists matched at each width. With two 512-token sequences, seed 42, two heads of dimension 64 and float32 inputs, the output differed by 9.70e-4 maximum and 4.76e-5 mean absolute error. 9,541 of 131,072 values failed the 1e-4 absolute and relative check. The assertion stopped before gradient checks.

Triton specifies IEEE precision for its dot products. The first dense JAX implementation left the precision at its GPU default. Compare the default and highest JAX settings on identical inputs before attributing the error to the mask. Keep both tolerances fixed. Time only validated input modes.

### 2027-01-02 19:41 UTC — Precision controls and latency protocol

[Source at 83c7c32](https://github.com/marin-community/marin-logbooks/blob/83c7c32f229157ed1bdd25feb4195a66212be94d/logbooks/249-prefix-attention/precision.py) retains the kernel and input generator from the first probe. It compares both dense JAX settings with the same upstream gradient. The oracle now explicitly requests the highest dot precision during the dense forward computation. The original absolute and relative thresholds remain 1e-4 for float32 and 0.04 for BF16.

```bash
uv run --no-sync iris --cluster=marin job run --no-wait --secret-behavior isolate --enable-extra-resources --gpu H100x1 --cpu 4 --memory 32GB --extra gpu --timeout 300 --max-retries 0 --tracking-category development --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/249 --description "Measure default versus highest JAX dot precision and compare validated synthetic prefix attention latency" --job-name prefix-precision-249-83c7c32 -- python logbooks/249-prefix-attention/precision.py
```

The timing stage runs only after all parity checks pass. It synchronizes each call, discards four warm-ups, and reports the median of 15 forward-plus-backward samples per length with two sequences, eight heads and head dimension 128. Both implementations receive BF16 tensors and recompute their own mask metadata every call. The dense comparison materializes the full score matrix, uses FP32 softmax probabilities in the value product and returns FP32 output. The Triton path casts probabilities to the value dtype for the product and returns BF16. This comparison includes several effects beyond tile skipping. A fused dense baseline with the same math and precision is still needed to measure the incremental benefit.

### 2027-01-02 19:43 UTC — Precision experiment terminated before comparisons

Job `prefix-precision-249-83c7c32` initialized an NVIDIA H100 80GB HBM3 with JAX 0.11.1. Iris recorded one failed task after 36.7 seconds. The backend reported `ContainerStatusUnknown` and exit 137 at 19:41:30 UTC. Task events gave no specific cause and logs stopped after device initialization. No error measurements or latency samples were emitted. Neither job was retried.

**Decision.** Keep the dense reference for model experiments. The tile lists passed the sampled checks, but the float32 discrepancy is unresolved. Before any adoption, obtain a complete precision comparison, verify gradients and BF16, and measure both a fused dense control and the actual packed training layout. The current prototype makes no speedup claim.
