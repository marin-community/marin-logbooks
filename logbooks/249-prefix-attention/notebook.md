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
