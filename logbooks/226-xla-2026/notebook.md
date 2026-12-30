---
title: "The state of XLA at the end of 2026"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/226"
related_issues: ["https://github.com/marin-community/marin/issues/14023"]
research_branch: "codex/226-xla-2026"
marin_base_revision: "00b419674e0bab891873c2ade2307381966bd830"
archive_template_revision: "83221f40a789184a2e6d8dbe7b01103909cfa3d0"
status: complete
---

# The state of XLA at the end of 2026

**Marin should keep investing in Levanter, JAX and XLA, and measure the cost of our compiler pin.** The pin fixes the exact compiler version used for a training run. The first comparison should be a real mixture-of-experts (MoE) training step using our optimized kernels, the production compiler and a recent upstream build. An impressive improvement against a dense fallback can disappear against a good existing kernel.

The public XLA project is growing. Contributions outside Google’s email domain more than doubled after excluding two automation accounts, and AMD closed much of the gap with NVIDIA in core GPU directories. Google still accounts for most public GPU compiler changes and controls the production TPU backend. That combination gives Marin good reasons both to engage upstream and to validate each accelerator independently.

This review covers **22,339 XLA commits**, corresponding JAX development, and approval records for **2,553 GitHub pull requests** from the 2025–26 landing cohorts. It also checks engineering reports, release notes, proposals and published targets against implementation history. The cutoff is December 30, 2026. All 2026 figures are year to date. The [calculation guide](https://github.com/marin-community/marin-logbooks/blob/3f3d69a51732d72c4e1ae9cc4b8a358534aca95e/logbooks/226-xla-2026/reproduce.md) gives the exact source revisions, filters, GitHub queries and aggregation rules.

## Question and decision criteria

How much should Marin invest in XLA for Levanter, and how should we decide when to upgrade the compiler for a major training run?

Marin pins a compiler stack for reproducibility. A pin also delays new optimizations. The [NUMA investigation](https://github.com/marin-community/marin/issues/14023) and its [review of changes since the pin](https://github.com/marin-community/marin/issues/14023#issuecomment-8210612942) raised the broader question of how to weigh that tradeoff across accelerators.

This logbook covers the public XLA and JAX histories from January 2025 through December 30, 2026. It compares Google, NVIDIA, AMD, Intel and Amazon contributions, examines how TPU, GPU and Trainium compilation differ, and checks public delivery targets and reviewer continuity. The aim is to identify which changes merit measurement on Marin workloads and what evidence would justify changing the production pin. Public development activity alone cannot establish training performance or reveal the size of Google's internal TPU effort.

## Baseline

The baseline is a validated JAX and XLA stack held fixed during a run. The alternatives are to track a newer release between runs, test selected upstream changes, or adopt a vendor-specific path. A change to production needs a repeatable benefit on Levanter, numerical agreement, and successful recovery at the intended scale. Public code activity can help prioritize those tests.

### December 30, 2026, 14:15 UTC — Public source snapshot

The survey uses the public [XLA](https://github.com/openxla/xla/tree/7f1d7af53c603921137cf562329e298508413463) and [JAX](https://github.com/jax-ml/jax/tree/77f05ac92fc2836a6f875b730b9e38cfe9097ca4) histories, GitHub approvals, vendor reports and public plans. The [reproduction guide](reproduce.md) consolidates the original exploratory commands for a repeatable check. The XLA tip is dated 14:15:04 UTC. This is a partial final day. GitHub metadata was queried separately on December 30 and can change over time.

## 1. Who is developing XLA?

Google still does most of the work. The mix of external contributions changed considerably in 2026.

| Author email domain | 2025 commits | 2026 commits | Change | Two-year share |
|---|---:|---:|---:|---:|
| Google | 9,456 | 10,337 | +9% | 88.6% |
| NVIDIA | 407 | 384 | −6% | 3.5% |
| AMD | 140 | 458 | +227% | 2.7% |
| Intel | 59 | 214 | +263% | 1.2% |
| OpenXLA | 0 | 242 | — | 1.1% |
| Amazon | 11 | 23 | +109% | 0.2% |
| Other and unattributed | 180 | 428 | +138% | 2.7% |
| **Total** | **10,253** | **12,086** | **+18%** | **100%** |

The [XLA Git history](https://github.com/openxla/xla/commits/7f1d7af53c603921137cf562329e298508413463/) records author addresses. Those addresses are an imperfect proxy for organization. Commit counts measure public activity. They cannot tell us how many engineers a company employs, what it spends, or the value of a patch.

**How much does automation matter?** Google’s shared automation account authored 5,079 commits, spanning routine dependency updates and substantive compiler changes. Excluding it and 119 Dependabot commits reduces Google’s share from 19,793 of 22,339 (88.6%) to 14,714 of 17,141 (85.8%). In that filtered sample, contributions outside `google.com` grew from 757 of 7,610 in 2025 to 1,670 of 9,531 in 2026. Their share rose from 9.9% to 17.5%. Even excluding all 242 OpenXLA-domain changes, the second count would be 1,428.

**Did AMD overtake NVIDIA?** Yes by total 2026 commits. The ranking reverses if we count only changes touching likely implementation files under `xla/` and exclude test and benchmark paths. NVIDIA had 343 such changes and AMD had 259. This file filter is a rough check on sensitivity to build, CI and testing work. Those contributions also matter for a usable backend.

**Why does Amazon look so small?** All 242 commits from `openxla.org` used Eugene Zhulenev’s author name. His [public profile](https://github.com/ezhulenev/ezhulenev) describes ongoing XLA work alongside Amazon Frontier Model Research’s Ergo training infrastructure. Assigning all 242 to Amazon would raise its 2026 count from 23 to 265. That is a sensitivity check. The public record does not establish who sponsored each change.

GitHub’s merged-PR count misses an important part of this story. [XLA’s Copybara workflow](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/docs/copybara.md) takes external patches through Google’s internal review and testing process. The internal repository is authoritative, and changes are exported back to GitHub. The analysis counts landed Git commits and links imported PRs to those commits.

## 2. How does GPU development compare with TPU development?

| Public XLA directories touched | 2025 | 2026 | Change |
|---|---:|---:|---:|
| GPU-specific | 3,488 | 4,531 | +30% |
| Shared High Level Optimizer (HLO) and SPMD partitioning | 1,685 | 2,153 | +28% |
| TPU-specific and Megascale | 41 | 177 | +332% |
| Dedicated Trainium or Neuron | 0 | 0 | — |

A commit counts once per matching group and may appear in several groups. The large absolute gap between GPUs and TPUs reflects which layers Google publishes and where it publishes them. A zero means the directory filter found nothing. Vendor code can live elsewhere.

HLO is the compiler’s representation of the computation. Single-program, multiple-data (SPMD) partitioning splits that computation across devices.

The [JAX history](https://github.com/jax-ml/jax/commits/77f05ac92fc2836a6f875b730b9e38cfe9097ca4/) shows why this matters. Pallas lets developers write custom kernels in JAX. Activity in its TPU Mosaic compiler directory grew by 64% and exceeded activity in its GPU counterpart in 2026.

| JAX Pallas directory | 2025 | 2026 |
|---|---:|---:|
| [Mosaic TPU](https://github.com/jax-ml/jax/tree/77f05ac92fc2836a6f875b730b9e38cfe9097ca4/jax/_src/pallas/mosaic) | 380 | 625 |
| [Mosaic GPU](https://github.com/jax-ml/jax/tree/77f05ac92fc2836a6f875b730b9e38cfe9097ca4/jax/_src/pallas/mosaic_gpu) | 420 | 492 |

Neither repository reveals development volume inside Google’s TPU compiler. The maturity assessments below are judgments about engineering readiness. The review found no controlled, contemporary large-model benchmark covering all four platforms under equivalent conditions.

| Dimension | Google TPU | NVIDIA GPU | AMD GPU | AWS Trainium |
|---|---|---|---|---|
| Shared XLA infrastructure | Extensive | Extensive | Extensive | Partial |
| Hardware-specific compiler | Proprietary core | XLA backend largely public | XLA backend largely public | Proprietary core |
| Ability to modify backend externally | Limited | High | High | Limited |
| JAX integration | First-class | First-class | Rapidly maturing | Vendor plugin |
| Large-scale training maturity | Excellent | High | Improving quickly | Workload-dependent |
| Visibility into backend development | Low | High | High | Low |

### NVIDIA and Google’s GPU investment

**Google-domain authors made 6,553 of 8,019 changes touching the broad GPU directories (81.7%).** Google itself has a substantial stake in GPU compiler development. The period included Blackwell and Vera Rubin support, Triton kernel generation and autotuning, CUDA graphs and command buffers, overlap of computation and communication, symmetric memory, device-initiated collectives, MoE execution, and NVIDIA TensorIR and CUDA Tile integration.

In [XLA PR 54026](https://github.com/openxla/xla/pull/54026), landed November 27, NVIDIA reported a **2.4× step speedup** and **about 29% less peak memory** (baseline divided by new peak was 1.4×) on a DeepSeek-V3 workload on B200 using cuDNN 9.25 ragged matrix multiplication. Experts receive different numbers of tokens. A ragged implementation can avoid doing work on padding.

The comparison used XLA’s dense fallback. For Marin the relevant baseline is the optimized expert kernel we already use. We should inspect which implementation XLA actually selects before attributing a change in step time to the compiler.

### AMD’s upstream progress

Within the GPU compiler, runtime and execution directories, AMD went from **66 to 272 commits**, approaching NVIDIA’s **289** in 2026. This count includes tests and build files in those directories. The 259 figure in section 1 counts changes to selected implementation files across the entire XLA tree. [AMD’s June report](https://rocm.blogs.amd.com/software-tools-optimization/openxla-jax-rocm/README.html) describes moving development upstream, Triton and FP8 support, hipBLASLt grouped matrix multiplication, reproducible ROCm builds, and continuous integration on physical Instinct GPUs.

[AMD’s October Group-GEMM report, Table 9](https://rocm.blogs.amd.com/software-tools-optimization/openxla-group-gemm/README.html) provides a useful counterexample to assuming that a faster kernel will win end to end. For MaxText DeepSeek2-16B on MI350 hardware, the median over steps 5–10 was 2.581 s for the default padded-dot baseline and 1.433 s for Triton ragged multiplication. Dense dropless execution took 1.414 s. The faster 1.303 s dense configuration allowed token dropping, which changes the work. Compare routing semantics before choosing a winner.

December brought [RCCL symmetric memory](https://github.com/openxla/xla/pull/53477) and [MORI ragged all-to-all and all-gather](https://github.com/openxla/xla/pull/52878). The [upstream ROCm workflow inspected](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/.github/workflows/rocm_ci.yml#L181-L252) primarily exercises single-GPU configurations. That leaves uncertainty about multi-host expert parallelism even if additional testing happens elsewhere. **AMD merits a distributed Levanter trial** before a large training commitment.

### Trainium’s separate compiler path

```text
                         JAX
                          │
                  StableHLO / HLO
             ┌────────────┼────────────┐
          XLA:GPU      XLA:TPU    Neuron PJRT
             │            │            │
        CUDA / ROCm     libtpu     neuronx-cc
             │            │            │
        NVIDIA / AMD     TPU        Trainium
```

This diagram simplifies the compilation and runtime layers. PJRT is the interface through which JAX communicates with accelerator plugins. [AWS Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/compiler/about-neuronx-cc.html) accepts XLA HLO graphs and compiles them into Neuron executables. [Shardy support](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/components/jax.html) arrived in May 2026. The [December 17 Neuron SDK 2.34.1 release](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.34.1/release-notes/2.34.1.html) added JAX support on Arm-hosted Trainium3 Gen2, including expert parallelism across up to 18 instances in a rack.

Amazon researchers can contribute to XLA’s GPU implementation while AWS maintains a separate Trainium compiler. XLA GPU code generation, scheduling and collective optimizations generally do not transfer directly to Trainium. Levanter may share its model code, but Trainium needs its own compiler evaluation.

## 3. Is the TPU compiler becoming fully open source?

**TPU programmers can see and change more of the stack. The production backend still depends on proprietary software.** There was no public commitment to release the complete compiler in the material reviewed through December 30.

| Layer | What an external team can inspect or change |
|---|---|
| JAX frontend | Open source |
| StableHLO, the portable operation format | Open source |
| Shardy, the distributed partitioner | Open source |
| Shared XLA optimization passes | Open source |
| Pallas kernel language | Open source |
| Mosaic TPU dialect and parts of its lowering | Public source for these components |
| PJRT interface and TPU plugin registration | Open source |
| Production TPU-specific optimization pipeline | Largely proprietary |
| Final TPU machine-code generation | Proprietary |
| Complete TPU runtime and hardware drivers | Proprietary components required |

In [April 2025](https://github.com/openxla/xla/issues/25613#issuecomment-2826711347), Adrian Kuegel explained that most TPU-dependent optimizations were unavailable in the open-source distribution. A [February 2026 discussion](https://github.com/openxla/xla/issues/37277#issuecomment-3871308361) confirmed the limits on directly linking the TPU backend from external XLA tools. The [December build configuration](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/xla/pjrt/plugin/xla_tpu/BUILD#L43-L64) still selects dynamic registration in public builds. Google distributes [libtpu](https://pypi.org/project/libtpu/0.0.55/) as compiled wheels under Google Cloud terms.

### What changed for researchers?

| Date | Public development | Practical effect |
|---|---|---|
| March 2025 | [TPU ragged paged attention](https://github.com/jax-ml/jax/commit/4b49c0352355c4d71c701aba74e52c678d6627fd) | Researchers can study and modify a concrete inference kernel. |
| August 2026 | [Mosaic TPU dialect copied into XLA](https://github.com/openxla/xla/commit/1bd1b32fb26983ca0c0b6d2d955cf7d64359c59b) | Consolidates code that was already public in JAX. Counting it as newly disclosed backend source would overstate progress. |
| October 2026 | [Google and Meta open-sourced TorchTPU](https://cloud.google.com/blog/topics/ai-infrastructure/torchtpu-is-now-open-source-run-native-pytorch-on-tpus) | Opens a native PyTorch integration path on TPU. |
| November 2026 | [Standalone TPU grouped matrix multiplication](https://github.com/openxla/xla/commit/ededb0d983b027592053428444f1df55d86d96e2) | Includes a reference implementation and numerical parity tests for an important MoE operation. |
| December 2026 | [Mixed TensorCore and SparseCore kernels in JAX](https://github.com/jax-ml/jax/commit/352a1ada0981329a72a7b37d9b1fbf320013e50c) | Gives kernel authors access to both TPU execution resources in a program. |

Two proposals to track at the cutoff were [fused expert-parallel MoE kernels](https://github.com/openxla/xla/pull/55825) and [overlapping SparseCore and TensorCore work](https://github.com/openxla/xla/pull/55832). These were pending proposals in this snapshot.

For Marin, the practical test of openness is whether we can diagnose a slow step and implement a fix ourselves. We can increasingly do that at the sharding and kernel layers. A failure deep in TPU code generation can still require Google’s help. Plan for `libtpu` to remain proprietary throughout the next major training cycle.

## 4. What shipped over the past two years?

The compiler has become more modular and gives framework and kernel authors finer control over distributed execution. This timeline includes adjacent JAX and serving work because it affects when a Marin developer can use an upstream change. A commit on the main branch may precede a release containing it.

| When | Milestone | Why it matters |
|---|---|---|
| Early 2025 | [HLO componentization](https://groups.google.com/a/openxla.org/g/openxla-discuss/c/L3kcf8b7F5c) | Separated compiler components and clarified dependencies for consumers. |
| July 2025 | [Shardy became the JAX default](https://github.com/jax-ml/jax/commit/df8e17a54910148f14901e87a49b44becd38fe04) | Makes it easier to express and follow how a program is split across devices. |
| August–September 2025 | [Blackwell latency modeling](https://github.com/openxla/xla/commit/6e1d9c0cbf50804011f69ed8b1ee0eb16d9b596a) and [CUDA 13 support](https://github.com/openxla/xla/commit/475320424a66cf7e46bcada0236c8727a51d2ca7) | Improved scheduling information and toolchain support on newer NVIDIA hardware. |
| September 2025 | [CPU runtime transition](https://github.com/openxla/xla/commit/cb808a8f90c5bafc0fce3652bc4f741b0da7b202) | Consolidated CPU execution around the thunk runtime, which executes a sequence of compiled operations. |
| October–November 2025 | [XTile introduced](https://github.com/openxla/xla/commit/7a608970cefab39af6b60a752a7139dd7b4e316e) and [GPU fusion autotuning enabled](https://github.com/openxla/xla/commit/77dee2299674f7540e714d3718626e1252c8d7f0) | Added a shared way to express tiled work and expanded automatic kernel selection. |
| January 2026 | [Symmetric memory and device communication for NCCL](https://github.com/openxla/xla/pull/35689) | Lets GPU collectives communicate with less host involvement. |
| June 2026 | [AMD’s upstream integration and CI report](https://rocm.blogs.amd.com/software-tools-optimization/openxla-jax-rocm/README.html) | Documents upstream work and testing on real AMD hardware. |
| September 2026 | [HLO Sharding V3 enabled](https://github.com/openxla/xla/commit/ad6862831ed86d4a580101f3ed9e40e8182d0001) | Aligns XLA’s internal representation with named device meshes. |
| October 2026 | [GPU ahead-of-time executable compatibility contract](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/docs/gpu_aot_compatibility.md) | Specifies six months of backward and two weeks of forward compatibility for XLA GPU executable serialization. |
| November 2026 | [XLA Serving Engine released](https://opensource.googleblog.com/2026/11/supercharging-xla-inference-xla-serving-engine.html?m=0) | Extends the ecosystem into C++ inference serving. |
| December 2026 | [Multi-phase GPU fusion enabled by default](https://github.com/openxla/xla/commit/504da98d630e3068b4b979e982310d1459c7bf60) | Allows dependent operations to run as successive phases of one kernel. |
| December 2026 | [Direct JAX executor interface](https://github.com/jax-ml/jax/blob/jax-v0.12.2/jax/executor/__init__.py) | Gives developers lower-level control over GPU execution programs. |

For Levanter this opens up interventions between changing the model and maintaining a compiler fork. We can choose how work is partitioned, provide selected kernels, inspect backend choices and increasingly control how compiled programs execute.

## 5. Which developments should Marin watch next?

The six areas below are at different stages. A working implementation behind a flag, a proposed interface and a public roadmap have different implications for the next run.

### Configurable compiler pipelines

This is the most promising longer-term opportunity for Marin. The [August 2026 RFC](https://github.com/openxla/xla/discussions/46968) proposes ways to inspect and transform intermediate representations, register custom passes, insert or remove passes and define alternate sequences. Part of the [GPU pipeline](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/xla/backends/gpu/hlo/gpu_pipeline.cc#L229-L257) is already expressed declaratively. The full proposed interface remains unfinished.

That would make it cheaper to ask whether a particular pass changes memory scheduling, MoE fusion, collective placement or rematerialization, where activations are recomputed to save memory. Today some of those investigations require maintaining changes to a compiler fork.

### NVIDIA TensorIR and CUDA Tile

XLA added [NVIDIA’s TensorIR fusion emitter and autotuner](https://github.com/openxla/xla/commit/4fd4161956e23d4b08abdf5d304a5fa62b331f2f) in October and [Vera Rubin support](https://github.com/openxla/xla/commit/d0db49344a3c865c653eb0916fcfafe4ffe68295) in November. This adds another way to generate and tune fused kernels for particular shapes and hardware. The implementation requires suitable hardware and a CUDA 13.3+ toolchain. The [December default](https://github.com/openxla/xla/blob/7f1d7af53c603921137cf562329e298508413463/xla/debug_options_flags.cc#L618-L630) still disables it. Treat this as a 2027 experiment with no committed default-on date.

### More predictable MoE compilation

On December 28, AMD’s [ragged-dot backend selector](https://github.com/openxla/xla/pull/54719) landed. XLA can select a backend once and record it in the instruction’s GPU configuration. Depending on hardware, shape and flags, the choices include cuDNN, hipBLASLt grouped multiplication, Triton and expansion into ordinary dot operations. A compiled HLO dump can now tell us when an efficient-looking expert operation is expanding into expensive dense work. That makes this a particularly useful near-term diagnostic.

### Distributed execution across unequal device groups

[Shardy](https://openxla.org/shardy/overview) and its [multiple-program, multiple-data design](https://github.com/openxla/shardy/blob/main/docs/mpmd/overview.md) describe partitioning work across meshes with different device counts and layouts. That matters for unequal pipeline stages, dense and expert layers with different parallelism needs, specialized device groups, and multimodal models. It also bears on [Marin’s learner and inference geometry work](https://github.com/marin-community/marin-logbooks/issues/174). Partitioning one compiled program leaves scheduling, communication and weight exchange between independent RL processes as separate problems.

### More capable TPU programming

The [TorchTPU roadmap](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md) includes v8 devices, streams, graph capture, faster eager startup and dynamic operations without recompilation. Its [bounded dynamic shape design](https://github.com/google-pytorch/torch_tpu/blob/main/docs/dynamic_shapes.md) is worth studying for variable-length RL rollouts and inference. Track the memory cost of the shape bounds, the number of distinct compiled programs and the frequency of recompilation. These are ideas to test in JAX. A TorchTPU milestone alone says little about availability in Levanter.

### Separating compilation from execution

The GPU ahead-of-time contract, versioned PJRT interfaces and [XLA Serving Engine](https://github.com/openxla/xla-serving) suggest a useful experiment. Can we compile and validate executables before reserving hundreds of accelerators, then reuse them after a restart? Measure both cold startup and recovery. The compatibility contract covers serialized XLA GPU executables. JAX’s own [serialization format can change independently](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L249-L258). The whole loading path needs testing on the intended hardware.

## 6. Are they meeting their targets?

**The record is mixed.** The [four GitHub milestones](https://github.com/openxla/xla/milestones?state=all) visible at the cutoff had no due dates. Proposals, migration guides and release notes provide better evidence. The sample below spans XLA itself and the JAX and TorchTPU teams. It is too small and selective for a project-wide on-time delivery rate.

| Initiative | Public target | What happened | Assessment |
|---|---|---|---|
| [HLO componentization cleanup](https://groups.google.com/a/openxla.org/g/openxla-discuss/c/L3kcf8b7F5c) | Start removing aliases in December 2024, then February 2025 | Removal announced April 11, 2025 | Slipped twice |
| Shardy as JAX default | July 2025 release | [Enabled in July](https://github.com/jax-ml/jax/commit/df8e17a54910148f14901e87a49b44becd38fe04) | Delivered |
| [Shardy as JAX’s only partitioner](https://github.com/jax-ml/jax/blob/0a084300f4a94a39e900054ef2bc5cb22012e12c/docs/shardy_jax_migration.md) | March 2026 | [JAX 0.12.1 removed the legacy option in November](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L243-L248) | About eight months late |
| [CUDA 12 retirement in JAX](https://github.com/jax-ml/jax/discussions/31964) | Tentatively March–April 2026 | [December 21 change on main](https://github.com/jax-ml/jax/commit/3a389e0eb566815ee82777c4595b9d3f68052dd1) limited CUDA 12 wheels to pre-Ampere GPUs. It had yet to ship in a release at the cutoff. | Partial retirement, remaining support extends into the 2027 planning window |
| [TorchTPU source release](https://developers.googleblog.com/torchtpu-running-pytorch-natively-on-tpus-at-google-scale/) | During 2026 | [Released in October](https://cloud.google.com/blog/topics/ai-infrastructure/torchtpu-is-now-open-source-run-native-pytorch-on-tpus) | Delivered |
| GPU executable forward compatibility | Two weeks | [Dual writing began November 25](https://github.com/openxla/xla/commit/b6ecb6ba7b9a7c9ee2c9b7bc07e3bb70b820b436) and [ended December 11](https://github.com/openxla/xla/commit/e07a8f7ecfcb348ea4022a5f476b577708dab4f5), 16 days later | Met in this example |

HLO Sharding V3 illustrates the risk in planning around the first appearance of a feature. After [February flag work](https://github.com/openxla/xla/commit/bf5b7e1271a7ba27dc71776af83a6596fe3b73d5), XLA [enabled it June 8](https://github.com/openxla/xla/commit/014a97d0f14498b7bc1bf5877fb3675f43662b8f), [reverted it June 13](https://github.com/openxla/xla/commit/0e07f95f1e0a0bda4fff52de21ecb9e6d32cbe74) and [enabled it again September 10](https://github.com/openxla/xla/commit/ad6862831ed86d4a580101f3ed9e40e8182d0001). Rollbacks are a healthy safety mechanism. Marin should leave a validation window between a new default landing and a major run depending on it.

### How long should Marin budget for an upstream change?

The [July co-maintainer program](https://github.com/openxla/xla/commit/4e65240b0b60bc0f950935ea64f66d38fd38c904) gives a measurable target. The [August guidance](https://github.com/openxla/xla/blob/6e7b503b01f1b8195e741774e716fdb9576cd2fc/docs/contributing.md#L291-L318) sets goals for the interval from a designated partner’s approval to merge.

| Time after first eligible approval | Public target | Observed in 129 landed PRs |
|---|---:|---:|
| Median | 3 business days | 3 weekdays |
| 80th percentile | 5 business days | 8 weekdays |
| 90th percentile | — | 11 weekdays |
| Share within five days | 80% | 92/129 (71.3%) |

The observed median matched the target. The 80th percentile ran three weekdays longer. After the [co-maintainer list expanded from six to nine](https://github.com/openxla/xla/commit/560abd81952d5f0d9b1b9ac05f4a0dc70d62a389), the 80th percentile fell from nine to six weekdays (68 earlier and 61 later PRs). The later group had less time to land. The difference does not establish that the expansion caused the improvement.

**How the estimate was made.** The [calculation](https://github.com/marin-community/marin-logbooks/blob/3f3d69a51732d72c4e1ae9cc4b8a358534aca95e/logbooks/226-xla-2026/reproduce.md) matched the first eligible, non-self approval from August 13 through December 15 to the earliest public Copybara landing by December 30. It applied the expanded roster from November 3. It counted UTC weekdays after approval through landing and used nearest-rank percentiles. Using the last eligible approval, or excluding selected US holidays, left the median and 80th percentile at three and eight days.

This approximates the public turnaround time. It includes revisions and export delays, and excludes 13 approved PRs from a separate search that lacked a matching public landing. Those cases could include open, declined or unmatched changes. The sample heavily favors NVIDIA and AMD (120 of 129). We cannot measure Google’s internal clock or infer a service guarantee for Marin. Budget time for the initial review as well as the long tail after approval.

## 7. Is leadership stable?

**The public record suggests continuity among engineers and greater reliance on a small group of reviewers.** It gives limited visibility into Google’s management structure or internal turnover.

The [OpenXLA maintainer roster](https://github.com/openxla/community/blob/d86ac5611a1b4f12a4a50c976107adeb83c436d8/governance/Maintainers.md) names Andy Davis, David Dunleavy, Cyril Bortolato, Eugene Zhulenev, George Karpenkov and Kevin Gleason. Its last update was in August 2024. It is a weak source for who made day-to-day decisions in 2026. Two activity measures help fill that gap.

**Authors.** Of the 20 most prolific named XLA authors in 2025 after filtering the two automation accounts, 19 contributed in 2026, 18 made at least ten commits, 17 were still active in the fourth quarter, and nine remained in the top 20. People can change employers, roles or names while remaining active. A change in rank alone is poor evidence of a departure.

**Reviewers.** Of 2,557 distinct PRs linked by Copybara, the GitHub query retrieved 2,553. After excluding PRs whose first landing used one of the automation accounts, 748 remained for 2025 and 1,685 for 2026. The [review calculation](https://github.com/marin-community/marin-logbooks/blob/3f3d69a51732d72c4e1ae9cc4b8a358534aca95e/logbooks/226-xla-2026/reproduce.md) counts each reviewer once per PR for an approval recorded by the first landing, grouped by landing year. Several reviewers can approve one PR.

| Selected public reviewers | 2025 PRs approved | 2026 PRs approved |
|---|---:|---:|
| [Adrian Kuegel](https://github.com/akuegel) | 127 | 404 |
| [Dimitar Asenov](https://github.com/dimitar-asenov) | 53 | 303 |
| [Henning Becker](https://github.com/beckerhe) | 136 | 164 |
| [Allan Renucci](https://github.com/allanrenucci) | 44 | 123 |
| [Penporn Koanantakool](https://github.com/penpornk) | 57 | 104 |
| [Eugene Zhulenev](https://github.com/ezhulenev) | 78 | 67 |

Six of the ten most frequent approvers in 2025 were still in the top ten in 2026. At least one of the first three people in the table approved **305 of 748 PRs (40.8%)** in 2025 and **831 of 1,685 (49.3%)** in 2026. That comparison holds the people fixed. Selecting each year’s own top three replaces Asenov with Zhulenev in 2025 and puts coverage at **327/748 (43.7%)** in 2025 versus **831/1,685 (49.3%)** in 2026. Both comparisons count overlapping approvals once. A few reviewers cover a large share of external imports. Their availability matters to Marin even if engineering staffing is stable.

Zhulenev is a useful example of expertise moving across organizational boundaries. The most prolific named author in 2025 contributed 635 commits that year and 278 in 2026. His work spans GPU execution, CUDA graphs, collectives, symmetric memory, allocation, scheduling and distributed training. His [move from Google to Amazon Frontier Model Research](https://github.com/ezhulenev/ezhulenev) illustrates why continuity in the project and continuity at one employer are different questions. The expanding external co-maintainer program also distributes some review responsibility beyond Google.

## 8. What should Marin do?

**Keep Levanter on JAX and XLA. Invest more engineering time in measuring and influencing the compiler.** Google’s GPU work and growing external participation support that investment. The closed TPU backend and distinct Neuron compiler mean that the cost of diagnosing and fixing problems still depends on our choice of hardware.

These priorities are engineering judgments. Costs and performance benefits have yet to be measured on Marin.

| Priority | Action | Expected value | Effort |
|---|---|---|---|
| 1 | Continuously compare production with upstream on representative Levanter workloads | Very high | Medium |
| 2 | Compare the latest MoE implementations with Marin’s optimized expert kernels | Very high | Low to medium |
| 3 | Prototype configurable HLO passes as interfaces become available and test `jax.executor` | High | Medium |
| 4 | Evaluate AMD on distributed MoE correctness, performance and recovery | High | Medium to high |
| 5 | Build working relationships with upstream maintainers, contribute reproducers and patches, and explore co-maintainership | High | Medium |

### Keep three compiler configurations

| Configuration | What runs on it | Decision it supports |
|---|---|---|
| Production | Validated JAX, jaxlib/XLA, accelerator runtime, drivers and flags, frozen for the run | What behavior and recovery can we rely on today? |
| Candidate | Latest plausible release with the minimum required patches | Can we safely upgrade for the next run? |
| Upstream | Periodic builds from current source, each recorded by exact revision | Which improvements or regressions are coming, and which commit introduced them? |

### Start with a matched MoE training step

1. **Record the production baseline.** Fix hardware, device mesh, model and optimizer state, batch, precision, context length, routing behavior and token-dropping policy. Include balanced and skewed expert loads. Save the selected kernels, compiled HLO and a short trace.
2. **Separate the kernel change from the compiler change.** Keep the existing kernel while changing stacks. Hold JAX, the runtime and drivers fixed wherever compatible. Then, on every stack that supports it, try compiler-selected ragged multiplication. Check the selected backend in the HLO dump. Mark unsupported combinations explicitly. If multiple dependencies change, report a stack-level result. Attribute a gain to XLA only after isolating the responsible revision.
3. **Check the work and the result.** Compare expert assignments and token counts, forward outputs, gradients, loss and a short training trajectory. Set tolerances using repeated baseline runs. A faster configuration that silently drops work fails this comparison.
4. **Measure the whole step.** Report cold compile time, peak host RAM during compilation, steady-state tokens per second, accelerator utilization, peak high-bandwidth memory, collective overlap and time in routing, grouped matrix multiplication and expert communication. Repeat with long contexts. For host offload, capture memory placement, transfer bandwidth and CPU affinity as in the [NUMA investigation](https://github.com/marin-community/marin/issues/14023) and its [upstream pin review](https://github.com/marin-community/marin/issues/14023#issuecomment-8210612942).
5. **Test recovery before promotion.** Repeat runs, measure variation, restore from a checkpoint and time executable reuse. Validate promising configurations across hosts. Bisect material changes to identify the responsible commit. Promote a candidate when the end-to-end benefit survives repeated trials and correctness, memory and recovery checks pass.

A compiler [superfan](https://github.com/marin-community/marin-logbooks/issues/176) could monitor these comparisons. Give it the exact revisions, flags, HLO differences and traces. Ask it to connect a measured regression or improvement to a short list of changes, propose a reproducer, and prepare an upstream report or adoption recommendation for human review. Measure its value in confirmed findings and engineering time saved.

### Decision and remaining uncertainty

A portable modeling layer remains valuable across vendors. On GPUs we can inspect and change much of the hardware-specific compiler. On TPUs, changes below the public kernel layers may require vendor support. Trainium requires a separate compiler investment. Price those differences into hardware selection and into [automation of Marin’s model factory](https://github.com/marin-community/marin-logbooks/issues/186).

The immediate open question is how much of the upstream improvement survives against Marin’s optimized baseline, including at multi-host scale. This review supports running that comparison. It establishes no Marin speedup and makes no change to a production pin.

## Verification and reproduction

**December 30, 2026, 14:39 UTC.** The [calculation source](https://github.com/marin-community/marin-logbooks/blob/3f3d69a51732d72c4e1ae9cc4b8a358534aca95e/logbooks/226-xla-2026/reproduce.md) at [`3f3d69a517`](https://github.com/marin-community/marin-logbooks/commit/3f3d69a51732d72c4e1ae9cc4b8a358534aca95e) consolidates the exploratory analysis. The two calculation blocks in `reproduce.md` were replayed with `uv run --no-project python -` on Linux, Python 3.12.3 and Git 2.43.0 using the pinned public histories and cached GitHub data from that day. The original GraphQL queries used GitHub CLI 2.45.0. The replay required no accelerators.

The replay reproduced 10,253 and 12,086 commits, all eight annual XLA directory counts and the four JAX counts. All 2,557 Copybara PR numbers and first landing timestamps matched the initial extraction. GitHub had no retrievable record for PRs 40750, 45203, 48748 and 52604. Every retrieved record fit the review page limit. The 129-PR timing sample reproduced the counts and percentiles in section 6. The separate search for unmatched approvals is described in the guide. Public review data can change after this snapshot.

**December 30, 2026, 14:43 UTC.** The additional reviewer sensitivity check used the same filtered landing cohort and distinct approvers as section 7. To reproduce the year-specific comparison, rerun the final block of the guide with `trio` set to `{"akuegel", "beckerhe", "ezhulenev"}` for the 2025 row. The 2026 trio remains unchanged. This raises 2025 coverage from 305 to 327 and narrows the estimated increase from 8.5 to 5.6 percentage points.

**Disposition.** The public survey is complete. The proposed Levanter benchmark and promotion criteria remain recommendations. No Marin contribution PR, hardware run or compiler upgrade was part of this analysis.

## December 30, 2026, 15:03 UTC — JAX and PyTorch follow-up

### Should Marin move from JAX to PyTorch in 2027?

**Keep Levanter and JAX for the next large pretraining run. Test PyTorch first on GPUs using Marin’s existing Megatron model.** Keep using PyTorch for [Megatron reinforcement learning and vLLM inference](https://github.com/marin-community/marin/issues/13252). For new PyTorch experiments on TPUs, use TorchTPU. The older PyTorch/XLA package has been deprecated. This comparison uses public records and published benchmarks. No new accelerator jobs ran.

The strongest reason to reconsider JAX is the prospect of maintaining fewer versions of the same model across pretraining, post-training and serving. The strongest reason to stay is what Marin has already proved at scale. [Our 535B-parameter mixture-of-experts (MoE) model completed 390,251 steps and 18 trillion tokens with JAX on 11 GB200 racks](https://github.com/marin-community/marin/issues/8435#issuecomment-6670507901). A replacement has to preserve its learning behavior, fit in memory, recover after interruptions and make the next run cheaper or easier to deliver.

#### Two numbers that look the same and answer different questions

The [TorchTPU paper, case study 3 and Table VI](https://arxiv.org/pdf/2610.24161v5#page=16) reports two useful results for Qwen3-235B. Both work out to about 94%.

| Question | Measurement | What it tells us |
|---|---|---|
| How close was PyTorch to JAX? | On 64 TPU v7 chips the authors report 1,828 tokens/s for TorchTitan and 1,937 for JAX/MaxText. **1,828 ÷ 1,937 = 94.4%.** | PyTorch came within 5.6% of JAX in this smoke test. The paper gives no uncertainty interval for that comparison. |
| How well did PyTorch scale? | Increasing from 1,024 to 8,192 chips, TorchTitan went from 2,236 to 2,104 tokens/s per TensorCore. **2,104 ÷ 2,236 = 94.1%.** | PyTorch retained most of its per-core throughput as global batch grew eightfold. There is no 8,192-chip JAX comparator in this table. |

This is strong evidence that native PyTorch can scale on TPUs. The scaling series used 4K sequences, an auxiliary balancing loss, sharded data parallelism, activation offload and Pallas kernels. [Layer scanning](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/) compiled the repeated layer as a loop body to control compiler memory and time. It leaves open how the two frameworks compare at a fixed global batch with Marin’s learned routing, distributed experts and long contexts.

#### What changed from January 2025 through December 30, 2026?

| Period | JAX | PyTorch on XLA |
|---|---|---|
| 2025 | [Shardy became the default partitioner](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L1594-L1605). [JAX began moving `pmap` onto `jit` and `shard_map`](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L1450-L1462), consolidating how users express parallel programs. | The older LazyTensor implementation added [a prototype JAX bridge and kernel improvements](https://pytorch.org/blog/pytorch-xla-2-7-release-usability-vllm-boosts-jax-bridge-gpu-build/). It then [removed CUDA from its build](https://github.com/pytorch/xla/commit/ddf75a17c8b8e2d4b82b95071cc14eff98ff3c71). [2.9.0](https://pypi.org/project/torch-xla/2.9.0/) shipped in November. |
| 2026 | [Explicit sharding gained export support](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L1367-L1377), [`no_collectives` can catch unintended communication during tracing](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L649-L656), and [0.12.1 removed the legacy partitioner](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md#L243-L248). The last step can break custom rules during an upgrade. | The old project [directed users to TorchTPU](https://github.com/pytorch/xla/commit/2cc8d391c48f76fb6c32277f8e69f08042575660). [Google and Meta’s October launch](https://pytorch.org/blog/introducing-torchtpu/) brought a native TPU device, eager execution, `torch.compile`, DTensor and collective support. [December work on FSDP2](https://github.com/google-pytorch/torch_tpu/commit/cfd419e7d19b70c44032ffc514d52dfc376178f8) continued after the first releases. |

**On TPU**, both frontends reach XLA and the proprietary TPU backend. TorchTPU can [call JAX/Pallas kernels directly](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/docs/custom_kernels.md#L9-L50). [SimpleFSDP](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/docs/case_studies_fsdp.md#L19-L44) keeps collective operations visible to XLA inside the compiled graph. Standard PyTorch FSDP2 hooks can break up that graph and reduce overlap. [TorchAX](https://github.com/google/torchax/blob/a83f8ca04fb7da6b23c77de6e1b0d44a238c1fa8/README.md) is a different route through JAX.

**On GPUs**, the default [PyTorch compiler backend](https://docs.pytorch.org/docs/main/generated/torch.compiler.get_default_backend.html) is Inductor, while Levanter uses XLA. [AWS’s TorchNeuron](https://aws.amazon.com/about-aws/whats-new/2026/10/aws-announce-native-pytorch-support-trainium/) is another device backend. One PyTorch model can still require different kernels, sharding recipes and deployment work for each accelerator.

#### Are the active projects keeping up with XLA?

I counted non-merge commits at the original cutoff, dated by UTC committer time. The last column counts numeric [JAX](https://pypi.org/project/jax/#history), [PyTorch/XLA](https://pypi.org/project/torch-xla/#history) and [TorchTPU](https://pypi.org/project/torch-tpu/#history) versions by first PyPI upload, including patches. [Inputs and runnable calculation](https://github.com/marin-community/marin-logbooks/blob/2c6c69a79f355e32d3d9a30c4f50074545054bd1/logbooks/226-xla-2026/framework-reproduction.md).

| Repository | 2025 commits | 2026 commits | Oct 21–Dec 30, 2026 | PyPI versions in 2025 → 2026 |
|---|---:|---:|---:|---:|
| [JAX](https://github.com/jax-ml/jax/commits/77f05ac92fc2836a6f875b730b9e38cfe9097ca4/) | 6,244 | 6,995 | 1,362 | 13 → 15 |
| [Legacy PyTorch/XLA](https://github.com/pytorch/xla/commits/1e110020e22b2c342a083c64fbc376f333fd1fbf/) | 610 | 5 | 0 | 6 → 0 |
| [TorchTPU](https://github.com/google-pytorch/torch_tpu/commits/a178ed5d35d2e6fada086dcd065a26f75e39052e/) | — | 6,067 | 1,644 | 0 → 3 |

TorchTPU’s [history starts in February](https://github.com/google-pytorch/torch_tpu/commit/370ee5920f93c480c9c36aa71e999a144f09fa69), months before the October announcement. The common window begins the next UTC day. JAX covers multiple devices, and the PyTorch rows cover only the integrations. These counts include automation and tests. They show where development moved and say little about relative engineering productivity.

**The compiler updates are surprisingly close.** In the common window, standardized dependency-update commits referenced 74 distinct XLA revisions in JAX and 54 in TorchTPU. Of those, **53 were common to both**. All 53 appeared within 24 hours of each other, with a median gap of 38 minutes. Both [JAX](https://github.com/jax-ml/jax/blob/77f05ac92fc2836a6f875b730b9e38cfe9097ca4/MODULE.bazel#L45-L50) and [TorchTPU](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/bazel/xla_revision.bzl#L16-L25) ended on `aba76ad8`.

Those are source pins. Wheels, runtime versions, compiler flags and generated programs can differ. For example, [Marin’s TPU dependencies](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/lib/marin/pyproject.toml#L155-L160) specify JAX 0.11.1 and `libtpu` 0.0.46.*, while [TorchTPU 0.3.0](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/CHANGELOG.md#L6-L16) requires `libtpu` ≥0.0.50. On GB200 [Marin pins a patched PJRT plugin](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/lib/marin/pyproject.toml#L210-L212) for expert communication. Use separate environments and include a current JAX baseline with matched runtime versions wherever compatible. I see little reason to switch just to get XLA changes faster.

#### Can TorchTPU run the configuration Marin needs?

The answer changed while the documentation was catching up. Google’s [TorchTitan optimization guide](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/docs/torch-tpu-optimization-guide.md#L548-L555) says layer scanning rejects both expert parallelism (EP, distributing experts) and context parallelism (CP, splitting long sequences). The December code is further along.

* The [actual checks](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/graph_trainer/scan_guards.py#L21-L77) allow combinations that the guide rules out. There are [EP2 × CP2 tests on small models](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/graph_trainer/tests/test_tpu_graph_trainer_cp_distributed.py#L236-L290) and a [DeepSeek-V3 671B recipe with EP16](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/deepseek_v3/config_registry.py#L763-L819). These are concrete starting points. The recipe uses a capacity limit and logs required capacity because its regular drop counter is disabled under scan. A throughput comparison must independently account for dropped routes.
* The same checks reject scan with tensor or pipeline parallelism. They also reject EP or CP under scan when the data-parallel replica count exceeds one. The [reported CP failure](https://github.com/google-pytorch/torch_tpu/issues/7708) is specific to that combination. [Peer checkpoint recovery](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/docs/multi-tier-checkpointing.md#L12-L52) needs at least two replicas. Consequently, **this scan configuration for distributed experts cannot use that fast recovery path**. A single replica still has durable checkpoint storage. The [graph-split EP recipe](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/qwen3/config_registry.py#L1213-L1227) is an alternative to test.
* The [Qwen scan recipe](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/qwen3/config_registry.py#L1228-L1266) uses an auxiliary loss and starts without EP. [Marin’s GB200 recipe](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/experiments/grug/moe_hero_ep/README.md#L9-L34) uses top-8 of 384 experts, histogram-based balancing without that loss, ragged all-to-all, host-offloaded MuonH state and multiple racks. The 18T run used EP64 through 65K context. The 262K extension calls for EP16 × CP4. Porting just the forward pass misses most of the risk.

JAX has substantial operating evidence. [Google’s MaxText team benchmarked DeepSeek-V3 671B to 8,192 Ironwood chips](https://developers.googleblog.com/benchmarking-moe-training-on-ironwood-part-1-scaling-to-8k-chips/). In a separate production run, [Ai2 and Google](https://cloud.google.com/blog/products/ai-machine-learning/co-designing-the-next-olmo-model-on-google-cloud-tpus) matched the PyTorch and JAX learning curves, then trained 14T tokens on 3,072 TPU v4 chips with 96.3% of active time on training steps. They used TorchTPU for serving. [NVIDIA also reports JAX MoE scaling to 1,024 GB300 GPUs](https://developer.nvidia.com/blog/accelerating-dropless-moe-training-in-jax-with-nvidia-transformer-engine/). These workloads use different hardware and precision. Their utilization percentages cannot rank the frameworks.

#### The cheapest experiment that could change the decision

Start with the two implementations Marin already maintains. The [Megatron bridge](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/vendor/skyrl/skyrl-train/skyrl_train/models/grug_megatron_bridge.py#L1-L55) and [PyTorch MuonH implementation](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/vendor/skyrl/skyrl-train/skyrl_train/distributed/megatron/grug_muonh.py#L1-L36) reduce the cost of a GPU comparison. The [Megatron RL router](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/vendor/skyrl/skyrl-train/skyrl_train/models/grug_megatron.py#L351-L394) treats its selection bias as frozen. A pretraining comparison needs the [global quantile update](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/experiments/grug/moe_hero_ep/model.py#L1016-L1063) across steps.

1. **Prove the update matches on a small model.** Export identical tensors and packed batches, including masks, optimizer state and router biases. Compare loss, selected experts, combine weights, dropped routes, gradients, optimizer deltas and next-step biases over several updates and one restore. Start with recorded routes to isolate arithmetic, then let routing evolve. Establish repeat noise within each stack. [A previous reproduction](https://github.com/marin-community/marin/issues/12832#issuecomment-7406476214) recovered 0.0333 loss just by matching initialization.
2. **Measure the stacks independently.** Fund the GPU comparison first because the code already exists and the last large run used GB200. Compare the [Levanter diagnostic](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/experiments/grug/moe_hero_ep/launch_diagnostics.py#L77-L126) against PyTorch/Megatron. If TPU pretraining is on the allocation plan, start that comparison with the [eight-chip DeepSeek proxy](https://github.com/google-pytorch/torchtitan/blob/6d32a6ad2b7cb498d2001f4325897da6f484c03d/torchtitan/experiments/tpu/deepseek_v3/config_registry.py#L793-L801) as a smoke test, then compare the same small Marin model in JAX and TorchTPU, with a tuned release candidate alongside the deployed JAX baseline. Keep precision, effective batch, token budget and routing semantics fixed. Try shared Pallas kernels first on TPU, then the best equivalent implementation per stack. Record cold compilation, graph breaks, peak memory, communication overlap and useful tokens per allocated accelerator-hour.
3. **Only scale a passing candidate.** Advance after numerical checks pass and repeated small runs show a credible time or maintenance saving. Repeat on multiple hosts at 4K and 65K context, then test the 262K layout if planned. Include skewed routing, checkpoint save, an interrupted run and [restore of optimizer state](https://github.com/marin-community/marin/blob/00b419674e0bab891873c2ade2307381966bd830/experiments/grug/moe_hero_ep/restore_benchmark.py#L1-L13). Measure wall time and cost to matched validation loss, including lost work. For RL, keep rollout router replay on and time full steps through weight publication. [Marin’s Megatron study](https://github.com/marin-community/marin/issues/13252) shows why a faster learner replay alone cannot justify changing production.

Why insist on learned routing? In [Marin’s 64-GB200 calibration](https://github.com/marin-community/marin/issues/7668#issuecomment-5104907558), a Grug-like PyTorch/Megatron system reached 32.4% model FLOPs utilization with forced balance and 14.7% with the tested learned router. This was a different model and two routing configurations within PyTorch. It shows how a benchmark can erase the bottleneck we most need to measure.

#### What would change the recommendation in 2027?

**Reopen the pretraining decision** if a released TorchTPU/TorchTitan combination can sustain our expert placement, long contexts, router updates and recovery together, or if the next allocation is predominantly GPUs and Megatron wins the matched GPU trial. A GPU win can justify a GPU-specific move while retaining JAX on TPU. Track [TorchTPU’s stated priorities](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/docs/feature_set.md#L35-L65), including faster fully sharded training, dynamic shapes, TPU v8 and RL. The roadmap offers no delivery guarantee.

My proposed decision threshold is **at least 10% lower total cost to matched quality** on the expected hardware mix over two planned runs, after including porting, maintenance, failed work and restart costs. Require repeated trials, comparable numerical behavior and a successful recovery drill. The 10% margin is a proposed allowance for migration risk. At performance parity, a move could still pay if measured savings from sharing model code, onboarding researchers and adopting upstream methods clear that total-cost threshold.

Test the maintenance claim by making one real router change. Count engineer-hours, duplicated implementations and conversion bugs across Levanter, Megatron and vLLM today, then across the proposed PyTorch stack including TorchTitan if relevant. Credit only code that can actually be retired. The three PyTorch consumers may still need different distributed layers.

If JAX keeps pace on the kernels that dominate Marin’s step and the separate PyTorch implementation stays inexpensive to maintain, keep the split. A change in vendor mix would be another reason to repeat the comparison. For AMD, we already have a [Snowball baseline on MI355X](https://github.com/marin-community/marin/issues/9812#issuecomment-7059306014).

The first investment either way is a shared, replayable test of one full training update. It would also catch regressions each time we change the compiler pin.

#### Verification record

The [analysis source](https://github.com/marin-community/marin-logbooks/blob/2c6c69a79f355e32d3d9a30c4f50074545054bd1/logbooks/226-xla-2026/framework-reproduction.md) was published at [`2c6c69a79f`](https://github.com/marin-community/marin-logbooks/commit/2c6c69a79f355e32d3d9a30c4f50074545054bd1). I ran the calculation block with `uv run --no-project python -` on Linux, Python 3.12.3 and Git 2.43, using the four frozen histories and the three public PyPI JSON documents retrieved December 30. The cutoff remained 14:15:04 UTC. GitHub activity and package publication count different events. The counts exclude merge commits and exclude the yanked TorchTPU placeholder from package versions.

The dependency subjects matched 74 unique hashes in JAX and 54 in TorchTPU. The median intervals from the corresponding upstream Git committer timestamps to these update commits were 3.24 and 3.84 hours, respectively, on each project’s own set. Independently sorting and joining the two lists on XLA SHA reproduced 53 shared hashes, a median absolute gap of 38.37 minutes and a maximum of 717.27 minutes. This measures recorded source changes. Build, release and deployment delays are outside that measurement. The training comparisons above are attributed to their authors, and the 2027 threshold is a recommendation.
