---
title: "Frozen Snowball 64K AgentX serving replay"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/113"
related_issues: []
research_branch: "codex/113-snowball-64k-agentx"
marin_base_revision: "88f5e2579d0651ce268cf8762497ec502aa38af6"
archive_template_revision: "a4ac990ec8f0be4cb6174c843c4643c1df1987e8"
status: active
---

# Frozen Snowball 64K AgentX serving replay

Compare native Levanter and compiled vLLM at a 65,536-token context limit,
using the same Snowball v0.1 weights, tokenizer, 180-second workload and offered
concurrency of 128 on each hardware type. The targets are at least the
compiled control's aggregate output throughput and p90 time to first token
(TTFT) within 20% of the control. Measure expert-route capture in a separate arm.
The exact context-boundary check sends 65,535 input token IDs and asks for
one output token.

## Source and input pins

| Input | Revision |
| --- | --- |
| Frozen workload | [Marin `519efe680f74e0278c440e8aaaf71fcf2129c4c9`](https://github.com/marin-community/marin/commit/519efe680f74e0278c440e8aaaf71fcf2129c4c9), originally based on [`e1742c045d2ce976c6c8a78d1cf9beb439f054c3`](https://github.com/marin-community/marin/commit/e1742c045d2ce976c6c8a78d1cf9beb439f054c3) |
| Early native benchmark | [#12086 at `079ae48863f2de18c1ec2852660b8b48576a3dfe`](https://github.com/marin-community/marin/commit/079ae48863f2de18c1ec2852660b8b48576a3dfe), based on `c41810cfc4cfb9d35f05861f02410ecd643249c6` |
| Exact gRPC boundary source | [#12118 at `4586cf2e6f0408c194e94d5b947decb201818854`](https://github.com/marin-community/marin/commit/4586cf2e6f0408c194e94d5b947decb201818854), based on `1202fbb8b6b393c77ec1031d64c6bb03c9114987` |
| v6e same-slice server source | [#12169 at `88f5e2579d0651ce268cf8762497ec502aa38af6`](https://github.com/marin-community/marin/commit/88f5e2579d0651ce268cf8762497ec502aa38af6), based on [#12121 at `4f95f0caced32b206741e2af5ef232ad33c0ac2b`](https://github.com/marin-community/marin/commit/4f95f0caced32b206741e2af5ef232ad33c0ac2b) |
| Earlier tuning and compiled launcher | [Marin `15bc5e751c75f41743b15ec8c99597f077fc9d26`](https://github.com/marin-community/marin/blob/15bc5e751c75f41743b15ec8c99597f077fc9d26/docs/reports/snowball-inference-status-2026-11-20.md) and [compiled launcher source](https://github.com/marin-community/marin/blob/15bc5e751c75f41743b15ec8c99597f077fc9d26/experiments/evaluation/knotmeter/tpu_probe.py) |
| TPU vLLM | [vLLM `fb02daf1d7139d2adaeb0588448649591657d1e3`](https://github.com/marin-community/vllm/commit/fb02daf1d7139d2adaeb0588448649591657d1e3) and [tpu-inference `2f327d385a90347681a7de86472b4bace6e940b2`](https://github.com/marin-community/tpu-inference/commit/2f327d385a90347681a7de86472b4bace6e940b2) |
| Model and tokenizer | [Snowball-67B-A2B v0.1 at `adc0078a19a4383bc998fcdb43867b3360baf5f3`](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3) |
| Trace | `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc56694469f758f0afbbb6335ad3043740`, SHA-256 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef` |
| AgentX client | `agentx-harness==1.0.12`, source `e4bb2f835ffedbbe6b76252ea5c93caec68c5faf`, Python 3.12 and the pinned [harness requirements](../../experiments/evaluation/knotmeter/requirements-harness.txt) |

The [exact workload receipt](workload.json) identifies the 3,355,755-byte
`us-central1` archive at SHA-256
`16b554c33632fe702852ccc2d4382f34733fad3fae394179b3e0932eec0b13f2`. The
pinned source contains 393 sessions. Preparation counted 385 whose peak
context exceeded 65,536 tokens. The series sets `unsafe_override: true` to
permit those over-limit source sessions through its input validation so
AgentX can apply its own context filtering. The resulting native mmap cache
contains 23 reconstructed conversations and 179 turns. Timed requests count
replayed turns across lanes.

## November 2026 results

Earlier v5p-8 tuning on different workers found 575.55 versus 549.46 output
tokens/s and 1.373 versus 1.339 s p90 TTFT. A separate earlier same-slice pair
found 537.39 versus 536.72 output tokens/s and 3.00 versus 1.54 s p90 TTFT,
with all 376 paired output lengths equal and zero profiling errors.
These are different configurations. [Tuning report and run receipts](https://github.com/marin-community/marin/blob/15bc5e751c75f41743b15ec8c99597f077fc9d26/docs/reports/snowball-inference-status-2026-11-20.md)
· [Same-slice v5p job](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-agentx-v5p8-c128-pair-20261122-v53-clean-retained-prompts)

The 27 November v6e qualification ran three arms sequentially on one
`us-east5` v6e-8 slice. Native used eight expert shards, 16,384 full-context
pages, 2,880 sliding-window pages and bounded separate gate/up projections.
Compiled vLLM used TP4/EP2, enabled prefix caching, an 8,192-token batch
budget and 128 scheduler sequences. [Iris run](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-v6e-qualification-20261127)
· [Retained arm receipts](v6e-qualification.json)

| Arm | Timed requests | Output tokens/s | p90 TTFT | Profiling errors |
| --- | ---: | ---: | ---: | ---: |
| Native capture off | 390 | 570.91 | 1.805 s | 0 |
| Compiled vLLM | 390 | 550.79 | 1.320 s | 0 |
| Native capture on | 376 | 544.42 | 1.944 s | 0 |

All three arms accepted 65,535 exact prompt token IDs and produced one output
token in a separate boundary check. The native capture-on check verified
route-mask alignment and a finite policy score. Capture-off throughput was
3.7% above compiled vLLM. Its p90 TTFT was 221 ms over the 20% allowance.
All 386 trace turns paired between capture-off and compiled matched output
lengths. AgentX salted the cache-busting markers per run, so the timed arms
used different token payloads. An exact-request timed comparison remains open.

The later native-only admission diagnostic used seed 42 and C128 with the
same v6e server source. AgentX selected first-turn-prefix cache busting. It
completed 367 timed requests at 530.28 output tokens/s, 2.071 s p90 TTFT and
zero profiling errors. It did not include a compiled control. In the separate
native stage diagnostic, the 39 requests in the highest TTFT decile had
median 1.54 s enqueue to prefill and 0.97 s prefill batch, with 47% prompt
token reuse versus 78% overall.
[Admission diagnostic](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-v6e-admission-deterministic-20261127)
· [Stage diagnostic](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-v6e-stage-qualification-20261127)

The 30 November v5p-8 attempt ran exact source
[`faccb7c51a669d2664b233c84804701184450093`](https://github.com/marin-community/marin-logbooks/commit/faccb7c51a669d2664b233c84804701184450093)
with native capture off and the pinned AgentX Iris environment. It loaded the
checkpoint and KV in 378 s and warmed the buckets in 865 s. The 40-minute
task cap expired in AgentX warmup with 0/256 returned and 128 sent. This
attempt yielded no timed measurements and no post-replay wire acceptance
result. [Iris attempt](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-v5p-agentx-dispatch-review)
· [v5p profile source](https://github.com/marin-community/marin/pull/12092)

## Reproduce in the input region

The archive branch uses the gRPC boundary check after the timed HTTP replay.
Check out [binary HTTP source `f1936fde049eccec5a062baef862d386a0cf8911`](https://github.com/marin-community/marin-logbooks/tree/f1936fde049eccec5a062baef862d386a0cf8911)
for the native binary boundary used by the v6e qualification. The original
three-arm result used the isolated `uvx` client invocation retained in its
receipts. The archived launchers run AgentX from `.agentx-venv` in both
transport variants. The compiled server uses Marin's isolated TPU vLLM and
tpu-inference forks, with compilation enabled.

Install the archived workspace and AgentX venv from the repository root. Use
the historical receipt on `us-central1` while the object is within its 30-day
TTL. For another region, prepare on CPU in that region using the fixed recipe
and a regional cache root. Point both arms at the same exported manifest URI.
Resolve the pinned checkpoint from the existing mirror in the worker's region.
The v6e receipts record the existing `us-east5` mirror. A retained workload
restore uses the regional cache archive and leaves the model at its serving
mirror. If the archive expires, CPU
preparation uses the pinned corpus and tokenizer to reconstruct it. Check the
native cache key and metadata hash and record the newly published archive
digest. Tar metadata can change the digest on a rebuild.

```bash
uv sync --extra cpu --frozen
bash experiments/evaluation/knotmeter/setup-agentx.sh

logbook=logbooks/113-snowball-64k-agentx
series=experiments/evaluation/knotmeter/snowball-v01-tpu-64k.yaml
workload="$logbook/workload.json"

# If a new receipt is needed, prepare it on a CPU worker in the target region.
# Example for us-east5. The two servers must share the resulting receipt.
region=us-east5
regional_agentx_cache_root=gs://marin-us-east5/tmp/ttl=30d/agentx-workload
uv run --no-sync python -m experiments.evaluation.knotmeter.workload \
  --series "$series" --output /tmp/snowball-64k-prepared \
  --cache-root "$regional_agentx_cache_root"
workload=/tmp/snowball-64k-prepared/workload.json

# Profile an existing, colocated OpenAI-compatible endpoint.
uv run --no-sync python -m experiments.evaluation.knotmeter.profile \
  --workload "$workload" --url http://127.0.0.1:38197 --concurrency 128 \
  --output /tmp/snowball-64k-profile
```

The following v6e commands submit two independent Iris placements. Load the
existing mirror URI from the run receipt and pass the CPU export's remote
manifest URI so both workers see the same workload. Set
`profile=snowball_agentx_v5p` and use the v5p region's own mirror and receipt
for v5p-8. Add `--capture-routes` only for a separate native arm.

```bash
profile=snowball_agentx_v6e
regional_weights=$(jq -er .regional_weights_uri "$logbook/v6e-qualification.json")
workload=$(jq -er .manifest_uri /tmp/snowball-64k-prepared/workload.json)
for backend in native compiled; do
  uv run --no-sync python -m experiments.evaluation.knotmeter.iris_replay \
    --name "snowball-64k-$backend" --backend "$backend" \
    --profile "$profile" --region "$region" --weights "$regional_weights" \
    --workload "$workload" --concurrency 128
done
```

To reproduce the same-slice design, use the archived binary-HTTP checkout on
one allocated v6e-8 host. Run native capture off, compiled vLLM, and native
capture on in that order. Set a fresh `IRIS_OUTPUT_DIR` for each invocation
and add `--capture-routes` to the third arm. The v5p-8 worker exposes four
dual-core chips to JAX. For v5p use `--profile snowball_agentx_v5p`, scoped
VMEM 50,000 KiB, and compiled `--chips 4`.

```bash
# Arm 1. Repeat with --capture-routes and a fresh output directory for arm 3.
JAX_PLATFORMS=tpu \
LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=98304 --xla_tpu_use_enhanced_launch_barrier=true" \
  uv run --no-sync python -m experiments.evaluation.knotmeter.native_snowball_probe \
  --weights "$regional_weights" --workload "$workload" --profile snowball_agentx_v6e --concurrency 128

# Arm 2. Set a separate IRIS_OUTPUT_DIR.
JAX_PLATFORMS=tpu,cpu NEW_MODEL_DESIGN=1 \
  uv run --no-sync python -m experiments.evaluation.knotmeter.tpu_probe \
  --weights "$regional_weights" --workload "$workload" --chips 8 --concurrency 128
```

Use `probe.json` for effective settings and
`aiperf_artifacts/profile_export_aiperf.json` for measured metrics.
Iris attempt outputs have independent TTLs. The archived v6e receipts include
the exact command arguments, per-arm export hashes, source revision and
attempt archive checksum. The raw exports have seven-day retention.
[Regional attempt archive](https://filer.marina.oa.dev/#gs%3A%2F%2Fmarin-us-east5%2Ftmp%2Fttl%3D7d%2Firis%2Ftask-outputs%2Fdlwh%2Fsnowball-v6e-qualification-20261127%2F0%2Fd8670bc75dac43fd%2Foutputs.tar.zst)

## Archive checks and disposition

The prior [Iris restore smoke](https://iris.oa.dev/#/job/%2Fdlwh%2Fagentx-pinned-iris-archive-review)
verified the original digest and offline native-cache hit. The earlier
[CPU Iris profiler smoke](https://iris.oa.dev/#/job/%2Fdlwh%2Fagentx-pinned-iris-profile-review)
used the pinned venv and a loopback server and recorded profiler setup and
summary metrics. The earlier local loopback replay completed 38 timed requests
and checked each retained FineStore blob against its local export.

On the [archived gRPC source `0e7683a6ca5de55444bddf807af8db1a4df59b07`](https://github.com/marin-community/marin-logbooks/commit/0e7683a6ca5de55444bddf807af8db1a4df59b07),
all five entry points accepted `--help`, and the pinned venv reported AgentX
1.0.12. A local copy of the exact archive restored with the expected SHA-256 and
the offline `61253815fe5f93bba304b7af5fe18edb` cache hit. An isolated local
FineStore test seeded the current recipe with those same bytes and renewed
twice. Each renewal created a new manifest, the previous manifest was deleted,
and the current manifest and native cache still resolved. Metadata for the
historical regional archive and the v6e mirror's `config.json` remained
readable at archive time. The complete regional workload downloaded and matched
both the SHA-256 and the local copy. The archive passed 72 artifact/storage
tests and two CPU gRPC wire and route-replay tests. No new TPU run was launched.

The research branch carries the benchmark programs from #12086 and #12118.
Keep the Levanter server and weight-loader prerequisites in Marin independently.
The production targets are the regular-scoring [v5p serving profile #12092](https://github.com/marin-community/marin/pull/12092)
and the [bounded v6e projections #12169](https://github.com/marin-community/marin/pull/12169).
Both require an inference-only base. Their original heads still include
research or RL ancestry and need a production restack before landing.

The pending cut is concrete. #12089 currently targets #12086 at
`079ae48863f2de18c1ec2852660b8b48576a3dfe`. Extract the layerwise serving
weight loader from #12086 and bring expert-sharded compact KV (#12089) onto
the inference-only runtime prerequisites. #12092 currently targets #12091
at `c27285f14f86ab5a56f6659a02562d87d4518f78`. Move its seven serving,
documentation, and test files onto the clean compact-KV base and drop its
probe delta. #12121 can then carry the reusable v6e geometry, followed by
the seven production files from #12169. The v6e owner will handle that
restack. #12098 and both old probe PRs still reference the Marin benchmark
tree and should use the archived replay for future diagnostics.

## Snowball layer-loop experiment, December 12, 2026

The comparison asks whether full layer unrolling in [#12041](https://github.com/marin-community/marin/pull/12041) earns its compile cost on a complete AgentX cohort. Snowball v0.1 has 26 layers. Each complete group executes three window layers and one full layer. The two remaining layers execute window then full. The grouped candidate scans six complete groups and emits the tail directly. Both prefill and generation can use that schedule.

### Numerical and compilation probe

The isolated source is Marin `b3e3e8b343144682584eefe0f14ab5c9fd7b9059` plus [the grouped-scan patch](grouped-scan.patch). From that Marin checkout, apply the patch and run the [three-arm probe](layer_scan_probe.py) with the checkout's Python environment. The tiny model uses the production layer schedule and FP32 parameters. Each variant receives identical weights as device arguments, one five-token prompt and two subsequent one-token steps. All KV elements, greedy IDs and logits are compared. Timings use synchronized calls with rotating arm order.

On CPU with JAX 0.11.1, `--layers 26 8 3 --repeats 51` covered the production tail, a complete group boundary and a tail-only model. All logits and KV elements matched the one-layer scan exactly. The 26-layer decode StableHLO sizes were 299,433 bytes for scan, 647,777 for grouped, and 2,043,568 for unrolled. The attention conditional was absent in both specialized lowerings. The original PR variant scans prefill.

The first H100 launch omitted the test fixture from the Iris bundle. The [self-contained retry](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-scan-26-h100-20261212-r2) found eight of 9,984 grouped prefill KV elements outside the declared 1e-5 tolerance at the default FP32 dot precision. The largest violating difference was 6.36e-5. The grouped logits and the first greedy ID passed. Repeating the same comparison with `JAX_DEFAULT_MATMUL_PRECISION=highest` passed at the original tolerance for 26 and eight layers. [H100 full-precision probe](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-scan-26-h100-20261212-fp32)

| One H100, first one-token step, 26 tiny layers | Warm median, 31 calls | Backend compile time after lowering | StableHLO bytes |
| --- | ---: | ---: | ---: |
| Layer scan | 5.39 ms | 1.22 s | 343,341 |
| Four-layer group scan | 4.85 ms | 2.22 s | 892,226 |
| Full unroll | 4.76 ms | 6.11 s | 3,098,845 |

### Compact KV and complete-cohort comparison

The archived v5p profile gives seven full layers 49,152 pages each and 19 window layers 5,120 pages each. With 128-token pages, BF16, eight padded KV heads, 128 head dimension and EP4, KV alone works out to 53.875 GiB per chip. Giving every layer 49,152 pages would require 156 GiB per chip. Both are array-size calculations. The production experiment uses two persistent layer-stacked banks with separate page maps so every loop arm has the same capacity. The usual per-layer-buffer implementation provides a separate layout control.

In this archive, run `python logbooks/113-snowball-64k-agentx/compact_loop_parity.py` from the repository root. All three compact loops reproduced the existing per-layer engine's 12 generated tokens and selected scores exactly on CPU. The requests exercise initial generation, a retained prompt, and a continuation through the real scheduler. For v5p, the native probe takes `--fixed-cohort-loop scan|group|unroll|current` plus the normal pinned weights and regional workload receipt. The existing Iris hub advertised only H100 and GB200 peers on December 12. Hardware qualification on v5p remains open.

For H100 use [the rank-local patch](h100-compact-layer-loops.patch) on Marin `3ca3c1ace32309094e817464064523bfeb296a46`. First copy the archived `cohort_makespan.py`, `run_h100_cohort.py`, `rank_local_workers.py`, and `launch_h100_cohort.sh` from Logbooks `f42288245295d4f23514acd38fdec3a660e57fdf` into `experiments/evaluation/knotmeter/cohort/`. Apply the patch. Stage the previously verified workload archive and historical ordering sidecar in that directory's `replay-data/`. Their respective SHA-256 digests are `16b554c33632fe702852ccc2d4382f34733fad3fae394179b3e0932eec0b13f2` and `7d5e10f492b9aa22c5c52cca4e2021304eb0f6b3f2a1978df186437e529b6754`.

The [eight-H100 run](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-compact-layer-loops-c128-h100-20261212) stages one public BF16 checkpoint on one host. Its sequential arms use identical 12,288 full pages and 4,096 window pages per EP4 replica, direct GPU paged attention, separate append, eight prefill sequences, 128 retained prompts, 20 active traces per replica and the historical trace order on every arm. The frozen C128 cohort requires 2,864 turns and exactly 1,531,264 returned tokens. The pinned cohort digest is `a32d56e827cc41c35e1c485eb7ed70f234ceb18417fec5726596455bbe80bb6b`. Its warmup and parity requests use a separate cache namespace. Complete-cohort results determine the serving choice.

## H100 cache addressing and numerical controls, December 13, 2026

Keep separate per-layer KV arrays and full unrolling for the measured H100 workload. The fastest grouped scan took 1,594 seconds to complete the cohort. The historical worker took 652 seconds.

All variants run 26 layers in both prefill and decode. The full scan executes one layer per loop iteration. The grouped scan executes six groups of three sliding-window layers and one full-attention layer, followed by one window and one full layer. Full unrolling emits every layer explicitly. The two banks store sliding-window and full-attention KV separately.

Start from Marin `3ca3c1ace32309094e817464064523bfeb296a46` and copy the four archived cohort scripts as described in the December 12 entry. Apply the revised prepacked patch below, then choose either the flat-addressing patch for the last serving variant or the expert-dot patch for the teacher-forced tests.

The [first scan attempt](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-scan-c128-h100-20261213) failed on a 34.51 GiB allocation during prefill. Stacking the model weights inside the forward pass can duplicate about 31 GiB of BF16 operands per EP4 device. The [revised prepacked patch](https://github.com/marin-community/marin-logbooks/blob/c72bc1412e4b2ec32359c59e48f3e132ebda1d62/logbooks/113-snowball-64k-agentx/h100-compact-layer-loops.patch) prepares the scan operands once at load. Both scan variants then finished warmup. The unrolled variant already used separate layer weights.

The [original sequential run](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-compact-layer-loops-c128-h100-20261212) completed its unroll arm at Logbooks `bead3b34aca240bf81936392e317df9c267fb152`. The remaining arms were cancelled after saving the completed receipt because separate runs had already started with load-time packing. These are single runs on different eight-H100 hosts. Model load, compilation, warmup and parity checks precede release.

### Why measure KV writes separately?

A [single H100](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-local-kv-write-h100-20261213) ran [kv_update_cost.py](kv_update_cost.py) at `cdbefd16c`. It writes eight BF16 rows per rank to a donated array and checks the destination, neighboring rows and adjacent layer. Each median covers 35 synchronized calls after seven warmups.

| Write | Full, 3,072 pages per layer | Window, 1,024 pages per layer |
| --- | ---: | ---: |
| Separate per-layer array | 0.051 ms | 0.050 ms |
| Slice, scatter and update a static layer | 1.405 ms | 0.521 ms |
| Slice, scatter and update a dynamic layer | 1.434 ms | 0.536 ms |
| Offset scatter into flat storage | 0.053 ms | 0.059 ms |

The compiled dynamic updates reported 960 and 320 MiB of temporary memory, exactly one layer in each case. The flat and per-layer calls both reported zero. These timings exclude reads, communication and model compute. They identify a cost even with a static layer index.

For the [flat grouped run](https://github.com/marin-community/marin-logbooks/tree/a7c67f0c14a31bb7be8017d68c8f599651c5d1c3/logbooks/113-snowball-64k-agentx), apply [rank-local-flat.patch](rank-local-flat.patch) with `git apply --unidiff-zero` on top of the prepacked patch. Copy [flat_page_check.py](flat_page_check.py) beside the cohort launcher. The rank owns the same pages as before. Within each rank, index the bank by layer offset plus the page ID local to that rank. Translate both read indices and token destinations, preserving invalid addresses. The CuTe prefill kernel uses a 64-bit physical tile index. The preflight read the last of 21,504 full pages and 19,456 window pages through both GPU kernels. The launcher repeats the eight root traces 16 times and allows 128 concurrent requests. Invoke it with exactly one of `scan`, `group` or `unroll`.

```bash
bash experiments/evaluation/knotmeter/cohort/launch_h100_cohort.sh \
  hf://open-athena/Marin-Snowball-67B-A2B-v0.1@adc0078a19a4383bc998fcdb43867b3360baf5f3 \
  experiments/evaluation/knotmeter/cohort/replay-data/workload.tar.zst 16 128 group
```

### Fixed-cohort makespan

Makespan starts when the client releases the cohort to the two four-GPU workers and ends at the final response. Each run used the same 128 trace instances and 2,864 distinct request IDs. The trace, requested output length and assigned replica matched the [historical worker](h100-makespan.md#final-same-host-h100-comparison) for every request. The last column is the median time for a 320-token decode iteration on replica 0. This corresponds to 20 active sequences over 16 decode rounds on that replica. The 128-request limit applies to the client.

| H100 worker | Makespan | Output tokens/s | 320 tokens |
| --- | ---: | ---: | ---: |
| Historical, per-layer arrays, unrolled | 651.54 s | 2,350.23 | 176 ms |
| Two banks, [full scan](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-scan-packed-c128-h100-20261213) | 2,448.11 s | 625.49 | 861 ms |
| Two banks, [grouped scan](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-group-packed-c128-h100-20261213) | 2,370.05 s | 646.09 | 832 ms |
| Two banks, unrolled | 1,851.49 s | 827.05 | 541 ms |
| Flat banks, [grouped scan](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-flat-group-c128-h100-20261213) | 1,593.94 s | 960.68 | 537 ms |

Grouping reduced makespan 3.2% with layer slicing. Addressing the same grouped storage by offset reduced it a further 32.7%. Even that run took 2.45 times as long as the historical per-layer worker. Keep the per-layer H100 worker. These observations include host variability. They do not isolate the cost of indexing stacked expert weights.

The H100 baseline unrolls both prefill and decode. [#12041](https://github.com/marin-community/marin/pull/12041) uses a phase flag so it can scan prefill and unroll decode. [#12053](https://github.com/marin-community/marin/pull/12053) stacks and splits the per-layer buffers around that prefill. These H100 runs leave the TPU choice open. Measure both phases with the intended cache layout on v5p before introducing a phase distinction into shared scheduler metadata.
### Where the scores diverge

In the serving checks the three prompts contain 43,447, 53,882 and 58,795 tokens. All variants emitted the [original per-layer worker's](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-loop-original-ep4-oracle-20261212) 12 token IDs with seed 42 and temperature 1. Against the one-layer scan, the largest absolute logprob changes were 0.144 nats for grouped, 0.484 for unrolled, 0.204 for flat grouped and 0.279 for the historical layout. All exceed the 0.02-nat test threshold. Every separate job established its own warmup reference, so each cross-job comparison used the saved receipts.

The [teacher-forced control](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-score-oracle-h100-20261213-r2) isolated loop scheduling from the paged cache. The [first attempt](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-score-oracle-h100-20261213) failed before loading because the checkpoint reader required a string path. At [the corrected revision](https://github.com/marin-community/marin-logbooks/blob/b4d24834ddb8e6d62360303405f07a97d13ba7ff/logbooks/113-snowball-64k-agentx/loop_oracle.py), each schedule scored the same four next tokens after each complete prompt. Each forward used the public Snowball checkpoint on one eight-H100 expert-parallel mesh. Inputs were padded to 59,392 rows with fixed positions. Tiled causal attention used FP32 math in both controls. The FP32 control promoted the stored BF16 parameters before computing each layer, used highest dot precision including the Triton expert projection, and retained FP32 activations. A small 26-layer eight-way CPU test compared all three loops with Snowball's full forward. Maximum absolute logprob error was 2.4e-7 nats.

Each row uses the full one-layer scan in the same precision as reference. Mean negative log likelihood covers only 12 scores. A route change counts one layer at one real input position where the set of four selected experts differs. There were 4,059,458 such positions across the three prompts including teacher-forced inputs.

| Arithmetic | Loop | Mean NLL | Max absolute logprob change | Changed expert sets |
| --- | --- | ---: | ---: | ---: |
| BF16 | Full scan | 2.049026 | 0 | 0 |
| BF16 | Grouped | 2.063627 | 0.307888 | 430,039 |
| BF16 | Unrolled | 2.046483 | 0.096107 | 382,194 |
| FP32 | Full scan | 2.024351 | 0 | 0 |
| FP32 | Grouped | 2.022827 | 0.008677 | 9,262 |
| FP32 | Unrolled | 2.023630 | 0.007061 | 7,172 |

To reproduce, apply the prepacked patch to the rank-local source above. Leave the flat patch out. At Logbooks `b4d24834d`, apply `oracle-dot.patch` with `git apply --unidiff-zero` and copy `loop_oracle.py` into the cohort directory. Use [loop_oracle.sh](loop_oracle.sh) with the local HF checkpoint path and restored bundle path. The [ordered replay](https://iris.oa.dev/#/job/%2Fdlwh%2Fsnowball-layer-score-routes-h100-20261213) uses [the same probe with route replay](https://github.com/marin-community/marin-logbooks/blob/217ada0f96efec140a96b98b9d03d65c36f9e1a1/logbooks/113-snowball-64k-agentx/loop_oracle.py) at `217ada0f9`. It captures a fresh scan within each precision, holds its expert IDs and their order fixed at every layer, and recomputes the router weights in each variant. The CPU check uses `JAX_NUM_CPU_DEVICES=8` with the cohort directory and the notebook directory both on `PYTHONPATH`.

### Replaying the same routes

Every replay returned exactly the captured ordered IDs. Even the full scan changed when switching from choosing its own experts to replaying them. The maximum difference was 0.08088 nats in BF16 and 0.0000324 in FP32. To control for the different computation graph, the next comparison uses **the replayed full scan** as the reference.

| Arithmetic | Loop with replay | Mean NLL | Max absolute logprob change |
| --- | --- | ---: | ---: |
| BF16 | Full scan | 2.041104 | 0 |
| BF16 | Grouped | 2.023239 | 0.146597 |
| BF16 | Unrolled | 2.039253 | 0.096260 |
| FP32 | Full scan | 2.023440 | 0 |
| FP32 | Grouped | 2.023438 | 0.00000989 |
| FP32 | Unrolled | 2.023438 | 0.00001526 |

The result supports a numerical explanation. Holding the expert IDs fixed brings FP32 scores within 0.000016 nats. BF16 still changes scores even with identical experts. Independent natural scans in the two jobs differed by up to 0.108 nats in BF16 and 0.00692 in FP32. These runs cannot attribute the change to a particular reduction or establish a model-quality difference. The runs also cannot certify bitwise replay or rule out a cache bug in the separate EP4 serving path.

## December 19, 2026 UTC. Match GPU admission before comparing backends

The [December 10 pair](h100-makespan.md#final-same-host-h100-comparison)
used different admission policies. Reconstructing that pair from the saved
receipts gave 651.539 s for native and 864.362 s for compiled vLLM.
Native peaked at 64 outstanding requests and 20 trace trees per EP4 replica.
vLLM peaked at 128 requests and 128 trees on one ingress. Both completed
the same 2,864 requests and 1,531,264 output tokens.

The next comparison gives both backends two windows of 20 active trace trees.
The native server owns one window per EP4 worker. The client assigns each
window four consecutive vLLM data-parallel ranks, rotating the rank on
each new trace and keeping the same rank hint for all its descendants.
The audit checks the outgoing rank hints. Confirm that vLLM honors them
using server-side telemetry. Service time determines when the next trace
enters each window. The two arms match admission order within each
window, with independent completion times.

Use the [frozen archive](workload.json) and the
[historical cost sidecar](h100-makespan.md#critical-path-result-and-task-family-timing-hints).
The sidecar regenerated from the first four copies of the 12-tree FIFO
native receipt matched SHA-256
`7d5e10f492b9aa22c5c52cca4e2021304eb0f6b3f2a1978df186437e529b6754`.
Run the scripts from a checkout with the native GPU serving port based on
[Marin main](https://github.com/marin-community/marin/commit/27aef8fe570184f97748a5da5446d9f11137d3c2).
Set `cohort` to the directory containing this notebook, `archive` and
`hints` to the two input paths, and `IRIS_OUTPUT_DIR` to a fresh folder
per pair. The launcher stages the weights once per pair.

```bash
weights=hf://open-athena/Marin-Snowball-67B-A2B-v0.1@adc0078a19a4383bc998fcdb43867b3360baf5f3
bash "$cohort/launch_h100_cohort.sh" "$weights" "$archive" 16 128 \
  --accelerator h100 --routing striped --active-traces-per-replica 20 \
  --matched-scheduling --trace-cost-hints "$hints"

uv run --no-sync python "$cohort/audit_h100_cohort.py" \
  --bundle "$bundle" --result "$IRIS_OUTPUT_DIR/agentx-makespan" \
  --cohort-sha256 a32d56e827cc41c35e1c485eb7ed70f234ceb18417fec5726596455bbe80bb6b \
  --vllm-release marin-vllm-gpu-20261118-47a8e415bff1 \
  --matched-scheduling --trace-cost-hints "$hints"
```

Here `bundle` is the extracted archive directory. Omit `--trace-cost-hints`
from both commands for FIFO. To check the historical scheduling difference,
keep the sidecar and omit `--matched-scheduling` from both. Reverse arm
order with `--arms vllm-first`. For x86 B200, use `--accelerator b200`
with a verified SM100 `--vllm-manifest` or a pinned `--upstream-vllm-version`
and pass that control's release name to the audit. The November x86
wheel targets SM90. The single-tray GB200 comparison uses four GPUs
with `--accelerator gb200` and the November aarch64 wheel.

A CPU loopback test replayed both matched schedules through two native
HTTP endpoints and one vLLM endpoint. All 11,456 HTTP request bodies
matched by request ID across the four arms. Both windows reached 20
active trees in every arm. This checks client scheduling and accounting.
The loopback server returned token counts without running a model.

### Scale the matched replay on GB200

The [Iris placement rule](https://github.com/marin-community/marin/blob/27aef8fe570184f97748a5da5446d9f11137d3c2/lib/iris/src/iris/cluster/platforms/k8s/coreweave_topology.py)
limits hard placement in one NVLink domain to 16 schedulable trays of
four GPUs each. A physical NVL72 has 18 trays. Label the largest run
**64 GB200 GPUs in one NVL72 domain**. A full 72 would require all 18
trays to be schedulable together and a new placement guarantee.
The current sliced placement also rejects two groups of nine trays.

First qualify a single GB200 tray with the matched pair above. Then run
2, 4, 8 and 16 trays with the same pinned bundle, concurrency and copy count.
Each tray hosts an independent EP4 native worker, then a compiled DP4
vLLM server with expert parallelism. The leader replays the cohort once
across all workers. It waits for all trays to warm up and verifies the
same healthy NVML cluster UUID and clique ID across them. This measures
replica scaling. It leaves cross-tray expert communication for a separate
experiment.

Use a regional copy of the pinned checkpoint for `weights` and set
`archive` to the frozen workload object. Check the regional mirror's
shard checksums against the pinned revision before launch. The launcher
checks the model config and shard index. Run in the main-based GPU
checkout with the logbook scripts present and `cohort` relative to the
checkout root. The command below prepares a FIFO comparison.

```bash
trays=16
job="agentx-gb200-fifo-$trays-$(date -u +%Y%m%d-%H%M%S)"
uv run --no-sync iris --cluster=marin job run \
  --target-cluster cw-us-east-08a --job-name "$job" \
  --priority batch --tracking-category evaluation --enable-extra-resources \
  --tracking-gh-issue marin-community/marin-logbooks#113 \
  --description "Compare native Snowball and compiled vLLM on matched AgentX traces" \
  --gpu GB200x4 --replicas "$trays" --cpu 100 --memory 880g --disk 1t --timeout 14400 \
  --secret-behavior isolate --include "$cohort/*.py" --include "$cohort/*.sh" \
  --include 'vendor/skyrl/cloud/iris/*.py' --include 'vendor/skyrl/marinskyrl/*.py' \
  --egress-allow pypi.org:443 --egress-allow files.pythonhosted.org:443 \
  --egress-allow github.com:443 --egress-allow '*.githubusercontent.com:443' \
  --egress-allow download.pytorch.org:443 \
  -- bash "$cohort/launch_h100_cohort.sh" "$weights" "$archive" 16 128 \
    --accelerator gb200 --nvlink-rack --routing striped \
    --active-traces-per-replica 20 --matched-scheduling

uv run --no-sync python "$cohort/audit_rack_cohort.py" \
  --bundle "$bundle" --native "$leader/native/result.json" --vllm "$leader/vllm/result.json" \
  --cohort-sha256 a32d56e827cc41c35e1c485eb7ed70f234ceb18417fec5726596455bbe80bb6b \
  --trays "$trays" --vllm-release marin-vllm-gpu-20261118-47a8e415bff1
```

Set `leader` to task zero's extracted `agentx-makespan` output directory.
Repeat with the historical hints file included in the job and pass
`--trace-cost-hints` to both the worker and audit. Reverse the arm order
on the second repetition. Report makespan, output tokens per second per
GPU and peak concurrency by tray. Sixteen copies give each of 16 trays
only eight trace trees, below the 20-tree cap. A separate saturation run
with 64 copies and concurrency 512 provides 32 trees per tray. Freeze
and record that cohort's digest before measuring it. Compare saturation
results only against controls using that same larger workload.

### December 19, 2026 UTC. Restore the cohort and stage regional weights

The [GPU port](https://github.com/marin-community/marin-logbooks/commit/b73475b658ab0e3f4672b8bd889f63316855f957)
includes the same Levanter and Haliax sources as the three-commit serving
stack on Marin `27aef8fe57`. The CPU replay and both GPU launches reconstructed
the cohort digest above. The single-host runs use these commands with the
same archive and prior cost sidecar. Each pair uses a separate output directory.

```bash
bash "$cohort/launch_h100_cohort.sh" "$weights" "$archive" 16 128 \
  --accelerator h100 --routing striped --active-traces-per-replica 20 \
  --matched-scheduling --trace-cost-hints "$hints"
bash "$cohort/launch_h100_cohort.sh" "$weights" "$archive" 16 128 \
  --accelerator h100 --routing striped --active-traces-per-replica 20 \
  --arms vllm-first --trace-cost-hints "$hints"
bash "$cohort/launch_h100_cohort.sh" "$regional_weights" "$archive" 16 128 \
  --accelerator gb200 --routing striped --active-traces-per-replica 20 \
  --matched-scheduling --trace-cost-hints "$hints"
```

The H100 runs use eight GPUs per host in Reno. The single GB200 tray
uses four GPUs in US East. The regional manifest's 39 shard sizes and
SHA-256 digests agree with the pinned Hugging Face revision, totaling
134,157,838,824 bytes. The initial tray spent about 5.5 minutes copying
the snapshot serially. For the multi-tray pairs, stage eight files at a
time on each host and verify each downloaded file, including the tokenizer
and index, before starting a server. The manifest identity is
`sha256:0df959ace8e8ed556302a8a1e4f212f7d49fe39765a9b1834a7873cf09754003`.
A local test replaced one shard with different bytes of the same length
and verified that staging rejected the replacement.

### December 19, 2026 UTC. Compiled vLLM wins with matched admission

On a single eight-H100 host, compiled vLLM finished 87.85 seconds ahead
of native Levanter after warmup. Native took 17.47% longer. The previous
24.62% native win used different admission rules. It cannot support a
claim that native is faster at the same trace admission policy.

| Backend | Seconds | Output tokens/s | 50% complete | 90% complete | 99% complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two native EP4 workers | 590.740 | 2,592.11 | 365.76 s | 530.45 s | 572.34 s |
| Compiled vLLM DP8 | 502.889 | 3,044.93 | 338.47 s | 457.61 s | 489.95 s |

Completion times start at release and use the last request in the first
floor(fraction × 2,864) completions. Each arm peaked at 88 requests and
20 active trace trees in each of two windows. Time-averaged outstanding
requests were 39.53 native and 39.76 vLLM. Native reused 103,451,904
of 113,889,568 input tokens (90.84%). Its workers finished 3.86 seconds
apart. At the first quartile of completed requests, the arms were within
two seconds. By the third quartile they were 53 seconds apart.

The first command above ran native first at
[revision b73475b658](https://github.com/marin-community/marin-logbooks/commit/b73475b658ab0e3f4672b8bd889f63316855f957).
The client audit verified request membership, prerequisites, token budgets,
outgoing rank hints and ordered trace admission against the frozen archive.
Both arms completed 128 root traces, 2,864 turns and 1,531,264 output tokens.
The native workers ran JAX 0.11.1. The vLLM worker verified SM90 release
`marin-vllm-gpu-20261118-47a8e415bff1` with full and piecewise CUDA graphs.
The pinned [header reader](https://github.com/marin-community/vllm/blob/47a8e415bff17b9376f02d9b92edcc67e962eaee/vllm/entrypoints/generate/base/serving.py#L238-L250)
and [engine selection](https://github.com/marin-community/vllm/blob/47a8e415bff17b9376f02d9b92edcc67e962eaee/vllm/v1/engine/core_client.py#L1546-L1588)
route an explicit rank to its engine. We did not independently trace
the receiving rank for every request. The seven-day task output archive
has SHA-256 `d3a98dce01c3d0661dfd85b819a9bc9522990827d2540c18f1a705ef04fcf943`.

A second matched pair at [revision e25cac2250](https://github.com/marin-community/marin-logbooks/commit/e25cac225025740a0e8a3100f9ef87d3f40d7a28)
uses FIFO order. It replaces `--trace-cost-hints "$hints"` in the first
command with `--arms vllm-first` and omits the hints when auditing. Between
pairs, host choice and execution order may also affect the result.

### December 19, 2026 UTC. The original admission rules reproduce the H100 win

Native finished 30.43% sooner under the historical admission rules. The
[matched result](#december-19-2026-utc-compiled-vllm-wins-with-matched-admission)
reversed that ranking. Changing the way we admitted traces mattered enough
to change the deployment recommendation. Keep the fast compiled control
when measuring future native improvements.

| H100 pair | Native seconds | Compiled vLLM seconds | Peak requests, native / vLLM |
| --- | ---: | ---: | ---: |
| Original, vLLM first | 583.219 | 838.366 | 88 / 128 |
| Matched with timing hints, native first | 590.740 | 502.889 | 88 / 88 |

Both pairs used [b73475b658](https://github.com/marin-community/marin-logbooks/commit/b73475b658ab0e3f4672b8bd889f63316855f957)
and the archived cohort. For the original control, replace
`--matched-scheduling` on the launcher with `--arms vllm-first` and
remove `--matched-scheduling` from the audit. Native admitted at most
20 trace trees per replica in historical cost order. The single vLLM
ingress allowed all 128 trees without that order or explicit rank hints.
The request audit passed for both arms. Each pair ran on one host.
The pairs used different hosts and reversed execution order. They do
not isolate the causal effect of admission, rank affinity or timing hints.
The original pair's output archive has SHA-256
`b2d16dbf86d4eb912cabb2e2b3273e620389cd8bb4497820d521b6730629e792`.

### December 19, 2026 UTC. GB200 replica scaling with matched hints

Compiled vLLM finished first on one and two GB200 trays. The two-tray
audit verified that both arms used the same ordered hosts in one healthy
NVLink domain. Each arm served the same 128 trace trees, 2,864 turns and
1,531,264 output tokens, with the same admission order per window.

| GPUs | Backend | Seconds | Output tokens/s | Output tokens/s/GPU | Peak requests |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Native EP4 | 1,075.584 | 1,423.66 | 355.91 | 68 |
| 4 | Compiled vLLM DP4 | 756.720 | 2,023.55 | 505.89 | 68 |
| 8 | Two native EP4 | 558.875 | 2,739.91 | 342.49 | 88 |
| 8 | Two compiled vLLM DP4 | 419.125 | 3,653.48 | 456.68 | 88 |

The single-tray job used the matched command above at
[b73475b658](https://github.com/marin-community/marin-logbooks/commit/b73475b658ab0e3f4672b8bd889f63316855f957)
with the regional GB200 mirror and `--accelerator gb200` for the launcher
and audit. The two-tray job used the rack procedure at
[e25cac2250](https://github.com/marin-community/marin-logbooks/commit/e25cac225025740a0e8a3100f9ef87d3f40d7a28)
with two replicas, `--arms vllm-first` and historical timing hints.
The GPU wheel was `marin-vllm-gpu-20261118-47a8e415bff1` on SM100. The
seven-day leader archives have SHA-256
`19a3b1e1625aab05560492a94c9089aae1f558b638ed25ed703ef97b9cbf5762`
and `41a570ad5a2d0c56ca87633f99b9c82d7a4fcf2d7daa874cedc4a6f306bbcc8e`
respectively. After verifying two trays, we selected 16 trays for the
next pair to measure the largest placement directly.

### December 19, 2026 UTC. Frozen short rollout panel on eight H100s

With 16 concurrent responses, native with expert capture led plain
compiled vLLM by 4.8% at the median. The first native burst includes
compilation. The servers had already loaded their weights and vLLM had
built its graphs before the first burst. These numbers cover generation
and HTTP collection of tokens and scores. They exclude learner updates,
route transport to another process, scoring rewards and publishing weights.

| Backend | First burst (s) | Three warm bursts (s) | Median output tokens/s |
| --- | ---: | --- | ---: |
| Native EP4 pair, capture enabled | 76.530 | 4.013, 3.917, 3.926 | 2,086.84 |
| Compiled vLLM DP8 | 5.129 | 4.113, 4.025, 4.114 | 1,991.91 |

At [c5df4b0161](https://github.com/marin-community/marin-logbooks/commit/c5df4b016141f878dc074e4cfad485098c19d4f1),
use the H100 launcher above with `--accelerator h100 --rollout-panel "$panel"`
in place of the routing, scheduling and cost arguments. The restricted
archived MATH-500 panel input has SHA-256
`26bc23057c02912a10a94dc00b9fd93a77cbf01b9ff1df5922702b01343e9b11`.
The old policy snapshot was unavailable. Both arms used the same pinned
public Snowball checkpoint as the AgentX replay. Four prompts of 55, 70,
89 and 103 tokens each produced four 512-token samples at temperature
and top-p 1, ignoring EOS. Each burst used new seeds, matched across arms.
Each arm returned 16 distinct responses with finite selected-token scores
per burst. Native checked the policy ID, version and raw score mode and
verified a route at every causal predictor. The seven-day output archive
has SHA-256 `4700cb0ca84956dce4f101c6eca494e7e763182e13873d4c29a0902cb96af097`.
This small panel is separate from the 32-group training workload.

### December 19, 2026 UTC. FIFO flips the H100 ranking again

Native took 7.51% less time with matched FIFO admission. This was the
first matched pair where native finished first. With historical service
times available, compiled vLLM still gave the fastest overall result.
These are single pairs on different hosts, with vLLM first in FIFO and
native first with timing hints. Repeat with reversed order on the same
machine before using the gap as an estimate of the scheduler effect.

| Admission | Backend | Seconds | Output tokens/s | Mean requests outstanding | Final 10% of turns, seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| FIFO | Native | 714.053 | 2,144.47 | 32.06 | 223.06 |
| FIFO | Compiled vLLM | 772.073 | 1,983.31 | 32.13 | 249.65 |
| Historical timing | Native | 590.740 | 2,592.11 | 39.53 | 60.29 |
| Historical timing | Compiled vLLM | 502.889 | 3,044.93 | 39.76 | 45.28 |

The first 2,577 completed turns left 287 turns to run. Those final turns
accounted for 19.5% and 19.7% of output tokens with FIFO, versus 5.4%
and 5.5% with the historical order. The FIFO pair reached 56 and 58
outstanding requests. The two windows still had the same 20-tree limit
and admitted the same ordered roots in each arm. Mean requests outstanding
is the sum of request durations divided by makespan.

The matched FIFO command and [revision e25cac2250](https://github.com/marin-community/marin-logbooks/commit/e25cac225025740a0e8a3100f9ef87d3f40d7a28)
are recorded with the first matched pair above. Both arms passed the
same cohort, dependency and routing audit without a timing sidecar.
The seven-day output archive has SHA-256
`867231cf8b530a28526a896c87b3ff81ca41478c7c1e9bda03025f47a22c32dd`.

### December 19, 2026 UTC. Sixty-four GB200 GPUs in one NVL72 domain

Compiled vLLM finished the fixed replay 64.0 seconds ahead of native.
Native finished the first half in 51.61 seconds versus 66.48 for vLLM.
By 90% of requests, vLLM led by 16 seconds. The last 287 requests
carried 24.3% of output tokens on both arms.

| Backend | Seconds | Output tokens/s | Output tokens/s/GPU | Mean requests outstanding | Speedup over eight GPUs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 native EP4 | 289.389 | 5,291.36 | 82.68 | 56.79 | 1.93× |
| 16 compiled vLLM DP4 | 225.394 | 6,793.72 | 106.15 | 67.61 | 1.86× |

Each tray received eight trees, leaving the 20-tree admission window
partly empty. The frozen 128-tree workload measures latency at fixed
work. To measure saturation, freeze the separate larger cohort described
in the rack procedure and run both backends against that new digest.
The servers ran independently on each tray. No single model spanned
all 64 GPUs.

Use [revision c5df4b0161](https://github.com/marin-community/marin-logbooks/commit/c5df4b016141f878dc074e4cfad485098c19d4f1)
with the two-tray command above, changing the replica and audit tray
counts to 16. Retain the 16 copies, concurrency 128, historical timing
hints and vLLM-first order. All 16 tasks succeeded on their first attempt.
The leader's seven-day archive has SHA-256
`8579a2c2cbd51ea8d291c3211d2a87d56d35cb1b7194ac027f155c9112564dff`.
The independent audit confirmed the same ordered 16 distinct hosts,
healthy NVLink domain and clique, 128 peak requests, eight trace trees
per tray, matching admissions and rank hints, frozen request membership,
dependencies and output budgets. Each arm completed 2,864 turns and
1,531,264 output tokens. The vLLM workers logged shutdown errors after
completing the workload. No request failed in either arm.

## December 31, 2026 — Separate chat acceptance from route replay

For chat workloads, check the same endpoint on each arm before starting the
timer. Run from the repository root with the server root URL and served model
name. This check sends one short request and accepts a usage event after the
finished choice. An error, an unfinished choice or a missing `[DONE]` fails
the check. The fixed-token completions workload keeps its own warmup.

```bash
uv run --no-project --with httpx python logbooks/113-snowball-64k-agentx/chat_preflight.py --server "$SERVER" --model "$MODEL"
```

This carries the stream validation from [Marin #12098](https://github.com/marin-community/marin/commit/c90515588f)
without the private route frame. Use ordinary OpenAI HTTP for AgentX and
the [gRPC contract](https://github.com/marin-community/marin/pull/12044)
for exact-token RL. Validate predictor routes on that connection when
[route capture](https://github.com/marin-community/marin/pull/12051) is enabled.
The [archived 65,535 + 1 probe](https://github.com/marin-community/marin-logbooks/blob/0e7683a6ca5de55444bddf807af8db1a4df59b07/experiments/evaluation/knotmeter/native_snowball_probe.py)
uses the earlier unary protocol. Keep that revision paired with its original
server for historical comparisons. The later [#12086 launcher](https://github.com/marin-community/marin/commit/9c42e4e161)
also checks workload and weight URLs for credentials before allocating devices.
This split changes no reported throughput or makespan measurement.
