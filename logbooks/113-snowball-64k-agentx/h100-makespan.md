# Fixed-cohort Snowball makespan on H100

The fixed cohort contains 128 trace instances and 2,864 turns. It repeats the
eight root traces 16 times and assigns each instance a unique cache namespace.
The runner preserves recorded turn, spawn, and join dependencies. Each engine
must return exactly 1,531,264 output tokens and match the input and output
token counts for every turn. This is a replay of recorded inputs with no
agent think time. Makespan starts at cohort release and ends at the final
completion. Model load and warmup run before cohort release.

## Dec 9, 2026 paired control

The historical native engine ran two EP4 replicas on one eight-H100 host.
Compiled vLLM ran DP8 with expert parallelism on the same host. Native
completed in 1,323.489 seconds and vLLM in 828.403 seconds. Both arms matched
cohort SHA-256
`a32d56e827cc41c35e1c485eb7ed70f234ceb18417fec5726596455bbe80bb6b`.
Native hash routing assigned 626,521 and 904,743 output tokens to the two
replicas. Their last completions were at 1,007.65 and 1,323.49 seconds.
Parity on this cohort is 828.4 seconds. A 20% shorter makespan is 662.7 seconds.

The launch uses the serving code from [Marin `15bc5e751c`](https://github.com/marin-community/marin/commit/15bc5e751c75f41743b15ec8c99597f077fc9d26),
the [Snowball v0.1 weight and tokenizer snapshot](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/tree/adc0078a19a4383bc998fcdb43867b3360baf5f3),
and the vLLM GPU release `marin-vllm-gpu-20260924-01911be34fac`. vLLM used
compilation and CUDA graphs, 8,192 scheduled tokens per batch, and 16
sequences per data-parallel rank. The frozen archive checksum is
`16b554c33632fe702852ccc2d4382f34733fad3fae394179b3e0932eec0b13f2`.
The [workload receipt](workload.json) documents how it was produced.

## Replica balance control

Run native with the same serving code, requests, concurrency, and hardware
class. Assign even-numbered copies to replica zero and odd-numbered copies
to replica one. This gives each replica 64 root trace instances, 1,432
turns, and 765,632 output tokens. It tests the effect of known balance
on the repeated trace cohort. Production routing has to estimate future
work from the live requests and cache state.

Copy the runner files in this notebook directory into
`experiments/evaluation/knotmeter/cohort/` in the pinned Marin checkout.
Run the launcher on one Iris host with 8 H100 GPUs, 32 CPUs, 600 GB of RAM,
and 320 GB of disk. Provide the checksum-verified archive as a local job
bundle file. The output is a JSON receipt with a replica index for each
completed request.

```bash
bash experiments/evaluation/knotmeter/cohort/launch_h100_cohort.sh \
    hf://open-athena/Marin-Snowball-67B-A2B-v0.1@adc0078a19a4383bc998fcdb43867b3360baf5f3 \
    path/to/workload.tar.zst 16 128 --arms native --routing striped
```

## Trace-local cache working set

The historical native run logged 166 hits and reused 8,758,016 out of
113,889,568 input tokens (7.7%). Its last trace's critical path spent
1,310.11 seconds inside 22 requests and 13.38 seconds waiting at the
client after predecessors finished. The vLLM critical path spent
818.49 seconds in 22 requests and 9.91 seconds waiting at the client.
The longest-input requests had a median of 31.85 seconds on native
and 13.24 seconds on vLLM.

On one copy of the exact cohort, 148 of 156 continuations shared at
least one 128-token page with the preceding prompt in the same
conversation. The median page-aligned prefix was 43,904 tokens.
Those prefixes account for 90.7% of all input tokens if every
preceding prompt stays reusable. This counts textual overlap before
cache capacity, sliding-window residency, or admission constraints.

A second native experiment sets
`--arms native --routing striped --active-traces-per-replica 12`.
Release all 128 trace trees when timing starts and allow up to 12
unfinished trees per replica to send requests. A tree retains its
slot until all its requests finish. Children inherit the tree's slot.
The existing concurrency cap still applies to the individual requests.
The 12-tree limit is a first estimate based on the 16 full-context
equivalents in each replica and the extra sequences from child branches.
Compare makespan, replica drain time, and reused prompt tokens with
unrestricted striped routing to measure the trade-off.

## Rank-local Hopper serving

Use [Marin `3ca3c1ace3`](https://github.com/marin-community/marin/commit/3ca3c1ace32309094e817464064523bfeb296a46)
for the first full-cohort rank-local measurement. Run
`--arms native --native-engine rank-local --routing striped` with the
same archive and C128 release. The [worker options](rank_local_workers.py)
pin two EP4 replicas with rank-owned KV pages, direct paged Hopper
prefill, separate KV append, 32 internal sequence slots and decode rows
per replica, and 4,096 separate sliding-window pages. The external
request cap remains 128. The run retains worker log byte offsets at
cohort release for counting prompt reuse during the timed interval.

A one-replica smoke on that engine source completed four actual long
trace requests twice with exact output lengths. The longest request
had 64,782 input and 94 output tokens. The full-cohort experiment
measures this engine with unrestricted striped routing before combining
it with a trace-window limit.

The first full rank-local attempt stopped before cohort release. Iris
provided a shared `HF_HUB_CACHE` that took precedence over the restored
bundle's `HF_HOME`. The launcher now sets both paths. A CPU check
resolved the pinned tokenizer by repository and revision offline and
matched its vocabulary and chat template against the bundle's local
snapshot.

## Dec 10, 2026 routing results

| Native engine and routing | Makespan (s) | Reused input tokens | Replica completion gap (s) |
| --- | ---: | ---: | ---: |
| Historical, hash | 1,323.489 | 8,758,016 (7.7%) | 315.84 |
| Historical, striped | 1,163.211 | 10,134,784 (8.9%) | 14.23 |
| Historical, striped with 12 active trace trees per replica | 1,003.544 | 104,182,400 (91.5%) | 20.10 |

The hash and striped measurements used the same physical worker. The
12-tree run used another eight-H100 host in the same CoreWeave region.
All runs completed the same 2,864 request IDs with the same output counts.
The 12-tree result was 24.2% shorter than the historical hash result
and 21.1% longer than compiled vLLM.

The last 48 turns of the 12-tree run took 134.89 seconds. The two longest
trace families have 29,206 and 22,559 output tokens along their critical
paths. The last four trace completions came from those two families.
They started 636 to 722 seconds into the run.

The next control adds `--trace-priority critical-path` to the historical
striped 12-tree run. It admits trees by the sum of declared output budgets
along the longest dependency path. A list-scheduling replay using measured
tree durations projects 859.1 seconds. Changes in occupancy and cache reuse
can change those durations. The priority control uses the frozen trace graph,
which is available for this replay. An online scheduler would need a path-cost
estimate from the task and its observed work.

The rank-local engine is also running with the same striped 12-tree limit
and FIFO ordering. Its source pin and worker flags are unchanged from the
unrestricted rank-local run.

## Pool the eight H100s behind one native queue

The EP8 control uses the historical engine with
`--arms native --gpus-per-native-replica 8 --routing striped --active-traces-per-replica 24 --trace-priority critical-path`.
Compare it with two EP4 replicas using 12 trees per replica and the same
critical-path priority. Both release the same C128 cohort with 24 active trace
trees, 32 full-context equivalents, and a 64-token aggregate decode-round cap.
EP8 uses one expert mesh, scheduler queue, and KV pool. Its buckets align to
eight experts. The per-call prefill caps and decode round length are unchanged.
This measures whether pooled work can reduce the drain tail enough to offset
collectives across the wider expert mesh.

The first EP8 attempt ran out of GPU memory in NCCL all-to-all during
whole-checkpoint conversion, before cohort release. The retry uses the
probe's existing layerwise loader. It converts the same BF16 weights one
transformer layer at a time and keeps the timed configuration unchanged.

## Decode occupancy with a bounded cache working set

Decode logs cover 1,528,401 emitted tokens in each of the two completed
routing controls. The striped control's median iteration emitted 390
tokens before its last 135 seconds and 128 during that interval. With
12 active trees per replica, those medians were 192 and 32. The 12-tree
run emitted only 52,840 decode tokens during its last 135 seconds.
Prefix residency reduced prefill work and moved more of the remaining
cost to low-occupancy decode. A 16-tree control can test whether a wider
window recovers occupancy while retaining most of the prefix hits.

The occupancy control uses
`--arms native --routing striped --active-traces-per-replica 16`
on the historical EP4 pair. Compare it with the measured 12-tree FIFO
control. Only the active tree limit changes. GPU placement, serving
engine, token counts, and FIFO admission order are fixed. Record
makespan, prefix reuse, and emitted tokens per decode iteration to
quantify the cost of the larger KV working set.

The first layerwise EP8 retry stopped before checkpoint conversion because
the Hugging Face Hub rate-limited public metadata requests. The launcher
now honors the server's reset delay and retries up to twice before
propagating the error. The timed engine stays unchanged.

## Rank-local results and index capacity

The rank-local engine completed the exact cohort in 1,510.263 seconds
with unrestricted striped routing and 1,036.422 seconds with a 12-tree
window. Measured prefix reuse was 6.5% and 82.4%, respectively.
The historical 12-tree run finished in 1,003.544 seconds at 91.5%
reuse. At the same emitted decode-token count, the rank-local 12-tree
run spent 1,512.81 summed replica-seconds inside decode iterations
and the historical run spent 1,703.86. These sums overlap across
replicas and are separate from cohort makespan.

The rank-local launch has 32 internal sequence slots. Its prefix
index defaults to that slot count, while the historical launch uses
128. Test `--arms native --native-engine rank-local --routing striped
--active-traces-per-replica 12 --rank-local-retained-prompts 128` to
match the historical index size. The experiment retains 8,192 full
KV pages and 4,096 separate window pages per replica. It measures
whether the index cap explains part of the prefix reuse loss.

## Critical-path result and task-family timing hints

The historical EP4 pair with a 12-tree window and declared critical-path
priority finished in 832.575 seconds at 1,839.19 output tokens/s. It ran on
the same host as the FIFO 12-tree attempt. Both reused 104,182,400 prompt
tokens. Priority reduced makespan by 17.0% and narrowed the two replica
completion gap to 1.32 seconds. It finished within 0.5% of the earlier
compiled-vLLM control on a separate host.

To test a signal available at admission for repeated task families, compute
each family's median elapsed service time from its first request to last
reply using four copies from the earlier verified FIFO run. Those estimates
ranked the five largest families in the same order as the replay's declared
critical-path budgets. The three smallest families changed order.

Use `derive_trace_cost_hints.py --copies 16 --calibration-copies 4
--namespace h100-makespan-1` with the frozen bundle and the prior FIFO
result receipt. All eight task families must appear in the generated hints.
The historical cost file SHA-256 is
`7d5e10f492b9aa22c5c52cca4e2021304eb0f6b3f2a1978df186437e529b6754`.
The paired control uses `--arms native-first --routing striped
--active-traces-per-replica 12 --trace-cost-hints <sidecar>`.
It compares against compiled vLLM on the same physical host. These
hints apply to this repeated workload. The result does not establish
priority quality for novel tasks.

The layerwise EP8 retry reached model conversion after the Hub rate limit
cleared. It still ran out of GPU memory in NCCL all-to-all during
`jit_snowball_block_from_state_dict`. No EP8 attempt reached cohort release.

## Combine wider occupancy with longest-tree-first admission

After the first 1,068 admissions, the historical 16-tree FIFO control
had reused 35,649,664 of 40,349,822 input tokens and emitted a median
249 tokens per decode iteration. The completed 12-tree control reused
91.5% of its inputs and emitted a median 192 tokens per iteration before
its last 135 seconds. The 16-tree sample is partial and has no final
makespan yet.

Test `--arms native --routing striped --active-traces-per-replica 16
--trace-priority critical-path` on the historical EP4 pair. This combines
the higher observed occupancy with the near-parity ordering and retains
the same C128 cohort. Priority uses the replay's declared budgets. The
same-host historical-cost control separately tests a task-family signal
available before admission.

## Wider admission and rank-local retention results

| Native EP4 pair | Live traces per replica | Reused input tokens | Makespan |
| --- | ---: | ---: | ---: |
| Historical FIFO | 12 | 104,182,400 (91.5%) | 1,003.544 s |
| Historical FIFO | 16 | 103,707,520 (91.1%) | 868.686 s |
| Rank-local FIFO, 32 retained prompts | 12 | 93,856,128 (82.4%) | 1,036.422 s |
| Rank-local FIFO, 128 retained prompts | 12 | 104,146,944 (91.4%) | 947.221 s |

Every run completed all 2,864 fixed request IDs with the expected
1,531,264 output tokens. The historical 16-tree configuration cut FIFO
makespan by 13.4%, with little change in reuse. It emitted a median 240
tokens per decode iteration overall and 48 in the last 135 seconds.
The trace that finished last started at 525.7 s, 120 s earlier than in
the historical 12-tree FIFO run. Ordered by the declared critical path
at the 12-tree limit, the final trace was shorter and the interval from
the 99th percentile completion to drain fell to 5.2 s from FIFO's 96.1 s.

On the rank-local worker, retaining 128 recent prompts restored 10.29M
reused tokens while keeping the 8,192 full and 4,096 window page pools.
Makespan fell by 8.6% from the default 32-prompt index. The 128-prompt
run spent 1,486.139 summed replica-seconds in decode and used the same
host as the historical 12-tree run. Its makespan was 5.6% shorter
than that historical FIFO control. The direct Hopper paged prefill path
and the rank-local KV implementation were both enabled.

The combined paired test uses the rank-local
`3ca3c1ace32309094e817464064523bfeb296a46` source, 16 live trees per
replica, 128 retained prompts, and the prior-timing hint digest above.
Pass `--arms native-first --native-engine rank-local --routing striped
--active-traces-per-replica 16 --rank-local-retained-prompts 128
--trace-cost-hints <sidecar>`. This checkout selects compiled
`marin-vllm-gpu-20261118-47a8e415bff1` for its second arm. The original
paired job used the September wheel. Evaluate the 20% makespan target
against the November wheel's measured result on the combined pair.

## Rank-local decode bucket trial

The rank-local worker uses a fixed number of query rows per expert rank
and indexes each row by its assigned sequence slot. The experimental
patch compacts rows within each rank, chooses a width from the busiest
rank, and restores the decode queue order after sampling. This keeps
each KV write with its original owner. Two-rank CPU generation matched
the reference fixture. Seven sparse EP4 CPU cases preserved owners,
positions, page destinations, and sample order.

The two-H100 synthetic model used four BF16 layers, long and sliding
attention, two KV-owning ranks, and the real GPU kernels. The smaller
buckets produced identical greedy tokens on both loads and failed the
original score tolerance (`atol=rtol=1e-4`).

| Case | Generated tokens | Full width, median | Bucketed, median | Max policy score delta |
| --- | ---: | ---: | ---: | ---: |
| Singleton | 256 | 180.1 ms | 185.0 ms | 0.001930 nats |
| Three requests with different lengths | 390 | 187.5 ms | 195.2 ms | 0.001965 nats |

Leave the measured cohort on full-width rank-local decode. To reproduce
the diagnostic, apply `rank-local-decode-buckets.patch` on
`3ca3c1ace32309094e817464064523bfeb296a46` and run
`rank_decode_bucket_smoke.py` under the pinned GPU environment on two
H100s. The runner writes the diagnostic and then applies the strict
score gate. It uses synthetic weights and tokens.

## Split-K paged decode on Hopper

The synthetic sweep used the pinned checkpoint's five KV heads, four
query groups, 128-dimensional heads, 128-token pages and a 2,048-token
sliding window. It passed the inputs through the existing rank-local
append and paged read on one H100. Each call donated the cache and
passed the updated pages into the next call, as the production decode
loop does. The first invocation took up to 0.394 s including compile.
All 30 trials matched cache writes exactly and passed the existing
dense attention tolerance. The largest attention delta was 0.000489.

| Live rows out of eight | Context and window | 16 splits | 32 splits |
| ---: | --- | ---: | ---: |
| 1 | 4,096 full | 103 µs | 101 µs |
| 2 | 65,535 full | 295 µs | 226 µs |
| 4 | 32,767 full | 219 µs | 229 µs |
| 8 | 16,383 full | 221 µs | 223 µs |
| 2 | 65,535 with 2,048 window | 93 µs | 91 µs |
| 8 | 32,767 with 2,048 window | 103 µs | 109 µs |

The 32-split choice cut two-row, near-64K full-attention kernel time by
23.4%. With more active rows, or a sliding window, 16 was comparable or
faster. Keep 16 for the cohort and use the table to select shapes for
any future adaptive split policy. This single-device kernel result
does not measure replica collectives or cohort makespan.

Run `rank_decode_splits.py` under the pinned GPU environment on one
H100 to reproduce the 4, 8, 16, 32 and 64-split sweep. It uses the
unchanged kernels at `3ca3c1ace32309094e817464064523bfeb296a46`.

## Matched November vLLM result

Both arms used the same eight H100s and the frozen cohort.

| Backend and admission | Makespan | Output tokens/s |
| --- | ---: | ---: |
| Rank-local native, 16 live traces per EP4 replica, prior-timing order | 710.042 s | 2,156.58 |
| Compiled November vLLM, C128 baseline admission | 807.632 s | 1,895.99 |

The two arms ran in sequence on one host. Both completed the same
2,864 request IDs across 128 traces and returned 1,531,264 output
tokens. The November vLLM logs confirmed `enforce_eager=False` and
`FULL_AND_PIECEWISE` CUDA graph mode. Timed makespan starts after
each arm is ready and warm.

Native used 12.1% less time and delivered 13.7% more output tokens/s.
The 20%-shorter target on this host is 646.106 s. The tuned worker
reused 90.5% of the inputs and emitted a median 256 tokens per decode
iteration. Summed replica time inside decode iterations was 1,015.781 s.
vLLM completed 90% of turns first (606.65 s versus 659.46 s).
Native's final 1% took 10.03 s, compared with 24.67 s for vLLM.

In a separate test the historical EP4 pair with declared replay path
lengths and a 16-tree window finished in 703.740 s. That result uses
the frozen replay's known dependency graph and output budgets. The
matched 710.042 s run used only earlier service time by task family
for its initial order.

The 20-tree follow-up keeps the rank-local engine, checkpoint, prompt
retention, external C128 and prior timing hints. It changes only
`--active-traces-per-replica 20`. Compare its full drain and prefix reuse
before choosing the next paired run.

The prefill batch follow-up holds admission at 16 traces per EP4 replica
with the same prior timings and prompt retention above. It uses
`--rank-local-prefill-seqs 8`, compared with the default four. The
65,536-token cap and both KV pools stay fixed.

## Admission pressure and KV reuse

The older pre-RPA worker with prior-timing priority and 12 trees reached
845.133 s against 839.784 s for the September vLLM release on its paired
host. The exact-cohort result confirms near parity with an earlier,
simpler worker. The rank-local 16-tree November pair remains the best
verified matched result.

With the rank-local worker and 20 live trees, makespan rose to 912.388 s.
It emitted a median 304 tokens per decode iteration versus 256 at 16
trees, and summed decode iteration time fell from 1,015.781 to 911.350 s.
Prefix reuse fell from 103,025,408 tokens (90.5%) to 77,687,552 (68.2%),
and the replica completion gap increased to 45.5 s.

Test the 20-tree setting with `--rank-local-kv-cache-contexts 24`. The
original trial used 16 contexts. The full pool grows from 8,192 to
12,288 pages per replica, adding 2.19 GiB per GPU across seven BF16
full-attention layers. The separate sliding-window pool remains at 4,096
pages, and the 128-prompt index and four-sequence prefill stay fixed.
The comparison tests whether the larger full pool recovers prefix
reuse while retaining the denser decode batches.

### Eight prompts per prefill

The rank-local 16-tree run with eight prompts per prefill completed in
695.119 s (2,202.88 output tokens/s), 2.1% shorter than the four-prompt
native arm. It ran on the same host as the 710.042 s vs 807.632 s
matched pair. The eight-prompt run was native-only. It would be 13.9%
shorter against the earlier vLLM measurement on that host. Its receipt
matched all 2,864 request IDs and output lengths. KV reuse was 90.7%
and summed decode iteration time was 999.13 s.

### Larger full KV cache at 20 active traces

The rank-local 20-tree run with 24 full-cache contexts completed in
654.556 s (2,339.39 output tokens/s). All 2,864 request IDs and
1,531,264 output tokens matched the fixed cohort. Prefix reuse
recovered to 103,728,000 tokens (91.1%). The summed decode iteration
time stayed at 912.228 s and median output tokens per decode
iteration reached 318. The pool restored reuse while preserving
the denser decode batches.

This native-only run used a different H100 host from the November
pair. Its makespan was 19.0% shorter than the earlier 807.632 s
control, 8.450 s above the 646.106 s target. Its throughput was
23.4% higher. The confirmatory November pair combines 24 full-cache
contexts and eight prompts per prefill at 20 live traces per replica.
It keeps the same native engine pin, prior timing hints and external
C128. Run both arms with `--arms native-first`,
`--rank-local-kv-cache-contexts 24` and `--rank-local-prefill-seqs 8`.

### Scheduling control for compiled vLLM

The matched November pairs use the default compiled vLLM admission at
external C128. An additional control keeps that wheel, checkpoint,
concurrency and cohort, and passes `--arms vllm --vllm-active-traces 40
--trace-cost-hints <sidecar>`. This applies the same prior-timing order
and the aggregate live-trace limit used by two 20-trace native replicas.
vLLM still uses its existing eight-rank routing behind a single ingress.

To independently verify a paired receipt after extraction, run
`audit_h100_cohort.py` with the restored bundle, the `agentx-makespan`
result directory, the expected cohort SHA-256, the release tag, and the
prior-timing sidecar if used. The audit reconstructs the expected turns
and checks each arm's membership, dependencies, output lengths,
makespan and configured concurrency.

## Final same-host H100 comparison

| Server | Fixed-cohort makespan | Output tokens/s |
| --- | ---: | ---: |
| Rank-local Snowball | 651.539 s | 2,350.23 |
| Compiled November vLLM | 864.362 s | 1,771.55 |

Native finished 212.823 s sooner, a 24.62% shorter makespan and
32.66% higher output throughput. Both arms ran on the same eight
H100s in one task, with external C128, the same pinned BF16 checkpoint,
and the same 2,864 turns and 1,531,264 output tokens per arm.

The native runtime is
`3ca3c1ace32309094e817464064523bfeb296a46`. It uses two EP4 replicas
with rank-local KV, direct paged prefill and separate KV append.
The fixed-cohort recipe uses prior timing by task family, 20 traces
per replica, 24 full-cache contexts, 128 retained prompts and eight
prompts per prefill. The runtime receipts show 12,288 full pages and
4,096 window pages per replica. Native reused 103,716,992 input tokens.

The vLLM logs show the November `47a8e415bff1` release, eight
data-parallel workers, `enforce_eager=False` and
`FULL_AND_PIECEWISE` CUDA graphs. An independent replay of the same
compiled wheel with a 40-trace cap and prior timing ran in 889.250 s.
That was 10.1% slower than the unbounded trace control measured
earlier on its host (807.632 s). Against that faster, separate-host
vLLM result, the final native time was 19.3% shorter.

The native run completed 90% of the turns by 582.51 s, compared with
640.26 s for vLLM. It spent 415.93 s reaching median turn completion,
compared with 310.63 s for vLLM. The tuned ordering primarily helps
the end of the cohort.

Use the pinned launcher and restore the same frozen bundle and
historical timing sidecar. Run with
`--arms native-first --native-engine rank-local --routing striped
--active-traces-per-replica 20 --rank-local-kv-cache-contexts 24
--rank-local-prefill-seqs 8 --rank-local-retained-prompts 128
--trace-cost-hints <sidecar>`. Audit the extracted pair with
`audit_h100_cohort.py` and the same bundle and sidecar.
