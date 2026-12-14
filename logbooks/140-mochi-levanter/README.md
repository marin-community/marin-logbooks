# Reproduce the fixed-work decode comparison

The harness measures completion of 16 groups of eight simultaneous requests.
It makes no training updates. Use an authorized Iris environment and a
fresh private output directory. Prompt token IDs stay in that directory.
Keep the inputs, per-request outputs and probe log probabilities private.

## Inputs

Start from the root of this research checkout. Use the root CPU environment
with the versions in `uv.lock`. GPU workers bootstrap the SkyRL production
environment from `vendor/skyrl/uv.lock`. Set the following shell variables
to authorized locations. Never pass credentials on the command line.

- `SOURCE_RUN` and `ATTEMPT` identify a completed pipelined SkyRL run.
- `OUTPUT` is a storage directory accessible to the coordinator and workers.
- `MODEL` is the Mochi SFT step 400407 vLLM export.
- `DRAFT` is the two-layer interleaved DSpark checkpoint for Mochi.
- `CLUSTER` and `MARIN_PREFIX` select a compatible deployment and same-region storage.
- `RUN` is a unique short suffix for the allocation and result files.

Run the selector on a CPU host with access to the rollout archive.

```bash
book=logbooks/140-mochi-levanter
python -m logbooks.140-mochi-levanter.decode_inputs "$SOURCE_RUN" "$ATTEMPT" "$OUTPUT"
```

Set `SHA256` to the digest on the resulting `WORK` line. The study used
`475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4`.
For a different panel, retain its digest and report it separately. The
[selector](decode_inputs.py) sorts complete groups by a hash of policy step
and prompt identifier. It picks a contiguous window that minimizes the
sum of relative errors in total tokens and count at the cap. The targets
are half the observed mean warm batch size in loss tokens and 28 capped
requests. The panel contains prompt token IDs and response lengths.

## Prepare the TP2 overlay

The [model patch](tp2.patch) applies to the Apache-2.0
[Marin vLLM fork](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/models/grugmoe.py).
Use the source file from the
[pinned wheel](https://github.com/marin-community/vllm/releases/tag/marin-vllm-gpu-20261124-36cef9c0caf3)
or the matching tree. Set `GRUGMOE` to its absolute filename.
Verify both hashes before submission. Python reads this copy only for TP2.

```bash
set -eu
echo "b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f  $GRUGMOE" | shasum -a 256 -c -
patch -o "$book/tp2_overlay/grugmoe.py" "$GRUGMOE" < "$book/tp2.patch"
echo "c7d544db1f1710f5f8ba188c5a1267f506f39aa0fd3f1a45122ae5a284777a73  $book/tp2_overlay/grugmoe.py" | shasum -a 256 -c -
```

Keep the generated model file out of Git. Include it in the Iris workspace
bundle. The [worker launcher](serve_decode.sh) checks the installed wheel
and original source. The [coordinator](decode_submit.py) checks the patched
source for TP2. The model splits Q, K, V and output projections, the
attention gate, short-convolution state and shared experts. The global
K/V split uses six logical heads even where storage has twelve.

## Run the comparison

The command reserves 16 GB200s in one NVLink domain. Run once per panel
and only after confirming batch capacity. It submits four sequential arms
with a 40-minute execution cap per arm and zero retries.

```bash
iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \
  --target-cluster "$CLUSTER" --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi fixed decode comparison on 16 GB200s" \
  --max-retries 0 --timeout 21600 --job-name "mochi-decode-grid-$RUN" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.decode_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "$DRAFT" tp1 tp2 tp1ds tp2ds
```

A failed arm stops the coordinator. Preserve its logs, diagnose the cause
and retry only remaining arms with a new suffix. Use the same baseline,
panel, model and draft for a resumed comparison. Each successful arm writes
`<arm>-<run>.json`. TP1 also saves `baseline.json` for the probes. Keep the
runtime's loopback listener, compilation and CUDA graphs enabled.

## Interpret the results

[The client](decode_worker.py) checks 32 greedy next-token positions
before timing. Each candidate needs at least 90% argmax agreement with
TP1. The mean absolute change in the reference argmax log probability
must stay at or below 0.10 and the maximum at or below 0.50. A changed
choice must fall within 0.35 of the best reference log probability.
These probes can detect large errors. They cannot validate a whole policy.

After 64 warm-up requests for 32 tokens each, the timer starts before
scheduling all 128 requests and ends at the last validated HTTP completion.
The server samples at temperature 0.7 and top-p 1 with fixed request seeds
and ignores EOS to enforce every length. The median group duration uses
the last response in each group. Report makespan, output tokens/s, group
latency and speculative accepted tokens divided by proposed tokens.
Startup, training, route recording and weight synchronization are outside
the timer. Identical lengths allow comparisons even when sampled text differs.

## Select follow-up arms

Use the same panel, model and output directory with a fresh run suffix.
A repeated `tp1` now compares against the stored probes without replacing
the reference. Select one geometry per coordinator. Replace the four arm
names at the end of the command with the chosen subset.

| GPUs | Reservation | Plain | DSpark with 2, 4 or 8 proposals | FlashInfer CUTLASS |
| --- | --- | --- | --- | --- |
| 16 | `4:GB200x4` | `tp1` | `tp1ds2 tp1ds4 tp1ds8` | `tp1cutlass` |
| 8 | `2:GB200x4` | `tp1ep8` | `tp1ep8ds2 tp1ep8ds4 tp1ep8ds8` | `tp1ep8cutlass` |

`tp1ds4` uses the same setup as the first comparison's `tp1ds`. Counters
now report accepted tokens per draft alongside the fraction of tokens
accepted. An EP8 run uses half as many GPUs with the same total requests.
Report both time and GPU-seconds. CUTLASS is an isolated serving experiment
subject to kernel support. The training publication path requires Triton.
For the second sweep, keep the original panel, probes and 16 GPUs.
Pass `tp1ds4 tp1ds2 tp1ds8` in that order with a fresh run suffix.
The coordinator verifies the draft manifest identity
`sha256:e163ef4fb50cbdfd578f1d26a27adf35b7c22e5a597a8da63b4591a2190aa468`.
The worker checks that per-position acceptance counts are nonincreasing,
sum to the accepted-token count and use the configured proposal width.
For position $i$, `through` divides its accepted count by all draft rounds.
`conditional` divides by the preceding accepted count, using all rounds
at the first position. A zero denominator yields a null conditional rate.
These are prefix survival and conditional acceptance probabilities. They
distinguish poor initial predictions from unproductive later proposals.

## Run one optional inference diagnostic

Use the same panel, TP1 baseline probes and model as above. The tree
observer requires the draft. The capacity probe can use plain decoding
or two proposals. Both use one compiled TP1 DP16 EP16 server with Triton
experts, 16 GPUs and zero retries. Use a fresh `RUN` for each allocation.
The command below starts only the tree observer, with a 2,400-second
worker limit. For capacity follow the [split instructions](#measure-steady-output-with-partial-responses).
The [coordinator](diagnostic_submit.py) and [driver](diagnostic_worker.py)
accept the private locations at invocation. Do not publish those values or
the Iris workspace. Neither diagnostic runs a learner or records expert routes.

```bash
iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \
  --target-cluster "$CLUSTER" --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi DSpark tree observer on 16 GB200s" \
  --max-retries 0 --timeout 7000 --job-name "mochi-decode-tree-$RUN" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.diagnostic_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "$DRAFT" tree
```

### Estimate the value of a second draft choice

`tree` observes a four-proposal chain. It does not implement tree decoding.
The [worker](tree_worker.py) samples verifier rows with probability 1/64,
using its own RNG. The [observer](tree_observe.py) keeps only full decode
rows with room for five emissions and valid draft IDs. It reads target
logits after temperature scaling and draft logits before scaling. It requires
the draft cache to cover the target vocabulary. The result is
`tree-tp1ds4-<run>.json`. Wait for all 16 rank reports before interpreting it.

For each reached depth, compare observed conditional acceptance with
the overlap of target and draft distributions, the sum of their pointwise
minima. Measure target mass in draft support and repeat the overlap estimate
at draft temperature multipliers 0.6, 0.8, 1, 1.2 and 1.5. The target stays
at 0.7. The prefixes came from the original chain. Multiplying the alternate
overlaps cannot predict a run under a new temperature.

The [reducer](tree_reduce.py) estimates three separate replacements of the
fourth proposal by a second choice at depth one, two or three. At the first
rejection the target residual is the normalized positive part of target
minus draft. The second proposal excludes the rejected ID. The overlap of
these two distributions gives expected recovery at that depth, following
[TreeSpark §3.3](https://arxiv.org/html/2609.22098v1#S3.SS3). Subtract one
when all four original proposals succeeded. Also compare two root choices
with a two-token chain, and a two-token chain with sibling leaves at both
depths against the original four-token chain. All contrasts use the same
four-proposal observations. They estimate tokens per round on visited
states and leave tree verification cost and later prefix changes unmeasured.
The 95% intervals resample 16 prompt groups 4,000 times. Use the
uninstrumented comparison for timing.

### Measure steady output with partial responses

For the plain TP1 capacity run use a fresh copy of this research
revision. The [capacity overlay](capacity-fine.patch) selects the fine
graph sizes from TP1 profile 03 only for plain TP1. It also checks
that removing this one setting leaves the launch arguments matching
DS2 up to its speculative configuration. Apply this patch alone in the
capacity copy. The separate [profiling patch](fine-grid.patch) affects
every arm in its copy and would also change DS2.

```bash
book=logbooks/140-mochi-levanter
git apply --check "$book/capacity-fine.patch"
git apply "$book/capacity-fine.patch"
python -B -m logbooks.140-mochi-levanter.validate_capacity
```

Run plain TP1 at 128 clients first. Review setup time and drain
before scheduling a separate 85-client job with a new two-digit
`RUN`. Set `CONFIG` to the regional Iris configuration and `JOB` to
a fresh name. No draft reads are needed on plain TP1. For a separate
DS2 trial use `tp1ds2` and a valid `DRAFT` in place of the empty argument.

```bash
WINDOW=128
iris --config "$CONFIG" job run --no-wait --enable-extra-resources \
  --reserve 4:GB200x4 --priority batch --container-profile CONTAINER_PROFILE_PRIVILEGED \
  --cpu 4 --memory 16GB --disk 64GB --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi plain TP1 serving at $WINDOW clients" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.diagnostic_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "" capacity --arm tp1 --window "$WINDOW"
```

The [schedule](capacity_plan.py) sets a deadline 1,490 seconds from
Python coordinator start. Reserve 420 seconds to drain requests and
35 seconds for the last counters. The first 1,035 seconds must cover
object checks, queue, initialization, warm-up and all admissions.
The GPU job has a 300-second scheduling cap and a separate 1,575-second
execution cap. A timeout invalidates the run. Check both terminal
states and the expected receipt. Keep the 85 and 128 loads separate
unless setup times justify `--window both`, which ramps from 85 to
128 with a single drain under the same deadline.

Each idle client requests the next item in a repeated
permutation of the 128 prompt and length pairs, shuffled once with
seed 20261214. The [driver](capacity_worker.py) starts a measurement
only after at least 120 seconds, 128 new requests and 684,645 emitted tokens
at that concurrency. It then measures the next 684,645 tokens through
the first qualifying two-second scrape. Report the actual token count,
including scrape overshoot. Following the last window, stop new
requests and let in-flight work finish. The result is
`capacity-<arm>-<run>.json`.

Before load, read three counter families for plain TP1 or six for
DS2 on all 16 engines and
reconcile exactly 2,080 generated tokens from the probes and warm-up.
The running, waiting and KV gauges use the most recent update from
each engine. They can be absent until scheduler statistics first arrive.
Require all six plain or nine DS2 metrics on all 16 engines from the first load scrape
through the drain. Treat missing values as a failed measurement.

The [metric calculation](capacity_metrics.py) divides the generation counter
delta across 16 engines by elapsed monotonic time between scrape midpoints.
[vLLM counts emitted IDs](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/metrics/stats.py#L464-L475)
before [suppressing partial HTTP outputs](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/engine/output_processor.py#L667-L716).
This charges replacement prefills and waiting inside the window. It excludes
cold startup, warm-up, settling periods and the final drain. The
complete workload count must match all HTTP completions. The driver
stops on a failed request or after 1,024 load requests.

Compare running and queued counts, peak KV use, preemptions and active
response-length bins (<2,048, 2,048–8,191, 8,192–16,383 and 16,384).
Inspect requests carried across the transition and throughput across
the four successive blocks per window. Long responses span blocks.
One fixed order cannot separate drift from the effect of concurrency.

### Check split receipts and estimate learner duty

Use local copies of the private single-window receipts. The
[reader](capacity_report.py) checks the original panel and order
fingerprints, 16 ranks, concurrency at each scrape, interval counters,
four blocks, partial responses, gauges and final drain. Supply the
128-, 85- and 192-client receipts for both total client comparisons.
A single window can also be checked independently.

```bash
python -B -m logbooks.140-mochi-levanter.capacity_report \
  "$DATA/capacity-tp1-01.json" "$DATA/capacity-tp1-02.json" "$DATA/capacity-tp1-04.json"
```

For each fleet size, hold updates 2–20 of the 64+128 control fixed.
Allow the generator to work throughout the time outside synchronization.
The wall-time floor is the larger of control time outside evaluation and
waiting, or synchronization plus generation of all trained loss tokens
at the selected useful fraction. This projects idealized duty at 100%,
90% and 80% useful output. The second projection increases synchronization
time by 25% in both the generation pause and the floor excluding wait.
The reported margin is the difference in seconds per update between the
50% duty budget and projected elapsed time. Multi-engine scaling is assumed.

### Stage the 192-client sensitivity

First apply the [plain TP1 capacity overlay](capacity-fine.patch) in
a fresh copy as above. Then apply this [additional patch](capacity-wide.patch).
It adds a single 192-client window and raises the HTTP connection limit
from 160 to 224 in both worker and CPU validator. Leave the model,
graph configuration, sampling, randomized request order, deadlines
and drain unchanged.

```bash
book=logbooks/140-mochi-levanter
git apply --check "$book/capacity-wide.patch"
git apply "$book/capacity-wide.patch"
python -B -m logbooks.140-mochi-levanter.validate_capacity
```

Use the same [split submission](#measure-steady-output-with-partial-responses)
with `WINDOW=192`, `--arm tp1`, a fresh job name and a fresh run ID
(the original used suffix `04`). Check the result alongside the
128-client receipt using the reader above. Eight engines at 192
and twelve at 128 both require 1,536 simultaneous requests. Twelve
engines at 192 would require 2,304. Both counts exceed the current
1,024-slot limit.

### Check locally

Use the CPU environment with Torch and loopback access. Set `REJECTION`
to the local copy of the [pinned rejection sampler](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py).
The validator verifies its digest before exercising the chunking routine.
Neither check submits a job or reads the archived panel.

```bash
python -m logbooks.140-mochi-levanter.validate_tree "$REJECTION"
python -m logbooks.140-mochi-levanter.validate_capacity
```

## Select a profiler, plain EP8 or frozen validation run

These are separate opt-in diagnostics. Use the private inputs from
[Inputs](#inputs), a new two-digit `RUN` and a fresh job name per command.
Use one arm per submission. The controller needs access to every required
manifest and the original panel. Retain compilation, CUDA graphs and the
pinned wheel. For a regional submission set `CONFIG` to that controller's
Iris configuration. The regional profile and validation commands omit
the hub's cluster selection.

### Profile TP1 or TP2

Use `ARM=tp1` or `ARM=tp2`. For TP2 first
[prepare the overlay](#prepare-the-tp2-overlay). This measures ordinary
decode on EP16. It uses neither draft weights nor a learner. The parent
timeout is 1,660 seconds. The [GPU child](profile_submit.py) sets its
own 2,400-second limit. Check both terminal states.

```bash
iris --config "$CONFIG" job run --no-wait --enable-extra-resources --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi ten-step decode profile $ARM on EP16" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.profile_submit "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "$ARM"
```

After 64 warm-up requests of 32 tokens, the [worker](profile_worker.py)
issues 128 concurrent requests of 320 tokens. Each rank independently
triggers the [profiler](profile_hooks.py) after a streak of 128 pure
decode schedules. The [reducer](profile_math.py) requires ten CPU forward
annotations. It counts GPU copies separately and uses CPU sampler
annotations to identify host launches. It trims two steps at each
end, separates overlapping kernel families and
checks graph launch and sampler correlations. Require all 16 EP ranks
and 16 or eight DP scheduler ranks for TP1 or TP2. Profile windows
can differ across ranks. Inspect uninstrumented cadence alongside
kernel times. Traces are temporary. Keep the four aggregate reports
`profile-<arm>-<run>-<host>.json` in the private output directory.
Set `DATA` to a local directory containing those receipts. Run the
[rank-wise checker](profile_report.py) from the research checkout.

```bash
python -B -m logbooks.140-mochi-levanter.profile_report "$ARM" "$SHA256" \
  "$DATA"/profile-"$ARM"-"$RUN"-[0-3].json
```

Report medians across worker ranks separately from unprofiled
forward-to-forward intervals. Large idle gaps can dominate the sum
of window durations even when unprofiled cadence is steady. The
rank-wise checker also counts active requests and graph dispatch sizes
across the ten recorded calls. Active time is the union of all device
activity in the six interior steps. Family times use disjoint intervals.
Kernel name matches use the retained list of 24 entries on each rank.
These are partial, inclusive times and can overlap.

### Profile the fine TP1 capture grid

Use a fresh copy of this research revision exclusively for this run.
The [one-line patch](fine-grid.patch) changes the graph capture sizes
to every integer from 1 through 16 and every eighth size from 24 through
256. Apply it in that copy only. Do not use the resulting worker for
baseline profiles, fixed-work decoding or any other comparison.
Use the same regional controller, data and model as the TP1 baseline
above, with a fresh `JOB` and two-digit `RUN`. The original was TP1 03.

```bash
book=logbooks/140-mochi-levanter
git apply --check "$book/fine-grid.patch"
git apply "$book/fine-grid.patch"
python -B -m logbooks.140-mochi-levanter.validate_profile
iris --config "$CONFIG" job run --no-wait --enable-extra-resources --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi TP1 EP16 ten-step decode profile with fine graph sizes" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.profile_submit "$RUN" "$OUTPUT" "$SHA256" "$MODEL" tp1
```

Verify the chosen graph sizes and the same panel, rank, sampler and
replay checks with `profile_report` as above. Compare unprofiled
intervals first. Finer capture sizes can still pad requests to a
shared shape across data-parallel ranks.

### Plain EP8

Use [the fixed-work command](#run-the-comparison) with the
`2:GB200x4` reservation, a fresh suffix and the existing TP1
`baseline.json`. Replace the Python invocation with the following.
The empty positional draft argument requires no draft storage access
on an ordinary arm. The [coordinator](decode_submit.py) reads the draft
manifest only when the selected arms include speculation. The plain
`tp1ep8` arm uses 0.97 GPU memory utilization to leave room for a
262,144-token context. All other fixed-work arms retain 0.90.

```bash
python -m logbooks.140-mochi-levanter.decode_submit "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "" tp1ep8
```

### Screen DSpark scores and routes on a frozen policy

Use the original panel fingerprint. The [coordinator](validation/decode_submit.py)
checks both model identities before submitting the worker. Confirm read
access to the draft manifest from the chosen controller. The parent timeout
is 7,000 seconds including placement. The child sets its own 2,800-second limit.

```bash
iris --config "$CONFIG" job run --no-wait --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi frozen DSpark and plain score and route validation" \
  --max-retries 0 --timeout 7000 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- bash -c 'export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:${PYTHONPATH:-}"
  exec python -m logbooks.140-mochi-levanter.validation.decode_submit "$@"' \
  validation "$RUN" "$OUTPUT" "$MODEL" "$DRAFT"
```

The [worker](validation/decode_worker.py) runs DSpark with four proposals
and then plain TP1 on the same 16 GPUs. It uses eight seeds per prompt
across 16 short contexts with at most 128 generated tokens per draw.
Plain V2 replays observed completions by teacher forcing. The teacher
first checks the shortest and longest combined sequences, then replays
the rest with four concurrent requests over fresh connections. It requests
routes from the last prompt position, including all action predictors and
one following position. The sampler screen is logged before replay. The
[scheduler](validation/val_scheduler.py) records widths before and after
stop handling for alignment checks. Inspect `validate-<run>.json` against
the predeclared [score, route and calibration checks](validation/val_checks.py).
A successful worker can still fail the coordinator checks. This diagnostic
cannot test weight publication, learning or long-context throughput.

In run 05 one host passed the version check and failed the GrugMoE source
hash check. Each host now installs its own locked ARM wheel once and
checks the private paths and all 14 source hashes before each engine starts.
Require a successful `VLLM_PIN` for both arms on each host. The offline
wheel test includes a deliberate hash rejection.

The first-token screen failed on both arms in run 04, before the first
draft proposal. Inspect `prefill_diagnostic` in fresh reports for the same
prompt across seeds and engines. The [comparison](validation/prefill.py)
uses existing responses and keeps the original gates. It holds the sampled
token and teacher alternative fixed, compares log odds in raw logit units
and counts missing pairs. Compare the gap between generation and teacher
with variation across repeated generation and repeated teacher calls.
A large gap with tight repeats motivates isolating prefill shape and batch
size. The repeats overlap and missing pairs may bias the comparison.
The conditional probability change covers only the selected pair.

### Offline checks

Run from the research branch root with the CPU test environment and Torch.
These commands need no panel, model or Iris job.

```bash
python -m logbooks.140-mochi-levanter.validate_profile
UV_OFFLINE=1 python -B -m logbooks.140-mochi-levanter.validation.validate_private_vllm
PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:${PYTHONPATH:-}" \
  python -m pytest -q -n 0 logbooks/140-mochi-levanter/validation/{validate_cpu,prefill_cpu}.py
```

## Estimate group occupancy and draft overlap offline

Use the original private `panel.json` or its length-only projection, an
ordered JSON array of objects with integer `prompt_length` and eight
`lengths` in the original order. Set `PANEL` to that local file and
`DATA` to a private directory of already collected summaries. The
[analysis](length_budget.py) checks the archived length fingerprint.
It accepts one or more fixed-work summaries in the order to report.
For the optional tree analysis, place the matching four
`tree-tp1ds4-01-host-<i>.json` files next to the tree receipt.

```bash
python -B -m logbooks.140-mochi-levanter.length_budget "$PANEL" \
  "$DATA/tp1-01.json" "$DATA/tp1ds2-02.json" "$DATA/tp1ds4-02.json" "$DATA/tp1ds8-02.json" \
  --tree "$DATA/tree-tp1ds4-01.json"
```

The script multiplies request and group service times by the arrival
rate needed for 32 groups of eight per update at 50% learner duty.
It reserves the control's mean synchronization time in every interval.
The source data are elapsed times from one common dispatch start on
one engine, including queuing, prefill and the eventual drain. The
calculation assumes those times would persist under replenishment.

The tree analysis uses the same sampled four-proposal rounds as the
[original observer](tree_observe.py). After retaining two primary
proposals, compare extending the chain with adding a second root choice.
Resample whole prompt groups in each of 4,000 paired bootstrap draws.
Classify each group by whether none, some or all responses have length
16,384. Overlap is measured at the first proposal of each sampled round.
The observer did not retain within-response position bins.

## Screen deterministic suffix lookup on CPU

Use the same `SOURCE_RUN` and `ATTEMPT` as for the original panel.
Set `BUCKET_PREFIX` to the authorized in-region S3 bucket prefix with
a trailing slash and `CONFIG` to the regional Iris configuration. This
[CPU job](lookup_diagnostic.py) reads archived responses. It needs no
model, draft access, GPU reservation or output storage. Choose a fresh
`JOB`. Use the same zero-preemption-retry submitter as for the decode jobs.

```bash
iris --config "$CONFIG" job run --no-wait --enable-extra-resources \
  --priority batch --cpu 4 --memory 16GB --disk 48GB --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi offline CPU suffix lookup on archived training responses" \
  --max-retries 0 --timeout 1200 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -B -m logbooks.140-mochi-levanter.lookup_diagnostic \
  "$SOURCE_RUN" "$ATTEMPT" "$BUCKET_PREFIX"
```

The archive reader uses the same group ordering and window as the panel
selector and verifies the original prompt and response-length fingerprint.
It caps packed inputs at 2 GiB. The [simulator](lookup_simulate.py)
uses one ordinary first draw. It matches the longest suffix of two to
four tokens with a known continuation in the same prefix. Tie choices
are earliest, latest, or latest with last-token fill. The last rule
also fills on misses. See the upstream [search](https://github.com/vllm-project/vllm/blob/819852df6bffb873304c421f7091b7f8133fa87b/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L69-L85)
and [fill](https://github.com/vllm-project/vllm/blob/819852df6bffb873304c421f7091b7f8133fa87b/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L124-L148)
rules. At each round consume the matching prefix, then the archived
correction or bonus if the path continues. Clip at the recorded end.
No token from another trajectory enters the search.

Store the 36 JSON objects following `LOOKUP_RESULT` as a private JSON
array at `LOOKUP`. Run the local oracle and
[aggregate checker](lookup_analysis.py) against the independent DS2
fixed-work timing receipt. Neither command reads the training archive.

```bash
python -B -m logbooks.140-mochi-levanter.validate_lookup
python -B -m logbooks.140-mochi-levanter.lookup_analysis "$LOOKUP" "$DATA/tp1ds2-02.json"
```

The checker reconciles the capped and other counts for each variant and
width, including misses and terminal hits. The DS2 proxy adds one target
token to the mean accepted draft count per verification round. The ratio
of simulated tokens per round to this proxy is the relative round cost
needed for equal throughput under comparable batching. The two workloads
share prompts and lengths. The realized responses can differ.

## Estimate expert matrices touched in one decode step

Use the [frozen CP4 inputs](cp4/README.md#stage-and-inspect-without-submitting)
and an authorized in-region CPU job. Set `CONFIG` to the regional Iris
configuration, `JOB` to a fresh name and `CAPTURE` to the verified
archive URI. Use the same zero-preemption-retry submitter as above.

```bash
iris --config "$CONFIG" job run --no-wait --enable-extra-resources \
  --priority batch --cpu 4 --memory 16GB --disk 48GB --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi recorded-route expert footprint on CPU" \
  --max-retries 0 --timeout 600 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -B -m logbooks.140-mochi-levanter.expert_occupancy --capture "$CAPTURE"
```

The [probe](expert_occupancy.py) checks the archive digest, shape, dtype,
range and distinct top-eight assignments. For each client count it samples
256 batches of independent windows with replacement, seed 20261214.
The same starts serve all four widths, so the final eight tokens in
each response cannot be starting points. The output counts each
layer-expert pair once per batch, then partitions experts contiguously
among ranks. To check the private JSON array of 40 `FOOTPRINT` objects
without reading the original archive, use the following command.

```bash
python -B -m logbooks.140-mochi-levanter.expert_occupancy --results "$FOOTPRINT"
```

Report both the mean rank footprint and the mean across draws of the
busiest rank. Compare 128 clients on EP16 with 64 per engine for two
EP8 engines sharing the same total slots. The latter reuses the
single-engine estimate. No two-engine scheduling is simulated.

## Replay receiver byte checks on one host

This isolated diagnostic compares the exact 16 MiB chunked byte
reduction, an int32 chunk reduction into an int64 total, and a fused
Triton counter. Four GB200s reuse one receiver's transfer order from the
**64+128** plan. Rank zero sends synthetic tensors in broadcast trials.
The other three ranks compare each incoming tensor with a local copy.
The local trials compare on all four GPUs without communication.

The [source overlay](verify-bytes.patch) restores the four original files
in a clean archive of [the integration
revision](https://github.com/marin-community/marin/commit/8f189baff881ecf6d9644a0920237564ed6d964a).
Set `KIT` to the absolute directory containing this README and work
from a Marin clone containing that revision. Use a CPU environment with
the integration dependencies and PyTorch (2.14.0 in the shape check).
The generated `transfers.json` goes into the workspace bundle only.
The [CLI overlay](cp4/submitter.patch) sets zero preemption retries
outside that bundle. The following steps are local.

```bash
set -euo pipefail
BASE=8f189baff881ecf6d9644a0920237564ed6d964a
STAGE=$(mktemp -d)
mkdir "$STAGE"/{source,submitter}
git archive "$BASE" | tar -x -C "$STAGE/source"
cd "$STAGE/source"
git apply "$KIT/verify-bytes.patch"
cp -R lib/iris/src/iris "$STAGE/submitter/"
(cd "$STAGE/submitter" && patch -p1 < "$KIT/cp4/submitter.patch")
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/vendor/skyrl:$PWD/vendor/skyrl/skyrl-train:$(echo "$PWD"/lib/*/src | tr ' ' ':')"
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=64 python -B build_shapes.py
echo "47da22f4a59a27427989ce5f1eb2942580dd89ca7d7b707c1cc7d7a5f27b273b  transfers.json" | shasum -a 256 -c -
OMP_NUM_THREADS=1 python -B - <<'PY'
import torch
import compare_bytes as bench
assert len(bench.shapes()) == 3734
bench.verify(torch.device("cpu"), [bench.baseline, bench.chunk32])
PY
```

Only this next block allocates GPUs. Use a fresh `JOB` in a compatible
regional deployment. The coordinator timeout is 1,140 seconds. The child
has a 150-second scheduling limit and 780-second execution limit.
Do not disable Python assertions. Both jobs must succeed.

```bash
: "${JOB:?set a fresh name}"
PYTHONPATH="$STAGE/submitter:$PYTHONPATH" iris --config lib/iris/config/cw-us-east-08a.yaml \
  job run --no-wait --enable-extra-resources --reserve 1:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi exact receiver verification over synthetic one-host broadcasts, no model" \
  --max-retries 0 --timeout 1140 --job-name "$JOB" -e GIT_COMMIT "$BASE" -- python -m compare_submit
```

Require `BYTE_FAULTS_VERIFIED 92507013120 3734` and seven `VERIFY_BENCH`
rows. The corruption check changes the last value in each local tensor.
The harness also exercises unaligned views and counters starting above
2³². It warms each arm once and rotates order for six local and eight
broadcast rounds. Each sample is the slowest synchronized rank time.
Peak incremental allocator bytes use the maximum across ranks and trials.
The broadcast-only reference includes wire casts and loop overhead.
Its time cannot simply be subtracted to recover verifier cost because
communication and comparison may overlap. This test omits real weights,
the trainer, cross-host traffic, replica checks and pause/resume.

## Audit an online 64+192 run against the 64+128 control

Use [the receipt checker](audit_duty.py) with a completed 20-update
[Mochi qualification](https://github.com/marin-community/marin/blob/8f189baff881ecf6d9644a0920237564ed6d964a/experiments/post_training/mochi_levanter/qualification.py).
It extends [the warm-step calculation](warm_steps.py). Use the CPU
environment from this archive, in its root, with read-only access to
both runs' native launch directories and FineStore exports. Keep locations,
telemetry and outputs private. Each root must identify the run directory
containing `resolved-launch.yaml`. Get each full GPU child job ID and
the candidate attempt ID from the original submissions. Check the Iris
coordinator and GPU job succeeded separately.

```bash
python -B -m logbooks.140-mochi-levanter.audit_duty \
  --control "$CONTROL_ROOT" a90adef5b8cf "$CONTROL_CHILD" \
  --candidate "$CANDIDATE_ROOT" "$CANDIDATE_ATTEMPT" "$CANDIDATE_CHILD"
```

Omit `--candidate` and its arguments to audit just the control.
The reader checks the successful terminal receipt, run, GPU job,
coordinator, selected attempt and each metric's writer. It accepts
fresh runs with step zero and exactly 20 updates, 32 groups of eight,
one applied update per step and no skipped updates. It checks the
245,760 prompt and 16,384 generation limits, seed, matching model
and training input identities, policy ages, finite loss and gradient,
zero expert drops, complete replay and positive verified sync timers.
The original workload has unmasked responses. Its consumed, trained
and replayed response counts must agree, with zero sentinel fraction.
A multi-turn or masked workload needs its own count contract.

Check the reported admission settings and score-centering mode before
interpreting differences. The control used full batches, 128 groups
in flight, age limit three and no score centering. Compare the launch
manifests for any other changes, including decoder, learner and source.
A null commit or tree requires an external source manifest. Retain
authorized inputs before expiry. The digest covers the 28 selected
numeric fields on steps 1–20 plus `timing/eval_drain` at 10 and 20.
Values are normalized to floats and hashed as a compact JSON array
sorted by field name. A digest cannot reconstruct expired data.

The launch allocation and policy placement must agree with the GPU
counts recorded on every step. Check eight versus twelve TP1 DP16 EP16
engines and 128 versus 192 vLLM DP reports. These reports count
[engine snapshots](https://github.com/marin-community/marin/blob/8f189baff881ecf6d9644a0920237564ed6d964a/vendor/skyrl/skyrl-train/skyrl_train/inference_observability.py).
Confirm physical host placement, NVLink domains and learner rank
membership in the scheduler and startup logs.

The primary wall time sums `timing/step` minus
`timing/step_wall/evaluation` over steps 2–20. Compilation during this
window counts. Duty divides summed `policy/update_seconds` by that time.
The margin to 50% in seconds is twice update time minus primary wall.
A negative value is a deficit. Learner speed divides nonpadding input
tokens by update time. Trained tokens per GPU-hour use the loss-token
count, primary wall and all 192 or 256 GPUs. Installation and verification
are nested in sync. Compilation and the update are nested in training.
Do not add those nested costs twice. Inspect both the learner speed
change and the duty change. No slowdown tolerance is assumed.

Report both duty windows against the 50% goal. SkyRL finishes
in-flight training rollouts inside evaluation. The `including_drain`
window restores that time at steps 10 and 20. It has its own duty,
margin, trained tokens/s and trained tokens per GPU-hour. Compare the
two duty changes in percentage points. A run that reaches 50% only
when drain is excluded still loses training time at evaluation.
The full in-step window already contains the drain.

For a separate internal-gap estimate pass `--windows FILE`
with private Finelog JSONL from both children. Select
`async_phase_window` events for `rollout_wait` with fields `job_id`,
`execution_uid`, `phase`, `step` and `t0` (started Unix milliseconds).
Require one execution and one wait start at each update. Adjacent starts
minus the preceding step duration estimate the 18 gaps within steps
2–20. Wait starts follow step entry, so small negative differences are
possible. Without events, gaps remain unknown. None of these denominators
includes initial evaluation, step one or teardown.

Check held-out performance separately on matched tasks, digests, families,
grading and decoding at steps 0, 10 and 20. The checker verifies evaluation
timing only. The online learner rate depends on rollout lengths and packing.
Use matched full-context replay for the 145,000 input-token/s target.

## Estimate speculative decoding budgets

Use the [round model](speculator_budget.py) from this archive's root with
a private directory containing `tp1-01.json`, `tp1ds{2,4,8}-02.json` and
`capacity-tp1-{02,01,04}.json`. Those suffixes correspond to 85, 128 and
192 concurrent clients. The last three files use the fine graph grid.

```bash
python -B -m logbooks.140-mochi-levanter.speculator_budget "$RECEIPTS"
```

The script reconciles fixed-panel counters and uses the [capacity
checks](capacity_report.py) on the three plain TP1 windows. For two
draft tokens, let `a` be first-token acceptance per request-round and
`b` second-token acceptance conditional on the first. The modeled yield
is `1 + a × (1 + b)`. Each request-round is one sequence's draft attempt.
A single batched engine iteration can serve many such attempts.

The cost ratio divides plain fixed-panel output tokens/s by DS2
request-rounds/s on the same fixed work. It includes prefill and drain
and is not a measurement of kernel time or sustained cost. To reach
50% update duty, each of twelve equal replicas must supply
`trained / (12 × (2 × update_seconds − sync_seconds))` useful tokens/s.
The calculation holds the control's training and synchronization
durations fixed and assumes sync fully pauses generation.

For each useful fraction, divide required output by measured plain
capacity. Multiplying that ratio by an assumed relative round cost
gives the required DS2 yield. The script evaluates costs of 1.20,
the fixed-panel proxy and 1.50. It solves for the same additive lift
in both conditional probabilities, each clipped at one. A null lift
means that even three tokens per round cannot meet the requirement.
Zero means the observed yield suffices under the assumptions. The
width-four and width-eight comparisons hold *each width's own* measured
rounds/s fixed when estimating the yield needed to tie DS2.

## Compare verified publication on live weights

Use [the exact overlay](verify-live-01.patch) on the integration base
below. It is isolated to this diagnostic. It fixes the launch timeout
and comparison schedule across 24 versions and disables preemption
retries. Never promote the patched workspace into a training run.
Use an authorized deployment with the step-400407 export, a matching
CPU environment and a same-region private `MARIN_PREFIX`. Set `KIT`
to the absolute directory containing this guide and `VERSION` to a
fresh version. Run the preparation in Bash from a Marin clone.

```bash
set -euo pipefail
umask 077
: "${VERSION:?set a fresh version}" "${MARIN_PREFIX:?set an authorized study prefix}"
BASE=8f189baff881ecf6d9644a0920237564ed6d964a
STAGE=$(mktemp -d)
mkdir "$STAGE"/{source,submitter}
git archive "$BASE" | tar -x -C "$STAGE/source"
cd "$STAGE/source"
echo "a15aa930a3cd406990abda61d36ae5a901d6a44ec84189e6ee7400eb5dbeee8c  $KIT/verify-live-01.patch" | shasum -a 256 -c -
git apply --check "$KIT/verify-live-01.patch"
git apply "$KIT/verify-live-01.patch"
cp -R lib/iris/src/iris "$STAGE/submitter/"
(cd "$STAGE/submitter" && patch -p1 < "$KIT/cp4/submitter.patch")
(
  export PYTHONPATH="$PWD:$PWD/vendor/skyrl:$PWD/vendor/skyrl/skyrl-train:$(echo "$PWD"/lib/*/src | tr ' ' ':')"
  JAX_PLATFORMS=cpu python -B -m experiments.post_training.mochi_levanter.launch \
    --mode publication --version "$VERSION" > "$STAGE/plan.txt"
)
```

Inspect the plan privately. Require eight hosts with four policy
hosts and one TP1 DP16 EP16 inference group, verification enabled
and zero retries. Only the next block submits work. Use a fresh
`JOB` name. The historical submission used the regional controller
directly, parent timeout 1,660 seconds and child execution setting
1,460 seconds. The submitter overlay controls parent preemption retries.

```bash
: "${JOB:?set a fresh job name}"
PYTHONPATH="$STAGE/submitter" iris --config lib/iris/config/cw-us-east-08a.yaml \
  job run --no-wait --enable-extra-resources --reserve 8:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi step 400407 verified publication comparison stock count_nonzero and fused 16+16 GB200" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$BASE" \
  -- bash -ec '
    umask 077
    python -m experiments.post_training.mochi_levanter.launch --mode publication --version "$1" > /tmp/pub-plan
    exec python -m experiments.post_training.mochi_levanter.launch --mode publication --version "$1" --run
  ' bash "$VERSION"
```

Record both terminal states. A local measurement can be written before
teardown. Keep receipts, canary outputs and logs private. Before any install
the harness checks the independently loaded export. The three arms compare
installed and replayed wire bytes using the original chunk sum, chunked
`torch.count_nonzero` or a fused Triton reduction. The PyTorch arm differs
from the one-host int32 experiment. Each new version swaps two output
rows back and forth. Pause timing covers pause, install, replay verification
and resume. The swap and subsequent greedy and sampled probes are outside
that timer. This run exercises publication without optimizer steps,
rollout scheduling or background training traffic.

### Audit completed publication receipts

Use the [publication checker](audit_install.py) on a private local copy
of the attempt's `publication.json`. The default SHA-256 pins the original
receipt for attempt `a7ca0092b072`, version `2026.12.14.1`. For a separate
repeat pass `--sha256` with its independently recorded digest.

```bash
python -B "$KIT/audit_install.py" "$RECEIPT"
```

Keep Python assertions enabled. The checker validates the export, device
and byte schedule, version ordering, timing boundaries and all 24 sets
of canary results. It excludes versions 0–5 from the warm medians.
Versions 6–23 form six consecutive three-version blocks. Each block
has one measurement per arm and all six orders appear once. A win is
a shorter time in the same block. The reported relative reduction
compares the two marginal medians. The median of the six paired
differences can differ.

The replay protocol rejects mismatches at runtime. The checker cannot
reconstruct parameter values from the receipt. Verify successful job
termination separately because the harness writes before communicator
shutdown. Preserve the receipt privately before retention expires.

## Measure HTTP capacity with full routes and sampled scores

Use the [route overlay](capacity-routes.patch) on a fresh archive after
[the fine grid](capacity-fine.patch) and [192-client patch](capacity-wide.patch).
The launch uses one TP1 DP16 EP16 engine on four GB200x4 hosts with the
same 192 clients, forced lengths, tape order, graph sizes and time
limits as run 04. The archive version accepts explicit private paths and
uses the shared diagnostic launcher. The historical source manifest
SHA-256 was `7b1161451900925344a21f789764bffb4a99a55347b52ed1d8d55a2557adad5f`.
The portable patch has its own checksum below.

Run these preparation steps in Bash at the root of a research checkout
containing the route overlay. Use its installed CPU environment. The
first loopback uses the original fake endpoint without routes. Run it
**before** the final patch. After the final patch use `validate_actions`
instead. That test runs the counter checks and a dedicated loopback
with valid and corrupted token IDs, scores and routes up to 16,384
generated tokens. It requires neither a GPU nor storage access.

```bash
set -euo pipefail
BOOK_REF=$(git rev-parse HEAD)
book=logbooks/140-mochi-levanter
STAGE=$(mktemp -d)
mkdir "$STAGE"/{source,submitter}
git archive "$BOOK_REF" | tar -x -C "$STAGE/source"
cd "$STAGE/source"
cp -R lib/iris/src/iris "$STAGE/submitter/"
patch -d "$STAGE/submitter" -p1 < "$book/cp4/submitter.patch"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:$PWD/vendor/skyrl:$PWD:$(echo "$PWD"/lib/*/src | tr ' ' ':')"
git apply "$book/capacity-fine.patch"
git apply "$book/capacity-wide.patch"
python -B -m logbooks.140-mochi-levanter.validate_capacity
echo "8f8a2aa138a41256ddabbf50689aa8faac9360ad9cbcfd7a07431270c3b84c8d  $book/capacity-routes.patch" | shasum -a 256 -c -
echo "a9159c1ae6a5eabf413d6b5cb91e4dd10490b73da13dc4a4bc7b9158975e6f95  vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/routed_experts.py" | shasum -a 256 -c -
git apply --check "$book/capacity-routes.patch"
git apply "$book/capacity-routes.patch"
python -B -m logbooks.140-mochi-levanter.validate_actions
```

The next block reserves GPUs. Use a fresh `JOB` and two-digit `RUN`
(the original used `05`). Use the same authorized `OUTPUT` containing
the original private `panel.json` and `baseline.json`, step-400407
`MODEL` and same-region `MARIN_PREFIX` described in [Inputs](#inputs).
The job uses the 08a regional controller directly, batch priority,
zero retries, one NVLink domain and the split measurement's deadlines.
Leave the draft argument empty.

```bash
: "${JOB:?fresh job}" "${RUN:?fresh suffix}" "${OUTPUT:?panel directory}" "${MODEL:?step 400407}" "${MARIN_PREFIX:?study root}"
SHA256=475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4
PYTHONPATH="$STAGE/submitter:$PYTHONPATH" iris --config lib/iris/config/cw-us-east-08a.yaml \
  job run --no-wait --enable-extra-resources --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi TP1 EP16 capacity at 192 clients with full routes and processed scores" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$BOOK_REF" \
  -- python -m logbooks.140-mochi-levanter.diagnostic_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "" capacity --arm tp1 --window 192
```

Require both jobs to succeed. The server checks vLLM `36cef9c0caf3`,
the GrugMoE module and the completion endpoint source. It returns token
IDs, processed log probabilities and routed experts. Load requests use
`logprobs=0` for the sampled score. The initial reference probes use
five alternatives. JSON decoding and validation run on threads.
For every response the client checks the echoed prompt IDs, action
count, token labels, finite scores and agreement with each token's
returned score entry. It expects one route row for every prompt and
generated position except the last, then checks the prediction positions
starting at the last prompt token. Each action must have 48 layers with
eight distinct integer expert IDs per layer in the range 0–383.

The coordinator requires `capture=processed_logprobs_0_full_routes`,
`checked_actions` equal to the full generation count and
`verified_requests` equal to all load starts, including the drain.
Keep the partial-output timing boundaries from the plain TP1 protocol.
The measured path includes serving, HTTP and client checks. It omits
Ray transfer, training and rollout scheduling. Passing the structural
checks cannot establish numerical parity or learner duty.

## Reconcile generation and evaluation drain

[The analysis](generation_balance.py) reads the two frozen 64+128
attempts. Use this archive's CPU environment and put its `finelog`
command on `PATH`. With read-only access to the original native
run roots and regional telemetry, check the schema first. The two
pinned attempts have distinct time bounds and final sync events.
Do not substitute another attempt after data expire.

```bash
finelog namespaces cw-us-east-08a
finelog schema cw-us-east-08a telemetry_v1.marinskyrl
python -B -m logbooks.140-mochi-levanter.generation_balance control --root "$CONTROL_ROOT"
python -B -m logbooks.140-mochi-levanter.generation_balance sc8 --root "$SC8_ROOT"
```

For private archived extracts, use `--saved "$DATA"` in place of
`--root`. The analysis reads `generation-{control,sc8}.json`
(selected FineStore metrics by step), `generation-counters.jsonl`
and `generation-sc8-counters.jsonl` (attempt counters),
`generation-{control,sc8}-drain.jsonl` (guarded windows), and
`sc-windows.jsonl` (phase events). The saved step extracts were
checked for metric writer identity at export and pinned by digest.
Keep all raw inputs local.

The embedded SQL groups cumulative vLLM samples by cluster,
execution, process, counter name and full label set. It orders samples
by timestamp and sequence, rejecting resets. The first observation plus
subsequent changes counts generation visible through the last sample.
The separate final window counts only changes between observations
inside the interval. The first and last observations can differ in
time across reporters. A missing initial zero is compatible with these
cumulative counters. Unreported final increments remain unknown.

For the whole attempt compare all trained loss tokens to observed
generation after subtracting evaluation responses at 0, 10 and 20.
For duty use only updates 2–20. Report in-step wall time excluding
evaluation, that same time plus the measured pre-evaluation drain,
and full in-step time. The drain is already inside evaluation. Do
not add it to the full step timer again. The output does not identify
individual requests or determine how much generation could be removed.

### Check the HTTP route receipts

Use the [two-receipt checker](check_routes.py) at the root of this
archive. It needs the private JSON files from runs 04 and 05. It
operates offline without the launch patches.

```bash
python -B -m logbooks.140-mochi-levanter.check_routes \
  "$DATA/capacity-tp1-04.json" "$DATA/capacity-tp1-05.json"
```

The checker pins both digests and runs the [capacity checks](capacity_report.py)
separately because the two windows have the same concurrency. It reconciles
verified action and request counts with all completed traffic through drain.
The original client checked the scores and routes at request time. These
aggregate receipts cannot reconstruct the payloads or verify numerical
agreement. The reported change is a ratio of single-window rates.
The twelve-engine sensitivity uses the original warm learner timing
with the entire evaluation interval and its rollout drain excluded.
The `duty` outputs are fractions. Multiply by 100 to obtain percentages.

## Identify completed groups that could never train

Use the [group analysis](drain_groups.py) in the same CPU environment and
with the same original run roots as the [counter analysis](#reconcile-generation-and-evaluation-drain).
Keep both attempts and the regional Finelog data accessible. Check the
`telemetry_v1.marinskyrl` schema before querying. Run from the archive root.

```bash
python -B -m logbooks.140-mochi-levanter.drain_groups control --root "$CONTROL_ROOT"
python -B -m logbooks.140-mochi-levanter.drain_groups sc8 --root "$SC8_ROOT"
```

For each update, subtract the minimum group age from the update number
to find its latest consumed lease. Each successful training call leased
after the maximum of those values returned responses that never entered
an update in that attempt. The reader checks the original event digests,
including the known gap in control batch 18. Counts describe the calls
that were recorded. A group active across a sync can contain tokens from
both sides of that sync. Its full response length cannot measure the
tokens generated during drain.

## Compare BF16 and block FP8 for generation

Follow the [scored capacity setup](#measure-http-capacity-with-full-routes-and-sampled-scores)
through its three overlays and loopback check. From the staged root
apply the [precision overlay](capacity-precision.patch) last.

```bash
git apply "$book/capacity-precision.patch"
python -B -m logbooks.140-mochi-levanter.validate_actions
python -B -m logbooks.140-mochi-levanter.validate_precision
```

Use the same Iris command, changing the description, job name and
two-digit run suffix per arm. Replace the final arguments after
`"$MODEL"` with the following. Set `ARM` to `tp1` for BF16 and
`tp1fp8` for the mixed run. Set `BUILD` to the aarch64 directory
containing the manifest in the [published Mochi profile](https://github.com/marin-community/marin-logbooks/blob/d8cff0b2f466537cca45863dabdc7cba4305f67f/logbooks/57-inference-perfmax/analysis/da6-fp8-confirm-01a1f7c4/mochi-fp8-c64.yaml).
The worker reads the wheel from that directory and verifies its SHA-256
before installation into the job's temporary serving environment.

```bash
"" capacity --arm "$ARM" --window 192 --build "$BUILD"
```

Both arms run vLLM `e9dfdd2b9482` with identical full and piecewise
graph sizes, BF16 activations and KV, disabled prefix caching, the
step-400407 export and the same cyclic length replay. Every rank checks
the storage of all 48 routed layers. The mixed arm uses block FP8 with
Marlin on layers 16–27 inclusive. Remaining experts use BF16 Triton.
This compares serving recipes, including the kernel change.

Keep the 32 reference probes and record their pass flag. BF16 must
pass. A mixed-arm numerical failure allows a speed measurement only.
Any invalid action, score or route still fails the run. Compare the
four output-counter blocks after warmup, report full drain separately
and check occupancy drift. This exercise has no weight updates and
provides no evidence of online policy quality.

## Compare capacity after the initial requests finish

Apply [capacity-knee.patch](capacity-knee.patch) **after** the three patches in
[the capture procedure](#measure-http-capacity-with-full-routes-and-sampled-scores).
Start a separate archive without the precision overlay. Keep the same input panel, tokenizer, checkpoint, capture grid and scoring.
Run the CPU checks in the prepared archive.

```bash
echo "fcc1fbb595ab2a0e15cda9bc07549eed4c02fd0c7ef656e0453ffb2ffc8da13b  $book/capacity-knee.patch" | shasum -a 256 -c -
git apply --check "$book/capacity-knee.patch"
git apply "$book/capacity-knee.patch"
python -B -m logbooks.140-mochi-levanter.validate_actions
python -B -m logbooks.140-mochi-levanter.validate_knee
```

Use a separate 16-GB200 batch job for each client count. In the launch above,
set a fresh job name, description and two-digit run ID. Set `--timeout 3000`
and select one of `--window 192-knee`, `--window 256` or `--window 384`.
Try `--window 512` only if the late window at 384 improves throughput over
256 and leaves room for more work without preemption, queuing or KV pressure.
Keep `--arm tp1`, the empty draft argument and zero retries. The original
`--window 192` still takes a single measurement with a 1,660-second parent cap.

The new modes stop admissions by 1,845 seconds from coordinator entry. They
allow another 950 seconds for draining and 35 seconds to reconcile counters.
That leaves 170 seconds in the parent cap. Workers can finish sooner. Each
load request has a 1,800-second timeout. The client allows 32 spare connections
for scrapes and up to 4,096 total admissions. All slots draw from one global
stream in the same seeded order. Each complete 128-request cycle contains
62, 34, 4 and 28 requests in the original length bins. At 256, 384 and 512
clients the initial wave spans exactly two, three and four cycles. A request
that finishes takes the next position in the stream. The vLLM limit stays at
128 sequences **per DP rank**, with 16 ranks in the replica.

Both windows use generated counter deltas across 16 ranks divided by elapsed
time at scrape midpoints. Each includes replacement prefill time, four blocks
and at least 684,645 generated tokens. The first begins after 120 seconds,
one panel of generated tokens and at least 128 starts. The second begins
after the first window ends and every original request has completed.
The lead-in, gap and drain are excluded from each rate. The late window's
`warm` totals include the early window and intervening gap. Check the
16,384-token active share, running and waiting counts, KV peak and block
rates for drift. Completion of the initial wave alone cannot prove stability.

The `-early.json` checkpoint is permanently marked `incomplete_pending_drain`.
Keep it for diagnosis if a later stage fails. Use the final `status=complete`
receipt only after both coordinator and worker succeed. The reader checks
route and score coverage against the complete drain and reports the late
rate as `rate` and first rate as `early_rate`. Compare only two-window
receipts together. For example, given local copies of three final receipts,

```bash
python -B -m logbooks.140-mochi-levanter.capacity_report "$N192" "$N256" "$N384"
```

## Screen same-prompt placement with archived expert routes

Use [expert_cohorts.py](expert_cohorts.py) alongside [expert_occupancy.py](expert_occupancy.py).
The decision is whether to collect a larger production trace before trying
prompt-aware placement. This screen uses two independent engine replicas
with eight simultaneous responses each. Reordering clients within one
shared EP group would leave the union of touched experts unchanged.

Run the synthetic checks from this directory with Python 3.12, NumPy and
pytest. The capture command needs the exact authorized in-region .401 NPZ
as a local path, or a URI with Marin's Rigging package available. It emits
only aggregate measurements and the pinned digest, seed and sample sizes.

```bash
python -B -m pytest -q -p no:cacheprovider test_expert_cohorts.py
python -B expert_cohorts.py --capture "$CAPTURE"
```

**Prompt identity.** The [writer](../../experiments/post_training/mochi_levanter/replay_capture.py)
repeats each prompt eight times consecutively. The [SkyRL client](../../vendor/skyrl/skyrl-train/skyrl_train/inference_engines/inference_engine_client.py)
restores results at the original request index, and the [reader](../../experiments/post_training/mochi_levanter/replay_long.py)
repeats the document order. Only use that convention on the pinned digest.
The script checks two distinct prompts, eight responses per prompt,
one policy stamp and complete, distinct top-eight routes. It never clusters
by observed expert overlap. [Prediction position zero](../../vendor/skyrl/skyrl-train/skyrl_train/inference_engines/vllm/route_capture.py)
comes from the last prompt token and is excluded.

**Paired design.** For each start use all 16 distinct responses at exactly
the same depth. Each engine receives eight responses in every partition.

- `same` keeps responses 0–7 together and 8–15 together.
- `shuffled` uses 32 uniformly random 8+8 splits. A split can recur.
- `balanced` uses 32 random splits with four responses per prompt per engine.

Keep the partitions fixed across depths, widths and EP layouts. Seed
20261214 selects 64 starts without replacement per half-open interval
[1,65), [65,513), [513,4097) and [4097,16382). The pooled [1,16382)
row weights intervals by the number of eligible starts. Both width one
and width three fit those starts. Within each width all arms consume the
same 16 × width × 48 × 8 assignments. Width three uses consecutive
accepted positions as a proxy for two speculative proposals. It omits
rejected branches. Compare placements within each width and EP size.

**Read the 20 COHORT rows.** Experts are assigned contiguously across
8 or 16 ranks per engine. Each activated engine-layer-expert triple costs
54 MiB once for the three BF16 matrices. Compute maxima per partition and
depth before averaging. `same_vs_shuffled_pct` reports 100 × (same mean /
shuffled mean − 1). Negative values favor grouping for each cost.

- `distinct_bytes` sums both engine footprints, counting replicated weights
  separately. `mean_engine_worst_rank_bytes` averages the two engine maxima.
  `worst_rank_bytes` takes the larger maximum.
- `sum_layer_worst_rank_bytes` sums the largest rank footprint at each
  layer across both engines. The busiest rank may change by layer.
  Independent engines need not synchronize between layers.
- `rank_assignments_max_over_mean` measures assignment skew across all ranks
  after summing layers. `mean_layer_assignments_max_over_mean` measures it
  per layer first. Both count repeated assignments.

Look for lower worst-rank and layer costs beyond the earliest positions
without worse assignment skew. A promising result warrants a larger trace
with many independent prompts, realistic concurrency, arrival skew,
staggered depths and actual expert ownership. Two prompts cannot support
a production forecast. Repeated permutations and depths are dependent.
The estimates omit queueing, prefix-cache effects, HBM traffic and kernel
latency. There is no D-Spark acceptance or end-to-end timing measurement.

## Identify retained kernel names

Using the same arguments as the rank-wise profile checker, run

```bash
python -B -m logbooks.140-mochi-levanter.kernel_names "$ARM" "$SHA256" \
  "$DATA"/profile-"$ARM"-"$RUN"-[0-3].json
```

This groups the original unclassified entries among the top 24 names per rank.
It reports summed kernel durations per interior step in milliseconds. Names
outside the retained lists contribute zero. Overlapping kernels contribute
separately, so the totals differ from the original wall-time partition.

## Repeat the precision comparison with piecewise CUDA graphs

Follow the [precision procedure](#compare-bf16-and-block-fp8-for-generation)
through the precision overlay. Apply the [piecewise overlay](capacity-piecewise.patch)
to the staged source, rerun the checks, then use the same launch
commands with fresh run IDs. The original follow-up reserves 16 GB200s
per arm at batch priority with a 1,660-second cap and zero retries.

```bash
echo "b52d70e5c7c35456e5307a97c691bc17b500876ec2da286e7d3150d9395b9c93  $book/capacity-piecewise.patch" | shasum -a 256 -c -
git apply "$book/capacity-piecewise.patch"
python -B -m logbooks.140-mochi-levanter.validate_actions
python -B -m logbooks.140-mochi-levanter.validate_precision
```

Both arms retain compilation and use the [prior graph configuration](https://github.com/marin-community/marin-logbooks/blob/d8cff0b2f466537cca45863dabdc7cba4305f67f/logbooks/57-inference-perfmax/analysis/da6-fp8-confirm-01a1f7c4/mochi-fp8-c64.yaml)
with piecewise CUDA graphs and the runtime's default capture sizes.
Require `graph_mode=PIECEWISE` in both receipts. The 192-client
workload keeps the same scoring, routing and prefix-cache settings
as the first precision comparison.

## Compare standalone BF16 CUTLASS with Triton

Use the [scored capacity setup](#measure-http-capacity-with-full-routes-and-sampled-scores)
through application of the fine, wide and routes patches in that order.
Apply [the CUTLASS overlay](capacity-cutlass.patch) next in the staged source.
Keep the 192 clients, TP1 DP16 EP16 engine, fixed tape, 262,144 context,
processed scores, full routes and CUDA graph sizes 1–16 and 24–256 by 8.
The CPU checks compare the complete server commands and allow only the
MoE backend value to differ. Both use FlashInfer attention, disabled prefix
caching and no speculator.

```bash
echo "fa517af360ef83ef1eba242e4551ba5a63717b483923a65f212e58f07e5585c3  $book/capacity-cutlass.patch" | shasum -a 256 -c -
git apply --check "$book/capacity-cutlass.patch"
git apply "$book/capacity-cutlass.patch"
python -B -m logbooks.140-mochi-levanter.validate_actions
```

The next block reserves 16 GB200s. Use fresh `JOB` and two-digit `RUN`
values with the original step-400407 model, panel and output directory.
The [vLLM priority list](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L81-L85)
demotes CUTLASS for DP above one following a Qwen3.5 BF16 crash. This
explicit GrugMoE experiment bypasses the priority list. Preserve the
first failure and the zero-retry limit.

```bash
: "${JOB:?fresh job}" "${RUN:?fresh suffix}" "${OUTPUT:?panel directory}" "${MODEL:?step 400407}" "${MARIN_PREFIX:?study root}"
SHA256=475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4
PYTHONPATH="$STAGE/submitter:$PYTHONPATH" iris --config lib/iris/config/cw-us-east-08a.yaml \
  job run --no-wait --enable-extra-resources --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi BF16 CUTLASS TP1 EP16 capacity at 192 clients with full routes and processed scores" \
  --max-retries 0 --timeout 1660 --job-name "$JOB" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$BOOK_REF" \
  -- python -m logbooks.140-mochi-levanter.diagnostic_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "" capacity --arm tp1cutlass --window 192
```

Require successful parent and worker jobs, the pinned vLLM
`36cef9c0caf3` checks on all four hosts, and a positive startup log
`Using FlashInfer CUTLASS Unquantized MoE backend`. The
[explicit selector](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L271-L297)
raises on an unsupported configuration. The attention backend and a list
of available backends cannot confirm which expert kernel ran.

Use the local paths to the control `capacity-tp1-05.json` and candidate
`capacity-tp1cutlass-$RUN.json` as `CONTROL` and `CANDIDATE`. Check each
receipt separately because the report combines windows within one arm.

```bash
echo "e0ca993b43dc280787052c26ecda635660bb8e381676d082c30b6cf88c376246  $CONTROL" | shasum -a 256 -c -
python -B -m logbooks.140-mochi-levanter.capacity_report "$CONTROL"
python -B -m logbooks.140-mochi-levanter.capacity_report "$CANDIDATE"
```

Compare generated tokens per measured second to run 05's 5,602.955.
Include replacement prefill and partial responses, exclude warm-up
and drain, and report the four block rates, long-response occupancy,
KV peak, preemptions, drain time and greedy probe agreement. Require
100% action and request coverage through drain. Timing alone cannot
establish equivalent scores or learning.

Keep this comparison standalone. The
[CUTLASS conversion](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L341-L345)
reorders the fused gate and up weights. The
[SkyRL receiver](../../vendor/skyrl/skyrl-train/skyrl_train/weight_sync/expert_block/receiver.py)
expects Triton's gate-first layout. Ignore the report's fleet and sync
projections until publication is validated for this layout.

## Replay equal work on two EP8 engines

Start from [the two-window staging procedure](#compare-capacity-after-the-initial-requests-finish).
Apply the following overlays in order. For the independent EP16 concurrency
study, apply only the last patch after the two-window setup. The last patch
uses ports 24000 + 2 × run ID and its successor. The leader tests both
before loading the model.

```bash
git apply "$book/capacity-ep8.patch"
git apply "$book/capacity-ports.patch"
export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:$PWD:$PYTHONPATH"
python -B -m logbooks.140-mochi-levanter.validate_pair
```

Use the scored 16-GB200 submission procedure with a fresh two-digit ID,
a 2,160-second parent timeout and this command after the Iris separator.

```bash
bash -c 'export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:${PYTHONPATH:-}"; exec python -m logbooks.140-mochi-levanter.diagnostic_submit "$@"' pair \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "" capacity --arm tp1ep8 --window 192
```

The parent checks the control receipt and panel before reservation. Both
leaders warm up independently and then synchronize. Each gets 96 clients,
an isolated two-host coordinator and a disjoint partition of the original
547 IDs. The assignment alternates parity every 128 requests. Preserve
Triton, BF16, 262,144 context, the graph grid, seeds, action scores and
routes. EP8 uses 0.97 memory utilization and EP16 uses 0.90.

Use the elapsed time from the earliest start through the last response
and counter reconciliation across both replicas. Require skew below one
second and the same total work as control 05. Check probes separately.
The shared pre-drain interval is secondary. Report whether it spans the
full token budget and the offset between paired scrapes. The receipt
is `capacity-tp1ep8-$RUN.json`.

For the offline placement screen, run
`python -B cohorts_da7.py --bank "$MOCHI_REPLAY_BANK" --cache "$PRIVATE_CACHE"`
in the book directory. Keep the sampled rows private. Repeat from cache by
omitting the bank argument. The script verifies the manifests and route
slices and reports aggregate estimates.

### Isolate the vLLM wheel for the EP16 client sweep

Prepare the [two-window probe](#compare-capacity-after-the-initial-requests-finish) and then apply the two overlays below. Use plain TP1 on GB200. This variant gets its vLLM wheel from the SkyRL lock, installs it in a fresh task directory with uv caching disabled, and leaves bootstrap packages in place. Each host needs network access to the [228 MB ARM release](https://github.com/marin-community/vllm/releases/tag/marin-vllm-gpu-20261124-36cef9c0caf3). The install has a 180-second timeout inside the existing job deadline.

```bash
git apply "$book/capacity-ports.patch"
echo "e9063001f80e21b65a730f414de97f07baadde95ef454a3d39c0005d02155c9b  $book/capacity-private-vllm.patch" | shasum -a 256 -c -
git apply --check "$book/capacity-private-vllm.patch"
git apply "$book/capacity-private-vllm.patch"
export PYTHONPATH="$PWD/vendor/skyrl/skyrl-train:$PWD:${PYTHONPATH:-}"
UV_OFFLINE=1 python -B -m logbooks.140-mochi-levanter.validate_private_vllm
python -B -m logbooks.140-mochi-levanter.validate_actions
python -B -m logbooks.140-mochi-levanter.validate_knee
```

The local integrity test deliberately rejects one incorrect wheel digest. On GPU, require a before and after `VLLM_AUDIT` and a successful `VLLM_PIN` on each of four hosts. The latter requires a private import location, an exact wheel version and both original file digests. Capture any discrepancy in the before record. HTTP uses loopback port 25000 plus the two-digit run number. Rendezvous uses 24000 plus twice that number and the next port.

Use the existing 3000-second batch procedure for each stage, with a fresh run number, zero retries and one engine. Review the final receipt and both jobs' terminal states before advancing from 256 to 384, and from 384 to 512. Compare against the preceding late-window rate with a similar fraction of active capped requests. Stop if the rate plateaus or declines, the queue builds, any preemption occurs or KV memory or deadline headroom becomes insufficient. Check the next estimated drain against 950 seconds and the time through the second window against 1845 seconds from coordinator entry, including setup. The drain estimate can be scaled by the ratio of client counts as a conservative screen at unchanged aggregate throughput.
