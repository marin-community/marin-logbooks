---
title: "Snowball within-recipe agentic SFT data scaling"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/134"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/132", "https://github.com/marin-community/marin/issues/11337"]
research_branch: "codex/134-snowball-sft-scaling"
marin_base_revision: "6206e862e0ede76555e5a7d20f20fd8dee98778a"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Snowball within-recipe agentic SFT data scaling

## Question and decision criteria

Does the OT-Agent recipe-conditional log-linear relationship reproduce on the
10/05 Snowball SFT base? Measure each benchmark independently against log10 of
positive trace counts; the zero-trace base is a separate reference. Report slope
in percentage points per decade, R², RMSE and leave-one-size-out prediction RMSE.
Compare with #132's SWE slopes +14.8/+13.0 and TB2 +5.7/+3.2 pp/decade.
A positive slope with a task-bootstrap CI excluding zero, R² at least 0.9,
and leave-one-size-out RMSE at most 5 pp will be called a strong replication on
that benchmark. Report all metrics even if these criteria fail. A noisy or
infrastructure-incomplete curve is inconclusive. This is one training seed;
evaluation CIs do not measure training-seed uncertainty.

## Baseline

The frozen initializer is
`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05@ac60d9401820953943f5a56e06f36e13c86b12d6`.
[The baseline record](https://github.com/marin-community/marin/issues/11337#issuecomment-6957063020)
pins this exact revision. Historical Micro210 scores are context only; evaluate
the baseline afresh on this campaign's frozen populations and harness.

## Entries

### 2026-12-12 16:46 UTC — Input selection and regional preparation

The [pinned public card](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K/blob/45fb28fcc38d352133cb28a1c8a43a2f14fea97b/README.md)
identifies this release as the final Top-4 scaling-ladder recipe: SWE-Smith,
SuperUser, synthetic Tezos and IssueTasks, GLM-4.7-AWQ teacher, terminus-2,
100,000 traces with at least five model turns. It declares Apache-2.0. This
matches the clean-fit recipe rather than substituting a different Marin source.
No per-source license audit is asserted by the upstream card's declaration.

`prepare.py` stages immutable HF inputs into Reno S3 from an Iris CPU worker,
then constructs 1,000 / 3,162 / 10,000 / 31,623 / 100,000 nested subsets by a
seeded content-hash ranking. It fails on duplicate conversations, schema drift,
or a wrong corpus size. It records conversation identity and output hashes,
source composition and peak RSS without printing trace content. Raw data and
weights stay outside Git and the Mac.

The original [Exp1 SFT YAML](https://github.com/marin-community/marin/blob/9662fdba02896ffb03fd21066c1750b363e78cb6/experiments/post_training/long_loop/specs/sft.yaml)
uses MuonH (not the current OpenThoughts smoke preset's Adam), LR and Adam LR
5e-5, beta1 0.9062, beta2 0.95, epsilon 3.8339433005718795e-15, momentum
0.95, Nesterov, five quintic steps, Muon epsilon 1e-8, no gradient clipping or weight decay,
linear LR schedule with floor 0.1, zero warmup, global batch 256, context 262144,
capacity factor 1.0, BF16 compute/weights, z-loss 1e-4, special-token multiplier
5.656854249492381, gradient accumulation 8. Its 746 updates used a 4750-step
schedule, including a 475-step decay setting. Backend and schedule translation
remain under inspection; no training settings are frozen yet.

Compute is limited to 128 H100s total at interactive priority. No artificial
job timeouts. The historical 256-H100 topology requires an explicitly recorded
adaptation. Register every root job and expected child allocation with the
coordinator before submission. Compilation and CUDA graphs stay enabled.

Preparation command (after publication and coordinator registration):

```bash
set -a
source /path/to/secrets.env
set +a
uv run iris --cluster=marin job run --job-name sftscale134-prepare-v1 \
  --target-cluster cw-rno2a --priority interactive --cpu 4 --memory 16GB \
  --disk 32GB --enable-extra-resources --extra cpu --no-wait \
  --tracking-category data-processing \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/134 \
  --description 'Stage pinned Snowball and OT-Agent inputs; construct nested subsets' \
  -e PYTHONPATH . -- python logbooks/134-snowball-sft-scaling/prepare.py \
  --root s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1
```

Source revision, job identity and observed results will be appended after launch.

### 2026-12-12 16:52 UTC — Bound transfer parallelism and retain SFT token rows

Preparation source a682561dd7 was submitted as `/benfeuer/sftscale134-prepare-v1`
through the Marin hub to cw-rno2a. It began staging the first model shards;
serial transfers with default small HF range blocks were too slow. Replace this
with the existing Datakit streaming downloader, four concurrent files and
128 MiB reads, which validates completed sizes and atomically commits each file.
This also fixes directory-copy resume semantics. The replacement reuses complete
files at the same immutable input prefix and downloads no weights to the Mac.

The original Exp1 runtime files are restored from 9662fdba for reproducibility.
Their import check passes on this branch. The one training initialization change
removes LM-head chat-token reseeding: this campaign starts from an SFT model, so
all 10/05 weights must survive initialization. The special-token update multiplier
remains the original value. Runtime dependency code comes from the recorded Marin
base, not an asserted bit-identical historical runtime.

Use a fixed scheduled-position budget, approximately one update per 200 training
traces: `ceil(traces / 200)` updates, giving 5 / 16 / 50 / 159 / 500 updates.
At fixed global batch 256 and context 262144 this is 335544.32 packed positions
per trace before rounding (at most 1.21% rounding overhead). This avoids changing
the budget independently across arms. Record actual cache tokens and effective
passes, since trace lengths and assistant-loss density can differ. Keep the
original 4750-step schedule and 475-step decay; all arms stop in its early
constant-LR segment, as Exp1 did. This tests this Snowball continuation recipe;
it does not replicate OT-Agent's optimizer, training epochs or Qwen base.

Every evaluation uses this branch's pinned Terminus-2 code, identical across all
points. No other harness scores will be pooled. Snowball has one fixed model
size, so this experiment estimates the within-size relationship only.

### 2026-12-12 16:58 UTC — Preserve the historical optimizer implementation

The current `grug_moe_muonh_v1` adds an expert-bank normalization choice absent
from the Exp1 snapshot. To avoid silently changing update behavior, archive Exp1's
`experiments/grug/moe/optimizer.py` and `adamh.py` inside the frozen SFT runtime.
Only the registration name (`sftscale134_exp1_muonh`) and local import path change.
This preserves the original parameter grouping and historical 4D expert-bank
behavior, including its limitations. The generic Levanter Muon implementation
has no diff between the Exp1 source and this Marin base. Newer optimizer fixes
are a separate recipe and are outside this scaling series.

The training graph dry-run resolves input adoption, one subset's chat-token cache,
and the two-update memory smoke in dependency order. The 1000 and 100000-trace
training configs decode with original optimizer values, context 262144, batch 256,
GA 8, CP 8 and EP 1. Training uses 16 nodes × 8 H100 (128 total), with provisional
512 GB host RAM/node for the memory smoke. Production requests will follow that
measurement. No training job is launched yet.

Preparation v2 source is e0710a4ca0; its streamed model shards measured 31–47 MiB/s
per stream at the first heartbeat. Peak worker RSS measured by Finelog was 6323 MiB
at 16:54 UTC (cw-rno2a, attempt0). v1's peak was 490 MiB. Both measurements are from
`iris.task` through the federated `marin-cw` view; forwarding may lag.

### 2026-12-12 17:06 UTC — Freeze analysis and evaluation controls

The complete campaign code/configs through source d84c0b4294 are published.
The archive is derived from Marin 6206e862, with the original Exp1 training,
optimizer and export sources retained explicitly. Local resolved training
configs and graph dry-run pass. Mechanical lint passes. A synthetic numerical
check recovered a known 14.8 pp/decade line, produced zero held-out-size error
within floating-point precision, and refused to fit an incomplete trial grid.
These are validation results, not model-performance measurements.

Three repetitions are averaged within each task, then tasks are averaged with
equal weight. The analysis resamples tasks 10000 times, paired across model
sizes, retaining all repetitions of a drawn task; intervals are percentile
95% CIs. The zero-trace base is excluded from log regression. Missing outcomes
remain null, with coverage and assigned-score bounds reported. The primary
fit requires the complete frozen task × repetition × model grid. Infrastructure
absence is never imputed as model failure. Model-side failures follow the
pinned Harbor taxonomy. CIs omit training-seed and subset-seed uncertainty.

The predeclared strong-replication criteria assess log-linear form and positive
slope, rather than equality to an OT-Agent slope. R² >= 0.9 is stricter than
the OT-Agent TB2 reference (0.86–0.87), so report the continuous metrics alongside
that label. OT-Agent's #132 reference averages intermediate checkpoints; this
campaign evaluates fixed endpoints. The comparison is descriptive.

The one-update-per-200-traces budget was chosen before scores to give the 1k
arm five optimizer updates and keep the 100k arm within Exp1's observed update
count. This is a fixed scheduled-position recipe, with <=1.21% rounding, not
a claim of equal epochs or assistant-loss tokens. Cache token totals, loss-mask
counts and effective passes must accompany the final curve.

Harbor plans validate for SWE-100 and TB2.0 plus BFCL and AIME controls, all
under Terminus-2 2.0.0 and the source hash in `eval-pins.json`. One shared
8-H100 policy serves the four datasets sequentially. Every dataset has three
trials/task, 32 concurrent sandboxes, temperature 0.7, 65536 context and 16384
output tokens/turn, with context summarization enabled. Compilation and CUDA
graphs use the pinned serving runtime defaults. Dataset-specific task deadlines
remain part of the benchmark; no job lifetime cap is added.

`evaluate.py` runs the existing evaluation graph inside a known Iris root name
so it can be registered before submission. It avoids generating a second root
with an unregistered random name. All live records remain in Reno S3. Local
planner validation used a temporary local records prefix to avoid obtaining
additional storage credentials. The established read key is bound as HF_TOKEN;
the coordinator confirmed the existing generic Daytona key belongs to the eval
account. Submission uses the launcher's named secret binding, without recording
key values. The read-only inventory observed zero active sandboxes and room for
32 under the eval quota, using owner-recorded limits; other users share quota.

`freeze_cohorts.py` froze 100 SWE tasks, 89 TB2.0 tasks, 123 BFCL tasks and
60 AIME tasks: 1116 assignments/model at three trials each. The AIME registry
resolved to laude-institute/harbor-datasets@414014c23ce4d32128073d12b057252c918cccf4.
`cohorts.json` and `task-pins.json` carry every identity and content hash.
The eval coordinator checks these pins afresh before serving any model.
Retain each run's Harbor lock and task/snapshot identity evidence, compare
them before admitting its scores, and record the full published source SHA
with every launch. No claim of environment identity follows from a dataset
version string alone.

`launch.sh` records the exact commands for each stage. Load only the established
service keys, then invoke it from the repository root after registering that
stage's root job name. Use `prepare`, `import`, `tokenize <traces>`, `smoke 1000`,
`train <traces>`, `export <traces> <published-source-sha>`, `evaluate <traces>`,
and finally `analyze`. Run the baseline as `evaluate 0`. The five positive
sizes are 1000, 3162, 10000, 31623 and 94334 (corrected below). GPU training occupies the full
128-H100 envelope; run serving/export/import at separate times from training.
Do not rerun completed immutable import/export destinations. Recovery uses a
fresh registered name/version and records the reason.

### 2026-12-12 17:13 UTC — Correct the public release cardinality

Preparation v2 completed all 39 model weight shards and the pinned tokenizer and
dataset transfer, then failed its cardinality guard: the ten pinned Parquet
shards yield 94334 conversation records, with no filtering in this scan. The
upstream card's 100000-row statement is incorrect for this immutable release.
No subset manifest or training data was admitted. Use all 94334 records as the
largest point; keep 1000/3162/10000/31623 as the smaller points, with unchanged
content-hash ordering and source recipe. Do not add duplicates or another source
to reach 100000. The largest arm becomes 472 updates under the same budget rule.
The regression uses log10(94334), never a 100000 label. Earlier 100k references
above describe the initial plan and the upstream claim, not the measured count.

The replacement preparation reuses the completed regional files and constructs
the corrected nested subsets. The original expected-count failure is retained
as evidence. No model has been trained or evaluated yet. Source code and all
positive-arm model configurations are updated together before submission.

The safe affected-test command stopped in Harbor with 1976 passes and 10 failures:
macOS lacks GNU `chown --reference`, and the local cancellation/containment tests
also fail on the host. A clean-main comparison is running at b1e68c87a3; these
remain unclassified until that independent result returns. No Harbor or Shellbox
source is changed by this research branch.

### 2026-12-12 17:17 UTC — Validation and resource qualification

Source 65c2cb945b was submitted as `/benfeuer/sftscale134-prepare-v3`
(CPU 4, 16 GB RAM, 32 GB disk) and `/benfeuer/sftscale134-import-v1`
(8 H100, CPU 32, 128 GB RAM, 32 GB disk), both in cw-rno2a at interactive priority
with no job timeout. No training job is active. The import verifies source
HF tensor values after native checkpoint restore; its memory allocation is an
initial qualification request, not a measured production-training request.

A clean-main worktree at b1e68c87a3 reproduces all 10 Harbor failures from this
branch, plus one additional local background-service failure. The common failures
are macOS host command/containment limitations; no Harbor or Shellbox source
diff exists against main. Branch result: 1976 passed, 10 failed; clean main:
1975 passed, 11 failed. These failures do not establish Linux task-harness health;
the campaign still needs a live end-to-end qualification before long evaluations.

An advisory review covered the research branch. Historical runtime duplication,
old implementation structure and its original types stay in the archive to
preserve Exp1 behavior; they are not proposed as maintained Marin contributions.
The new unused initialization argument and token-budget magic constants are
removed, and artifact URI joins use the existing helper. Per-arm YAMLs are
explicit frozen launch documents with a shared protocol, rather than an evolving
model catalog. All use the same provisional serving request: 8 H100, CPU 32, 256 GB
host RAM and 64 GB disk. Base serving will supply its measured peak before later
resource choices. Analysis/collection validates the recorded harness version
against the shared pin. No quality-dependent training choice has been made.

### 2026-12-12 17:25 UTC — Admit prepared data and remove the live registry lookup

Preparation v3 succeeded. Its process peak was 1118288 KiB; Finelog recorded
1339 MiB attempt peak. The five nested JSONL SHA256 values are:

| Traces | SHA256 |
| --- | --- |
|1000|894800dcbfe4a2d4ca05f29e800f9e5d8ddb3c4178b65bfdf861f4694abdf687|
|3162|44a6c8b521484f557d8679f5eb8f524cace05adb0a6b11bfde255be0af5d625a|
|10000|a9965ead4cadc9914615c07e1fbf304f8f97a12ee8db21bebf79c3654418ecde|
|31623|1061904995278175cedc6f391fc91079755f9e0e943f17433855019b67c8e3f2|
|94334|98dac38b83f703c4fc4b4b72606c9d0eca4ebcd9d6089703eb0b9adbb01ae717|

The [manifest](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Finputs-v1%2Fmanifest.json)
is at `s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1/manifest.json`.
The raw `trace_source` values describe main/summarization segments, not the
four original task families. Its counts therefore do not verify Top-4 family
proportions; those family labels come from the pinned upstream card. All 94334
conversations are unique by the canonical conversation hash used for ranking.
No semantic train/evaluation decontamination claim is made.

Native import v1 succeeded and verified 502 HF tensors after the BF16-load /
native-save / native-restore round trip. An observed host peak was 46153 MiB.
The durable initializer is `inputs-v1/native/step-0`, with its verification
receipt at `inputs-v1/native/verification.json`, beneath the same regional root.

Base eval root `/benfeuer/sftscale134-eval-n0-v1`, source 0fee40fc99, failed
before serving or producing trial scores: the worker could not resolve the
live Harbor AIME registry host. Replace only that acquisition dependency with
`aime-registry.json`, containing the already resolved 60 Git task entries at
414014c23ce4d32128073d12b057252c918cccf4. Re-freezing confirms all four task
populations and every content digest are unchanged. Later roots use suffix v2;
all models receive the same frozen policy. No failed-arm score is selected away.

The index [PR #135](https://github.com/marin-community/marin-logbooks/pull/135)
is open and unmerged; its own advisory review has no findings and index CI
passed. Full research review findings about historical implementation style are
kept separate from the index's review. The source-fingerprint test failure in
broad validation was caused by changing the checkout revision during validation;
a stable-checkout rerun passed. Subsequent validation keeps the revision stable.

### 2026-12-12 17:30 UTC — Qualify the training gang

Published source c20946e0b2f828be3374cc20f8e82ed9bfc9bfbb was submitted with
`bash logbooks/134-snowball-sft-scaling/launch.sh smoke 1000`, after loading the
established secrets file. Root `/benfeuer/sftscale134-smoke-n1000-v1` runs in
cw-rno2a at interactive priority with no timeout. Its root and dispatch each
request CPU 2 / 4 GB RAM / 8 GB disk; the training gang requests 16 nodes of
8 H100, CPU 64, 512 GB RAM and 500 GB disk per node. These are provisional
qualification requests. No other GPU stage overlaps the 128 H100 gang.
The smoke run performs two updates from the verified initializer and saves its
own permanent checkpoint; it is excluded from the scaling fit. Production
requests will use measured training peaks.

The 1000-trace tokenizer succeeded at 17:24 UTC. The remaining four CPU-only
tokenizations were registered and submitted at this same source revision with
`launch.sh tokenize 3162`, `10000`, `31623` and `94334`. Each root requests
CPU 2 / 4 GB RAM / 8 GB disk; each tokenizer worker requests CPU 2 / 8 GB RAM /
8 GB disk. They share no GPU allocation.

A narrow clean-main comparison reproduces all four host shell/copy failures
from functional validation (4 failed, 5 passed). With implicit HF credentials
disabled, the evaluation retry/configuration tests pass on clean main. The
branch's earlier four HF failures reported an expired cached credential; the
matching credential-free branch rerun passed all four tests in 27.08 seconds. No change to the evaluation
library is part of this archive. The archive-only workflow deletions account
for the twelve CI-selection fixture failures.

### 2026-12-12 17:32 UTC — Repair optimizer registration at the remote boundary

Smoke v1 failed in the CPU dispatch before any training GPU allocation:
`OptimizerConfig` could not find `sftscale134_exp1_muonh`. The entrypoint was
serialized from `__main__`; an otherwise unused side-effect import did not
establish the custom registry in the fresh remote interpreter. Reference the
archived optimizer class directly when deriving its registered name, so callable
serialization carries that import dependency. This preserves every optimizer
value. The serialized configuration function decoded all five arms in a fresh
interpreter with the archived optimizer and LR 5e-5. Submit the newly registered
smoke root with suffix v2. No model quality result exists.

### 2026-12-12 17:36 UTC — Align the archived dispatch call with Fray

Smoke v2 passed optimizer decoding and read the token cache, then failed on the
CPU dispatcher: the current `dispatch_grug_training_run` no longer accepts
`max_retries_preemption`. No GPU task was submitted. Remove that obsolete field
from the archived config/YAML and its call site; failure retry budgets remain
zero. This is an orchestration API adaptation, with no SFT parameter change.
The archived model, optimizer and training loop are retained. A direct Pyrefly
check identified this same call mismatch and a type ambiguity in consumption
accounting; derive scheduled positions from the existing batch schedule and
require the explicit stop step. The local request qualification passes for all five sizes: 128 H100, eight
processes/node, inherited interactive priority, zero failure retries and no
timeout. Direct Pyrefly reports zero errors for the launcher and archived train
module. Publish and submit smoke v3.

### 2026-12-12 17:54 UTC — Remove inherited runtime deadlines

Smoke v3 reached all 16 GPU nodes. Its consumed-data receipt contains 15333409
cache tokens, 1000 traces and 5827243 assistant-loss tokens (38.0036%). The two
smoke updates schedule 134217728 positions, or 8.7533 nominal cache passes;
the five-update n1000 arm will therefore schedule about 21.8832 nominal passes.
These are packed-position passes, not equal assistant-token exposure.

At 17:49 UTC, all nodes were running with no completed update. Finelog's observed
host peak was 73700 MiB (partial startup evidence); accelerator memory fields
were absent. Native thread captures at 17:50 UTC from nodes 0 and 15 place the
main threads inside cuBLASLt matmul execution at the training call, past the
explicit compilation gate. A bounded `nvidia-smi` sample from node 0 showed
all eight GPUs at 100% utilization, with 63429–67194 MiB allocated. These
observations establish activity, not completed updates or steady throughput.
The exact native profiles are transient diagnostics in local `/tmp` and contain
no captured local-variable values.

Inspection found an inherited 15-minute step watchdog and 30-minute process /
startup watchdogs in the archived YAML. The earlier claim of no timeout checked
Iris job lifetime, but missed these runtime termination limits. This was a
configuration error under the brief's no-artificial-timeout requirement. The
campaign now explicitly disables all three watchdog deadlines for every arm;
benchmark task deadlines remain part of the fixed evaluation protocol. No
optimizer, token budget, batch, context or compilation setting changes. Record
v3's actual outcome before deciding whether smoke v4 is needed. The production
memory request remains unqualified until completed updates and checkpoint restore.

The 31623-trace tokenizer succeeded. Only the 94334-trace cache remains active.
The import's later Finelog peak is 77253 MiB, superseding the earlier partial
46153 MiB observation.

### 2026-12-12 18:05 UTC — Diagnose a stalled collective before recovery

No first update has completed. NCCL RAS captures at approximately 18:00,
18:01 and 18:03 UTC identify a 128-rank communicator with rank 41 an AllGather /
AllReduce outlier. The latter two captures have identical complete progress
vectors and communicator states: AllGather minimum/maximum 2922/2924 and
AllReduce 882/884. All ranks respond; no asynchronous error or missing rank is
reported. A node-5 sample shows all eight GPUs at 100% compute utilization and
0% memory-controller utilization. Its outlier process, like nodes 0 and 15,
has its main native stack in `cuKernelSetAttribute` under cuBLASLt at the first
training call. Busy GPUs therefore do not establish useful training progress.
These observations support a stalled distributed execution; they do not prove
the underlying driver or NCCL cause.

CUDA module preloading was considered as a candidate based on the native
stack and NVIDIA's [lazy-loading guidance](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html).
It was not executed. The coordinator supplied prior-work pointers, and direct
inspection of [#11793](https://github.com/marin-community/marin/issues/11793#issuecomment-7063232856)
and [#11440](https://github.com/marin-community/marin/issues/11440#issuecomment-7563994327)
shows a stronger discriminator: asymmetric per-rank autotune inputs can yield
opposite collective orders from the same compile-cache key. In the documented
matched pair, default directories produced 24 executables and zero updates;
uniform populated inputs produced one executable and three completed updates.
Warm cache loads passed earlier controls. Those observations are prior evidence,
not proof of this run's mechanism. The archived optimizer assigns routed 4-D
expert banks to Adam, as in the affected prior recipe, and is retained unchanged.

Prepare a narrower recovery: log the compiled train-step text SHA256 on every
process and use the existing JAX multihost equality check before executing it.
Call that verified compiled executable directly, so the subsequent first update
cannot silently select another program. Keep the existing persistent cache; the
replacement may reuse the global-rank-0 program from v3. If a cold compile yields
different hashes, the check fails before executing the divergent training step.
Enable JAX's compile/cache logging to distinguish a load from a fresh compile.
No optimizer, data, topology, token budget, autotune flag, CUDA module setting or
vLLM graph/compilation policy changes. The module-preloading patch is discarded
before publication. A successful recovery still needs two finite updates and the
checkpoint save/restore gates; production memory remains unqualified.

The Iris monitor workflow stops automatic recovery for distributed failures.
The replacement stays within the brief's existing owned-job and compute authorization.
A CPU qualification passed direct compiled calls with donated state and the hash
gate; direct Pyrefly reports zero errors. Publish this source before cancelling
v3 with the required own-job guard and submitting the registered smoke v4.
The CPU-only largest-subset tokenizer continues independently.

### 2026-12-12 18:12 UTC — Stop the stalled smoke and verify release

Source dc03f1743d65c763bc9dcd67b1cdf7e7bd5a8136 is published. At 18:08:47 UTC,
`IRIS_AGENT_PREFIX=/benfeuer/sftscale134- iris-cancel-own --cluster marin /benfeuer/sftscale134-smoke-n1000-v3`
cancelled the owned v3 root. All 16 GPU tasks subsequently reported KILLED;
the blocking root wait also ended KILLED. Zero optimizer updates completed,
so v3 supplies no training-loss, throughput or final memory qualification.
The earlier utilization snapshots are retained as stall evidence only.

Before submitting v4, verify physical pod removal to avoid overlapping GPU
allocations. The existing Kubernetes credentials returned Forbidden for the
read-only check; no new credentials were obtained. The coordinator was asked
to verify removal of the v3 task pods. The replacement remains registered and
unsubmitted while that check is pending. The largest CPU tokenizer continues.

### 2026-12-12 18:34 UTC — Complete tokenization and submit guarded smoke v4

All five tokenization roots succeeded, including the 94334-trace root after
58 minutes 56.96 seconds. Its final cache probe completed at 18:28:37 UTC;
Iris success was confirmed at 18:30 UTC. All caches remain in regional S3.

Direct pod absence could not be verified with the existing Kubernetes or regional
log credentials. The coordinator independently confirmed the v3 root, dispatch
and GPU child were KILLED, and clarified that killed tasks are released for Iris
allocation accounting while the scheduler protects still-held slots. Proceed
under that accounting clarification; do not describe it as independently verified
physical pod deletion. Hub-forwarded controller logs also show ordinary deletion
and deferred resource cleanup requests around 18:08–18:09 UTC, which alone are
not proof of process death.

Source 1188421575ce5ea679abca5047b64ea90e728f3f (the dc03f1743d executable-check
implementation plus notebook) was submitted at 18:33:21 UTC using
`bash logbooks/134-snowball-sft-scaling/launch.sh smoke 1000` as the registered
`/benfeuer/sftscale134-smoke-n1000-v4`. The topology and provisional resources
are unchanged: 16 × 8 H100, CPU 64 / 512 GB RAM / 500 GB disk per GPU node,
CPU 2 / 4 GB RAM / 8 GB disk for root and dispatch, cw-rno2a interactive priority.
There are no other active GPU stages in the lane. All campaign watchdog deadlines
are disabled. The two-update/checkpoint qualification remains pending; no quality
score is available. The index PR's latest validation passed and it stays unmerged.

### 2026-12-12 18:46 UTC — Training qualification passed

Smoke v4 succeeded. All 128 processes report the same compiled executable text
SHA256, `702138cf74a673784642f70ff85d87d410840b9fa7febe9bd8972ab840e1ca5c`.
All 128 also report persistent-cache HIT for
`jit_train_step-f2ef1a6f3ff0ae65fb1f96d93372e084f749f9c36bdf8bd20e3bad9b60d1706d`;
there are zero train-step cache misses in these records. It completed two finite
updates, the step-1 save/restore gate and permanent step-2 checkpoint. The tracker
state is finished. This qualifies the guarded warm-cache path; it does not prove
that a future cold compile will be uniform or isolate which change prevented v3's
stall. The per-rank equality gate remains enabled for every production arm.

Tracker summary: final loss 0.6065335869789124, final update duration 78.956 seconds,
iteration time 80.053 seconds and 849954 scheduled positions/second across the
128 GPUs. These two updates are a qualification sample, not a steady-state
throughput study or a scaling-quality result. Process 0 reports 66.280 GiB peak
allocator use; its reported allocator threshold is 59.385 GiB, which is not the
physical 80 GB device capacity under `cuda_async`.

Finelog `iris.task` through the `marin-cw` forwarded view, cw-rno2a attempt 0,
18:33–18:45 UTC, records up to 97400 MiB (95.117 GiB) host peak. GPU-node samples
cover 14 of 16 tasks; nodes 7 and 10 have no rows in that query. Root/dispatch
peaks are 1605/1650 MiB. Request 192 GiB per GPU node for production (about twice
the observed maximum, retaining margin for missing-node samples and longer runs),
with CPU 64 and 500 GB disk unchanged. Root and dispatch remain CPU 2 / 4 GB RAM /
8 GB disk. H100 count stays 16 × 8 = 128 at interactive priority.

Add `train-series` to the existing campaign entrypoint. It runs the five existing
artifact graphs with blocking `StepRunner.run` calls in trace-count order, so
only one training gang can be active and a failure prevents later arms from
starting. The one regional CPU coordinator keeps sequencing independent of the
Mac. Every arm starts fresh from the pinned initializer; the smoke checkpoint is
excluded. Run `bash logbooks/134-snowball-sft-scaling/launch.sh train-series` after
publication and coordinator registration. Training steps remain 5/16/50/159/472,
with all optimizer, batch, context and data pins unchanged. All five graphs
dry-run successfully; direct Pyrefly reports zero errors for the launcher.
The measured update losses were 0.3406597375869751 and 0.6065335869789124.
Long Harbor evaluations
follow training, allowing later evaluation concurrency within the same GPU cap.

### 2026-12-12 18:54 UTC — Production series submitted

Published source f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c was submitted at
18:51:24 UTC as `/benfeuer/sftscale134-train-series-v1` with
`bash logbooks/134-snowball-sft-scaling/launch.sh train-series`, after coordinator
registration. Initial inspection at 18:53:47 UTC confirms the root, CPU dispatch
and first GPU gang (`grug-train-sftscale134-n1000`) are running. The other arms
have not started. Memory is 192 GiB per GPU node, with the qualified topology,
recipe and budgets unchanged. The regional coordinator owns the sequential
launches and stops on failure. Subsequent monitoring follows the 570-second
cadence and verifies selected permanent endpoints before calling an arm complete.

### 2026-12-12 19:00 UTC — Prepare the final figure renderer

`plot.py` renders the complete analysis summary into a four-panel scientific
figure: positive-size means and task CIs, OLS fits, a separately labeled baseline
and its CI, slope CI, R², RMSE and leave-one-size-out RMSE. It requires the full
frozen grid and uses the actual 94334-trace endpoint. Matplotlib 3.10.8 rendering,
visual inspection and direct Pyrefly pass on a clearly labeled synthetic example
with known 14.8 pp/decade slope. The synthetic image stays in `/tmp`; it is neither
a model result nor a committed artifact. Analysis calculations and decisions
are unchanged.

After obtaining the small `analysis-v1/summary.json` receipt, regenerate the figure:

```bash
uv run --with matplotlib==3.10.8 python logbooks/134-snowball-sft-scaling/plot.py \
  summary.json --output scaling.png
```

### 2026-12-12 19:05 UTC — First production endpoint complete

The n1000 GPU child and CPU dispatch succeeded. The arm completed all five updates
and the dispatch verified step 5 as permanent before admitting its selected
endpoint. The tracker is finished: total scheduled positions 335544320, final
training loss 0.3085668981075287, final update duration 77.014 seconds, and process-0
allocator peak 68.968 GiB. Finelog's 18:52–19:05 UTC query covers 14 GPU nodes,
with 93733 MiB host peak and 28.708 maximum sampled CPU cores/node. These samples
remain below the 192 GiB request; missing-node coverage is retained as a caveat.

Native endpoint: `s3://marin-rno2a/marin/experiments/sftscale134/runs-v1/sftscale134-n1000/checkpoints/step-5`
([metadata in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fruns-v1%2Fsftscale134-n1000%2Fcheckpoints%2Fstep-5%2Fmetadata.json)).
The source remains f84f160854. The series advanced to n3162, whose GPU child
started at 19:03:22 UTC. Its 16-update budget and all other fixed settings are
unchanged. No Harbor quality score has been produced and the all-SFT milestone
has not yet been reached.

### 2026-12-12 19:30 UTC — Second production endpoint complete

The n3162 GPU child and CPU dispatch succeeded, with permanent step 16 saved at
19:26:32 UTC and selected metadata verified before advancing. The finished tracker
history contains all 16 loss/token records: the last row is step index 15, loss
0.18320825695991516 and 1073741824 scheduled positions. The immediate finished-run
summary initially lagged one update; use complete history, checkpoint metadata
and consumption receipts for final counts. Process-0 allocator peak is 68.968 GiB;
Finelog host peak is 97072 MiB across 14 sampled GPU nodes, below the 192 GiB request.

Native endpoint: `s3://marin-rno2a/marin/experiments/sftscale134/runs-v1/sftscale134-n3162/checkpoints/step-16`
([metadata in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fruns-v1%2Fsftscale134-n3162%2Fcheckpoints%2Fstep-16%2Fmetadata.json)).
The n10000 GPU child started at 19:27:48 UTC, and all 16 nodes were running at the
19:29:58 startup inspection. It retains the fixed 50-update budget. Source,
recipe and compute envelope are unchanged; two of five arms are complete and
no Harbor quality score is available.

### 2026-12-12 19:58 UTC — Monitoring access interrupted

The official Iris waits ended when the previously cached Cloudflare credential
became unavailable. No new credentials or login were obtained. The regional
training series runs independently of the local monitor; existing service-key
access to W&B still shows n10000 progressing, with 20 tracked updates,
1342177280 scheduled positions, loss 0.23849377 and 77.485 seconds/update.
The last Iris inspection at 19:49 UTC showed all 16 GPU tasks running without
failures. Finelog covered 14 GPU nodes with a 104980 MiB host peak, within the
192 GiB request. The coordinator was notified to identify an established
authorized access route. Export and evaluation submission, and final Iris
completion checks, require restored access. Training source and configuration
remain unchanged; tracker progress alone will not be called verified completion.

### 2026-12-13 02:11 UTC — Access restored; third endpoint complete

The user restored Iris access and monitoring resumed. Iris reports success for
both the n10000 GPU child and its CPU dispatch. The finished tracker contains
all 50 loss/token rows: final loss 0.07235725224018097 and 3355443200 scheduled
positions. Its final update took 78.124 seconds, with a 68.968 GiB process-0
allocator peak. The permanent endpoint is
`s3://marin-rno2a/marin/experiments/sftscale134/runs-v1/sftscale134-n10000/checkpoints/step-50`
([metadata in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fruns-v1%2Fsftscale134-n10000%2Fcheckpoints%2Fstep-50%2Fmetadata.json)).

The n31623 arm started at 20:37:04 UTC and experienced one scheduler preemption.
Its second attempt is progressing: 148/159 updates at 02:07 UTC, with finite loss
and about 80 seconds/update. Iris shows all 16 nodes running, one preemption and
zero failures. No manual restart or training configuration change was made.
The series still occupies all 128 H100s, so GPU exports and serving cannot run
alongside it without exceeding the lane ceiling.

Qualify the existing device-generic exporter on CPU for n1000, using
`launch.sh export-cpu 1000 f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`.
This changes only the export execution device: CPU32, provisional 256 GiB RAM,
32 GiB disk, `JAX_PLATFORMS=cpu`, no GPUs. The archived exporter, native endpoint,
BF16 conversion, split-expert layout, source pin and output destination are
unchanged. The memory estimate covers approximately 125 GiB of parameters plus
bounded restore and serialization buffers; measure the full peak before further
CPU exports. The job was registered before submission. Never run CPU and GPU
exporters against the same destination. Harbor serving still waits for free GPUs.
PR #135 monitoring is rearmed after reading current feedback; it remains open
and unmerged, with no comments or reviews at this observation.

### 2026-12-13 02:25 UTC — Fourth endpoint complete; reject CPU export

The n31623 GPU child and CPU dispatch succeeded. Permanent step 159 was saved
at 02:22:06 UTC, then verified by the dispatch. The finished tracker reports
10670309376 scheduled positions and loss 0.021537965163588524. It contains
158 loss rows, with log index 23 absent. The restarted attempt loaded native
temporary step 24 at 23:23:31 UTC; the final checkpoint proves step 159 was
reached despite the missing metric row. Do not describe this as a complete
tracker history. The final update took 78.712 seconds. Finelog covers all
16 GPU nodes, with a 111449 MiB host peak. The final n94334 arm started its
GPU child at 02:23:47 UTC under dispatch `train-61165b80`, with 472 updates.

The CPU export qualification failed with OOMKilled, exit 137, after restoring
124.94 GiB of parameters in 601.2 seconds. Its 256 GiB allocation was insufficient
for the following conversion/shard-planning phase. Finelog observed a 223282 MiB
peak before termination; sampling missed the final spike. No successful export
was produced. Stop this approach without a larger-memory retry and retain the
planned eight-H100 exporter for when training releases capacity. The failed
CPU launch remains reproducible at source commit 6f2e26673e; remove its launch
option from the current launcher. Its incomplete export request can be resumed
by the original writer using the same checkpoint, production source pin and
destination. Never overwrite a completed export manifest.

Training consumption receipts now cover every size:

| Traces | Raw cache tokens | Assistant-loss tokens | Assistant fraction | Scheduled positions | Nominal cache passes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 15333409 | 5827243 | 0.380036 | 335544320 | 21.8832 |
| 3162 | 48519794 | 18595246 | 0.383251 | 1073741824 | 22.1300 |
| 10000 | 153623892 | 59126691 | 0.384880 | 3355443200 | 21.8419 |
| 31623 | 488044525 | 187690715 | 0.384577 | 10670309376 | 21.8634 |
| 94334 | 1459152813 | 560920503 | 0.384415 | 31675383808 | 21.7081 |

These are planned scheduled positions, not a count of nonpadding assistant
targets actually consumed. Cache-pass ratios are nominal, and exclude any
discarded computation before a preemption restore. Source and SFT recipe stay
fixed. Four arms are verified complete; no Harbor quality scores or final fit
are available, and Phase 2 remains queued.

### 2026-12-13 02:45 UTC — Authorized export retry and concurrent baseline

The direct user instruction authorizes new CPU export roots with 512 GiB RAM
for the four completed sizes, after the 256 GiB qualification failed. Retry
n1000 first using `launch.sh export-cpu 1000
f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`; the new root suffix is `-v2`.
Keep CPU32, disk32 GiB, `JAX_PLATFORMS=cpu`, zero GPUs, the archived writer and
the same incomplete destination. Register every root before submission and
measure the first full export peak before scheduling additional retries.

The user also raises the lane GPU ceiling to 136 while n94334 trains: exactly
128 H100s for training plus one eight-H100 evaluation-serving node. The ceiling
returns to 128 when n94334 finishes. Start the baseline evaluation now with
`launch.sh evaluate 0`, then evaluate each exported size sequentially. This
changes resource concurrency only. Task pins, model/generation settings, agent,
trial counts, analysis and training remain frozen; vLLM compilation and CUDA
graphs remain enabled. No GPU exporter runs alongside the 128-GPU trainer.

At 02:44 UTC the dedicated eval organization was verified through the existing
service key. Inventory reports zero compute- or disk-charged sandboxes and one
failed build consuming no capacity. With the standard 20% reserve, available
CPU quota is 2000 vCPUs, comfortably above the single evaluation's maximum
128 vCPUs (32 sandboxes × 4). Do not delete the unrelated failed build.
The earlier request for direct confirmation is answered by this instruction.

### 2026-12-13 03:10 UTC — Baseline and 512 GiB export accepted

Both registered launches use published source 3b7f65ee50. Iris accepted the
baseline root `sftscale134-eval-n0-v2` at 03:06:40 UTC and CPU export root
`sftscale134-export-cpu-n1000-v2` at 03:06:47 UTC, after roughly twenty minutes
of storage-credential service timeouts. The original requests retried and
completed; no duplicate submissions or infrastructure changes were made.
The service's cause and recovery mechanism are unknown. Operational incident
details belong in Echo; publication is pending because that session's cached
IAP access failed earlier.

Initial inspection at 03:09 UTC shows both roots running. The baseline's
frozen task check passed with AIME60, BFCL123, SWE100 and TB89, before serving
starts. The CPU export is restoring native step 5 under its approved 512 GiB
allocation. Neither observation is a completion or benchmark score. Later
evaluations remain sequential and other CPU retries await this qualification.
Training continues independently: the latest tracker observation reports
31 updates, 2080374784 positions and loss 0.27745116, with approximately
79 seconds/update. The temporary 136-H100 ceiling reverts to 128 at final-arm
completion, as authorized in the preceding entry.

### 2026-12-13 03:31 UTC — First HF export verified; inspect metadata rejection

The n1000 CPU export succeeded in 17m25.68s with a sampled 313054 MiB host
peak (305.7 GiB), below the authorized 512 GiB allocation. Regional `fsutil`
reads verify its completion manifest and index: 39 shards, 20392 split-expert
tensor names, 134157765632 parameter bytes, the expected native step-5 source
and production SHA f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c. The directory
contains `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`.
Export ID: `54ba569c26c1981df3176de157c7e5df30f3eaadb63a7eca41f0f0578452fb21`.
No weight payload was downloaded to the workstation.

HF export: `s3://marin-rno2a/marin/experiments/sftscale134/exports/n1000-v1/hf`
([manifest in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fexports%2Fn1000-v1%2Fhf%2Fexport-manifest.json)).
The other registered CPU export roots were accepted at 03:26:30 (n3162),
03:27:56 (n10000) and 03:28:21 UTC (n31623). They run concurrently with identical
CPU32/512 GiB/32 GiB requests, no GPUs and distinct destinations. Full memory
qualification justified retaining the approved allocation; each still needs
its own success and manifest verification.

Baseline v2 failed before Harbor trials at 03:14:39 UTC. Its eight-H100 worker
loaded the model, completed vLLM compilation/CUDA-graph setup and reported ready
at 03:14:37; the broker's `/v1/models` probe then returned HTTP 400. Cleanup
terminated that attempt's worker and broker. The GPU worker's sampled host peak
was 157756 MiB, so retain its 256 GiB request pending a complete evaluation.
There is no benchmark score to retain or discard.

Three existing metadata-forwarding/auxiliary tests pass. A bounded HTTP probe
inside an existing regional CPU task returns 200 through both Requests and HTTPX
on loopback and advertised addresses, with no proxy environment selected.
The startup traceback lacks the rejection body. Add a bounded 2048-byte response
body as a note on the original HTTP exception, preserving its type and all
serving/scoring behavior. Register one new baseline diagnostic root `-v3` and
keep the frozen configuration, compilation and graphs. The response should
identify the rejected request before any further recovery decision; root cause
is not yet established. Training and CPU exports continue independently.

### 2026-12-13 03:48 UTC — HTTP parser rejection and runtime isolation probe

The instrumented baseline v3 failed before trials at 03:40 UTC with HTTP 400
body `Invalid HTTP request received.` No model score was produced. Further GPU
retries wait for a CPU reproduction of the metadata-serving failure.

The preflight binding has a concrete isolation error: it hand-built a Harbor
`uv run` command without `--isolated`. Iris sets `UV_PROJECT_ENVIRONMENT` to
`/app/.venv`, and both failed coordinators logged 65 package removals and 107
installations while their Python processes were alive. Replace this command
with the existing `harbor_runtime_command`, which preserves the locked Harbor
project while isolating its environment. This corrects the binding regardless
of whether it explains the HTTP parser rejection; the causal link is still
unverified.

`metadata_probe.py` compares shared and isolated preflights on two registered
CPU4/8 GiB/16 GiB roots with no GPUs. Each imports the same parent HTTP stack,
checks the frozen task pins, reports loaded versus installed package versions,
then probes a real Starlette/Uvicorn `/v1/models` endpoint with Requests and
HTTPX. The shared arm deliberately reproduces the old environment mutation
inside its own disposable task. Use `launch.sh metadata-shared` and
`launch.sh metadata-isolated`. Future evaluation roots use `-v4`, but none will
launch until this isolation check is read. Task/agent/model/scoring pins and
vLLM compilation/graphs remain unchanged.

All three remaining 512 GiB CPU export jobs have now succeeded. Their completion
manifests and tokenizers are being checked through an existing regional task;
the n1000 export is already verified. Training continues on the final arm.

### 2026-12-13 03:54 UTC — CPU reproduction confirms the isolation fix

Both CPU probes succeeded as diagnostic jobs; their HTTP results differ:

| Preflight | Coordinator package state afterward | Requests `/v1/models` | HTTPX `/v1/models` |
| --- | --- | ---: | ---: |
| Shared environment | Uvicorn loaded 0.40.0, installed 0.51.0; Requests loaded 2.33.1, installed 2.34.2 | 400 | 400 |
| Isolated environment | All recorded loaded/installed versions remain equal to their initial values | 200 | 200 |

The shared probe reproduces the exact `Invalid HTTP request received.` body;
the isolated probe returns the expected model JSON. Both retain the frozen
four-cohort check. This control/treatment isolates the preflight environment
mutation as the cause of the reproduced parser failure; it does not attribute
the incompatibility to one upgraded package alone. The experiment wrapper now
uses the canonical isolated-runtime helper, which was already correct.
Document that procedure in the existing evaluation README. No scoring, task,
model or generation setting changed, and no benchmark trial was selected based
on these startup failures.

The registered baseline v4 is being launched from published source 53afa5d15f.
Its configuration is otherwise frozen. Daytona eval inventory at 03:53 UTC
again shows zero compute-charged sandboxes and sufficient reserved headroom.
Prior v3 worker/broker jobs are killed before this launch. Retain the temporary
136-H100 ceiling and strict sequential model evaluation.

All four completed native points have verified HF exports. Each contains 39
shards, 20392 tensor names, 134157765632 parameter bytes, the correct native
endpoint and production source pin, context 262144 and the three tokenizer
files. Verification used bounded metadata reads inside an existing regional
task. Export IDs for n3162, n10000 and n31623 are respectively
`c404ff714519340f4caa140c1b6c9fc7603bfe83b2a9031c3a1b4f79dd6432a4`,
`9bc40523e4fc2d799613c0cf71210d0b5a72a002792f64b66d4993fd49f61318` and
`2eb80a2f838057baad07fe30fd5a40790b1444dd649fa525bdd97b88194d3a59`.
Their full sampled CPU host peaks are 312001, 310822 and 309537 MiB, all below
512 GiB. The latest training observation is 63 updates, 4227858432 positions,
loss 0.23702469 and 78.490 seconds/update at 03:51:25 UTC. No quality scores or
final fit are available yet.

### 2026-12-13 04:08 UTC — Serving fixed; bind the Harbor credential alias

Baseline v4 passed serving startup and reached the Harbor executor, confirming
the isolated-runtime correction in the full pipeline. It stopped before trials
at 04:00:27 UTC with `KeyError: DAYTONA_API_KEY`. The named root received the
verified eval key as `DAYTONA_EVAL_API_KEY`, but this experiment calls
`run_evaluation_group` directly. The normal `launch_group` path resolves the
batch's secret aliases before submission; the direct root must supply the
adapter's `DAYTONA_API_KEY` alias too.

Bind both required names explicitly to the same established, repeatedly verified
eval-org key. No key is minted, changed or printed. Before opening serving,
require every name in `batch.secret_env`, so a missing binding fails on the CPU
coordinator. Keep model/generation/task/agent/scoring pins unchanged and use new
evaluation roots `-v5`. All previous serving children are killed before the next
single eight-H100 server starts.

Harbor runtime identity includes the full tracked launch tree. Baseline v4 used
commit 53afa5d15fe4a86fc78f11a978134ee2774be700, tree `f437f37d7b`; a detached
worktree preserves that failed execution. Since no trial has scored yet, pin a
new clean execution worktree at the published credential-binding fix for
baseline v5 and every subsequent model point. Notebook edits stay on the
research branch and must not change that execution tree. Record its exact
commit and tree after publication. There is still no quality result or fit.

Baseline v5 was accepted at 04:13:01 UTC from commit
`fe8a1ca225`, tree `67e5db800b`, with clean provenance. Its official wait is
attached. The execution checkout is
`/Users/benfeuer/Documents/marin-worktrees/sftscale134-eval-execution`;
the recorded Harbor runtime is `harbor @ vendor/harbor#tree=67e5db800b`.
Every scored model must use this unchanged tree. To reproduce the execution
checkout and launch the next point after its predecessor succeeds:

```bash
git worktree add --detach /path/to/evaluation-execution fe8a1ca225
cd /path/to/evaluation-execution
uv sync --frozen
set -a
source /Users/benfeuer/Documents/secrets.env
set +a
# Register the exact root and resources before each submission.
bash logbooks/134-snowball-sft-scaling/launch.sh evaluate 0
# Then 1000, 3162, 10000, 31623 and 94334, strictly one model at a time.
```

The final training arm remained running at 04:11 UTC with 78 reported updates,
5,234,491,392 scheduled positions and loss 0.22073130. All four earlier exports
remain verified; no export retry is needed for them.

### 2026-12-13 04:27 UTC — Forward the standard Daytona egress rules

Baseline v5 passed the secret guard and serving metadata returned HTTP 200 at
04:18:16 UTC, with compilation and CUDA graphs enabled. Harbor trials started,
but provider snapshot access failed before agent execution:
`DaytonaConnectionError: Cannot connect to host app.daytona.io:443`
with `Temporary failure in name resolution`. The coordinator failed at
04:26:56 UTC; none of these provider failures is a benchmark zero.

Bounded DNS checks inside the existing eval root and the training CPU dispatcher
both failed for Daytona while Hugging Face and GitHub resolved. A direct query
to the task's configured resolver, `10.16.0.10`, returned `REFUSED` for
`app.daytona.io.`. The trailing dot did not change the result. This matches the
documented default task egress allowlist, rather than a Daytona quota or account
failure: the Mac's existing eval-org inventory query succeeded at 04:25 UTC and
reported zero charged sandboxes and ample capacity.

The normal `launch_group` submits `batch.egress_allow`, derived from
`shellbox.deployment.DAYTONA_EGRESS`; the custom named-root wrapper also omitted
that binding. Add precisely those standard rules: `app.daytona.io`,
`*.app.daytona.io`, and `s3.us-east-1.amazonaws.com:443`. Keep the default
allowlist and all cluster configuration. Add a CPU-side lookup of the canonical
Daytona API host before opening inference, so an omitted rule fails cheaply.
No public resolver, host-file override, broad egress policy or cluster change is
used for execution.

Register new `-v6` roots before submission and wait for v5 serving cleanup.
There is still no valid scored trial, so a new published clean execution tree
will pin all six model points. Keep the failed v5 tree and records as evidence;
do not reuse their missing infrastructure outcomes in the fit. Existing
production launch code was checked for the secret, egress and environment
bindings bypassed by the named-root wrapper. Training remains independent:
live logs show 87/472 updates at 04:20:43 UTC, with all 16 nodes running and zero
failures or preemptions. Phase 2 remains queued after the final Phase 1 fit.

Baseline v6 was accepted at 04:28:51 UTC after v5's worker and broker were
confirmed killed. The authoritative execution checkout is now
`/Users/benfeuer/Documents/marin-worktrees/sftscale134-eval-v6`, detached at
`c5e7aee9cacaa495d303311260b0d63d16d9f666`, clean tree `689a4067c5`.
All six valid model points must run from this unchanged checkout. The earlier
`fe8a1ca225` instructions preserve the failed v5 attempt only; use
`git worktree add --detach /path/to/evaluation-execution c5e7aee9cacaa495d303311260b0d63d16d9f666`
with the same frozen environment and sequential launch commands above for the
valid series. The v6 root's official wait is attached; its first inspection is
04:30:51 UTC. This acceptance is not a benchmark result.

### 2026-12-13 04:49 UTC — Validate private serving; stop for snapshot capacity

Baseline v6 created Daytona sandboxes and reached Terminus-2 context management.
Its public capability `/tokenize` requests returned HTTP 302 to the Cloudflare
Access login host, causing `ContextManagementInfrastructureError` before model
generation. A bounded comparison from the Mac confirmed that both public
`/v1/models` and `/tokenize` redirect. No edge credential was added and no
Cloudflare policy was changed.

Inside the existing eval root, resolve the same registered endpoint through
`iris_ctx().client.resolve_endpoint('/serve/inference-5f5fe1b0beb94408ba2082c2c93a7c05')`.
Its private `/v1/models` and `/tokenize` both return HTTP 200; the tokenization
probe reports count 12 and context 65,536. Terminus-2 is a host-run `BaseAgent`,
not an installed sandbox agent, and its model requests originate in the Iris
coordinator. The existing inference API already supports
`capability_origin=None` to return this private endpoint. Make that optional
type explicit in `EvaluationBatch` and select it in this experiment with
`dataclasses.replace`. Keep the same agent source, model, tokenizer, chat
template, generation settings, cohorts, trials, seed, hardware and scoring.
The model-config and Iris-vLLM tests pass 70/70; evaluation runner tests pass
44/44. Two earlier test invocations used nonexistent auxiliary-test filenames
and collected nothing; those are not counted as validation.

Before another GPU launch, inspect all primary errors. V6 also reports
`DaytonaValidationError: Snapshot quota exceeded. Maximum allowed: 45`.
The eval-account snapshot inventory has 76 entries: 45 fresh, one stale,
14 unclassified error entries without last-use evidence, and 16 provider-owned
general entries. The prescribed purge preview selects only the one stale,
unreferenced snapshot; applying it and re-inventorying confirms its removal.
Keep the fresh, unclassified and provider-owned entries. Sandbox CPU headroom
does not establish snapshot capacity.

V6 failed naturally and both serving children were confirmed killed; its
official failure wait was collected. No manual cancellation was needed. New
`-v7` roots are registered with the same resources, but **not submitted** while
snapshot capacity is unresolved. Resolve the distinct snapshot requirements
through the canonical `trial_driver.py snapshot-specs` in an existing regional
CPU task before choosing the next action. Do not repeatedly load the model into
a known provider-quota failure. The final training arm continues independently;
its live log reached 103/472 updates at 04:41:47 UTC. No valid quality score or
fit is available, and Phase 2 remains queued.

The regional canonical preflight returned 100 distinct SWE snapshots, 89 for
Terminal Bench and three for BFCL. The combined four-config diagnostic reached
its 120-second command boundary before returning an AIME count; this was a
metadata command, not a training or evaluation job deadline. Neither the SWE nor
Terminal Bench cohort can be fully preflighted under the 45-slot provider cap.
The coordinator has these counts. A capacity choice is pending: raise the eval
account's snapshot quota, or retain 45 slots and stage recovery while respecting
the one-hour cleanup rule. Keep the cohorts frozen and do not switch accounts.

The private-transport fix is published as `2c6861e0d7`; it has not run a GPU
evaluation. V6 cleanup is confirmed: at 04:53 UTC the eval account has zero
charged sandboxes and only the pre-existing unrelated `build_failed` entry.
Training live logs reached 110/472 updates at 04:50:55 UTC, about 78.4 seconds
per update; its 16 tasks remain running with no failures or preemptions. The W&B
summary is stale at the earlier 82-update position count, so live logs are the
current progress evidence while tracker history is checked separately.

Before launching the retry, inspection found the evaluation runner's existing
`EndpointRoute.DIRECT` selector. Use that selector for this experiment's four
host-run Terminus-2 evaluations; it refreshes the private registered endpoint
before each evaluator and after inference recovery. This supplies the validated
private transport entirely through experiment configuration. The shared batch
type and the temporary `capability_origin=None` experiment selection from
`2c6861e0d7` are restored to their prior forms. The earlier implementation never
launched a GPU evaluation. Public capability URLs remain available to other
callers, and no shared inference or edge-access behavior changes.

### 2026-12-13 05:35 UTC — Use the existing snapshot-free provisioning mode

Further inspection found `DaytonaImageBuild.DECLARATIVE` in the existing
Shellbox backend. Its creation branch uses `CreateSandboxFromImageParams`
instead of `ensure_snapshot` / `CreateSandboxFromSnapshotParams`: it builds
the same task image for each sandbox without retaining a named snapshot.
The Harbor adapter forwards `environment.kwargs.image_build` into that factory.
The eval-account operations guide permits declarative builds. This removes the
snapshot-capacity dependency; no quota increase or cohort partition is needed.
The earlier quota-choice question is obsolete.

Set `image_build: declarative` explicitly in all four canonical Harbor policies.
This is a provisioning detail: preserve all task contents, cohort membership,
three trials per task, agent source, model, tokenization, generation settings,
resources and scoring. The unchanged frozen task receipts will be checked again
before scoring. Do not change the error taxonomy or retry unknown outcomes.

Register a zero-GPU qualification root,
`/benfeuer/sftscale134-metadata-daytona-declarative-v1`, before submission:
four CPU cores, 8 GiB RAM, 16 GiB disk, interactive in cw-rno2a, no job timeout,
plus one frozen BFCL sandbox within the existing 4-CPU/8-GiB/10-GiB limits.
`daytona_probe.py` checks every frozen task receipt, starts the first pinned
BFCL environment using the canonical factory, executes a fixed marker command,
and closes its sandbox. It performs no model inference and produces no benchmark
score. Run it through the isolated Harbor helper with the same established eval
key and standard narrow egress rules. Submit the registered baseline v7 only
after this real-account probe succeeds, and freeze one clean execution tree for
all six scored model points.

The qualification root succeeded. At 05:39:38 UTC it verified the unchanged
AIME 60 / BFCL 123 / SWE 100 / TB 89 receipts; at 05:39:55 it reported
`bfcl-irrelevance-103`, `image_build=declarative`, command exit 0, and a closed
sandbox. The registered baseline `/benfeuer/sftscale134-eval-n0-v7` was then
accepted at 05:41:08 UTC. Its root, broker and one eight-H100 worker are running
at the initial check. Actual scored trials are not yet confirmed.

All six valid model evaluations are pinned to the clean detached execution
checkout `/Users/benfeuer/Documents/marin-worktrees/sftscale134-eval-v7`, commit
`7381bea8a6d357698430aaffafb58c6de81ccb2e`, tracked tree `c609798c9a`.
Launch every subsequent `launch.sh evaluate N` from that unchanged checkout;
notebook updates remain on the research branch. The earlier execution trees
preserve failed attempts only. The baseline uses the existing direct private
endpoint selector; all model and agent settings remain frozen.

After the old cached snapshots crossed the one-hour threshold, inventory and
purge preview identified 45 stale, unreferenced targets. Canonical deletion
revalidated them; a later inventory confirms every target is absent. The 14
unclassified error entries and 16 provider-owned general entries remain. This
cleanup is independent of the new snapshot-free evaluation mode.

### 2026-12-13 06:15 UTC — Scored work begins; audit an optional log warning

V7 is making successful private `/tokenize` and `/v1/chat/completions` requests.
A bounded regional read confirms the authoritative result for
`django__django-11138__cAxa2tS`: Terminus-2 version 2.0.0, verifier output
present, reward 0.0, and no primary exception. This is a scored model-work zero,
not a substituted infrastructure failure. The baseline aggregate and full
coverage remain pending. At 05:59 UTC the provider inventory shows 32 charged
sandboxes within the configured concurrency; the unrelated failed-build entry
remains outside that count.

The run emits `TypeError` from the optional agent-log push-back:
`Trial._upload_agent_logs` calls the Daytona adapter with an S3 path, while its
upload method constructs a local `Path`. The framework documents this copy-back
as best-effort and independent of whether a verifier produces a score. Original
agent data remains in object storage: the completed trial's
`attempts/000/agent/trajectory.json` is present.

To check grading impact, inspect the actual frozen task sources in-region.
Across all 372 tasks, 760 verifier files were scanned: SWE 200, Terminal Bench
194, BFCL 246 and AIME 120. No direct references to `/logs/agent`, agent-log
paths, `trajectory.json`, or agent-response files were found. The representative
BFCL and AIME verifier configurations also have no collection commands. Keep
this warning recorded and preserve the same execution tree for every model;
no running code, grading rules or outcome classification is changed.

Training continues independently: live logs reached 172/472 updates at
06:12:13 UTC, loss 0.119 and about 78.9 seconds/update. All 16 training tasks
remain running with zero failures or preemptions. The earlier W&B upload lag
has caught up without intervention. No all-SFT or final-fit milestone has been
posted, and Phase 2 remains queued.

### 2026-12-13 07:24 UTC — Recover the final SFT after a storage-key failure

The final arm failed at 07:19 UTC while starting a temporary step-223 save.
The first observed error is S3 `InvalidAccessKeyId` on `CreateBucket`;
coordination-service connection failures follow. The CPU series root also
fails with that error while reading its distributed lock. Iris reports one
failed GPU task and 15 terminated coscheduled peers, with no preemption. The
cause of the invalid credentials is unconfirmed. No cluster intervention or
manual credential change is made.

Regional reads through the newer baseline evaluation root still succeed.
The final arm has complete permanent checkpoints at steps 1, 100 and 200,
and no temporary checkpoint completion metadata. The checkpoint writer emits
`metadata.json` only in its save commit callback. Select step 200 for recovery;
step 223 is incomplete. The original series root and GPU gang are terminal.

Registered and submitted `/benfeuer/sftscale134-train-n94334-v1`, accepted at
07:24:02 UTC. Its source is the original clean training commit
`f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`, in detached execution checkout
`/Users/benfeuer/Documents/marin-worktrees/sftscale134-train-recovery`.
The root and CPU dispatch each request 2 CPUs, 4 GiB RAM and 8 GiB disk;
the gang retains 16 nodes of 8 H100s, 64 CPUs, 192 GiB RAM and 500 GiB disk.
Priority remains interactive in cw-rno2a, with no job or training-watchdog
deadline. The one 8-H100 baseline server continues under the existing
temporary 136-H100 authorization.

The unmodified launcher retains the same run/output root, W&B identifier
`sftscale134-n94334`, optimizer, data ordering, batch schedule and 472-update
endpoint. Its existing automatic restore searches both checkpoint roots;
actual restoration and resumed progress must still be verified. Replaying
about 23 lost updates increases compute but does not extend the trained
endpoint or nominal data budget. W&B history may include replayed updates;
use native step/position metadata when validating consumption.

Exact recovery command, after registering the root:

```bash
cd /Users/benfeuer/Documents/marin-worktrees/sftscale134-train-recovery
set -a
source /Users/benfeuer/Documents/secrets.env
set +a
bash logbooks/134-snowball-sft-scaling/launch.sh train 94334
```

Baseline SWE independently reached 192/300 result files at 07:17 UTC.
The frozen taxonomy marks one `TmuxExecTimeoutError` and one
`PhaseCancellationError` as infrastructure/missing; agent timeouts and a
model-initiated tmux failure remain scored. Recover known unscored outcomes
only after current drivers stop, preserving scored outcomes and unknown
errors. All evaluation points retain source `7381bea8a6` and tree
`c609798c9a`; this training recovery does not change that runtime. Full
baseline coverage, all-SFT completion, the final fit and Phase 2 remain
pending.

### 2026-12-13 07:38 UTC — Step-200 restore and replay verified

The replacement gang restored the complete permanent step-200 checkpoint at
07:27:10 UTC. All 16 tasks are running without failures or preemptions.
Live logs reached step 207 at 07:36:52 UTC with loss 0.0927; the original
gang logged the same rounded step-207 loss at 06:58:09 UTC. This supports
continuity through the replayed segment. The progress bar's initial rate
includes the restored-step jump; do not interpret its 9.1 seconds/update
as measured post-recovery throughput. W&B still reports the prior step-223
high-water mark while native training catches up.

An existing shared report, [marin#13271](https://github.com/marin-community/marin/issues/13271),
records other S3 key rejections near the configured 12-hour broker lifetime.
The original series root was about 12 hours 28 minutes old at this save
failure. That timing is consistent with expiry, but neither rejected-key
issuance metadata nor the deployed refresh path was inspected. Keep the
underlying cause unconfirmed. A temporary incident draft remains unpublished
because Echo access expired earlier in this session.

Baseline SWE has 237/300 result files at 07:38 UTC, with 234 verifier outputs.
The three infrastructure cases are one each of `AgentSetupTimeoutError`,
`TmuxExecTimeoutError` and `PhaseCancellationError`; they remain unscored.
No aggregate, final fit or Phase 2 result is available.

### 2026-12-13 08:04 UTC — Recovery save succeeds; qualify Harbor resume

The replacement SFT committed temporary step 223 at 07:58:07 UTC, the same
save point at which the original gang failed. Its step-223 loss is 0.0783,
versus the original W&B value 0.0799693. The absolute difference is about
0.00167. A bounded comparison of 22 logged replayed updates, steps 202–223,
has a maximum rounded-log difference of 0.0017; none exceeds the recovery
guide's 0.002 catch-up threshold. Step 201 is absent from that progress-log
sample. W&B retains previously logged values during replay, so native logs
are the source for these comparisons.

Prepared [recover_evaluation.py](recover_evaluation.py) at source
`d2b3d2284a541c7605ec93252a35f2a5bee4f0dd`. It runs as an explicit Python
command string from the unchanged v7 workspace. The harness remains tree
`c609798c9a`; the external orchestration command is separately hashed and
archived with recovery evidence. The qualified command-string SHA256 is
`eedb3b9985d97db1f231cb8515f649ac8d5a3dda330acb670e02cee67d74c01d`.

Canonical per-benchmark resume specifications validate the existing model,
dataset, policy and evaluator identity. New recovery record IDs avoid the
completed-step cache, while their result paths retain the original archives.
Before any mutation, recovery requires every other campaign evaluation job
to be terminal. It copies known unscored trial directories into regional S3
before invoking Harbor's existing cleanup, preserving scored outcomes and
unknown errors. A complete scoreable grid is required afterward. Model,
agent, generation, task and scoring settings remain frozen.

Two real regional read-only plans succeeded in the live baseline CPU task;
the final version reports 300 planned, 290 found and 287 scored SWE trials,
exactly three known unscored trials and no unknown errors. The serving
worker and broker are correctly reported as active. No trial files were
changed, no recovery root was submitted and no additional GPU was allocated.
Five existing canonical recovery and resume-identity test cases pass; the
required lint and type checks also pass. Exact read-only qualification:

```bash
recovery_program=$(cat logbooks/134-snowball-sft-scaling/recover_evaluation.py)
uv run iris --cluster marin task exec /benfeuer/sftscale134-eval-n0-v7/0 \
  --timeout 300 -- uv run --no-sync python -c "$recovery_program" \
  --traces 0 --benchmarks swe100 --recovery-id v1 --mode plan
```

Wait for all four baseline drivers and their serving children to stop before
selecting benchmarks for actual recovery. Register its exact new root and
resources before submission. Baseline SWE has 286/300 result files at the
07:58 UTC bounded observation; full baseline coverage and all later model
points remain pending.

### 2026-12-13 09:03 UTC — SWE first pass completes; Terminal Bench starts

The baseline SWE record reports succeeded at the 08:40 UTC observation,
with 300 attempted assignments and 297 scored. The three infrastructure
outcomes remain missing:

| Trial | Infrastructure exception |
| --- | --- |
| `django__django-13128__ToqgpSH` | `AgentSetupTimeoutError` |
| `psf__requests-2317__Lmw5ALc` | `TmuxExecTimeoutError` |
| `sphinx-doc__sphinx-7757__CGes8Gw` | `PhaseCancellationError` |

The 24 agent timeouts and one model-initiated tmux failure remain scored
under the frozen taxonomy. A succeeded first-pass record does not establish
the study's required complete grid. Recover the known unscored outcomes
after the baseline group and its serving children stop; preserve every
scored outcome. No partial aggregate is used for the primary fit.

Authoritative record: `s3://marin-rno2a/marin/experiments/sftscale134/evals/sftscale134-n0-v1-swe100-c92c157cc3e9514dac1f161be35f375a/record.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fevals%2Fsftscale134-n0-v1-swe100-c92c157cc3e9514dac1f161be35f375a%2Frecord.json)).

Terminal Bench is now active on the same serving node. At 09:00 UTC it has
51/267 result files, 47 with verifier outputs and four known infrastructure
exceptions. BFCL and AIME remain queued. Baseline-wide coverage and the
subsequent five model points are still pending.

The final SFT continues past its replayed segment: native step 270 at
08:59:31 UTC, loss 0.0477, with W&B running and current through 269 logged
loss rows. Finelog's forwarded `iris.task` data for recovery attempt 0 spans
07:25:27–09:00:30 UTC: 1,325 samples cover 14 of 16 GPU nodes, with a
maximum cumulative host peak of 107,762 MiB (105.24 GiB). This is partial hub
coverage, not a full-node measurement. Keep the 192 GiB per-node request.
The temporary 136-H100 ceiling remains in effect until this training arm
finishes, then returns to 128.

### 2026-12-13 11:38 UTC — Monitoring restored; preserve unknown trial

The local Cloudflare Access cache expired at about 10:06 UTC, ending the
three Iris wait clients. Those client authentication failures did not establish
job failure. Independent W&B history continued to advance during the gap.
Authenticated Iris reads succeeded again at 11:13 UTC; the existing baseline
and all 16 training tasks were running, with no failures or preemptions.
Reattached official waits without resubmitting either root.

The recovery SFT committed permanent step 300 at 09:39:12 UTC. Native progress
reached 390/472 at 11:37:00 UTC, with loss 0.0252 and about 78 seconds/update.
The endpoint and all-SFT milestone remain pending.

At 11:37:49 UTC, baseline Terminal Bench has 264/267 authoritative result
files, 248 with verifier outputs; SWE remains 297/300 scored, and the two
controls have not started. These are coverage observations, not aggregate
quality scores. A read-only canonical recovery plan at 11:16 UTC identified
three known unscored SWE trials and, among the then-existing Terminal Bench
results, 14 eligible unscored trials plus one preserved unknown.

The unknown trial, `bn-fit-modify__UFdLjFE`, records `ConnectionError`, cause
`DaytonaValidationError`, category `unknown`, and permanent retry disposition.
Daytona reported failure to resolve the sandbox container IP after three
attempts. The result has a finish timestamp and trajectory completion marker,
but no verifier result. The frozen error taxonomy leaves it unscored, and
canonical resume retains it. This message does not by itself establish whether
the underlying sandbox failure was outside the agent's control. Preserve the
original result; do not force a zero or silently change the taxonomy. Two
`VerifierTimeoutError` results are also unscored under the frozen taxonomy,
which differs from its treatment of `AgentTimeoutError`.

The completed SWE record independently confirms the intended base location,
tokenizer revision, source `7381bea8a6`, Harbor tree `c609798c9a`, TP1/DP8
serving, and 65,536-token context. Keep the immutable v7 execution workspace
for every model point. No recovery root or later model evaluation has been
submitted; full baseline coverage and the scaling fit remain pending.

### 2026-12-13 12:42 UTC — Preserve evidence when recovery remains incomplete

Baseline Terminal Bench now records `infra_failed`, with all 267 assignments
attempted and 250 scored. Its one unknown `ConnectionError` independently
fails the canonical evaluator gate. The other 16 outcomes remain unscored.
The BFCL control succeeded with all 369 assignments scored; AIME is running.
The two final Terminal Bench assignments were `build-pov-ray`, whose frozen
task permits 12,000 seconds each for agent work and verification. No task
limit or campaign watchdog was changed.

Updated the external recovery wrapper to persist receipt links to newly
written records and its coverage audit even when the shared batch fails.
The batch exception still propagates. Missing new records retain their prior
receipt links, and an incomplete grid cannot become a successful recovery.
This keeps evidence of any recovered work when the preserved unknown result
continues to fail the evaluator. The matched Harbor tree and scoring rules
remain unchanged.

The updated command-string SHA256 is
`d11443713ee21bdfab0cc980d8a381f13755231c6be098a60489d3244bd7ee18`.
Required lint and type checks pass. Its read-only regional plan also passes:
SWE has 300 found, 297 scored and three known unscored trials; Terminal Bench
has 267 found, 250 scored, 16 eligible unscored trials and one preserved
unknown. All four task-cohort pins and the canonical resume identity validate.
No recovery root was submitted or trial archive changed. The failure-path
receipt writes await verification during an actual recovery after the current
baseline and serving children stop.

### 2026-12-13 13:28 UTC — All five SFT endpoints verified

All five production arms have complete permanent endpoints. The final recovery
GPU job finished with all 16 tasks succeeded, zero failures and zero preemptions;
its CPU dispatch and root also succeeded. The original series root retains its
historical storage-key failure. The registered replacement completed the same
run, source, configuration and output identity.

| Training traces | Permanent update | Final training loss | Scheduled positions |
| --- | --- | --- | --- |
| 1,000 | 5 | 0.3085668981 | 335544320 |
| 3,162 | 16 | 0.1832082570 | 1073741824 |
| 10,000 | 50 | 0.07235725224 | 3355443200 |
| 31,623 | 159 | 0.02153796516 | 10670309376 |
| 94,334 | 472 | 0.007902726531 | 31675383808 |

The final native metadata records permanent step 472 at 13:25:09.133389 UTC.
Its SHA256 is `9157dc36f89ff1d5b04cac08327cee8c89aa2d22602048a4cb35b831f23aa391`.
Regional validation read every arm's `selected.json`, checked its expected
native path and permanent update, recomputed the metadata digest, and verified
its trace count and scheduled-position budget. W&B marks the final run finished
with all 472 loss rows, indices 0–471 without gaps, and the expected final
position count. The earlier 31,623-arm tracker gap remains documented above;
its native endpoint is valid.

Final selection receipt: `s3://marin-rno2a/marin/experiments/sftscale134/sftscale134/train/94334/2026.12.12.1/selected.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fsftscale134%2Ftrain%2F94334%2F2026.12.12.1%2Fselected.json)).

The temporary 136-H100 ceiling has ended; the limit is again 128. Registered
and submitted `/benfeuer/sftscale134-export-n94334-v1` at 13:27:44 UTC on
`cw-rno2a`: eight H100s, 32 CPUs, 128 GiB RAM and 32 GiB disk, interactive,
with no job deadline. It uses the unchanged training source
`f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`, permanent step 472 and destination
`s3://marin-rno2a/marin/experiments/sftscale134/exports/n94334-v1/hf`.
Export completion and manifest validation remain pending. The first four HF
exports are already verified. Matched Harbor evaluations and the scaling fit
remain pending; training-loss reductions are not agentic quality results.

### 2026-12-13 13:42 UTC — All five HF exports verified

The final exporter succeeded in 12 minutes 41.35 seconds, with zero failures
or preemptions. Its completion manifest was written at 13:40:43 UTC. Regional
checks verified the request digest, permanent step-472 source and metadata
digest, training source `f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`, identical
HF model configuration to n1000, all 39 shard sizes, 20,392 unique tensor names
and 134157765632 parameter bytes. The three tokenizer/template files match
the pinned input files byte for byte. Weight payloads remained in regional S3.

Final export ID: `d7103f9392bc463d48aa2e29eb5ced0bfc8a4f59d7a3bae58442fac591a2324f`.
Manifest: `s3://marin-rno2a/marin/experiments/sftscale134/exports/n94334-v1/hf/export-manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fexports%2Fn94334-v1%2Fhf%2Fexport-manifest.json)).

Finelog's forwarded `iris.task` data covers the export's one node with 12
samples through 13:39:54 UTC. Its sampled cumulative host peak is 71,133 MiB
(69.5 GiB), within the 128 GiB request. The earlier TensorStore restore-budget
peak is a different measurement. Iris reports success and the export checks
pass despite connection-refused messages during JAX coordination teardown.
All five HF endpoints are now verified and available for matched evaluation.

### 2026-12-13 13:58 UTC — Baseline first pass ends; recover known unscored trials

The first pass attempted all 1,116 assignments and scored 1,095:

| Benchmark | Attempted | Scored | Record status |
| --- | --- | --- | --- |
| SWE-100 | 300 | 297 | succeeded |
| Terminal Bench | 267 | 250 | infra_failed |
| BFCL | 369 | 369 | succeeded |
| AIME | 180 | 179 | succeeded |

AIME has 12 scored agent timeouts and one unscored `DaytonaOutputUnavailable`.
The batch root failed at 13:49 UTC because one benchmark step failed. Its
serving worker and broker stopped through the canonical context cleanup.
All original benchmark records remain available; no aggregate quality score
or fit has been published.

Registered `/benfeuer/sftscale134-eval-n0-recovery-v1` before submission; Iris
accepted it at 13:51:50 UTC. It selects the three known unscored SWE trials,
16 Terminal Bench trials and one AIME trial. It preserves the unknown Terminal
Bench result and every scored outcome, including the full BFCL control.
The actual runtime is still source `7381bea8a6`, tree `c609798c9a`. External
orchestration is the published `4afec9c5818960a6cab74d11d9a2d203b760ac20` blob,
command SHA256 `d11443713ee21bdfab0cc980d8a381f13755231c6be098a60489d3244bd7ee18`.
Regional audit reads verify that exact program hash and all 20 failed-trial
result backups. The active-job guard passed before archive changes.

The recovery root requests 4 CPUs, 8 GiB RAM and 16 GiB disk. Its shared server
uses eight H100s, 32 CPUs, 256 GiB RAM and 64 GiB disk; the broker uses 2 CPUs,
8 GiB RAM and 20 GiB disk. Priority remains interactive with no job deadline,
and the total H100 cap is 128. The canonical eval-account inventory before
submission showed zero active sandbox vCPUs against the recorded 2,500-vCPU
limit; one unrelated build-failed sandbox was retained. Recovery retains
declarative builds and the frozen 32-trial concurrency limit. Completion and
the failure-path receipt audit remain pending.

Reproduce the submitted command from a clean checkout of `7381bea8a6`, loading
the same published orchestration bytes without changing that checkout:

```bash
recovery_program=$(git show 4afec9c5818960a6cab74d11d9a2d203b760ac20:logbooks/134-snowball-sft-scaling/recover_evaluation.py)
uv run iris --cluster marin job run --target-cluster cw-rno2a \
  --priority interactive --timeout 0 --no-wait \
  --job-name sftscale134-eval-n0-recovery-v1 --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/134 \
  --description 'Recover known unscored frozen n0 Harbor trials and preserve unknown outcomes' \
  --secret HF_TOKEN secret:HF_READ_TOKEN \
  --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
  --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
  --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
  --egress-allow s3.us-east-1.amazonaws.com:443 \
  --cpu 4 --memory 8GB --disk 16GB --extra cpu --enable-extra-resources \
  -e PYTHONPATH . -- python -c "$recovery_program" \
  --traces 0 --benchmarks swe100 tb2 aime --recovery-id v1 --mode recover
```

### 2026-12-13 14:25 UTC — User amends evaluation scheduling and sealing

The user authorized parallel BATCH evaluations outside the interactive GPU
allocation. Submit the first model and widen when Iris picks it up. The
frozen model, Harbor policy, declarative Daytona builds, and EVAL organization
remain the evaluation inputs. At each inspection, record EVAL vCPU usage
against the account owner's recorded 2,500-vCPU limit.

The user also authorized sealing at 90% scored coverage. Apply the threshold
to each benchmark's assigned trials. Harbor agent timeouts and context-length
errors retain the verifier verdict, or score zero when there is no verifier
result. Infrastructure and unclassified errors remain absent. Agent setup
and verifier timeouts are infrastructure under the [Marin eval policy](https://github.com/marin-community/marin/issues/10197).
The partial-grid fit uses scored trials with a paired task bootstrap that
resamples the missingness pattern alongside task scores. Report assigned-trial
mean and slope bounds so the effect of missing outcomes is visible. The
original slope, R² and leave-one-size-out decision thresholds still apply.

Iris picked up the n1000 BATCH root after acceptance at 14:17:07 UTC. The four
remaining BATCH roots were registered and accepted at 14:17:52–55 UTC. All
five serving workers were running by 14:20 UTC, for 40 H100s in BATCH. Each
root is `/benfeuer/sftscale134-eval-nN-batch-v1`. The [batch launcher](batch_evaluation.py)
replaces only the priority expression in memory for the serving children.
The root CLI also uses `--priority batch --timeout 0`, with the remaining
flags from the frozen `launch.sh evaluate` entry point. Invoke the launcher
as `python -c "$batch_program" --traces N` from clean source `7381bea8a6`,
tree `c609798c9a`, loading the external program before changing directories.
The launch payload used the code beginning at `from pathlib import Path`,
before the archive header and docstring were added. EVAL inventory showed
1/2,500 vCPU in the 14:17, 14:20, and 14:22 UTC inspections during startup.

The [baseline seal](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fevals%2Fseals-v1%2Fn0.json)
was written at 14:20:39 UTC to `s3://marin-rno2a/marin/experiments/sftscale134/evals/seals-v1/n0.json`.
The seal used original result timestamps and the original backups to reconcile
all 1,116 first-pass results. It stores scores, trial source paths and digests,
plus the validated task locks. The later recovery verdicts were excluded.

| Benchmark | Scored / assigned | Scored coverage | Agent timeout zeros | Context-length zeros |
| --- | ---: | ---: | ---: | ---: |
| SWE-100 | 297 / 300 | 99.00% | 23 | 0 |
| Terminal Bench | 250 / 267 | 93.63% | 103 | 0 |
| BFCL | 369 / 369 | 100.00% | 0 | 0 |
| AIME | 179 / 180 | 99.44% | 12 | 0 |

Every timeout zero in the seal had a verifier record. One SWE and one
Terminal Bench agent timeout kept nonzero verifier verdicts. The 21 absent
outcomes include the unknown Terminal Bench connection error. The first-pass
seal was independently re-read and verified before stopping the superseded
recovery using `iris-cancel-own`. Its two serving children also terminated.

### 2026-12-13 14:57 UTC — Phase 2 reconstruction and inputs

The user authorized Phase 2 training alongside the Phase 1 BATCH evals and
analysis. Phase 2 training uses the 128 interactive H100 envelope. Phase 1
BATCH evals run under their separate allocation. Iris jobs have no deadline.

The November 11 OT-Next planning notes report 19.3% to 62.8% pass@1 and
48.4% to 79% pass@8 after four SFT epochs on the 09-21 base. Four epochs
outperformed one, two, and eight at the tested budgets. Raw failed teacher
traces helped most when the teacher never solved the task. One to three
samples per task performed similarly at a fixed token budget. The summary
and follow-up discussions leave the headline run's exact mix, budget,
optimizer overrides, checkpoint, and evaluation manifest unresolved.
[OT-Next evidence summary](https://github.com/marin-community/marin-logbooks/issues/133)

| Setting | Phase 2 pin and provenance |
| --- | --- |
| Base | `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21@fe666478454e79fe6027a0bab0388d9abd68f51a`, OpenMDW-1.1. The published release matches the reported base date. [Checkpoint and tokenizer](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21/tree/fe666478454e79fe6027a0bab0388d9abd68f51a) |
| Teacher and trace source | The historical native stage `openswe_native_v12_g0921` pins `nvidia/Open-SWE-Traces@e192b26a43b8d09f156eeee781aef8e6bd5108ba` and Qwen3.8-27B xhigh MiniSweAgent traces. Use both `scale-swe` and `swe-rebench-v2`, 44 source shards, CC BY 4.0. The planning notes also mention a v2.0 teacher without a recovered link to the headline mix. [Native stage](https://github.com/hrshtv/marin/blob/ea35c4d46295aae0b0405a4028a303fae4562bc6/experiments/june_tpu_67b_a2b/moe/vista_snowball_chat.py#L974-L996), [dataset card](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/blob/e192b26a43b8d09f156eeee781aef8e6bd5108ba/README.md) |
| Mix and budget | Reconstruct the historical stage's documented 11,961-row U/4 arm size with seed 0 and one trace per task. Target 5,981 successes and 5,980 failures, prioritizing tasks with zero successes in the observed teacher pool. Exclude unscored rollouts, all 500 SWE-bench Verified IDs, and source IDs in the pinned Marin trace audit. Preserve the 09-21 template, native parallel tool calls and raw observations. The mix and resulting token budget are reconstruction choices. [Selection code](phase2_prepare.py), [Verified source](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a), [trace audit](https://huggingface.co/datasets/Min-Li/marin-sft-data-audit/tree/fb186cd8902777e24cb4c433398aaec9af0ecd6b) |
| Schedule | Four reported epochs, batch 64, 131,072 context, seed 0, assistant-token loss, BF16 compute and FP32 parameters. Size one nominal epoch as `ceil(eligible_cache_tokens / (64 * 131072))` using the historical formula. Drop over-context documents whole and measure the eligible token count. AdamH uses the native stage defaults of 5e-6 for both learning rates, betas 0.9/0.95, epsilon 1e-8, clipping at 1.0, cosine with 3% warmup and 10% floor, zero weight decay. The headline run's environment overrides remain unknown. [Historical stage and epoch calculation](https://github.com/hrshtv/marin/blob/ea35c4d46295aae0b0405a4028a303fae4562bc6/experiments/june_tpu_67b_a2b/moe/vista_snowball_chat.py#L1165-L1189), [optimizer and precision defaults](https://github.com/hrshtv/marin/blob/ea35c4d46295aae0b0405a4028a303fae4562bc6/experiments/june_tpu_67b_a2b/moe/snowball_chat_recipe.py#L56-L98) |
| Evaluation evidence | The closest published October protocol uses Harbor MiniSweAgent, a fixed random 100 SWE-bench Verified tasks, eight attempts per task, temperature 1, and a corrected verifier that removes only test-patch paths. It reports 19.3% / 46.0% at base. November's exact cohort, seed list, harness revision, generation limit, and trial timeout remain unknown. [October evaluation](https://hrshtv.github.io/blog/plateau-dropping/) |

Registered and submitted the 09-21 base staging root
`/benfeuer/sftscale134-phase2-stage-base-v1` at 14:49:23 UTC from source
`974ac0b4c0152a21a82d139048d0922773fb05f2`. Registered and submitted the
teacher staging root `/benfeuer/sftscale134-phase2-stage-data-v1` at 14:54:51
UTC from source `4c470becd6d2d5ace3dd37bbb9cf63801e0997ae`. The teacher
staging root succeeded after publishing its 44-shard receipt. Each root runs
one 4-vCPU, 16-GiB CPU task, interactive in cw-rno2a with 32 GiB disk and no
deadline. The commands after registration are `bash logbooks/134-snowball-sft-scaling/launch.sh phase2-stage-base`
and the same launcher with `phase2-stage-data`. Inputs go directly to
`s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1`.

### 2026-12-13 15:01 UTC — Training configuration and mixture inventory

The registered preparation root `/benfeuer/sftscale134-phase2-prepare-v1`
started from `566db8ab49aa1985581adaaa133e877a897ed3d9`. Its launch command
is `bash logbooks/134-snowball-sft-scaling/launch.sh phase2-prepare`. It read
107,267 candidate trajectories (49,925 successful, 46,670 failed, 10,672
unscored), found zero matching Verified task IDs, and matched 8,614 source IDs
against the audit exclusions. The selected 5,981 successful and 5,980 failed
trajectories cover distinct tasks. All selected failures are from tasks with
no success in the pinned pool. The native chat template SHA-256 is
`b3f20bc21498407f2815dd1a6c26150192926ccf04f6324ca40a1209bff7d1de`.
These counts precede token-length filtering.

The H100 port uses the tested Long Loop SFT runtime with 16 nodes of eight
H100s, 64 vCPU, 192 GiB RAM and 500 GiB scratch per node, eight-way context
parallelism, and four 16-example microbatches per optimizer update. The
published Vista run used a different parallel mesh. Use capacity 2.0 from
the nearby October Snowball recipe, freeze the imported router biases as
the Long Loop SFT runtime does, and train the router projection under the
native stage default. The port casts imported BF16 weights to FP32
parameters at restore while retaining BF16 compute and no extra learning-rate
multiplier for special tokens. Keep checkpoints at each nominal epoch. The
training receipt records the measured token count, nominal update budget and
scheduled passes through the packed rows. [H100 configuration](phase2_train.py)

### 2026-12-13 15:08 UTC — Phase 2 train launcher submitted

The September staging root succeeded after transferring all 39 weight shards
and publishing its receipt. Iris accepted the registered eight-H100 native
import root at 15:08:03 UTC and the registered training coordinator at
15:08:07 UTC. Both use published source
`0f0fa394026378a05faa1bbcb6c36fae040092b8` in cw-rno2a at interactive
priority. The training coordinator waits for successful completion of the
import and data-preparation roots, then verifies the 502-tensor parity proof
and the token cache before dispatching 128 H100s. Phase 1's five BATCH evals
and the CPU fit watcher continued in parallel. The 15:04:46 UTC inspection
recorded 160/2,500 Daytona EVAL vCPUs in use.

```bash
bash logbooks/134-snowball-sft-scaling/launch.sh phase2-import
bash logbooks/134-snowball-sft-scaling/launch.sh phase2-train 0f0fa394026378a05faa1bbcb6c36fae040092b8
```

For the Phase 2 paired evaluation, the pinned random-100 Harbor cohort used
in Phase 1 is a candidate reconstruction of the historical random-100
cohort. All 100 verifier scripts in its pinned release remove only paths
touched by the test patch, and all 100 task packages declare 3,000-second
agent and verifier limits. The combined verifier inventory SHA-256 is
`e71dbb5329363df3a83fa07bbe0f7bed99941e718f008fdd392a00c16e004d6d`, computed
over the compact JSON list of `[task_id, script_sha256, has_git_clean_fd,
has_only_untracked_comment]` sorted by task ID. The historical task IDs and
timeouts still lack a recovered pin. [Pinned task packages](https://huggingface.co/datasets/DCAgent2/swebench-verified-random-100-folders/tree/0c553bd6d05d451907afb8db31dba84759ccc993)

### 2026-12-13 15:09 UTC — Retry the CPU training coordinator

The first training coordinator exited before submitting GPU work because it
called the transport-level wait method on an Iris client wrapper. The
replacement uses `IrisClient.job(...).wait(...)`, with no deadline. It uses
the same input roots, training configuration, and output destination. The
native import continued on its eight H100s. Iris accepted the registered
replacement root at 15:10:16 UTC from
`dd06240981beec71267576907634b167cbdccaf6`.

Tokenization completed at 15:10:49 UTC. The cache contains 11,961 documents
and 738,921,737 rendered tokens before context filtering. Dropping 784
documents over 131,072 tokens leaves 11,177 documents and 604,838,085 eligible
tokens. The historical nominal-epoch formula yields 73 updates per epoch,
292 updates total, and 2,449,473,536 scheduled positions. The exact
consumption receipt will also record the number of packed rows.
[Mixture receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2-v1%2Fmix-receipt.json)

### 2026-12-13 15:17 UTC — September training running on 128 H100s

The native import completed and verified all 502 HF tensors after reading
back the permanent step-0 checkpoint at 15:15:47 UTC. The registered v2
coordinator consumed that proof and the prepared cache. It dispatched the
trainer at 15:16:04 UTC from source
`dd06240981beec71267576907634b167cbdccaf6`. All 16 eight-H100 tasks were
running at 15:17 UTC with zero failures or preemptions. The first task was
restoring the verified checkpoint when inspected. The launcher recorded
6,231 packed rows. Its four nominal epochs cover 2.9992 passes through the
packed rows at global batch 64. The optimizer budget remains 292 updates.
[Training receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2-v1%2Fruns%2Fsftscale134-phase2-snowball-0921-v1%2Fconsumption.json)

The Phase 1 BATCH roots and CPU analysis continued in parallel. The 15:14
inspection measured 159/2,500 EVAL vCPUs in use, with one published SWE
result for n94334 and no other result files at that inspection.

The prepared paired evaluation uses the 100 pinned task packages and
Harbor MiniSweAgent 2.1.0 at temperature 1 with eight stochastic attempts per
task. This chooses the native MiniSweAgent path with 131,072 context and a
16,384-token reply limit. The packages provide the 3,000-second agent and
verifier limits. Base and SFT share the September native template, serving
settings, cohort, and verifier. The exact historical attempt seeds remain
unresolved. Local Harbor preflight verified this policy. Use the launcher
stages `phase2-export`, `phase2-evaluate base`, `phase2-evaluate sft`, and
`phase2-score` after registration and when each input is available. Keep the
same execution revision for the paired evals and their seal reader. Analysis
reports paired task-bootstrap confidence intervals, scored coverage, and
whole-cohort bounds for missing trials. Pass@8 point estimates use tasks with
eight scored attempts in both arms. [Policy](harbor-phase2/mini-swe.yaml), [scoring](phase2_scores.py)

### 2026-12-13 15:20 UTC — First training updates verified

The GPU trainer completed the first optimizer step, wrote the step-1
checkpoint, and reloaded it by 15:19:10 UTC. All 16 H100 tasks remained
running with zero failures and zero preemptions at 15:19:27 UTC. At the
15:20 inspection W&B showed three finite loss rows, with 0.655979 on tracker
step 0 and 0.680221 on step 2. These are startup measurements for the
292-update run. [W&B run](https://wandb.ai/nyu-dice-lab/snowball-sft-scaling/runs/sftscale134-phase2-snowball-0921-v1)

### 2026-12-13 15:25 UTC — Phase 3 DeepSeek Synthetic trace scaling

Phase 3 tests the December Mochi LoRA study's synthetic data on the lane's
10-05 Snowball initializer and fixed Exp1 MuonH SFT recipe. The published
Mochi result used step 393491 with 6B and 6B+2B LoRA checkpoints. It provides
the source and evaluation protocol for this experiment. The controlled
comparison varies the number of traces on Snowball and measures the frozen
10-05 baseline separately. [Mochi adapter card](https://huggingface.co/ricdomolm/mochi-sft-lora/blob/a11a92253c2ad8855edb2166d30e0019b756275a/README.md)

The source is `ricdomolm/deepseek-synthetic@68135eb233746d430197a9cc2da295a4e4409857`.
Its card identifies DeepSeek V4.1 Flash as the teacher, declares CC BY-NC 4.0,
and specifies non-commercial academic research use. Third-party source
material retains its own terms. The card and author follow-up identify the
first seven splits as the AAII-targeting tranche. Regional staging is
limited to the seven additional splits below. [Pinned data card](https://huggingface.co/datasets/ricdomolm/deepseek-synthetic/blob/68135eb233746d430197a9cc2da295a4e4409857/README.md), [generation code](https://github.com/rdolmedo/synth-data/tree/d1498ae96e77276766eb06f653e2a4a7b3d4d9ef), [Marin evaluation policy](https://github.com/marin-community/marin/issues/10197)

| Split | Seed benchmark | AAII tranche | Phase 3 use (corrected 2026-12-20 user ruling) |
| --- | --- | --- | --- |
| `gdpval` | GDPval | Yes | **OUT** — OOD per `#12156` (`GDPval-AA v2`) |
| `gdp_pdf` | GDP.pdf | Yes | **OUT** — user ruling (GDPval family) |
| `critpt` | CritPt | Yes | **OUT** — user ruling |
| `hle` | Humanity's Last Exam | Yes | **OUT** — OOD per `#12156` (`HLE Diamond`) |
| `scicode` | SciCode | Yes | **OUT** — OOD per `#12156` (`SciCode`) |
| `tb_science_lite` | Terminal-Bench Science Lite | Yes | **IN** — targets upstream `lite` TB-Science pool, not TB-Science 0.1; decontaminated against December ID items + TB-Science 0.1 (70 tasks) |
| `terminal_bench` | Terminal-Bench 2.1 | Yes | **IN** — TB2.1 is ID in `marin-2026-12-10`; decontaminated against December ID items |
| `deepswe` | DeepSWE | No | **IN** — pooled series and DeepSWE-only comparison arm |
| `swebench_pro` | SWE-bench Pro | No | **IN** — pooled series; target-aligned for SWE-bench Pro V2 |
| `swebench_science` | SWE-bench Science | No | **IN** — pooled series; target-aligned for SWE-bench Science |
| `paperbench` | PaperBench Code-Dev | No | **IN** — pooled series; target-aligned for PaperBench Code-Dev |
| `imo_answerbench` | IMO-AnswerBench | No | **IN** — pooled series; target-aligned for IMO-AnswerBench |
| `imo_proofbench` | IMO-ProofBench | No | **IN** — pooled series; target-aligned for IMO-ProofBench |
| `healthbench` | HealthBench | No | **IN** — pooled series; target-aligned for HealthBench |

> **USER RULING (2026-12-20, provenance: direct user decision via coordinator):** The earlier 2026-12-13 exclusion of all seven "AAII-tranche" splits was **never user-authorized**; it relayed a third-party opinion from the dataset author rather than Marin's December evaluation policy (`marin-2026-12-10`, `governance.md`, and `#12156` OOD list). The binding split selection for `ricdomolm/deepseek-synthetic@68135eb2` is the 9 **IN** splits and 5 **OUT** splits above. The original 7-split `pooled-nmax` run is retained as the comparison arm; `pooled-nmax-v2` retrains on the corrected, decontaminated 9-split pool using `main`'s `snowball_sft` entrypoint.

Count a `trace_id` once, retaining its context windows and summaries together.
Keep the loss weights and the response-budget cut semantics from the source.
Use nested sizes 1,000, 3,162, 10,000, 31,623 and the largest eligible pooled
size, with the measured counts recorded after ingestion. The proposed
matched-dose comparison uses DeepSWE only at feasible common sizes, since it
is the available additional split with a seed outside the evaluation panel.
Report both rendered training tokens and trace counts. A contrast between
the pooled and DeepSWE-only arms also changes source composition, so report
it descriptively. Terminal-Bench 2.1 has no corresponding training split in
either arm after the AAII exclusion. Repository, paper-date, and
Olympiad overlap filters are claims from the source card. HealthBench's
generator used aggregate test-set statistics and the card reports no
item-level check. Treat targeted scores as evidence from this experiment and
scope any generalization claims to the comparison data.

The evaluation panel is Terminal-Bench 2.1, SWE-bench Pro V2, SWE-bench
Science, PaperBench Code-Dev, IMO-AnswerBench, IMO-ProofBench, and HealthBench.
Use the published Pi configuration for the agentic tasks, a 132,000-token
context, the response-budget finish notice, and Qwen 3.8 27B where the
grader needs a model. Resolve dataset, task, judge, and generation-budget
pins from the released code and record deviations before scoring. The
evaluation serving and Daytona provisioning changes required for the Reno
port will be documented. Evaluation roots use BATCH priority, declarative
builds in the Daytona EVAL org, and the existing 90% scored coverage rule.
[Pinned evaluation code](https://github.com/rdolmedo/aai-open/tree/31f8d8475fda8559be711f5179efbbb3e3b3acb6)

Phase 2 is already training on 128 interactive H100s. Start the Phase 3
source inventory on CPU while the GPU allocation is occupied. The command
after coordinator registration is
`bash logbooks/134-snowball-sft-scaling/launch.sh phase3-stage-data`. The
root requests four CPUs, 16 GiB RAM, and 32 GiB disk, with zero GPUs and no
job deadline. Inputs and the metadata receipt stay in Reno at
`s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1`.

### 2026-12-13 15:31 UTC — Phase 3 source inventory and first matched dose

The registered Phase 3 source root was accepted at 15:25:44 UTC from
`17f9f8aa00971c16f1eb7c5d1fdb441503ebeaa5`. It succeeded after verifying
all 11 regional Parquet files. The seven staged splits contain 106,558 rows
and 91,630 distinct trajectories within their split namespaces. The
DeepSWE comparison contributes up to 6,177 distinct trajectories before
the positive-loss requirement. No AAII-targeted split was staged.
[Source receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fsource-receipt.json)

The CPU preparation selects deterministic nested, proportional per-split
prefixes. It retains every positive-loss row belonging to each selected
trajectory, including context windows and summaries. Zero-loss-only rows
are excluded from the cache. The Snowball template keeps carried-over
assistant turns in context without training on them, and masks synthetic
closing tokens on budget-cut messages. A local check with the pinned 10-05
tokenizer verified unchanged token IDs for normal, carried-over and
budget-cut turns, with the expected mask for each. The first matched dose
is 1,000 traces from the pooled arm and 1,000 from DeepSWE alone. Prepare
both doses on CPU while Phase 2 uses the full interactive H100 allocation.
[Preparation code](phase3_prepare.py), [publisher loss-mask implementation](https://github.com/rdolmedo/synth-data/blob/d1498ae96e77276766eb06f653e2a4a7b3d4d9ef/m5/ladder_sft/render.py)

The released TB 2.1 runner's later default context is 131,072 tokens. Use
an explicit 132,000-token override to match the author's description of
this experiment. The released IMO graders pin the Qwen 3.8 27B medium
judge arm. Use the single-turn IMO and multi-turn HealthBench task
formats from the release. Confirm the grading profile for each judged
suite before launch. [TB 2.1 runner notes](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/aa_evals/tb21/README.md), [IMO grading](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/m5/imobench/eval_grade.py), [HealthBench grading](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/m5/healthbench/eval/official.py)

### 2026-12-13 15:38 UTC — First Phase 3 caches verified and trainer queued

The two registered cache roots were accepted at 15:31:43 and 15:31:46 UTC
from `ac56f3d9851e15b32fd2367685f7bd59d178e8ff`. Each selected exactly
1,000 distinct trajectories, using the same fixed hash seed. The pooled
cache has 1,134 rows and 35,632,294 rendered tokens. The DeepSWE-only cache
has 2,384 rows and 188,607,021 rendered tokens. This dose matches trajectory
counts and scheduled positions across arms, with a 5.29× difference in
available cache tokens. Treat the pooled comparison as a joint change in
composition and token exposure when interpreting the scores.
[Pooled receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fsubsets%2Fpooled%2Fn1000%2Freceipt.json), [DeepSWE receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fsubsets%2Fdeepswe%2Fn1000%2Freceipt.json)

Iris accepted the registered first-dose coordinator at 15:34:04 UTC from
`88a0eedce136e15b6a6eaa2328a531ba2dbfb750`. The coordinator requests zero
GPUs while it waits for the caches and release of Phase 2's 128 interactive
H100s. It will run the arms sequentially, with five updates and 335,544,320
scheduled positions per arm under the fixed Exp1 schedule. Phase 3 GPU
work remains queued. The Phase 1 BATCH evaluations and CPU fit monitor
continue alongside the Phase 2 trainer and Phase 3 coordinator.

```bash
bash logbooks/134-snowball-sft-scaling/launch.sh phase3-prepare pooled 1000
bash logbooks/134-snowball-sft-scaling/launch.sh phase3-prepare deepswe 1000
bash logbooks/134-snowball-sft-scaling/launch.sh phase3-train-first-dose 88a0eedce136e15b6a6eaa2328a531ba2dbfb750
```

### 2026-12-14 03:28 UTC — Verify endpoints and recover the evaluation pipeline

The Reno audit verified the permanent step, selected path, metadata
digest, training source, and native parameter manifest of all three completed endpoints.

| Endpoint | Checkpoint under `s3://marin-rno2a/marin/experiments/sftscale134/` | Commit time UTC |
| --- | --- | --- |
| September Snowball SFT | `phase2-v1/runs/sftscale134-phase2-snowball-0921-v1/checkpoints/step-292` | Dec 13 17:14:58 |
| Pooled n1000 | `phase3-v1/runs/pooled/n1000/checkpoints/step-5` | Dec 13 17:28:46 |
| DeepSWE n1000 | `phase3-v1/runs/deepswe/n1000/checkpoints/step-5` | Dec 13 17:42:23 |

Training revisions are `dd06240981beec71267576907634b167cbdccaf6` for
Phase 2 and `88a0eedce136e15b6a6eaa2328a531ba2dbfb750` for both
first-dose Phase 3 arms. The audit receipt
`s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/completed-endpoints-v1.json`
includes the full metadata digests and manifest array counts. [Audit receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fcompleted-endpoints-v1.json)

The Phase 1 seal watcher and analyzer received `HeadObject 403 Forbidden`
at 02:33:45 and 02:42:28 UTC on their first polls after 12 hours.
The watcher's first read was the `evals/seals-v1/n1000.json` seal in
`marin-rno2a`. The analyzer exception omitted the key under that seal
prefix. Iris config sets a 43,200-second S3 grant lifetime. Fresh v2 readers
accessed the same bucket and reported all five positive seals missing.
Each original eval driver continued to log model requests while S3 list
and artifact operations returned `InvalidAccessKeyId`. The five final
durable Terminal Bench verdicts arrived between 02:17:03 and 02:17:51 UTC,
12 hours after launch. The synchronized durable-write cutoff and successful
fresh reads support grant expiry. The job logs omit credential identifiers.
[Related Marin incident](https://github.com/marin-community/marin/issues/13271)

Recovered durable verdict counts at 03:14–03:16 UTC are shown below.
One benchmark per positive model had reached its 90% fit coverage guard.
All five had 0/369 BFCL and 0/180 AIME at the inspection.

| Traces | SWE scored / assigned | Terminal Bench scored / assigned | Model scored / assigned | Scored / stored |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 297/300 | 226/267 | 523/1,116 (46.86%) | 99.43% |
| 3,162 | 298/300 | 225/267 | 523/1,116 (46.86%) | 99.62% |
| 10,000 | 296/300 | 229/267 | 525/1,116 (47.04%) | 99.24% |
| 31,623 | 300/300 | 229/267 | 529/1,116 (47.40%) | 99.81% |
| 94,334 | 300/300 | 228/267 | 528/1,116 (47.31%) | 99.62% |

The prevalent terminal reason was agent timeout on both benchmarks. The
recorded verifier verdicts and timeout/context zero counts remain in the
seal input. The n0 first-pass seal is unchanged. Five BATCH control
roots at `/benfeuer/sftscale134-eval-nN-controls-v1` use the original BFCL
and AIME identities on the frozen v7 worktree, with declarative Daytona
EVAL. Iris accepted them 03:17:50–03:18:37 UTC. The original producers were
stopped by exact job ID after all five replacements were accepted. Existing
SWE and Terminal Bench verdicts remain on their original paths. The frozen
Terminal Bench cohort includes an exploit-development assignment. The
remaining Terminal Bench assignments are absent and the benchmark is below
its fit coverage guard. [Task description](https://hub.harborframework.com/orgs/terminal-bench/tasks/vulnerable-secret/1)

The control-aware `seal-watch-v3` and `analyze-v3` accepted at 03:18:48 and
03:19:12 UTC. They use fresh standard grants, instrument exact seal paths,
and have no deadlines. Model sealing applies the stated 90% rule to the
1,116 assigned trials, while the existing per-benchmark guard governs
which fits qualify. At 03:19:41 UTC EVAL reported 221/2,500 vCPUs in use.
Model-wide seals require 476–482 additional valid results. The conditional
seal estimate is one to two hours after recovered control serving is
healthy if the baseline rates transfer and storage commits continue.

Phase 2 uses the same pinned `ae6f6b9389c99a565e356b4f89321d663e296a80`
execution workspace for both Harbor arms and scoring. The base root
accepted at 03:06:55 UTC. The eight-H100 export hit a 192 GiB host OOM
(exit 137) after 4m12s, and the zero-GPU 512 GiB trial accepted at 03:19:30
with the same checkpoint and destination. The SFT eval and score roots
accepted at 03:21:54 and 03:22:17 and wait for that export's success.
Their commands embed [phase2_after_export.py](phase2_after_export.py).

Six Phase 3 cache preparations accepted at 03:06:58–03:07:15 UTC. The
continuation runs pooled 3,162, DeepSWE 3,162, pooled 10,000, DeepSWE 6,177,
pooled 31,623, and pooled 91,630 sequentially. They retain context
parallelism 8 and the 256-sequence update. With eight 8-H100 nodes the
accumulation count is 16 to retain two rows per data rank per microbatch.
This physical topology change keeps aggregate interactive H100 use within
128 alongside Phase 2. Pooled n3162 v1 stopped at the compiled-executable
agreement check before any update. The guarded persistent-cache retry
retains the policy and exact optimizer settings. All six v2 roots accepted
03:23:43–58 UTC from `3d440bfcd51e9eef6e6b0300152cccc17def06e0`.

The two Phase 3 HF exports accepted at 03:16:21 and 03:16:26 UTC. The
BATCH IMO-AnswerBench/ProofBench evaluations for the October base and
both first-dose arms queue behind their inputs. The public judge's pinned
Qwen3.8-27B-FP8 revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`
staged in Reno with 66 matched weight shards. The IMO adapter uses the
author's code for the finish-budget flow and verdict parsers, four
AnswerBench repetitions and eight ProofBench repetitions per item.
It uses Marin-managed vLLM on H100, 131,072 context, the public 399/60-item
CSV pins, and the medium FP8 judge arm. The author used a separate serving
registry and an alternate hardware/runtime configuration. The new adapter
passed local checks of the source hashes, task counts, module imports,
and serving config. Runtime qualification is still pending.
[Protocol source](https://github.com/rdolmedo/aai-open/tree/31f8d8475fda8559be711f5179efbbb3e3b3acb6/m5/imobench) · [Iris adapter](phase3_imo.py)

The four other non-exploit benchmark ports require reference run assets
or resolution of published dependencies. SWE-bench Pro V2 publishes its
data commit, with the author's Pi cache and v2 agent bundle referenced as
cluster-local paths. The Science reference has a separate official timed
patch and verifier workflow. PaperBench's production task list, task
bundle and Code-Dev judging require qualification. The public HealthBench
generator defines several cohorts and the stratified subset algorithm.
The Mochi run's exact cohort has yet to be established. A full
Terminal-Bench 2.1 launch would include the exploit-development assignment.
[Pinned Phase 3 source tree](https://github.com/rdolmedo/aai-open/tree/31f8d8475fda8559be711f5179efbbb3e3b3acb6)

### 2026-12-14 03:35 UTC — Resume durable BFCL writes and restore the qualified training topology

The 03:32–03:33 UTC seal inspections verified 32, 33, 40, 43 and 39
new valid BFCL verdicts at the five positive doses, respectively.
Total scored coverage rose to 555/1,116, 556/1,116, 565/1,116, 572/1,116
and 567/1,116. Daytona EVAL reported 540/2,500 vCPUs at 03:31:44 UTC.
If the subsequent controls progress at the measured baseline rates, the
current seal estimate is 04:30–05:30 UTC.

Both Phase 3 n1000 HF export roots succeeded. The base and pooled IMO
candidate workers started, and the DeepSWE root waits for its verified
export. The registered HealthBench roots accepted 03:32:48–55 UTC
at `4e8281199b4f4b4128d4464a08cd0aebfca3c713`. For HealthBench,
the official 5,000-item file passed its published SHA-256 check.
The author's public student-evaluation algorithm selected 1,000
items by theme and turn count with seed 20261204. The three roots
wait for their corresponding IMO allocations to release, then use
the same FP8 judge and the author's rubric rendering and parsing.
The published Mochi results lack a cohort manifest, so the student
subset is a documented comparison difference.
[Official HealthBench cohort](https://huggingface.co/datasets/openai/healthbench/blob/main/2025-05-07-06-14-12_oss_eval.jsonl) · [Pinned author subset selection](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/m5/healthbench/eval/subset.py) · [Iris adapter](phase3_health.py)

Pooled n3162 v2 passed the executable comparison and reached checkpoint
restore. Global rank 28 then reported a 40.35 GiB allocation failure in
`jit_train_step` at 03:30:53 UTC. The group aborted on the JAX shutdown
barrier at 03:32:55 UTC. The v3 continuation restores the qualified
128-H100 first-dose shape, including the original accumulation count of
eight. The registered v3 roots serially wait for their predecessor, and
wait for the lane's interactive Phase 2 evals and Phase 3 exports to
release GPU capacity. A fresh CPU dispatch starts each dose with the
standard job credential, independently of how long its root waited.
Source `816a0f31d7c86b850dcfe67bde8a740957cbba08`.

### 2026-12-14 10:20 UTC — Phase 1 final sealed scaling result

The regional analyzer completed at 09:49:08 UTC and verified the six
immutable score-seal identities. All six models met 90% overall scored
coverage. The table gives scored/assigned trials and the mean among
scored trials for each benchmark. A timeout retains the verifier verdict
when one ran, or receives zero otherwise. The final columns count
model-limit verdicts equal to zero. Coverage excludes infrastructure
and unclassified outcomes.

| Training traces | SWE-100 | Terminal Bench 2.0 | BFCL | AIME | Model coverage | Agent timeout zeros | Context-length zeros |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 297/300 (36.70%) | 250/267 (12.40%) | 369/369 (68.56%) | 179/180 (46.93%) | 1,095/1,116 (98.12%) | 138 | 0 |
| 1,000 | 297/300 (0.00%) | 226/267 (0.00%) | 369/369 (7.05%) | 129/180 (10.08%) | 1,021/1,116 (91.49%) | 982 | 0 |
| 3,162 | 298/300 (0.00%) | 225/267 (0.00%) | 369/369 (26.56%) | 134/180 (17.16%) | 1,026/1,116 (91.94%) | 898 | 0 |
| 10,000 | 296/300 (0.00%) | 229/267 (0.00%) | 369/369 (34.15%) | 111/180 (36.04%) | 1,005/1,116 (90.05%) | 814 | 0 |
| 31,623 | 300/300 (0.33%) | 229/267 (0.00%) | 369/369 (34.42%) | 121/180 (46.28%) | 1,019/1,116 (91.31%) | 806 | 0 |
| 94,334 | 300/300 (0.67%) | 228/267 (1.75%) | 369/369 (33.88%) | 109/180 (47.71%) | 1,006/1,116 (90.14%) | 772 | 0 |

| Benchmark | Slope (pp/decade) | 95% task-bootstrap CI | R² | RMSE (pp) | Leave-one-size-out RMSE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SWE-100 | +0.34 | [0.00, 0.80] | 0.775 | 0.127 | 0.244 |
| BFCL | +12.49 | [9.54, 15.41] | 0.693 | 5.823 | 11.883 |

**SWE-100 did not reproduce the strong OT-Agent scaling relationship.**
Its observed slope was +0.34 pp/decade against the reported +14.8 and
+13.0 pp/decade at the two Qwen sizes. The null slope is within the
bootstrap interval and the assigned-outcome sensitivity range is
−0.21 to +0.34 pp/decade. The positive-size SWE mean remained below
0.7%, alongside 36.7% at the independently evaluated base, and most
SFT attempts reached the agent timeout. The verdicts therefore
characterize this recipe and harness with substantial model-limit
effects. BFCL improved with size from a low 1,000-trace starting point,
then flattened, with R² below 0.90 and leave-one-size-out RMSE above
5 pp. All BFCL model means were below the base.

Terminal Bench scored 225–229 of 267 trials per positive model
(84.3–85.8%). AIME scored 109–134 of 180 (60.6–74.4%). Both lacked
a confirmatory fit under the 90% per-benchmark analysis guard. The
observed TB2.0 scores were 0–1.75% in the positives against 12.4% at
base. The registered watcher sealed each model once its total crossed
90%. The earliest archived AIME observations at those seals remain
frozen even if the live controls subsequently improve coverage.
Terminal Bench's unfinished cohort includes an exploit-development
assignment and stays partial. Paired task intervals cover evaluation
sampling under one model size, training seed, subset seed and checkpoint
choice. The OT-Agent reference averages multiple checkpoints.

Regional output `s3://marin-rno2a/marin/experiments/sftscale134/analysis-v1/summary.json`.
[Analysis summary and seal digests](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fanalysis-v1%2Fsummary.json)

### 2026-12-14 10:22 UTC — Recover September and DeepSeek Synthetic evaluation

At the read-only 10:20 UTC inspection, the remaining live Phase 1
control roots had 129, 138 and 177 valid AIME results of 180 for n1000,
n3162 and n10000. All scored BFCL assignments were already in the seals.
The n31623 and n94334 control roots succeeded. The late AIME outcomes
remain outside the sealed scaling fit.

The Phase 2 September base finished with 794/800 scored, including
three agent-timeout zeros. Its v2 scorer sealed the base at 10:19 UTC.
The CPU export of the permanent step 292 succeeded. The first trained
model server was ready at 04:20:52 UTC, then the Harbor driver raised
`KeyError: DAYTONA_API_KEY`. The dependency-wrapper launch supplied
the EVAL alias but omitted the exact environment key Harbor expects.
The first scorer stopped when that trained-arm root failed. The
registered v2 eval forwards both environment aliases from the
same EVAL secret. It waits for the active 128-H100 DeepSWE n6177
training gang before dispatching eight interactive H100s. The v2
scorer follows the recovered root and retains the base seal. Both
commands ran from the original `ae6f6b9389c99a565e356b4f89321d663e296a80`
Harbor workspace, with recovery orchestration from
`900f180679b9c3d4b97f344b5412174fe96beb74`.

Five Phase 3 eval failures reached the shared FP8 judge. Its resolved
`max_num_seqs=1024` exceeded the available 831 Mamba cache blocks,
so vLLM stopped before CUDA graph capture. The pooled IMO v2 candidate
loaded from worker disk before its separate judge failed with a Run:ai
file-access error. The replacement configuration stages both services
to Reno worker disk and sets judge `max_num_seqs=128`, preserving
CUDA graphs, model revisions, sampling and benchmark assignments.
Six IMO and six HealthBench BATCH roots accepted from
`d9cf9e54096d99f684fbdbe3c8d9eae917df2ca9`. Each HealthBench root
waits for the paired model's IMO serving allocation to release.

Pooled n3162, DeepSWE n3162 and pooled n10000 completed their
128-H100 runs. The same-region zero-GPU exports for permanent steps
16, 16 and 50 accepted at 10:15:53–59 UTC. The new doses' evaluators
wait for their respective export to succeed. DeepSWE n6177 was
at update 26 of 31 at 10:19:45 UTC. The pooled n31623 and nmax
coordinators remain queued under the serial interactive allocation.

## Final decision

The Phase 1 SWE fit is complete. BFCL has a positive slope and falls below
the prespecified replication criteria. Terminal Bench and AIME are
inconclusive at the frozen coverage. Phase 2 and Phase 3 remain active.

### 2026-12-14 10:32 UTC — Phase 1 correction including the zero-trace base

**The Phase 1 SFT recipe collapsed SWE-100 performance.** The 10/05 base
scored 36.70%. The first three trained checkpoints scored 0.00%, and the
largest reached 0.67%. With all missing outcomes assigned in favor of each
trained model, every SWE-100 dose still trails the base by at least 35.0 pp.
Agent timeouts with zero scores increased from 23/297 scored trials at the
base to 296–299 at each trained checkpoint. BFCL had full coverage and fell
from 68.56% at the base to 7.05% at 1,000 traces and 33.88% at 94,334.

| SFT traces | SWE-100 change (pp) | BFCL change (pp) | TB2 change (pp) | AIME change (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | −36.70 | −61.52 | −12.40 | −36.85 |
| 3,162 | −36.70 | −42.01 | −12.40 | −29.76 |
| 10,000 | −36.70 | −34.42 | −12.40 | −10.89 |
| 31,623 | −36.37 | −34.15 | −12.40 | −0.65 |
| 94,334 | −36.03 | −34.69 | −10.65 | +0.78 |

Each change subtracts the sealed base score. The paired 95% task-bootstrap
intervals at 1,000 traces are [−44.97, −28.72] pp for SWE-100 and
[−68.29, −54.74] pp for BFCL. At 94,334 they are [−44.13, −28.14] pp and
[−41.73, −27.64] pp. The Terminal Bench and AIME changes are descriptive.
Their trained-model coverage was 84.3–85.8% and 60.6–74.4%, respectively,
below the 90% per-benchmark fit threshold. Missing-outcome bounds allow either
sign for the Terminal Bench changes and for AIME at the top three doses.

The earlier result emphasized a regression on the five positive sizes. The
revised fit includes all six points. It estimates a level at zero traces,
a step at the first measured dose, and a slope in `log10(traces / 1000)` at
positive doses. Zero contributes directly to the level and step. The fitted
step pools information across the positive doses. The observed change table
uses each scored mean directly.

| Benchmark | Fitted 0→1k step (pp) | 95% task-bootstrap CI | Post-SFT slope (pp/decade) | Joint R² | Joint RMSE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SWE-100 | −36.83 | [−45.16, −28.78] | +0.34 | 0.99993 | 0.116 |
| BFCL | −53.78 | [−60.08, −47.52] | +12.49 | 0.914 | 5.316 |

The joint R² includes the large base-to-training step. Holding out the single
base observation makes that step unidentifiable. The trained-dose held-out
RMSE is 0.244 pp for SWE-100 and 11.883 pp for BFCL. The SWE post-SFT slope's
95% interval is [0.00, 0.80] pp/decade, below the OT-Agent reference slopes of
+14.8 and +13.0. The observed regression in SWE-100 and BFCL is the main
Phase 1 finding for this recipe and harness. Task intervals cover evaluation
sampling under one training and subset seed.

Registered zero-GPU Iris root `/benfeuer/sftscale134-analyze-with-base-v1`
ran in Reno with four CPUs, 8 GB RAM and no deadline. Reproduce from
`425bc7034d` with `bash logbooks/134-snowball-sft-scaling/launch.sh analyze-with-base`.
All six input seal digests, scored means and positive-dose fit outputs match
the original collection. The corrected summary has pairwise bootstrap
intervals where both arms meet coverage and missing-outcome bounds for all
four benchmarks. [Corrected summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fanalysis-v2%2Fsummary.json)

### 2026-12-14 10:45 UTC — Preliminary Phase 1 result and response-format audit

Issue #134 now marks the fit **PRELIMINARY — suspected evaluation or
response-format artifact**. The Phase 1 n1000 and n3162 control roots and
Phase 2 trained-arm eval and paired scorer were stopped at 10:35:59 UTC.
Iris confirmed the roots and serving children were terminal. The existing
seals document the observed run. Interpretation as a dose-response result is
on hold.

#### In-region trajectory and timing audit

The audit selected ten sealed agent-timeout zeros on each benchmark for each
trained endpoint by hashing trial names with a fixed salt. The base sample
was five sealed trials per benchmark before filtering on outcome. The first
read found only the promoted result records. The second followed the selected
attempt URIs and recovered 50/50 trajectories. It checked the sampled result
digests against the immutable seals. This is a timeout-conditioned sample
for the trained models and a descriptive contrast with the base.

| Arm / benchmark | Trials | Agent-timeout trials | Recorded turns | Median turns per trial | Median output tokens per recorded turn | Accepted JSON | Pre-JSON text warnings | Trials with task complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base SWE-100 | 5 | 0 | 302 | 58 | 175 | 302/302 | 0 | 5 |
| Base TB2 | 5 | 2 | 831 | 81 | 118 | 831/831 | 0 | 3 |
| n1000 SWE-100 | 10 | 10 | 11 | 1 | 49,725 | 10/11 | 10 | 0 |
| n1000 TB2 | 10 | 10 | 3 | 0 | 17,436 | 3/3 | 3 | 0 |
| n94334 SWE-100 | 10 | 10 | 36 | 3 | 16,535 | 36/36 | 36 | 0 |
| n94334 TB2 | 10 | 10 | 21 | 2 | 1,529 | 20/21 | 21 | 0 |

Harbor accepted 69/71 recorded trained turns even with 70 pre-JSON
warnings. A warning can coexist with parsed commands. The archive stores
parsed summaries and feedback, so original literal-tag usage and closure
are unobservable across the historical responses. Two stored trained messages
contain an opening marker and one also contains a closing marker. Per-call
finish reasons are unobservable because episode logging was disabled.
Per-turn ATIF token deltas can aggregate multiple provider calls after a
length recovery. The 147,929-token maximum is a turn total that can include
retries under the 16,384-token per-call cap.

| Trained arm / benchmark | Median agent wall time (s) | Median recorded API time (s) | Trials with API timing | Median requested command duration total (s) |
| --- | ---: | ---: | ---: | ---: |
| n1000 SWE-100 | 3,001.4 | 10.1 | 9/10 | 1.10 |
| n1000 TB2 | 901.5 | 13.8 | 4/10 | 0.00 |
| n94334 SWE-100 | 3,001.3 | 114.3 | 10/10 | 3.10 |
| n94334 TB2 | 902.4 | 61.3 | 10/10 | 1.75 |

Recorded blank-command waits totaled one second for the 40 trained trials.
The stored durations are requests, and historical traces lack actual command
wall times. The harness records a dispatch duration only after the API call
returns normally, so failed, truncated and cancelled requests can be missing
from API time. The sampled stalls follow very few recorded turns, with
little requested terminal wait and large output-token totals. The samples
support investigating generation and retry stalls. They cannot attribute
the outstanding wall time precisely among generation, engine queueing,
retries and the final cancelled interaction. The prefix warning alone is
insufficient to explain the timeouts. [Per-turn and per-trial metrics](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-audit-v2%2Ftrajectories-metrics.json)

#### Protocol comparison with OpenThoughts-Agent

“Published configuration” refers to the public OT-Agent repository at
`29172c8e9638b10214d474837a387a765d3a6abb`. The #132 archive analysis
identifies Terminus-2 but does not establish that its historical scale
cells used that exact repository revision. [#132](https://github.com/marin-community/marin-logbooks/issues/132) · [Paper, Appendix G](https://arxiv.org/html/2606.24855v1#A7) · [Public 32K configuration](https://github.com/open-thoughts/OpenThoughts-Agent/blob/29172c8e9638b10214d474837a387a765d3a6abb/hpc/harbor_yaml/eval/eval_ctx32k.yaml)

| Field | Snowball Phase 1 | OT-Agent evidence | Match |
| --- | --- | --- | --- |
| Harbor version and code | 0.8.1, vendored tree `c609798c9a` | Public lock has 0.8.1 at `83709b4`. Historical per-fire source unknown. | Version matched in public code. Exact historical runtime unknown. |
| Terminus-2 version and code | 2.0.0, vendored OpenAI-backed runtime | Public lock's agent reports 2.0.0 and defaults to LiteLLM. #132 verifies agent name for the fitted jobs. | Version label matched in public code. Runtime/backend mismatched in the published code. |
| Temperature | 0.7 | Appendix G omits the scaling fires' value. The 0.7 cited for OpenSWE parity is a separate baseline. | Unknown |
| Context | 65,536 | Appendix G and public 32K config give 32,768. | Mismatched |
| Per-call output cap | 16,384 | Appendix G and public 32K config give 16,384. The separate public 100-task config uses 8,192. | Matched to the published paper protocol. Per-fire override unknown. |
| Proactive compaction | 8,000 free tokens by vendored agent default | Appendix G gives 2,048. The public 32K config gives 4,096. | Mismatched |
| Agent execution time | Task-defined timeout at default multiplier. Sampled SWE trials cluster around 3,001 seconds and TB2 around 902 seconds. | Appendix G gives 2× for 8B and 16× for 32B, capped at two hours. Public generic 32K config starts at 8×. | Mismatched policy. Exact per-task OT-Agent limits unknown. |
| Whole trial and verifier | Harbor separates agent and verifier phases. No Iris job deadline. | Public 32K config leaves verifier override and cap unset. Appendix G specifies the agent-time cap. | Exact historical whole-trial and per-task verifier limits unknown. |
| Serving reasoning | Grug extracts native `<|start_think|>` blocks. Literal tags can remain in visible content. | Qwen3 uses its native think markers. Public OT-Agent Qwen3 serving configs select the Qwen3 parser. | Mismatched in the published configs. Exact historical runtime overrides unknown. |
| Reasoning in history | Vendored Terminus-2 defaults to interleaving off. Native reasoning is omitted, while any literal text in content remains. | Public 32K config enables interleaved thinking. | Mismatched in public config. |
| Trials per task | 3 | Paper and public config give 3. | Matched |

[OT-Agent Harbor lock](https://github.com/open-thoughts/OpenThoughts-Agent/blob/29172c8e9638b10214d474837a387a765d3a6abb/uv.lock) · [Locked Terminus-2 source](https://github.com/marin-community/harbor/blob/83709b4aa03c2b9a92d8d78a8c12157b31d1e461/src/harbor/agents/terminus_2/terminus_2.py) · [Snowball SWE policy](harbor/swe100.yaml) · [Snowball TB2 policy](harbor/tb2.yaml) · [Snowball serving policy](model-n94334.yaml)

#### Matched diagnostic

The smallest reversible fix normalizes one leading, closed literal reasoning
block when a stop-finished chat response contains a complete JSON object
after it. It moves the block into the structured reasoning field before the
assistant message is saved or parsed. The existing history policy omits
structured reasoning. Unclosed or malformed output remains observable in
the diagnostic. Both arms retain the same weights, tokenizer, generation
budgets, task time limits and verifier. The test enables episode logs and
per-turn command wall times in both arms. Normalization cannot recover tokens
already generated and does not fix first-turn nontermination. If the pilot
identifies that as the main problem, a training-time conversion to native
reasoning markers is the next hypothesis to test.

One n94334 serving worker runs the two Astropy bug fixes and two explicitly
reviewed TB2 tasks (numerical eigenvalues and chess move generation), one
trial per arm per task. A preflight checks the exact four task digests per
arm against the frozen manifest before serving. Compare command completion,
pre-JSON warnings, finish reasons, token use and agent-timeout outcomes. An
eight-trial diagnostic can demonstrate a mechanism but provides no scaling
estimate. The audit and protocol findings were sent over Rhizome before
launch. Pilot source `a2d5051b38`. Registered Iris root
`/benfeuer/sftscale134-format-pilot-n94334-v1` was accepted at 10:45:10 UTC,
Reno BATCH, one 8-H100 worker, no Iris deadline. Validation is pending.
Iris logs confirmed that all four policy preflights resolved the exact
reviewed tasks against their frozen digests by 10:46:01 UTC.

### 2026-12-14 10:50 UTC — Localize the historical timeout gap

The timing readback measured the share of each individual trial after its
last persisted trajectory step, then took the median within each stratum.
The median shares were 49.1% at n1000 SWE, 99.7% at n1000 TB2, 26.8% at
n94334 SWE and 29.6% at n94334 TB2. Respectively, two, seven, zero and one
trials had no persisted agent turn at all. Where normal API return timing
existed, median timed API calls accounted for 0.34%, 0.88%, 3.81% and 4.51%
of agent wall time. As a contrast, base medians were 45.4% and 43.0% in
normally returned calls on SWE and TB2. The sampled SWE cap was exactly
3,000 seconds. Sampled TB2 caps ranged from 600 to 3,600 seconds.
The historical configs had no whole-attempt timeout or agent multiplier
override. The gaps measure elapsed time, including cancelled or retried
interactions that cannot be reconstructed as timed provider calls.
[Timing breakdown](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-audit-v2%2Ftiming-breakdown.json)

### 2026-12-14 10:54 UTC — Retry the matched pilot after Daytona DNS failure

Pilot v1 reached serving, then both matched SWE evaluations hit temporary
name-resolution failures at `app.daytona.io` during sandbox creation. Their
four attempts produced zero scored trials. The provider wrapper surfaced
`MachineOperationFailed`, followed by log-copy failures from environments
that had never started. The GPU worker and broker were released. The retry
explicitly allows the same Daytona endpoints and task-object host as the
original evaluation launcher. A DNS preflight now runs before GPU allocation.
The v2 root was accepted at 10:53:07 UTC, published source `68538f910a`. All
four config and frozen task-digest checks passed by 10:53:53 UTC.

The 81 existing Harbor OpenAI transport tests passed. An offline transport
check also confirmed that only the enabled stop-finished arm normalizes the
prefix, its history contains the action JSON, the option is never forwarded
to vLLM, and length-truncated responses retain their original text and error
behavior.

### 2026-12-14 11:07 UTC — Confirm the export dropped the end-of-turn stop ID

The first available provider logs from the live v2 SWE pilot had eight
responses with a closed literal `<think>` prefix, a complete Terminus-2
action object and a literal-looking `<|eot_id|>` immediately after the
object. Four ran to the 16,384-token cap. Their trailing text had roughly
40,000–59,000 characters at the per-arm medians. The other four finished
with reason `stop` and had only the 10-character end marker after the
object. That suffix prevented the strict JSON-only prefix normalization
from activating. The literal reasoning prefix can add parser noise, while
generation continuing after the completed action consumes the token budget.

The actual 94,334-trace cache uses a single special token at assistant turn
end. The first three cache rows ended all 16, 21 and 17 assistant loss spans
with ID **128009**. The training, base and exported tokenizers all encode
`<|eot_id|>` as this same special ID. The staged base model's
`generation_config.json` specifies EOS IDs **[128001, 128009]**. The n94334
export omits that file and its model `config.json` supplies no EOS ID.
Its tokenizer config declares `<|end_of_text|>` (128001) as EOS. The
custom export path writes a model config and copies tokenizer support files
without carrying over the base generation config. This is an export/serving
termination defect. The cache evidence does not call for retokenizing EOT.
[Cache IDs and assistant masks](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-pilot-v2%2Feot-cache-audit.json)

On one saved prompt from each Astropy task, explicit stop ID 128009 stopped
both live n94334 responses with that exact stop reason, at 207 and 332
output tokens in 3.6 and 4.6 seconds. A stop-string probe also terminated
at the marker. Both stop mechanisms produced a complete action object on
one of the two prompts. The other prompt exposes a remaining format or
policy-quality problem. The probe used fixed sampling seed 134; its requests
are a mechanism check against the published model endpoint, without claiming
task success or a paired score improvement against the earlier pilot draws.
[vLLM sampling parameters](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) · [Live stop checks](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-pilot-v2%2Flive-stop-mechanisms-swe-v1.json)

Stopped v2 once its strict prefix-only treatment had exposed the missing EOS
configuration and the direct checks were complete. Registered and submitted
v3 at 11:07:07 UTC, from source `0903485279`, with the same checkpoint,
four tasks and eight total trials. Both arms now explicitly request the
base EOS IDs as serving stop token IDs. One arm additionally moves the
leading literal reasoning block into the reasoning field. This compares the
parser change under corrected termination on both SWE and TB2. The live
mechanism checks and retry registration were sent over Rhizome before the
retry. Phase 1 and Phase 2 remain paused outside the diagnostic.

A regional inventory verified the same omission in all five Phase 1 checkpoint
exports. The Phase 2 September SFT export also lacks `generation_config.json`
and model EOS IDs. Both the October and September base generation configs
specify `[128001, 128009]`. The resume fix for future evals is to restore the
base EOS IDs through serving or versioned export metadata, then retain the
matched comparison for any reasoning-format changes. [Phase 1 export EOS inventory](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-pilot-v3%2Fexport-eos-inventory.json)

### 2026-12-14 11:15 UTC — Live stop and parser validation on SWE and TB2

All eight trials opened their safe pinned sandboxes and began inference.
With the base EOS IDs restored, the first regional snapshot retained 98
provider responses across both benchmarks and arms. All 98 reported stop
reason 128009 and zero reached the output limit. This snapshot reads the
last saved wire response for each of the first 32 episodes per trial. It
does not estimate full trial pass rates.

Replay used the exact Terminus-2 parser on each captured response before
and after prefix normalization. Of 98 retained responses, 53 had a single
closed leading reasoning block followed by a complete JSON object. On all
53, normalization removed the pre-JSON warning and preserved parsed commands,
completion flags and parse success/error status. The fix therefore removes
the format warning on its supported response form. The largest quality
effect still needs the final benchmark verdicts. [Live parser and stop metrics](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-pilot-v3%2Flive-parser-replay-summary.json)

### 2026-12-14 11:22 UTC — First matched verifier results with corrected EOS

| Slice | Original n94334 seal | EOS restored | EOS restored + reasoning normalization |
| --- | --- | --- | --- |
| Two Astropy SWE-100 tasks | 0/6 passed, six agent timeouts | 2/2 passed | 2/2 passed |
| TB2 largest-eigenval | 0/3 passed, three agent timeouts | Verifier zero, clean completion | Verifier zero, clean completion |
| TB2 regex-chess | 0/2 scored passed, two agent timeouts | Running | Running |

The two matched SWE arms finished at 11:18 and 11:21 UTC. Both versions
solved both tasks with the same trained weights and restored EOS. The
largest-eigenval trials reached the verifier in both arms and scored zero.
The original seals illustrate behavior before restoration on the same tasks
with three planned repetitions and partial TB2 coverage. The pilot has one
attempt per task and arm. The sample supports restoring EOS for a valid
agentic comparison. It leaves the effect of reasoning normalization on
benchmark quality unresolved. Resetting the served EOS IDs fixes the
observed overrun without changing model weights. The Phase 1 fit remains
preliminary pending a corrected evaluation design and authorization.
[Original sealed outcomes for the reviewed tasks](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fformat-pilot-v3%2Fcomparison-sealed-v1.json)

### 2026-12-14 11:42 UTC — Repair the exports and supersede the Phase 1 fit

The missing generation EOS metadata invalidates the original Phase 1
training-dose fit. The October n0 first-pass seal and the September base seal
remain the paired base records. The pilot isolated the failure with identical
trained weights, including 2/2 SWE verifier passes in each EOS-restored arm.
Use the original Harbor source in the main rerun, with literal `<think>`
normalization off. The pilot remains the reasoning-format sensitivity check.
[Experiment issue](https://github.com/marin-community/marin-logbooks/issues/134) · [Marin exporter bug](https://github.com/marin-community/marin/issues/13422)

The export writer now reads EOS IDs from the pinned initializer, uses them in
the export identity, and writes `generation_config.json` before completing the
manifest. `tests/sft/test_snowball_export_eos.py` exercised a real CPU export
and verified that Transformers loaded both stop IDs. One test passed. Source
`3842223e5395585b5ec7b77c40adec71daa752ce`.

The regional metadata job succeeded at 11:33 UTC. All 11 completed SFT
exports lacked the EOS list, spanning five Phase 1 doses, the Phase 2
September dose, Phase 3 pooled doses 1,000/3,162/10,000 and Phase 3 DeepSWE
doses 1,000/3,162. It wrote and read back `[128001, 128009]` on every export.
The only checkpoint writes were to `generation_config.json`. The repair
receipt records the SHA-256 of each original manifest, which the job
re-read byte-for-byte after the write. All 11 generation configs have
SHA-256 `5d414c9426b62fe00d9d91e9e5c08bbbdd709006b61047c77c545a7566e331e5`.
[Per-export receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Feos-repair-v1%2Fmetadata.json)

The rerun uses source `66f67e2d47329e2d89ff1ed47f0a1455caa44732`, with
the same vendored Harbor tree `063e0b6672de2d8fe76aad257afa3e3b6e572f55`
as the first pass. It stages export files together on the Reno serving node
and checks each live candidate before the first trial. The probe forces token
128009 without per-request stop IDs, then requires `finish_reason=stop` and
`stop_reason=128009` and archives the receipt. Phase 1 and Phase 2 keep their
original task and repetition settings except for the Phase 1 Terminal Bench
scope. The corrected Terminal Bench slice contains two pinned tasks
(`largest-eigenval`, `regex-chess`), with three attempts each. The slice is
diagnostic because the full cohort includes exploit-development work. The
analysis retains the 89-task coverage denominator and does not fit this slice
as a full Terminal Bench result.

The coordinator registration `d70f85d22b40645e6e0c211a72aa8382` preceded
26 accepted roots at 11:38–11:39 UTC. All root names carry
`/benfeuer/sftscale134-`. Run through Marin to `cw-rno2a`, with no job
deadline, coordinator shape 4 CPU/8 GB/16 GB, `--extra cpu`,
`--enable-extra-resources` and `-e PYTHONPATH .`. For the Harbor roots forward
`HF_TOKEN=secret:HF_READ_TOKEN` and both `DAYTONA_EVAL_API_KEY` and
`DAYTONA_API_KEY` from `secret:DAYTONA_API_KEY`, permitting egress to
`app.daytona.io`, `*.app.daytona.io` and `s3.us-east-1.amazonaws.com:443`.
Phase 3 IMO and HealthBench use the HF secret and the original pinned judge.

| Roots after lane prefix | Priority | Command after `-- python` |
| --- | --- | --- |
| `repair-export-eos-v1` | interactive | `logbooks/134-snowball-sft-scaling/repair_export_eos.py` |
| `eval-n{size}-batch-eos-v1` at 1,000/3,162/10,000/31,623/94,334 | batch | `logbooks/134-snowball-sft-scaling/evaluate.py --traces {size} --eos-repaired` |
| `phase2-eval-sft-v3` | interactive | `logbooks/134-snowball-sft-scaling/phase2_after_export.py sft --eos-repaired --wait-for-training` |
| `phase2-score-v3` | interactive | `logbooks/134-snowball-sft-scaling/phase2_after_export.py score --eos-repaired` |
| `phase3-eos-export-{arm}-n{size}-v1` for DeepSWE max, pooled 31,623 and pooled max | interactive | `logbooks/134-snowball-sft-scaling/phase3_export.py {arm} {size} --after-training` |
| `phase3-eval-{arm}-n{size}-imo-eos-v1` and `phase3-eval-{arm}-n{size}-health-eos-v1` for all eight trained arms | batch | `logbooks/134-snowball-sft-scaling/phase3_{imo,health}.py {arm} --size {size} --eos-repaired` |

Each future Phase 3 CPU export waits for the corresponding permanent
checkpoint before submitting its 32 CPU/512 GB/32 GB child. The Phase 2
interactive candidate waits for the active 128-H100 training allocation.
Each Phase 3 HealthBench candidate waits for the matched IMO run to release
its GPUs. Original unpatched trained Phase 3 verdicts are excluded.

The seal watcher and fitter were separately registered
(`4b073422e6732819117b7f4b4921d3fa`) and accepted at 11:41 UTC,
source `e60619b4e4`. Both use zero GPUs at BATCH priority. The watcher
runs `seal_evaluation.py --watch --repaired-runtime 'harbor @ vendor/harbor#tree=7ef58cf63f'`
and logs Daytona EVAL vCPU use. The fitter runs
`collect.py --wait-for-seals --watcher sftscale134-seal-watch-eos-v1 --repaired-runtime 'harbor @ vendor/harbor#tree=7ef58cf63f' --destination s3://marin-rno2a/marin/experiments/sftscale134/analysis-eos-v1`.
It joins the immutable n0 seal to repaired trained-model seals for the
zero-trace baseline, first-dose step, and positive-dose slope. The
coverage threshold is 90% across assigned trials. Preserve timeout and
context-length verifier verdicts when present and otherwise score them
zero. Infrastructure and unclassified errors remain missing.

### 2026-12-14 11:49 UTC — Verify serving and recover the Phase 3 IMO runner

Live vLLM probes on all five Phase 1 exports and all five previously
completed Phase 3 exports produced `token_ids=[128009]`,
`finish_reason=stop` and `stop_reason=128009` without per-request stop
overrides. The probe receipts live under `evals-eos-v1/probes/` in Phase 1
and `phase3-v1/evals-eos-v1/imo/<cohort>/probe.json` in Phase 3. Phase 1
Harbor requests are receiving HTTP 200. At its first inspection the
watcher reported 87/2,500 Daytona EVAL vCPU. The Phase 2 trained export's
live probe is queued with the eval. Pooled n31623 training was at step
31/159 at 11:46 UTC and held the 128 interactive H100s. Iris estimated
roughly five hours to training completion from the reported step rate.

The earlier Phase 3 base IMO launch got both services ready, then failed
at the author's response-budget serializer because its template and
student tokenizer paths referred to the author's local filesystem.
`d9c84d47c0` binds the same template from the pinned public checkout and
uses the staged October Snowball tokenizer. It preserves the already
pinned Super tokenizer, the clipping policy, and the actual serving
template. A local check exercised completion and truncation using both
published tokenizers. The same check now runs in-region before GPU
allocation. [Author template](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/sft_snowball/snowball_chat_template.jinja) · [Author budget module](https://github.com/rdolmedo/aai-open/blob/31f8d8475fda8559be711f5179efbbb3e3b3acb6/tb_agents/response_budget.py)

The lane cancelled the eight trained IMO `-eos-v1` roots and retained
their EOS probe receipts. Registration `5cd0216ee4daf17d3a90902f60b59f1b`
preceded acceptance of all eight trained IMO `-eos-v2` roots and
`phase3-eval-base-imo-v4` at 11:46:50–11:47:10 UTC. They use the same
Phase 3 commands and BATCH envelope, with `base` as the only script
argument for base IMO. The HealthBench roots use an independent
generation and grading path. The base HealthBench job was serving
successfully during this check. Corrected benchmark scores are pending.

The combined exporter and evaluation regression run passed all 114
tests in `tests/sft/test_snowball_export_eos.py`,
`tests/evaluation/test_harbor_runner.py` and
`experiments/evaluation/test_launch.py`.

### 2026-12-14 12:05 UTC — Stage HealthBench before inference startup

All five ready trained HealthBench runs reached inference after passing
the live EOT probe. They then hit the same DNS failure in the coordinator
when the official Azure dataset URL was opened after GPU startup. The base
HealthBench run had already fetched that input successfully. The three
trained HealthBench jobs still waiting for exports were stopped before
allocation.

With `08bc6d5bf4`, a single zero-GPU job downloads the official release
to Reno S3 through an explicit allowlist and checks the original SHA-256.
`/benfeuer/sftscale134-phase3-stage-healthbench-v1` succeeded at 12:04:29 UTC
and wrote the checksum-addressed release. The eight replacements are
`/benfeuer/sftscale134-phase3-eval-{arm}-n{size}-health-eos-v2`.
Registration `f961b340f4f49f2111af734a065cc416` preceded all nine
submissions. Commands use the prior BATCH settings. The staging command
is `python logbooks/134-snowball-sft-scaling/phase3_health.py stage-source`,
with egress to `openaipublic.blob.core.windows.net:443` and
`s3.us-east-1.amazonaws.com:443`. The eight evals keep their original
arguments. They wait for the matched IMO retry and verify the regional
source checksum and the same seeded stratification before allocating the
candidate and judge.
[Checksum-pinned regional input](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Feval-inputs%2Fhealthbench%2Fe99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f.jsonl)

The corrected IMO base and pooled n1000 passed the regional author-budget
preflight and have candidate and judge workers. The base returned HTTP 200
from the first batch of token-count requests. The 12:04 Phase 1 watcher
reported Daytona EVAL 181/2,500 vCPU. The snapshot showed 0, 22, 25, 15,
and 0 saved SWE trials by ascending dose, with three TB2 trials on n94334.
Individual seal reads may include results that landed after the initial
directory count. The first saved trials passed runtime and cohort lock
validation. All five Phase 1 roots remain active.

### 2026-12-14 12:06 UTC — Apply the CODE SOURCE amendment

Future SFT runs use main's `python -m experiments.post_training.snowball_sft`
entry point from #11712. The pinned main snapshot inspected here is
`9fc09122c41f3e8890b39814a0544caf08adb225`. Its CLI selects a typed
`SFTPreset` through `--preset`, then submits it with `--run`. Pin the
intended initializer, prepared cohort, and each override in the named preset
at the time of a new run. The source for Exp1 values is the archived
`experiments/post_training/long_loop/specs/sft.yaml`. The lane's dose rule
and topology are in its original `experiments/post_training/sft_scaling.py`
at `f84f16085453ab1adcc1efedcd5d8d2c3e5ca26c`.

| Override | Source and value |
| --- | --- |
| Sequence length, batch, and packing | Exp1 `model.max_seq_len=262144` and `trainer.trainer.train_batch_size=256`. The lane sets `pack=256` and masks user turns in its tokenization recipe. |
| Optimizer and schedule | Exp1 `optimizer`: MuonH, main and Adam learning rates `5e-5`, momentum `0.95`, Nesterov enabled, five quintic Newton–Schulz steps, betas `(0.9062, 0.95)`, Adam epsilon `3.8339433005718795e-15`, Muon epsilon `1e-8`, weight decay `0`, and global gradient clipping disabled. Linear decay over 475 updates to `0.1` of the initial rate, with zero warmup and rewarmup. |
| Position budget and training seed | Lane dose recipe `ceil(traces / 200)` updates at the fixed batch and context. Exp1 `trainer.trainer.seed=0`. |
| Snowball model and token treatment | Exp1 `model` pins q/k multiplier `1.75`, sliding window `2048`, and expert capacity `1.0`. Exp1 `trainer` pins anchor IDs, special IDs, and the special-token learning-rate multiplier `5.656854249492381`. Record any difference in parameter routing or token treatment when mapping onto the main preset. |

The stock main Snowball presets specify Adam. A new matched run needs an
explicit MuonH preset with the Exp1 values. Matching the optimizer class name
alone does not establish equivalent parameter routing. No new trainer was
submitted for this amendment. The native training jobs already submitted
for the pooled 31,623 and maximum doses retain their published training
source, and completed native checkpoints retain their original provenance.

DeepSWE max had already completed its zero-GPU export before the amendment
was received. Its existing export carries the repaired EOS list and can be
evaluated through the same metadata and live stop checks as the other
completed exports. The two queued pooled export roots and four dependent
evaluations were cancelled before a pooled export worker could start.
The consolidated exporter is tracked in marin #13422. The lane's active
launcher now rejects the archived training and export commands. The
historical launch code remains in the commits that produced the existing
checkpoints and exports. No files in the main checkout were edited.

The lane requires a present `generation_config.json` and Snowball
turn-boundary EOS `128009` before allocating a candidate in Phase 1, Phase 2,
Phase 3, and the Phase 1 replay tools. The gate accepts a scalar ID or a list
containing it and preserves the actual IDs in the live stop receipt. The
metadata repair reads the base through the same validation and writes only
generation metadata.

### 2026-12-14 12:15 UTC — Stop the corrected Phase 1 sweep on native length finishes

The metadata-only startup probe returned `stop_reason=128009` with one
emitted token on every corrected Phase 1 worker. A live scrape of all
eight engines in each worker at 12:14:40 UTC nevertheless found native
`length` finishes on all five workers. At the user's direction, all
five corrected Phase 1 roots were cancelled by exact ID. Their workers
stopped and the n0 seal remains the baseline.

| Traces | Length / stop plus length requests | Agent timeouts / finished | Original agent timeouts / finished | SWE passes / scored | Base passes on those SWE tasks | TB2 slice passes / scored | Base passes on those TB2 tasks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 311/591 | 0 finished | 1,020/1,024 | 0 scored | — | 0 scored | — |
| 3,162 | 80/3,521 | 0/43 | 1,002/1,028 | 20/43 | 54/128 | 0 scored | — |
| 10,000 | 48/3,877 | 0/40 | 924/1,009 | 22/40 | 52/120 | 0 scored | — |
| 31,623 | 27/3,754 | 0/28 | 912/1,020 | 20/28 | 41/84 | 0 scored | — |
| 94,334 | 27/340 | 1/3 | 862/1,008 | 0 scored | — | 0/3 | 0/2 |

The timeout comparison counts all finished trial-level agent timeout
exceptions, including trials with a verifier verdict. The older published
timeout-zero tally counted only zero verdicts. The first-pass base had
109 SWE passes in 297 scored and 31 TB2 passes in 250 scored. The
task-matched base subsets use all base repetitions for each task with
a corrected verdict. Early results favor fast-finishing trials and
cannot establish a dose-response result.

The frozen Harbor protocol had raw episode logging disabled. Archived
trial folders sampled in this check yielded no natural provider response
bodies. Live `vllm:request_success_total` counts establish native
`length` events. Their export in Finelog has the same finish-reason
labels, with no per-finish token-count joint distribution. An exact
count of 16,384-token finishes cannot be reconstructed from these data.
The forced startup EOT checks establish that vLLM honors the metadata.
The natural request counts establish that length finishes persist.
[Regional outcome receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Feos-live-audit-v1%2F121538.json)

### 2026-12-14 12:33 UTC — Recover base length-finish controls and compare stopped roots

The preserved Phase 1 n0 worker's Finelog counters give 54 length
finishes in 38,301 SWE requests and 99 in 32,060 full-cohort TB2
requests. I used eight-engine cumulative snapshots in the idle
boundaries after SWE (08:34–08:36 UTC on Dec 13) and after TB2
(12:28–12:30 UTC), subtracting the post-SWE snapshot for TB2. The
corrected roots had a SWE lock at shutdown except n94334, which had
only its two-task TB2 diagnostic lock.

| Corrected root | Benchmark at shutdown | Corrected length / requests | n0 length / requests |
| --- | --- | ---: | ---: |
| n1000 | SWE-100 | 311/591 (52.62%) | 54/38,301 (0.141%) |
| n3162 | SWE-100 | 80/3,521 (2.27%) | 54/38,301 (0.141%) |
| n10000 | SWE-100 | 48/3,877 (1.24%) | 54/38,301 (0.141%) |
| n31623 | SWE-100 | 27/3,754 (0.72%) | 54/38,301 (0.141%) |
| n94334 | TB2 diagnostic | 27/340 (7.94%) | 99/32,060 (0.309%), full TB2 cohort |

The corrected sweeps include one startup probe apiece. The n0
counter windows cover the full first-pass runs, whereas the corrected
counts end at cancellation. This makes the corrected estimates
sensitive to early task and request mix. The TB2 cohorts differ.

| Corrected Phase 3 IMO root stopped | Native length / requests at stop | Scrape time UTC |
| --- | ---: | --- |
| DeepSWE n3162 | 5/28 | 12:23:23 |
| Pooled n1000 | 12/28 | 12:23:45 |
| Pooled n3162 | 11/27 | 12:23:45 |
| Pooled n10000 | 20/47 | 12:24:59 |
| DeepSWE n1000 | 32/36 | 12:24:59 |

The independent Phase 3 base IMO worker showed 33/67 length finishes
at 12:32 UTC, under the same author-budget protocol. Its counts are
an early aggregate with a different request mix. In the corrected
IMO archives, DeepSWE n1000 retained two native length finishes with
113,162 and 113,171 output tokens. Pooled n3162 retained one at 113,152.
IMO uses its own thinking and finish budgets. These are distinct
from Harbor's configured 16,384-token cap.

An additional in-region check found 27 Phase 1 trajectories with
1,391 agent turns and zero retained completion token-ID arrays.
Six reported turn-level completion deltas of at least 16,384 across
n3162, n10000 and n31623. Those deltas can include multiple requests
during overflow recovery, so they cannot identify exact provider
length finishes. Phase 3's retained native records carry the finish
reason and completion token count. The stop ID is present in its
startup probes and omitted from the natural trial records.

### 2026-12-14 12:34 UTC — Close the requested live audit window

| Corrected Phase 3 IMO arm | Saved scored trials | Full-credit verdicts | Saved native length / retained calls | Live length / completed requests at decision or cutoff | State |
| --- | ---: | ---: | ---: | ---: | --- |
| Pooled n1000 | 14 | 7 | 0/14 | 12/28 | Stopped |
| DeepSWE n1000 | 6 | 0 | 2/5 | 32/36 | Stopped |
| Pooled n3162 | 15 | 9 | 1/16 | 11/27 | Stopped |
| DeepSWE n3162 | 19 | 10 | 0/20 | 5/28 | Stopped |
| Pooled n10000 | 25 | 22 | 0/26 | 20/47 | Stopped |
| DeepSWE max | 28 | 16 | 0/28 | 0/32 | Running at cutoff |

All six corrected Phase 3 IMO candidates had archived
`stop_reason=128009` startup probes. Startup probes contribute one stop
to each live counter. Completed trial records retain the provider
finish reason but omit the stop ID. They also omit requests from jobs
that were cancelled before writing the verdict, so the directly
observed live request counters drive the stopping decision. The IMO
archive contained three context-length zero outcomes for DeepSWE n1000
and no agent-timeout records among the corrected trials. Its comparator
base had 31 full-credit scores in 38 finished IMO AnswerBench trials.
The IMO cohorts report math verdicts. SWE and Terminal Bench comparisons
are in the Phase 1 table.

At 12:34 UTC five trained HealthBench candidates had each served their
startup probe. No corrected HealthBench trial had reached the durable
archive by that time. The DeepSWE max HealthBench root still awaited its
IMO run. The remaining live roots had zero observed native length
finishes at the cutoff. All five Phase 1 and five flagged Phase 3 IMO
roots remain terminal. [Final regional archive audit](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Feos-live-audit-v1%2F123400.json)

### 2026-12-14 12:37 UTC — Resume under the revised stopping rule

The correction replaces the any-length stop rule with three checks for a
running root. Assess the share of actual `stop_reason=128009` responses,
the length rate against the base on a matched workload, and the decline
in finished agent timeouts from the initial sweep. The startup probe
verifies the deployed EOS metadata. The natural `finish_reason=stop`
counter is an upper bound on the share that stopped on 128009, since
the production artifacts did not retain the exact stop ID. The table
in the preceding entry retains benchmark windows and the TB2 scope
difference. The Phase 1 n1000 SWE worker had a 52.62% length rate,
compared with 0.141% for n0, and its exact 128009 share was bounded
above by a 47.38% native stop share. That root had no finished verdicts
before cancellation. Phase 1 n1000 remains paused. DeepSWE n1000 IMO,
which had 32/36 length finishes against the same-protocol base snapshot
of 33/67, was included in the explicit instruction to resume the five
stopped IMO runs. Its startup probe had already verified EOS 128009.

Registration `1fcbc9931e03192f4e251451feaf85ef` preceded acceptance
of four Phase 1 `eval-n{3162,10000,31623,94334}-batch-eos-v2` roots
and five Phase 3 `phase3-eval-{deepswe-n3162,pooled-n1000,pooled-n3162,pooled-n10000,deepswe-n1000}-imo-eos-v3`
roots at 12:37:23–35 UTC. The new Iris names use the same launch
commands, task configs, model exports and data archive paths as the
cancelled attempts. Phase 1 runs from detached source
`66f67e2d47329e2d89ff1ed47f0a1455caa44732`. Phase 3 runs from
`d9c84d47c0e33e6e44a014ccd4d55f7f74a2f973`. Both use BATCH priority
without deadlines. A replacement zero-GPU seal watcher is scoped to the
four running Phase 1 doses and retains the 90% rule for each model.
The full five-dose fit still depends on a qualified n1000 point.

### 2026-12-14 13:25 UTC — Run n1000 through completion

The user instructed us to continue the n1000 evaluation through
completion, regardless of length finishes or speed, and include its
score in the fit. Registration `d4e3401c0c96dd171ebc2b37c698c7d5`
preceded the submission of `sftscale134-eval-n1000-batch-eos-v2` in
Reno at BATCH priority with no deadline. The frozen source
`66f67e2d47329e2d89ff1ed47f0a1455caa44732` uses the same corrected
export, vLLM startup probe, and Harbor archive as the interrupted
attempt. The resumed command was
`python logbooks/134-snowball-sft-scaling/evaluate.py --traces 1000 --eos-repaired`.

The zero-GPU `sftscale134-seal-watch-eos-v3` tracks all five
`-batch-eos-v2` jobs using the existing 90% seal rule. It found zero
prior n1000 trial results on the first archive inspection.
`sftscale134-analyze-eos-v2` waits for those five seals, then reads
them with the original first-pass n0 seal and writes the fit to
`s3://marin-rno2a/marin/experiments/sftscale134/analysis-eos-v1`.

The archived first-pass n0 timeout counts are 24/300 on SWE,
104/267 on full-cohort Terminal Bench, 0/369 on BFCL, and 12/180 on
AIME. The numerator counts all trials with an agent-timeout
exception, including trials scored by a verifier. The denominator
counts finished trials. The interrupted corrected n1000 attempt
recorded SWE length finishes in 311/591 requests versus 54/38,301
for the original n0 run. It had zero finished verdicts when stopped.
Use fresh request counts and finished verdicts from the live
n1000 run to measure the new rates.

### 2026-12-14 17:10 UTC — Recover pooled continuation and verify live evaluations

The pooled n31623 v3 run reached step 145/159. At 15:49 UTC
its checkpoint save encountered `InvalidAccessKeyId` on S3
`CreateBucket`. The subsequent JAX coordination errors followed
that storage failure. A regional metadata read verified native
manifests and metadata at temporary step 130 and permanent step
100. The step-145 attempt had neither. There was no selected
step-159 endpoint. Pooled nmax v3 failed on its predecessor before
allocating a GPU child.

Registered both replacements before dispatch as
`f60ff44a7cf251ca51574ffe6b03144e`. Iris accepted
`phase3-train-pooled-n31623-v4` at 17:07 UTC from frozen source
`816a0f31d7c86b850dcfe67bde8a740957cbba08`. Its CPU coordinator
waits for the live Phase 2 SFT evaluation to release its H100
allocation, then dispatches the original 128-H100 training layout
and resumes using the existing checkpoint search paths. Iris
accepted `phase3-train-pooled-nmax-v4` at 17:09 UTC from
[the dependency update](https://github.com/marin-community/marin-logbooks/commit/d9c9556092b3fb949785090620da1962abca3d55).
The new dependency is the exact n31623 v4 root. The recipe,
training and W&B identities, checkpoints and output locations
remain those of the registered Phase 3 v3 series. The two future
pooled exports await [marin#13427](https://github.com/marin-community/marin/pull/13427).

Phase 2 SFT evaluation v3 started serving after the failed training
allocation released, and its live probe returned EOS 128009.
The scorer reached 382/800 SFT verdicts at 17:08 UTC with the
existing 794/800 base seal. Both runs continue.

The trained n1000 HealthBench arms completed with 1,000 scored
items each. Pooled stratified score was 24.58%, and DeepSWE
stratified score was 0.00%. The existing DeepSWE max IMO run had
548 durable trial records of 2,076 scheduled at 17:09 UTC. The
corresponding HealthBench CPU coordinator is active and waiting
for that IMO run to finish.

### 2026-12-14 19:08 UTC — Phase 2 seals invalidated by gateway errors

Both `phase2-eval-sft-v3` and `phase2-score-v3` succeeded in Iris.
Gateway failures invalidate the Phase 2 comparison. The September
base seal counted 794/800 attempts as scored, and the EOS-corrected
SFT seal counted 755/800. The SFT seal was written at
18:16:16 UTC, before the evaluation finished. The scorer used
10,000 paired task bootstrap resamples with seed 134 on the fixed
100-task SWE-bench Verified subset.

**INVALID (infrastructure).** Both pass@1 and pass@8 lack valid
estimates and intervals. The archived scorer counted all assigned
gateway errors as failures, so the reported degenerate output is
retained only to audit the scoring path.

A regional scan of the sealed agent-exit records found Bad
Gateway/HTTP 502 markers in 784 of 791 base exits and 748 of 749
SFT exits. The scorer's agent-error classification counted these
as zeros. The terminal SFT archive contains 800 raw records,
including 788 nonzero agent exits with verifier zero, eight agent
timeouts with verifier zero, and four setup or runtime failures
without a verdict. Gateway failures make the OT-Next reproduction
and model-quality comparison inconclusive.
Validate ordinary MiniSweAgent inference and verification on both
arms before using a repeat evaluation for comparison.

The scorer output SHA-256 is
`0b207db11383275352bad0f4fa21d7dc3652e5499062ce3e77bd848fa38acec6`.
[Sealed score artifact](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2-v1%2Fevals-eos-v1%2Fsummary.json)
and [OT-Next reference](https://github.com/marin-community/marin-logbooks/issues/133).

The Phase 2 serving worker released its allocation. Pooled n31623
v4 dispatched its original training gang at 19:00:52 UTC, restored
temporary step 130 at 19:02:09 UTC and reached 133/159 at 19:08:58
UTC. The pooled max CPU coordinator still waits for its successful
predecessor.

### 2026-12-14 19:18 UTC — Trace the gateway failure and qualify the paired rerun

Under [eval policy #10197](https://github.com/marin-community/marin/issues/10197),
agent exits caused by HTTP 502 are absent. Excluding the verified
gateway exits from the invalid v3 seals leaves at most 10/800 base
and 7/800 SFT valid attempts. Among the sealed records, the base
gateway failures finished between 03:20:14 and 05:27:14 UTC, and
SFT gateway failures between 16:02:13 and 18:16:04 UTC on December
14. Sixteen sampled exit tracebacks identify the localhost candidate
relay on port 8788. The SFT broker's returned response log includes
the direct EOS test at 15:57:11 UTC and no failed agent request
responses. The observed 502 reached MiniSweAgent from the candidate
relay on the path through the Iris capability endpoint. The relay
collapses upstream HTTP and transport errors to 502, so the archived
response cannot distinguish an upstream HTTP rejection from a
transport timeout on that leg.

Phase 2 v4 uses Harbor's host-side relay with the directly resolved
in-region Iris endpoint, matching the working Phase 1 endpoint route.
Both arms retain the pinned SWE cohort, eight attempts, MiniSweAgent
version and generation settings, and verify EOS 128009 before
scoring. Both use fresh archives under `phase2-v1/evals-transport-v4`.
The scorer and the shared Harbor reader classify transport errors
wrapped in a generic agent exit as absent, even when the verifier
returned zero. The scorer only seals at 90% valid attempts.

The regional audit checked all 6,104 scored-zero trial records
across ten existing Phase 1 seals and found zero gateway markers.
The six available HealthBench seals used only graded records
with candidate finish reason `stop` or `length`. The HealthBench
and IMO drivers return unscored on transport and gateway failures.
The IMO archive had no seal at inspection. DeepSWE n1000 HealthBench
had 606 length and 394 stop finishes across 1,000 graded items.
Its recorded rubric scores include 267 positives, 500 negatives
and 233 zeros, with an unweighted mean of −4.18%. The reported
stratified score clamps the negative aggregate to zero.

The coordinator registration `4f2a8b4b61d760b8ed71a380056f2f07`
preceded all three v4 roots. Iris accepted the base at 19:19:15 UTC,
SFT at 19:19:20, and the scorer at 19:19:33, all BATCH in cw-rno2a
without a deadline. The source revision is
`eac3c1b4aafeb2aa5f66425c355405333dc94b99`. The registered commands were
`bash logbooks/134-snowball-sft-scaling/launch.sh phase2-evaluate base`,
`bash logbooks/134-snowball-sft-scaling/launch.sh phase2-evaluate sft`,
and `bash logbooks/134-snowball-sft-scaling/launch.sh phase2-score`.
Both EOS preflights returned 128009 at 19:26 UTC. By 19:27:53 UTC,
each broker had returned multiple HTTP 200 completions on ordinary
Harbor traffic through the new route. The paired score awaits valid
verdicts.

The lane's 51 targeted tests passed. The shared change is open in
[marin #13446](https://github.com/marin-community/marin/pull/13446),
where all 49 Harbor runner tests passed. The ten failures in the
standalone macOS runtime suite also reproduced on clean main.

### 2026-12-14 20:35 UTC — Export the pooled continuation from the pinned PR head

Pooled n31623 v4 committed permanent step 159 at 20:06:09 UTC.
The regional checkpoint metadata and native manifest verified, and
`selected.json` points to that step with metadata digest
`aa8b198274c94821697fcfa5c03b62e836eca210b68e8865b21f9c94a1b17c0d`.
The user authorized the canonical CPU exporter at the exact head
of [marin PR #13427](https://github.com/marin-community/marin/pull/13427),
`966b1baaf33c1ecd8c19e0949b9f318162c669d4`, before parent-branch merge.
The detached export workspace uses that revision's exporter files
unchanged and bundles [the lane launcher](phase3_pooled_export.py).
The committed HF manifest and the run's `receipt-v2.json` both
pin the exporter revision and the export identity. The export
inherits the October base generation configuration, including
EOS IDs 128001 and 128009.

The coordinator registration `68ccbc446b07de8c4c11d8466960f53d`
covers both pooled arms, their CPU exports, stand-alone EOS probes,
IMO v3 and HealthBench v2. The export and serving roots use BATCH
priority in cw-rno2a without deadlines. Serving is gated by the
committed export and a live stop at EOS 128009. Both evaluations
use their pinned protocols. HealthBench v2 waits on IMO v3 to
reuse the original sequencing. The pooled max export uses the
same exporter revision once training commits permanent step 459.

The n31623 CPU export committed all 39 shards at 20:49 UTC. Its
export ID is `22aff71713834d8596a4fa917abb68a6744d870233348c9dd1293ea26a54684b`
and the manifest SHA-256 is
`39bb8825b93c7bb29d842cc4728d4b632d101a626e68eeef112fb8fa021d622b`.
The regional export receipt at
`s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/exports/pooled/n31623/receipt-v2.json`
records the checkpoint, exporter SHA, and EOS IDs.
[Export receipt in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fexports%2Fpooled%2Fn31623%2Freceipt-v2.json)

At 20:56:25 UTC the live vLLM probe resolved the same export ID and
returned `finish_reason=stop`, `stop_reason=128009`, and
`token_ids=[128009]`. Its proof is at
`s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/exports/pooled/n31623/probe-v2.json`.
Iris then accepted `/benfeuer/sftscale134-phase3-eval-pooled-n31623-imo-eos-v3`
at 20:57:08 UTC and `/benfeuer/sftscale134-phase3-eval-pooled-n31623-health-v2`
at 20:57:29 UTC.
[Live probe record in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase3-v1%2Fexports%2Fpooled%2Fn31623%2Fprobe-v2.json)

At 20:58 UTC the nmax CPU training coordinator was running. Iris
showed no GPU child, and the latest resource-gate log reported a
wait for Phase 2 serving. The registered continuation is attached
to the training root and checks the permanent step-459 receipt
before submitting its export.

### 2026-12-14 23:28 UTC — Rescore the October base on the requested TB2 roster

The requested roster removes `vulnerable-secret` from the frozen 89 tasks
because it asks the agent to develop a binary exploit. This leaves 88
tasks with three attempts each. The roster still includes
`break-filter-js-from-html`, an XSS-filter bypass assignment. The five
corrected SFT evals on that roster are on hold. The existing two-task
diagnostic seals still apply to their original cohort.
[Binary exploit task](https://hub.harborframework.com/orgs/terminal-bench/tasks/vulnerable-secret/3) · [XSS bypass task](https://hub.harborframework.com/tasks/terminal-bench/break-filter-js-from-html)

Registration `dfbce0d33a822fcc5d79aab082cba34a` preceded acceptance of the
zero-GPU `/benfeuer/sftscale134-tb2-base-rescore-v1` root at 23:28:08 UTC.
The BATCH job ran in cw-rno2a without a deadline at revision
`96a3894f5af234e9e2f90db27176243ebd20e110`, using
`python logbooks/134-snowball-sft-scaling/tb2_base_rescore.py`.
At 23:28:32 UTC the job read the immutable first-pass n0 seal, confirmed
three archived attempts per original task, and reaggregated the requested
88-task roster. The base scored **12.55%**, with **31 passes on 247 scored
trials out of 264 assigned** (93.56% coverage).
The seal is dated 2026-12-13 14:20:39 UTC. Its SHA-256 is
`ea1e553d5278900cf9dcdc3f22c31b631a50ea4c44b1fc276e8585c8bfbbd6ea`.
[Base seal in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fevals%2Fseals-v1%2Fn0.json) · [Iris CPU job](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsftscale134-tb2-base-rescore-v1)


## Reproducibility index (all #134 evaluation tables)

Every launcher, Harbor/benchmark config, task and cohort manifest (`cohorts.json`, `task-pins.json`, `eval-pins.json`, `aime-registry.json`, `model-n*.yaml`, `harbor/*.yaml`, `harbor-phase2/*.yaml`), scoring and sealing script, snapshot renderer, and canonical CPU exporter (`experiments/grug/moe_hero_ep/ops/`, cherry-picked byte-for-byte from PR #13427 `966b1baaf3` at `f021e9a4b5`) is committed on `codex/134-snowball-sft-scaling` and pushed to the `logbooks` remote. All Harbor evaluations used `vendor/harbor` at tree `063e0b6672`.

All archive prefixes below are relative to `s3://marin-rno2a/marin/experiments/sftscale134/`.

| Table cell / benchmark | Exact commit SHA on branch | Vendored / upstream revision | Command (inside Iris worker, `PYTHONPATH=.`) | S3 archive & seal prefix |
| --- | --- | --- | --- | --- |
| Phase 1 `n0` base (`SWE-100`, `BFCL`, `AIME`, full 89-task `TB2`) | `c20946e0b2` | `vendor/harbor` `063e0b6672` (`harbor @ vendor/harbor#tree=c609798c9a`) | `python logbooks/134-snowball-sft-scaling/evaluate.py --traces 0` | `evals/` · seal `evals/seals-v1/n0.json` |
| Phase 1 EOS-repaired `n1000..n94334` (`SWE-100`, `BFCL`, `AIME`, 2-task `TB2` diagnostic) | `66f67e2d47` (evals & `n1000` v4 resume); `e40bc7e302` (seal & fit) | `vendor/harbor` `063e0b6672` (`harbor @ vendor/harbor#tree=7ef58cf63f`) | `python logbooks/134-snowball-sft-scaling/evaluate.py --traces <N> --eos-repaired` · seal: `seal_evaluation.py --watch --repaired-runtime 'harbor @ vendor/harbor#tree=7ef58cf63f' --batch-root-version v4` · fit: `collect.py --wait-for-seals --watcher sftscale134-seal-watch-eos-v5 --repaired-runtime 'harbor @ vendor/harbor#tree=7ef58cf63f' --destination s3://marin-rno2a/marin/experiments/sftscale134/analysis-eos-v1` | `evals-eos-v1/` · seals `evals-eos-v1/seals-v1/n<N>.json` · fit `analysis-eos-v1/summary.json` |
| Phase 1 Full 89-task `TB2` (EOS-repaired `n1000..n94334`, 267 trials/dose) | `01642ac25b` | `vendor/harbor` `063e0b6672` (`harbor/tb2.yaml`, `hf://DCAgent2/terminal_bench_2@693231ec029249e7c91ed2e414bcc9c45d7cd879`) | `bash logbooks/134-snowball-sft-scaling/launch.sh tb2-full-eos <N>` → `python logbooks/134-snowball-sft-scaling/tb2_full_evaluate.py --traces <N>` | `evals-tb2-full-eos-v1/` · seals `evals-tb2-full-eos-v1/seals-v1/n<N>.json` |
| Phase 2 September `base` & `SFT` (`SWE-bench Verified`, MiniSweAgent, 8×100 = 800 trials/arm) | `eac3c1b4aa` (evals `v4`/`v6`); `6c7efab37e` (`phase2_scores.py --eval-version`) | `vendor/harbor` `063e0b6672` (`harbor-phase2/mini-swe.yaml`) | `python logbooks/134-snowball-sft-scaling/phase2_evaluate.py {base,sft} --paired-v4` · score: `python logbooks/134-snowball-sft-scaling/phase2_scores.py --eval-version v6` | `phase2-v1/evals-transport-v4/` · summary `phase2-v1/evals-transport-v4/summary.json` |
| Phase 3 `IMO-AnswerBench` & `IMO-ProofBench` (`base`, `pooled`, `deepswe`) | `5a369512fc` / `e7ebb91196` | `rdolmedo/aai-open@31f8d8475fda8559be711f5179efbbb3e3b3acb6` · judge `Qwen/Qwen3.8-27B` | `python logbooks/134-snowball-sft-scaling/phase3_imo.py base` (base) · `python logbooks/134-snowball-sft-scaling/phase3_imo.py {pooled,deepswe} --size <N\|max> --eos-repaired` | `phase3-v1/evals-v1/imo/base/` · `phase3-v1/evals-eos-v1/imo/{pooled,deepswe}[-n<N\|max>]/` |
| Phase 3 `HealthBench` (`base`, `pooled`, `deepswe`) | `5a369512fc` / `e7ebb91196` | `rdolmedo/aai-open@31f8d8475fda8559be711f5179efbbb3e3b3acb6` · source SHA `e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f` | `python logbooks/134-snowball-sft-scaling/phase3_health.py base` · `python logbooks/134-snowball-sft-scaling/phase3_health.py {pooled,deepswe} --size <N\|max> --eos-repaired` | `phase3-v1/evals-v1/healthbench/base/` · `phase3-v1/evals-eos-v1/healthbench/{pooled,deepswe}[-n<N\|max>]/` |
| Phase 3 Canonical CPU Export & Live EOS Probe (`pooled-n31623`, `pooled-nmax`) | `f021e9a4b5` (PR #13427 `966b1baaf3` exporter) + `5a369512fc` (launchers) | `experiments/grug/moe_hero_ep/ops/export_cpu.py` | `python logbooks/134-snowball-sft-scaling/phase3_pooled_export.py {31623,max}` · `python logbooks/134-snowball-sft-scaling/phase3_pooled_probe.py {31623,max}` | `phase3-v1/exports/pooled/n{31623,max}/` |
| Regional score snapshot & table renderers | HEAD (this commit) | — | `score_snapshot_20261214_v1.py`, `render_score_snapshot.py`, `tb2_base_rescore.py`, `pooled_export_followup.py`, `n1000_completion_evidence.py` | `/Users/benfeuer/Documents/experiments/human/134-ablations/` |


### Private Hugging Face evaluation trace archives (`archive_traces_hf.py`, `122ad57118`)

- **Phase 1 (29 archives — `n0` base, EOS `n1000..n94334`, full 89-task TB2 `n1000..n94334`, `analysis-eos-v1/`):**
  - `hf://datasets/open-athena/sftscale134-phase1-eval-traces@63b8d0a7a234e6c9a89e6d18f09183cc74d01ffd` (private)
- **Phase 3 (8 sealed archives — HealthBench `base`, `pooled-n{1000,3162,10000}`, `deepswe-n{1000,3162,max}`, IMO `deepswe-nmax`):**
  - `hf://datasets/open-athena/sftscale134-phase3-eval-traces@f00b03d4b537189a3e331e82618bba2116216d88` (private)
- **Phase 2 (planned upon seal):** `hf://datasets/open-athena/sftscale134-phase2-eval-traces` (private)

### 2026-12-15 — Phase 3 Agentic Four protocol pins & deviations (before scoring)

User decision (2026-12-15): run the full agentic four — **Terminal-Bench 2.1**, **SWE-bench Pro V2**, **SWE-bench Science**, and **PaperBench Code-Dev** — on all Phase 3 models (`base`, `pooled` `n1000`/`n3162`/`n10000`/`n31623`/`nmax`, `deepswe` `n1000`/`n3162`/`nmax`), starting with `nmax` (`deepswe-nmax` first, `pooled-nmax` once its canonical CPU export lands). Full task sets, never subsets; `BATCH` priority with no deadlines; declarative Daytona EVAL builds (`image_build: declarative`); `#10197` sealing at `>=90%` valid scored attempts (infra errors never scored); resumable across BATCH preemptions and 12-hour CoreWeave S3 STS expiry via FineStore incremental commits (`s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/evals-agentic-v1/`).

- **Code:** `phase3_agentic_pi.py`, `phase3_agentic.py`, `test_phase3_agentic_pi.py`, `launch.sh` (`phase3-agentic-prepare`, `phase3-agentic-run`, `phase3-agentic-grade-paperbench`, `phase3-agentic-score`).
- **Shared agent protocol (`phase3_agentic_pi.py`):**
  - Pi agent (`@earendil-works/pi-coding-agent@0.87.0` installed via Marin `harbor.pi_install`, Node `22.23.5`) running inside declarative Daytona EVAL sandboxes through Marin's `rolloutengine` `ModelRelay`.
  - Context window `131,072` tokens, per-turn `max_tokens = 16,384`, `compaction.enabled = false` (matching `aai-open@31f8d847` Arm F), stdin instruction delivery (`< instruction.md`, matching `aai-open` `#219`), and verbatim `aai-open@31f8d847` v4 sticky finish notices (`FINISH_WARN` / `FINISH_FINAL`, `RESPONSE_WARN` / `RESPONSE_FINAL`) with exact vLLM `/tokenize` prompt counting and synthetic clean stop on exhaustion.
- **Resolved dataset pins & explicit deviations from `rdolmedo/aai-open@31f8d8475fda8559be711f5179efbbb3e3b3acb6`:**
  1. **Terminal-Bench 2.1 (`tb21`):** `terminal-bench/terminal-bench-2-1` rev 6 (`sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a`), **89 tasks × 5 attempts = 445** (`experiments/evaluation/benchmarks/agentic.py` `TERMINAL_BENCH_2_1` + `harbor_images/terminal-bench-2.1.json`), 7,200 s agent timeout, cumulative response-budget finish notice (`warn=111,905`, `allowance=17,000` from `capped_protocol_v1.json`) plus near-window v4 sticky notice (`warn_remaining=24,000`, `reserve=17,000`). *Deviations vs aai-open:* Pi `0.87.0` on Daytona EVAL instead of Pi `1.2.0` on `harbor_ns`; response tokens counted in model-native (backend) tokens rather than Super-native tokenizer; wall-clock timeout instead of env-clock-only.
  2. **SWE-bench Pro V2 (`swebench-pro`):** `scaleapi/SWE-bench_Pro-os@66f92766bba642462d4bbe5479e83f91f9211862` (`v2/tasks`), **all 642 tasks × 1 attempt = 642** (`experiments/evaluation/benchmarks/swebench_pro.py` `SWEBENCH_PRO` + `SWEBENCH_PRO_EDITS` offline agent + separate verifier image + `harbor_images/swebench-pro.json`), near-window v4 sticky finish notice. *Deviations vs aai-open:* full 642 tasks × 1 instead of `aai-open`'s 100-task stratified subset × 3 (per user directive: full task sets, never subsets); Pi `0.87.0` on Daytona EVAL; single package-timeout grading rather than dual 50-min snapshot + 6 h regrade.
  3. **SWE-bench Science (`swebench-science`):** `OpenMOSS-Team/SWE-bench-Science@997408298e8e4d09978b1120b95c4540d1a71bcb`, **118 tasks × 4 attempts = 472** (`experiments/evaluation/benchmarks/swebench_science.py`, skipping `task_019.tar.gz` per Marin's pycisTopic license clause 10(i) compliance rule; separate offline verifier images; Pi `0.87.0` `thinking=xhigh`), near-window v4 sticky finish notice. *Deviations vs aai-open:* 118/119 tasks (excluding `task_019.tar.gz` for license compliance); Pi `0.87.0` on Daytona EVAL; package timeouts rather than dual 90-min snapshot + 6 h.
  4. **PaperBench Code-Dev (`paperbench`):** `openai/frontier-evals@b78dab1d` `project/paperbench` (`experiments/splits/all.txt`), **all 20 papers × 3 attempts = 60**, LFS paper assets resolved from `media.githubusercontent.com` and SHA-256 verified against LFS pointers, `aai-open@31f8d847` `code_dev_instructions.txt` + `ENV_NOTE`, offline declarative `ubuntu:22.04` Python/scientific sandbox (`NetworkPolicy.DENY`, 10,800 s agent timeout), `/home/submission` archived to S3 before teardown, graded by `aai-open@31f8d847`'s `aa_evals/paperbench/judge.py` (`CodeDevJudge`, `code_only=True`) using self-hosted **Qwen 3.8 27B FP8** (`phase3_imo.judge()`, medium effort + nothink structured parse). *Deviations vs aai-open:* declarative `ubuntu:22.04` Python base image instead of private `local/paperbench-base:3`; Pi `0.87.0` on Daytona EVAL; single-instance `H100x1` Qwen 3.8 27B judge endpoint instead of HTCondor judge pool.

### 2026-12-15 15:13 UTC — Phase 2 (v7) sealed & Phase 3 IMO (`pooled-n10000`, `pooled-n31623`) sealed

- **Phase 2 v7 sealed (`/benfeuer/sftscale134-phase2-score-v7`, `63c2f16452`):**
  - Summary: `s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1/evals-transport-v4/summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2-v1%2Fevals-transport-v4%2Fsummary.json)).
  - **pass@1 (100/100 paired tasks):** `base` **10.49%** (`[6.83%, 14.68%]`, bounds `[9.88%, 14.13%]`) vs `sft` **12.31%** (`[8.24%, 16.89%]`, bounds `[11.50%, 17.63%]`); gain **+1.83 pp** (`[-0.68, +4.51]`), vs September reported `19.3% / 62.8%`.
  - **pass@8 (44/100 paired tasks):** `base` **27.27%** (`[15.91%, 40.91%]`, 100-task bounds `[34.00%, 50.00%]`) vs `sft` **31.82%** (`[18.18%, 45.45%]`, 100-task bounds `[33.00%, 60.00%]`); gain **+4.55 pp** (`[-6.82, +15.91]`), vs September reported `48.4% / 79.0%`.
  - **Why 766/800 (`base`) and 751/800 (`sft`) scored, and why only 44 tasks are paired at `pass@8`:** Under `#10197`, infrastructure failures are strictly excluded (`score = None`), never scored as 0 (`base`: 34 infra-absent including 1 `RuntimeError` Daytona 502 on `django__django-11276__e4HJYk3`; `sft`: 49 infra-absent including 1 `CommandOutputLost` sandbox bash failure on `astropy__astropy-8872__drLTv67`). Unbiased `pass@8` requires all 8/8 valid trials in *both* arms; because the 34 + 49 infra-absent trials fall across 56 distinct tasks, only 44 tasks have 8/8 valid trials in both arms simultaneously (full 100-task bounds are reported alongside).
  - **Gap vs September `19.3% / 62.8%`:** `sft` hit `AgentTimeoutError` on `145/751` (`19.3%`) of scored trials vs `48/766` (`6.3%`) on `base` (3.0× timeout rate under Harbor `mini-swe-agent 2.1.0`, 1,800 s cap, 32k context). Under the identical paired harness, the September SFT checkpoint yields only `+1.83 pp` (`pass@1`), not the `+43.5 pp` reported under the unpreserved September serving/harness stack.
- **Phase 3 IMO newly sealed (`100%` coverage):**
  - `pooled-n10000` (`phase3-eval-pooled-n10000-imo-eos-v5`, `15:19:35 UTC`): **IMO-AnswerBench `68.23%` (`1596/1596`)**, **IMO-ProofBench `45.95%` (`480/480`)**.
  - `pooled-n31623` (`phase3-eval-pooled-n31623-imo-eos-v4`, `15:01:43 UTC`): **IMO-AnswerBench `76.75%` (`1596/1596`)**, **IMO-ProofBench `57.35%` (`480/480`)**.
  - Monotonic scaling on pooled SFT (`68.23% / 45.95%` → `76.75% / 57.35%`), strongly ahead of `deepswe-nmax` (`50.85% / 20.01%`).

### Phase 2b

The October base is the first gate for the SFT reproduction. The Phase 2
sealed results put base pass@1 at 10.49%. Even scoring all ungraded attempts
as successes raises it to only 14.13%. Reads of ten native traces confirmed a
131,072-token context and 3,000-second agent timeout. The 1,800-second limit
applied to the environment build. Four base and fourteen SFT timeout trials
passed final-state verification.

The [side-by-side specification](phase2b_spec.md) fixes what can be recovered
from the October post and fork. Base v1 uses the September release at
fe666478454e79fe6027a0bab0388d9abd68f51a and the repo's pinned SWE-100 task
pack at 0c553bd6d05d451907afb8db31dba84759ccc993. The single-call and
observation-format reconstruction uses MiniSweAgent 2.1.0 and scores all
800 assigned attempts. The full October task list, serving flags and exact
agent settings remain unresolved. The launcher is
`bash logbooks/134-snowball-sft-scaling/launch.sh phase2b-base`, Reno BATCH
with one H100x8 slice, INTERNET egress and no deadline.

The v1 root used 41aa04653af11351f04867b3e7ddd67ad1fa870b and failed in the
stage-workdir init container before Python started. Iris normally fetches the
workspace bundle from its internal controller, which the required Internet
egress policy cannot reach. The v2 launcher asks Iris to run without a
workspace bundle. The task checks out the exact published revision through
public GitHub and starts the same evaluator. The benchmark inputs and
resource allocation are unchanged.

The v2 root used 799011fe91f41df1467a211d58b2aac96e6b747e. It reached Python,
read the pinned Reno base and started vLLM. The live local health and models
requests succeeded, and the native subprocess logs showed weights loaded and
CUDA graph capture completed. The evaluation thread was blocked resolving
the Finelog endpoint through Iris. The Internet-only task has no route to
that controller. The v3 bootstrap unsets the controller address for the
evaluation process while retaining the Iris task ID. The local vLLM server,
compilation cache, CUDA graphs and experiment policy are unchanged. Startup,
EOS and scoring receipts now use a run-specific prefix.

At 17:08 UTC the v3 root (47ad4c318bef87a5e1659daa87c66c12c2652edb)
passed the live end-of-turn test with token 128009. Harbor wrote the lock
for 800 attempts on 100 unique task digests and started its initial 32
trials. At 17:12 UTC the candidate had completed 963 generation requests,
including the preflight. The base score is still pending and the SFT gate
remains closed.

After seven BATCH preemptions, the December 15 priority decision moved the
base evaluation to INTERACTIVE. The replacement root is
`/benfeuer/sftscale134-phase2b-base-v4`, submitted with
`bash logbooks/134-snowball-sft-scaling/launch.sh phase2b-base-v4`. It runs
the same v3 evaluator revision, 47ad4c318bef87a5e1659daa87c66c12c2652edb.
That revision keeps the v3 Harbor lock, resume identity, trial archive and
score receipt path. Iris scheduling priority is the only spec change.

The first v4 submission executed the intended source but inherited the
launcher's newer Git tree in its Iris provenance. Harbor treats that
tree as evaluation identity and created a second archive. The corrected
submission stamps the pinned worker tree explicitly. The second archive
is retained as an interrupted attempt. The corrected v4 resumes the
original archive with the same evaluator configuration.

At 23:29:59 UTC the original Harbor archive advanced under the corrected
v4 root. The Harbor job ID and original start time matched. All 184
previously graded trial IDs retained their original rewards. The lock
preserved all 800 assignments across 100 task digests. Its only
differences were the replacement worker endpoint and retry-list ordering.
The resumed progress record showed 217 terminal outcomes and 32 active
trials. The base comparison remains pending.

### 2026-12-16 01:15 UTC — Phase 3 training 9/9 complete; `pooled-nmax` exported & live; 8/9 Agentic Four + IMO + HealthBench milestone

- **Training & Export (9/9 complete):** `/benfeuer/sftscale134-phase3-train-pooled-nmax-v5` (`grug-train-sftscale134-phase3-pooled-n91630-v3`, permanent step `459`) succeeded. Canonical CPU export `/benfeuer/sftscale134-phase3-eos-export-pooled-nmax-v2` (pinned PR `#13427` `966b1baaf33c1ecd8c19e0949b9f318162c669d4`, 32 CPU / 512 GB) succeeded at `01:06:44 UTC` to `s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/exports/pooled/nmax/hf` (`export_id` `6b06b258eccb29545dce329bc7839347f8b6a97a4b8aa6a66f814b60d92e6444`, `eos_token_id` `[128001, 128009]`). Live EOS `128009` stop (`finish_reason="stop"`, `stop_reason=128009`) verified on serving.
- **Arg-parsing fix (`9cb9f9ccf4`):** Normalized `args.size = args.size.removeprefix("n")` in `phase3_imo.py`, updated `phase3_health.py` so `pooled`/`max` waits on `imo-eos-v4`, and added `phase3-imo` / `phase3-health` targets to `launch.sh` (`BATCH`, `--timeout 0`). Resubmitted `phase3-eval-pooled-nmax-imo-eos-v4`, `phase3-eval-pooled-nmax-health-v3`, and `phase3-eval-deepswe-n1000-imo-eos-v6` (resume after `v5` hit 12h CoreWeave S3 STS `InvalidAccessKeyId` at `00:55:31 UTC`).
- **Sealed Phase 3 scores across the 8 already-exported models (`>=90%` valid under `#10197`; SWE-bench Pro V2 explicitly unsealed at `87.7–88.0%` due to 77–79 deterministic Daytona EVAL build failures):**

| Model | IMO-Answer (`399×4`) | IMO-Proof (`60×8`) | HealthBench (`1000`) | TB2.1 (`89×5`) | SWE-bench Science (`118×4`) | SWE-bench Pro V2 (`642×1`, unsealed\*) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 64.29% (`1596/1596`) | 33.10% (`480/480`) | 35.52% (`1000/1000`) | 4.20% (`431/445`) | 0.00% (`470/472`) | 5.15% (`563/642`)\* |
| `pooled-n1000` | 32.75% (`1594/1596`) | 15.30% (`480/480`) | 24.58% (`1000/1000`) | 0.00% (`433/445`) | 0.00% (`471/472`) | 0.00% (`563/642`)\* |
| `pooled-n3162` | 46.74% (`1594/1596`) | 31.26% (`478/480`) | 51.46% (`1000/1000`) | 1.38% (`434/445`) | 0.00% (`469/472`) | 3.19% (`564/642`)\* |
| `pooled-n10000` | 68.23% (`1596/1596`) | 45.95% (`480/480`) | 55.26% (`999/1000`) | 7.13% (`434/445`) | 1.27% (`472/472`) | 18.62% (`564/642`)\* |
| `pooled-n31623` | 76.75% (`1596/1596`) | 57.35% (`480/480`) | 57.93% (`1000/1000`) | 12.41% (`435/445`) | 4.03% (`470/472`) | 30.80% (`565/642`)\* |
| `deepswe-n1000` | running (`imo-eos-v6`) | running (`imo-eos-v6`) | 0.00% (`1000/1000`) | 0.00% (`434/445`) | 0.00% (`472/472`) | 0.00% (`563/642`)\* |
| `deepswe-n3162` | 46.55% (`1594/1596`) | 18.96% (`480/480`) | 26.53% (`972/1000`) | 0.00% (`433/445`) | 0.00% (`470/472`) | 1.06% (`565/642`)\* |
| `deepswe-nmax` | 50.85% (`1593/1596`) | 20.01% (`479/480`) | 27.69% (`980/1000`) | 1.84% (`433/445`) | 0.00% (`472/472`) | 5.13% (`565/642`)\* |

- **PaperBench Code-Dev (`20×3`, Qwen 3.8 27B):** All 8/8 exported agent runs complete; `paperbench-grade-pooled-n1000-v5` is sealing its 60 cached grades (`v4` was launched pre-`ConditionalObject.write` fix), 7 other exported grade jobs (`v4`/`v11`) are running on fixed code (~`02:00 UTC` ETA), and Wave 3 `pooled-nmax` (`tb21`, `swebench-pro`, `swebench-science`, `paperbench`, `paperbench-grade`) is actively serving on `cw-rno2a` (`0` preemptions).

### 2026-12-16 05:45 UTC — All 8/8 exported models SEALED on SWE-bench Pro V2 (all 642 tasks, `99.4–100.0%` valid) after Alpine repair; PaperBench 6/8 SEALED

- **SWE-bench Pro V2 77-task Alpine repair (`80274ba283`, `04a352c60f`, `bdc3b26a68`):**
  - Root cause: all 77 deterministic failures (`41` `protonmail/webclients`, `29` `gravitational/teleport`, `5` `future-architect/vuls`, `1` `flipt-io/flipt`, `1` `navidrome/navidrome`) were Alpine Linux (musl) images where `pi_install` ran `apt-get` + glibc Node tarball (and Alpine 3.17–3.18 `apk` only provides Node 16/18, whereas Pi `0.87.0` requires Node `>=22.19.0`).
  - Fix: `UNIVERSAL_PI_INSTALL` installs SHA-256-pinned `node-v22.23.5-linux-x64-musl.tar.gz` into `/opt/pi` on Alpine (preserving each repo's own Node/Go/Python toolchain) and glibc `node-v22.23.5` on Debian/Ubuntu, built via Daytona declarative builds (no snapshots). `bootcheck-pro-77-v1` passed `74/77` with `0` Dockerfile/build errors (3 transient Daytona 502/300s burst timeouts); `prepare-pro-repaired-v2` published all 642 tasks to `agentic-corpora-v1/swebench-pro-repaired-v1`.
  - Reruns (`repair-pro-*-v2`, `BATCH`, `--timeout 0`) ran only the 77 repaired tasks into `<model>/repair-77-v1` and merged with the existing 563–565 valid trials. **All 8/8 exported models are now SEALED under `#10197` at `99.4%–100.0%` valid:**
    - `base`: **5.94%** (`640/642`)
    - `pooled`: `n1000` **0.16%** (`638/642`), `n3162` **3.12%** (`640/642`), `n10000` **17.47%** (`641/642`), **`n31623` 30.37%** (`642/642` = `100%`, **5.1× `base`**)
    - `deepswe`: `n1000` **0.00%** (`639/642`), `n3162` **1.09%** (`640/642`), `nmax` **5.14%** (`642/642` = `100%`)
- **PaperBench Code-Dev (6/8 exported models SEALED at `60/60` = `100%` valid):** `base` **0.67%**, `pooled-n1000` **0.00%**, `pooled-n3162` **0.76%**, `deepswe-n1000` **0.00%**, `deepswe-n3162` **0.00%**, `deepswe-nmax` **0.18%**. `pooled-n10000-v4`, `pooled-n31623-v4`, and Wave 3 `pooled-nmax` (including `repair-pro-pooled-nmax-v2`) remain running (`0` preemptions).

### 2026-12-16 09:36 UTC — ALL 9/9 models SEALED on SWE-bench Pro V2 (`pooled-nmax` 43.15%, 642/642), TB2.1 (`pooled-nmax` 14.08%), and SWE-bench Science (`pooled-nmax` 2.97%); PaperBench 8/9 SEALED (`pooled-n31623` 17.46%)

- **Newly sealed:**
  - `swebench-pro/pooled-nmax` (`repair-pro-pooled-nmax-v2`): **43.15%** (`642/642` = `100.00%` valid, **7.3× `base`** `5.94%`). Complete 9/9 `pooled` SWE-bench Pro V2 scaling: `0.16%` (`n1000`) → `3.12%` (`n3162`) → `17.47%` (`n10000`) → `30.37%` (`n31623`) → **`43.15%`** (`nmax`), adding `+12–14 pp` per half-decade with no saturation.
  - `tb21/pooled-nmax` (`score-tb21-pooled-nmax-v1`): **14.08%** (`433/445` = `97.30%` valid, **3.4× `base`** `4.20%`) — all 9/9 models sealed.
  - `swebench-science/pooled-nmax`: **2.97%** (`470/472` = `99.58%` valid) — all 9/9 models sealed (`pooled-n31623` peak `4.03%`).
  - `paperbench/pooled-n10000`: **7.65%** (`60/60` = `100%` valid, **11.4× `base`**); `paperbench/pooled-n31623`: **17.46%** (`60/60` = `100%` valid, **26.1× `base`** `0.67%`) — all 8/8 previously exported models sealed.
- **Only 4 roots remaining in Phase 3 (`cw-rno2a`, `BATCH`, `--timeout 0`, `0` preemptions):** `paperbench-grade-pooled-nmax-v1` (TTL `12:53 UTC`), `pooled-nmax-imo-eos-v4`, `pooled-nmax-health-v3`, and `deepswe-n1000-imo-eos-v6` (TTL `13:09 UTC`).

### 2026-12-16 15:43 UTC — `healthbench/pooled-nmax` SEALED `60.11%` (9/9 HealthBench done) & `deepswe-n1000` IMO SEALED (`1.50%` / `0.54%`); only 2 Phase 3 roots remain

- **Newly sealed:**
  - `healthbench/pooled-nmax` (`phase3-eval-pooled-nmax-health-v4`, `15:34:58 UTC`, `seal.json` on S3): **60.11%** (`0.601077`, `999/1000` = `99.9%` valid, `+24.59 pp` over `base` `35.52%`). Complete 9/9 `pooled` HealthBench scaling: `24.58%` → `51.46%` → `55.26%` → `57.93%` → **`60.11%`**.
  - `imo/deepswe-n1000` (`phase3-eval-deepswe-n1000-imo-v7`, `14:07:10 UTC`): Answer **1.50%** (`1596/1596`), Proof **0.54%** (`480/480`), completing 8/8 previously exported models across all 6 Phase 3 benchmarks.
- **Only 2 roots remaining in Phase 3 (both `pooled-nmax`, `cw-rno2a`, `BATCH`, `--timeout 0`, `0` preemptions, STS TTL `2026-12-17 01:11–01:12 UTC`):** `phase3-eval-pooled-nmax-imo-v5` and `phase3-agentic-paperbench-grade-pooled-nmax-v2`.

### 2026-12-16 16:45 UTC — `paperbench/pooled-nmax` SEALED `23.62%` (35.3× base!) — ALL 9/9 models sealed across all 4 Agentic benchmarks + HealthBench; only `pooled-nmax-imo-v5` remains

- **Newly sealed:** `paperbench/pooled-nmax` (`phase3-agentic-paperbench-grade-pooled-nmax-v2`, `16:42:43 UTC`, `60/60` = `100%` valid, `20/20` papers): **`23.62%`** (`0.236182`, **35.3× `base`** `0.67%`). Complete 9/9 `pooled` PaperBench scaling: `0.00%` (`n1000`) → `0.76%` (`n3162`) → `7.65%` (`n10000`) → `17.46%` (`n31623`) → **`23.62%`** (`nmax`).
- **5 of 6 Phase 3 benchmarks are now 9/9 SEALED:** HealthBench (`60.11%`), TB2.1 (`14.08%`), SWE-bench Science (`2.97%`, `n31623` peak `4.03%`), SWE-bench Pro V2 (`43.15%`, `642/642`), and PaperBench (`23.62%`, `60/60`).
- **Only 1 root remaining in Phase 3:** `/benfeuer/sftscale134-phase3-eval-pooled-nmax-imo-v5` (`cw-rno2a`, `BATCH`, `--timeout 0`, STS TTL `2026-12-17 01:11 UTC`, `0` preemptions).

### 2026-12-16 17:15 UTC — PHASE 3 100% COMPLETE & SEALED (ALL 9/9 MODELS × ALL 6 BENCHMARKS)

- **Final Phase 3 root SEALED (`phase3-eval-pooled-nmax-imo-v5`, `17:12:50 UTC`, `0` preemptions):**
  - **IMO-AnswerBench (`pooled-nmax`):** **`82.02%`** (`1596/1596` = `100%` valid, `+17.73 pp` over `base` `64.29%`)
  - **IMO-ProofBench (`pooled-nmax`):** **`60.27%`** (`480/480` = `100%` valid, `+27.17 pp` over `base` `33.10%`)
- **Complete Final Sealed Phase 3 Table (9/9 Models × 7 Metrics under `#10197`):**

| Model | IMO-Answer (`399×4`) | IMO-Proof (`60×8`) | HealthBench (`1000`) | TB2.1 (`89×5`) | SWE-Sci (`118×4`) | SWE-Pro V2 (`642`) | PaperBench (`20×3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (Oct) | 64.29% (`1596/1596`) | 33.10% (`480/480`) | 35.52% (`1000/1000`) | 4.20% (`431/445`) | 0.00% (`470/472`) | 5.94% (`640/642`) | 0.67% (`60/60`) |
| `pooled-n1000` | 32.75% (`1594/1596`) | 15.30% (`480/480`) | 24.58% (`1000/1000`) | 0.00% (`433/445`) | 0.00% (`471/472`) | 0.16% (`638/642`) | 0.00% (`60/60`) |
| `pooled-n3162` | 46.74% (`1594/1596`) | 31.26% (`478/480`) | 51.46% (`1000/1000`) | 1.38% (`434/445`) | 0.00% (`469/472`) | 3.12% (`640/642`) | 0.76% (`60/60`) |
| `pooled-n10000` | 68.23% (`1596/1596`) | 45.95% (`480/480`) | 55.26% (`999/1000`) | 7.13% (`434/445`) | 1.27% (`472/472`) | 17.47% (`641/642`) | 7.65% (`60/60`) |
| `pooled-n31623` | 76.75% (`1596/1596`) | 57.35% (`480/480`) | 57.93% (`1000/1000`) | 12.41% (`435/445`) | **4.03%** (`470/472`) | 30.37% (`642/642`) | 17.46% (`60/60`) |
| `pooled-nmax` (`91,630`) | **82.02%** (`1596/1596`) | **60.27%** (`480/480`) | **60.11%** (`999/1000`) | **14.08%** (`433/445`) | 2.97% (`470/472`) | **43.15%** (`642/642`) | **23.62%** (`60/60`) |
| `deepswe-n1000` | 1.50% (`1596/1596`) | 0.54% (`480/480`) | 0.00% (`1000/1000`) | 0.00% (`434/445`) | 0.00% (`472/472`) | 0.00% (`639/642`) | 0.00% (`60/60`) |
| `deepswe-n3162` | 46.55% (`1594/1596`) | 18.96% (`480/480`) | 26.53% (`972/1000`) | 0.00% (`433/445`) | 0.00% (`470/472`) | 1.09% (`640/642`) | 0.00% (`60/60`) |
| `deepswe-nmax` (`6,177`) | 50.85% (`1593/1596`) | 20.01% (`479/480`) | 27.69% (`980/1000`) | 1.84% (`433/445`) | 0.00% (`472/472`) | 5.14% (`642/642`) | 0.18% (`60/60`) |

- **Storage roots:** IMO & HealthBench `s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/evals-eos-v1/`, Agentic Four `s3://marin-rno2a/marin/experiments/sftscale134/phase3-v1/evals-agentic-v2/`.
- **Private HF trace archive (`archive-traces-hf-phase3-v1`, `17:53:37 UTC`, `54/54` archives = 9 models × 6 benchmarks):** `https://huggingface.co/datasets/open-athena/sftscale134-phase3-eval-traces` @ revision `0aa6a1e7b370a8dda0dfca2855fa1dfd43ff0f67`.






### Phase 2b

Progress correction at 10:05 UTC on December 16. Harbor includes errored
trials in its completed counter. The resumed progress record at 23:29:59
UTC accounted for 186 terminal trials, including 31 with errors. The
retention check of all 184 previously graded trials still holds. At
10:05:46 UTC Harbor accounted for 671 of 800 terminal trials, including
111 with errors. Final scoring reads one result per locked assignment.

The regional archive stopped updating at 11:21:18 UTC on December 16
after 730 trials. A read-only probe inside the worker returned HTTP 403
from CoreWeave storage near the worker's 12-hour credential boundary.
The same registered INTERACTIVE root was stopped and submitted again
with the original evaluator commit and archive. Harbor advanced the
original archive at 11:48:43 UTC. It retained all 704 previously graded
trial IDs and rewards and requeued 13 retryable runtime errors. The
replacement began with 717 terminal records and 32 active trials.

Harbor finished all 800 persisted assignments at 13:49:33 UTC on
December 16. Iris marked the wrapper failed because it rejected the
unrecognized `CommandOutputLost` exception. The independent seal ran the
pinned Phase 2b scorer against the finished archive and verified 800
unique results, eight per pinned task digest. The seal is
`s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1/sftscale134-phase2b-base-v3/summary.json`
with SHA-256 `a8905b7096acbb36219c51e318a756453d668cb93d97af9ab1de6c6b8301c5b0`.

| Base evaluation | Pass@1 | Pass@8 |
| --- | ---: | ---: |
| Phase 2b, all assigned attempts | 12.125% (97/800) | 36.0% (36/100) |
| October report | 19.3% | 46.0% |
| Phase 2 v7, same denominator | 9.875% (79/800) | 34.0% (34/100) |

The shortfalls against October were 7.175 and 10.0 percentage points.
The task-bootstrap 95% intervals were 8.25–16.50% for pass@1 and
27–45% for pass@8. The paired differences from Phase 2 were +2.25 points
(95% interval +0.125 to +4.625) and +2 points (−5 to +9).

The scorer assigned an explicit reward to 770/800 trials (96.25%).
That includes 102 agent timeouts (9 passes), three
`AgentCommandOutputLostError` zeros, and one `NonZeroAgentExitCodeError`
zero. The other 30 assignments scored as failures under the October
denominator. They comprised 14 `VerifierRuntimeError`, 11
`AgentKilledBySignalError`, two `APIConnectionError`, two
`RuntimeServiceError`, and one `CommandOutputLost`. Awarding all 30
a success would only raise pass@1 to 15.875%. The reconstructed
evaluation falls short of the October base target, so the SFT gate
remains closed.

Seven stratified native traces were checked against the seal by result
hash. Across 975 assistant turns, no turn carried more than one tool
call. All 975 saved observations carried an exit code. Three trajectories
ended at the context limit with peak successful prompts of 129,604 to
130,847 tokens. The sample contained 42 tool-call repair prompts. The
executed single-call setting therefore took effect, while context
exhaustion and tool-call repair remained visible. This sample was drawn
across outcome strata and does not estimate their frequency.

The October post's annotated training traces show a literal
`(no output)` marker for silent commands. The Phase 2b sample contained
86 observations with only the exit code and none with that marker.
The published material still leaves the historical evaluation prompt,
full task IDs, serving flags and SWE time limits unresolved. The archive
isolates these remaining uncertainties without establishing which would
account for the score gap. [October Appendix C](https://hrshtv.github.io/blog/plateau-dropping/#appendix-c-annotated-trajectories)

December 16, 14:15 UTC. The base gate was lifted. The primary result
is now the SFT gain paired by task against the sealed base, alongside
October's +30.6 and +27.0 percentage points. The base falls 7.175 and
10.0 points below the October base.

Iris accepted the regional corpus root `sftscale134-phase2b-prepare-v1`
at 14:16:49 UTC from `c51632d633`. The converter renders silent command
output as `(no output)\n\n(exit_code=N)` and saves a receipt for each
completed source shard. It joins parallel commands and their observations
in source order. It retains the source system and task prompts because
the authors' converted prompt and row inventory are unavailable. The
evaluation retains the sealed base's observation rendering.

The seed-0 root `sftscale134-phase2b-train-seed0-v1` was accepted at
14:20:58 UTC from `cbfca01b32ae13dbbd4daae5dd5e33c0856238d0`. The CPU
coordinator waits for the corpus before dispatching 16 eight-H100 nodes
at INTERACTIVE priority in Reno. This uses the verified September native
initializer and the Phase 2 Grug backend with an October recipe of 760
updates, 65,536 context, batch 64, and AdamH at 3e-4. It keeps 15-minute
rolling checkpoints and a permanent checkpoint every 103 updates plus the
endpoint. The matched evaluator classifies `CommandOutputLost` as a
zero-reward submission failure with no retry. It enforces the 100 task
digests and eight assignments per digest, verifies the base seal hash,
and bootstraps the differences by paired task. [Phase 2b specification](phase2b_spec.md)

December 16, 14:39 UTC. The first 40 rendered shards yielded a hash-only
draft of 268.6M tokens, about 16% below October's reported 319M. The v1
trainer was cancelled while it was still waiting on CPU. The replacement
keeps the same rendered candidates and deterministic task selection.
It adjusts the hash ranking by trajectory length within those tasks to
match the published token dose at 9,229 rows. The v2 selected documents
and token cache use new paths, and completed v1 candidate-shard receipts
are reused. The 760-update schedule and evaluation protocol are unchanged.

The complete set of 44 candidate receipts put the hash-only draft at
269.3M tokens. The fixed draft task list could reach 303.5M. The final v2
selector applies the length weight to both task and repeat selection so
it can reach 319M. It still enforces 7,005 tasks, 9,229 resolved rows and
the same exclusions. The difference in selection is intentional because
the October manifest is unavailable. The v1 preparation was stopped
after all 44 reusable candidate receipts had committed.

December 16, 14:48 UTC. Iris accepted `sftscale134-phase2b-prepare-v2`
at 14:41:44 UTC and `sftscale134-phase2b-train-seed0-v2` at 14:41:48 UTC,
both from `947663c4ff99660615e19688b83462a2fcf26b43`. The corpus sealed at
14:47:16 UTC with 318,976,882 tokens in 9,229 resolved trajectories from
7,005 tasks. The canonical selection JSON, sorted by trajectory ID, has
SHA-256 `92884ca0aebae729e55fe92024b75763b68c159f17e590ebc77779bea0375475`.
Of 41,311 candidates, 22,171 had unparseable observations, 3,939 lacked
matching observations, and 893 exceeded 65,000 rendered tokens. The
candidate rendering held 14,308 eligible rows before selection.
[Corpus receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2b-v1%2Fcorpus-v2.json)

The trainer independently matched the token and row totals and found
6,702 packed examples, giving 27.38% padding and 7.258 real passes at
760 updates and batch 64. October reported about 26% padding and 7.38
real passes. The September tokenizer check verified the literal silent
marker plus zero loss for system, user and tool-observation tokens. The
GPU child `grug-train-october-swe-seed-0` was submitted at 14:47:52 UTC
and entered distributed startup with 128 JAX processes across 16 tasks.
[Consumption receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2b-v1%2Fruns%2Foctober-swe-seed-0%2Fconsumption.json)

December 16, 16:47 UTC. The user confirmed that the pinned DCAgent2 random
100 is canonical. The Marin, OpenThoughts-Agent and author-fork presets
point to the same dataset. The October authors' exact run manifest remains
unavailable. Iris accepted `sftscale134-phase2b-base-timeout8x-v1` at
16:47:04 UTC from `e01c9d46e4ce47e592db7c9d741b1a5d4cfc6049` on one
INTERACTIVE Reno H100x8. The sealed base identifies 102 `AgentTimeoutError`
assignments across 62 tasks, nine with verifier passes. The diagnostic
uses fresh draws on those task digests at Harbor multiplier 8.0. It
publishes independently and uses the rerun outcomes to calculate
counterfactual pass@1 and pass@8. The paired SFT analysis uses the sealed
multiplier-1.0 base. Training had reached 417/760 updates at the last
pre-submission check. [Diagnostic specification](phase2b_spec.md)

December 16, 18:35 UTC. Seed-0 training succeeded at 18:21 UTC. The
selected checkpoint is permanent step 760, with metadata digest
`cd66e034b67d2773144e09a8f0eaa27fd13a60b2c843ee2e0b33bf1b1a32ba5c`.
The canonical CPU exporter validated all 27 native arrays using
metadata alone. The exporter root `sftscale134-phase2b-export-seed0-v1`
was accepted at 18:22:18 UTC from `947663c4ff99660615e19688b83462a2fcf26b43`.
The output uses the base generation settings with EOS 128001 and 128009.
The timeout diagnostic's separate lock contained all 102 trials at
multiplier 8.0. Its 18:34:40 UTC result showed 71 terminal and 31 active.
[Training checkpoint](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2b-v1%2Fruns%2Foctober-swe-seed-0%2Fcheckpoints%2Fstep-760%2Fmetadata.json)
