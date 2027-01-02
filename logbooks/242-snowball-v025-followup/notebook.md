---
title: "Measure and reduce Snowball v0.25 loops"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/242"
related_issues: [115, 188, 191, 195, 198, 203, 208, 222, 223, 241]
research_branch: "research/242-snowball-v025-followup"
marin_base_revision: "b55979817a17915e244580cf4437411f8d6d6159"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: active
---

# Measure and reduce Snowball v0.25 loops

## Question and decision criteria

How often does v0.25 loop, and how much does Snappy reduce looping? Compare
the unmodified checkpoint, static brake-head scaling, and the full
position-gated hook using matching decoding settings and paired regression
probes. The full hook is the RL initializer if it preserves loop reduction,
passes the regression probes, and passes exact-token vLLM–Megatron parity
at update zero.

## Baseline

The [M1-d merge](https://github.com/marin-community/marin-logbooks/issues/191)
already has 23 sealed December benchmark records. The [comparison in #222](https://github.com/marin-community/marin-logbooks/issues/222#issuecomment-8213830868)
lists the v0.1, v0.2 and v0.25 scores. The v0.2 loop audit found 35.2% any-loop,
11.7% strict and 23.5% paraphrased rambling at equal benchmark weight. Length
stops were 9.3% macro and 16.6% micro. These rates use the 23-family census and
stratified judge panel in the [published #115 audit](https://github.com/marin-community/marin-logbooks/issues/115#issuecomment-8164456973).

## January 1, 2027 — Freeze the v0.25 audit inputs

The [sealed merge manifest](https://github.com/marin-community/marin-logbooks/blob/9216c97829a41566a3747080ed131222ddb6f43d/logbooks/191-snowball-v02-weight-merging/december-m1d-runs.json)
pins all 23 Reno run IDs. The local manifest matches the published file.
The adapter reuses the #115 census, 16/9/5 stratified judge sample per
benchmark, frozen two-pass judge, and original reducer. The parallel exact
repeat measurement reuses the [Snappy strict-loop scorer](https://github.com/marin-community/marin-logbooks/blob/f15e194ad98/logbooks/203-loop-regress/scripts/audit_strict198_stage.py),
including its runaway filter. Retokenization uses the Snowball checkpoint's
own tokenizer. Both passes read the same sealed archives.

Run `audit.py census --output OUTPUT` on regional CPU in Reno, then
`audit.py judge --output OUTPUT` against that receipt with the approved judge
credential reference. The adapter verifies the upstream source checksums before
executing the archived code. The exact-repeat and judge-defined strict-loop
rates answer different questions and are reported separately.

## January 1, 2027 — Snowball v0.25 loop results

Both deterministic passes scored the same 17,698 trials in all 23 benchmarks.
The authorized frozen two-pass judge returned 671 valid judgments from 690
sampled trials. First-pass parsing failed on 19 trials and second-pass
parsing failed on zero. The earlier attempt failed to connect to the judge.
The measured attempt used the same panel and a separate output version with
job-scoped HTTPS access to the judge endpoint.

| December audit metric | v0.2 | v0.25 |
| --- | ---: | ---: |
| Any loop, macro | 35.2% | 28.22% [24.90, 31.54] |
| Judge-classified strict loop, macro | 11.7% | 7.70% [6.17, 9.23] |
| Paraphrased rambling, macro | 23.5% | 20.52% [17.32, 23.72] |
| Length stops, macro | 9.3% | 9.22% |
| Length stops, micro | 16.6% | 15.39% |

Intervals are 95% intervals from the frozen stratified reducer. Any-loop
macro fell by 7.0 percentage points and paraphrased rambling fell by
3.0 points. The comparisons use the published [v0.2 #115 audit](https://github.com/marin-community/marin-logbooks/issues/115#issuecomment-8164456973).

The separate Snappy scorer flagged 1,788 exact periodic repeats, or 4.86%
macro and 10.10% micro. Its runaway filter retained 1,621 trials, or 3.65%
macro and 9.16% micro.

The prior-work search found no comparable suite-wide v0.1 loop or rambling
rate. It found the [MRCR-only census](https://github.com/marin-community/marin-logbooks/blob/48fc7ad13f83709519036ae43b6e787713f9e217/logbooks/195-lc-ordinality/notebook.md).
MRCR length stops were 4/1,196 for v0.1, 38/1,196 for v0.2, and 29/1,196 for
v0.25.

## January 1, 2027 — Adapt the mechanism replay to Snowball

The released Snowball checkpoint is Grug MoE with 26 decoder layers, width
2,560, 20 query heads and five KV heads. Reuse the matched trace builder and
teacher-forced recorder on Snowball's own traces. Record residuals at all
26 layers and rank signed OV contributions across the full model. Select
brake heads only for the static variant.

Fit the conditional intervention on the mechanism training split and freeze it
before the held-out probes. Record any fit-item overlap with the December
policy separately. Train the distillation variant from v0.25 on independently
qualified prompts with verified, complete responses from the hooked teacher.
Reuse paired evaluation inputs and regression probes across the three edited
variants. Run the full hook with CUDA graphs enabled in eval serving.

The initial replay measured 66 exact-loop traces and 66 matched controls.
Its archived builder still used the Mochi model identifier for verdict
lookups, so the fitted F2 gate did not use Snowball's judge labels. Rebinding
the trial keys yielded 65 exact-loop traces, 65 controls, and 32
judge-classified paraphrased loops. Rebuild the full hook from this cohort.
The first hook passed the one-item GPQA serving smoke and loaded on all four
vLLM workers with full CUDA graphs. Those checks verify serving on the
initial hook revision.

The holdout reuses the 400-prompt Mochi faithful-copy and progress suite
with a seed distinct from the calibration examples. Unmodified v0.25 passed
99.0% of copy requests and 97.5% of progress requests. Both results use the
same sampling settings planned for the edited variants.

The shared r14/r15 H3-orth hook already supports training through the
intervention. The coordinator canceled the distillation teacher and chose
to reuse that implementation. The parity probe uses four public prompts,
two replies per prompt, and the same 131,072-token context as production.

## January 1, 2027 — Qualify the mixed RL sources

Build thirds for instruction following, ordinal binding, and Taskforge plus
SWE-rebench. Use equal RealIF and Cascade IF shares within the instruction-
following third. Pin the qualified RealIF release, the admitted Cascade IF
materialization, the training split of the 8,000-row ordinal-binding release,
the acceptance snapshot from #188, and the latest qualified SWE-rebench
source. The initial #188 snapshot had 635 unique accepted versions. The
executable handoff superseded it with 650 versions, comprising 100 agentic
and 550 chat tasks. Keep its MRCR and IFBench rows in the Taskforge third
and remove cross-third duplicates from the other sources. The executable
export carries both task and accepted-submission digests.

Atlas load `0a334de16e2320706bf0744166edfb79d7b868fb3c6831556bd3da319cbcb9c0`
and East 02A parquet footers agree on 5,585 admitted ordinal-binding training
rows and 7,207 SWE-rebench tasks. The exact Cascade-2 IF-RL source is being
requalified. Use that repaired source if admitted. If the repair fails,
inspect the qualified Cascade mixed releases for an existing executable IF
slice, then use the admitted Nemotron IF alternatives if that slice is empty.

Report effective family shares after deduplication and validation sampling.

Serve the RL-best and RL-final weights from restricted East 08A storage.
Use the canonical December-policy OpenRouter DeepSeek-V4.1-Flash-1017 judge
for public December evaluation replies across all six checkpoint columns.
Keep the training rollout records and weights in East 08A.
Use a uniformly seeded 200-prompt holdout from the assembled cohort. Apply the
same 1,800-second trial deadline across task families. Retain validation-best
and final HF checkpoints and measure both on the complete December policy
after the production-spec smoke and 50-step run.

## January 1, 2027 — Seal the regional selection

The corrected TaskForge delivery has SHA-256
`4e38aaec9f149f42b6f3d4b434f39dcab6988bb1417c8b060565f91c729769c9`.
The 650 deliveries have unique release IDs. The focused #188 runtime patch
decoded all 650 in East 08A. The released TaskForge receipt binds the
209 judge tasks to Together GLM-5.3-Flash. The RL launcher admits the
declared judge model, and provider faults leave a trial without a score.

Atlas revision 92 admitted 44,675 Cascade-2 IF-RL tasks using VerifyIt
IFEval. Regional readback confirmed SHA-256
`24abda14643d3ac0ca86c867c7085f52feca5595735ff35dab4f0d6027bd9dfc`.
Each instruction-following source contributed 70 prompts before the holdout.
The sealed RealIF pilot panel was excluded, and one qualified version per
accepted task ID was retained. Private actors, verifiers and run artifacts
stay in East 08A. The SWE-rebench wrapper tasks use the existing sealed
package grader.

The published selection contains 6,150 training rows and 200 validation
prompts. The validation sample is random within each batch stratum, with
33 RealIF, 33 Cascade IF, 67 ordinality and 67 TaskForge/SWE-rebench prompts.
An additional 241 rows shared a held-out identity and were removed.
The production preset schedules 8 RealIF, 8 Cascade IF, 16 ordinality and
16 TaskForge/SWE-rebench groups per update. The [issue](https://github.com/marin-community/marin-logbooks/issues/242)
lists the post-holdout family shares. The production and smoke preset
compositions passed on the sealed data. The selected de-looped checkpoint
remains a prerequisite for training.

## January 1, 2027 — Retry the mechanism smoke

The judged matched-trace build finished in Reno. The first activation
smoke stayed gated at BATCH priority. The eight-H100 INTERACTIVE
replacement reached the GPU runtime and failed while importing the
evaluation-only record reader. The forward worker now imports only the
shared source pins and checksum loader. The retry uses the same
16-trace sample and a fresh output version. A four-H100 fallback was
retired once the eight-H100 worker was admitted.

The repaired smoke streamed the 26-layer Snowball checkpoint with 20 query
heads and 256 experts. It recorded all 16 traces and wrote the attention,
router and residual arrays. The full replay uses the same recorder and
judged calibration set at BATCH priority.

## January 1, 2027 — Revise the curriculum selection

The first selection used equal-sized instruction-following pools. The
revised specification uses the RealIF/Cascade ratio only for scheduled
prompt groups. It admits a larger Cascade pool and keeps the latest
accepted RealIF version for each task outside the sealed pilot panel.
Validation remains a seeded random sample within the training population,
with its membership recorded in curriculum metadata. The first selection
is superseded for training.

East 08A readback confirmed 9,557 training prompts and verified that all
200 curriculum validation IDs remain in the training manifest. The
training pools contain 106 RealIF, 3,000 Cascade IF, 5,585 ordinality and
866 TaskForge/SWE-rebench tasks. The sealed RealIF pilot had 47 IDs in
the accepted archives and three pilot-only IDs. The selected RealIF versions
are pinned to the latest acceptance journal events. Refining RealIF group
sampling to four coding and four other groups per update retains all
eligible prompts and caps coding at 25% of the instruction-following third.
Expected RealIF reuse is 3.77 passes across the pool. At most 1,000 Cascade
prompts share a constraint family, counting secondary constraints.

## January 1, 2027 — Freeze the brake candidates

The full forward replay recorded 132 judged Snowball traces. The signed OV
scan ranked L19H03, L22H07 and L23H17 as the three strongest negative
contributors, with signed effects of −0.0233, −0.0076 and −0.0065 under
the archived effect statistic. The Arm C-like candidate scales their
output projections by 2.0, 2.0 and 1.5. This is an intervention hypothesis
to verify with generation and regression measurements.

The per-token fit uses all 132 observed traces and 200 archived oracle
copy controls spanning five families. It records layers 18–25. The
token-level gates use the inputs to the three brake layers, and the
two orthogonal SAE clamps target the adjacent late layers 22 and 23.
The frozen variant judge uses the same trial keys and baseline stratum
weights as the original 690-trial panel.

## January 1, 2027 — Qualify the shared Snappy runtime

The calibration join used Mochi's model key in the initial 132-trace replay.
The corrected cohort used Snowball's judge key and contained 162 traces,
including 65 exact loops, 65 nonloops and 32 paraphrased cases. Sixty
traces had frozen judge labels. The new H100 replay also captured 200 copy
controls. The frozen FP32 sidecar uses the F2 probes at layers 19, 22 and
23, adjacent SAE clamps at layers 22 and 23, and a position gate that
ramps from token 128 to 256. Its SHA-256 is
`07a3f0c7ef2bbc07a26604bbd684259da7860629fa214f50cdc7260ae051335b`.

Snowball reuses the frozen FP32 implementation from Mochi r14 and r15.
The standalone worker passed its two-prompt GPQA smoke with full CUDA graph
capture. [Shared runtime port](https://github.com/marin-community/marin-logbooks/commit/7edef9dc63c82b22e2296eb324b3b8f3d21ec033) ·
[Standalone evaluation port](https://github.com/marin-community/marin-logbooks/commit/0f2f6222fae23c67cccbb8a66faa4c5809b2882e).

On the 400
held-out copy responses per arm, baseline, static and Snappy passed 99.0%,
99.0% and 100.0% of copy requests, respectively. Their progress pass rates
were 97.5%, 99.0% and 98.0%. Each intervention improved combined accuracy
by 0.75 percentage points, with a paired 95% interval of −0.5 to 2.0
percentage points.

The update-zero qualification used four pinned Eval Lite prompts, two
responses per prompt, seed 17, a 512-token reply limit and disabled prefix
caching. The score-only probe preserved the prompts and recorded all
sampled response tokens. It passed
on 8 of 8 exact prompt and response token sequences and 4,096 scored
response tokens. Native Megatron versus vLLM generation had mean absolute
logprob error 0.022784, p99 0.239274 and max 0.570449. The mean gate was
0.025 and Mochi r14 measured 0.021138. All 40 score rows sealed before a
separate terminal Eval Lite callback hit an unsupported HostImage
verifier. An East 08A CPU readback of the sealed archive issued the
passing receipt. The parity preset now omits the terminal benchmark.
[Score-only probe](https://github.com/marin-community/marin-logbooks/commit/1bb11bba87f2a0f387d39e928f3418cf732edd91).

The December retries use mounted OpenRouter credentials and explicit
curated-worker judge egress. Reno inference preemptions caused the
evaluator to cancel curated children while recovering inference. DS-1000
sealed for both variants. Each replacement run covers the other 22
benchmarks at BATCH priority. Each paired audit verifies the 23 pinned
records and all 690 original trial identities and stratum weights before
sending requests to the frozen Together loop judge.
[Curated worker routing fix](https://github.com/marin-community/marin-logbooks/commit/8b4264e05811e512a71fe34764e0af12aa085225).

The production-spec smoke uses the parity-verified sidecar with 12 prompt
groups, two responses per group and one update. The East 08A selection
preflight confirmed 53 restricted RealIF tasks with registry-image
verifiers on Iris and denied network egress. The admitted RealIF training
rows use deterministic verifiers. The regional r12 judge remains available
for PRIVATE_ALWAYS verdicts through RL and its evaluations. The smoke
completed one optimizer update in 591.7 seconds. Regional readback
verified the step 1 HF export and the frozen hook digest. The 50-update
production run started from the parity-qualified initializer on 40
GB200s at BATCH priority while the paired audits continued.
[Smoke export readback](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-production-smoke-readback-01) ·
[Production run](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-production-rl-01).

The frozen SAE latch reached probability 0.5 with the position ramp applied on
at least one sampled response token for 65 of 65 exact-loop traces, 20 of
32 paraphrased-loop traces, and 14 of 65 nonloop controls. At the recorded
onset or in-loop windows the counts were 65 of 65 and 6 of 32 for exact
and paraphrased loops. The replay used unmodified, teacher-forced
activations. [Trigger readback](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-trigger-replay-01).

The DS-1000 records matched on exact task IDs and repeat numbers for
200 trials per arm. The archived detector found one exact and runaway
loop for baseline and zero for each intervention. Primary scores were
43.5% for baseline, 45.0% for Snappy, and 43.5% for static. The Snappy
change was +1.5 points with paired 95% confidence interval −4.5 to +7.5
points. The static change was 0.0 points with interval −5.5 to +5.5
points. The single baseline loop leaves the suite-wide effect
unresolved. [Paired DS-1000 census](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-ds1000-loop-census-02).

## January 1, 2027 — Production restart

The first run completed update 14 and stopped while leasing rollouts for
update 15. A rollout worker reached the FineStore commit-pointer read
without an S3 signer. The storage patch preserves the renewable AWS
profile across Ray workers, avoids caching unsigned clients, and probes
conditional reads and writes before collecting rollouts. Regional
readback confirmed step 10 as the last completed save. The step-10
continuation was stopped before training when the user chose a fresh run
from the same parity-qualified initializer.
[Conditional S3 readback](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-resume-storage-probe-02).

Final records on training policy leases 1–14 contained 692 typed
infrastructure failures among 7,055 rollout attempts. Their archived
rewards were absent. SWE-rebench had 546 verifier-graded zeros and four
trial deadlines with absent rewards. At validation steps 5 and 10, SWE
recorded 65 graded zeros per evaluation. The original SWE graders exited
successfully. Restricted RealIF had 616 typed failures and 304 additional
unavailable attempts associated with file errors. A separate East 08A
probe provisioned both a private actor and an isolated verifier through
the local task controller with denied network.
[Rollout audit](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-rollout-infra-audit-01) ·
[Private sandbox probe](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-realif-local-iris-probe-01).

The restart uses the r15 Daytona RL credential, snapshot mode, 60-minute
sandbox lifetime, and SDK 0.200.2. All 193 SWE tasks common to the two
selections had the same image and build definitions. The proof uses one
of those exact matches and one sealed TerminalHorizon task. The job
allowlist adds `s3.us-east-1.amazonaws.com:443` for the Daytona
build-context host. The full restart requires a real verifier result on
both generated trials.
[Exact image audit](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-r15-exact-image-match-01) ·
[Native sandbox proof](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-sandbox-proof-02).

## January 2, 2027 — East 02A evaluation recovery

Both interventions continued to serve successful inference requests. At
01:09 EST each arm had six benchmarks with persisted grades. Sixteen
benchmarks waited for the four chat slots and two agentic slots. Both
OT-TBLite runs had 299 of 300 valid trials and one retry still open. Static
OT-TBLite sealed all 300 and the paired audit advanced to two of 23. The
static queue then started SWE-bench Multilingual.
[Static paired audit](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-static-paired-audit-03).

The recovery launcher verifies each policy input digest and reuses the
original run IDs and FineStore result paths. Each arm now has four
replacement BATCH coordinators with the original four-H100 serving
configuration. The result leases prevent concurrent writers. At 01:19
EST the old coordinators still held their leases, pending approval to
retire the old roots. The active runs and saved results remain available.
[Per-benchmark readback](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-east02-recovery-census-03) ·
[Static replacement](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-static-east02-recovery-02) ·
[Snappy replacement](https://iris.oa.dev/#/job/%2Fbenfeuer%2Fsnowball-v025-242-snappy-east02-recovery-02).
