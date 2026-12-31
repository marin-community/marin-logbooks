---
title: "Can Snowball learn from its own answer-informed explanations?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/224"
related_issues: ["https://github.com/marin-community/marin/issues/13820"]
research_branch: "codex/224-snowball-prl"
marin_base_revision: "55a38793881c52979e5861b29f54cb0bcf110404"
archive_template_revision: "83221f40a789184a2e6d8dbe7b01103909cfa3d0"
status: complete
---

# Can Snowball learn from its own answer-informed explanations?

## Question and decision criteria

[Pedagogical RL](https://oasys-lab.org/papers/pedagogical-rl.pdf) trains a teacher to write explanations
that a copy of the same model can follow without the reference answer. Does training the teacher
improve an unaided Snowball student? Compare with the starting checkpoint, direct reinforcement
learning and imitation of an untrained teacher. Report generated tokens and rollouts separately.

Start with math-error regression. For each training seed compare concordance correlation (higher)
and mean squared error divided by target variance (lower) on the same 500 held-out solutions.
Report both checkpoints, invalid predictions and references to hidden information.
Evaluate the paper's other tasks separately. Cap concurrent use at 64 H100s and aim to keep
additional persistent storage below 10 TB. Use open weights for generation.

## Baseline

Use the September 21 Snowball 67B-A2B SFT checkpoint from Marin's
[RL preset](https://github.com/marin-community/marin/blob/55a38793881c52979e5861b29f54cb0bcf110404/experiments/post_training/snowball_rl.py#L62-L64)
for both roles. The [previous hard-math trial](https://github.com/marin-community/marin-logbooks/issues/213)
stopped before teacher RL. Its student lost accuracy and stopped using the thinking channel.
Keep the teacher's private work separate from the reasoning it writes for the student.
Measure whether the student continues to produce complete thinking blocks.

## Summary

**Partial replication.** Snowball improved on direct RL for held-out
document retrieval and LiveCodeBench. On APPS and reaction prediction, the
highest scores came from imitating an untrained teacher. The main trained
teacher rarely supplied useful, diverse lessons for hard math and regression.
These results do not reproduce the paper's across-task lead for PRL.

| Held-out task | Base | Direct RL | Untrained teacher, ordinary SFT | PRL |
| --- | ---: | ---: | ---: | ---: |
| Regression CCC ↑ / NMSE ↓ | 0.256 / 2.042 | −0.046 / 2.919 | 0.223 / 1.820 | 0.072 / 1.032¹ |
| Math mean pass@4 | 57.25% | 42.83% | 52.25% | 56.33% |
| APPS hard pass@8 | 5% | 19% | 36% | 18% |
| LiveCodeBench hard pass@8 | 21% | 12% | 21% | 29% |
| Reaction pass@1 / pass@8 | 1.025% / 6.2% | 6.400% / 22.6% | 10.725% / 28.8% | 9.975% / 28.0% |
| BrowseComp-Plus document recall | 2.74% | 17.08% | — | 23.48%² |

¹ Only one of two regression seeds yielded a fitted PRL student. The other seed
gave no lessons at either checkpoint. Keeping the base policy for that seed
would give 0.164 / 1.537 overall. Direct and SFT regression entries average
both seeds. Other tasks used one seed. The table uses final teacher checkpoints for
math and programming and the validation-selected policies for reaction prediction.

² After 500 student RL steps, PRL gained 6.40 percentage points over direct
RL [paired 95% interval 1.34, 11.67]. The same student at step 350 reached
29.17% with the same total rollout count as direct RL, using 2.98 times as
many sampled training tokens. Imitation of the trained teacher alone gave
10.47%. We did not run an untrained search teacher. The final student reached
a generation, turn or context limit on every question. Recall measures retrieved
documents and leaves answer quality unresolved.

**What the controls show.** On the same untrained teacher samples, switching
ordinary SFT to the paper's gated loss gave 0.272 / 1.643 on regression and
11.750% / 29.4% on reactions. The reaction student also mentioned a reference
less often than PRL, 3.28% versus 28.65% by the expanded heuristic. The control
uses a different teacher and data yield from PRL. It tests the benefit of the
whole teacher training procedure, without isolating an individual reward term.

**Scope.** This is a Snowball transfer test of the main algorithm across five
tasks. It uses the same open weights for teacher and student. Qwen3-Embedding-8B
encodes search queries. Different base models, reconstructed splits, forced
thinking boundaries, adapter targets and the one-update direct RL control limit
numerical comparisons with the paper. No toy maze, full model-size sweep, OPSD,
π-Distill or RLT runs are included. Paired intervals condition on these trained
policies and draws. They do not account for training-seed variability.

**Reproduction.** Start at the [experiment source](../../experiments/post_training/pedagogical_rl/)
on this branch. [Objectives](../../experiments/post_training/pedagogical_rl/objective.py),
[teacher training](../../experiments/post_training/pedagogical_rl/train.py),
[student fitting](../../experiments/post_training/pedagogical_rl/student.py) and
[search training](../../experiments/post_training/pedagogical_rl/search_train.py)
implement the main loop. [Regression comparisons](paired.py) and
[paired task comparisons](paired_tasks.py) implement the uncertainty estimates.
Entries below give exact revisions, recipes, failure modes and data choices.
Model access, Iris and the regional artifact store require Marin credentials.
Raw questions, outputs and checkpoints stay in regional storage.

## Entries

### 2026-12-30 04:52 UTC — Regression split

The [released math_error_regression.json](https://huggingface.co/datasets/dianetc/rir-paper-data/tree/1ff64ccb739067071c3c73104cccb1ba12e9728d)
has 1,700 distinct solution IDs and 1,603 distinct problem strings. SHA-256 of the file is
`4fcae0caff279d08645b9378eeac65a83b2a5114a2caff87563fd2a8a574aee2`.
Take rows 0–299 for training (200 GSM8K and 100 MATH) and 300–799 for evaluation
(400 MATH and 100 OlympiadBench). No problem string crosses that boundary.
Appendix B gives only the evaluation count. The contiguous holdout is a replication choice
and excludes Omni-MATH, so absolute scores may differ. Use only training examples for prompt checks.

Appendix C.4 specifies two prompts with six samples each for 25 teacher updates.
Generate 300 demonstrations each at steps 10 and 25, giving 900 training rollouts per seed.
Keep the frozen student's two scoring passes on identical reasoning tokens. Exclude final scores
from the ten-token windows. Use greedy student evaluation with 12,288 new tokens and
assign zero to invalid or truncated predictions.

### 2026-12-30 05:07 UTC — All 40 responses ran out of tokens

[Source](https://github.com/marin-community/marin-logbooks/commit/7e92b45cab52d650430f529ee68f1d9cbad2dbe1).
Reno job `prl224-probe-01` could not fit a host and was cancelled before execution.
`prl224-probe-02` succeeded on eight H100s with 32 CPUs and 320 GB RAM.
Run `python -m experiments.post_training.pedagogical_rl.probe --mode probe --seed 22401 --output <fresh-prefix>`
in the marin-core environment on Iris. The run used the regional September 21 SFT mirror,
eight-way data and expert parallelism and the Marin vLLM fork.

Every fifteenth training example received one teacher and one student completion.
All 20 teachers and 20 students exhausted 12,288 tokens without closing a thinking block.
The completion manifest, 40 distinct row objects and 40 log summaries agree.
No teacher lesson could be scored and no student answer parsed. These are training-set
diagnostics, not held-out results. An update on all-zero rewards would have zero gradient.

Next compare the same prompts and seeds in no-thinking mode and with 2,048 or 8,192 tokens
reserved for private work. Close an unfinished block at that boundary and let the model use
the balance of the original budget. Count any injected marker separately from sampled actions.
This changes the decoding policy relative to the paper. Check teacher format, reachability
and valid student predictions before choosing a setting.

### 2026-12-30 05:16 UTC — Reserving room for the answer

Reno job `prl224-budget-01` succeeded on eight H100s. Reproduce from
[061b789](https://github.com/marin-community/marin-logbooks/commit/061b789c91052741c859b6df04f3188d4a0f0dfe)
with the first probe command, changing the mode to `budget` and the output prefix.
The same 20 training problems received both roles in each condition.
`summarize.py` checked 120 logged summaries against all expected IDs, gold scores and
object names. The manifest reports 120 responses with seed 22401. Each thinking limit
required inserting the close marker on all 40 responses in that condition.

| Private tokens | Valid student scores | Student NMSE | Student CCC | Valid teacher scores | Scorable lessons | Lessons within one point |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No thinking requested | 17 | 2.610 | 0.194 | 20 | 20 | 3 |
| 2,048 | 19 | 2.322 | 0.164 | 6 | 5 | 1 |
| 8,192 | 17 | 3.173 | 0.093 | 13 | 4 | 1 |

The no-thinking condition had the highest format compliance but did not include the
teacher's private work. Its mean absolute error was 3.52 even with the reference score.
For the first comparison keep private reasoning and use 2,048 tokens, which gave the most
valid student scores. These small training-sample differences do not establish a performance
advantage. Freeze the prompts and the total budget at 12,288 for the held-out comparison.
Use a one-point absolute error threshold on structurally complete demonstrations for imitation.
The paper leaves the regression threshold and exact reward mapping unspecified. Here a complete
lesson earns one minus absolute error divided by ten, multiplied by Equation 2. All other
responses earn zero. Include the sampled private work in teacher gradients and mask the inserted
close marker. Report failure if no policy update occurs.

### 2026-12-30 05:17 UTC — LoRA training path

The vendored Megatron backend rejects LoRA. Reuse the SkyRL PyTorch Grug model, PEFT
and the same artifact coordinator for a single-host experiment. The teacher adapts attention
and shared-expert projections and leaves the 256 routed experts frozen. Use four H100s for
pipeline-parallel vLLM generation and four for the layer-sharded learner. Disable adapters
for both student log probability passes. Check the merged projections on each inference stage.

The CPU check `PYTHONPATH=. uv run --project vendor/skyrl --extra cpu --frozen python logbooks/224-snowball-prl/check_gradient.py`
passed on a tiny four-layer model. It compared completion log probabilities to directly indexed
logits, checked a positive policy update, compared merged and adapted logits and checked the
detached student gradient. This does not test the GPU kernels or distributed transfer.

### 2026-12-30 05:27 UTC — Starting model and untrained teacher

Both Reno controls at [b7d0296](https://github.com/marin-community/marin-logbooks/commit/b7d029688b6691da12d9ee49720bca615c027a29)
succeeded. Use the probe command with `--mode base` or `--mode untrained`, seed 22401 and
`--thinking-budget 2048`. The private Reno output prefixes end in `prl224/base-01` and
`prl224/untrained-01`. Each job used eight H100s with 32 CPUs, 320 GB RAM and 256 GB disk.
Run `PYTHONPATH=. uv run python logbooks/224-snowball-prl/summarize.py LOG INVENTORY`
on the full Iris logs and the corresponding fsutil listing. Both completion manifests,
object names and logged summaries match the expected split, IDs, scores and counts.

* `prl224-base-01` generated 1,726,116 tokens over the 500 held-out solutions.
  The unchanged student scored **0.2562 CCC and 2.0416 NMSE**. Of 62 invalid
  predictions, 57 hit the length limit. Each of the 500 responses needed a forced close.
  No response matched the heuristic for references to privileged information.
* `prl224-untrained-01` generated 1,993,912 tokens on 300 training examples.
  All required a forced close. 127 hit the length limit. Of 144 valid numeric answers,
  87 had a complete lesson with at least ten reasoning tokens. Mean reachability was 0.9223
  on those 87. Only **31** were within one point. The teacher had access to the score,
  so counting references in its private work would not measure student leakage.

Run ordinary SFT on those 31 and evaluate on the same 500. Keep the paper's rank 64,
alpha 128 and three epochs at 2e-5. Use batches of eight, including the short last batch.
For gated imitation choose slope 1 and threshold −5. Both objectives average over
demonstrations. The CPU check `check_experts.py` passed for separate routed expert adapters,
including the gradients on a route with no tokens.

### 2026-12-30 05:28 UTC — Teacher startup

The one-step test at [e23bf1b](https://github.com/marin-community/marin-logbooks/commit/e23bf1bb8787e442931386041939bb698af78c94)
loaded the model but FlashInfer could not find nvcc. Cancelled the stalled coordinator and
confirmed its worker stopped before submitting [ffa23ee](https://github.com/marin-community/marin-logbooks/commit/ffa23ee9512ace816a1acee3ed9eeeb1fba2e943)
with Marin's CUDA bootstrap and an isolated environment. The artifact versions are
`2026.12.30.1` and `2026.12.30.2` respectively. Run the following from the Marin repository
with an isolated secret directory and the version under test.

```bash
uv run python -m experiments.post_training.pedagogical_rl.launch --version 2026.12.30.2 \
  --steps 1 --seed 22401 --thinking-budget 2048 --tracking-gh-issue marin-community/marin-logbooks#224 \
  --description "Check one Snowball teacher update and merged-weight transfer in Reno" --run
```

### 2026-12-30 05:40 UTC — Grouped attention and the matched comparison

At [7d08943](https://github.com/marin-community/marin-logbooks/commit/7d08943097c880c185e3168d3e15e607102d6b19),
`prl224-student-control-01` regraded 31 qualifying lessons but failed on the first attention
call. The GPU kernel expected equal query and key head counts. Teacher smoke version 2 passed
kernel warmup and CUDA graph capture but shared the same learner bug. Stopped that run before
its first update. Expanded the five key and value heads to match the 20 query heads as Grug
does in its reference path. Both retries and second-seed untrained sampling use
[1d7195c](https://github.com/marin-community/marin-logbooks/commit/1d7195c56efca583b159829adfd8fc6841bc2923).

* `prl224-student-control-02` reached update 12 with a gradient norm of 0.96818.
  Use one Reno host with eight H100s, 40 CPUs, 512 GB memory and 512 GB disk.
  Run `python -m experiments.post_training.pedagogical_rl.assimilate --seed 22401 --objective sft --input <untrained-01> --output <student-control-02>`
  with the private regional prefixes. Only adapters persist after local export.
* `prl224-untrained-02` repeats the untrained probe with seed 22402.
* Use the same teacher launch command with version `2026.12.30.3` and 25 steps.
  The first update tests the transfer. At each checkpoint run `sample_checkpoint` with the
  artifact prefix as `--input`, the checkpoint number as `--step` and a fresh `--output`.
  Sampling separately allows all checkpoints to use the controls' eight-way serving setup.
* Direct training uses the same seeds, prompts without the reference, sampler and LoRA settings,
  with `--method direct --steps 75`. Use one on-policy update per batch, normalized within
  prompts by population standard deviation plus 0.0001, mean token loss and no KL term.
  Report checkpoints after 300 and 900 rollouts. The latter matches the teacher plus
  demonstration budget. These optimizer details are replication choices.

### 2026-12-30 05:40 UTC — Hard math protocol

Use 512 unique level-five MATH training questions sampled with seed 224 after removing
Asymptote diagrams and solutions without a boxed answer. Screen each with eight samples.
Use the first 300 with no correct samples, or all qualifying problems if fewer survive.
Evaluate pass@4 independently on AIME 2025 (30), BeyondAIME (100), February HMMT (30)
and November HMMT (30), then take the unweighted mean of the four percentages.
All 702 boxed references passed VerifyIt's math comparison against themselves. No exact
problem strings overlap across splits. The paper does not give the hard-math screening
threshold or sampling parameters. Use temperature 0.6, top-p 0.95, a 16,384-token limit
and a forced close at 8,192 if still thinking. Count truncated and unboxed responses as wrong.

### 2026-12-30 05:43 UTC — Second untrained teacher sample

The 300 examples for seed 22402 matched the manifest, log summaries and object listing.
`prl224-untrained-02` used 2,085,702 sampled tokens. There were 299 forced closes and 135
truncations. Of 137 valid scores, 83 came with scorable demonstrations and **23** passed
the accuracy filter. Mean reachability among the 83 was 0.9179. Use the same SFT recipe
as for seed 22401. For uncertainty on paired comparisons, resample distinct held-out problem
strings with replacement 5,000 times. Keep every solution for a sampled problem together.
Average each metric across training seeds inside the resample, then take differences.
These intervals quantify holdout variation conditional on the fitted models.

The direct comparison uses [9c41ea1](https://github.com/marin-community/marin-logbooks/commit/9c41ea150cf490d2d0973e577f38cd0033d5e680).
The same revision runs `prl224-math-train-01` and `prl224-math-test-01` on separate
eight-H100 Reno hosts. Use `python -m experiments.post_training.pedagogical_rl.screen --split train --seed 22401 --output <fresh-prefix>`
and repeat with `--split test` for the holdout.

### 2026-12-30 05:50 UTC — Lower error but weaker concordance after ordinary SFT

Reno job `prl224-student-control-02` at [1d7195c](https://github.com/marin-community/marin-logbooks/commit/1d7195c56efca583b159829adfd8fc6841bc2923)
succeeded. Its fit manifest reports 31 examples and 12 updates.
The evaluation manifest, logged IDs and object inventory cover all 500 examples.

| Model | CCC | NMSE | Invalid | Forced closes | Sampled tokens | Mean score | Score SD | Pearson r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.2562 | 2.0416 | 62 | 500 | 1,726,116 | 2.679 | 2.518 | 0.347 |
| SFT on seed 22401 | 0.2022 | 1.6943 | 31 | 68 | 750,575 | 3.536 | 2.319 | 0.230 |

Both models produced 500 closed thinking blocks including any inserted markers.
Neither triggered the reference heuristic. SFT moved the mean closer to the gold mean
of 4.791 but the association with the gold scores weakened. The first seed does not
meet the joint improvement criterion. Paired 95% intervals for SFT minus base were
[−0.149, 0.045] for CCC and [−0.639, −0.066] for NMSE.
Reproduce with `PYTHONPATH=. uv run python logbooks/224-snowball-prl/paired.py --reference BASE_LOG --treatment SFT_LOG`.

The first teacher step sampled 78,369 tokens over 12 rollouts. Three received positive
reward. The gradient norm before clipping was 118.64803. The worker validated every
transferred projection against its merged tensor before starting the next step. The second
seed for both RL methods and SFT uses [f77758b](https://github.com/marin-community/marin-logbooks/commit/f77758bf63b4a54934fd0a9c2ebcb0d8dc2ef2dc),
seed 22402, the same schedules and `prl224-student-control-03` for the untrained SFT control.

### 2026-12-30 05:50 UTC — Hard-math transfer choices

Use Equation 1 on the student-facing reasoning only, with beta 1.5 and lambda 1 from
Table 5. The implementation uses logit differences because the two log probabilities have
the same normalizer. A tiny-model check against full log probabilities passed.
Keep the teacher's four-hash answer delimiter from Table 6 and render the generated answer
as a box for the student. Regrade that box before imitation. Use the regression schedule
as a starting point since Appendix C does not give the hard-math optimizer schedule.
Use temperature 0.9 for policy updates and 0.6 for demonstration sampling and evaluation.

### 2026-12-30 05:56 UTC — ORD reaction split

The public [ether0 benchmark](https://huggingface.co/datasets/futurehouse/ether0-benchmark)
contains too few reaction problems to recreate Appendix B. Reconstruct the prediction task
from the first shard of this [ORD mirror](https://huggingface.co/datasets/smitathkr1/ord-reactions/tree/108a359d1efaa800991062ea83a44c76b1d7c367).
This is a new split. The available input list combines reactants, reagents and solvents.
Restrict to one recorded product and at least two distinct inputs. Remove atom maps and
deduplicate by canonical input set and nonempty Bemis–Murcko product scaffold.
RDKit 2025.09.6 accepted all 1,200 isomeric reference products on round trip.
SHA-256 digests of newline-joined reaction IDs in order are below.

| Split | Count | Digest |
| --- | ---: | --- |
| Train | 500 | `8964277c8d55f9484b3197e06cac9b34581154ecc1c5b0abb363e08fc737a39a` |
| Validation | 200 | `3cda7def39da93ecf64d5123c9ae22d98e75b28e4121cf4b6bf7e52d7724e49a` |
| Test | 500 | `622db5e0fd967e5d0939b10a010a477e502a4a62862c59cbe8552aaf98e68c58` |

Use eight samples per problem, temperature 0.9, top-p 0.95, 2,048 private tokens
and an 8,192-token limit. Require exactly one answer with matching isomeric SMILES.
Report total hits divided by attempts and questions with any hit divided by questions.

### 2026-12-30 06:03 UTC — Two-seed regression controls and hard-math baseline

`prl224-student-control-03` succeeded with 23 lessons, nine updates and 500 verified
held-out responses. It used 959,049 sampled tokens. There were 44 invalid scores,
38 truncations, 143 forced closes and 496 complete thinking blocks. No response
matched the reference heuristic.

| Regression | CCC | NMSE | Invalid |
| --- | ---: | ---: | ---: |
| Base | 0.2562 | 2.0416 | 62 |
| SFT 22401 | 0.2022 | 1.6943 | 31 |
| SFT 22402 | 0.2442 | 1.9459 | 44 |
| SFT mean | 0.2232 | 1.8201 | 37.5 |

Paired two-seed changes from base were −0.0330 CCC (95% interval −0.112 to 0.051)
and −0.2216 NMSE (−0.487 to 0.029). Both include zero. Repeat the paired command
with the two SFT logs after `--treatment`. To separate the effect of gating from that
of training the teacher, repeat both SFT runs with `--objective gated` on exactly
the same retained examples. Jobs `prl224-student-gated-01` and `prl224-student-gated-02`
use [c0bb992](https://github.com/marin-community/marin-logbooks/commit/c0bb992836fbdf14665b3c9b24d0634398b8f44f) and
[28c4024](https://github.com/marin-community/marin-logbooks/commit/28c4024010c341e775a3a1db493676590dcb31a8) respectively.

In the first ten batches of teacher seed 22401, 24 of 120 responses earned positive reward.
Six batches produced an update. The last three yielded zero reward across both groups.
The teacher sampled 906,191 tokens against 351,075 for direct training on the same prompts.
The comparison at equal rollout counts can differ substantially in compute.

The hard-math screen and baseline both succeeded at [9c41ea1](https://github.com/marin-community/marin-logbooks/commit/9c41ea150cf490d2d0973e577f38cd0033d5e680).
Of 4,096 training responses, 3,561 were correct and 252 truncated. The screen consumed
14,898,475 sampled tokens. Only 17 of 512 candidates had zero successes out of eight
(9 geometry, 5 number theory, 1 algebra, 1 counting and probability, 1 precalculus).
Keep all 17 per the protocol. This is a small and skewed training set.

| Contest | Solved in four attempts | Pass@4 | Truncated attempts |
| --- | ---: | ---: | ---: |
| AIME 2025 | 20/30 | 66.67% | 41 |
| BeyondAIME | 39/100 | 39.00% | 209 |
| HMMT February 2025 | 20/30 | 66.67% | 48 |
| HMMT November 2025 | 17/30 | 56.67% | 54 |

The unweighted mean was **57.25%** on 8,522,034 sampled tokens. All 760 expected
filenames were present. No response matched the reference heuristic, which is narrower
than a semantic check for a leaked answer. There were 352 truncated attempts.

### 2026-12-30 06:15 UTC — Gating improves NMSE even without teacher training

The two gated controls succeeded on the same 31 and 23 demonstrations, with 12 and nine
updates. Both evaluation manifests and inventories matched 500 expected solutions.

| Gated control | CCC | NMSE | Invalid | Truncated | Forced closes | Sampled tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 22401 | 0.2792 | 1.3840 | 11 | 11 | 31 | 490,714 |
| 22402 | 0.2655 | 1.9029 | 42 | 36 | 105 | 864,663 |

The mean was 0.2724 CCC and 1.6434 NMSE. The two-seed paired change versus the base
student was +0.016 CCC [−0.058, 0.092] and −0.398 NMSE [−0.642, −0.160].
Against ordinary SFT it was +0.049 CCC [−0.008, 0.106] and −0.177 NMSE [−0.332, −0.018].
Gating alone can explain some change from the base model. Use the gated control to assess
the contribution of teacher RL.

### 2026-12-30 06:15 UTC — A failed teacher checkpoint

Seed 22401's first teacher checkpoint yielded zero qualifying demonstrations.
`prl224-teacher-22401-10` at [28c4024](https://github.com/marin-community/marin-logbooks/commit/28c4024010c341e775a3a1db493676590dcb31a8)
completed all 300 samples with 2,788,333 tokens. There were 212 truncations, eight valid
scores and only one structurally complete demonstration. That score missed the cutoff.
No student update was possible. Show this as a failed arm. If averaging over both
initializations, report separately the end-to-end outcome of keeping the base student for
an empty training set. Do not discard failed seeds.

The second teacher at [f77758b](https://github.com/marin-community/marin-logbooks/commit/f77758bf63b4a54934fd0a9c2ebcb0d8dc2ef2dc)
completed 25 updates with 820,511 sampled tokens and 227 positive rewards in 300 rollouts.
Its first ten batches used 398,371 tokens with 64 positive rewards. The ten- and 25-batch
sampling jobs use [ac1b51e](https://github.com/marin-community/marin-logbooks/commit/ac1b51e48dcc78a24b04f92d8f4a0ae8bf52042f)
and [6bf24c9](https://github.com/marin-community/marin-logbooks/commit/6bf24c9546cd5f7b2a18ea5fa8323a18f3183f84).
The training reward requires a valid lesson but gives partial credit for inaccurate scores.
Its positive count is not a count of lessons the student can use.

The untrained MATH teacher at [28c4024](https://github.com/marin-community/marin-logbooks/commit/28c4024010c341e775a3a1db493676590dcb31a8)
yielded one correct lesson on 17 hard problems. Eleven responses hit the limit.
Use the screening command with `--split teacher --screen <math-train-01>`.
The hard-math teacher run uses [6bf24c9](https://github.com/marin-community/marin-logbooks/commit/6bf24c9546cd5f7b2a18ea5fa8323a18f3183f84)
and the regression teacher command with `--screen <math-train-01> --thinking-budget 8192`.
At the same revision use `--products --steps 110 --version 2026.12.30.4` for ORD phase one.
The teacher uses rank 16, dropout 0.05 and the same attention and shared projections as
regression. This freezes routed experts in the teacher, a difference from Appendix C.

### 2026-12-30 06:35 UTC — Coding protocol

The CPU job `prl224-judge-smoke-01` at [774b510](https://github.com/marin-community/marin-logbooks/commit/774b510205a6768dfbafc0529cb5453f741773ec)
passed both correct and incorrect candidates for both graders. Use
`python -m experiments.post_training.pedagogical_rl.judge` in a Reno USERNS pod,
with marin-core, marin-shellbox and system Python 3.12. Use a fresh Shellbox guest with
network denied per program. The wall clock limit is 60 seconds per submission.

Draw up to 1,024 APPS train and 512 APPS test questions in shuffled order, keeping those
whose first reference solution passes the vendored evaluator. Deduplicate normalized statements.
Cap question, solution and test sizes and exclude sensitive topics. Select 100 hard
LiveCodeBench questions from shards 4–6 with public and private cases. The exact hard
split used by the paper is unavailable. Only APPS training prompts can receive a reference.
For each APPS problem, sample eight times and keep the first 200 train and 100 test
problems with zero successes, or all failures if fewer qualify. Measure pass@8 on fresh
generations. Keep the same split and evaluation seeds for every student.

### 2026-12-30 06:36 UTC — Regression after teacher training

Both teacher runs have all 25 expected rollout objects and completion manifests.
At [1d7195c](https://github.com/marin-community/marin-logbooks/commit/1d7195c56efca583b159829adfd8fc6841bc2923),
seed 22401 produced 24 positive rewards on its first 120 samples and only two on the
next 180. The first ten batches had six nonzero updates and 906,191 sampled tokens.
The full run had eight nonzero updates and 2,630,353 tokens. The final checkpoint
sampling job uses [c4a6e0d](https://github.com/marin-community/marin-logbooks/commit/c4a6e0d4062617b3541cba84b1a5ed4944fe7ea4).

Seed 22402 produced 54 qualifying demonstrations at ten batches and 65 at 25.
The two inventories contained all 300 solutions each. In order, there were 172 and 297
valid scores, 147 and 284 scorable demonstrations, 15 and zero truncations,
152 and 300 forced closes and 690,124 and 767,290 sampled tokens. Across all 900
training and sampling rollouts that teacher used 2,277,925 tokens.

`prl224-prl-22402-10` used [63ee24b](https://github.com/marin-community/marin-logbooks/commit/63ee24b23c459ded9f8390db0544b576b7552179)
and the assimilation command with `--objective gated --seed 22402`, reading the 10-batch
sample. It completed 21 updates. There were 500/500 evaluation outputs, 498 valid scores,
one truncation, zero forced closes, 499 thinking blocks, zero reference matches and
106,058 sampled tokens. The resulting 0.0753 CCC and 1.8283 NMSE differ from the
same seed's gated control by −0.190 [−0.300, −0.081] and −0.075 [−0.353, 0.203].
With the base student retained for the empty first seed, the differences from the
two gated controls are −0.107 CCC [−0.175, −0.040] and +0.292 NMSE [0.115, 0.468].
This sensitivity analysis includes only one fitted PRL student. All intervals resample
problems conditional on these runs. They do not cover variation in training.

The first direct checkpoint at [6bf24c9](https://github.com/marin-community/marin-logbooks/commit/6bf24c9546cd5f7b2a18ea5fa8323a18f3183f84)
had 25 nonzero updates and 259 positive rewards from 300 rollouts (671,000 tokens).
It scored 0.0171 CCC and 1.6601 NMSE with 51 invalid answers, 34 truncations,
490 forced closes, zero reference matches and 1,416,736 evaluation tokens.
The mean prediction was 4.7234, close to the target mean of 4.7910. Pearson correlation
was only 0.0174. Predicting the train mean of 4.7154 for every example would score
zero CCC and 1.0009 NMSE. At this point no model beats that constant in squared error.

### 2026-12-30 06:38 UTC — The final student concentrates on a few scores

`prl224-prl-22402-25` used [c4a6e0d](https://github.com/marin-community/marin-logbooks/commit/c4a6e0d4062617b3541cba84b1a5ed4944fe7ea4),
the same gated student command and the final checkpoint sample. It completed 27 updates
on 65 lessons. Its manifest and all 500 filenames agreed with the log. All scores and
thinking blocks were valid with one forced close, zero truncations, zero reference matches
and 255,481 evaluation tokens.

The final student predicted 5 on 318 solutions, 4 on 94 and 3 on 82. Its mean was 4.486
and standard deviation 0.775. It scored **0.0721 CCC and 1.0318 NMSE**. Relative to
the same seed's gated control the changes were −0.193 [−0.280, −0.106] and
−0.871 [−1.134, −0.627]. Relative to the starting model they were −0.184
[−0.261, −0.107] and −1.010 [−1.287, −0.767]. Teacher training improved formatting
and reduced squared error, but agreement deteriorated. In particular, the lower error alone
does not establish an improvement in judging solutions.

`prl224-math-sft-01` uses [b34a9a5](https://github.com/marin-community/marin-logbooks/commit/b34a9a58292fdf2fa9575fceb97fd5b23aac1d7f)
and the ordinary SFT command on the single correct untrained MATH demonstration.
At the same revision use `python -m experiments.post_training.pedagogical_rl.code_pool --output <code-pool-01>`
on 20 CPUs with 80 GB memory and the grader environment above.

### 2026-12-30 06:40 UTC — One of two regression teachers failed at both checkpoints

The final sample from seed 22401 succeeded as a job. All 300 outputs were present.
It used 2,700,497 sampled tokens with 242 forced closes, 198 truncations and four
matches to the reference heuristic. Only one answer parsed, with no scorable lesson.
No student could be fitted at either checkpoint. The run used 8,119,183 tokens in 900
rollouts, 3.56 times as many as the other seed with the same rollout budget.

| Student on 500 solutions | CCC ↑ | NMSE ↓ |
| --- | ---: | ---: |
| Starting Snowball | 0.2562 | 2.0416 |
| SFT from untrained teacher, mean of two seeds | 0.223 | 1.820 |
| Gated imitation from untrained teacher, mean of two seeds | 0.2724 | 1.6434 |
| PRL at 10 batches, only fitted seed | 0.0753 | 1.8283 |
| PRL at 25 batches, only fitted seed | 0.0721 | 1.0318 |
| PRL at 10 batches, base fallback on empty data | 0.1657 | 1.9350 |
| PRL at 25 batches, base fallback on empty data | 0.1642 | 1.5367 |

With the fallback, the final differences from gated imitation were −0.108 CCC
[−0.172, −0.047] and −0.107 NMSE [−0.276, 0.060]. Run
`paired.py --reference gate1.log gate2.log --treatment base.log prl2final.log`
on the corresponding Iris logs. The fallback reuses the measured base score.
This experiment does **not** reproduce a joint gain on both regression metrics.
The direct training comparisons at 900 rollouts are still running.

Use one eight-GPU host to screen the code pool with temperature 0.6, top-p 0.95,
8,192 total tokens and a forced thinking close after 2,048. Use seed 22401 for
screening and 52401 for evaluation. Use the separate CPU grader with 16 concurrent
guests. Verify each verdict batch against the digest of the submitted batch.

### 2026-12-30 06:50 UTC — Controls and second direct checkpoint

`prl224-direct-22402-25` at [c4a6e0d](https://github.com/marin-community/marin-logbooks/commit/c4a6e0d4062617b3541cba84b1a5ed4944fe7ea4)
evaluated the second direct policy after 25 updates, 236 positive rewards and 1,102,891
sampled training tokens. All 500 predictions were present. The student had 69 invalid
answers, 64 truncations, 493 forced closes and zero reference matches in 1,828,767 tokens.
It scored 0.0608 CCC and 1.8941 NMSE. The mean across the two 300-rollout direct policies
was 0.0390 CCC and 1.7771 NMSE. Paired differences versus base were −0.217
[−0.309, −0.124] and −0.265 [−0.575, 0.021].

At the same revision, `prl224-products-base-01` completed 4,000 attempts on the 500
test reactions. Every problem had eight files and each expected seed occurred once.
The student produced 41 exact matches on 31 problems (1.025% pass@1 and 6.2% pass@8).
It used 23,272,177 sampled tokens, with 2,366 truncations, 3,998 forced closes and
no reference matches. Run `uv run --no-sync --with rdkit==2025.9.6 python -m experiments.post_training.pedagogical_rl.products --seed 22401 --split test --output <products-base-01>`.

The first math teacher checkpoint had two nonzero updates in ten batches.
`prl224-math-teacher-22401-10` uses [0b1be69](https://github.com/marin-community/marin-logbooks/commit/0b1be6996811df104e34e19a25dbe8a2cb2e7836).
Run the direct math control with the same screen and budget and `--method direct --steps 28`.
That gives 336 rollouts versus 334 for the teacher including two passes over 17 examples.

The APPS pool filled both targets with grader-verified references and retained 100
LiveCodeBench questions. At [0b1be69](https://github.com/marin-community/marin-logbooks/commit/0b1be6996811df104e34e19a25dbe8a2cb2e7836)
run `coding --mode screen --input <code-pool-01> --output <code-screen-01> --seed 22401`.
Run `code_verdicts --pool <code-pool-01> --output <code-screen-01>` on a separate CPU
worker. Both are modules under `experiments.post_training.pedagogical_rl`.
For teacher RL use `--coding --screen <code-screen-01> --steps 25 --thinking-budget 2048`,
the regression optimizer settings and Equation 1 with beta 0.5 on the lesson reasoning.
Require a complete lesson and a passing program. The CPU grader follows each generator's
output prefix. Sample once per hard training problem at steps 10 and 25.

### 2026-12-30 06:53 UTC — Closed-corpus retrieval

Use the official [BrowseComp-Plus queries](https://huggingface.co/datasets/Tevatron/browsecomp-plus/tree/144cff8e35b5eaef7e526346aa60774a9deb941f),
[corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus/tree/b27b02bc3e45511b8b82a13e6f90ce761df726f6)
and [Qwen3-Embedding-8B index](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes/tree/b3f37f70c33829eb09d04784a54277a31871fd63).
Use the authors' pinned benchmark reader. Read float buffers and document IDs from
the index without executing pickle instructions. Check corpus coverage before training.
Keep only the first 4,096 characters per document for forming snippets and privileged
prompts. Keep all benchmark text in regional storage. Exclude sensitive topics and use
seed 224 to shuffle the remaining queries, taking 630 for training and the next 150
for testing. The paper specifies counts but does not publish its split. Measure mean
per-question recall of gold document IDs retrieved over the trajectory, counting
non-search responses as zero. Log the proportion stating an answer before any results.

The separate 28-step direct math comparison uses
[b9cd424](https://github.com/marin-community/marin-logbooks/commit/b9cd424f956239676ba87163e7911bfcdada24dc).
The code teacher recipe resolved in a dry run. Seven tests passed, including selection
of only eight-attempt failures and exclusion of private programs from the student target.

### 2026-12-30 06:59 UTC — A single math lesson and a failed checkpoint

The one-lesson SFT control made three updates. The completed evaluation contained
760 samples and both expected manifests. It solved 18/30 AIME, 39/100 BeyondAIME,
15/30 February HMMT and 18/30 November HMMT questions. Mean pass@4 was 52.25%,
five points below the base model. There were 264 truncations and zero reference
matches. The ten-batch teacher yielded **no correct lesson** in a single pass over
the 17 hard problems, with 11 truncated responses. Preserve this failure.

As a separate sensitivity analysis sample 16 demonstrations per hard question
(272 trials) at temperature 0.6 from the untrained and both trained checkpoints.
Keep the same prompts, reasoning budget and acceptance rule. Include all correct
lessons, report unique problem coverage and evaluate against the same base student.
This addresses the small number of trials at the cost of additional rollouts.
The direct baseline matches the original single-pass budget only.

### 2026-12-30 06:59 UTC — Search setup

`prl224-search-data-01` used [39f13a1](https://github.com/marin-community/marin-logbooks/commit/39f13a1289e4f47f7ce9a6667b38583aaaff8064).
Run `search_data --output <search-data-01>` as a module on a CPU worker. All 830
questions had their gold documents in the index. The 780 selected questions have
2,267 gold references. All 100,195 document IDs matched and all seven output
objects were present. `prl224-search-cache-01` warmed the regional cache with
`retrieval` in the CPU SkyRL environment at
[6ba59e1](https://github.com/marin-community/marin-logbooks/commit/6ba59e1dcf15d866de263a8d9261d62f45d896e0).

Return three documents per search, with snippets capped at 600 characters each
and 512 tokens combined. Show the teacher at most 1,200 characters per gold document,
capped at 12,000 characters in total. Allow 256 private teacher tokens, 384 tokens per
action, 30 turns and 32,768 tokens including context. Measure early answers by an
answer marker or assertion or a gold answer of at least four characters absent from
the question appearing before the first query. This heuristic can miss paraphrases.
Use one rollout per test question at temperature 0.6 and report search calls.

### 2026-12-30 07:04 UTC — Search training protocol

The search baseline uses [bdaeb12](https://github.com/marin-community/marin-logbooks/commit/bdaeb1215f33c6af96835c976639888593e633ff)
and `run_skyrl(directory, "search", "--data", DATA, "--output", OUTPUT)`, where
DATA is the verified search dataset and directory is a temporary directory.
Test teacher and student prompts on 12 training questions before evaluating base recall.
For training replace `search` with `search_train` and add `--stage` with one of
`teacher`, `control`, `imitate` or `student`. The last two stages take
`--source` pointing to the teacher and imitation prefixes respectively.

Use 150 teacher batches of eight questions with four trajectories each, LR 5e-5.
The teacher gets recall times the jump score (beta 0.25) minus one for an early answer.
The teacher's own private thoughts contribute to policy gradients. Only public actions
contribute to the jump score and student loss. Condition on search results in both.
Select up to 999 random traces with recall at least 0.1, no early answer and a
student sequence that fits 24,576 tokens. Train for 200 gated imitation steps with
batch size six. Continue this student and the starting model separately for 500
RL steps on recall. Both use groups of four for eight questions, LR 2e-5 and
the direct objective described above. Use temperature 0.9 and top-p 0.95 for training.
Use rank 16 attention and shared-expert adapters throughout search so that student
updates can transfer back to the inference workers. The batch shapes, learning rates,
penalty magnitude, adapters, query format and snippet lengths are replication choices.

The extended math runs use [2d91eda](https://github.com/marin-community/marin-logbooks/commit/2d91eda476a4bc70117cf8bd80a8348b252dfa8c)
or later with `--teacher-draws 16` in both `screen` and `sample_checkpoint`.

### 2026-12-30 07:09 UTC — Control schedules and paired math uncertainty

The Reno worker `prl224-paired-math-01` at
[4d2c20c](https://github.com/marin-community/marin-logbooks/commit/4d2c20cad395d16cd94566981a10c3e8f5a88cb2)
ran `paired_tasks.py --task math --reference <math-test-01> --treatment <math-sft-01/eval>`.
Pair outcomes by problem and resample within contests 5,000 times with equal contest
weights. Relative to the base student, the one-lesson control changed pass@4 by
−5.00 percentage points [−11.25, +1.08]. The direction is uncertain. At 07:06 UTC
the experiment prefix contained 142,214,580,431 bytes, excluding temporary caches.

For ORD sample the untrained teacher with the same 110 groups of eight problems and
four samples each as phase one. Use the test command with `--split untrained` and
the same seed. The pretraining weights stay fixed throughout generation. Use the
control serving layout and filter for complete correct demonstrations with at least
ten reasoning tokens. Train an ordinary SFT student. Use the teacher schedule with
`--method direct --steps 170` to compare against direct RL after 3,520 and 5,440
samples. Use validation pass@1 to select a phase, breaking ties in favor of the first.
Show both phases to make the selection transparent.

The retrieval probe on 12 training questions found zero recall for both prompts.
Only two trajectories per prompt searched, with three total calls by the base
student and 31 by the privileged teacher. Five privileged outputs triggered the
early-answer heuristic. Keep the search protocol fixed to test whether the teacher
learns to search instead of simply avoiding the early-answer penalty.

### 2026-12-30 07:14 UTC — Search baseline and extended math control

At [bdaeb12](https://github.com/marin-community/marin-logbooks/commit/bdaeb1215f33c6af96835c976639888593e633ff)
the baseline search run produced 150 distinct trajectories. Mean gold-document recall was
2.744%. The model issued 181 searches on 30 questions, triggered the early-answer
heuristic once and reached a turn or token cap on 144 questions. It sampled 66,803 tokens.
Both search training arms use [8d3e0da](https://github.com/marin-community/marin-logbooks/commit/8d3e0dadc268147eaa64a504ec9aea631de2670b).
A concurrency check counted one CPU grader separately from seven GPU jobs before
the eighth GPU job started. The CPU grader uses no accelerator.

The untrained math teacher at [2d91eda](https://github.com/marin-community/marin-logbooks/commit/2d91eda476a4bc70117cf8bd80a8348b252dfa8c)
provided 21 correct lessons for five of the 17 hard problems. Of those, 15 came from
one geometry problem. The run truncated 185 of 272 attempts. The inventory included
all attempts and the two expected manifests.

### 2026-12-30 07:14 UTC — Regression ablation

For the comparison without Pedagogical Thinking use the regression teacher command
with `--method privileged` and both seeds. Give the model the task and reference
score and use its full native reasoning for reachability and imitation. Keep the
same budget, optimizer, checkpoints, feedback format and one-point accuracy cutoff.
This exposes any reasoning about the supplied score to the student. Use
`probe --mode privileged` for the corresponding untrained teacher. Preserve the
original teacher's separate private plan in the main experiment.

### 2026-12-30 07:43 UTC — Matched budgets, math lessons and code screening

Both direct regression policies completed 75 batches with all 75 rollout objects.
The final evaluations and the following launches use
[2f012a1](https://github.com/marin-community/marin-logbooks/commit/2f012a1fe3d38d578f0c2581066e66a582a2f3e5).

| Seed | Direct nonzero updates | Direct positive rewards / 900 | Direct tokens | Teacher plus demo tokens |
| --- | ---: | ---: | ---: | ---: |
| 22401 | 46 | 335 | 6,368,826 | 8,119,183 |
| 22402 | 73 | 696 | 3,173,293 | 2,277,925 |

The final direct evaluation for seed 22402 had 500 predictions with 88 invalid,
52 truncated and 500 forced closes in 1,560,073 sampled tokens. No response
matched the reference heuristic. It scored −0.0051 CCC and 2.2521 NMSE. For that
seed PRL minus direct training was +0.077 CCC [−0.013, 0.170] and −1.220 NMSE
[−1.485, −0.978]. PRL reduced squared error on this seed but neither trained
student matched the starting model in concordance.

The math teacher finished all 25 batches, with seven nonzero updates and 16 positive
rewards across six distinct prompts. It sampled 3,918,873 tokens. The first ten
batches used 1,832,833 tokens with five positive rewards. The final 17-problem sample
had one usable lesson and ten truncations. The repeat with 16 draws per problem,
the direct ORD policy and the APPS teacher have started.

The APPS screen at [0b1be69](https://github.com/marin-community/marin-logbooks/commit/0b1be6996811df104e34e19a25dbe8a2cb2e7836)
completed all 192 batches. The CPU worker graded 12,288 submissions, 3,990 of which
passed. There were 44,914,012 sampled tokens, 3,104 truncated attempts, 9,439 forced
closes and 132 reference matches. The student missed all eight attempts on 423 of
1,024 train questions and 471 of 512 test questions. Use the first 200 and 100
respectively as planned. The training and test pools differ substantially in difficulty.

The root Python environment alone lacks the SkyRL model and RDKit packages. With the
SkyRL source, locked CPU environment and RDKit site packages on the search path,
Pyrefly reported zero errors for the experiment directory after narrowing the model
and tokenizer types. The tiny-model completion and gradient check passed again.

### 2026-12-30 07:57 UTC — Both direct policies deteriorated at 900 rollouts

The seed 22401 direct evaluation completed all 500 solutions at
[2f012a1](https://github.com/marin-community/marin-logbooks/commit/2f012a1fe3d38d578f0c2581066e66a582a2f3e5).
The policy produced 295 invalid predictions, 285 truncations, 500 forced closes and
no reference matches in 4,011,289 evaluation tokens. It scored −0.0863 CCC and
3.5860 NMSE. The sharper deterioration on this seed drives part of the apparent
advantage of the fallback, where we leave the starting policy untouched.

| Regression comparison | CCC ↑ | NMSE ↓ |
| --- | ---: | ---: |
| Base | 0.2562 | 2.0416 |
| Direct, 300 rollouts, two-seed mean | 0.0390 | 1.7771 |
| Direct, 900 rollouts, two-seed mean | −0.0457 | 2.9191 |
| PRL, 900 rollouts, only fitted seed | 0.0721 | 1.0318 |
| PRL, 900 rollouts, base fallback on empty data | 0.1642 | 1.5367 |

| Paired difference, first minus second | CCC change and 95% interval | NMSE change and 95% interval |
| --- | ---: | ---: |
| Direct at 900 minus base | −0.302 [−0.385, −0.220] | +0.877 [0.611, 1.159] |
| PRL with fallback minus direct at 900 | +0.210 [0.147, 0.272] | −1.382 [−1.610, −1.175] |
| PRL with fallback minus base | −0.092 [−0.131, −0.053] | −0.505 [−0.643, −0.383] |
| PRL with fallback minus gated untrained imitation | −0.108 [−0.172, −0.047] | −0.107 [−0.276, 0.060] |

The matched comparison favors PRL with fallback over direct RL. It does not reproduce
the joint gain over base reported in [Table 1](https://oasys-lab.org/papers/pedagogical-rl.pdf#page=8).
The failed PRL seed has no fitted score. The fallback applies only to the separate
end-to-end sensitivity analysis. Use `paired.py` with the two final direct evaluation
logs as reference and the base and final seed 22402 student logs as treatment.

In the larger math sample, 17 of 272 attempts from the final teacher qualified,
covering five distinct problems with 166 truncations. This compares to 21 lessons
on five problems for the untrained teacher. The 16-draw final checkpoint used
[2f012a1](https://github.com/marin-community/marin-logbooks/commit/2f012a1fe3d38d578f0c2581066e66a582a2f3e5).
The single-lesson math PRL student and base code evaluation use
[60da87f](https://github.com/marin-community/marin-logbooks/commit/60da87ff58b935123efef71852e2c27b9a705593).
Run `coding --mode test --seed 52401 --input <code-screen-01> --output <code-base-01>`
and use that output for its paired CPU grader.

### 2026-12-30 08:26 UTC — Few usable code lessons and a matched retrieval comparison

Base Snowball solved 5 of 100 APPS and 21 of 100 LiveCodeBench problems at pass@8.
All 25 batches had verdicts. Of 800 attempts per benchmark, 6 and 81 passed,
297 and 572 truncated, 723 and 800 required closing the private block, and 10 and
zero matched the reference heuristic. Evaluation sampled 3,683,912 and 5,410,785
tokens respectively. The APPS evaluation uses fresh draws after selecting failures.

The teacher at [2f012a1](https://github.com/marin-community/marin-logbooks/commit/2f012a1fe3d38d578f0c2581066e66a582a2f3e5)
used `launch --coding --screen <code-screen-01> --thinking-budget 2048 --seed 22401 --steps 25`
with the same version as regression. Run the CPU grader against its submission prefix.
Across 300 rollouts, only 18 received positive reward. Five batches changed the teacher.
Through step 10 there were 510,997 sampled tokens, nine positive rewards and three
updates. The full run used 1,222,318 tokens.

At [4ca99e4](https://github.com/marin-community/marin-logbooks/commit/4ca99e4bdc08fbb8b4abd2ad54435c46c8f0ab66)
use `coding --mode teacher --seed 22401 --input <code-screen-01>` for the untrained
teacher and `sample_checkpoint --input <code-teacher> --step 25` or step 10 for the
trained versions. Use a fresh output and matching grader per command. The untrained
teacher yielded eight passing lessons on 200 problems, with 68 truncations in 953,405
tokens. The final teacher produced six passing lessons, with 19 truncations in
753,734 tokens. Both required 182 forced closes. The regular expression matched
126 and 122 responses respectively, including private reasoning. It cannot measure
leakage into the retained lessons. Direct training uses `--method direct --steps 58`
for 696 rollouts against 700 for teacher training plus both demonstration samples.

The single-lesson math PRL student scored 56.33% mean pass@4, below base at 57.25%
and above the untrained imitation control at 52.25%. The student solved 20 AIME,
42 BeyondAIME, 17 February HMMT and 18 November HMMT problems. There were 249
truncations and one reference match among 760 attempts. Compare these with the
direct policy and the larger demonstration samples on the same questions.

The retrieval teacher and direct policy are training. In addition to the paper's
500 student RL steps, evaluate the step-350 student adapter with
`search_train --stage matched --source <search-student-01>`. This matches the
direct policy at 16,000 total rollouts including the teacher's 4,800. In
`paired_tasks.py --task search --questions <search-data-01>` report full recall,
early answer rate, recall through 1, 5 and 10 calls, calls, distinct documents and
limit rate in that order. Verify the full recall against the held-out gold IDs.
A six-call fixture with one repeated result set recovered 50% through call five and
100% by call ten. All ten experiment tests passed.

### 2026-12-30 08:33 UTC — Direct math comparison

The direct math policy completed 28 batches of 12 rollouts. It used 3,942,745
training tokens and made 12 nonzero updates from 15 positive rewards. This compares
336 direct rollouts to 300 teacher rollouts and 34 demonstration draws. The
[direct evaluation](https://github.com/marin-community/marin-logbooks/commit/4ca99e4bdc08fbb8b4abd2ad54435c46c8f0ab66)
used `sample_checkpoint --input <math-direct-22401-28> --step 28` with the complete
version 3 artifact. There were 328 truncations and no reference matches in
8,111,230 tokens. Each row below covers the same 190 problems with four draws each.

| Model | AIME / 30 | BeyondAIME / 100 | Feb / 30 | Nov / 30 | Mean pass@4 | Change from base in points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 20 | 39 | 20 | 17 | 57.25% | — |
| Direct | 17 | 28 | 13 | 13 | 42.83% | −14.42 [−21.75, −7.25] |
| Untrained teacher, SFT | 18 | 39 | 15 | 18 | 52.25% | −5.00 [−11.25, +1.08] |
| Final teacher, gated | 20 | 42 | 17 | 18 | 56.33% | −0.92 [−5.92, +4.00] |

Run [paired_tasks.py](https://github.com/marin-community/marin-logbooks/blob/4d886829fa54a1d9ec92f4c39e177b958723a2d9/logbooks/224-snowball-prl/paired_tasks.py)
with the base and then direct outputs as references. The final PRL student beat
direct by 13.50 points [5.75, 21.17]. Ordinary imitation also beat direct by 9.42
points [1.92, 16.75]. Both students learned from one demonstration. The main
difference is the decline under direct RL. Intervals quantify variation across
test problems for these fixed policies and draws, excluding variation across training runs.

The earlier APPS teacher produced eight passing lessons, with 27 truncations,
162 forced closes and 141 reference matches over 774,567 tokens. The two lesson
passes and teacher training used 2,750,619 tokens in total. Use
`assimilate --input <lessons> --seed 22401 --objective gated` for both checkpoints
and `--objective sft` on untrained lessons. Use those settings also for the
extended math students at [4d88682](https://github.com/marin-community/marin-logbooks/commit/4d886829fa54a1d9ec92f4c39e177b958723a2d9).
The extended math run spends more rollouts than the direct comparison.

### 2026-12-30 09:00 UTC — More lessons reduced math truncation

At [4ca99e4](https://github.com/marin-community/marin-logbooks/commit/4ca99e4bdc08fbb8b4abd2ad54435c46c8f0ab66)
the step-10 math teacher produced 16 correct lessons on five questions from 272
draws. Nine came from one geometry question. There were 179 truncated responses
in 3,468,381 tokens. Use [fedddd0](https://github.com/marin-community/marin-logbooks/commit/fedddd0cfae1436ca02b744d15d0d6dc21765493)
for this student and the paired comparisons. The teacher plus both sampling
passes required 844 rollouts for the extended comparison.

| Student | Lessons / updates | AIME | Beyond | Feb | Nov | Mean pass@4 | Change from base in points [95% interval] | Truncated / 760 | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untrained teacher, SFT | 21 / 9 | 16 | 33 | 16 | 17 | 49.08% | −8.17 [−14.42, −2.17] | 3 | 5,102,207 |
| Step 10, gated | 16 / 6 | 17 | 36 | 17 | 19 | 53.17% | −4.08 [−11.59, +3.08] | 13 | 5,295,564 |
| Step 25, gated | 17 / 9 | 20 | 36 | 17 | 17 | 54.00% | −3.25 [−9.92, +3.25] | 2 | 5,020,949 |

Each teacher supplied lessons on only five distinct problems. The final gated model
used 34.5% fewer evaluation tokens than its one-lesson counterpart (7,671,333).
Its change relative to the extended SFT model was +4.92 points [−1.92, +11.83].
The three extended students triggered no reference matches. No student beat base
on the point estimate, including either teacher checkpoint.

The first ORD teacher completed 110 batches with 56 nonzero updates, 15,402,042
tokens and 449 positive rewards across 183 distinct reactions. Of 3,520 attempts,
441 earned positive reward before or at batch 50 and only eight afterward.
Continue the planned protocol, including the second phase from the final adapter.
Use `reaction_audit.py --source <teacher-artifact>` on a regional CPU worker
with RDKit 2025.9.6 to classify each attempt and check stored accuracy. Phase one
imitation and the untrained teacher use [fedddd0](https://github.com/marin-community/marin-logbooks/commit/fedddd0cfae1436ca02b744d15d0d6dc21765493).
Storage was 202,895,777,521 bytes under the experiment prefix at 08:40 UTC.

### 2026-12-30 09:11 UTC — Why the ORD teacher stopped earning reward

The [reaction audit](https://github.com/marin-community/marin-logbooks/blob/df574f830caf1b025c98c957e39e8104832448a5/logbooks/224-snowball-prl/reaction_audit.py)
reproduced all 3,520 stored accuracy values. Count completed responses without the
required lesson structure as format failures. Check product accuracy only for parsed
lessons. The last two columns count accepted lessons and the subset whose student
reasoning matched a heuristic for references to the supplied product.

| Batches | Truncated | Format | Incorrect | Too short | Accepted | Reference matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–25 | 421 | 272 | 4 | 0 | 103 | 38 |
| 26–50 | 63 | 345 | 53 | 1 | 338 | 59 |
| 51–75 | 420 | 369 | 6 | 0 | 5 | 0 |
| 76–100 | 248 | 550 | 0 | 0 | 2 | 0 |
| 101–110 | 66 | 253 | 0 | 0 | 1 | 0 |

Only 14 responses cleared the format and length checks in the final 60 batches.
The first student regraded and retained 449 demonstrations, then made 171 updates.
Carry all qualifying lessons forward without an additional post hoc filter.

The step-25 coding student and SFT control used [fedddd0](https://github.com/marin-community/marin-logbooks/commit/fedddd0cfae1436ca02b744d15d0d6dc21765493).
Both finished generation before grading finished. For remaining coding evaluations,
let the generator publish the expected submission hashes, problem IDs and seeds.
Release its GPUs and require the CPU worker to verify all batches before writing
the score manifest. The grader and per-program limits stay fixed. A test verifies
aggregation in seed order and rejection of altered records. Eleven tests passed,
and Pyrefly reported zero errors with the optional dependencies available.

### 2026-12-30 09:27 UTC — The first ORD student improves on base

The first phase used 3,520 teacher rollouts. Its validation score was 186/1,600
exact attempts and 58/200 reactions solved. Test pass@1 increased from 41/4,000
to 399/4,000, or **1.025% to 9.975%**. Pass@8 went from 31/500 to 140/500,
or **6.2% to 28.0%**. Paired 95% intervals for the changes in percentage points
were +8.95 [7.23, 10.83] and +21.8 [17.8, 25.8]. The evaluation used 980,398
tokens with 35 forced closes and two truncations. The original heuristic flagged
six responses. The untrained teacher generated 138 qualifying lessons on 92
reactions with 41 reference matches. It truncated 1,987 of 3,520 attempts and
generated 20,597,538 tokens.

At [91bc22e](https://github.com/marin-community/marin-logbooks/commit/91bc22ecc73f14beafef101aac2b63c1c5ba549b)
repeat the ORD launch command with `--steps 60 --seed 22403 --prior-student <ord-student1>`.
The new teacher starts from the phase-one teacher adapter. For the untrained
teacher control run `assimilate --objective sft --seed 22401 --input <ord-untrained-01>`
with RDKit. To distinguish the effect of training the teacher from changing the loss,
also run gated imitation on the 138 lessons. Report the original comparison separately.
The first regression ablation, step-10 coding student and evaluation of the 58-step
coding control use this revision too. For paired intervals use `paired_tasks.py`
with either `--task ord` or `--task code`, the corresponding base as reference,
and test prefixes as treatments.

| Code student | Split | Pass@8 / 100 | Change from base in points [95% interval] | Correct / 800 | Truncated | Forced | Reference matches | Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | APPS | 36 | +31 [21, 41] | 67 | 149 | 700 | 11 | 2,954,512 |
| SFT | LiveCodeBench | 21 | 0 [−8, 8] | 75 | 201 | 793 | 1 | 3,555,814 |
| PRL 25 | APPS | 18 | +13 [4, 22] | 22 | 84 | 661 | 18 | 2,651,345 |
| PRL 25 | LiveCodeBench | 29 | +8 [0, 16] | 86 | 255 | 750 | 5 | 3,872,619 |

Both students made three updates. The direct policy completed 696 training attempts
with 99 passes and 26 nonzero updates in 2,354,484 tokens. All 58 rollout objects
were present. Compare both PRL students with this policy and with SFT.

As a post hoc measurement check, run `response_audit.py --input <evaluation-prefixes>`
in Reno. Reproduce the original reference flags and expand the score-oriented pattern
to include references to supplied products, solutions and answers. Count a natural
thinking block only when exactly one pair of delimiters appears in order with no
injected closing token. This check uses archived tokens and leaves scores unchanged.

### 2026-12-30 09:30 UTC — Reference wording matters on reaction prediction

[Replaying the student outputs](https://github.com/marin-community/marin-logbooks/blob/25565a3be15ef74128e85f2751311013c37ee093/logbooks/224-snowball-prl/response_audit.py)
reproduced the original flags. The broader pattern matched **1,146/4,000 (28.65%)**
phase-one test responses and 1/4,000 base responses. The six phase-one matches
reported above substantially undercount relevant wording. Use the expanded rate
for ORD. A response can refer to an imaginary reference without having seen any
privileged information. The starting model produced a single complete thinking
block without intervention twice in 4,000 attempts. The student did so 3,965 times.

On math, the broader heuristic flagged 6 base, 0 direct, 3 SFT and 4 PRL responses
out of 760 each. It flagged 4, 2 and 4 respectively for extended SFT, early PRL
and final PRL. Counts of naturally completed single blocks were 165, 198, 165
and 171 in the main comparison, then 224, 220 and 242 in the extended comparison.

Next count which fixed expressions triggered the reaction flags. As a conservative
sensitivity check, count every flagged answer as incorrect while retaining all
attempts in the denominator. Compare this with the primary exact-match score.

### 2026-12-30 09:38 UTC — Phase two stopped at the first checkpoint

The [phase-two launch](https://github.com/marin-community/marin-logbooks/commit/91bc22ecc73f14beafef101aac2b63c1c5ba549b)
stopped at batch ten. All 320 attempts scored zero in 925,576 sampled tokens.
The initial smoke check required a nonzero update even though phase two starts
from an already trained teacher. Keep the failed version 2026.12.30.4 separate.
Rerun all 60 batches with the same seed and starting adapters under version
2026.12.30.5. Log unchanged phase-one weights explicitly at checkpoints with
zero updates. If no correct examples are available, report the failed phase and
retain the first student. The affected test runner passed all 11 tests.

The [second reference check](https://github.com/marin-community/marin-logbooks/commit/bb82bdf72ec53f23a70276d41aa52a61b6432c36)
found “reference product” in 873 of 4,000 phase-one outputs, “reference answer”
in 222 and “reference solution” in 65. These counts can overlap. Assigning zero
credit to every flagged attempt leaves 306/4,000 correct (7.65%) and 125/500
solved (25.0%). Base scores stay unchanged. The second seed of the regression
ablation also uses this revision.

### 2026-12-30 09:44 UTC — The early code student's grader stopped during teardown

The generator finished all 1,600 test submissions. The original CPU worker and
its first retry both stopped during guest cleanup after logging a 60-second
candidate deadline. Batch zero already had verdicts. Persist subsequent deadline
failures before guest teardown, using the grading limit, batch, request hash
and position as the key. A fresh grading worker can honor the recorded failure
if teardown raises, while continuing to check the remaining submissions with
the same sandbox and limits. Keep the original generated outputs. The second
attempt at phase-two ORD training and sampling the first regression ablation
checkpoint use [bd4fae8](https://github.com/marin-community/marin-logbooks/commit/bd4fae862cdfafce531b2b9010a8c575cf13d6fb).

### 2026-12-30 10:06 UTC — The ORD imitation control also improves

The untrained-teacher SFT model made 54 updates. On validation it scored 174/1,600
exact and solved 60/200 reactions. On test it scored **429/4,000 (10.725%)**
and solved **144/500 (28.8%)**, with 2,185,912 tokens, 482 forced closes and seven
truncations. The expanded pattern matched 1,139 responses, including 1,116 with
“reference product”. Giving flagged samples zero credit leaves 340/4,000 and 133/500.
In the primary comparison phase-one PRL minus SFT was −0.75 points [−2.38, +0.93]
at pass@1 and −0.80 [−4.60, +3.00] at pass@8. These results do not establish a
benefit from training the teacher. The loss-control student, first plain privileged
student and later checkpoint samples use [1fa710f](https://github.com/marin-community/marin-logbooks/commit/1fa710f7df825f765482b4ed062f796dd76c0d62).

The repeated phase-two ORD teacher made an update within the first seven batches,
despite starting from the same weights and seed as the failed launch. Treat it
as a separate run. Fixed seeds do not guarantee identical generation here.

The direct search policy averaged 11.76% training recall across steps 126–150
and 4.45% over steps 151–174. The teacher averaged 73.52% over steps 51–75
with access to the gold documents. These are training measurements. Keep both
final 500-step evaluations and the PRL step-350 comparison. Add an exploratory
comparison to account for deterioration late in training. For each student policy,
run `select_search.py <full-training-log>` to choose the end of the 25-step block
with the highest training recall, using the earlier checkpoint for ties. This
compares 20 blocks of 800 trajectories per policy. Use no held-out scores for
selection. Reuse already evaluated checkpoints. The evaluation command for all
intermediate steps is now `search_train --stage checkpoint --source <run>/step-<n>`,
including step 350 for matched rollouts. The selector correctly rejected a partial log.

### 2026-12-30 10:11 UTC — PRL transferred better to LiveCodeBench than APPS

All five code policies have 25 verified batches of 64 attempts apiece. The
step-10 grader retried four times. With [1fa710f](https://github.com/marin-community/marin-logbooks/commit/1fa710f7df825f765482b4ed062f796dd76c0d62),
the second and third retries each persisted one deadline failure in batch one
before a teardown timeout. The fourth resumed from these records and finished
with the original submissions, hidden cases and grading limits.

| Policy | APPS pass@8 | LiveCodeBench pass@8 | APPS attempts passed | Live attempts passed |
| --- | ---: | ---: | ---: | ---: |
| Base | 5% | 21% | 6 | 81 |
| Direct | 19% | 12% | 86 | 43 |
| Untrained teacher, SFT | 36% | 21% | 67 | 75 |
| PRL step 10 | 23% | 29% | 34 | 95 |
| PRL step 25 | 18% | 29% | 22 | 86 |

| PRL checkpoint minus comparison | APPS points [95% interval] | LiveCodeBench points [95% interval] |
| --- | ---: | ---: |
| Step 10 minus base | +18 [9, 28] | +8 [1, 15] |
| Step 25 minus base | +13 [4, 22] | +8 [0, 16] |
| Step 10 minus direct | +4 [−5, 13] | +17 [9, 25] |
| Step 25 minus direct | −1 [−10, 8] | +17 [10, 25] |
| Step 10 minus SFT | −13 [−23, −3] | +8 [1, 16] |
| Step 25 minus SFT | −18 [−28, −8] | +8 [2, 15] |

Each benchmark has 100 problems and 800 attempts per model. Direct RL produced
more passing APPS submissions than SFT but solved fewer distinct problems.
The step-10 and direct students sampled 7,100,280 and 5,086,273 evaluation tokens,
with 472 and 49 truncations, 1,455 and 1,592 forced closes, and 18 and 14 reference
matches respectively. Use [61b798b](https://github.com/marin-community/marin-logbooks/commit/61b798bb10f12da0c8dffe699b901c8687b24346)
for the final paired comparisons. Both PRL students outperformed direct RL on the
out-of-domain code benchmark. The broad claim of superiority over all controls
on both benchmarks in [Table 3](https://oasys-lab.org/papers/pedagogical-rl.pdf#page=9)
did not transfer to this Snowball run. No adjustment for multiple comparisons
was applied. The intervals describe held-out problem variation for one training seed.

### 2026-12-30 10:33 UTC — Gating alone and the plain privileged teacher

Using [1fa710f](https://github.com/marin-community/marin-logbooks/commit/1fa710f7df825f765482b4ed062f796dd76c0d62),
gated imitation of the 138 untrained ORD lessons reached 180/1,600 on validation
and **470/4,000 (11.75%)** on test. It solved 147/500 (29.4%) with 1,650,737
sampled tokens, 309 forced closes and four truncations. It took the same 54
updates as ordinary SFT. Of 131 reference matches, 110 mentioned a reference
product. Counting all matches as failures leaves 459 correct and 146 solved.
PRL phase one minus gated imitation changed pass@1 by −1.775 points [−3.48, −0.07]
and pass@8 by −1.4 [−5.2, 2.4]. These exploratory results favor the simpler
teacher on the first measure. The validation ordering differs from the test ordering.

Both plain privileged regression teachers completed 25 batches. Use
`launch --method privileged --steps 25 --thinking-budget 2048` and the same
seed-specific commands as for the main regression experiment. Each checkpoint
has 300 fresh attempts. “Kept” counts complete lessons with at least ten reasoning
tokens and predicted score within one point of the target.

| Seed | Updates | Positive / 300 | Training tokens | Step 10 kept | Step 10 tokens | Step 25 kept | Step 25 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22401 | 23 | 199 | 450,621 | 65 | 361,923 | 70 | 122,997 |
| 22402 | 10 | 34 | 998,371 | 12 | 868,782 | 1 | 446,385 |

Use [61b798b](https://github.com/marin-community/marin-logbooks/commit/61b798bb10f12da0c8dffe699b901c8687b24346)
for sampling the early checkpoint on seed 22402 and
[59823a1](https://github.com/marin-community/marin-logbooks/commit/59823a1a1043fd62cacf316be20c2b6ca193793e)
for its final checkpoint, plain untrained sampling, the final seed 22401
student, early seed 22402 student, first plain SFT student and direct ORD
step-110 evaluation. The first untrained plain teacher yielded eight qualifying
lessons on seed 22401.

The seed 22401 early student scored 0.339 CCC and 1.397 NMSE with two invalid
scores. Its changes from base were +0.082 [−0.026, +0.186] and −0.645 [−0.964, −0.334].
The final student scored −0.040 CCC and 1.285 NMSE with five invalid scores.
It predicted exactly five on 431/500 problems, up from 113/500 at the earlier
checkpoint. Lower error here coexists with worse discrimination.

### 2026-12-30 11:07 UTC — Removing the teacher plan helped early on regression

All six plain privileged students completed the same 500 examples. The untrained
teacher supplied eight and four lessons. The seed 22402 final student and plain
SFT student use [2caaa7d](https://github.com/marin-community/marin-logbooks/commit/2caaa7d504a39588611c34e59253bfb40528ea77).
The score-oriented heuristic flagged no responses from these students.

| Teacher | Seed | Lessons | CCC | NMSE | Invalid | Truncated | Forced | Evaluation tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untrained, SFT | 22401 | 8 | 0.2530 | 1.7313 | 40 | 39 | 500 | 1,514,207 |
| Untrained, SFT | 22402 | 4 | 0.2140 | 1.9637 | 50 | 46 | 500 | 1,575,080 |
| Step 10, gated | 22401 | 65 | 0.3385 | 1.3965 | 2 | 0 | 193 | 777,944 |
| Step 10, gated | 22402 | 12 | 0.2751 | 1.7005 | 45 | 44 | 495 | 1,567,675 |
| Step 25, gated | 22401 | 70 | −0.0404 | 1.2848 | 5 | 1 | 29 | 244,976 |
| Step 25, gated | 22402 | 1 | 0.0774 | 2.5262 | 42 | 32 | 500 | 1,475,457 |

With both seeds at the early checkpoint, CCC was 0.307 and NMSE 1.548. Relative
to base the changes were +0.051 [−0.034, 0.134] and −0.493 [−0.768, −0.235].
Relative to plain SFT the changes were +0.073 [0.005, 0.139] and −0.299
[−0.497, −0.099]. Final versus early changed CCC by −0.288 [−0.350, −0.225]
and NMSE by +0.357 [0.193, 0.524]. The fixed final checkpoint lost the early
benefit. Neither a high teacher reachability score nor a low error alone assures
that the student ranks candidate solutions correctly.

The second ORD teacher run completed 60 batches with 6,654,627 sampled tokens and
two nonzero updates. Regrading classified 1,619 format failures, 298 truncations,
one wrong product and two accepted lessons from different reactions. Use
[2caaa7d](https://github.com/marin-community/marin-logbooks/commit/2caaa7d504a39588611c34e59253bfb40528ea77)
to continue the first student on these two lessons for three epochs. The step-110
direct control scored 44/1,600 on validation and 102/4,000 on test, solving 70/500.
Its evaluation used 15,250,791 tokens with 1,003 truncations and 3,997 forced closes.
The broader reference heuristic matched seven responses, all incorrect.
The regional experiment prefix held 442,832,618,438 bytes at 10:53 UTC.

### 2026-12-30 12:07 UTC — Validation selected phase one and the final direct policy

The two ORD phases and their direct counterparts are complete. Each test evaluation
has eight draws per reaction on 500 reactions. Select the phase with more correct
validation attempts out of 1,600. The primary metric counts all attempts, including
those matching the expanded reference pattern. The final column shows pass@1 if
every flagged response instead receives zero credit.

| Policy | Validation correct | Test correct | Test solved | Pass@1 | Pass@8 | Reference flags | Unflagged pass@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | — | 41 | 31 | 1.025% | 6.2% | 1 | 1.025% |
| Direct 110 | 44 | 102 | 70 | 2.550% | 14.0% | 7 | 2.550% |
| Direct 170, selected | 103 | 256 | 113 | 6.400% | 22.6% | 31 | 6.400% |
| Untrained teacher, SFT | 174 | 429 | 144 | 10.725% | 28.8% | 1,139 | 8.500% |
| Untrained teacher, gated | 180 | 470 | 147 | 11.750% | 29.4% | 131 | 11.475% |
| PRL phase one, selected | 186 | 399 | 140 | 9.975% | 28.0% | 1,146 | 7.650% |
| PRL phase two | 147 | 352 | 123 | 8.800% | 24.6% | 663 | 7.700% |

| PRL minus direct in points | Pass@1 [95% interval] | Pass@8 [95% interval] |
| --- | ---: | ---: |
| At 3,520 rollouts | +7.425 [5.75, 9.23] | +14.0 [10.0, 18.2] |
| At 5,440 rollouts | +2.400 [0.83, 4.05] | +2.0 [−1.8, 6.0] |
| Selected by validation | +3.575 [1.85, 5.38] | +5.4 [1.4, 9.6] |

The second PRL student made three updates on two examples. In 771,481 test tokens
it required six forced closes with zero truncations. Pass@1 changed by −1.175
points [−2.28, −0.10] relative to phase one. Final direct training reached 66
nonzero updates with 132 positive rewards in 24,713,225 tokens. At step 110
the corresponding figures were 28, 38 and 18,104,574. Both teacher phases together
used 22,056,669 tokens, excluding the stopped attempt. The final direct evaluation
sampled 10,128,215 tokens, with 3,933 forced closes and 43 truncations.

Run [9f72ac7](https://github.com/marin-community/marin-logbooks/commit/9f72ac7047185f2420d62fff466a8ea8847b44f8)
with `sample_checkpoint --input <direct-170-artifact> --step 170` in the RDKit
environment, then use the final direct test output as the paired reference.
The reaction result supports a gain over direct training and base. The untrained
teacher supplied fewer examples and had the best test scores when using the same
gated loss. The results give no evidence that training the teacher was necessary
for the improvement on this split.

### 2026-12-30 13:00 UTC — Direct search recovered after the decline

The [direct policy](https://github.com/marin-community/marin-logbooks/commit/8d3e0dadc268147eaa64a504ec9aea631de2670b)
completed 500 training batches (16,000 rollouts, 10,724,820 sampled tokens,
263 nonzero updates). All 500 rollout files, 20 checkpoint directories and
150 held-out episodes were present. Mean training recall fell from 11.76% in
steps 126–150 to zero in steps 251–275, then rose to 15.24% in steps 476–500.
The training-only selector picked the final checkpoint. Use
[6d12b00](https://github.com/marin-community/marin-logbooks/commit/6d12b0061278c8e28b632b5a4e800276580febff)
for the selector and paired comparison.

| Policy | Searched | Calls | Distinct docs per question | Recall after 1 call | After 5 | After 10 | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 30/150 | 181 | 0.99 | 2.74% | 2.74% | 2.74% | 2.74% |
| Direct | 150/150 | 2,132 | 4.53 | 9.94% | 17.08% | 17.08% | 17.08% |

The direct student retrieved more evidence on its first search, gaining 7.20
points [3.03, 11.60] over base when allowing at most one call. The full gain
was 14.33 points [9.50, 19.53]. No additional gold IDs appeared after the
fifth call. The direct student generated 107,564 evaluation tokens, never
matched the early-answer heuristic and hit a limit on 65/150 questions.
This is a retrieval metric. Answer correctness is outside the comparison.

### 2026-12-30 15:20 UTC — The search student learned to retrieve before follow-up RL

The [search teacher](https://github.com/marin-community/marin-logbooks/commit/8d3e0dadc268147eaa64a504ec9aea631de2670b)
completed 150 batches and 150 nonzero updates. We verified all 150 training files,
six checkpoint directories and the final adapter. Of 4,800 trajectories
(12,737,741 sampled tokens), 3,596 met the recall and early-answer criteria
before the student length filter. The [imitation run](https://github.com/marin-community/marin-logbooks/commit/7502befdca5b4f3835dbf0af13180a2bcb990d01)
trained for 200 steps on 999 trajectories covering 419 of the 630 training questions.
All 150 held-out episodes were present. Use the 07:04 recipe with
`--stage imitate --source <search-teacher-01>` and then
`--stage student --source <search-imitate-01>` at the imitation revision.
The student starts a fresh optimizer for RL.

The imitation-only student searched on 123 of 150 questions. It used 3,462
calls and 163,713 sampled tokens, reached a limit on 121 questions and never
triggered the early-answer heuristic. It retrieved 6.62 distinct documents per
question, more than direct RL's 4.53. Recall was lower than direct RL's at
every budget. It reached 5.31% after one call, 8.13% after five, 9.54% after
ten and 10.47% overall. Against base this was a gain of 2.56 percentage points
[−0.27, 5.73] after one call and 7.72 [3.50, 12.13] overall. These prefix
scores truncate recorded trajectories without rerunning the policy under a
shorter budget. The primary comparison with direct RL follows student RL.

### 2026-12-31 02:27 UTC — Search recall improved at equal rollout count

The [step-350 evaluation and paired analysis](https://github.com/marin-community/marin-logbooks/commit/690542c9a9174c2a1f6707e1f497436aa452b78a)
used `search_train --stage checkpoint --source <search-student-01>/step-350`
and `paired_tasks.py --task search --questions <search-data-01> --reference <search-control-01>/eval --treatment <search-imitate-01>/eval <search-student-350>`.
We verified the source adapter, 150 episodes and exact held-out IDs. The interval
estimates below resample questions in pairs 5,000 times.

| Calls allowed per question | Direct RL | PRL at step 350 | PRL minus direct, percentage points [95% interval] |
| --- | ---: | ---: | ---: |
| 1 | 9.94% | 6.91% | −3.03 [−7.02, 0.69] |
| 5 | 17.08% | 21.61% | +4.53 [0.13, 9.12] |
| 10 | 17.08% | 25.55% | +8.47 [4.05, 13.24] |
| Full | 17.08% | 29.17% | +12.09 [7.18, 17.50] |

Before follow-up RL, imitation trailed direct RL by 6.61 points [1.12, 12.50].
At step 350, PRL searched on all 150 questions, retrieved 17.71 distinct
documents per question and triggered no early-answer flags. Its gain came
from later searches. It used 4,365 calls and 299,146 sampled tokens during
evaluation. It reached a limit on 148 questions. A recall gain alone does
not establish that it could answer the questions or stop reliably.

Both policies used 16,000 training trajectories. PRL used 4,800 for the
teacher and 11,200 for the student (343 nonzero student updates).
These cost 12,737,741 and 19,223,420 sampled tokens respectively, or
31,961,161 total versus 10,724,820 for direct RL. This comparison does
not hold computation fixed. The full 500-step student and the training-only
selector remain separate comparisons.

### 2026-12-31 06:27 UTC — Final search recall exceeded direct RL but fell after step 350

The [student](https://github.com/marin-community/marin-logbooks/commit/7502befdca5b4f3835dbf0af13180a2bcb990d01)
completed 500 batches and 491 nonzero updates. All 500 rollout files, 20
checkpoint directories, the final adapter and 150 evaluation episodes were
present. The student used 16,000 rollouts, 26,591,031 sampled tokens and
451,729 search calls. Including the teacher gives 20,800 training rollouts
and 39,328,772 sampled tokens. The direct control used 16,000 rollouts and
10,724,820 sampled tokens. Neither count charges for scoring, imitation
updates, retrieved text or embedding queries.

| Final PRL versus | Recall difference in percentage points [paired 95% interval] |
| --- | ---: |
| Base | +20.74 [15.20, 26.45] |
| Direct RL | +6.40 [1.34, 11.67] |
| Imitation of the trained teacher | +13.02 [7.94, 18.22] |
| Step 350 | −5.69 [−11.05, −0.64] |

The final policy searched on all 150 questions and made 4,289 searches. It averaged
14.84 distinct documents, generated 259,745 tokens and triggered no early-answer
flags. It reached a limit on **150 of 150 questions**. After the first call it
trailed direct RL by 4.16 points [−7.90, −0.75]. The differences through five
and ten calls were +2.91 [−1.94, 7.94] and +4.92 [−0.02, 9.96]. There is
little evidence here for a gain under a short search budget.

At [12c10f8](https://github.com/marin-community/marin-logbooks/commit/12c10f89f98ce24ddfdfa19ca5b62d586686a9cc),
repeat the paired search command with the direct evaluation as reference and
`<search-student-01>/eval` as treatment. Then use the final student as
reference against `<search-base-01>`, `<search-imitate-01>/eval` and
`<search-student-350>`. Reverse the last three signs for the table.

The [paper's Table 2b](https://oasys-lab.org/papers/pedagogical-rl.pdf#page=9)
reports 1.5% base, 8.3% direct, 5.5% after imitation and 25.2% after
follow-up RL for Qwen3-4B. Snowball reproduced the ordering on our split.
The gain over direct RL was smaller, and extra search calls mattered.

### 2026-12-31 08:02 UTC — Checkpoint selection and final decision

The exploratory training-only rule picked student step 300 (31.44% recall
in batches 276–300) and direct step 500 (15.24% in batches 476–500).
Run `select_search.py` on each complete student training log. Use the same
checkpoint command as step 350 with `<search-student-01>/step-300`.

Iris preempted `prl224-search-student-300` after it logged 96 questions.
The automatic retry refused to overwrite the existing output. The
[fresh evaluation and analysis](https://github.com/marin-community/marin-logbooks/commit/89589eb73452ed83542688697c40dad9765fe7e2)
used `search-student-300-02` for both the output and the treatment against
`<search-control-01>/eval`. Its source record pointed to step 300. We verified
the final manifest and all 150 question IDs. Only this complete run counts.
Even the first 96 questions differed between runs (25.53% and 29.76% recall)
despite the fixed seed. The paired intervals omit this generation variability.

| Policy | Recall after 1 / 5 / 10 calls | Full recall | Gain over direct in points [95% interval] |
| --- | ---: | ---: | ---: |
| Direct 500 | 9.94% / 17.08% / 17.08% | 17.08% | — |
| Training-selected PRL 300 | 7.07% / 21.94% / 25.64% | 27.15% | +10.07 [4.81, 15.66] |
| Equal rollouts PRL 350 | 6.91% / 21.61% / 25.55% | 29.17% | +12.09 [7.18, 17.50] |
| Final PRL 500 | 5.78% / 19.99% / 22.00% | 23.48% | +6.40 [1.34, 11.67] |

The selected student searched on every question, made 4,273 calls, sampled
324,664 tokens and retrieved 18.03 distinct documents per question. It reached
a limit 147 times and never triggered the early-answer heuristic.

**Decision.** Keep the search and LiveCodeBench findings as evidence for a
task-specific benefit. The strongest evidence for search is the repeated
advantage over direct RL across the prespecified budgets. Those comparisons
share a training run and questions. They do not isolate teacher optimization
from access to demonstrations or the extra compute. LiveCodeBench improved
over both direct RL and ordinary imitation, but that improvement reversed on
APPS. For reaction prediction, imitation of the untrained model with a gated
loss is the stronger starting point. For math and regression, check the number
and diversity of usable explanations before training a student.

The results do not justify replacing direct RL or ordinary imitation across
Snowball tasks. Keep this implementation on the research branch. No Marin
production change is proposed. The most informative follow-up would compare
a trained and an untrained search teacher at fixed token and search budgets,
score final answers and repeat training across seeds.

**Checks.** All experiment jobs reached terminal states. The regional experiment
prefix held 486,646,048,220 bytes in 65,819 objects, excluding shared model
caches. All 11 affected tests passed with
`uv run --no-project infra/ci/run_tests.py --base-ref c6b1d8bc --workers 4`.
Pyrefly reported zero errors and 17 warnings for the experiment package with
the SkyRL source and environment and RDKit 2025.9.6 on its search path.
