---
title: "Lessons from an answer-informed teacher for Snowball on hard math"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/213"
related_issues: ["https://github.com/marin-community/marin/issues/13820"]
research_branch: "codex/213-pedagogical-rl-snowball"
marin_base_revision: "9980c2eaba49ff378ec11e21398406e4ba51cec9"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Lessons from an answer-informed teacher for Snowball on hard math

Pedagogical RL ([paper](https://oasys-lab.org/papers/pedagogical-rl.pdf)) trains a teacher that sees a problem's final answer to write lessons for a student that does not. This notebook records a trial of its building blocks on Snowball 67B-A2B. The result is negative, and teacher RL was never run.

## Question and decision criteria

- Goal and why it matters: on hard math, plain RL gets few correct samples to learn from. If a teacher can turn a known answer into a sound derivation, it can supply training text where the student fails.
- Baseline and alternatives: untrained Snowball SFT; a student trained on lessons written without the answer.
- Evidence needed to choose: (1) the teacher writes correct lessons without copying whatever answer it is given; (2) the lessons are sound; (3) a student trained on them improves on held-out hard math. The rule set before training was: stop if the answer-informed arm does not beat the untrained student; drop the answer if it does not beat the problem-only arm.
- Constraints and unresolved questions: about 127 checked test problems, one training run per arm.

### Terms

- **Student score G.** For each lesson token, `d` is the log-probability of the student's most likely token minus that of the actual token. `G = exp(-(1/β) · log(mean(exp(β·d))))`. It is 1 when every token is the student's top choice. A higher β punishes single surprising tokens more. The paper uses β = 1.5 for Qwen and 0.5 for Llama on hard math.
- **Sound.** A blind reader marked the lesson `valid` or `slip` (an error that does not break the argument). The [rubric](analysis/reading-rubric.org) defines all five verdicts. Readers were GPT models, not people.
- **Capped.** The reply reached the token limit without finishing. It counts as wrong.
- **Arm A / arm B.** Lessons written with the correct answer in the teacher's prompt / from the problem alone.
- Ranges are 95% bootstrap intervals over problems, except the reading and score comparisons, which resample lessons.

### About this archive

- Times are UTC job times. Costs run from job start to finish.
- **The code was not committed before the runs.** Commit [`17cac36966`](https://github.com/marin-community/marin-logbooks/commit/17cac369665b6e3062319ce637e65857161c2931) holds the final archived copies, published on 2026-12-29. The jobs ran from a checkout of Marin `9980c2eaba` plus the new `experiments/post_training/pedagogical_rl/` folder. That checkout no longer exists. The operator's recorded `git status` output never listed another file.
- Storage paths, cluster names and reader names are replaced by placeholders such as `<bucket>`, `<workdir>` and `reader_a`. Fill them in before running anything.
- `step0.py` changed between jobs. [`step0-history/`](step0-history/) has patches from three earlier versions to the final one. The first two jobs used a still earlier version that was not kept separately.
- Prompts with problem text, model replies, lessons, reader files and per-sample scores are not published. The two trained models were deleted on 2026-12-25.
- For this archive, the 127-problem table, its differences and length analysis, and the EvalLite table were recomputed from per-sample labels, and they match. The Step 0 and Step 0M numbers are copied from the original analysis.

## Baseline

- Date: 2026-12-24 20:43
- Published source revision: `17cac36966` (see above)
- Configuration, command, and external inputs: [`evaluate.py`](../../experiments/post_training/pedagogical_rl/evaluate.py) through [`submit-eval.sh`](launch/submit-eval.sh). Model [`open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21`](https://huggingface.co/open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21), 127 checked Polaris problems, 8 samples each, temperature 0.9, top-p 0.95, 32,000-token limit.
- Environment and hardware when relevant: 8 H100, vLLM, 36,864-token context.
- Result and evidence:

| mode | correct | capped | median tokens |
|---|---|---|---|
| `/nothink` | 11.6% | 47.3% | 26,179 |
| `/think` | 20.0% | 74.7% | 32,000 |

- Limitations: `/nothink` replies are not short. Snowball opens no thinking block there but often reasons at length in the visible answer.

**How the 127 problems were chosen.** Of 2,596 Polaris problems with earlier Snowball samples, 386 had a pass rate above 0 and at most 40%. About two thirds of those had a wrong key, a missing figure, ambiguous text or a similar fault. One agent read the candidates and kept 127. The earlier samples came from an RL run that started from Snowball SFT, not from the SFT model itself.

## Entries

### 2026-12-23 22:07 UTC - Step 0: exact-math fails the copying check

- Question or hypothesis and reason for trying it: can Snowball, shown the answer, write a correct lesson on problems it cannot solve? [`baselabs/exact-math`](https://github.com/marin-community/marin/issues/13762) has an exact grader and a near-zero base pass rate. Some prompts gave a wrong answer: a teacher that argues for it is copying, not deriving.
- Published source revision: `17cac36966`; the exact `step0.py` for this job was not kept.
- Command or material configuration: [`submit.sh`](launch/submit.sh), inputs from [`build_inputs.py`](inputs/build_inputs.py). 128 problems from 8 families; 256 plain, 512 right-answer and 128 wrong-answer replies; temperature 1.0, top-p 1.0.
- Environment and hardware when relevant: 8 H100, 3.1 H100-hours.
- Result, including failure or restart: on the same 64 problems the teacher gave the right answer 25% of the time when shown the right one, and the wrong answer 30% of the time when shown a wrong one. Without the answer it solved none.
- Evidence: [table by family](results/step0-exact-math.md).
- Interpretation and limitations: a correct final answer says nothing about the lesson on this dataset.
- Decision and next action: drop exact-math. Repeat on the 127 Polaris problems.

### 2026-12-23 22:18 UTC - Step 0: Snowball as teacher on Polaris

- Question or hypothesis and reason for trying it: does copying disappear on ordinary contest math, and can shorter thinking avoid the token cap?
- Published source revision: `17cac36966`, with [earlier versions](step0-history/)
- Command or material configuration: [`submit-fallback.sh`](launch/submit-fallback.sh), [`submit-nucleus.sh`](launch/submit-nucleus.sh), [`submit-prompt-test.sh`](launch/submit-prompt-test.sh), [`submit-nothink.sh`](launch/submit-nothink.sh). Prompts are in [`inputs/`](inputs/). The first row uses temperature 1.0 and top-p 1.0; the others use 0.9 and 0.95.
- Environment and hardware when relevant: 8 H100; 3.8, 2.8, 2.4 and 1.9 H100-hours.
- Result, including failure or restart:

| teacher setting | correct | capped | argues for a wrong answer | problems with a correct lesson |
|---|---|---|---|---|
| full thinking, temperature 1.0 | 19% | 78% | 0 of 128 | 52 (4 tries each) |
| full thinking, temperature 0.9 | 30% | 70% | 0 of 128 | 71 (4 tries each) |
| asked to think briefly | 34% | 67% | 0 of 64 | 58 (2 tries each) |
| brief thinking, working notes | 34% | 65% | 0 of 64 | 62 (2 tries each) |
| thinking cut at 8K tokens | 54% | 45% | 25% of 64 | 95 (2 tries each) |
| no-thinking mode | 60% | 28% | 58% of 64 | 104 (2 tries each) |

- Evidence: [temperature 1.0](results/step0-polaris-temperature-1.0.md) and [temperature 0.9](results/step0-polaris-temperature-0.9.md) tables. Those tables require the lesson tags; "correct" above accepts a boxed answer anywhere in the visible reply, so it is higher.
- Interpretation and limitations: the model ignored the request to think briefly. Finished replies still used a median of about 15,000 to 20,000 thinking tokens. After the 8K cut the lesson had its own 8,000-token limit, so that cap rate is not directly comparable. Settings that finish more often also copy more.
- Decision and next action: have blind readers judge lessons from the two settings that finish.

### 2026-12-23 23:15 UTC - Step 0: soundness and the student score

- Question or hypothesis and reason for trying it: teacher RL would reward correctness times G. That only helps if G prefers sound lessons.
- Published source revision: `17cac36966`
- Command or material configuration: [`submit-rescore.sh`](launch/submit-rescore.sh) scores lessons as private thinking and as a visible answer. [`build_reading2.py`](analysis/build_reading2.py) makes the blind packs: 60 correct lessons from 30 problems, one per setting, two of three readers each.
- Environment and hardware when relevant: 8 H100, 0.6 H100-hours for the scoring job.
- Result, including failure or restart:

| 30 lessons per setting | no thinking | cut at 8K |
|---|---|---|
| both readers say sound | 1 | 7 |
| readers disagree | 1 | 1 |
| both readers say unsound | 28 | 22 |

  Chance that a sound lesson outscores an unsound one, at β = 0.5 (50% is no signal):

| lessons | sound / unsound | as private thinking | visible, empty thinking | no-thinking mode |
|---|---|---|---|---|
| both settings | 8 / 50 | 18% (6 to 32) | 38% (19 to 57) | 34% (21 to 49) |
| 8K cut only | 7 / 22 | 31% (12 to 52) | 67% (35 to 100) | 73% (50 to 92) |

- Evidence: [`read2_report.py`](analysis/read2_report.py), [`copy_auc.py`](analysis/copy_auc.py), [`rescore_compare.py`](analysis/rescore_compare.py). Readers agreed on sound or unsound for 58 of 60 (kappa 0.87).
- Interpretation and limitations: β = 1.5 is unusable here. Correct lessons score about 0.0005 as private thinking, and a few ordinary words decide the value. In no-thinking mode G did separate correct lessons from copied wrong ones on the same problem (80%, range 66 to 93, 28 problems), but it was not shown to find sound reasoning. Only 8 lessons were sound, so this rests on few examples. An earlier round called 48 of 98 full-thinking lessons valid, but its rubric counted harmless slips as wrong and most lessons had one reader.
- Decision and next action: stop Snowball as its own teacher. Our prediction, not tested, is that this reward would favor smooth but wrong arguments that end in the right answer. Try a stronger teacher.

### 2026-12-24 05:23 UTC - Step 0M: Mochi 535B as teacher

- Question or hypothesis and reason for trying it: does a stronger teacher finish, and are its lessons sound and natural enough for Snowball?
- Published source revision: `17cac36966`, with the [Step 0M version of `step0.py`](step0-history/step0m.diff)
- Command or material configuration: [`submit-mochi.sh`](launch/submit-mochi.sh) and [`submit-mochi-score.sh`](launch/submit-mochi-score.sh). Teacher: Mochi SFT step 400407, a branch of [`open-athena/Marin-Mochi-535B-A23B`](https://huggingface.co/open-athena/Marin-Mochi-535B-A23B). Same problems, "think briefly" prompt, seeds and sampling as Snowball.
- Environment and hardware when relevant: 16 GB200 GPUs, about 17 GB200-hours; 0.6 H100-hours to score.
- Result, including failure or restart:

| teacher | prompt | replies | correct | capped |
|---|---|---|---|---|
| Mochi | problem only | 127 | 48% | 50% |
| Mochi | plus correct answer | 254 | 64% | 36% |
| Mochi | plus wrong answer | 64 | 2% | 98% |
| Snowball | plus correct answer | 254 | 33% | 67% |
| Snowball | plus wrong answer | 64 | 0% | 100% |

  With the answer, Mochi beats Snowball by 31 points on the same problems (22 to 39). The answer adds 16 points for Mochi (8 to 25). Of 60 correct lessons, both readers called 38 sound and 15 unsound, and split on 7: a mean sound share of 69% (58 to 80).
- Evidence: [`mochi_pass1.py`](analysis/mochi_pass1.py), [`mochi_pass2.py`](analysis/mochi_pass2.py), [`read3_report.py`](analysis/read3_report.py). Reader agreement 53 of 60 (kappa 0.73).
- Interpretation and limitations: Mochi's lessons surprise Snowball about as much as Snowball's own (0.16 against 0.20 as private thinking, 0.44 against 0.47 as a visible answer, β = 0.5). The problem-only prompt differs from the answer prompt, so the 16 points mix prompt and answer. Copying is unsettled because 63 of 64 wrong-answer replies never finished. G still did not clearly find sound lessons: 61% (42 to 79).
- Decision and next action: use Mochi's lessons in one fine-tuning trial, with a problem-only control that uses the same prompt apart from the answer. Do not start teacher RL.

### 2026-12-24 20:40 UTC - Stage 2: lessons for training

- Question or hypothesis and reason for trying it: collect matched lessons with and without the answer on problems outside the test set.
- Published source revision: `17cac36966`
- Command or material configuration: [`submit-stage2.sh`](launch/submit-stage2.sh), [`build_stage2.py`](inputs/build_stage2.py), one reply per problem and arm for 694 Polaris problems. Selection began with 936 problems whose key was supported by at least two earlier correct replies and whose pass rate was at most 62.5%. Duplicate checks ([`dup_check.py`](inputs/dup_check.py), [`dup2.py`](inputs/dup2.py)) removed copies and rewordings of test problems, leaving 818 before a final text screen.
- Environment and hardware when relevant: 16 GB200 GPUs, about 38 GB200-hours.
- Result, including failure or restart:

| arm | correct | kept for training |
|---|---|---|
| A, answer shown | 494 of 694 (71%) | 473 |
| B, problem only | 349 of 694 (50%) | 321 |

- Evidence: [`grade2.py`](analysis/grade2.py) lists the format filters. Two readers judged 30 kept lessons per arm: about 60% sound in both, A minus B +2 points (-22 to +27).
- Interpretation and limitations: showing the answer yields more usable lessons. Thirty per arm cannot rule out a large difference in soundness. About 4 in 10 lessons had a gap or a false step and were kept.
- Decision and next action: train one Snowball per arm on visible answers in `/nothink`, the mode in which Snowball finds these lessons least surprising.

### 2026-12-25 04:26 UTC - Stage 2: discarded packed run

- Question or hypothesis and reason for trying it: first full run of arm A.
- Published source revision: `17cac36966` holds the corrected recipe. The discarded run lacked `pack=False`.
- Command or material configuration: as below, but the launcher's default packed several lessons into each sequence.
- Environment and hardware when relevant: 32 H100, 19.6 H100-hours.
- Result, including failure or restart: 120 steps covered the lessons 7.2 times instead of 2. The loss fell to 0.05 by step 88.
- Evidence: [`rowcount.py`](analysis/rowcount.py) counts sequences per pass.
- Interpretation and limitations: configuration error found from the loss. The model was not tested.
- Decision and next action: set `pack=False` and rerun.

### 2026-12-25 05:07 UTC - Stage 2: training and held-out results

- Question or hypothesis and reason for trying it: do the lessons improve Snowball, and does the answer matter?
- Published source revision: `17cac36966`
- Command or material configuration: [`stage2.py`](../../experiments/post_training/pedagogical_rl/stage2.py) through [`submit-train.sh`](launch/submit-train.sh) with learning rate 1e-5 and 120 steps. Adam, cosine decay to 10%, 12 warmup steps, 8 lessons per step, 4,096-token sequences, loss on the lesson only. Arms differ only in data.
- Environment and hardware when relevant: 32 H100 per run. Stage 2 used 57.5 H100-hours in total, including the discarded run, the baseline and all tests.
- Result, including failure or restart: arm A made 2 passes (last logged loss 0.26), arm B 3 passes (0.04).

| model | correct, `/nothink` | correct, `/think` | capped, `/nothink` | capped, `/think` | median tokens, `/nothink` | median tokens, `/think` |
|---|---|---|---|---|---|---|
| untrained | **11.6%** | **20.0%** | 47.3% | 74.7% | 26,179 | 32,000 |
| arm A | 4.5% | 7.2% | 0.3% | 0.2% | 1,213 | 1,161 |
| arm B | 5.0% | 6.5% | 0.1% | 0.5% | 883 | 933 |

| difference in points | `/nothink` | `/think` |
|---|---|---|
| A minus untrained | -7.1 (-10.0 to -4.2) | -12.8 (-17.1 to -8.6) |
| B minus untrained | -6.6 (-9.9 to -3.1) | -13.5 (-17.6 to -9.2) |
| A minus B | -0.5 (-2.1 to +1.1) | +0.7 (-1.2 to +2.7) |

  In `/think`, untrained Snowball opened a thinking block in all 1,016 replies. The trained models opened none.

  EvalLite, 1,500 prompts, one try each, 8,192-token limit:

| group | prompts | untrained | arm A | arm B |
|---|---|---|---|---|
| all | 1,500 | 57.6 | 54.5 | 53.6 |
| MATH-500 | 500 | 77.2 | 76.2 | 75.0 |
| MMLU-Pro | 200 | 66.5 | 62.0 | 59.0 |
| Nemotron tool use | 165 | 24.2 | 0.6 | 0.0 |
| HumanEval+ | 164 | 73.2 | 72.6 | 78.7 |
| IFEval | 150 | 34.0 | 38.7 | 32.7 |
| IFBench | 140 | 26.4 | 14.3 | 15.0 |
| MBPP+ | 111 | 66.7 | 75.7 | 76.6 |
| GPQA | 50 | 42.0 | 56.0 | 46.0 |
| AIME24 | 20 | 10.0 | 15.0 | 20.0 |

- Evidence: [EvalLite differences and cap rates](results/stage2-evallite.txt), [accuracy under shorter length budgets](results/stage2-length-budget.txt), [`eval2.py`](analysis/eval2.py), [`evallite_pairs.py`](analysis/evallite_pairs.py), [`budget.py`](analysis/budget.py).
- Interpretation and limitations: overall EvalLite falls 3.1 points for A (0.4 to 5.7) and 4.0 for B (1.4 to 6.6). Tool use and IFBench fall and MBPP+ rises beyond noise in both arms, with no correction for reading ten rows. The 8K limit cuts off 28% of untrained replies and 1 to 2% of trained ones, so EvalLite favors short replies. Shorter replies are the main suspect for the held-out loss. If replies over 4,000 tokens count as wrong, both arms lead in `/think` (6.6% and 6.5% against 1.3%) and are level within noise in `/nothink`. That check was added after seeing the result and does not prove the cause. The cause of the tool-use loss is unknown.
- Decision and next action: stop, by the rule set before training.

## Final decision

- Selected approach and evidence: none. Both arms fell below untrained Snowball on held-out math and EvalLite.
- Rejected alternatives and why:
  - Snowball as its own teacher: full thinking rarely finishes, and shortened thinking gives mostly unsound lessons.
  - Teacher RL with correctness times G: G was not shown to select sound lessons with either teacher.
  - Showing the teacher the answer: it gives more usable lessons, but no measurable gain in the student.
  - The same recipe on Mochi as the student: on hold until a recipe preserves `/think` and general skills.
- Marin contribution PRs: none.
- Reproduction instructions: check out `17cac36966`, fill in the placeholders, then run each step's builder in [`inputs/`](inputs/), its script in [`launch/`](launch/) and its analysis in [`analysis/`](analysis/). The selected Polaris problem list and stored replies are not included, so new inputs will differ from the originals.
- Cost: about 73 H100-hours and 55 GB200-hours.
- Remaining uncertainty:
  - One learning rate and one run per arm. The arms had equal steps, not equal passes.
  - 105 of the 127 test problems appear almost word for word in public datasets that Snowball's earlier training drew from ([`contam.py`](inputs/contam.py)). They were excluded from this training only.
  - Lessons as private thinking, lessons filtered for soundness, and a teacher trained with RL were not tested.
  - A new attempt should first keep the student's long reasoning, and mix in ordinary data so that `/think` and tool use survive.
