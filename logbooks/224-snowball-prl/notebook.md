---
title: "Can Snowball learn from its own answer-informed explanations?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/224"
related_issues: ["https://github.com/marin-community/marin/issues/13820"]
research_branch: "codex/224-snowball-prl"
marin_base_revision: "55a38793881c52979e5861b29f54cb0bcf110404"
archive_template_revision: "83221f40a789184a2e6d8dbe7b01103909cfa3d0"
status: active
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
