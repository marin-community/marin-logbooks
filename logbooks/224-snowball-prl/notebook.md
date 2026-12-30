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
