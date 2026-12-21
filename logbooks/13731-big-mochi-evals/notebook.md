---
title: "How Big Mochi performed on 23 benchmarks"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin/issues/13731"
related_issues: ["https://github.com/marin-community/marin/issues/12798", "https://github.com/marin-community/marin/issues/13048"]
research_branch: "codex/13731-big-mochi-evals"
marin_base_revision: "f6e7bcf5432cf579ff178952f103e309da07a4b9"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# How Big Mochi performed on 23 benchmarks

Mochi gained **8.14 points** on average over 200 steps of reinforcement learning. In the [Marin evaluation report](https://github.com/marin-community/marin/issues/13731) we compare four checkpoints with 14 other models. This notebook records how we chose the runs and which conclusions depend on those choices.

[Scores by benchmark](evidence/matrix.csv) · [Model averages](evidence/summary.csv) · [Reproduction guide](evidence/README.md) · [Benchmark descriptions](https://github.com/marin-community/marin/pull/13714)

## What we compared

We started from supervised fine-tuning checkpoint 400407 and used step 200, the planned end of [Big Mochi](https://github.com/marin-community/marin/issues/12798), for the comparison with other models. Step 150 scored higher on agent tasks and lower on chat. Picking the better checkpoint for each benchmark would overstate what a single checkpoint could do.

We used [Marin’s evaluation policy](https://github.com/marin-community/marin/blob/f6e7bcf5432cf579ff178952f103e309da07a4b9/experiments/evaluation/policy/versions/marin_2026_12_10/README.md). We gave all 23 benchmarks equal weight, kept task deadlines fixed across models and calculated changes before rounding. Each model used its own serving configuration. Throughput and server load can affect the scores.

## December 16–18, 2026 — When did the gains appear?

We ran [Eval Mini](https://github.com/marin-community/marin/tree/6829ab71a3c5/experiments/evaluation/configs/mini_2026_11_30) at eight checkpoints. Mochi gained about three quarters of its final Mini improvement by step 30. Fewer answers ended in repetitive reasoning at the output limit, although that change explains little of the gain in the first ten steps.

The [training log](https://github.com/marin-community/marin/issues/12798#issuecomment-7846185067) reports 43.26 for step 200. The separate [run used here](evidence/eval_mini.csv) scored 44.50. We haven’t established why the two results differ. Mini uses selected questions, different judges and different budgets, so we compare checkpoints within Mini.

## December 17–21, 2026 — How much did serving matter?

We evaluated the full suite on [one Marin commit](https://github.com/marin-community/marin/commit/f6e7bcf5432cf579ff178952f103e309da07a4b9) to make the checkpoints comparable. In [those runs](evidence/reference.csv), Mochi gained 7.11 points overall. On agent benchmarks it gained 3.40 points. At step 200, [476 of 1,036 agent trials](evidence/episode.csv) reached the deadline.

Mochi used 16 replicas. A follow-up request could reach a different replica that had to process the conversation again. We [kept turns of each task together](evidence/routing.patch) and repeated the evaluations for Mochi and Snowball. We used every valid rerun, including decreases. For 16 Mochi chat results we had no valid replacement. The [run list](evidence/provenance.csv) identifies each score and commit.

Mochi’s gain on the six agent benchmarks rose to 7.18 points. Most of the difference came from two SWE-bench evaluations. We also changed internal request handling, and load varied across runs. A [separate experiment with shared servers](evidence/phase2_3_full_analysis.json) found that faster responses didn’t consistently improve scores. The size of the agent gain remains uncertain.

## December 21, 2026 — Which conclusions held up?

Mochi’s average rose from 37.37 to 45.51. After excluding nine benchmarks with [possible exposure to evaluation material](evidence/coverage.csv), the gain was 5.77 points. We chose those exclusions after reviewing matches. Five of the remaining benchmarks lacked pre-training coverage. This comparison cannot isolate a causal effect of memorization.

We excluded GLM’s December 18 results after [scores fell on all 11 benchmarks we could compare](evidence/glm.csv). Combining scores from three other dates raised the average from 54.23 to 63.27. GLM’s score remains provisional. We also replaced DeepSeek, the judge, with Nemotron 3 Super in the model comparison. The [commit list](evidence/commits.csv) identifies the five versions behind the scores and 11 other versions used during the investigation.

## Reproducing the comparison

Follow the [offline reproduction steps](evidence/README.md) to rebuild the tables and check the figures. The [interactive table](evidence/eval_table.html) opens locally after download. The package includes grouped measurements and labels for matching runs across files. The underlying responses, training records and unpublished timing instrumentation remain private.

The [coverage ledger](evidence/coverage-joins.csv) shows which scores were part of each review. We still need to review all 24 Mochi agent reruns for possible use of published solutions. The first review does not establish how often that occurred in the reruns. We retained recorded grades and report sensitivity to flagged passes separately.

This archive records the evaluation. It introduces no change to Marin’s evaluation code.
