---
title: "Where should Marin draw module boundaries for automated model development?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/186"
related_issues: []
research_branch: "codex/186-model-factory"
marin_base_revision: "ad4881b7d29e33b98d4f29c84d821dc53ff66346"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Where should Marin draw module boundaries for automated model development?

## Question and decision criteria

Which parts of data preparation, infrastructure, pre-training and post-training can a contributor replace independently? For each, identify the artifact the next stage consumes, a reference implementation, the allowed changes, the budget, and an independent check that would reject a spurious win. Prefer existing interfaces and replayable evidence. Reserve accelerator work for comparisons that survive a low-cost check.

## Baseline

Compare the current implementation with one replacement under a fixed input and evaluator. A faster equivalent implementation and a policy that changes what a model learns require different evidence. Charge for finding the candidate and using it separately. Measure whether a fresh consumer can use the output. Retain failures and inconclusive experiments.

## Entries

### 2026-12-26 15:25 UTC - What should a benchmark hold fixed?

Read the named benchmark papers, rules and repositories and followed their citations and [Lab Index](https://labindex.ai/timeline) leads. Searched for training agents, recursive self-improvement, data selection, post-training, algorithm efficiency, kernel verification and production reports. This is a purposive survey. Protocol revisions matter for [DeepRSI](https://artificialanalysis.ai/evaluations/deeprsi) and [PostTrainBench](https://posttrainbench.com/blog/posttrainbench-1-3/).

Use six categories throughout the issue, organized by what is allowed to change. Data, infrastructure, pre-training and post-training produce artifacts. Verification determines whether to admit and rank them. The research loop chooses which experiments to try and what to carry forward.

Three design anchors are [ATE-Bench §4](https://arxiv.org/abs/2605.31463) for measuring the effort of changing a framework, [Mini-Frontier-Lab §2](https://arxiv.org/abs/2612.17333) for cross-stage use, and [801 §3 and Fig. 14](https://arxiv.org/abs/2611.10719) for decisions in a run too expensive to repeat. In [AutoData §5](https://arxiv.org/abs/2609.19754), gains on a proxy did not yield a statistically significant CORE gain. Do not equate passing an artifact check with model improvement.

Next map the categories to current Marin source and prior experiments. Identify small CPU comparisons and freeze their protocols before running them.
