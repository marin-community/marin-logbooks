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

### 2026-12-26 15:32 UTC - What can we reuse?

The [literature survey](https://github.com/marin-community/marin-logbooks/issues/186#issuecomment-8096553467) defines the categories. Searched the three weekly summaries ending December 20, the public blog, discussion and issue threads, the logbooks and main and branch code. Checked later updates on GitHub. Echo required an unavailable authenticated client. Treat this as a review of accessible evidence, with no private telemetry.

[The reference pipeline](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/experiments/references/reference_training_pipeline.py#L4-L27) connects two passes via live store metadata. [Data Belay](https://github.com/marin-community/marin/issues/11582#issuecomment-6944197467) already compares sources under a controlled recipe. [Belay](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/CONTRIBUTING.md#L37-L73) has a separate recipe and [registry](https://github.com/marin-community/marin/blob/898b3c022afee59d0b107c6c6b10c7ccd3318b95/experiments/belay/registry/X0221-cplm-plus-copy-head.yaml). [RL comparisons](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/docs/recipes/rl-experiments.md#L414-L437) already separate guards from objectives. [Mochiko](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/experiments/grug/moe_hero_ep/mochiko.py#L4-L22) supplies a checkpoint chain.

In each case, identify the cost and the later test that could reverse a local decision. [The routing replay](https://github.com/marin-community/marin-logbooks/blob/ac42632e71e492fca07fd00e02a0c1b8f4c2e21c/logbooks/140-mochi-levanter/notebook.md#L2310-L2334), [the synthesis study](https://github.com/marin-community/marin/pull/10623) and [the small-model forecast](https://github.com/marin-community/marin-logbooks/blob/d86f0c8ac0ef004fedab00a624276a91b570dc47/logbooks/125-ladder-forecast/notebook.md#L681-L688) give three different ways to be wrong. A new workflow engine would duplicate working components. Try comparisons across existing boundaries first.

### 2026-12-26 15:32 UTC - Plan for local checks

1. Pass small in-memory stores to the real `store_mixture` and check the resulting Levanter data config independently. Vary order, weights, bucket identity and paths. Check whether a runtime setting and a changed implementation can share an artifact fingerprint. These are interface probes, not observations of malformed production data.
2. Replay [the EP64 ledger](https://github.com/marin-community/marin/blob/e0c69487602cfc995bfc48a8fd84862cc3f69675/autoresearch/loop-260811-2250/results.tsv) with and without the recorded corrections, guards and baseline changes. Seek counterexamples to automatic adoption by maximum throughput.
3. Use the December 7 registry snapshot to pair speedrun equal-step and fixed-time results for the same variant, control and seed. Preserve unmatched cases. Reclassify at the [0.005 threshold](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/config.py#L91-L94), examine changes of call and inspect changes of commit. Only a selected subset gets retimed.
4. Use [the published Snowball points](https://github.com/marin-community/marin-logbooks/blob/4532f00a5d9c8cba75b5037729c6c89f05a81c89/logbooks/121-sft-loss-vs-evals/page/points.csv). Within each training length, compare minimum held-out loss, a low-loss shortlist followed by evaluation, and evaluation of all. Select on one repeat and assess on the other, then swap. Compare with a uniform shortlist at equal evaluation count. The same questions recur. Results describe a historical choice set, without independent validation.

The source tables are public and some outcomes were visible during design. These replays are exploratory. No model training, deployment or cloud capacity is needed to falsify unsafe rules.

### 2026-12-26 15:42 UTC - Four initial replays and two checks on their interpretation

Ran [replay.py](https://github.com/marin-community/marin-logbooks/blob/183318138123baee320bbb2412002a64b5446177/logbooks/186-model-factory/replay.py) and [handoff.py](https://github.com/marin-community/marin-logbooks/blob/183318138123baee320bbb2412002a64b5446177/logbooks/186-model-factory/handoff.py) on the inputs above, locally under Python 3.12 on CPU. Exact commands and input revisions follow in the reproduction entry.

- The reference adapter constructed four expected mixtures. Of 14 fixtures that violate this specific two-bucket workload, it rejected three and constructed 11. A repeated key silently kept the last path. Reordering distinct buckets preserved the weights and artifact identity but changed insertion order. Check the stream itself before treating these as interchangeable.
- In the EP64 ledger, a maximum rate rule would have chosen iteration 13 despite excess drops and worse loss. A strict pass-and-keep rule selects six rows, as does the human-corrected ledger. Only five overlap. Iteration 6 was superseded and the final approval for 22b appears in a separate note.
- Of 25 matched speedrun pairs in the registry, 13 changed classification between step and time budgets. None shared a commit. Inspect the trees before treating all these changes as independent of code revision.
- In the Snowball points, the three lowest losses contained the best evaluation score in one direction of the 150-update comparison and neither direction of the 500-update comparison. In the latter, one checkpoint ranked fourth by loss and won both evaluations. Including four would rescue this case in hindsight. It supplies no estimate of how that change would perform on new candidates.

Follow up on the first and third findings. In [Levanter](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/lib/levanter/src/levanter/data/text/datasets.py#L1091-L1125), replace the two cache reads with direct, source-marked examples. Compare one block from `train_mixture` with identical seeds, frozen counts and no within-source shuffling. Try the original twice, the reversed input and the reversed input sorted by cluster and quality. For Belay, compare each pair of endpoint trees in the [weekly branches](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/config.py). Count separately changes confined to `experiments/belay/runs/*.yaml` and those that extend beyond those files. Neither test establishes that the production workers ran identical code or saw an identical stream.
