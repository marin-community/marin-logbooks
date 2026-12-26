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
- In the EP64 ledger, a maximum rate rule would have chosen iteration 13 despite excess drops and worse loss. A strict pass-and-keep rule selects six rows, as does applying two later corrections to the structured ledger. Only five overlap. Iteration 6 was superseded and the final approval for 22b appears in a separate note.
- Of 25 matched speedrun pairs in the registry, 13 changed classification between step and time budgets. None shared a commit. Inspect the trees before treating all these changes as independent of code revision.
- In the Snowball points, the three lowest losses contained the best evaluation score in one direction of the 150-update comparison and neither direction of the 500-update comparison. In the latter, one checkpoint ranked fourth by loss and won both evaluations. Including four would rescue this case in hindsight. It supplies no estimate of how that change would perform on new candidates.

Follow up on the first and third findings. In [Levanter](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/lib/levanter/src/levanter/data/text/datasets.py#L1091-L1125), replace the two cache reads with direct, source-marked examples. Compare one block from `train_mixture` with identical seeds, frozen counts and no within-source shuffling. Try the original twice, the reversed input and the reversed input sorted by cluster and quality. For Belay, compare each pair of endpoint trees in the [weekly branches](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/config.py). Count separately changes confined to `experiments/belay/runs/*.yaml` and those that extend beyond those files. Neither test establishes that the production workers ran identical code or saw an identical stream.

### 2026-12-26 15:43 UTC - Which differences would change a decision?

**Decision.** Keep the existing trainers, schedulers and registries. Pilot a read-only comparison over their artifacts and attempt records. Freeze the fixtures and historical counterexamples below for regression tests. Give the next campaign a separate holdout. No automatic promotion, accelerator allocation or Marin code change follows from these replays.

#### D → P. Does the consumer see the intended data?

[The adapter](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/experiments/references/reference_training_pipeline.py#L120-L170) builds a configuration. We supplied validated metadata without reading a cache. The four positive cases were a 100/300-token fixture in two orders under two policies. All produced the expected paths and weights. The two empty inputs and one zero count under proportional weighting raised errors. Both orders of a duplicate key, an aliased path, a different split and a different tokenizer each produced a config under both policies. Uniform weights also accepted the zero count. That accounts for all 18 cases. The latter 11 violate this workload's independent checks. The adapter has no general duty to reject other tokenizers or splits.

The repeated key retained just the last bucket, with proportional weight 300 or 100 depending on order. With distinct keys, ordering changed neither the weight map nor the [artifact identity](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/lib/marin/src/marin/execution/lazy.py#L223-L235). Changing CPU from 8 to 16, replacing the run function or relabeling the split also left that identity unchanged. Changing the weight policy changed it. Runtime argument reuse is intentional. Timing comparisons need their own attempt records.

We followed the valid configurations through [train_mixture](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/lib/levanter/src/levanter/data/text/datasets.py#L1091-L1125) and [MixtureDataset](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/lib/levanter/src/levanter/data/mixture.py#L96-L112). Direct in-memory examples carried source markers. Within-source shuffling was off, mixture randomization was on. Across seeds 0, 1 and 2, comparing one block per seed and weighting policy gave the same counts each time.

| Policy | Source counts | Changed positions after reversal | After sorting reversed input | Unchanged rerun |
|---|---|---|---|---|
| Token proportional | 512 and 1,536 | 1,024 / 2,048 | 0 | 0 |
| Uniform | 1,024 and 1,024 | 2,048 / 2,048 | 0 | 0 |

[Datakit already groups and sorts](https://github.com/marin-community/marin/blob/ad4881b7d29e33b98d4f29c84d821dc53ff66346/experiments/datakit/store/datakit_store.py#L519-L564). Require this contract from a new producer and test a fixed-seed prefix at the consumer when exact order matters. If ordering is the intervention, version it explicitly. The probe measured source labels, with no production cache read or optimization step.

#### I + V. Can the ledger recover what was kept?

[EP64](https://github.com/marin-community/marin/blob/e0c69487602cfc995bfc48a8fd84862cc3f69675/autoresearch/loop-260811-2250/results.tsv) has 26 data rows, three crashes and 23 numeric rates. Exclude the initial mean-rate baseline from the median comparisons. Split the rest before the rebase (12), after it but before the store change (one), and after the store change (nine). The maximum median of 6,847,027 tokens/s occurs at iteration 13. Drops of 4.57% exceed the 2% guard. The recorded step-999 loss was 2.798 versus 2.216. Iteration 13 has no eligible peer in that middle segment.

There were seven `keep` rows. Requiring `pass` leaves 2, 3, 4, 6, 10 and 19b. Including [the correction](https://github.com/marin-community/marin/blob/e0c69487602cfc995bfc48a8fd84862cc3f69675/autoresearch/loop-260811-2250/results.tsv#L15) and [final check](https://github.com/marin-community/marin/blob/e0c69487602cfc995bfc48a8fd84862cc3f69675/autoresearch/loop-260811-2250/results.tsv#L32-L33) instead gives 2, 3, 4, 10, 19b and 22b. These are decisions on structured rows. The final stack also credits the command-buffer default set, for which 17 and 17b have no separate rows. The earlier change at iteration 6 had no effect on the active setting. The later one still had a pending field when the separate note confirmed 1.75% drops. This is a manual interpretation encoded for this exact input. The number of accepted rows alone concealed two decisions. Preserve corrections as events, with review for unresolved free text.

#### P + V. Would equal steps and equal time select the same recipes?

Belay [divides a target training time by measured seconds per step](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/__main__.py#L1619-L1636) and rounds to a step count. The [recipe target is 480 seconds](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/config.py#L339-L349). The registry alone cannot verify equal elapsed time.

[Registry snapshot](https://github.com/marin-community/marin/tree/898b3c022afee59d0b107c6c6b10c7ccd3318b95/experiments/belay/registry) with 311 entry files. From 97 equal-step and 27 fixed-time speedrun trials, exclude 10 missing or multiple values/runs and one unconfirmed seed. The 113 remaining trials formed 88 groups on experiment, variant, settings and exact seed-zero baseline text. Of these, 62 had only an equal-step result and one had only a time result. There were 25 pairs across 22 ideas. Applying one [absolute Paloma macro loss threshold](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/results.py#L44-L53) of 0.005 to rounded deltas yields the table below. Negative favors the candidate.

| Equal steps ↓ / Fixed time → | Win | Noise | Loss |
|---|---:|---:|---:|
| Win | 9 | 4 | 5 |
| Noise | 3 | 2 | 0 |
| Loss | 1 | 0 | 1 |

13 of 25 changed class. Removing the two pairs within 0.00011 of either boundary leaves 11 changes among 23 pairs. Every pair had two different recorded commits. In 12 pairs only run YAML files changed between the Git trees. Five changed class, including three of seven initial wins. For the other 13 pairs, eight changed class. Other paths changing does not establish that different code executed.

For [X0302](https://github.com/marin-community/marin/blob/898b3c022afee59d0b107c6c6b10c7ccd3318b95/experiments/belay/registry/X0302-cheap-hashed-bigrams-sparse-row-adam.yaml), the 2,097,152-row bigram variant went from −0.0213 at 3,030 steps (+17% time per step) to +0.0090 at 2,597 steps. The [second spec](https://github.com/marin-community/marin/blob/e4de30f9ccf378d64e5346a047f7c3359bc92df6/experiments/belay/runs/X0302v1.yaml) has the same model flag plus the new step count. A true time-budget check should retain measured elapsed time as well as planned steps. [Retiming is selective](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/belay/results.py#L171-L195). No estimate here applies to all ideas or isolates the causal effect of time.

#### T + R. How many SFT candidates should reach evaluation?

Use the 32 `micro` rows from [the Snowball table](https://github.com/marin-community/marin-logbooks/blob/4532f00a5d9c8cba75b5037729c6c89f05a81c89/logbooks/121-sft-loss-vs-evals/page/points.csv). A candidate is a checkpoint, so different seeds can count separately. Pick by the best visible Micro210 score inside each shortlist, read the chosen score on the other repeat and reverse direction. Mean scores below use published rounded repeat values. The loss-only rule needs no selection evaluations. Each policy is scored on the other repeat of the same questions.

| Updates | Candidates | Lowest loss | Three uniform | Three lowest losses | All | Hindsight best |
|---|---:|---:|---:|---:|---:|---:|
| 150 | 24 | 50.185 | 51.416 | 54.895 | 53.990 | 55.465 |
| 500 | 8 | 51.600 | 52.550 | 48.540 | 57.695 | 57.695 |

The uniform column averages all 2,024 and 56 triples respectively. As a separate arithmetic cross-check, sort on visible score. At rank `i` starting from one there are `C(n-i, 2)` triples where that choice wins. The weighted mean matched enumeration in all four directions. The hindsight column picks directly on the scoring repeat and sets an upper bound that a blinded rule may match.

At 150 updates the shortlist scored 53.71 versus 53.71, then 56.08 versus 54.27. At 500 it scored 49.11 versus 58.73, then 47.97 versus 56.66. [The 20% replay seed 0 run](https://github.com/marin-community/marin/issues/11858#issuecomment-7081822894) ranked fourth by held-out loss (0.4488) and first in both 500-update evaluations. The shortlist would have saved 21 or five selection evaluations, respectively. No such costs were actually saved. The two cohorts differ in composition and the repeats reuse questions. Neither a new training seed nor an unseen task family was tested.

**Next decision.** Require the reader to reconstruct the corrected EP64 set and Belay comparisons, distinguish two valid data policies and catch the planted workload errors. In a new campaign record what it would skip and evaluate those choices anyway. Use the [prospective design](https://github.com/marin-community/marin-logbooks/issues/186#issuecomment-8096736304) to quantify losses, human effort and actual costs, including failures. The historical counterexample rules out guaranteed winner retention for this shortlist. A new rule with a different cutoff needs new evidence. No Marin contribution PR yet.

### 2026-12-26 15:44 UTC - Reproduction and checks

[Initial scripts](https://github.com/marin-community/marin-logbooks/tree/183318138123baee320bbb2412002a64b5446177/logbooks/186-model-factory) and [follow-ups](https://github.com/marin-community/marin-logbooks/tree/2a80c06a4d9fb19387f1e3d74bce36b796a1a493/logbooks/186-model-factory) ran at those source revisions. The first two scripts were unchanged at the later commit. Each of the four programs ran twice in fresh processes and each pair of JSON outputs matched byte for byte. Only the summary and replay code belong in the archive.

From a checkout of this research branch at `2a80c06a4d9fb19387f1e3d74bce36b796a1a493`, use an existing Marin Python environment. The runs used Ubuntu 24.04.4 x86_64, Python 3.12.3, JAX and jaxlib 0.11.1, NumPy 2.3.5, SciPy 1.17.0, PyYAML 6.0.3 and Pydantic 2.14.0. The checkout supplied Marin, Haliax and Levanter. No remote workers were launched. Set `V` to the absolute virtual environment directory. The input and output paths below are disposable.

```bash
set -eu
T=logbooks/186-model-factory
D=$(mktemp -d)
mkdir "$D/inputs"
git fetch --no-tags https://github.com/marin-community/marin.git \
  'refs/heads/marin_belay_v1_w2026-*:refs/remotes/marin/marin_belay_v1_w2026-*' \
  'refs/heads/marin_belay_v1_archive/*:refs/remotes/marin/marin_belay_v1_archive/*' \
  'refs/heads/marin_belay_v1_registry:refs/remotes/marin/marin_belay_v1_registry'
registry=898b3c022afee59d0b107c6c6b10c7ccd3318b95
test "$(git rev-parse "$registry:experiments/belay/registry")" = 3d5cccd4d1312266b364c78e9fae82afcffcd420
git archive "$registry" experiments/belay/registry | tar -x -C "$D/inputs" --strip-components=2
curl -fsSL https://raw.githubusercontent.com/marin-community/marin/e0c69487602cfc995bfc48a8fd84862cc3f69675/autoresearch/loop-260811-2250/results.tsv -o "$D/inputs/ledger.tsv"
curl -fsSL https://raw.githubusercontent.com/marin-community/marin-logbooks/4532f00a5d9c8cba75b5037729c6c89f05a81c89/logbooks/121-sft-loss-vs-evals/page/points.csv -o "$D/inputs/points.csv"
export PYTHONPATH="$PWD:$(printf '%s:' "$PWD"/lib/*/src)"
export JAX_PLATFORMS=cpu WANDB_MODE=offline MARIN_PREFIX="$D/local"
for program in replay trees handoff stream
do
  set --
  case "$program" in
    replay|trees) set -- "$D/inputs" ;;
  esac
  for n in 1 2
  do
    uv run --no-project --python "$V/bin/python" python "$T/$program.py" "$@" > "$D/$program$n.json"
  done
  cmp "$D/${program}1.json" "$D/${program}2.json"
  sha256sum "$D/${program}1.json"
done
```

`replay.py` checks the ledger and points file digests before parsing. `trees.py` needs the Git objects referenced by the archived trial commits. Missing or ambiguous objects should stop the audit. A change in the Git tree does not identify a change in the active code path.

| Output | SHA-256 |
|---|---|
| replay | `03fdfdc0fb3dae9b7a9c9ac88c7099cca637589861ec271b6e7fcba29a182f91` |
| trees | `21f40209dc4d922c0e4b8b226331e7d08dd3a0bdccef516f3c82b067e21d6b5c` |
| handoff | `02b36ad85263edb7e2011cfcc5315950ffa923394b93de43f0464bf2da621916` |
| stream | `dc702a909421547efb0c035aa9388d88108838ccf1f5be3ce1d7c9d5d14045a1` |
