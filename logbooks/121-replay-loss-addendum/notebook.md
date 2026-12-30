---
title: "Addendum to #121: replay loss in the Snowball learning-rate sweep"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/121"
related_issues:
  - "https://github.com/marin-community/marin/issues/12610"
research_branch: "research/121-replay-loss-addendum"
marin_base_revision: "00b419674e0bab891873c2ade2307381966bd830"
status: complete
---

# Addendum to #121: replay loss in the Snowball learning-rate sweep

## Question

#121 found that held-out SFT loss tracks Micro210 and that replay loss does not rank checkpoints. The expert learning-rate sweep in marin#12610 found that the best mini-eval score sits at the lowest replay loss. Do the two results conflict?

## Data and method

- `points.csv` is an unmodified copy of `page/points.csv` from `codex/121-sft-loss-vs-evals` at `4532f00a5d9c8cba75b5037729c6c89f05a81c89`. No run was added or rescored.
- `plot.py` draws both charts and prints the table below. Run it with `uv run --no-project --with matplotlib --with scipy python plot.py`.
- Permutation p-values are two-sided. They are exact for n ≤ 8 and use 200,000 random permutations otherwise. They do not correct for the number of groups tested, and the groups were chosen after seeing the data.

## Results

![Micro210 against SFT loss and replay loss](micro210-two-clusters.png)

![Learning-rate sweep, mini-eval against SFT loss and replay loss](snowball-lr-sweep.png)

| Group | Loss | n | Pearson r | R² | Spearman ρ | permutation p |
|---|---|---:|---:|---:|---:|---:|
| Micro210, all | SFT | 32 | -0.87 | 0.77 | -0.76 | 0.0000 |
| Micro210, all | replay | 30 | +0.37 | 0.14 | +0.50 | 0.0053 |
| Micro210, SFT loss < 0.60 | SFT | 24 | -0.47 | 0.22 | -0.45 | 0.0296 |
| Micro210, SFT loss < 0.60 | replay | 22 | +0.40 | 0.16 | +0.57 | 0.0067 |
| Micro210, Adam or RMSProp | SFT | 12 | -0.07 | 0.01 | +0.04 | 0.9033 |
| Micro210, Adam or RMSProp | replay | 10 | -0.50 | 0.25 | -0.76 | 0.0153 |
| Micro210, Adam or RMSProp with replay loss | SFT | 10 | -0.10 | 0.01 | +0.03 | 0.9466 |
| Micro210, Adam or RMSProp with replay loss | replay | 10 | -0.50 | 0.25 | -0.76 | 0.0153 |
| Micro210, 'Adam banks' runs only | SFT | 9 | -0.03 | 0.00 | +0.30 | 0.4372 |
| Micro210, 'Adam banks' runs only | replay | 7 | -0.49 | 0.24 | -0.57 | 0.2000 |
| Micro210, Muon-H | SFT | 13 | -0.84 | 0.70 | -0.85 | 0.0004 |
| Micro210, Muon-H | replay | 13 | +0.39 | 0.15 | -0.27 | 0.3657 |
| Micro210, earlier recipe | SFT | 7 | -0.12 | 0.01 | -0.18 | 0.7131 |
| Micro210, earlier recipe | replay | 7 | +0.49 | 0.24 | +0.68 | 0.1095 |
| LR sweep, all | SFT | 8 | -0.58 | 0.34 | -0.57 | 0.1511 |
| LR sweep, all | replay | 8 | -0.70 | 0.49 | -0.71 | 0.0576 |
| LR sweep, without Muon-H 1x | SFT | 7 | -0.48 | 0.23 | -0.39 | 0.3956 |
| LR sweep, without Muon-H 1x | replay | 7 | -0.91 | 0.83 | -0.93 | 0.0067 |
| LR sweep, Adam | SFT | 4 | -0.59 | 0.34 | -0.40 | 0.7500 |
| LR sweep, Adam | replay | 4 | -0.92 | 0.85 | -1.00 | 0.0833 |
| LR sweep, Muon-H | SFT | 4 | -0.60 | 0.36 | -0.80 | 0.3333 |
| LR sweep, Muon-H | replay | 4 | -0.47 | 0.22 | -0.40 | 0.7500 |
| Mochi mini-eval chat | SFT | 7 | -0.90 | 0.82 | -0.75 | 0.0663 |
| Mochi mini-eval chat | replay | 7 | -0.08 | 0.01 | +0.11 | 0.8397 |

## Interpretation

- The two results do not conflict. SFT loss shows whether a run learned the SFT data. Replay loss shows whether a high learning rate damaged what the base model knew.
- On Micro210, eight undertrained one-hour Muon-H runs drive most of the SFT-loss correlation. Among the Adam or RMSProp runs, SFT loss has no trend.
- On Micro210, replay loss has the expected sign only among the Adam or RMSProp runs. It is not significant in the Muon-H or earlier-recipe groups, and the earlier-recipe group points the other way. The Adam result weakens to ρ = −0.57 (n = 7, p = 0.20) without the RMSProp-style and all-weights Adam runs.
- In the learning-rate sweep, the lowest replay loss picks the best mini-eval score for both optimizers. The lowest SFT loss picks a score about 4 points lower.
- Replay loss alone is not enough. Muon-H 1× has a low replay loss and the second-worst score, because it barely learned the SFT data.

## Limitations

- The sweep has eight checkpoints with one training run and one mini-eval run each. Over all eight, neither loss is significant.
- The Adam replay-loss range on Micro210 is only 0.858–0.880, and two Micro210 runs of one checkpoint differ by up to 7 points.
- Mochi does not repeat the pattern (n = 7). Six checkpoints have replay loss of 0.615–0.627 against 0.620 for the base. The seventh, Muon-H at 100×, rises to 0.684 without a lower score.

## Which loss predicts downstream evals better?

`compare.py` scores both losses on the same checkpoints. "Pairs right" is the share of checkpoint pairs in which the lower loss has the higher score; 50% is chance.

| Group | n | SFT ρ | Replay ρ | SFT pairs right | Replay pairs right |
|---|---:|---:|---:|---:|---:|
| Snowball recipes, Micro210 | 30 | -0.76 | +0.50 | 80% | 36% |
| Snowball recipes with SFT loss < 0.60, Micro210 | 22 | -0.41 | +0.57 | 67% | 31% |
| Snowball Adam or RMSProp recipes, Micro210 | 10 | +0.03 | -0.76 | 53% | 78% |
| Snowball learning-rate sweep, mini-eval | 8 | -0.57 | -0.71 | 68% | 79% |
| Learning-rate sweep without Muon-H 1x | 7 | -0.39 | -0.93 | 62% | 90% |
| Mochi, mini-eval chat | 7 | -0.75 | +0.11 | 81% | 43% |

SFT loss is the better single predictor. It wins across Snowball recipes and on Mochi. Replay loss wins only when the learning rate is the thing that varies, and among the Adam or RMSProp recipes. The sweep has eight checkpoints, too few to show that the difference between the two losses there is real.

Below 0.60 SFT loss, SFT loss still beats replay loss across recipes, but it is a weak predictor.
