---
title: "Held-out SFT loss vs downstream eval accuracy (Snowball and Mochi)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/121"
related_issues:
  - "https://github.com/marin-community/marin/issues/11783"
  - "https://github.com/marin-community/marin/issues/11858"
  - "https://github.com/marin-community/marin/issues/12610"
  - "https://github.com/marin-community/marin/issues/12677"
  - "https://github.com/marin-community/marin/issues/12772"
research_branch: "codex/121-sft-loss-vs-evals"
marin_base_revision: "50bf2523642d5dba135e399d79f5844752bed7b3"
archive_template_revision: "a8f6a82c2984e9359220d611fb86e98c2d4a3348"
status: active
---

# Held-out SFT loss vs downstream eval accuracy (Snowball and Mochi)

For a rendered walkthrough with figures and correlation tables, open [`analysis.ipynb`](analysis.ipynb). Static figures are also below and in `figures/`. The same charts, with hover tooltips and source links, are in the interactive page `page/index.html`; download or check out the branch and open it in a browser. To rebuild, run `python3 build.py` (page, `points.csv`, `pereval_points.csv`) and then `python3 figures.py` (PNGs) from inside `page/`; `page/make_notebook.py` regenerates `analysis.ipynb`.

## Figures

Aggregate scores. Snowball and Mochi losses come from different scorers, so compare within a panel only.

![Held-out SFT loss vs Micro210 and mini-eval](figures/aggregate.png)

Snowball Micro210 by source, sorted by Spearman ρ. Most of the trend comes from the high-loss Muon-H runs; below 0.60 loss, only TriviaQA, MMLU-Pro, AIME24 and OlympiadBench keep a clear slope.

![Snowball Micro210 by source](figures/snowball_micro210_by_source.png)

Snowball mini-eval chat benchmarks (10 checkpoints; |ρ| below about 0.63 is within chance).

![Snowball mini-eval chat benchmarks](figures/snowball_mini_chat.png)

<details>
<summary>More per-benchmark figures</summary>

![Snowball mini-eval agent benchmarks](figures/snowball_mini_agent.png)

![Mochi mini-eval chat benchmarks](figures/mochi_mini_chat.png)

![Mochi Micro210 by source](figures/mochi_micro210_by_source.png)

</details>

## Question and decision criteria

- Goal and why it matters: SFT recipe sweeps report a held-out SFT validation loss within minutes of training, while downstream evals take hours. If the loss predicts eval accuracy, recipe screening can lean on it.
- Baseline and alternatives: rank checkpoints by downstream eval scores only (Micro210, the 2026-11-30 mini-eval, or a full eval policy). Eval-lite is excluded.
- Evidence needed to choose: across checkpoints that have both numbers, how strongly loss and accuracy correlate in aggregate and per benchmark, and whether the correlation survives within the well-trained range.
- Constraints and unresolved questions: Snowball and Mochi losses come from different scorers (Mochi uses dropless MoE routing on GB200), so they are compared within model only. Most checkpoints were evaluated once or twice, and small benchmarks move in steps of 5–10 points.

## Baseline

- Date: 2026-12-09
- Published source revision: this branch.
- Configuration, command, and external inputs: the held-out set is 15 fixed validation sets from the Snowball SFT data config: 11 SFT carve-outs (8 packed sequences each) and 4 pretraining replay sets (9 each), at 262,144-token packing. That is about 22.6M SFT tokens, with loss on nearly every token. The plotted x value is the trainer's `eval/sft/loss`, the token-weighted loss over the 11 SFT sets.
- Result and evidence: see the entries.
- Limitations: the trainer-side Snowball scorer was never pushed to Marin. Snowball losses come from the ablation issues and their score files.

## Entries

### 2026-12-09 22:00 UTC - Collect checkpoints that have both a held-out loss and an eval score

- Question or hypothesis and reason for trying it: which existing SFT checkpoints already have both numbers?
- Published source revision: not applicable (collection from issues, W&B and the eval archive).
- Command or material configuration: read the held-out score files and the Micro210 and mini-eval tables in marin#11783, #11858, #12610, #12677 and #12772, and matched them by checkpoint.
- External inputs and artifact references: the issue comment behind each point is linked from its tooltip on the page.
- Result, including failure or restart: 32 Snowball one-hour (150 updates) and eight-hour (500 updates) ablations with two Micro210 runs each; 10 Snowball one-hour runs with mini-eval; 3 long-loop SFT stages with in-training validation loss on their own mixes. No Mochi checkpoint had a held-out loss.
- Evidence: `page/build.py` (data rows) and the generated `page/points.csv`.
- Interpretation and limitations: Micro210 vs loss across the 32 ablations has Pearson −0.87 and Spearman −0.76; below 0.60 loss (24 checkpoints), Pearson is −0.47. Mini-eval vs loss over 10 checkpoints has Pearson −0.64 and Spearman −0.47. The three long-loop stages use different validation mixes and are not comparable with each other.
- Decision and next action: score the Mochi checkpoints that already have evals.

### 2026-12-09 23:30 UTC - Score Mochi checkpoints on the held-out set

- Question or hypothesis and reason for trying it: nine Mochi checkpoints have Micro210 or mini-eval results but, except one, no held-out loss.
- Published source revision: Marin draft PR marin#11893 at `4540eedb1c` (`--eval-only-output` in `experiments/grug/moe_hero_ep/launch_hero_sft.py`), run without rebasing because the rebase onto main conflicted in three files.
- Command or material configuration: forward-only scoring on 16 GB200 nodes, dropless `sonic_cute` MoE, eval batch 16. The data config was rebuilt from a Snowball run's W&B config, with draccus `type` tags restored on top-level components.
- Result, including failure or restart: eight jobs succeeded. The first attempt failed decoding the config and was rerun after the tag fix. Each score covers 15 sets and 124 sequences, the same per-set counts as an earlier score file for the full SFT run.

| Mochi checkpoint | Held-out SFT loss |
|---|---:|
| Pretrained base | 0.595 |
| Full SFT run, step 400407 | 0.301 |
| SFT on the V5 mix, step 2100 | 0.845 |
| From-base Adam banks, 20% / 10% / 5% replay, step 1000 | 0.342 / 0.334 / 0.336 |
| From-base Muon-H banks, 20% replay, step 1000 | 0.373 |
| From-base Muon-H, 100× bank LR, step 1000 | 0.351 |
| From-base Adam banks + long-context rows, step 1000 | 0.346 |

- Interpretation and limitations: the V5 checkpoint's loss is dominated by identity-data (4.08, against 1.73 for the base), which suggests a format mismatch with the carve-outs. Three Mochi checkpoints may have trained on data that overlaps the carve-outs. Step 400407 could not be re-scored as a positive control because its native checkpoint had expired.
- Decision and next action: plot Mochi separately from Snowball.

### 2026-12-10 22:00 UTC - Per-benchmark panels

- Question or hypothesis and reason for trying it: does the aggregate relation hold benchmark by benchmark?
- Published source revision: `scripts/pereval.py` (mini-eval) and `scripts/micro210_persource.py` (Micro210).
- Command or material configuration: mini-eval item scores come from each run's finestore `samples` table (the item score is its grading metric, averaged over runs). Micro210 per-source scores come from each run's `aggregated_results.jsonl`. The equal-weight mean of `avg_score` over the 14 clean sources reproduces every plotted Micro210 total to 0.01, which is how each point's two runs were identified.
- Result, including failure or restart:
  - Snowball Micro210 sources, all 32 checkpoints: 10 of 14 sources have Spearman ρ ≤ −0.5, led by TriviaQA (−0.83), MMLU-Pro (−0.76) and OlympiadBench (−0.75).
  - Below 0.60 loss (24 checkpoints): only TriviaQA (−0.66), MMLU-Pro (−0.57), AIME24 (−0.46) and OlympiadBench (−0.44) keep a trend. MATH-500, IFBench, MBPP+, HumanEval+ and TruthfulQA go flat.
  - Snowball mini-eval chat benchmarks, 10 checkpoints: 11 of 17 have ρ ≤ −0.5. genomeqa runs the other way because the lowest-loss checkpoint hit the reply-length cap on most items. Agent benchmarks are too small (6–40 items) to read.
- Evidence: `page/micro210_persource.json`, `page/pereval.json` and the per-benchmark section of `page/index.html`.
- Interpretation and limitations: the aggregate correlation is largely driven by the high-loss Muon-H runs. With 10 checkpoints, |ρ| below about 0.63 is within chance. The four Mochi from-base checkpoints span only 0.03 in loss.
- Decision and next action: add fully trained checkpoints, which have full-eval-policy results but no held-out loss.

### 2026-12-11 00:30 UTC - Full-eval-policy checkpoints and a vLLM loss scorer

- Question or hypothesis and reason for trying it: seven fully trained Snowball checkpoints have full-eval-policy results. SFT 09.21, SFT 10.05, a DARE linear merge and v0.1.1 ran `eval-policy-2026-10-23-verified` (25–26 benchmarks). v0.1, an SFT-continue control and an RL step-20 policy ran `marin-2026-11-30` (39–47 benchmarks). None has a held-out loss, and most exist only as HF exports, which the trainer scorer cannot read.
- Published source revision: `scripts/dump_heldout.py`, `scripts/score_vllm.py`, `scripts/serve.sh`, `scripts/fullpol.py`, `scripts/index.py`.
- Command or material configuration: `dump_heldout.py` materializes the 15 validation sets with Marin's `LmDataConfig.tagged_eval_sets` at 262,144 positions (tokens, loss weights, segment ids). `score_vllm.py` sends each document as a token-id prompt with `prompt_logprobs=0` to a served model and weights each position's NLL by the trainer's loss weight. The plan is to calibrate first on three one-hour checkpoints with trainer-scored losses (0.4884, 0.4982 and 0.6165), then score the seven targets.
- Result, including failure or restart: per-benchmark scores for the seven targets are in `data/fullpol.json`. The first two rounds of calibration serves failed while streaming weights from object storage ("File access error" on all 39 shards); the third round stages the weights to local disk first.
- Interpretation and limitations: vLLM serves in bf16 and may not reproduce the trainer's loss exactly. The calibration decides whether the two are comparable.
- Decision and next action: finish calibration, then score the seven targets and add their panels.

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions:
- Remaining uncertainty:
