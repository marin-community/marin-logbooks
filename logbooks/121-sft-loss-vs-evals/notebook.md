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

Interactive page: https://claude.ai/artifact/T2W43ujgX7ma7xEnKJGL4A. Every point has a hover tooltip and, for Snowball, a click-through to the Marin issue comment that reported it. The committed copy is `page/index.html`; rebuild it with `python3 build.py` from inside `page/`, which also writes `points.csv` and `pereval_points.csv`.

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

### 2026-12-11 18:00 UTC - Replay loss as the x-axis, and two new Mochi checkpoints

- Question or hypothesis and reason for trying it: does the loss on held-out pretraining text (replay loss), scored in the same pass as the SFT loss, relate to eval accuracy?
- Published source revision: `page/build.py`, `page/replay.json` (Snowball) and `page/replay_mochi.json` (Mochi).
- Command or material configuration: replay loss is the token-weighted loss over the 4 pretraining replay sets (`eval/replay/loss`). Snowball values come from the held-out score files (26 plotted checkpoints) and 13 values reported in marin#11783, #11858 and #12610; Mochi values come from the nine score files of the 2026-12-09 entry. The page gained a "Replay loss" section and an x-axis toggle on the per-benchmark panels.
- Result, including failure or restart:
  - Snowball replay loss sits at 0.850–0.865 for most checkpoints, against 0.856 for the base, whatever the replay share. It rises only with high learning rates on the expert weights (Adam 3× 0.90 and 10× 1.17; Muon-H 300× 1.03) and with Adam on all weights (0.88).
  - Within the narrow band, replay loss runs opposite to Micro210 (30 checkpoints, Spearman +0.50): Muon-H runs stay closest to the base and score lowest. On the mini-eval (8 checkpoints, −0.71) the sign comes from the few high-learning-rate runs.
  - Mochi SFT checkpoints sit at 0.615–0.626 against 0.620 for the base, except Muon-H at 100× on the expert weights (0.684).
- Evidence: the "Replay loss" section of `page/index.html`; `xr` column in `page/points.csv` and `page/pereval_points.csv`.
- Interpretation and limitations: replay loss is nearly constant across these runs, so it separates only the over-aggressive learning rates. The two Snowball data-mix variants have no replay loss on record.
- Decision and next action: two new Mochi checkpoints have mini-eval results (marin#13158 SFT 12-08 at step 394991; marin#12610 bank Muon-H 10× at step 1000). Held-out scoring jobs for both were launched on 16 GB200 nodes; add them when scored, and switch the Mochi from-base mini-eval scores to the regraded table in marin#12610. The vLLM calibration serve was relaunched after the first serve timed out mid-scoring.

### 2026-12-11 18:20 UTC - SFT loss vs replay loss as predictors; two Mochi checkpoints scored

- Question or hypothesis and reason for trying it: which loss ranks checkpoints by downstream score better?
- Published source revision: `page/predictors.py` (output in `page/predictors.json`).
- Command or material configuration: for each score, Spearman ρ with held-out SFT loss and with replay loss over the Snowball checkpoints that have both, plus Spearman partial correlations holding the other loss fixed. Micro210 rows use 30 checkpoints; mini-eval rows use the 8 checkpoints of the expert-weight learning-rate sweep.
- Result, including failure or restart:
  - Micro210 (30 checkpoints): SFT loss has the expected negative sign and the stronger correlation on all 14 sources (aggregate −0.76). Replay loss is positive on 13 of 14 (aggregate +0.50).
  - Mini-eval chat (8 checkpoints): both losses are negative on 14 of 16 benchmarks. SFT loss is stronger on 9 and replay loss on 7, most clearly simpleqa-verified (−0.90 vs −0.23), mrcr (−0.72 vs −0.05) and imo-proofbench (−0.79 vs −0.50). Pooled: replay −0.71, SFT −0.57.
  - Partial correlations change little: Micro210 aggregate −0.68 for SFT loss and +0.25 for replay loss.
  - The two new Mochi checkpoints scored: bank Muon-H 10× at step 1000 has SFT loss 0.3375 and replay loss 0.6216; SFT 12-08 at step 394991 has 0.3194 and 0.6271. Their mini-eval chat averages are 32.8% and 34.4%. The other from-base arms now use the regraded table in marin#12610 (Adam 33.7%, Muon-H 29.9%, Muon-H 100× 34.0%).
- Evidence: the "Which loss predicts scores better" section of `page/index.html`.
- Interpretation and limitations: SFT loss is the better predictor across recipe changes. Replay loss carries information only where it moves, which in this data is the learning-rate sweep; with 8 checkpoints, |ρ| below about 0.71 is within chance. Mochi has too few scored checkpoints for the comparison. The 12-08 Mochi job read its checkpoint across CoreWeave regions, and both jobs ran with W&B offline.
- Decision and next action: keep SFT loss as the primary screening signal and treat a replay-loss rise as a learning-rate warning. Continue the vLLM calibration.

### 2026-12-11 19:10 UTC - vLLM scorer calibrated; seven fully trained Snowball checkpoints scored

- Question or hypothesis and reason for trying it: does a served-model scorer reproduce the trainer's held-out SFT loss, so that checkpoints that exist only as HF exports can be placed on the x-axis?
- Published source revision: `scripts/dump_heldout.py`, `scripts/score_vllm.py`, `scripts/serve.sh`; results in `page/fullpol_loss.json`.
- Command or material configuration: each checkpoint served with `marin-serve iris` on 8 H100 (data-parallel 8, expert parallel, 262,144 max length, prefix caching off, compilation and CUDA graphs on), then scored with `score_vllm.py` on the 11 SFT sets (24,945 documents, 22.1M tokens, about 7 minutes). The serve needed a local change so object-store weights are staged to disk before vLLM starts; that change is not in Marin.
- Result, including failure or restart:
  - Calibration: 0.4888 against the trainer's 0.4884, and 0.6172 against 0.6165. Per-set token weights equal the trainer's on all 11 sets.
  - Losses: SFT 10.05 0.350, SFT-continue control 0.350, RL policy step 20 0.350, SFT 09.21 0.557, DARE linear merge 0.642, Snowball v0.1.1 0.708, Snowball v0.1 0.733.
  - Failures on the way: streaming weights from object storage failed on every shard (fixed by staging locally); the streaming-only `distributed` loader option then broke the staged load (removed); a borrowed tokenizer repo was pinned to the model's revision for HF models (now only S3 exports borrow it); the first scoring run died when a Cloudflare Access token expired.
- Evidence: the two "Full eval policy" groups in the per-benchmark section of `page/index.html`; `data/fullpol.json`.
- Interpretation and limitations: across training stages the loss does not track eval scores. v0.1 (0.733) averages 50.1% over the 39 shared November-policy benchmarks, against 48.4% and 49.2% for the two 0.350 checkpoints; on the October policy the DARE merge (0.642) averages 48.3% beside SFT 10.05 (0.350) at 49.4% over 25 shared benchmarks. Groups have 3 and 4 checkpoints, one run each on most benchmarks. SFT 09.21 and 10.05 trained on earlier mixes that were not checked for overlap with the held-out sets. No replay loss was scored for these seven.
- Decision and next action: held-out SFT loss is a screening signal within SFT recipe sweeps, not a cross-stage quality measure.

### 2026-12-11 21:45 UTC - Correction: only two of the seven full-policy checkpoints are SFT checkpoints

- Question or hypothesis and reason for trying it: the previous entry read all seven vLLM-scored checkpoints as evidence about SFT loss. Only SFT 09.21 and SFT 10.05 are SFT checkpoints; the DARE merge, v0.1.1, v0.1, the SFT-continue control and the RL step-20 policy went through RL, merging or release after SFT.
- Published source revision: `page/build.py` (`FULL_SFT`), `page/template.html`.
- Result, including failure or restart: the page now draws the five later models in grey as context, leaves them out of the per-benchmark correlations, and retitles both groups. The two SFT checkpoints agree in direction with the ablations: SFT 10.05 (0.350) averages 49.4% over 25 shared October-policy benchmarks against 45.9% for SFT 09.21 (0.557).
- Interpretation and limitations: two points are not a trend. The earlier statement that loss "does not track eval scores across training stages" is narrowed: later models land anywhere from 0.35 to 0.73 on the SFT held-out sets with similar eval averages, so the loss should not be used to compare models across stages; that is a scope limit, not a finding about SFT.
- Decision and next action: conclusions about SFT loss rest on the SFT ablations and the two full SFT runs only.

### 2026-12-11 22:10 UTC - Full-eval-policy checkpoints removed from the page

- Question or hypothesis and reason for trying it: five of the seven vLLM-scored checkpoints are not SFT checkpoints, and two SFT points add little.
- Result, including failure or restart: both "Full eval policy" groups, their finding and their caveat are removed from the page, and `page/fullpol.json` and `page/fullpol_loss.json` are deleted. The scorer scripts and `data/fullpol.json` stay as a record of the two entries above.
- Decision and next action: the study covers SFT ablations and SFT runs only.

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs:
- Reproduction instructions:
- Remaining uncertainty:
