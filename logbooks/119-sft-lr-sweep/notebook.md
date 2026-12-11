---
title: "SFT learning rate for Muon-trained MoE models"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/119"
related_issues:
  - "https://github.com/marin-community/marin/issues/11858"
  - "https://github.com/marin-community/marin/pull/13055"
research_branch: "codex/119-sft-lr-sweep"
marin_base_revision: "67b67ab19e7fb3625318a518804fb0eb7b7608e9"
archive_template_revision: "a8f6a82c2984e9359220d611fb86e98c2d4a3348"
status: active
---

# SFT learning rate for Muon-trained MoE models

## Question and decision criteria

- Goal and why it matters: find the SFT learning rate with the lowest held-out SFT loss on two small-model ladders, and how it scales with width, to forecast the setting for the Mochi hero (from Mix25) and Snowball (from Snowflake).
- Baseline and alternatives: the Mochi rule (Muon LR at 1% of the rung's peak pretraining Muon LR, Adam equal to Muon) on Mix25; the original Snowflake SFT recipe on Snowflake.
- Evidence needed to choose: a bracketed loss minimum at every rung, with replay loss reported as a retention check.
- Constraints and unresolved questions: one seed per point; Snowflake d1024 on the fixed recipe is still training.

## Baseline

- Date: 2026-12-08 to 2026-12-10.
- Published source revision: Snowflake launcher and scorer at `75ec3d7a8cafce87738bd5446b976bbed2f229b5` (this branch). Mix25 launcher and scorer at `47270f7c666aa1781ebf0f85cb08e4fa74e0335a` on Marin branch `dml/mix25-sft-lr-sweep`.
- Configuration, command, and external inputs: `experiments/grug_sft/snowflake_pivot.py --recipe mochi-aligned --muon-peak-fraction F --adam-muon-ratio R` (Snowflake); `experiments/grug/moe_hero_ep/launch_h100_ladder_sft.py --lr-multiplier M --adam-muon-ratio R` (Mix25). Both train on the 10.05 SFT stores (2026.09.29).
- Environment and hardware when relevant: 8×H100 nodes on CoreWeave `cw-us-east-02a` and `cw-rno2a`.
- Result and evidence: see the entry below.
- Limitations: held-out SFT loss only; no downstream evals.

## Entries

### 2026-12-11 00:30 UTC - First results on both ladders

- Question or hypothesis and reason for trying it: the recipes' SFT learning rates were never swept on these ladders.
- Published source revision: as in the baseline.
- Command or material configuration: Muon LR at 1.25–40% of peak crossed with Adam/Muon ratios 1/16, 1/4.33, 1/2 and 1 on d512 and d768 of both ladders; Mix25 flat sweeps from 0.25× to 64× the Mochi rule on d512–d1536.
- External inputs and artifact references: held-out sets `s3://marin-us-east-02a/marin/experiments/snowflake-lr-sweep/loss-eval/docs_v4.jsonl` and `s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_v1.jsonl`; per-document scores under the sibling `loss-eval-levanter/` directories.
- Environment and hardware when relevant: as in the baseline.
- Result, including failure or restart: the Mix25 loss minimum sits at 13–26× the Mochi rule at every rung. On Snowflake, Adam at 1/16 of the Muon LR beats equal LRs by 0.021 nats at d512 and 0.068 at d768. The fixed Snowflake recipe's gradient clip runs out of memory at d1024 on one node, so that rung is training without the clip.
- Evidence: [report.md](report.md) and the figures in [figures/](figures/).
