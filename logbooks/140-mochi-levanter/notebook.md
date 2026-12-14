---
title: "Mochi learning with Levanter and fixed-work vLLM decoding"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/140"
related_issues: ["https://github.com/marin-community/marin/issues/13305"]
research_branch: "codex/140-mochi-levanter"
marin_base_revision: "7f4a552647bf4de65d9ca376f7fa9c57e2ae5363"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Mochi learning with Levanter and fixed-work vLLM decoding

## Question and decision criteria

Can [SkyRL with Levanter](https://github.com/marin-community/marin/issues/13305)
train Mochi as effectively as Megatron at a 262,144-token context limit?
How much faster can inference deliver complete groups of eight trajectories?

Use the same starting checkpoint, training recipe and evaluation panel.
Check numerical agreement, router replay, expert assignment drops, restore
behavior and weight publication. Target 145,000 nonpadding input tokens/s
on warmed full-context learner updates. For online training compare trained
loss tokens per GPU-hour alongside changes in held-out scores.

Compare tensor parallelism (TP1 and TP2) with and without DSpark speculative
decoding at a fixed 16 inference GPUs. Require 20% lower completion time
on the same token budgets before investing in TP-aware publication.
Smaller gains may justify changing a configuration. An online comparison
must still establish the effect on learning and cost.

## Baseline

The [Marin base](https://github.com/marin-community/marin/commit/7f4a552647bf4de65d9ca376f7fa9c57e2ae5363)
precedes the study changes. The runs began before this archive.
Source snapshots below identify which code each run used.
The archive omits inherited CI workflows, private inputs, deployment
locations, prompts, generated text and raw telemetry.
