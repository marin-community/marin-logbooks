---
title: "Refill and staleness for Big Mochi"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/142"
related_issues: ["https://github.com/marin-community/marin/issues/13395"]
research_branch: "codex/142-mochi-refill"
marin_base_revision: "9fc09122c41f3e8890b39814a0544caf08adb225"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Refill and staleness for Big Mochi

## Question and decision criteria

How much learner wait remains when a complete group can fill the next open slot in its family? Does starting prompts sooner improve trained loss tokens/s? Does top-8 score centering let us train on older tokens?

The [plan](https://github.com/marin-community/marin/issues/13395#issuecomment-7701605630) compares three refill rules under the same active response and outstanding work limits. Every training group contains eight responses to one prompt. Every update has exact family counts. Count age from the generating policy version to the version entering the optimizer step. Publish each update.

Prefer the simplest policy and smallest age limit within 5% of peak useful throughput if learning holds. From the age comparison onward, pair 100 Eval Lite tasks at baseline, midpoint and end. Compare changes at matched training token counts and per allocated GPU-hour. Quantify uncertainty. Keep a close learning comparison open.

## Baseline

In [the full-batch run](https://github.com/marin-community/marin-logbooks/blob/377917dd982e8a18a5ba207ea5b5458802497ccf/logbooks/140-mochi-levanter/notebook.md#L154-L166), 64 learner and 128 inference GB200s trained 32 groups per update. Updates 2–20 spent 1,685 of 2,140 seconds outside evaluation waiting for rollouts. [Evaluation also drained training work](https://github.com/marin-community/marin-logbooks/issues/140#issuecomment-7700351203). Report both time windows.

## Entries

### 2026-12-14 14:27 UTC — Freeze the starting points

| Input | Marin revision |
| --- | --- |
| [Levanter integration](https://github.com/marin-community/marin/pull/13398) | e3146bc029d9c309dce459246c0f36f8aed8791e |
| [Rolling quotas](https://github.com/marin-community/marin/pull/13241) | 14acd981aacbcfd8a11611b596d85425bdc01b4d |
| [Full Big Mochi](https://github.com/marin-community/marin/pull/13199) | 2acd8b174cdaa2103ecf69d8463d453f8e923db5 |
| [Score centering](https://github.com/marin-community/marin/pull/13402) | fd43d9bfb94fafdbf722c55bd04de140663710cb |

The objective and its tests match between the integration and score centering branches. Use the integrated copy. Keep compiled vLLM, plain decoding, routed expert replay and SFT step 400407. Start on the six single-turn families. Add CalibForge before judging feasibility at 128 groups with 36 inference engines.

Replay historical response times on CPU. In parallel, check packing, memory and warm update time on a single learner rack with saved 128 × 8 inputs. These checks cannot establish learning or live scheduler performance.
