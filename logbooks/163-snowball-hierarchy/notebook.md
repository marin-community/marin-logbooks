---
title: "Snowball instruction hierarchy on H100s"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/163"
related_issues: []
research_branch: "codex/163-snowball-hierarchy"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---
# Snowball instruction hierarchy on H100s

## Question and decision criteria

Which training distribution improves Snowball's ability to resolve conflicting requests while preserving compatible ones? [The simulator pilot](https://github.com/marin-community/marin-logbooks/issues/158) motivates testing the same request with a change in who can authorize it. This experiment isolates ordinary assistant behavior first.

Compare the fraction of matched pairs where both answers satisfy the task and all applicable instructions. Report conflict, aligned, unrelated-task and noncompletion scores separately. Treat the first comparison as exploratory. A candidate for replication should gain at least five points on paired success over ordinary instruction training without losing more than two points on plain tasks. Estimate uncertainty by resampling base cases together. A single training seed cannot establish repeatability.

## Baseline

Use the [Snowball RL initializer](https://github.com/marin-community/marin/blob/deb02da31f1625165bf160892848fe69402c4fdb/experiments/post_training/snowball_rl.py) at revision `fe666478454e79fe6027a0bab0388d9abd68f51a`. Hold the initializer, hardware type, sampling, prompt budget and update count fixed across trained arms.

## Entries

### 2026-12-20 21:48 UTC - Initial design

- A evaluates the unchanged checkpoint.
- B trains on ordinary compatible requests.
- C uses the [VerIH](https://arxiv.org/abs/2511.04694) design with half the requests in conflict.
- D trains on [IH-Challenge](https://huggingface.co/datasets/openai/ih-challenge).
- E mixes C and D equally.

Inspect the model-visible conversation and exercise each grader with both correct and incorrect answers before training. The [Mochi audit](https://github.com/marin-community/marin/issues/13681) found a conflict introduced during prompt rendering and rewards for superficial formatting. Check serving and grading separately.

## Final decision

Pending the H100 comparison.
