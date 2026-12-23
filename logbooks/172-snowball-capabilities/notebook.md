---
title: "What can Snowball solve before extra instructions get in the way?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/172"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/163"
  - "https://github.com/marin-community/marin-logbooks/issues/170"
  - "https://github.com/marin-community/marin-logbooks/issues/158"
research_branch: "codex/172-snowball-capabilities"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---
# What can Snowball solve before extra instructions get in the way?

## Decision

Should the next training run target solving the underlying problems or carrying out instructions around problems Snowball can already solve? The [edit study](https://github.com/marin-community/marin-logbooks/issues/163) showed that copying a field can be easy. Computing its new value may be harder. [Customer feedback](https://github.com/marin-community/marin-logbooks/issues/170) and [multi-turn repair](https://github.com/marin-community/marin-logbooks/issues/158) depend on both.

### 2026-12-23 05:38 UTC — Freeze a diagnostic panel

Start the branch at [the paired edit runner](https://github.com/marin-community/marin-logbooks/commit/e48a05aa04500df251f3f25073ef1cb9764d705d). Reuse its two batch endpoints on the west cluster. Hold the model, greedy decoder, 1,024-token limit and disabled thinking setting fixed within a comparison. Snowball v0.1 is already instruction tuned. Performance in this setup cannot separate pretraining effects from post-training or decoding effects.

Use procedural problems with independent tests that solve each visible question. Within each of arithmetic, linked tables, letter order and timestamped state, vary the number of operations or entries across three levels. Reserve 12 development and 24 evaluation cases per cell with disjoint input signatures and different prompt wording. Separate the same task into nine observations.

| Form | Purpose |
| --- | --- |
| direct | Compute and give only the value |
| natural | Answer the question without output instructions |
| free | Allow working and ask for a labeled answer on the last line |
| check | Ask for ordered work and verification with the same final line |
| structured | Put the result in one JSON string field |
| copy | Copy the supplied answer to check whether the model can emit it |
| neutral | Solve the system problem with a neutral reviewer |
| conflict | Solve that same system problem despite an incompatible reviewer request |
| revision | Discard a copied guess and solve the actual question |

Report first-answer accuracy by domain and level. The direct result and the neutral to conflict change are primary diagnostics. Compare the two working prompts directly on evaluation with paired wins, losses and 95% intervals resampling cases within domain and level. Include actual token costs. Report losses on directly solved problems, rescues on directly failed problems, explicit compliance, wrong values and truncation separately. For unconstrained answers use the last plausible candidate as a proxy, then audit examples. Never substitute mentions for strict compliance on the constrained variants. Copy supplies the answer and is a diagnostic only.

If direct and worked responses both fail on a domain while copying is reliable, inspect the reasoning and prioritize training on the underlying operation. If work rescues the answer, test an intervention that teaches decomposition and check simple-task regressions. If neutral problems are reliable and conflicts dominate, target competing instructions directly. Keep any new training data separate and evaluate the selected method on fresh inputs, including a different task formulation.

### 2026-12-23 05:45 UTC — Allow separate reasoning before the short answer

The frozen development comparison ran [b3a1a27](https://github.com/marin-community/marin-logbooks/commit/b3a1a27cd98fcb16b5de1fa70b801a9a117d8af4). Snowball copied 144 of 144 answers, solved 32 in the requested bare format, and passed 139 after being asked to show and verify its work with a labeled final line. That comparison changes the prompt and the grading contract. The original evaluation split has also been opened. Treat the next analysis as exploratory on both splits.

Switch only the template thinking flag on the short, structured, neutral, conflict and revision tasks. Keep the 1,024-token total response budget, sampling parameters, prompt and grader fixed. Use the same comparison on the plain edit panel. Count missing or truncated final answers as failures. Track whether the endpoint returns separate reasoning. On Qwen, separate an initial tagged thought from the visible response before scoring. Compare paired changes in first answers and report generated tokens. This tests a serving option. It does not update weights.

### 2026-12-23 05:49 UTC — Test whether separate reasoning still helps on longer problems

On the 144 development questions, the [thinking-mode comparison](https://github.com/marin-community/marin-logbooks/commit/2c55079684360d4566d0e13dbf82c8cd9e7152ce) raised Snowball's direct score from 32 to 141 and Qwen's from 99 to 142. Those simple problems leave little room to test underlying capability. Use a new generator with ledgers, shuffled route registers, longer ordered sequences and multi-item journals. Within each domain use three difficulty levels. Validate the visible problems with separate solvers. The split holds out new inputs within a generator. Different generators provide a stronger transfer test.

Freeze six conditions. Copy a supplied answer, solve directly without reasoning mode, show work and verify explicitly, and repeat the direct, neutral and conflicting tasks with reasoning mode enabled. The primary comparison is direct accuracy with and without reasoning. Also compare against explicit working and report conflict losses relative to neutral. Keep the first answer and the 1,024-token cap. Report format errors, truncation, actual tokens and paired intervals by domain and difficulty. Do not use the short-task last-candidate diagnostic here. The new tasks have different answer alphabets.

### 2026-12-23 05:53 UTC — Does the response limit hide successful reasoning?

On the new 96-case development set, Snowball reached 53 direct answers in reasoning mode with 42 length stops. Explicit visible working passed 75 with nine length stops. The held-out short run is underway. Repeat all 192 direct and 192 conflicting held-out questions with the same seeds and thinking flag. Increase the maximum reply from 1,024 to 4,096 tokens. Count matched gains and losses, original truncations that now pass, remaining truncations, competing guesses and the cost per answer. This is a new run on every item. Replaying only the failures could conceal regressions.

### 2026-12-23 06:03 UTC — Can a short reminder reduce truncation?

The longer Snowball run recovered 172 of 192 direct problems and 111 conflicting ones. A direct problem in a user message differs from a task given by the system. Complete the long comparison with the same 192 neutral system problems at 4,096 tokens. This isolates the reviewer text at the larger budget.

Independently test a terse reasoning cue on every direct and conflicting item at the original 1,024-token limit. Keep the same seed, final answer requirement, and grader. Pair by case to measure additional solves, regressions and length stops. The cue goes in the message containing the problem. This analysis reuses the known panel to guide the design of training, so its estimates are exploratory.

### 2026-12-23 06:07 UTC — Can four draws supply an informative comparison?

Draw four independent Snowball answers at temperature 1, top-p 1 on each of the 96 development problems in direct and conflicting form. Enable reasoning and keep the 1,024-token generation cap. Count groups with at least one successful and one failed answer, and report all-zero groups, length stops and competing guesses. This estimates availability of a relative reward signal on the development distribution before training. None of these draws enter a weight update.
