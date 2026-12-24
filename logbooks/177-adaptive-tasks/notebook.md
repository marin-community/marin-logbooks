---
title: "Can a policy learn more by generating tasks from its own mistakes?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/177"
related_issues: ["https://github.com/marin-community/marin/issues/8765", "https://github.com/marin-community/marin/issues/9638"]
research_branch: "codex/177-adaptive-tasks"
marin_base_revision: "317abff4e805f5105bffc302760d982fb511d198"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Can a policy learn more by generating tasks from its own mistakes?

## Question and decision criteria

At equal total cost, does making the next tasks depend on the learner beat selecting existing tasks or generating new ones without feedback? Only an improvement on independent, unaided problems counts toward the decision to scale. Check retention and response limits. A different fraction of mixed rewards in training is a diagnostic.

## Baseline

Compare the same initial policy on a fixed mix, adaptive selection and generation with and without feedback. Keep source families and verification comparable. Set aside evaluation by root and template before generating anything. The initial work uses public records and CPU experiments only. The archived Marin tree is pinned above. Its inherited CI workflows were removed for archival purposes.

## Entries

### 2026-12-24 14:05 UTC · Which feedback should we test?

The [research and implementation survey](survey.md) compares the five starting papers with earlier curricula, self-play, task generators and trajectory repair. Read papers and repository sources, including the trace-masked ablation in ArtRL and the exact comparison rows in MagicBeanStalk. This is a targeted review of public work through December 24. No training result follows from reading the papers.

A successful generated exercise, a better training reward and improved skill on an unrelated problem are three different outcomes. Compare a generator blind to performance with one conditioned on outcomes, then test what additional value the actual trace supplies. The next step is to check which parts Marin has already run.

### 2026-12-24 14:10 UTC · What does the previous Marin run justify?

Read [the paired SkyRL experiment](https://github.com/marin-community/marin/pull/10623), [the ranking results](https://github.com/marin-community/marin/pull/12313#issuecomment-7204265224) and current rollout, Taskforge, selection and trainer code. Snowball’s +27.1 points on generated probes versus −5.1 on Smartie motivates the independent test. Preserve quotas and the evaluator by materializing a locked selection between runs. [Implementation notes](design.md) distinguish the historical PR from current code.

### 2026-12-24 14:11 UTC · Which comparisons should precede any new run?

The [staged plan](design.md#3--experiments-in-spending-order) starts with split integrity, the actual rewrite interface, a public outcome replay and a controlled CPU learning experiment. The first three can veto a naive integration. The last probes whether feedback can improve learning in an environment with known skill structure. Keep learner-scale validation as an open decision.

### 2026-12-24 14:14 UTC · Freeze the CPU protocol

[Commands and parameters](protocol.md) and source for the [three diagnostics](checks.py) and [policy experiment](composition.py) precede execution. The eight arms include a complete bank of short exercises, balanced practice and shuffled position feedback. This makes it possible to check whether the value comes from knowing the error location or simply doing shorter exercises. The toy allocation is 20% of decisions. The proposed Marin pilot starts at 10%.

### 2026-12-24 14:16 UTC · Four CPU checks change the next comparison

Ran the [published commands](https://github.com/marin-community/marin-logbooks/blob/d28368e067ac6439608b1be48fd19f361de062ba/logbooks/177-adaptive-tasks/protocol.md) from `d28368e067ac6439608b1be48fd19f361de062ba` on Linux x86-64 with uv 0.11.7, Python 3.12, one OpenBLAS thread and the documented pins. The two jobs took about 4.8 and 4.4 seconds wall time including uv setup. The environment printed string-comparison warnings from cellpylib. All checks completed.

- All 128 procedural validation pairs also appeared in training before filtering. The alternative seed eliminated exact overlap. Verify the post-template length screen next.
- The ArtRL reporting interface suggested a direction in five constructed cases the proposed wrapper would hold back. Both retained the two clean, unanimous controls. A complete group can still be noisy.
- The public Big Mochi counts reproduced 425 and 496 correct attempts out of 594. Among 34 all-fail SFT groups, 29 had at least one length cap.
- Trace targeting beat blind decomposition by 7.79 points but lost to adaptive short-task replay by 2.13 points across 32 seeds. The full bank is unusually favorable to retrieval. The [follow-up protocol](protocol.md#follow-up-after-the-first-four-checks) tests the cost of missing coverage. The 512-row seed table has SHA-256 `725d4a2eabe0a92318fecaabce2c1e5d4c43a2c8d86224bf61ea15f9552bdf74`. It can be regenerated locally.

### 2026-12-24 14:18 UTC · Test the coverage explanation and verify the overlap

Executed the [follow-up commands](https://github.com/marin-community/marin-logbooks/blob/641a8e321754fc4adb12c0568435c5a5e591689b/logbooks/177-adaptive-tasks/protocol.md#follow-up-after-the-first-four-checks) at `641a8e321754fc4adb12c0568435c5a5e591689b` on the same CPU environment. Repeated the original policy experiment after adding the scheduler hook. The seed table and printed summaries matched byte for byte. The repeat, expansion and prompt screen took about 4.3, 7.4 and 7.1 seconds wall time. The tokenizer ran locally without model weights. No GPU, external teacher or cluster resources were used.

[Results, controls and limitations](results.md) include both studies, the actual SDK decisions and the aggregate GPQA transition table. The 384-row expansion table has SHA-256 `54aeed3776ad299a6eef23a9ca553346761d47915a6b4a3fd70e9beae40c19a9`. All 128 overlaps survived the length filter. The new seeds show a benefit from adding missing short exercises selectively, with no resolved advantage over filling gaps by low exposure. The two studies differ in bank coverage, seeds, choice rules and timing. Use within-study contrasts.

## Final decision for the CPU stage

Test retrieval and a least-practiced baseline before paying for trace-based authoring. Keep selection, synthesis and demonstration repair separate. The automatic all-fail rewrite rule and the existing arithmetic validation bin are unsuitable for deciding whether to scale. No production algorithm was selected for a Marin PR. A corrected pilot panel needs a new version and baseline. The open question is how much genuinely missing coverage remains after diagnosis on Marin training data, and whether paying to fill it improves independent performance per dollar.

Reproduce with [the pinned inputs and commands](protocol.md). The [research survey](survey.md) and [Marin design](design.md) document the sources for the proposed model comparison.
