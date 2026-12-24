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
