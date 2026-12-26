---
title: "Can research artifacts yield verifiable science tasks for Marin?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/183"
related_issues:
  - "https://github.com/marin-community/marin/issues/12117"
  - "https://github.com/marin-community/marin/issues/13028"
research_branch: "codex/183-science-bundles"
marin_base_revision: "74b6df4b2d19f769daad1701bd9ee40654820a2d"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Can research artifacts yield verifiable science tasks for Marin?

## Question and decision criteria

Would training on checked analyses of papers, data, code and notebooks help a model solve a problem from a new project? First decide whether we can afford a trustworthy evaluation. Reject a check if a plausible shortcut passes or a defensible alternative is marked wrong. Keep source rights, independence of the grader, cost per usable project and transfer to new projects separate.

## Baseline

Compare matching one published result with re-running the method on changed inputs. A task needs an explicit method, units, tolerance, evidence and a way to handle missing information. Reproducing an analysis of the original sample cannot establish generality. No Marin model score exists for this proposed comparison yet.

## Entries

### 2026-12-26 14:39 UTC - Pick the unit of work

Reviewed the 13 starting references in the [task](https://github.com/marin-community/marin-logbooks/issues/183) survey, including both editions of FrontierCS. Searched the primary literature for paper-to-code, scientific workflow synthesis, paper and code conflicts, experimental replication, notebook replay, research decisions and independent validation. Followed references to contemporary controls and training studies. The survey is selective. Numbers in it are author reports.

[ScienceAgentBench, Table 3](https://arxiv.org/pdf/2410.05080) separates valid execution from success. [ReplicationBench, Appendix Table 8](https://arxiv.org/pdf/2510.24591v2) shows why leaving the answer visible confounds a replay. [POSEIDON, §3](https://arxiv.org/pdf/2610.32448) derives different tasks from one workflow. [Paper2ALE, Appendix F](https://arxiv.org/pdf/2612.31191) motivates inspecting the procedure behind a result. Start with a single claim and a family of related tasks. Retain the whole family in one partition. Use whole-paper replication as a later evaluation.

This branch preserves original analysis and source references. It does not distribute the papers, upstream repositories or benchmark samples.
