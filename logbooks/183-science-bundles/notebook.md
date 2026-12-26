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

### 2026-12-26 14:46 UTC - Distinguish training from evidence of reproduction

[Survey and seven task types](https://github.com/marin-community/marin-logbooks/issues/183#issuecomment-8095617914). Searched Marin issues and discussions, the blog and logbooks, then checked the live public threads and the [Marin source](https://github.com/marin-community/marin/tree/74b6df4b2d19f769daad1701bd9ee40654820a2d). The mirror had 315,028 chunks with summaries through December 20. Echo was unavailable. Private source archives and raw rollouts were outside this review.

* [Snowball](https://github.com/marin-community/marin-logbooks/issues/134#issuecomment-7779331024) measured PaperBench Code-Dev. [Mochi SFT2](https://github.com/marin-community/marin-logbooks/issues/181) used the related synthetic sources. [The generating code](https://github.com/rdolmedo/synth-data/blob/d1498ae96e77276766eb06f653e2a4a7b3d4d9ef/task_synthesis/paperbench/README.md) records no outcome check. Keep code quality separate from executed research.
* [The science bank](https://github.com/marin-community/marin/issues/12117#issuecomment-7713991249) has recoverable work. [The controls preflight](https://github.com/marin-community/marin/issues/13075#issuecomment-7740884630) found a transport problem. Reconcile controls before new generation.
* [The GPQA analysis](https://github.com/marin-community/marin/issues/13731#issuecomment-7924957351) motivates measuring completion and scientific accuracy separately. Use each study’s own baseline and rerun matched comparisons before attributing gains to one source.
* [The ScienceAgentBench decision](https://github.com/marin-community/marin/issues/11592#issuecomment-7144887987) motivates a small numerical diagnostic before visual evaluation.

The preflight will use openly documented examples independent of those tasks. It can check observability and grading. It cannot establish model transfer or measure a private source’s usable yield.
