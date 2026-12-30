---
title: "Following changing instructions with Snowball v0.25"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/233"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/163"
  - "https://github.com/marin-community/marin-logbooks/issues/172"
  - "https://github.com/marin-community/marin-logbooks/issues/223"
research_branch: "codex/233-changing-instructions"
marin_base_revision: "90bb009badace6b880b38d8c52a88cebf261c101"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: active
---

# Following changing instructions with Snowball v0.25

## Question and decision criteria

Can a model revise one decision and preserve the rest of the job when instructions change?
In [the earlier hierarchy comparison](https://github.com/marin-community/marin-logbooks/issues/163),
one training mixture passed 127 of 128 conflict pairs but only 76 legitimate corrections.
A system that always rejects changes can appear strong on conflicts.

Score both first answers in a matched pair against the required action, content and constraints.
Average pairs within problems and weight composition, authority, revision, persistence,
source discrimination and conditional execution equally. Count incomplete answers as failures.
Track wrong decisions separately from failures to finish. Use a paired bootstrap over base problems
within skill. Count variants of a source problem together.

Require at least 80% joint success and a 40% reduction in errors relative to the strongest
deployable release prompt selected on development data. Require a positive lower bound on the
paired 95% interval for improvement, at least 70% in each skill and 95% each for implementing
authorized changes, resisting unauthorized changes while completing compatible work, and retaining
unrelated requirements. Replicate the leading training comparison across three seeds.

Seek at least ten percentage points of improvement on separate agent tasks scored from actual
artifacts and verification evidence. Limit mean generated tokens to 1.25 times baseline and
losses to two percentage points each on plain tasks, IFEval and IFBench. Measure other release
capabilities before recommending deployment. Reserve whole rule families, source groups and
domains for independent confirmation. Plan for at least 1,200 independent confirmation problems
and refine sample size from development discordance. Keep confirmation data out of training,
prompt selection and teacher inputs.

## Baseline

Start with [Snowball v0.25](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/tree/e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2).
Compare native prompting, an instruction to decide before acting and an explicit review of
active requirements. Supplying resolved choices separately tests execution and is ineligible
for prompt selection. Use Qwen3.6-35B-A3B as an external reference.

## Entries

### 2026-12-30 — Start with development trials

[The travel study](https://github.com/marin-community/marin-logbooks/blob/da024b6d3f1fe96b7907356e6ce4c1ddeb1ec325/logbooks/172-snowball-capabilities/notebook.md#2026-12-27-keep-the-release-for-multi-turn-decisions)
found that doubling the token allowance reversed a comparison on Snowball v0.1. Use the same
completion allowance for each arm and record actual consumption. Check the rendered roles,
answer boundaries and scorer before interpreting differences. Run H100 jobs at batch priority.
The first decision is whether errors remain when the active inputs are given directly.
