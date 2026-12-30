---
title: "The state of XLA at the end of 2026"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/226"
related_issues: ["https://github.com/marin-community/marin/issues/14023"]
research_branch: "codex/226-xla-2026"
marin_base_revision: "00b419674e0bab891873c2ade2307381966bd830"
archive_template_revision: "83221f40a789184a2e6d8dbe7b01103909cfa3d0"
status: active
---

# The state of XLA at the end of 2026

## Question and decision criteria

How much should Marin invest in XLA for Levanter, and how should we decide when to upgrade the compiler for a major training run?

Marin pins a compiler stack for reproducibility. A pin also delays new optimizations. The [NUMA investigation](https://github.com/marin-community/marin/issues/14023) and its [review of changes since the pin](https://github.com/marin-community/marin/issues/14023#issuecomment-8210612942) raised the broader question of how to weigh that tradeoff across accelerators.

This logbook covers the public XLA and JAX histories from January 2025 through December 30, 2026. It compares Google, NVIDIA, AMD, Intel and Amazon contributions, examines how TPU, GPU and Trainium compilation differ, and checks public delivery targets and reviewer continuity. The aim is to identify which changes merit measurement on Marin workloads and what evidence would justify changing the production pin. Public development activity alone cannot establish training performance or reveal the size of Google's internal TPU effort.

## Baseline

The baseline is a validated JAX and XLA stack held fixed during a run. The alternatives are to track a newer release between runs, test selected upstream changes, or adopt a vendor-specific path. A change to production needs a repeatable benefit on Levanter, numerical agreement, and successful recovery at the intended scale. Public code activity can help prioritize those tests.

## Entries

### 2026-12-30 14:15 UTC — Public source snapshot

The survey uses the public [XLA](https://github.com/openxla/xla/tree/7f1d7af53c603921137cf562329e298508413463) and [JAX](https://github.com/jax-ml/jax/tree/77f05ac92fc2836a6f875b730b9e38cfe9097ca4) histories, GitHub approvals, vendor reports and public plans. The [reproduction guide](reproduce.md) consolidates the original exploratory commands for a repeatable check. The XLA tip is dated 14:15:04 UTC. This is a partial final day. GitHub metadata was queried separately on December 30 and can change over time.
