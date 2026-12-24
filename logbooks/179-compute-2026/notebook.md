---
title: "Where did Marin’s compute go in 2026?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/179"
related_issues: ["https://github.com/marin-community/marin/issues/10720"]
research_branch: "codex/179-compute-2026"
marin_base_revision: "317abff4e805f5105bffc302760d982fb511d198"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Where did Marin’s compute go in 2026?

## Question and decision criteria

Which research areas consumed the most resources? Use hours by device model, keep estimates separate from worker measurements, include retries and describe the denominator of each percentage. Report fleet-wide shares only if supply and attribution can be reconciled.

## Baseline

The [infrastructure audit](https://github.com/marin-community/marin/issues/10720) proposes a 30-day inventory. The [Iris controller mirror](https://github.com/marin-community/marin/pull/11037) began recording in November. The [older TPU prototype](https://github.com/marin-community/marin/pull/7387) covers one week. The first six comments on the task issue preserve the December 24 baseline review in order.

## Entries

### 2026-12-24 14:56 UTC — Access and scope

Direct reads of the federated Finelog hub require Cloudflare Access. This environment lacks a login. A two-record Google Cloud TPU Audit Logs request and a listing of the prior Finelog archive were denied. Neither source returned usage records. Use public engineering evidence and local run metadata, with no credentials, personal identifiers or raw telemetry in the archive. The 2026 cutoff precedes year end.
