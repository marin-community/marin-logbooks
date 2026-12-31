---
title: "Can Snowball keep reasoning boundaries intact under compression?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/172"
related_issues: []
research_branch: "codex/172-snowball-integrity"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: active
---

# Can Snowball keep reasoning boundaries intact under compression?

## 2026-12-31 — Separate boundary errors from generation cost

This investigation branches from the [compression study at 5c90a5d](https://github.com/marin-community/marin-logbooks/blob/5c90a5d2b7aaab251af2b2277c196498878aded9/logbooks/172-snowball-capabilities/release.md). On the frozen 256 questions, boxperiod got 243 correct in 47,024 generated tokens. Seventeen replies invalidate the reasoning total. Can a decoder that knows the current mode prevent those errors without sacrificing correct answers or spending more tokens?

1. Reconcile the private release, boxperiod, boxpeak, maskmarkers, maskclose and barebox captures. Check returned prompt IDs, generation IDs, request identities, native counters and the original grades. Separately bound the contribution of ambiguous replies. Inspect the actual supervised transitions.
2. Compare constrained and unconstrained boxperiod on the same ordered questions, modes and per-question seeds. Keep serving diagnostics separate from checkpoint results. Never train on these records.
3. Require a complete answer for every request, one nonempty reasoning span on each of 128 algebra turns, none on direct GSM8K, no broken markers, at least 243 correct and at most 47,024 generated tokens. The stretch screen requires 244 correct within 40,700 generated and 30,704 reasoning tokens. Only an unchanged-interface checkpoint can advance to the coordinated 23-task, 13-peer release comparison at uncontrolled mean rank ≤8.126357.

Only aggregate results and reproducible procedures are public. The primary study retains the directspace arm and release evaluation.
