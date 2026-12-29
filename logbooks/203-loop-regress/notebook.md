---
title: "Mochi SFT2 Loop-Edit Regression Audit (#203 loop-regress)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/203"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/198"
  - "https://github.com/marin-community/marin-logbooks/issues/208"
  - "https://github.com/marin-community/marin-logbooks/issues/115"
  - "https://github.com/marin-community/marin-logbooks/issues/110"
research_branch: "codex/203-loop-regress"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
status: active
---

# Mochi SFT2 Loop-Edit Regression Audit (`loop-regress`, #203)

## Scope and Decision Criteria

- **Target checkpoint:** Mochi SFT2 `step-404731` exclusively (per `DIRECTIVE-1229-1010`).
- **Objectives:**
  1. Exhaustive item-by-item forensic explanation of all 20 baseline-correct non-repeating answers lost by Arm C (3-head) and all 20 lost by Arm D (6-head) on `#198` core-4 (`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`), plus overlap and `#110` extraction re-checks, and extension to `#203` held-out (`livecodebench`, `pdbthink`).
  2. Paired regression audit of the full 23-family December MXFP8+DSpark suite (`marin-2026-12-10-tool7200`) on Arm D vs. unmodified SFT2 as cells seal from `tb2-gap`.
  3. Same lost-answer forensics and pre-ranking regression verdicts for every new `#203` screen arm (`E`, `F`, `G`, `F1`, `F2`) as outputs land.
  4. Maintain one authoritative `Regressions` table (`Family | Arm | Metric | SFT2 (Arm 0) | Edited | Delta [95% CI] | n | Primary Cause Class | Key Examples / Notes`) for `#203`.
- **Compute constraint:** Zero generation; analysis runs on existing FineStore outputs only (in-region CPU `BATCH` jobs with prefix `/benfeuer/loopregress-`, registered in `job-watchdog/registry.yaml`).

## Entries

### 2026-12-29 - Handoff intake and deep-forensics pipeline setup

- Received handoff from `mochi-loop-v2` (`codex/203-mochi-loop-v2 @ 55706a84266`, jobs `/benfeuer/loopv2-regression-audit-0CD` and `/benfeuer/loopv2-audit-heldout-ifbench-v2`).
- Identified parsing gaps in the initial JSONs to close before publishing Milestone 1:
  - `gold_answer` and `ifbench_failures_edited` were empty because `sample["grading"]["detail"]` is a JSON-encoded string.
  - Independent GPQA letter extraction fell back to scanning `<think>` on length-truncated rows without `</think>`.
  - Need question-clustered paired bootstrap 95% CIs (`B=10,000`), base-rate Fisher enrichment tests for systematic failure classes, 3-way loop checks (`#198`, SkyRL, Jais) on non-loop truncations, full post-`</think>` text + ARC grid cell diffs + PDBThink format/schema inspection across all C, D, and held-out losses.
- Built manifest-driven `scripts/audit_arms.py` and `configs/manifest_0CD_heldout.json` for reusable auditing across `#198` `0/C/D`, `#203` held-out `0/D`, upcoming `E/F/G/F1/F2` screen arms, and `tb2-gap` 23-family MXFP8 runs.
