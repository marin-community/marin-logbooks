---
title: "Nibbling on Snowball 67B-A2B: domain RL experts and MOPD"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/215"
related_issues: ["https://github.com/marin-community/marin/issues/13787"]
research_branch: "codex/215-nibbling-mopd"
marin_base_revision: "581e80593f8b5d3efad8caad4e8e6e0ca971da71"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: on-hold
---

# Nibbling on Snowball 67B-A2B: domain RL experts and MOPD

**This notebook was backfilled on 2026-12-29.** Entries come from [marin#13787](https://github.com/marin-community/marin/issues/13787) and its comments of [Dec 28](https://github.com/marin-community/marin/issues/13787#issuecomment-8154622551) and [Dec 29](https://github.com/marin-community/marin/issues/13787#issuecomment-8192685277). They were not written while the runs were in progress. Entry dates are the dates of the public record, not run times. The base revision above is the archive starting point, not the code that ran. The public record does not give the source revision of each run, and entries say so.

## Question and decision criteria

- **Goal:** find out whether separate domain RL experts can be merged into one Snowball model with Multi-Teacher On-Policy Distillation (MOPD).
- **Stage 1:** in each of three domains, train one expert on our `big-mochi` tasks and one on [`baselabs/nibbling-environments`](https://huggingface.co/datasets/baselabs/nibbling-environments). Select the stronger one on neutral benchmarks.
- **Stage 2:** compare the MOPD student with one GRPO model trained on the exact union of the selected experts' tasks.
- **Evidence needed:** paired neutral benchmarks for each expert, then for MOPD against pooled GRPO.
- **Constraints:** 64 H100 per Stage-1 run; 88 H100 for the MOPD smoke; Snowball is text-only.

## Baseline

- **Model:** Snowball 67B-A2B base checkpoint.
- **Stage-1 setup:** 32 training + 32 inference H100 on `cw-us-east-02a`; truncated importance sampling at 2.0; R3 router replay; score centering with compact top-32 transport.
- **Published source revision:** not in the public record.

| Benchmark | Base score |
|---|---:|
| GPQA Diamond | 54.9% |
| AIME 24+25 | 55.0% |
| MATH-500 | 89.8% |
| MMLU-Pro | 72.5% |
| EvalLite-1500 | 58.8% |

These are the base scores published with the STEM comparison.

## Entries

### 2026-12-23 - Task sets

- **Reason:** give each domain two task sources with separate tasks.
- **Ours:** `big-mochi` slices with 75,812 tasks, after 226 quarantined `polaris` tasks were dropped. No task uses an AI judge.

| Slice | Version | Tasks |
|---|---|---:|
| `big-mochi-stem` | `2026.12.22.10103432` | 48,930 |
| `big-mochi-if` | `2026.12.22.16496301` | 15,519 |
| `big-mochi-agentic` | `2026.12.22.11485258` | 11,363 |

- **Base Labs:** 13,575 tasks at revision `1f90bb9a`. That dataset does not mark train and held-out tasks, so we froze our own splits.
- **Rejected:** `graph-navigation` (2,028 tasks). Its tools return only images, and Snowball reads only text.
- **Limitation:** `multichallenge-2603` overlaps the MultiChallenge benchmark on 254 of 254 tasks. MultiChallenge is therefore not reported.
- **Evidence:** [marin#13787](https://github.com/marin-community/marin/issues/13787); adapters in [#13762](https://github.com/marin-community/marin/pull/13762), [#13763](https://github.com/marin-community/marin/pull/13763), [#13764](https://github.com/marin-community/marin/pull/13764) and [#13765](https://github.com/marin-community/marin/pull/13765).

### 2026-12-23 - Base Labs reasoning arm paused

- **Configuration:** preset `nibbling-reasoning`, 8,363 tasks, 81,920 window, CP4.
- **Result:** the second smoke had no infrastructure errors or tool crashes. The base model solved 1/192 `exact-math` and 0/192 `causal-structure-lab` attempts.
- **Interpretation:** almost every group fails completely, so RL gets nearly no signal. This describes the base model on these tasks. It does not judge the environments.
- **Decision:** pause the arm.

### 2026-12-23 - Agentic smoke passed

- **Configuration:** preset `nibbling-agentic`, 81,920 window, 16,384 reply, CP4, 128 turns, 6 updates.
- **Result:** passed, using 68.7 H100-h. Peak memory was 53.2 of 79.2 GiB. Sandbox failures were 0–4.8%.
- **Decision:** start the full run after a tool-parser fix.

### 2026-12-23 - STEM run reaches step 87 and needs a resume fix

- **Configuration:** preset `nibbling-stem`, 40,960 window, 32,768 reply, CP2.
- **Result:** the in-training EvalLite-100 score rose from 0.51 to 0.74 at step 80. The step-80 checkpoint was intact.
- **Restart:** resuming needed a fix for checkpoints with CPU optimizer offload. The fix passed a 2-H100 exact-match test.
- **Limitation:** EvalLite-100 is a small progress signal, not the selection result.
- **Evidence:** [#13786](https://github.com/marin-community/marin/pull/13786).

### 2026-12-28 - STEM expert complete and selected

- **Change of plan:** the plan listed 150 updates. The final expert uses 100. The public record does not give a reason.
- **Artifact:** `checkpoints/snowball-nibbling-stem-step100-hf@2026.12.25`. The export check found 0 mismatches in 67.1B weights.
- **Result, paired against base:**

| Benchmark | Base | Step 100 | Change | 95% CI |
|---|---:|---:|---:|---:|
| GPQA Diamond (primary) | 54.9% | 60.3% | **+5.4 pp** | [+1.0, +9.8] |
| AIME 24+25 | 55.0% | 74.5% | +19.5 pp | not published |
| MATH-500 | 89.8% | 95.4% | +5.6 pp | not published |
| MMLU-Pro | 72.5% | 77.0% | +4.5 pp | not published |
| EvalLite-1500 | 58.8% | 70.8% | +12.0 pp | not published |

- **Decision:** select `nibbling-stem` as Teacher A. The Base Labs arm was paused, so this was not a head-to-head win.
- **Evidence:** [Dec 28 update](https://github.com/marin-community/marin/issues/13787#issuecomment-8154622551).

### 2026-12-28 - Instruction-following expert complete and selected

- **Configuration:** preset `nibbling-if`, 100 updates on the rebuilt `big-mochi-if@2026.12.23.8964559`.
- **Artifact:** `checkpoints/snowball-nibbling-if-step100-hf@2026.12.23`. 99 of 100 reasoning spans were preserved.
- **Result, paired against base:**

| Benchmark | Change | 95% CI |
|---|---:|---:|
| IFBench | **+5.7 pp** | [0.0, +11.3] |
| IFEval | +7.9 pp | not published |
| GPQA Diamond | +3.5 pp | [0.0, +7.2] |
| MMLU-Pro | +2.9 pp | not published |
| EvalLite-1500 | +4.7 pp | not published |

- **Limitation:** the IFBench and GPQA intervals touch zero.
- **Related data fixes:** [#13686](https://github.com/marin-community/marin/pull/13686) (merged 2026-12-29) and [#13689](https://github.com/marin-community/marin/pull/13689) (open). The public record does not say which of these changes the rebuilt set contains.
- **Decision:** select `nibbling-if` as Teacher B.
- **Evidence:** [Dec 28 update](https://github.com/marin-community/marin/issues/13787#issuecomment-8154622551).

### 2026-12-28 - Base Labs writing arm: reasoning collapse

- **Configuration:** `nibbling-writing` on `structured-authoring` and `multichallenge-2603`, 100 updates on `cw-rno2a`. Judges were a self-hosted Kimi-K3 on 32 H100 and `gpt-6-luna`.
- **Result:** all 100 updates finished with no infrastructure errors. **Recorded reasoning spans fell from 100/100 to 0/100**, and in-training EvalLite fell from 0.58 to 0.46.
- **Cost:** 486 H100-h and $5.23 of external judge calls.
- **Interpretation:** the model stopped writing its reasoning, and the in-training score fell in the same run. The cause is not established.
- **Decision:** hold the arm and do not export. It has no neutral benchmark results.
- **Expiring data:** the step-100 checkpoint expires around 2027-01-07 unless it is copied.
- **Evidence:** [Dec 28 update](https://github.com/marin-community/marin/issues/13787#issuecomment-8154622551), [Dec 29 update](https://github.com/marin-community/marin/issues/13787#issuecomment-8192685277).

### 2026-12-28 - Agentic expert exported at step 80

- **Configuration:** `nibbling-agentic` v5 on `big-mochi-agentic`. Work moved to step 80, and steps 84–100 were stopped.
- **Artifact:** `checkpoints/snowball-nibbling-agentic-step80-hf@2026.12.24`, export `f7ac2d00…`, verified.
- **First SWE-bench Verified attempt:** `terminus-2` with 128 tasks at once on 8 H100. 94% of the completed tasks hit the 50-minute limit. The run was cancelled after 24.87 H100-h. **Its partial scores are excluded.**
- **Interpretation:** the setup was too slow, so the attempt says nothing about the model.
- **Decision:** use the `mini-swe-agent` protocol with 16 tasks at once on 4 H100, and a corpus built in advance.
- **Still open:** the paired EvalLite-1500 run is complete. Its numbers are not reported here because their review is not finished. SWE-bench has not run under the new protocol.
- **Base Labs arm:** `nibbling-swe` stays blocked. Its tasks need 20 GB of disk and 16 GB of memory per sandbox; the limits were 10 GB and 8 GB.

### 2026-12-28 - Stage 2 prepared

- **Pooled tasks:** `big-mochi-pooled@2026.12.25.7351865`, 74,315 tasks (48,772 STEM, 15,510 instruction following, 10,033 agentic). Both Stage-2 arms use `token_mean`.
- **Code:** teacher routing by task family, S3 streaming and teacher router capture were tested on CPU. The code is not yet public.
- **Planned smoke:** preset `nibbling-mopd-smoke`, 4 updates, 88 H100, 3 h limit (at most 264 H100-h). It distils from STEM step 100, instruction-following step 100 and agentic step 80.
- **Limitation:** nothing has run on GPUs. Step time and end-to-end distillation are unproven.

### 2026-12-29 - Program on hold

- **Reason:** both remaining steps need H100s on `cw-us-east-02a`, and all 248 were held at interactive priority.
- **State:** no jobs are running. Earlier launch approvals are withdrawn or expired.
- **To resume the agentic evaluation:** find 4 H100s for up to 8 h per model, revalidate the evaluation setup, get new approval, then run base and step 80 one after the other.
- **To resume Stage 2:** find 88 H100s for about 3 h and 128 sandbox slots, get new approval, build the task snapshots just before the start, then run the smoke. Use its step time to set the limit for the 200-update MOPD and pooled-GRPO runs.
- **Evidence:** [Dec 29 update](https://github.com/marin-community/marin/issues/13787#issuecomment-8192685277).

### 2026-12-30 - Code of five Marin PRs archived

- **Reason:** the five PRs hold experiment code and Nibbling is on hold. They are archived here and closed on Marin. This replaces their state in the table under "Final decision".
- **Content:** each branch is the exact PR head plus one commit that removes Marin's GitHub workflows.

| Marin PR | Archive branch | Commit | Content |
|---|---|---|---|
| [#13758](https://github.com/marin-community/marin/pull/13758) | [`codex/215-nibbling-mopd-pr13758`](https://github.com/marin-community/marin-logbooks/tree/codex/215-nibbling-mopd-pr13758) | [`f595153c5f`](https://github.com/marin-community/marin-logbooks/commit/f595153c5fe65ea6cd67e67713720cf723bc16a5) | length penalty and score centering |
| [#13762](https://github.com/marin-community/marin/pull/13762) | [`codex/215-nibbling-mopd-pr13762`](https://github.com/marin-community/marin-logbooks/tree/codex/215-nibbling-mopd-pr13762) | [`fc87330f89`](https://github.com/marin-community/marin-logbooks/commit/fc87330f898a02ed50adced0c41d2ef8ef023451) | `exact-math` tasks |
| [#13763](https://github.com/marin-community/marin/pull/13763) | [`codex/215-nibbling-mopd-pr13763`](https://github.com/marin-community/marin-logbooks/tree/codex/215-nibbling-mopd-pr13763) | [`0f7794ce4c`](https://github.com/marin-community/marin-logbooks/commit/0f7794ce4c8609f93a17c5170c25be31a3985824) | `swe-issue-fix` tasks, Harbor importer changes |
| [#13764](https://github.com/marin-community/marin/pull/13764) | [`codex/215-nibbling-mopd-pr13764`](https://github.com/marin-community/marin-logbooks/tree/codex/215-nibbling-mopd-pr13764) | [`648d33fae8`](https://github.com/marin-community/marin-logbooks/commit/648d33fae8aa034a9cbab761ee8f71f9e58b1d49) | `causal-structure-lab` tasks, stdio tool server support |
| [#13765](https://github.com/marin-community/marin/pull/13765) | [`codex/215-nibbling-mopd-pr13765`](https://github.com/marin-community/marin-logbooks/tree/codex/215-nibbling-mopd-pr13765) | [`980cec9f40`](https://github.com/marin-community/marin-logbooks/commit/980cec9f409387815df033effc1ec04cdad17f7c) | judge-graded tasks, per-model judge endpoints |

- **Stack:** #13765 includes #13763 and #13764. The #13762 branch has one later commit that the others do not.
- **Not included:** later run-specific changes and the Stage 2 code. They are still unpublished.

## Final decision

- **Selected so far:** `nibbling-stem` step 100 and `nibbling-if` step 100. `nibbling-agentic` step 80 is the agentic candidate.
- **Not used:** the three Base Labs arms (no signal, reasoning collapse, sandbox limits). None was compared on the neutral benchmarks.
- **MOPD against pooled GRPO:** no result yet.
- **Reproduction:** incomplete. Run source revisions and Stage-2 code are not yet public.

| Marin PR | State on 2026-12-29 | Content |
|---|---|---|
| [#13758](https://github.com/marin-community/marin/pull/13758) | draft | length penalty and score centering |
| [#13786](https://github.com/marin-community/marin/pull/13786) | open | checkpoint resume fix |
| [#13762](https://github.com/marin-community/marin/pull/13762) | draft | `exact-math` tasks |
| [#13763](https://github.com/marin-community/marin/pull/13763) | draft | `swe-issue-fix` tasks |
| [#13764](https://github.com/marin-community/marin/pull/13764) | draft | `causal-structure-lab` tasks |
| [#13765](https://github.com/marin-community/marin/pull/13765) | draft | judge-graded tasks |
| [#13686](https://github.com/marin-community/marin/pull/13686) | merged | `if_calendar` fix |
| [#13689](https://github.com/marin-community/marin/pull/13689) | open | `ifeval` prompt fix |
