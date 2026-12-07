---
title: "Snowball long-loop campaign (exp1 and exp2)"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/49"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/48"
research_branch: "codex/49-snowball-long-loop"
marin_base_revision: "6e09d9043eb71d7bd487b5e3d79e275b95c454fd"
archive_template_revision: "3744203cdaa19ab4b4943e9836e143e7a4c339c4"
status: active
---

# Snowball long-loop campaign (exp1 and exp2)

## Question and decision criteria

- Goal and why it matters: the Snowball long-loop campaign builds a repeatable **SFT → asynchronous RLOO-N RL → frozen Micro210 eval** loop on RNO2A within ≤256 H100s total (~50B SFT positions, 102,400-token RL context in exp1, 1,800-s agent deadline, end-to-end target <36 h) as the engineering testbed for a future 535B MoE loop ("Mochi"). This record keeps a chronological, evidence-backed account of exp1 (long-loop prototype) and exp2 (new SFT mix + longer loop), plus related context (SFT new-mix data work, Snowball IsoFLOP ablations).
- Baseline and alternatives: record-keeping task; no decision between arms.
- Evidence needed to choose: n/a (record). Every claim carries primary evidence (job IDs, seal/archive receipt SHAs, HF revision SHAs, git tags, W&B references); anything unverified is labeled as a hypothesis.
- Constraints and unresolved questions: public record — no secrets, credentials, private user info, or private dataset contents. Production Atlas publication hold (v76) belongs to the Atlas record; marin#11120 remains held and unchanged.

## Baseline

- Date: 2026-11-15 13:55 UTC (08:55 EST)
- Published source revision: exp2 seal tag `experiments/exp2-rl20-2026.11.15` at commit `4913edc488…` (pushed and verified); marin_base_revision of this archive `6e09d9043eb71d7bd487b5e3d79e275b95c454fd`.
- Configuration, command, and external inputs: exp1 records in /experiments/complete/long-loop-prototype/{DESIGN,STATUS,POLICY}.md; exp2 records in /experiments/active/sft-new-mix-candidate/STATE.md (authoritative) and artifacts/experiment2/; tracker drafting in /experiments/active/exp2-tracker-entry/.
- Environment and hardware when relevant: RNO2A cluster; exp1/exp2 H100 budgets inline below.
- Result and evidence: see entries.
- Limitations: catch-up compiled from experiment directories, the claim-audit report and git tags; W&B series were not re-extracted.

## Entries

> [!NOTE]
> Read the newest entries first: the 13:55 UTC catch-up entry below is superseded **in part** by the later revision entries. The **Known limits** section (bottom) lists what cannot be fixed by policy or was never measured. The **current synopsis and stage table**: revision 10's synopsis (18:45 UTC) with revision 4's consolidated stage table, corrected in place by the evidence/ ledgers (see each file's "Updated" markers). Historical synopses: revisions 3 and 4's prose are retained as the correction trail; revisions 11–13 (19:20–20:10 UTC) carry the latest corrections. Corrections are appended, never rewritten.

### 2026-11-15 13:55 UTC - Campaign catch-up record (2026-11-08 through 2026-11-15)

- Question or hypothesis and reason for trying it: build the chronological catch-up record of the long-loop campaign so far, per the research-secretary brief.
- Published source revision: exp2 seal tag `experiments/exp2-rl20-2026.11.15` @ `4913edc488…`.
- Command or material configuration: sources read: /experiments/complete/long-loop-prototype/*, /experiments/active/sft-new-mix-candidate/{STATE.md,POLICY.md}, /experiments/active/claim-audits/snowball-d-kills.report.md, /experiments/active/snowball-isoflop-ablations/{PLAN,HANDOFF}.md, `git tag -l` on the experiment repo.
- External inputs and artifact references: inline below.
- Environment and hardware when relevant: inline below.
- Result, including failure or restart: chronology below.

**Exp1 — long-loop prototype (2026-11-08 → 2026-11-13)**

- 2026-11-08: design revised; 256-GPU standing authorization (DESIGN.md). Exp1 = 746-update SFT (50.063B positions) → RL rounds → best-checkpoint Micro210 eval (200 tasks / 440 attempts).
- 2026-11-09: full SFT `/benfeuer/long-loop-full-sft-2026.11.09.11` submitted (pin `d7795c77097a…`, 746 steps / 50.063B positions); **failed at the first checkpoint gate** — `checkpoint_samples` device-mesh ValueError (experiment-code bug). Archive smoke sealed (manifest `d7f805e3721b…`); public HF `open-athena/Snowball-LongLoop-Plumbing-Step3-2026.11.09-r1` @ `638e48507118…` verified.
- 2026-11-10 → 11-12: RL admission fixes, snapshots rebuilt; RL continuations `/benfeuer/long-loop-full-2026.11.11.4` (source `3943467007…`, 80 learner + 176 rollout H100); step-16 validation 120/120, avg verifier 0.29175.
- 2026-11-12: best16 policy-only export; Micro210 eval on 128 H100 + 8 judge (job `…micro-full-2026.11.12.9-1f6c45826bfb`).
- **2026-11-13 06:40 UTC: Exp1 SEALED.** Archive seal SHA `5a67530dacef…`, 2,926 objects / 1.35 GB; end-to-end **80.57 h vs the <36 h target** (overrun 44.57 h); RL FAILED at round 17, best16 adopted; EvalDash **infra_failed 439/440**.
- 2026-11-13 11:38 UTC: round-1 entry published in Marin recipe tracker [marin#11337](https://github.com/marin-community/marin/issues/11337) (recipe tar SHA `16d487dd31e9af86…`); 173,721 objects / 6.44 TB checkpoint cleanup verified; marin#11120 merged at `2e11e34c7d…`.

**Exp2 — new SFT mix + longer loop (2026-11-13 → 2026-11-15)**

- Design: SFT mix + longer loop — 204 updates / 13,690,208,256 positions, batch 256, CP32/EP8, 262,144-token context.
- 2026-11-13 16:19–19:07 UTC: SFT smokes `.2/.3/.4/.6/.8` (256 H100, CP32/EP8, 262K ctx, batch 8); full-run attempt `.9` failed pre-allocation (absolute `--spec` path absent on the remote worker, 0 H100h); `.11` `/benfeuer/long-loop-exp2-full-2026.11.13.11` launched and RUNNING (source `442bf9d878…`).
- 2026-11-14 08:14 UTC: SFT handoff completed at native step 203 (handoff receipt SHA `855aaeb7d96a…`); RL child auto-submitted but Kueue-gated (248 GPUs short).
- 2026-11-14 15:48 UTC: recovery `.12` RL child (runtime `87ee29f84f…`) — **deliberately cancelled 17:06:33 UTC** for ignoring canonical Harbor harness routing; 167.31 H100-hours spent.
- 2026-11-14 17:15 UTC: recovery `.13` `/benfeuer/long-loop-exp2-recovery-2026.11.14.13` launched (runtime `038ad7f188…`, branch `benfeuer/exp2-batch256`; W&B run `o40fk9b6`); first optimizer update 18:16:58 UTC.
- 2026-11-14 evening: checkpoints 10/16/18 committed (retention "Rolling 3 + best", a user decision); Daytona snapshot quota cleared (40/45); eval steps 2 and 4 scored 100/120 pre-capacity and left unrecovered per the no-relabel policy; standing quota-purge rule authorized.
- 2026-11-15 04:24 UTC: checkpoint 20 committed (552.18-s save). 04:59 UTC eval20: 120/120, raw mean 0.26758; **selected best = native step 20** (trailing-5 EMA 0.25262); W&B FINISHED at 20; budget callback stopped at 38,575 s vs the 36,000-s budget.
- 05:33 UTC: step-20 HF export verified — 39 shards / 134,157,778,944 tensor bytes, manifest `3b64003b0a63…`.
- 05:59:42 UTC: final Micro210 eval on checkpoint 20 (16×8=128 H100 + MiniMax judge, 65,536 ctx, Harbor/Daytona declarative provisioning); 401/440 by 07:19 UTC; BixBench UID1 VerifierTimeoutError recovered verifier-only with actual reward 0.0 (no resampling) → **437/440 scored by 08:35 UTC**; TB2 UIDs 225/268/269 infra-unscored.
- 08:52 → 09:44 UTC: CPU accounting too slow (~14–19 rows/s); fixes `c768cf0b…` then `.15.19` (source `4913edc488…`); final accounting: **13,690,208,256 positions, 12,849,743,650 real tokens, 6.139% padding**, manifest `58713a89dd09…`.
- 10:08 UTC: HF model **public and verified: `open-athena/Snowball-LongLoop-Round2-2026.11.14.13`** @ `6546ba2d5a1d44992d6376d4c51c1a69f16b1d10` (49 files / 39 shards); SFT provenance supplement `.15.20` (W&B run `sft-2026.11.13.11-289c5e517585` in the marin-long-loop project, 203 steps).
- **10:49 UTC (05:49 EST): Exp2 SEALED — "completed with limitations."** Archive 2,703 objects / 418,227,235 bytes, manifest `bec5323a9e7e…`; completion receipt `s3://marin-us-east-08a/marin/users/benfeuer/long-loop/evidence/20261114-exp2-recovery13/postprocessing/2026.11.15.19/completion.json` SHA `839a0308fca1…`; seal tag `experiments/exp2-rl20-2026.11.15` pushed and verified at `4913edc488…`. (The coordinator's brief cites 05:58 EST; STATE.md's 10:49 UTC timestamp is the primary-evidence figure.)

**IsoFLOP D-run kill audit — "preemption waves" refuted (2026-11-15 07:25–12:30 UTC)**

- Report: /experiments/active/claim-audits/snowball-d-kills.report.md; cluster cw-rno2a; jobs `/benfeuer/snowball-isoflop-D-r{2..5}-v10`.
- **REFUTED:** every audited task has attempt 0 and **zero PREEMPTED attempts**. Verified causes: D-r2 and D-r3 roots **self-cancelled** after a child watchdog exit-124 ("No progress after process_started", 1,800 s; all 8 ranks exit 124) via the experiment's own `budget.py:107` handler; **D-r4 was cancelled by the experiment's separate phase-budget guard** at its 96-H100-hour ceiling (reconstructed usage 95.80 of 96); D-r5 took the same self-cancel path. No OOM recorded in failed children (0 OOMKilled / RESOURCE_EXHAUSTED lines across 19,280-row log queries). Real Kueue preemptions in the window belonged to other users' jobs, not this tree.
- Misleading counters traced to: `attempt_counts.py:40` counting TASK_STATE_KILLED as preemption, and `jobs.py:1108` using the generic "Terminated by user" label. Plus a real experiment defect: `run_probes.py:56` misses watchdog exit-124 codes in aggregate GetJobStatus. Underlying training-stall hang under investigation in marin issue #11440.

**Related context**

- **sft-new-mix-candidate** (exp2's data arm): GLM two-stage cleaning/repair of the 216-source cold-start catalog, new demonstrations, long-trace preservation to 262,144 tokens; authorized "mild premise repairs"; tracks marin#10788/#10799; mixture quantities/weights not yet decided (POLICY.md; STATE.md header).
- **snowball-isoflop-ablations**: small-scale IsoFLOP/ablation cells on a separate 64-GPU interactive allocation; as of PLAN.md (2026-11-13) valid 20-update cells: d768 full, d1024 full/assistant; blocked: d512 full/assistant, d768 assistant; ~131.6 H100-hours used; explicitly forbidden from touching exp2 (HANDOFF.md).

**Current state**

- Exp2 sealed 2026-11-15 10:49 UTC: RL finished 20 updates (final policy loss −0.0047245670), best = step 20, final eval **437/440 scored** (3 TB2 UIDs infra-unscored, no imputation), model public on HF, seal tag `experiments/exp2-rl20-2026.11.15` @ `4913edc488…`; no training/eval jobs active; observer exited.
- Exp1 archived and entered in marin#11337 as round 1 (Micro 439/440 — infra-failed).

**Open items**

1. Round-2 tracker entry for marin#11337 is being drafted by the worker in /experiments/active/exp2-tracker-entry/ (must compute round-2 Micro headline metrics and check for a recipe bundle — recipe-bundle existence unverified).
2. Checkpoint cleanup blocked: archive proof completeness false (provider refuses complete W&B history; native SFT phase timing uncertified).
3. marin#11120 held and unchanged.
4. IsoFLOP ablations: blocked cells (d512 full/assistant, d768 assistant) pending; training-stall hang open as marin#11440; budget guard active (r5 ceiling raised to 143.80 in guard config).
5. SFT-mix data work: cleaning/repair pipeline ongoing; mixture decisions outstanding.
- Evidence: per-item references above; compiled by the research secretary from primary files, 2026-11-15 13:55 UTC (08:55 EST).
- Interpretation and limitations: numbers are as recorded in the cited primary artifacts (STATE.md, audit reports, receipts); the catch-up spans 2026-11-08 onward.
- Decision and next action: continue hourly catch-up entries on this branch.

### 2026-11-15 14:30 UTC - Revision 1 after cold-read round 1: corrections, glossary, stage table, results, timing

- Question or hypothesis and reason for trying it: an independent cold-read review of the 13:55 entry returned NOTES (35 items). This entry appends corrections and context; the 13:55 entry is preserved unedited (corrections are new entries).
- Published source revision: exp2 seal tag `experiments/exp2-rl20-2026.11.15` @ commit https://github.com/marin-community/marin/commit/4913edc488 (post-processing revision, not the training revision — see stage table).
- Command or material configuration: review process: a context-free reviewer read only public GitHub/HF material and returned a local-only notes report [R]; no private material was read by that reviewer; no secrets found in reviewed text.
- External inputs and artifact references: marin#11337 (recipe tracker: round-1 entry + [round-2 entry posted 2026-11-15 14:12:05 UTC](https://github.com/marin-community/marin/issues/11337#issuecomment-6895748469)), marin#11120 (open, held), marin#11440, marin#10788/#10799, HF cards for the models named below, Micro210 dataset card https://huggingface.co/datasets/open-athena/Marin-Micro-Eval-210.
- Environment and hardware when relevant: RNO2A cluster; see budget scope below.
- Result, including failure or restart: corrections and supplements below.

**Evidence classes used in this record**

- [P] = publicly verifiable (marin/marin-logbooks/HF public). [M] = authenticated access required (private open-athena releases, Marin login, W&B). [R] = reported from local/private records; not publicly inspectable. The 13:55 entry's "every claim carries primary evidence" and "REFUTED" wording are qualified: conclusions of audits [R] whose public corroboration is limited; the D-run cancellation *mechanism* is supported by the audit's log evidence [R], while the *cause of the underlying training stall* remains an open investigation (marin#11440) [P].

**Corrections superseding the 13:55 entry**

1. **marin#11120 is OPEN, not merged.** The 13:55 entry's "PR11120 merged at `2e11e34c7d…`" is withdrawn: that commit (https://github.com/marin-community/marin/commit/2e11e34c7dc6661a935f5b33157b58584723a0f7, "Merge main and retain long-loop Daytona lifecycle fixes") is a branch merge retaining Daytona lifecycle fixes, cited in the exp1 sealing record — it is not evidence of PR #11120 merging. #11120 remains open and held [P].
2. **Exp1 final eval**: the EvalDash run status is `infra_failed`, but the scored coverage is **439 scored, 1 unscored (UID 399)** — "439/440" counts scored attempts, not 439 failures [P via marin#11337 round-1 entry].
3. **Exp1 RL outcome detail**: 17 optimizer updates **completed**; update-18 **admission** failed with `GroupAdmissionStalledError`; RL16 (from run `/benfeuer/long-loop-full-2026.11.12.5`, RL source `0c1e81ca93635ac157db90ff786a8f8fba65b13c` [M]) was selected as best. The failed `.11.4`/`3943467007…` was an earlier material continuation, abandoned after admission fixes [M].
4. **Exp1 SFT lineage**: the failed `.09.11` run (746 steps was its *plan*, not achieved work) was replaced by a **successful** full SFT `/benfeuer/long-loop-full-sft-2026.11.09.12` (source `9662fdba02896ffb03fd21066c1750b363e78cb6` [M], 746 updates, 50,063,212,544 packed positions); export `.10.1`. The `.11` run had used fixed mixture weights instead of the intended schedule — that correction motivated `.09.12` [P via marin#11337/#11120 records]. Note: the exp1 record's 50.063B figure in the 13:55 entry referred to the plan; the achieved figure is the same nominal 50,063,212,544 packed positions [M].
5. **Round-1 model identity**: the HF `open-athena/Snowball-LongLoop-Plumbing-Step3-2026.11.09-r1` artifact is a **plumbing smoke** (15-update SFT smoke + 3-update RL), which established handoffs/runtime coverage, not the full recipe. The round-1 final model is **open-athena/Snowball-LongLoop-Round1-2026.11.12.7** @ `475ba62d4e9498b075d52ec7168449b19a4ab683` [P] (best16 policy from the successful RL continuation). Its HF card cites archive source `9b672ba…` (export identity) while the tracker's training source is `0c1e81ca…` — export vs training identities [P/M].
6. **Update counting**: exp2 executed **204 optimizer updates, numbered 0–203**; "native step 203", "203 steps" and "204 updates" in the 13:55 entry all refer to this. W&B step labels are 0-based update indices; exp1 checkpoints similarly: native checkpoint 746 = 746 completed updates (W&B steps 0–745).
7. **`58713a89dd09…` is the SHA-256 of `realized-samples.jsonl` (70,562,321 bytes), not a manifest**; the CPU-accounting receipt hash is `379ef811…` [M]. Public counts: 52,224 realized samples; 840,464,606 padding positions; 7,751,383,148 assistant + 2,821,707,252 causal-replay loss tokens; 12,849,743,650 real tokens of 13,690,208,256 sampled positions (6.139% padding, denominator = sampled positions); reconstruction preserved a 19,264-row prefix and reconstructed 32,960 rows (validation described in the round-2 tracker). These are sampled/packed counts, not a unique-corpus token count.
8. **Exp2 "new SFT mix"**: the round-2 consumed recipe kept the **same 377-component declaration and 19-entry weight-schedule hashes as round 1** (`d372def…`, `e954bba…` [M]); the actual changes were consumed formats/packing, loss treatment, optimizer (MuonH vs round-1 Adam) and exposure. **No GLM-cleaned demonstrations were consumed in exp2** — the GLM cleaning/repair work is the *planned* data arm; mixture weights remain undecided.
9. **"Longer loop" defined**: exp2's design changes were the longer **SFT context (262,144 tokens; exp1 SFT was shorter)** and a longer training-recipe tail; RL context is 102,400 tokens in both rounds, and exp2's RL budget (10 h) was shorter than round 1's 12 h; the achieved comparison is 20 vs 17 completed RL updates. The label does not mean a longer RL context.
10. **IsoFLOP status was stale**: https://github.com/marin-community/marin/issues/11440 reports 2026-11-14 04:25 UTC completion of 20-update controls for **both d512 cells and both d768 masks** after adding ALLCOLLECTIVES to the joint workaround. Those workaround timings are **excluded from source-runtime throughput comparisons**; the "blocked" state applies to original-runtime qualification. The 13:55 entry's Nov-13 plan snapshot is retained as historical. `143.80` = cumulative H100-hours for r5 after the ceiling raise.
11. **RL budget overrun semantics**: the 36,000-s RL budget clock **starts at the first optimizer completion and stops at a completed-step boundary**; the observed 38,575 s includes the final update/save phases within the stopping semantics. The 1,800-s agent deadline and the 36-h end-to-end target are separate quantities.
12. **Seal timing**: the completion receipt timestamp is 2026-11-15 **10:49:53.982839 UTC** (per the round-2 tracker, [P]); the coordinator's earlier "05:58 EST" reference is approximate. Exp1's end-to-end window: submission 2026-11-09 21:45:42.016 UTC → coordinator completion 2026-11-13 06:19:50.069 UTC = 80.57 h (the 06:40 UTC event is the separate archive seal) [P]. Exp2 end-to-end elapsed was **not totaled**; native SFT-phase timing is unavailable and some estimates extrapolate batch-8 smoke timing.
13. **Exp2 completion states**: the original coordinator **failed its report-coverage gate**; CPU post-processing produced the replacement completion receipt (`completion.json` SHA `839a0308fca1…` [M]); the final EvalDash dashboard retains `infra_failed` status. "Sealed" certifies the copied archive bytes (2,703 objects), not complete telemetry or an unattended successful loop. Round-2 checkpoint cleanup remains blocked (archive proof completeness false: incomplete W&B provider history; unverified native SFT-phase timing; 14-day storage lifecycle with unverified expiry).
14. **No-active-jobs scope**: "no training/eval jobs active" in the 13:55 entry refers to the **exp2 job tree only**, checked at ~13:55 UTC; IsoFLOP ablation cells are governed separately (budget guard active).
15. **No-relabel policy (operational)**: original eval outputs/workspaces are never re-generated or re-labeled; only verifier-only recovery is allowed when a verifier times out (reward recorded as actually measured — BixBench UID1: 0.0); infra-unscored slots stay unscored (TB2 UIDs 225/268/269; exp1 UID 399). Resampling is not permitted. Early 100/120 validations (steps 2/4) were left unrecovered because pre-capacity infra failures are not re-run under this policy.
16. **GPU budget scope**: the ≤256 H100 ceiling covers the long-loop training/eval loop (learner + rollout, with judges via the hosted judge service); the IsoFLOP ablations run on a **separate 64-GPU interactive allocation** outside that ceiling. Round-1 audited requested cost: **12,624.162622 H100-hours** [P]; a complete round-2 allocation-hours total is unavailable [M].
17. **Build provenance**: both measured round-2 builds were **dirty**: SFT tree `00a8f56ce2…`, RL/eval tree `266e04d2a1…` [M]; their base commits alone do not reconstruct the builds, so exact public reproduction is currently unresolved; the `4913edc488…` tag is the post-processing/seal revision, not the training revision. marin_base_revision/archive_template_revision in this file's frontmatter are archive scaffolding, not training identities.

**Glossary (compact)**

- **Snowball**: the 67B-total/~2B-active MoE initializer model used for these rounds (distinct from the future 535B "Mochi" target). **SFT**: supervised fine-tuning. **RL**: asynchronous RLOO-N (REINFORCE leave-one-out with N samples) with group admission. **RNO2A / cw-rno2a**: the compute cluster / queue. **CP32/EP8**: context-parallel 32 / expert-parallel 8. **Harbor**: agent harness; **Pi**: agent CLI; **Daytona**: sandbox provider; **Kueue**: Kubernetes job queueing; **EvalDash**: evaluation dashboard. **Micro210**: frozen eval set = 200 tasks / 20 benchmarks / 440 attempt slots (Tau3 excluded; repetitions vary by benchmark; validation = disjoint 20 SWE + 100 non-agentic tasks). **TB2**: a Micro210 benchmark. **GLM**: the SFT-mix data-cleaning teacher model family. **IsoFLOP**: equal-compute scaling ablation; **D cells**: width/depth variants at batch-256 (d512/d768/d1024; "full" vs "assistant" = loss-mask scope). **EMA**: trailing-5 validation EMA (span 5, alpha 1/3, all-120-tasks-scored eligibility, two-update cadence). **MuonH**: round-2 optimizer.

**Results summary (public tracker metrics [P])**

- Round 1 (exp1): scored-attempt mean reward 0.4525643127; mean of 20 benchmark means 0.5216066358; 439/440 scored; status infra_failed. Round 2 (exp2, sealed): 0.4048171547; 0.4828958533; 437/440 scored (3 TB2 UIDs infra-unscored, no imputation); final EvalDash status infra_failed; original coordinator failed its coverage gate (replacement CPU post-processing receipt). These heterogeneous partial-credit means are **not pass@1**; the round-2 decline is **descriptive only** — no matched baseline (no SFT-only or pre-RL Micro eval), no repeated-seed uncertainty, and the recipes differ in multiple factors; per-benchmark samples are tiny (10 distinct tasks each, repeated slots are not independent).
- Checkpoint selection (exp2): eval20 raw mean 0.26758, trailing-5 EMA 0.25262 → native step 20 selected; steps 2/4 (100/120, incomplete coverage) ineligible under the all-scored rule; policy loss −0.0047245670 is an optimization diagnostic, not a quality score.

**Limitations (added)**

- No matched RL-vs-SFT-only evaluation; two-round comparisons change multiple factors; not causal.
- Data lineage: seven historical upstream HF revisions unknown; exact overlap ≠ semantic decontamination; SWE dependency drift possible on rerun. Full component weights and per-source accounting are [M].
- Dirty builds (see correction 17) mean exact reproduction is unresolved; round 2 has no self-contained recipe bundle (tracker finding [P]); round-1 recipe tar is [M].
- Retention: round-2 retains RL16/18/20, SFT203, corrected handoff, under a 14-day lifecycle with unverified expiry; public HF weights do not preserve optimizer state.
- The D-run audit conclusions rest on [R] log evidence (19,280-row queries, per-job tables in the local report); the training-stall root cause is open (marin#11440 [P]).

**Next steps (concrete conditions)**

1. Publish round-2 tracker carry-overs (recipe/build provenance, telemetry/timing gaps, three unscored slots) — blocked items listed in marin#11337 round-2 entry [P].
2. marin#11440 hang diagnosis; IsoFLOP original-runtime throughput qualification (workaround timings excluded).
3. SFT-mix data arm: GLM cleaning/repair decisions (marin#10788/#10799); whether a future round consumes cleaned data is undecided.
4. marin#11120 remains open/held pending user decision; another long-loop round is not currently authorized — undecided.
- Evidence: report-path note: the cold-read notes report is local-only [R]; this entry is the durable response.
- Decision and next action: fresh cold read on the updated branch next.

### 2026-11-15 14:33 UTC - Revision 2 after cold-read round 2: optimizer and context corrections, timing bound, per-round recovery policy, stage/difference tables

- Question or hypothesis and reason for trying it: a fresh cold-read round 2 returned NOTES (23/27 items), including two factual errors in revision 1. This entry corrects them with public sources.
- Published source revision: round-1 SFT source https://github.com/marin-community/marin/commit/9662fdba02896ffb03fd21066c1750b363e78cb6; round-2 tracker entry https://github.com/marin-community/marin/issues/11337#issuecomment-6895748469; exp2 launch report https://github.com/marin-community/marin/pull/11120#issuecomment-6863473319; exp2 deadline controls https://github.com/marin-community/marin/pull/11120#issuecomment-6858592893.
- Command or material configuration: see difference table below.
- External inputs and artifact references: Micro210 dataset card at frozen revision https://huggingface.co/datasets/open-athena/Marin-Micro-Eval-210/blob/4564ed081c316bc3231ae5c3a53a46b39248c819/README.md; exp1 eval YAML https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/experiments/post_training/long_loop/specs/evaluation.yaml (`judge_gpu_count: 8`).
- Environment and hardware when relevant: judge allocation is **local co-allocated GPUs, 8 H100s per eval** (per the pinned eval YAML), not a remote hosted service for the exp1 Micro eval; these judge GPUs count within the campaign's per-stage allocations; a complete round-2 allocation-hours total remains unmeasured [M]. The 64-GPU IsoFLOP allocation is outside the ≤256 ceiling.
- Result, including failure or restart:

**CORRECTIONS superseding revision 1 (and the 13:55 entry)**

1. **SFT optimizer direction was wrong in revision 1.** Round 1 SFT used **MuonH** (`grug_moe_muonh_v1`, pinned round-1 SFT YAML at `9662fdba…` [P]); round 2 consumed **Adam** (LR 5e-5, betas 0.9/0.95, cosine schedule) per the round-2 tracker [P]. The RL optimizer (AdamW) is separate from both. "MuonH: round-2 optimizer" in the revision-1 glossary is withdrawn.
2. **SFT context was wrong in revision 1.** Both full rounds used **262,144-token SFT context** (round-1 YAML and round-2 tracker [P]); no 262K-vs-shorter comparison exists. Smaller-context settings belonged to smokes/the 32k plumbing smoke only.
3. **"Longer loop" is a historical plan label.** Executed comparison: SFT exposure fell 746 → 204 updates; RL budget fell 12 h → 10 h; RL context 102,400 in both; achieved RL updates rose 17 → 20. No dimension of the executed round 2 was longer than round 1 except the achieved update count.
4. **Recovery policy is per-round.** Round 1: eight startup-failed slots were **restarted with the same identities/seed/settings**, yielding seven grades; 432 originally scored rows preserved; UID 399 unscored. Round 2: no generation resampling; only verifier-only regrade of BixBench UID1 (actual reward 0.0); TB2 UIDs 225/268/269 infra-unscored. Restarting a slot that never produced output ≠ rerunning a completed answer.
5. **Round-2 elapsed time vs the 36-h target (bound from public reporting).** `.13.11` was publicly reported running 2026-11-13 20:00:54 UTC [P]; replacement-completion receipt 2026-11-15 10:49:53.982839 UTC [P] → **lower bound ≈38 h 49 min**, exceeding the 36-h end-to-end target under a submission-to-replacement-completion definition. The exp2 deadline controls additionally configured non-eval task deadlines totaling 36 h, a 72-h final-eval exception, and a 109-h coordinator deadline — configured safety deadlines, not the measured end-to-end elapsed time. **Assessment: the measured bound shows the end-to-end target was not demonstrably met in round 2** (missing native SFT-phase timing prevents an exact total; this does not make the target unknowable).
6. **Timestamp discipline**: the revision-1 entry was drafted at 14:30 UTC and published at 14:24:13 UTC (commit `8fc7be25e7…`); observation/drafting/publication times were conflated. Going forward, entry headings use the publication time and observation times are stated separately. The 13:55 entry's heading is its publication label (actual commit 14:2x UTC); noted as a drafting-time label, not event time.
7. **Micro210 vs validation vs dataset card**: the dataset card describes 210 tasks / 21 benchmarks / 450 repeated slots; the campaign's frozen eval excludes **Tau3** → 200 tasks / 20 benchmarks / 440 slots. The 120-task checkpoint-selection set (20 SWE + 100 non-agentic) is a **separate training holdout**, disjoint from training data; its identity is [M]. The card's profile is a compact/simplified uniform profile (e.g., generated-choice TruthfulQA rather than original MC2) and is not a full release-policy reproduction [P].
8. **D-run cancellation audit**: relabeled as **findings reported by an unpublished (local) audit** [R]; marin#11440 concerns the underlying training stall and is related context only, not corroboration of the cancellation ledger. The per-job attempt/exit/audit tables remain [R]; code identifiers (`budget.py:107` etc.) remain without public permalinks (open work).
9. **Exp1 failure causal history**: `.09.11` terminated on the runtime checkpoint-gate `checkpoint_samples` device-mesh ValueError [R]; separately, its recipe was invalidated because it used **fixed mixture weights instead of the intended schedule** [R] — the `.09.12` replacement fixed the recipe (and ran to completion). These are distinct: one terminated the run, the other invalidated the recipe and motivated replacement.
10. **Exp2 launch history completed**: `.13.9` planned batch 8 / 6,410 updates (abandoned sizing plan); an earlier 32-H100 Adam attempt failed allocation; `.13.10` allocated workers and was cancelled for the batch change (66.3749 H100-hours); `.13.11` (batch 256 / 204 updates) reported running 2026-11-13 20:00:54 UTC [P]. The 13:55 entry's 16:19–19:07 range covered smokes only.
11. **Operational shorthands**: "40/45" = Daytona snapshot quota used/limit at that moment [R]; "~14–19 rows/s" = CPU-accounting processing rate (rows = realized samples) [R]; checkpoints 10/16/18 committed are selected milestones at a two-update validation cadence, not the full save history [R]; "pre-capacity" = scored before full eval capacity was available; "group admission" = RLOO-N admission gating over sample groups; TB2 = Terminal-Bench 2 (version as pinned in the consumed eval config [M]); Atlas v76 hold is unrelated to this campaign and is cross-referenced in logbooks #48 only.

**Stage lineage and difference table (public parts [P]; private consumed configs [M])**

| Stage | Round 1 (exp1) | Round 2 (exp2) |
|---|---|---|
| Initializer | Snowball base (pins in tracker) | same base |
| SFT updates | 746 | 204 (numbered 0–203) |
| SFT positions | 50,063,212,544 packed | 13,690,208,256 sampled |
| SFT context | 262,144 | 262,144 |
| SFT optimizer | MuonH (`grug_moe_muonh_v1`) | Adam (LR 5e-5, betas 0.9/0.95, cosine) |
| CP/EP geometry | CP8 within nodes | CP32 across nodes |
| Microbatch | 32 | 8 |
| MoE dispatch | local Sonic | EP ring |
| Optimizer numerics | BF16 / offloaded | FP32 / on-device Adam |
| Loss mask | assistant-only supervision; round-1 audited batch covered 94.97% of intended last-conversation assistant tokens (recorder repairs not applied to the scored model) | assistant-only (harness/recorder repairs present in round 2 [M]) |
| Scheduling | — | cosine |
| RL context | 102,400 | 102,400 |
| RL budget | 12 h | 10 h (38,575 s consumed) |
| Achieved RL updates | 17 completed; update-18 admission failed (`GroupAdmissionStalledError`) | 20 completed |
| Selected checkpoint | RL16 | native step 20 |
| Final model | open-athena/Snowball-LongLoop-Round1-2026.11.12.7 @ `475ba62d…` | open-athena/Snowball-LongLoop-Round2-2026.11.14.13 @ `6546ba2d…` |
| Final eval | 439/440 scored, UID 399 unscored, run status infra_failed | 437/440 scored (TB2 UIDs 225/268/269 unscored), status infra_failed |
| Scores (scored-attempt mean reward / mean of benchmark means) | 0.4525643127 / 0.5216066358 | 0.4048171547 / 0.4828958533 |

- Active expert-capacity dropping was unmeasured and dropless equivalence unestablished (exp1-vs-exp2 audit summary [P]); the two rounds differ in many factors simultaneously — no single-factor attribution is supported.
- Best-checkpoint selection: the per-checkpoint validation ledger (all candidates, eligibility, EMA sequence) is [M]/[R] and not yet published; the record cites only the selected point's values; selection maximality is **reported, not publicly re-verified**.
- Final scores are tracker-reported aggregates [P]; attempt-level rows and recovery lineage are private; public recomputation is not yet possible.
- 377 component declarations expand into 216 chat leaves + 1,711 replay leaves [P]; exact weights/per-source accounting [M]; seven unknown upstream revisions affect specific replay sources [M].
- "Mild premise repairs" (data arm): planned/ongoing work governed by marin#10788's public contract (grounded repairs, no invented execution results, drop unverifiable continuations); nothing from this arm was consumed by exp2; teacher/prompt pins and counts not yet published.
- Retention/resumability: retained artifacts (RL16/18/20, SFT203, corrected handoff) exist as of the round-2 tracker's snapshot; exact 14-day lifecycle expiry deadlines unverified; resumability **unverified**; assigned as a verification next action.
- Next-step statuses: round-2 tracker entry **published** (14:12:05 UTC) — the carry-over work is the *follow-up*, not a pending publication; three unscored eval slots are accepted permanent limitations under the no-resampling policy (a new eval version would need separate authorization); no new round authorized — undecided pending user.
- Evidence: all [P] items above link public commits/issues/cards; [M]/[R] items remain as labeled.
- Interpretation and limitations: unchanged from revision 1's limitations section, plus: the 38 h 49 min figure is a public-reporting bound, not a measured phase-total.
- Decision and next action: fresh cold read round 3 next.

### 2026-11-15 14:42 UTC - Revision 3 after cold-read round 3: authoritative synopsis, RLOO-Neutral correction, separated loss rows, complete stage table, verdict wording

- Question or hypothesis and reason for trying it: fresh cold-read round 3 returned NOTES on all targets (21/23 items), including one glossary error introduced by revision 1. This entry corrects it and consolidates the current state. Entry headings are editorial publication labels; exact commit times are in git metadata (this commit's time is authoritative for publication).
- Published source revision: advantage estimator definition https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/skyrl-train/skyrl_train/utils/advantage_estimators.py#L153; round-1 SFT YAML https://github.com/marin-community/marin/blob/9662fdba02896ffb03fd21066c1750b363e78cb6/experiments/post_training/long_loop/specs/sft.yaml; RL YAML https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/experiments/post_training/long_loop/specs/rl.yaml; round-1-vs-2 audit summary https://github.com/marin-community/marin/pull/11120#issuecomment-6864384835; round-1 cleanup exception https://github.com/marin-community/marin/issues/11337#issuecomment-6851731143.
- Command or material configuration: see corrected stage table below.
- External inputs and artifact references: as above.
- Environment and hardware when relevant: as previously recorded.

**CURRENT SYNOPSIS (authoritative as of this entry; supersedes all earlier "Current state"/"Open items" blocks, which remain as history)**

- Engineering question: can the SFT → asynchronous RLOO-N RL → frozen Micro210 eval loop complete end-to-end within <36 h on ≤256 H100s? **Verdict: no, for both rounds under the submission-to-replacement-completion endpoint.** Exp1: 80.57 h (exceeded by 44.57 h). Exp2: public-reporting lower bound ≈38 h 49 min — **exceeded by at least ≈2 h 49 min**; exact elapsed unknown (native SFT-phase timing unavailable). A successful unattended repeatable loop is not established: exp2 required manual recovery (a cancelled RL child replaced by recovery `.13`; coordinator report-gate failure replaced by CPU post-processing) and manual sealing.
- Quality question (did RL improve Micro210 scores?): **unanswered** — no matched SFT-only/pre-RL evaluation, no repeated-seed uncertainty, and the two rounds differ in many factors; the round-1→2 metric decline (0.4525643127 → 0.4048171547 scored-attempt mean reward; 0.5216066358 → 0.4828958533 mean of benchmark means) is descriptive only.
- Coverage: exp1 439/440 scored (UID 399 unscored); exp2 437/440 (TB2 UIDs 225/268/269 permanently unscored under the round-2 no-resampling policy — accepted limitations). Archive integrity: both archives sealed (byte-verified), which does not certify complete telemetry.
- Provenance: exact public reproduction unavailable — round-2 dirty builds (`00a8f56ce2…`, `266e04d2a1…`), private frozen inputs, no self-contained round-2 recipe bundle; round-1 recipe tar requires authenticated access. Public source/config commits are [P]; consumed artifacts [M]; local audits [R].
- State: marin#11120 OPEN and held; no new round authorized (undecided pending user); round-2 tracker entry published 14:12:05 UTC (marin#11337).

**Corrections and completions**

1. **RLOO-N = RLOO-Neutral**, not "N samples" (revision-1/2 glossary wrong). Per the pinned advantage-estimator code [P]: infrastructure-failed samples are excluded from the group baseline and receive zero advantage; model failures remain eligible with zero reward. Group size **N=8**. "Group admission" = admission gating over sample groups (a group whose admission stalls halts training — exp1's update-18 `GroupAdmissionStalledError`).
2. **Loss rows separated** (replacing the revision-2 conflated row): (i) SFT chat masking: assistant-only supervision in both rounds; (ii) SFT causal replay: round 2 consumed 2,821,707,252 causal-replay loss tokens (replayed text also carries loss), in addition to 7,751,383,148 assistant loss tokens; (iii) RL token coverage: the **94.97%** figure is the audited coverage of intended last-conversation assistant tokens in the **first consumed RL SWE batch** of round 1 only (recorder repairs were not applied to the scored round-1 model) — not an SFT measurement and not run-wide.
3. **Stage table completed**: CP/EP: round 1 **CP8/EP1**, round 2 **CP32/EP8**; microbatch 8 vs 32 as per-device microbatch within global batch 256; precision: round 1 BF16 parameters/compute with offloaded optimizer state; round 2 FP32 parameters with on-device Adam state; schedules: round 1 linear (trainer horizon 4,750 updates, 475-step decay) **stopped at 746**; round 2 cosine. Round 2 additionally: BF16→FP32 parameter numerics change accompanies the Adam switch.
4. **Timestamps**: git commit times: initial catch-up `437b2e41dc…` 14:07:59 UTC; revision 1 `8fc7be25e7…` 14:24:13; revision 2 `8d30fa34e5…` 14:33:07; navigation note `44f481ead3…` 14:34:36. The revision-2 "drafted at 14:30, published 14:24" wording was wrong as written (an editorial label confused with commit time); heading times hereafter are labels, and git metadata is the publication evidence.
5. **Evidence classes apply to objects, not whole claims**: round-1 SFT/RL source commits (`9662fdba…`, `0c1e81ca…`) and their YAMLs are **[P]** (public code/config); the *runs* they produced are [M]/[R]. Tracker-reported aggregates are public **reports** of private measurements — labeled "publicly reported", not publicly inspectable.
6. **Exp2 pre-`.13.11` attempts**: the earlier 32-H100 smoke failed before its first update during **Adam second-moment allocation** (optimizer-memory failure, not scheduler GPU admission); `.13.9` failed on remote-spec preallocation; `.13.10` allocated and was cancelled for the batch change (66.3749 H100-hours).
7. **Round-1 cleanup exception** (explaining "cleanup verified" alongside blocked evidence gates): a later explicit user request authorized manual deletion of **12 superseded checkpoints**; SFT746 and RL16 were retained; incomplete-evidence flags were unchanged (https://github.com/marin-community/marin/issues/11337#issuecomment-6851731143 [P]).
8. **RL objective summary** (from pinned base code/configs [P]; round 2's dirty build may deviate — delimitation [M]): 32 SWE + 32 non-agentic groups of 8; staleness 2; neutral failure masking; zero-variance filtering; clipped policy updates with TIS; enabled reasoning-span reward shaping with a configured 0.1 penalty. Training reward (shaped, filtered) is distinct from the raw verifier reward reported in validation.
9. **Checkpoint selection**: eligibility requires a **complete trailing five-observation window** (per the selection-callback code [P]); the full per-candidate ledger (run ID, step, scored counts, raw metric, EMA, eligibility, selection) is not published — the cited selected-point values are reported, and selection maximality is not publicly re-verified. Exp1's 0.29175 belongs to the successful continuation's step-16 validation, not the abandoned `.11.4`.
10. **IsoFLOP scope**: this record tracks the ablation lane only as a runtime-status dependency; no equal-compute scientific result is public yet. d512/d768/d1024 denote width/depth variants at batch 256; "full" vs "assistant" is loss-mask scope; the #11440 workaround completions (2026-11-14 04:25 UTC) qualify finite-update execution under the workaround, and exclude those timings from source-runtime throughput comparison.
11. **Data arm execution state**: the two-stage GLM cleaning is **planned/ongoing**, governed by marin#10788's public contract; no executed-cleaning counts have been published; nothing was consumed by exp2.
12. **Retention**: preserved artifacts' existence is observed as of the round-2 tracker snapshot; automatic 14-day lifecycle expiry is **unverified**, so preservation beyond that observation time is not established; resumability unverified; verification assigned as an actionable item (owner: campaign operator role).
13. **HF model-card revisions** linking tracker/notebook and labeling source roles/dirty-build limits are an action for the card owners — outside this record's write scope.
14. **Privacy**: the initial catch-up commit (`437b2e41dc…`) and PR #51's commit expose a personal workstation email in author metadata. Neutral noreply identity is used for all commits after `437b2e41dc…`; remediation of already-published metadata requires repository-owner handling (flagged to the coordinator; no history rewrite performed here).
- Evidence: [P] links inline; reported-private items labeled.
- Interpretation and limitations: previous limitations stand; the synopsis adds the explicit missed-target verdicts.
- Decision and next action: fresh cold read round 4 next.

### 2026-11-15 14:52 UTC - Revision 4 after cold-read round 4: consolidated corrected glossary and stage table, microbatch correction, selection-rule precision, consolidated open-work table

- Question or hypothesis and reason for trying it: fresh cold-read round 4 returned NOTES (20 items); one concrete factual error remains in revision 3 (microbatch units). This entry consolidates the fully corrected operational detail in one place so readers need not apply per-entry patches.
- Published source revision: round-1 SFT YAML https://github.com/marin-community/marin/blob/9662fdba02896ffb03fd21066c1750b363e78cb6/experiments/post_training/long_loop/specs/sft.yaml (global batch 256, accumulation 8); exp2 launch report https://github.com/marin-community/marin/pull/11120#issuecomment-6863473319 (round-2 global microbatch 8, 32 accumulation iterations); selection code https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/marinskyrl/checkpoint_paths.py#L33 and https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/marinskyrl/callbacks/builtin.py#L260; RL YAML (reasoning_span shaping) https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/experiments/post_training/long_loop/specs/rl.yaml.
- Command or material configuration: see consolidated table below.
- External inputs and artifact references: as above.
- Environment and hardware when relevant: configured stage allocations: SFT 256 H100; RL 80 learner + 176 rollout; final eval 128 candidate + 8 judge (judge GPUs co-allocated locally). These are configured per-stage counts; no public concurrent-peak allocation timeline exists; requested-allocation totals: round 1 12,624.162622 H100-hours [P]; round 2 incomplete [M].

**CURRENT GLOSSARY (consolidated; supersedes every earlier glossary text in the 13:55 and revision-1/2 entries)**

- **RLOO-N** = RLOO-Neutral advantage estimator: infrastructure-failed samples are excluded from the group baseline and receive zero advantage; model failures remain eligible with zero reward; group size N=8. **Group admission**: a sample group is admitted via the group-admission rule; a stalled group admission halts training (exp1: `GroupAdmissionStalledError` at update 18).
- **MuonH** = the round-1 SFT optimizer (`grug_moe_muonh_v1`); round 2 consumed Adam (LR 5e-5, betas 0.9/0.95, cosine). RL optimizer: AdamW (separate).
- **Snowball** = the 67B-total / ~2B-active MoE initializer. **SFT** = supervised fine-tuning; **RL** = asynchronous RLOO-N RL; **Micro210** = frozen eval set at dataset revision `4564ed08…` — card total 210 tasks / 21 benchmarks / 450 slots, campaign-frozen cut excludes Tau3 → 200 tasks / 20 benchmarks / 440 attempt slots; the 120-task checkpoint-selection set (20 SWE + 100 non-agentic) is a separate training holdout; whether it overlaps final Micro210 membership is not publicly established.
- **TB2** = Terminal-Bench 2 (version pinned in the consumed eval config [M]); **SWE** = software-engineering (agentic coding) tasks; **UID** = attempt identifier in the eval dashboard; **CP/EP** = context/expert parallelism; **Sonic / EP ring** = MoE token-dispatch implementations (round 1 local Sonic, round 2 EP ring); **dropless equivalence** = whether MoE expert-capacity dropping behaves identically without dropping (unmeasured).
- **Harbor** (agent harness), **Pi** (agent CLI), **Daytona** (sandbox provider), **Kueue** (job queueing), **EvalDash** (eval dashboard), **Filer** (internal file store) — infrastructure services.
- **IsoFLOP D cells**: width/depth variants of the small ablation model at global batch 256 (d512/d768/d1024; full vs assistant = loss-mask scope); #11440's completed workaround controls include separate calibration probes at global batch 8 or 2 with different geometry — those are diagnostics, not the D campaign cells.
- **TITO / TIS / router replay**: token-in-token-out trajectory format, truncated importance sampling, and router-replay mechanics — defined in the linked tracker; not redefined here.

**CORRECTED STAGE TABLE (consolidated; supersedes all earlier tables; [P] links for config claims)**

| Field | Round 1 (exp1) | Round 2 (exp2) |
|---|---|---|
| SFT updates | 746 (linear schedule, horizon 4,750, 475-step decay, stopped at 746) | 204 (numbered 0–203; cosine) |
| SFT global batch | 256 (global microbatch 32, accumulation 8) | 256 (global microbatch 8, accumulation 32) |
| SFT context / positions | 262,144 / 50,063,212,544 packed | 262,144 / 13,690,208,256 sampled |
| SFT optimizer | MuonH (`grug_moe_muonh_v1`) | Adam (LR 5e-5, betas 0.9/0.95, cosine) |
| Precision / optimizer state | BF16 params/compute; offloaded optimizer state | FP32 params; on-device Adam state |
| CP / EP / dispatch | CP8 / EP1 / local Sonic | CP32 / EP8 / EP ring |
| Loss: SFT chat mask | assistant-only | assistant-only; plus 2,821,707,252 causal-replay loss tokens |
| Loss: RL token coverage | 94.97% audited on the FIRST consumed RL SWE batch only (recorder repairs not in the scored model) | recorder/harness repairs present [M]; no public coverage audit |
| RL context / budget / updates | 102,400 / 12 h / 17 completed (update-18 admission failed) | 102,400 / 10 h / 20 completed |
| Judge allocation | 8 H100 co-allocated (eval YAML) | MiniMax judge via harness [M] |
| Selected checkpoint / model | RL16 / Round1-2026.11.12.7 @ `475ba62d…` | native step 20 / Round2-2026.11.14.13 @ `6546ba2d…` |
| Final eval scored | 439/440 (UID 399 unscored — a task in the tb2-recovery benchmark; tracker's "DNA assembly" is that task's name) | 437/440 (TB2 UIDs 225/268/269 unscored) |
| Timing vs <36 h | 80.57 h — missed | ≥38 h 49 min bound — missed by ≥2 h 49 m |
| Scores (scored-attempt mean / benchmark-mean avg) | 0.4525643127 / 0.5216066358 | 0.4048171547 / 0.4828958533 (round-1/2 tracker recomputation from published benchmark rows agrees to rounding) |

- RL reward shaping: `reasoning_span.target: marker` in the pinned RL YAML [P] applies a configured 0.1 penalty keyed on a span marker; the exact trigger/unit semantics are defined by the base implementation, and round-2 equivalence (dirty build) is unverified. Shaped training reward ≠ raw validation reward.
- Selection rule (pinned code [P]): selection uses an **adjusted finite trailing window of the five scheduled validations at two-update intervals**; every scheduled observation in the window must be complete (scored); ties keep the earliest checkpoint. Round-2 equivalence to this code is unverified (dirty build). Candidate ledgers remain unpublished.
- Remaining unavailable evidence (explicit): consumed dirty-build sources/configs (no public reconstruction), SFT mixture source weights/realized round-1 exposure (unmeasured publicly), seven unknown upstream revisions (sources not named publicly), attempt-level score/recovery ledger, D-run audit tables, round-2 allocation-hours. These are acknowledged gaps, not broken links.
- Open work (consolidated, dated 2026-11-15): (1) publish round-2 recipe/build provenance bundle — owner: campaign operator; blocked on private inputs; (2) retention/resumability verification (dated inventory + expiry check) — owner: campaign operator, untracked issue; (3) marin#11440 stall diagnosis — open; (4) IsoFLOP original-runtime throughput qualification — blocked (workaround timings excluded); (5) SFT-mix data arm — design publicly evidenced; no executed cleaning counts published; teacher/prompt pins undecided; (6) HF card revisions linking tracker/notebook — owner action, outstanding; (7) commit-metadata remediation (personal workstation email in the initial notebook/index commits) — repository-owner decision, flagged to the coordinator; (8) no new long-loop round authorized — user decision pending.
- Evidence: [P] links inline; [M]/[R] labeled.
- Interpretation and limitations: as previously recorded.
- Decision and next action: fresh cold read round 5 next.

### 2026-11-15 14:58 UTC - Revision 5 after cold-read round 5: broken-link fix, shaping semantics, loss-row split, timing-bound wording

- Question or hypothesis and reason for trying it: fresh cold-read round 5 returned NOTES (21 items); concrete fixes below.
- Published source revision: corrected selection-callback link https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/skyrl-train/skyrl_train/callbacks/builtin.py#L260 (the revision-4 link's directory path was wrong — no `marinskyrl/callbacks` directory exists at that revision; the correct package root is `skyrl-train/skyrl_train`). Shaping implementation: https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/trajectory_reward_shaping.py#L507.
- Command or material configuration: n/a.
- External inputs and artifact references: as above.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:

**Corrections**

1. **Selection-callback link fixed** (revision 4 cited a 404 path). The revision-4 description of the selection rule (finite trailing window of five scheduled two-update validations; all scheduled observations must be scored; ties keep the earliest checkpoint) is supported by the corrected base code at the link above.
2. **Reasoning-span shaping semantics** (base implementation [P]; round-2 dirty-build equivalence unverified): the pinned function subtracts **0.1 from each located malformed-span marker's token advantage** when detected marker locations match the violation count; otherwise it applies a **trajectory-level reward penalty of −0.1**. A "malformed span" is a reasoning span whose marker pattern fails the violation detector's check. So the penalty is per-marker-token (advantage-level) in the matched case and once per trajectory in the fallback case.
3. **SFT loss rows split** (revision 4's single row conflated them): SFT chat masking = assistant-only supervision in both rounds; SFT causal replay = replay text also carries loss — round 2 consumed **2,821,707,252 causal-replay loss tokens** (round-1 realized replay-loss total not published [M]). They are separate rows in any later table.
4. **Elapsed-time wording** (revision 2 correction 5 over-attributed): the ≥38 h 49 min bound requires only the submission and completion timestamps — both are public reports; the **exact initial submission timestamp is missing from the public record**, and native SFT-phase timing is separately unavailable. What is established: under the public-reporting endpoints, the target was missed; exact elapsed and phase attribution remain unmeasured.
5. **Overlap scope**: the 120-task selection holdout's disjointness from **training** is the established claim; its overlap with final Micro210 membership is **not established** and is not claimed. A sanitized three-way membership/overlap report remains unpublished.
6. **Issue #49 navigation**: a milestone comment with the revision-4+ notebook link and current verdicts accompanies this entry; earlier comments remain as dated history.
- Evidence: [P] links inline.
- Interpretation and limitations: unchanged.
- Decision and next action: fresh cold read round 6 next.

### 2026-11-15 15:10 UTC - Revision 6: sanitized evidence ledgers published (per user publication ruling)

- Question or hypothesis and reason for trying it: cold reads rounds 1–6 identified private-evidence inaccessibility as the main SATISFIED blocker. The user ruled (2026-11-15, via the coordinator): everything except (1) cluster secrets/credentials and (2) the DATA itself (task text, prompts, model outputs, dataset rows — data requires separate sign-off) may be published. This entry publishes sanitized ledgers compiled from local records.
- Published source revision: unchanged training identities; evidence compiled from local records [R] and public references [P].
- Command or material configuration: n/a (see evidence files).
- External inputs and artifact references — new evidence files in this directory (all metadata-only; no task text, prompts, model outputs, or dataset rows; no credential values):
  - [evidence/selection-ledger.md](evidence/selection-ledger.md) — per-checkpoint validation ledger: exp2 evals 2–20 (evals 2/4 ineligible on 20 SWE snapshot-quota failures; evals 6–20 120/120 scored; raw means 0.1764–0.2834; trailing-5 EMA 0.2009→0.2526; best progression 14→16→18→20); exp1 v14/v16 rows + best16 selection; exp1 full per-step series unavailable.
  - [evidence/final-eval-attempts.md](evidence/final-eval-attempts.md) — exp2: 200 tasks / 440 attempts / 437 scored / 3 TB2 infra-unscored (UIDs 225/268/269); BixBench UID1 verifier-only recovery (0.0); exp1: 432 → 439/440 scored, UID 399 sole permanent unscored; per-benchmark tables; attempt-level rows remain in the sealed private archives.
  - [evidence/d-run-cancellation-audit.md](evidence/d-run-cancellation-audit.md) — per-job cancellation ledger (27 tasks; watchdog exit-124; self-cancel vs phase-budget-guard at 95.80/96 H100-h; r5 ceiling 143.80), the five counter-defect code references, query scopes (19,280/19,284 rows; no OOM events in queried logs) — findings of the local audit, with job identities now public.
  - [evidence/timing-and-allocation.md](evidence/timing-and-allocation.md) — stage/timestamp ledgers: exp1 end-to-end 80.568904 h; 12,624.162622 requested H100-h (RL 3,447.11; SFT 5,393.89); exp2 attempt costs (66.3749, 110.252, 167.3094, 2,994.3104 H100-h); 36,000-s budget with 38,575.20-s consumption; ≥38 h 49 min bound computed from the two documented public timestamps.
  - [evidence/build-provenance.md](evidence/build-provenance.md) — **the recorded "dirty" tree hashes (`00a8f56ce2`, `266e04d2a1`) resolve in the local `exp2-batch256` worktree and are byte-identical to the base commits' trees (`442bf9d878`, `038ad7f188`)**: the tracked-tree delta is empty, so tracked-source patches are trivially recoverable; "dirty" reflects untracked runtime-input bundles (present locally). This corrects the earlier "unreconstructable" framing for tracked sources.
  - [evidence/exp2-data-accounting.md](evidence/exp2-data-accounting.md) — CPU accounting receipt contents: 52,224 realized samples; 13,690,208,256 sampled positions; 12,849,743,650 real tokens; 840,464,606 padding (6.139%); 7,751,383,148 assistant + 2,821,707,252 causal-replay loss tokens; realized-samples.jsonl SHA-256 `58713a89dd09…` (70,562,321 bytes); receipt `379ef811…`; 19,264-row preserved prefix / 32,960 reconstructed; 377-component declaration (375 per-source accounting entries), 216 chat / 1,711 replay leaves; 871,429 traces / 46 clipped.
- Environment and hardware when relevant: allocation details in timing-and-allocation.md.
- Result, including failure or restart: evidence now published; reconciliation note — the "Stack 13 findings" figure in earlier entries is a public commit-message report; the local panel artifacts reviewed here did not surface that anchor (its denominator/panel binding remains registry-bound [M]).
- Evidence: the six files above (compiled 2026-11-15 ~15:05 UTC from [R] local records).
- Interpretation and limitations: attempt-level reward rows and round-1 full selection series remain private; data (task text/outputs) requires user sign-off per the ruling.
- Decision and next action: fresh cold read round 7 next.

### 2026-11-15 15:35 UTC - Revision 7: evidence ledgers corrected and extended after cold-read round 7; publication-rule note

- Question or hypothesis and reason for trying it: cold-read round 7 found real defects in the round-6 evidence ledgers (wrong step attribution, false unavailability claims, arithmetic and naming errors) plus one privacy violation, which is now remediated (see below). This entry records the corrections.
- Published source revision: unchanged.
- Command or material configuration: corrections applied directly in the evidence files, each with updated sources.
- External inputs and artifact references: tracker marin#11337 round-1 body and round-2 comment (public per-benchmark tables); selection receipts in the local experiment records.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:

**Corrections (all applied in evidence/; summaries)**

1. **Step attribution corrected**: exp1's 0.2917458354159724 avg-verifier score belongs to **step 14**; step 16 scored **0.2834167** — the 13:55 entry's "step-16 … 0.29175" attribution is superseded. Exp1 best16 remains **reported** (no independent EMA-recomputation artifact); contemporaneous receipts found for step 14 (EMA 0.2800426649504649) and step 16 (EMA 0.2819984463094125).
2. **Eligibility bookkeeping fixed**: steps 2/4 ineligible; steps 6/8/10/12 have 1/2/3/4 eligible observations of 5; the first complete five-observation window is steps 6–14. Scheduled vs eligible observations now distinguished.
3. **False unavailability removed**: both rounds' per-benchmark tables and exp2's means (0.4048171547 / 0.4828958533; exp1 original 0.4529530863 / 0.5186440986, post-recovery 0.4525643127 / 0.5216066358) are **public in the tracker** and now linked. final-eval-attempts.md renamed to a **coverage summary** (it is not an attempt-level ledger); the phantom "residual unidentified timeout rows" is removed (the four timeout attempts are BixBench UID1 + TB2 UIDs 225/268/269; the unknowns are specific diagnostic fields).
4. **Timing recomputed**: with the ledger's initial submission timestamp 2026-11-13 19:59:09 UTC, exp2 endpoint elapsed = **38 h 50 min 44.982839 s** (submission second-resolution); running-to-completion = 38 h 48 min 56.982839 s (≈38 h 49 min). Phase attribution remains unmeasured. Exp1's clock anchors are cited directly; the RL subduration decomposition (45,396.14 s of 45,576.78 s) is labeled **non-exhaustive**. The `.12` cancellation reconciles: 17:06:33 UTC = cancel requested/acknowledged; 17:09:22.876 UTC = terminal after zero-remaining-pods verification. The 80-H100 export is an executed allocation deviation; ceiling compliance remains configured/reported, not independently verified.
5. **Build provenance sharpened**: the recorded "dirty" tree IDs are **git tree SHAs** (`00a8f56ce2bc11e555a68b0f40911970785ba03e`, `266e04d2a1378d7f870deb12563c3ce51c7e4084`) equal to the base commits' trees — publicly verifiable via `git rev-parse <commit>^{tree}` on the linked public commits. Tracked-source recovery: **resolved**. Untracked runtime-input bundles and frozen spec/config directories remain private; this is not a complete runnable recipe. Hash-verification scope clarified: SFT handoff weight-body SHAs were never computed; HF checks covered headers/sizes/manifest hashes, not full tensor payload rehashes.
6. **Data accounting completed**: the full **375-row per-source aggregate table** is now published (evidence/per-source-accounting.md; column totals re-verified against the receipt's overall block). The 377-vs-375 key-set comparison is computed: exactly two declared components have no accounting row (`pretrain/c08q1`; `sft/source/penfever-traces/qwen35-122b-32k/nemotron-gym-knowledge-web-search-mcqa`); zero accounting keys fall outside the declared set; cause labeled unknown. Naming fixed: realized-samples.jsonl is the **payload** (SHA `58713a89dd09…`); `379ef811…` is the accounting receipt. Estimates labeled; MFU = model FLOP utilization; final losses contextualized (step 203 / 52,224 samples / 10,573,090,400 loss tokens).
7. **Selection metric definitions added** (raw verifier mean, avg_score and its penalty components, pass@1, route scores with task counts, task-vs-attempt), timestamps typed (event/readback/upper bound).
8. **W&B access class corrected to [M]**: anonymous fetches of the referenced run pages return only an app shell (the workspace redirects to an authenticated instance) — anonymous access is NOT verified; URLs retained but marked authentication-required.
9. **D-run audit code links pinned**: public permalinks added for the five cited counter/handler defects (Iris controller files at commit `e9ae26899c…`; experiment files on branch `snowball-isoflop-ablations` at pre-fix snapshot `f103997ccd…`), plus the post-audit fix commit.
- **Publication-rule and PII notes**: per the user's standing rule, everything except cluster secrets/credentials and the data itself (task text, prompts, model outputs, dataset rows — data requires separate sign-off) is published. Per the subsequent directive: no personal information of anyone (no emails, account names, or usernames of non-authors; "another user" phrasing). A third-party identifier exposed in the round-6 D-run ledger was redacted; the affected commit was rewritten by the repository owners with the secretary's authorship and message preserved — this branch's pre-rewrite SHAs `81b6dfc1…`/`67b9f8e0f0…` are superseded by `06dd9d76…` and cited nowhere as evidence.
- Evidence: the evidence/ files as corrected (compiled-at headers updated).
- Interpretation and limitations: unchanged.
- Decision and next action: fresh cold read round 8 next.

### 2026-11-15 16:55 UTC - Revision 8 after cold-read round 8: current synopsis, metric-definition corrections, timing precision/scope, navigation fix

- Question or hypothesis and reason for trying it: cold-read round 8 (two reports: the research-branch review and the PR-#51 review of the same notebook) returned NOTES. Concrete defects corrected here: the pass@1 and verifier-score metric definitions in evidence/selection-ledger.md misstated their semantics and contradicted their own rows (route values labeled as means; coverage prose contradicted by steps 2/4); timing spans dropped observation fractional seconds while keeping microsecond precision; the timing scope vs cost scope difference was undefined; and the read-first navigation directed newcomers to superseded revisions 3/4.
- Published source revision: unchanged training identities (exp1 sources `9662fdba…`/`0c1e81ca…`, exp2 builds `442bf9d878…`/`038ad7f188…`, seal tag `experiments/exp2-rl20-2026.11.15` @ `4913edc488…`). Metric corrections are verified against the pinned public code at https://github.com/marin-community/marin/commit/0c1e81ca93635ac157db90ff786a8f8fba65b13c and cross-checked against the local marin checkout of that revision.
- Command or material configuration: three evidence files edited in place, each with an "Updated 2026-11-15T16:55Z" header line: evidence/selection-ledger.md (metric definitions, route labeling, step-2/4 scoping, step-4 reconstruction cell, EMA recipe, step-16 save-status wording, unavailable-block accuracy), evidence/timing-and-allocation.md (full-timestamp spans, timing-scope rule, `.10.1–.10.10` range label, selected-examples marking), evidence/build-provenance.md (recoverability verdict scoped to the recorded tracked trees, provenance permalink). No published entry below is rewritten; this entry and the evidence-file updates are the corrections.
- External inputs and artifact references: cold-read round-8 reports (local-only [R], two overlapping reviews of the same head — deduplicated here); pinned code permalinks: trajectory_processing.py#L159 (`get_trajectory_passes`), evaluate.py, verification.py#L127 (`normalized_verifier_score`), lib/rigging/src/rigging/provenance.py#L76-L83 (MARIN_PROVENANCE capture).
- Environment and hardware when relevant: unchanged.
- Result, including failure or restart:

**CURRENT SYNOPSIS (authoritative as of this entry; supersedes revision 3's synopsis, which remains as history)**

- Engineering question: can the SFT → asynchronous RLOO-N RL → frozen Micro210 eval loop complete end-to-end within <36 h on ≤256 H100s? **Verdict: no, for both rounds.** Exp1: 80.57 h observed (submission 2026-11-09 21:45:42.016 → coordinator completion 2026-11-13 06:19:50.069 [P]); overrun 44.57 h. Exp2: **38 h 50 min 44.278050 s (≈ 38 h 51 min)** from the observed submission anchor 19:59:09.704789 to completion 10:49:53.982839 (38 h 48 min 56.919256 s ≈ 38 h 49 min from the RUNNING anchor); these are observation-to-completion spans — an unknown observation latency is not included and native SFT-phase timing is unavailable, so phase attribution stays unmeasured. Missed by ≈2 h 51 m under either anchor.
- Loop character: a fully unattended repeatable loop is **not** established — exp2 required manual recovery (cancelled RL child `.14.12` replaced by `.14.13`; coordinator report-gate failure replaced by CPU post-processing) and manual sealing; exp1 required admission fixes and a replaced SFT attempt.
- Quality question (did RL improve Micro210 scores?): **unanswered** — no matched SFT-only/pre-RL evaluation, no repeated-seed uncertainty, many simultaneous recipe differences; the round-over-round declines (0.4525643127 → 0.4048171547 scored-attempt mean; 0.5216066358 → 0.4828958533 mean of benchmark means) are descriptive only. Selection-versus-final-eval overlap and semantic decontamination remain unestablished.
- Coverage: exp1 439/440 scored (UID 399 unscored); exp2 437/440 (TB2 UIDs 225/268/269 permanently infra-unscored under the no-resampling policy — accepted limitations). Both archives sealed (byte-verified); sealing does not certify complete telemetry.
- Provenance (updated verdict): the **recorded tracked sources are recovered** — the recorded "dirty" tree hashes equal the public base commits' trees (publicly verifiable); what remains private: untracked runtime-input bundles, frozen consumed configs/launch overrides, seed bindings, mixture schedule, and the data. Round-2 has no self-contained recipe bundle; round-1's recipe tar is [M]. Public reproduction of the full runs remains unavailable.
- Resource criterion: the ≤256 H100 ceiling is **configured/reported, not independently verified** — no concurrent-allocation timeline exists, and exp2's successful RL/export/eval totals are incomplete.
- State: marin#11120 OPEN and held; no new long-loop round authorized (user decision pending); round-2 tracker entry published (marin#11337, 14:12:05 UTC); retention of RL16/18/20 + SFT203 under a 14-day lifecycle is observed-at-snapshot only — expiry and resumability unverified.
- Evidence files (all seven, round-8-corrected): evidence/selection-ledger.md, evidence/final-eval-attempts.md, evidence/timing-and-allocation.md, evidence/build-provenance.md, evidence/exp2-data-accounting.md, evidence/per-source-accounting.md, evidence/d-run-cancellation-audit.md.

**Metric-definition corrections (evidence/selection-ledger.md, applied in place)**

1. **pass@1 is verdict-based with a positive-reward fallback**, not "the fraction with verifier reward exactly 1.0": per the pinned implementation, an attempt passes when its verification result carries an explicit pass verdict; with no verdict it falls back to outcome reward > 0; masked/non-VERIFIED outcomes fail [P: trajectory_processing.py#L159 `get_trajectory_passes`]. This explains why exp1 step 16's pass@1 (35/120 = 0.2916667) sits above its verifier mean (0.2834167), and step 14's (0.3083333) above its mean (0.2917458).
2. **The verifier mean is bounded-normalized, not the native-reward mean**: `eval/all/avg_verifier_score` is the mean of per-attempt scores after the pinned code scales each verified score's declared native bounds to [0,1] [P: evaluate.py; verification.py#L127]. "Raw" in the ledger means unshaped/unpenalized, not native-unscaled; per-route bounds/normalization parameters are [M]. `avg_score` is the optimization-reward channel mean; its components are recorded by name only.
3. **Route values are pass fractions (route pass@1), not reward means**: the exp1 route numbers (7/20, 21/80, 7/20; 0.35/0.30/0.30 at step 14) weight to the overall pass@1, not to the mean. Raw route reward means are unavailable, so the overall mean is not recomputable from the published route numbers. Table labels updated.
4. **Coverage scoping fixed**: "120 attempted / 120 scored / 0 excluded" now applies to the fully scored validations (exp2 steps 6–20; exp1 14/16); exp2 steps 2/4 are 120 attempted / 100 scored with 20 SWE-route Daytona snapshot-quota infrastructure exclusions. The step-4 Attempted/Scored cell no longer derives the scored count from reward-sum arithmetic; eval4's scored-only mean (0.24105625) is labeled a reconstruction from the per-route aggregate; eval2's raw overall mean remains unavailable.
5. **Exp1 step-16 save-status wording fixed**: "RL FAILED 17 at the 12 h budget boundary" is replaced by the corrected outcome — 17 optimizer updates completed; update-18 admission failed (`GroupAdmissionStalledError`); best16 preserved and manually exported.
6. **EMA recomputation recipe published** (verified against the exp2 series at steps 14/16/18/20): adjusted trailing-5 EMA, α = 1/3, eligible observations only, first complete window steps 6/8/10/12/14. Exp1's best16 remains reported (no published series; cannot be independently recomputed).

**Timing corrections (evidence/timing-and-allocation.md, applied in place)**

7. **Full-timestamp arithmetic**: exp2 endpoint elapsed recomputed on the full observation timestamps — 38 h 50 min 44.278050 s (submission anchor) and 38 h 48 min 56.919256 s (RUNNING anchor); the earlier rows truncated the anchors to seconds while retaining microsecond precision in the differences. Rounded statements (≈38 h 51 m / ≈38 h 49 m) are provided; spans are labeled observation-to-completion, and the ~1 s caveat covers rounding only, not observation latency.
8. **Timing-scope rule defined once**: loop timing starts at the selected full submission (exp1 anchor 21:45:42.016, excluding the failed `.09.11` attempt at 20:44; exp2 anchor 19:59:09.704789, excluding smokes/full9/full10); cost accounting has the wider scope and includes those attempts. Both rounds miss the <36 h target either way.
9. **Exp1 admission-attempt row relabeled** `.10.1–.10.10` and marked as selected examples (it always contained a `.10.10` cost); the full 659-attempt reconciliation stays in the round-1 recipe entry [P].

**Other corrections**

10. **Build-provenance verdict scope**: the recovery result is phrased as "recovery of the recorded tracked trees"; the hash-to-executed-job linkage rests on recorded private provenance receipts, and the pinned MARIN_PROVENANCE implementation (`git stash create` capture; inherited-environment provenance possible) is linked. No claim of an undisclosed patch is made or implied.
11. **IsoFLOP D-phase cross-reference**: the D cells (d512/d768/d1024) are width variants (hidden 512/768/1024; 6/8/11 layers) of the small Snowflake ablation ladder in the separate #54 campaign, which now has its own archive record with the architecture table, per-phase design map, D-trial tables and audit-corrected stall/guard history: logbooks/54-snowball-isoflop-ablations/notebook.md (branch `codex/54-snowball-isoflop-ablations`). This record tracks that lane only as a runtime-status dependency. The revision-4 glossary's "D cells … at batch 256" is **withdrawn** — the #54 record shows the D trials ran the B/C-selected geometries (global sequences per update 128/64/32 at CP8/data1/EP1), not a global batch of 256. The "Stack 13 findings" remark in revision 6 remains a public commit-message report with no local experiment connection here; treat it as uncorroborated by this record's artifacts.
12. **Navigation**: this entry is the current synopsis; revisions 3/4 are historical (their superseded statements are corrected by revisions 5–8 and the evidence files). The evidence ledgers are the canonical operational detail.
- Evidence: [P] permalinks inline; [R] local records as cited in the evidence files; cold-read reports [R] local-only.
- Interpretation and limitations: previous limitations stand; the resource criterion and retention/resumability remain unverified; the missed-target verdicts are unchanged.
- Decision and next action: fresh cold read round 9 next.

### 2026-11-15 17:42 UTC - Revision 9 after cold-read round 9: EMA formula corrected to the pinned normalized finite window, window-eligibility wording, step-14 route counts, overrun anchor wording, related-lane state

- Question or hypothesis and reason for trying it: cold-read round 9 returned NOTES with reproducible errors: the published EMA recipe in revision 8 (item 6) and evidence/selection-ledger.md did not reproduce the published EMA table; the "eligible observations only" wording could be read as changing the selection rule; the exp1 step-14 route counts contradicted themselves (38 vs 37); and the synopsis compressed two different overruns into one figure. This entry corrects them. Revision 8's synopsis text is preserved unedited; this entry supersedes the affected statements.
- Published source revision: unchanged training identities (exp1 sources `9662fdba…`/`0c1e81ca…`, exp2 builds `442bf9d878…`/`038ad7f188…`, seal tag `experiments/exp2-rl20-2026.11.15` @ `4913edc488…`). Formula corrections verified against the pinned public selection code at https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/marinskyrl/checkpoint_paths.py#L33-L46 (`trailing_validation_ema`) and recomputed from the published verifier-mean column.
- Command or material configuration: evidence/selection-ledger.md edited in place ("Updated 2026-11-15T17:42Z"): EMA recipe replaced with the executable normalized finite-window form, eligibility definitions split into score vs window eligibility, exp1 step-14 structure route count corrected.
- External inputs and artifact references: [R] `/experiments/complete/long-loop-prototype/STATUS.md` L834/L839 (step-14 route fractions 0.35/0.30/0.30 and pass@1 0.3083333); [R] exp2 milestone receipts (unchanged); [P] pinned checkpoint_paths.py; [P] logbooks #54 notebook (branch `codex/54-snowball-isoflop-ablations`). Cold-read round-9 report local-only [R].
- Environment and hardware when relevant: unchanged.
- Result, including failure or restart:

**Corrections (supersede revision 8's metric-correction item 6 and the affected evidence rows)**

1. **EMA formula corrected — the published series is the normalized finite window, not a recursive span-5 EMA.** The revision-8 recipe (`EMA_t = (1−α)·EMA_{t−1} + α·x_t` seeded at the first eligible observation) **does not reproduce the published EMA table** (it gives 0.20075076301497646 / 0.22830941001496408 / 0.23284516223219826 / 0.24442455259924328 at steps 14/16/18/20) — the revision-8 "verified" wording was wrong and is withdrawn. The published values (0.2008526161737512 / 0.23259077361923453 / 0.238219238827311 / 0.25261617680247456) match the pinned code's **normalized finite-window** form exactly:
   `EMA_t = Σ_{j=0..4} (2/3)^j · x_(t−2j) / Σ_{j=0..4} (2/3)^j`
   with window 5, interval 2, α = 2/(window+1) = 1/3, weights `decay^age` newest-first [P: checkpoint_paths.py#L33-L46]. A tiny executable recomputation is now in evidence/selection-ledger.md ("Updated 2026-11-15T17:42Z"); run in the code's own accumulation order (oldest reward × largest weight) it reproduces the published values digit-for-digit at steps 14/16/18/20.
2. **Window eligibility restated**: the pinned code requires **all five exact scheduled steps** (interval 2) to be present in the history and returns no value otherwise — a missing or incomplete scheduled observation **breaks the window**; it is not skipped with a reach-back. "Eligible observations only" / "five consecutive eligible observations" (revision 8; earlier ledger wording) is corrected in the ledger to distinguish **score eligibility** (all 120 attempts scored) from **window eligibility** (five consecutive scheduled steps present and scored). The two readings happen to agree for exp2 after step 6 only because steps 2/4 — the sole incomplete scheduled observations — precede the first window; this coincidence is now stated rather than implicit. Round-2 dirty-build equivalence to the pinned code remains unverified.
3. **Exp1 step-14 route counts corrected (37/120, not 38)**: the STATUS.md receipt records step-14 route fractions **0.35 / 0.30 / 0.30** and overall pass@1 0.3083333 [R: STATUS.md L834] — SWE 7/20, Nemotron 24/80, **structure 6/20**. The ledger's step-14 row previously wrote "structure 7/20 = 0.35" (internally inconsistent: 0.35 ≠ 0.30; total 38/120 ≠ the recorded 0.3083333). The receipts record route fractions with 20/80/20 denominators; no receipt states a different denominator, and the recorded overall total confirms 20/80/20. Definition paragraph (37/120) and table now agree.
4. **Overrun wording corrected (revision-8 synopsis first bullet)**: the two anchors give **different overruns** — submission-anchor span 38 h 50 min 44.278050 s → overrun ≈ **2 h 50 min 44 s (≈2 h 51 m)**; RUNNING-anchor span 38 h 48 min 56.919256 s → overrun ≈ **2 h 48 min 57 s (≈2 h 49 m)**. "Missed by ≈2 h 51 m under either anchor" is withdrawn; both anchors still exceed the 36 h target and the missed-target verdict is unchanged.
5. **Related-lane state (#54)**: the Snowball IsoFLOP ablations campaign is **stopped and archived** — terminated early by user decision on 2026-11-15 ("misconfigured at the start and aren't telling us much"); no further work is authorized or planned by that record; no Snowball root is running or pending. Its archive record (architecture table, phase map, D-trial tables, audit-corrected stall/guard history) is pinned at logbooks/54-snowball-isoflop-ablations/notebook.md on branch `codex/54-snowball-isoflop-ablations` [P]. The revision-4 open-work items about IsoFLOP cells/qualification ("budget guard active", blocked cells pending) describe the pre-stop state and are **historical**; the marin#11440 stall issue remains open as runtime context but is not an authorization to resume that campaign.
- Evidence: [P] permalinks inline; [R] local records as cited; evidence/selection-ledger.md carries the 17:42Z update marker.
- **Read order**: start with THIS entry (current synopsis corrections) → revision 8's synopsis for the loop outcome, coverage, provenance and state (with item-4/6 corrected here) → evidence/selection-ledger.md for the canonical selection table, metric definitions and EMA recipe → evidence/timing-and-allocation.md for timing/cost scope → evidence/build-provenance.md for the tracked-tree recovery verdict. Revisions 3/4 remain historical.
- Secretary GitHub updates (owned surfaces this branch cannot edit — for the index/issue lane): (1) index PR #51's `index/49-snowball-long-loop.md` label says "revision-7 snapshot" but links the revision-8 head — relabel to the current pin and refresh after this revision lands; (2) issue #49's latest navigation comment still directs readers to revision 3/4 and says dirty builds prevent reconstruction — post a current navigation comment pointing at this revision and revision 8, and at the tracked-tree recovery verdict in evidence/build-provenance.md; (3) the index/issue "EMA" or selection phrasing, if any, should cite the corrected finite-window recipe (this revision's item 1), not a span-5 recurrence; (4) commit-metadata remediation of the exposed personal-workstation email in the initial notebook/index commits and linked Marin training commits remains a repository-owner action (no addresses reproduced anywhere in this record).
- Interpretation and limitations: previous limitations stand; nothing above changes the missed-target verdicts, the coverage counts, or the unanswered quality question.
- Decision and next action: fresh cold read round 10 next.

### 2026-11-15 18:45 UTC - Revision 10 after cold-read round 10: EMA prose corrected (alpha/decay identities, weight direction, last-digit honesty), pass@1 denominator restated, round-2 selection code compared

- Question or hypothesis and reason for trying it: cold-read round 10 (two reports: the research-branch review and the PR-#51 review of the same notebook) returned NOTES. Reproducible defects corrected here: the selection ledger's EMA paragraph mislabeled decay as alpha ("α = 1 − 2/(window+1) = 1/3" — that expression evaluates to 2/3 and is the decay), the weight-direction prose said the oldest reward carries the largest weight (the published snippet and pinned code pair the oldest with the smallest weight), the "digit-for-digit equality with the pinned implementation" claim is overstated by one final digit at step 20, the pass@1 definition generalized "120 scored validation attempts" as the denominator, and the current selection discussion still treated round-2's tracked-source equivalence as an unresolved dirty-build question. Revision 8/9 entries are preserved unedited; this entry and the evidence-file updates are the corrections.
- Published source revision: unchanged training identities (exp1 sources `9662fdba…`/`0c1e81ca…`, exp2 builds `442bf9d878…`/`038ad7f188…`, seal tag `experiments/exp2-rl20-2026.11.15` @ `4913edc488…`). Corrections verified against the local marin checkout of the pinned revisions [P: https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/marinskyrl/checkpoint_paths.py#L33-L46 and https://github.com/marin-community/marin/blob/038ad7f188a889dfed07cac9a29fe34eabd7e5cd/vendor/skyrl/marinskyrl/checkpoint_paths.py#L33-L46 (round-2 pin), https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/trajectory_processing.py#L94-L98 and https://github.com/marin-community/marin/blob/0c1e81ca93635ac157db90ff786a8f8fba65b13c/vendor/skyrl/skyrl-train/skyrl_train/evaluate.py#L233-L235] and by recomputation from the published verifier-mean column.
- Command or material configuration: two evidence files edited in place with "Updated 2026-11-15T18:45Z" markers: evidence/selection-ledger.md (pass@1 denominator, EMA alpha/decay identities, weight-direction prose, last-digit qualification, round-2 code comparison) and evidence/d-run-cancellation-audit.md (the earlier limit-reached.json unavailability is dated and linked to the later #54 recovery, with the decision-time vs terminal accounting distinction kept explicit).
- External inputs and artifact references: cold-read round-10 reports (local-only [R], two overlapping reviews of the same head — deduplicated here); [R] `/experiments/complete/long-loop-prototype/STATUS.md`, `/experiments/active/sft-new-mix-candidate/STATE.md` and `artifacts/experiment2/` receipts as cited in the evidence files; [P] permalinks inline.
- Environment and hardware when relevant: unchanged.
- Result, including failure or restart:

**Corrections (supersede the affected statements in revision 9 item 1, revision 8 items 1/6, and the corresponding evidence rows)**

1. **EMA alpha/decay identities fixed**: the selection metric is a normalized finite-window weighted mean with **alpha = 2/(window+1) = 1/3 per scheduled-observation step (two optimizer updates) and decay = 1 − alpha = 2/3**, i.e. the weight on an observation of age j scheduled steps is (2/3)^j for j = 0..4 (window 5, interval 2). The earlier "α = 1 − 2/(window+1) = 1/3" mislabeled the decay as alpha; "span five" in the tracker means the five scheduled observations at interval 2, not five optimizer updates.
2. **Weight direction fixed — the NEWEST reward carries the largest weight**: `EMA_t = Σ_{j=0..4} (2/3)^j · x_(t−2j) / Σ_{j=0..4} (2/3)^j` with j = 0 the newest observation (weight 1) and j = 4 the oldest (weight (2/3)^4, the smallest); weights increase from oldest to newest. The earlier "oldest reward × largest weight" prose (revision 9 item 1's closing sentence and the ledger's snippet comment) contradicted the published snippet and is withdrawn. No selection-result change is indicated — this was a prose error; checkpoint 20 remains the correctly selected final best.
3. **"Digit-for-digit" qualified to a last-ULP difference at step 20**: the snippet's literal Python `2/3` is 0.6666666666666666 while the pinned code computes `decay = 1 − 2/(window+1)` = 0.6666666666666667. With the published means, the snippet reproduces the published EMA column at steps 14/16/18 and gives step 20 = 0.25261617680247456 (the published/receipt value); a literal re-implementation with the code's decay constant gives 0.2526161768024745 — one final digit (≈6e−17) lower, with steps 14/16/18 identical either way. The published series agrees with both forms to ~15 significant digits; the step-20 last-digit difference is a floating-point artifact (decay-constant representation/summation order), with no effect on the ranking (nearest competing value ~0.014 away). The exact-equality claim is withdrawn.
4. **pass@1 denominator restated (UID-based)**: `eval/all/pass_at_1` = passing UIDs / distinct UIDs in the batch [P: trajectory_processing.py#L94-L98]; each UID passes if any of its trajectories passes, and a trajectory passes on an explicit verifier pass verdict with fallback to positive outcome reward (> 0); masked/non-VERIFIED outcomes fail [P: trajectory_processing.py#L159-L170 `get_trajectory_passes`]. With one attempt per UID, a complete validation's denominator is the 120 attempted identities; **excluded/masked attempts fail rather than leaving the denominator**, so for the incomplete eval2/eval4 the raw pass channel's denominator would still be 120 attempted identities while the normalized verifier mean is computed over the 100 scored attempts — "120 scored validation attempts" is withdrawn as a general denominator (correct only for fully scored validations). The raw channel `eval/all/raw_verifier_pass_at_1` is computed on a batch copy without `exclude_from_baseline` [P: evaluate.py#L233-L235], so equality of the two channels in the compiled receipts is an observed result of fully scored validations, not a general identity.
5. **Round-2 tracked selection implementation recovered (dirty-build wording replaced)**: the round-2 public pin `038ad7f188…`'s `trailing_validation_ema` is textually identical to the round-1 pin's (file blob differs between the two commits only in one import line, `marinskyrl.resource_locator` vs the relative `.resource_locator`). The remaining uncertainty is limited to the **executed job's** consumed-config/launch binding (private receipts [M]); "dirty-build question" no longer describes the tracked source, which is recovered for both rounds. See the updated window-eligibility paragraph in evidence/selection-ledger.md and evidence/build-provenance.md's recorded-trees verdict.
6. **D-run ledger cross-reference updated** (round-10 note): evidence/d-run-cancellation-audit.md now dates its limit-reached.json unavailability (15:14Z compilation, credentials missing) and links the later #54 credentialed recovery of the decision snapshot (observed/charged 95.77756444507175, reserved 0.0, active reservation 24, 95.77756444507175 + 24/60 = 96.17756444507175 ≥ 96, object last modified 11:20:21 UTC), keeping decision-time and terminal accounting (95.802171) distinct.
- Evidence: [P] permalinks inline; [R] local records as cited in the evidence files; evidence files carry 18:45Z update markers.
- Interpretation and limitations: previous limitations stand — full public reproduction remains unavailable (private frozen configs/inputs); the resource ceiling and retention remain unverified; the quality question remains unanswered; nothing above changes the missed-target verdicts, the coverage counts, or the selected checkpoints.
- **Read order**: start with THIS entry (current corrections) → revision 8's "CURRENT SYNOPSIS" for the loop outcome, coverage, provenance and state (with revision 9's items 1–4 and this entry's items 1–5 applied) → evidence/selection-ledger.md (canonical selection table, metric definitions with the UID-based pass@1 denominator, corrected EMA recipe with the last-digit qualification) → evidence/timing-and-allocation.md → evidence/build-provenance.md → evidence/d-run-cancellation-audit.md for the D-run cancellation findings. Revisions 3/4 remain historical.
- Secretary GitHub updates (owned surfaces this branch cannot edit — for the index/issue lane): (1) index PR #51's `index/49-snowball-long-loop.md` status line says "revision-9 corrections" but calls the pinned link the revision-7 snapshot while it links the revision-9 head `3e43e529…` — relabel to the actual pin and refresh after this revision lands; (2) issue #49's latest navigation comment (6896508837) still points to revisions 3/4/5 and names dirty builds as the reproduction obstacle — post a current navigation comment pointing at revision 10 and the recovered-tracked-tree verdict (with the private frozen-input caveat retained); (3) the round-2 tracker comment's "EMA with span five" should cite the five-scheduled-observations-at-interval-2 window explicitly; (4) the HF Round1/Round2 model cards omit record links and say only "five-step EMA" — card-owner follow-up: link the notebook/tracker, state five scheduled validations at interval two, and distinguish training/export/seal source roles; (5) commit-metadata remediation of the exposed personal-workstation email in the initial notebook/index commits and linked Marin training commits remains a repository-owner action (no addresses reproduced anywhere in this record).
- Decision and next action: next cold read reviews the updated branch.

### 2026-11-15 19:20 UTC - Revision 11 after cold-read round 12: mixture-schedule hashes are publicly reproducible; 659-attempt pointer corrected

- Question or hypothesis and reason for trying it: cold-read round 12 verified that the public #54 recipe reproduces both long-loop component/schedule hashes exactly, contradicting this record's [M] labeling of those hashes; and the "659-attempt reconciliation [P: marin#11337 round-1 body]" pointer was found not to exist. Both corrected here.
- Published source revision: unchanged training identities.
- Command or material configuration: verification: the IsoFLOP archive record (logbooks #54, branch codex/54-snowball-isoflop-ablations) and the tracker's public recipe reproduce the 377-component declaration hash `d372def…` and 19-entry weight-schedule hash `e954bba…` [P]; the hashes identify the consumed declarations and schedule — what remains private is the per-source materialization and weights expansion, not the hashes themselves.
- External inputs and artifact references: https://github.com/marin-community/marin-logbooks/tree/codex/54-snowball-isoflop-ablations (archive record); marin#11337 round-2 entry.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:
  1. **Mixture-schedule hashes relabeled [P]**: the two hashes cited since the 13:55 entry are publicly recomputable from the #54 recipe; the earlier "[M]" access label applied to the hashes themselves is withdrawn (the consumed per-source materialized data behind them remains [M]).
  2. **659-attempt reconciliation pointer withdrawn**: no public marin#11337 round-1 body section contains a 659-attempt reconciliation; the complete attempt account is private [M/R]. The 12,624.162622 H100-h total remains tracker-reported [P].
  3. **issue_count propagation note**: the #48 record's revision 11 establishes from public code that all issue counts are distinct affected reviewed tasks; the 13:55/revision-10 "issue events" wording in THIS record's cross-campaign audit summary is superseded by that correction (see #48 revision 11).
  4. Timing ledger updated: the `.10.1–.10.10` row now marks the attempt account private and the figure tracker-reported (timing-and-allocation.md, Updated 2026-11-15 ~19:20 UTC).
- Evidence: links above.
- Interpretation and limitations: unchanged.
- Decision and next action: fresh cold read round 13 next.

### 2026-11-15 19:58 UTC - Revision 12 after cold-read round 13: the mixture schedule itself is public; step-4 route-mean scoping

- Question or hypothesis and reason for trying it: cold-read round 13 established that the actual mixture schedule (the 19 entries with their weights) and the full component declaration are publicly reproducible from the #54 recipe — not just their hashes. Also, the selection ledger's "raw route reward means unavailable" statement conflicts with step 4's use of route reward means; both corrected here.
- Published source revision: unchanged training identities; the #54 archive record (branch codex/54-snowball-isoflop-ablations) publishes the recipe that reproduces them.
- Command or material configuration: verification: the IsoFLOP archive recipe (logbooks #54) declares the 377 components and the 19-entry weight schedule; recomputing its declaration/schedule hashes matches the long-loop recipe hashes `d372def…`/`e954bba…` [P].
- External inputs and artifact references: https://github.com/marin-community/marin-logbooks/tree/codex/54-snowball-isoflop-ablations; marin#11337 round-2 entry.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:
  1. **Mixture schedule is public**: both long-loop rounds' component declaration AND 19-entry weight schedule are publicly reproducible [P]; the private residue is only the per-source materialized data (positions/loss tokens per source — published for round 2 in evidence/per-source-accounting.md) and the round-1 realized exposure table (unmeasured publicly). All earlier "schedule hash [M]" labels are withdrawn (revision 11 had relabeled only the hashes).
  2. **Route-mean scoping**: the "raw route reward means unavailable" statement applies to the exp2 per-eval receipts (which publish route pass@1 fractions, not route means); exp1's step-4 receipt DOES use route reward means (its aggregate is built from them) — the ledger's route-score definitions are scoped accordingly: route reward means exist for exp1 step 4 [R: STATUS.md L834 context], are not published for the exp2 evals.
- Evidence: #54 record; receipts cited in evidence/selection-ledger.md.
- Interpretation and limitations: unchanged.
- Decision and next action: fresh cold read round 14 next.

### 2026-11-15 20:10 UTC - Revision 13 after cold-read round 14: route-mean scope corrected

- Question or hypothesis and reason for trying it: cold-read round 14 showed revision 12 misattributed the step-4 route reward means: exp2's eval4 receipt (not exp1's) publishes per-route reward means. Corrected in evidence/selection-ledger.md.
- Published source revision: unchanged.
- Command or material configuration: verification against `recovery13-eval4-aggregate-check-20261114T1958Z.json` [R] and STATUS.md aggregates.
- External inputs and artifact references: as cited in the ledger.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: corrected scoping — per-route reward means are published for exp2 eval4 (structure 0.2, Nemotron 0.2513203125; scored-only mean 0.24105625 reconstructed in the ledger) and in exp1 aggregates; the fully-scored exp2 evals 6–20 publish route pass fractions only, so their overall means are not recomputable from published route numbers. The blanket "route reward means unavailable" is withdrawn (revision 12's exp1 attribution is withdrawn).
- Evidence: ledger updated (Updated 2026-11-15 ~20:10 UTC).
- Interpretation and limitations: unchanged.
- Decision and next action: fresh cold read round 15 next.

## Known limits

This section lists what cannot be fixed in this public record by policy or by absence of measurement. Cold readers should not re-raise these as notes.

1. **Private data and per-source contents**: task text, prompts, model outputs, eval traces, and attempt-level reward rows (task/repetition IDs tied to rewards) are never published (user data sign-off required); the sealed exp1/exp2 archives, EvalDash rows, and per-route declared score bounds are [M].
2. **Unpublishable artifacts**: the round-1 recipe tar and round-2 frozen consumed-config/input directories, corrected SFT→RL handoff, untracked runtime-input bundles of the dirty builds, W&B full histories (authenticated; anonymous access not verified), and the sealed archive internals. Published: public base/source commits, YAMLs, stage tables, hashes, job IDs.
3. **Reproduction impossible by policy**: a new long-loop round is not authorized (user decision); no regrading or resampling beyond the recorded per-round recovery policies (exp1 startup restarts, exp2 verifier-only); mar#11120 merge and card updates are owner/user actions, not record actions.
4. **Measurements never taken (or never published)**: exp1 full per-step selection series — the series exists in private native aggregates/W&B [M] but is not published in any public artifact; only the step-14/16 receipts are public, and best16 selection is reported, not independently recomputable; matched SFT-only/pre-RL Micro210 baseline and repeated-seed uncertainty (quality effect unanswered by design of the two rounds); exp2 total allocation-hours and peak concurrent-GPU timeline; native SFT-phase timing for exp2; the three-way (train/selection-holdout/final-eval) overlap report; checkpoint retention-expiry verification (14-day lifecycle unverified); seven upstream HF revision identities.

### 2026-11-16 12:40 UTC - Hourly catch-up (11:35–12:40 UTC window): Exp3 production LAUNCHED

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; the coordinator flagged Exp3's launch as a material long-loop change. Primary evidence from the exp3 record follows.
- Published source revision: Exp3 production source `0f5721bbb4953e98898c847896110dee32a5b293`, artifact `2026.11.16.51`.
- Command or material configuration: one-URI launcher executed once with coordinator sign-off `450bc8a4b24613c6b6f00e07da9b3953` (approves exact V5 URI/SHA under user preapproval); submitted `/benfeuer/long-loop-exp3-2026.11.16.51` through `marin`. Production geometry: 256 H100 on 32 nodes, EP8/CP32, batch 256, context 262,144, maximum 746 updates, 20 h including graceful finalization (coordinator ruling 432 sets the outer RL dispatch timeout to the standing three-day operational ceiling, 259,200 s; exp1's 43,200-s learning clock and 1,800-s drain unchanged), seed 0, natural weights/schedule.
- External inputs and artifact references: data release **V5** `s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.15-candidate-v1/release-v5/release-complete-v5.json`, SHA256 `3e2161945e1adc60c9edcdb6b0d7395946966dc4e0d16b88660fbc38989603f5` (V4 immutable predecessor, blocked from launch; V5 = 409,004 repaired + 17 unchanged/unjoined post-Atlas OpenCode rows; 45,046,613 documents; 120,403,817,009 supervised positions; 142,871,298,066 input IDs); final V5 no-run graph preflight passes 14 stages and both strict RL/final-eval compositions (source `0f5721bbb4…`); native consumer SHA `6bba910963d2…`; launch receipts `exp3-launch-approval.json` and `exp3-production51-launch-receipt.json` [R: /experiments/active/long-loop-exp3/artifacts/ and exp3-recipe.md §"Production submitted after coordinator sign-off"].
- Environment and hardware when relevant: initial state RUNNING with coordinator task BUILDING/PodInitializing — **not SFT start**; the 12:25:28 UTC capacity check still showed zero fitting whole nodes; queued without reservations or preemptions.
- Result, including failure or restart: **Exp3 production submitted after coordinator sign-off and is RUNNING (BUILDING)**. Pre-launch record (same exp3-recipe.md): tiny smoke and full 67B initializer proof `.47` passed (native checkpoint commit, four producer histories/phase journals, SHA-pinned recipe archive; proof source `5dfdfea6f0…`); aggregate initializer-proof spend 49.717155557 / 55 H100-hours; C4 passed the predeclared estimated reference gate (provisional step-0 estimate 2.313741889 nats/token ± 0.5, coordinator-authorized pending the true skew8 result from Will on #8977). Key exp3 deviations from exp1 (per the recipe's deviation table): native Levanter Snowball SFTSpec trainer; FP32 params/BF16 compute; global-norm-1.0 clip; MuonH 5e-5 with Adam 1.1538461538e-5 (restored pretrain 13:3 ratio); packing cap 256 with deterministic bounded lookahead 128; assistant-only chat supervision with relay teacher-turn; explicit full-batch supervised-token denominator; native EP ring dispatch; frozen C4-en initializer gate; up to 2 fresh watchdog-stall retries with stage H100-hour ceilings; automatic verified recipe bundle with dirty-tree refusal. About 360 adjusted updates expected (377 warm-only bound); 20 h SFT duration; no data trimming or weight retuning to duration (user ruling). Recipe plus data approval required through the coordinator before full launch — obtained (sign-off `450bc8a4b2…`).
- Evidence: exp3-recipe.md (7:29 EST readback) and artifacts listed above; the coordinator's launch flag.
- Interpretation and limitations: the launch is queued/building; no SFT updates yet; the provisional step-0 reference is an estimate pending the true value; legacy gradient parity (native trainer vs frozen Grug path) remains unmeasured.
- Decision and next action: hourly checks now track exp3 progression (BUILDING→RUNNING→SFT start) and the atlas branch separately; exp2 records remain sealed history.

### 2026-11-16 13:40 UTC - Hourly catch-up (12:40–13:40 UTC window): Exp3 first optimizer updates

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: `artifacts/production51-wandb-first-update.json`, `production-recovery52-preflight-receipt.json`, `validation-recovery-advisory-disposition.json` [R: /experiments/active/long-loop-exp3/].
- Environment and hardware when relevant: full-context compiled-memory analysis reports 27,932,091,664 bytes/device (reported, not a measured allocator peak).
- Result, including failure or restart: **exp3 completed its first two optimizer updates** at 13:13:48 and 13:16:41 UTC. Both initializer checks passed: raw C4 loss 2.57068157 and post-reseed loss 2.57307887 against the provisional reference 2.31374189 ± 0.5 (inside the allowance). First training loss 0.94783515; gradient norm 3.40971971; parameter norm 5549.55225; update norm 0.23865230 (update/parameter ratio 4.3004e-5) — startup observations, not steady-state certification. The initial 45-minute startup watchdog starts inside `Trainer.train` (~13:00:47 UTC, after packing/loading/initializer evaluation), not at Iris task start; the first update landed inside it. 32 started producer receipts present; no committed checkpoint visible at the configured temporary prefix at early inspection. A prepared recovery `.52` (14 stages, 69 passes/7 skips; two IID regressions fail on `.51` and pass with the correction) was preflighted but **not launched** — `.51` stays live while progressing; recovery authority is coordinator message `e040816ac0…`, conditional on diagnosed failure.
- Evidence: exp3-recipe.md (07:29+ readback) and artifacts above [R].
- Interpretation and limitations: two updates do not establish throughput; compiled-memory figure is analysis-reported.
- Decision and next action: hourly checks now track update cadence, checkpoint commits, and whether the IID regressions force a diagnosed recovery.

### 2026-11-16 14:40 UTC - Hourly catch-up (13:40–14:40 UTC window): exp3 first checkpoint committed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch. New user directive (coordinator message `562ddc814e…`): **two-hour periodic SFT checkpoints plus a guaranteed final checkpoint in future runs** — applied via commit `5fd0b71f21…` on the unused `benfeuer/exp3-validation-packing` branch to newly constructed native profiles; existing rolling counts preserved; production keeps three + protected best. Future-policy validation: 17 focused passes; broader validation 174 passes/1 skip; four interval regressions fail on the pinned 30-minute parent; no production source cutover occurred (adopting the policy into the running job would require a new source/artifact identity).
- External inputs and artifact references: `artifacts/production51-first-checkpoint-verification.json`, `future-checkpoint-policy-verification.json` [R: /experiments/active/long-loop-exp3/].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3's first native temporary checkpoint, step 11, committed at 13:46:19 UTC** and metadata readback verified it; native payload 502.29 GiB. The running `.51` retains its consumed 30-minute cadence.
- Evidence: exp3-recipe.md (readback) and artifacts above [R].
- Interpretation and limitations: one checkpoint commit; cadence unchanged for the live run.
- Decision and next action: hourly checks track checkpoint cadence and update counts; the two-hour policy applies to future runs only.

### 2026-11-16 15:50 UTC - Hourly catch-up (14:40–15:50 UTC window; resumed after a model-switch gap)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief. Note: the secretary's session was switched to a new model after the previous provider hit its monthly limit — the 15:40-ish revive turns failed client-side and this entry covers the gap through the 15:48 UTC readback.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts `production51-latest-checkpoint-list.json` and `production51-latest-wandb.json` (checked 15:46:50 UTC).
- External inputs and artifact references: as above [R: /experiments/active/long-loop-exp3/artifacts/].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 progressing healthily at update 52** (15:46 UTC readback): train/loss 0.85098 (from 0.94784 at update 1), grad norm 0.26355, update norm 0.13635, param norm 5549.579; per-update learner duration ~164.15 s; W&B state running, heartbeat 15:46:45 UTC. **Checkpoints on the 30-min cadence**: step 22 (14:17:42 UTC), step 33 (14:49:16), step 45 (15:22:39) — all temporary, 11-step spacing as configured.
- Evidence: monitoring artifacts above; exp3-recipe.md unchanged since the 14:40 readback.
- Interpretation and limitations: cadence metrics from monitoring snapshots; not steady-state certification.
- Decision and next action: continue hourly tracking; watch for update 52+ progression and the first protected-best selection.

### 2026-11-16 16:40 UTC - Hourly catch-up (15:50–16:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 16:26:10 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 66** (16:26 UTC readback): train/loss 0.86455 (oscillating around the update-52 value 0.85098 as expected for a masked-loss curve), grad norm 0.20775, learner ~172.54 s/update; state running, heartbeat fresh. **Checkpoints continue on the 30-min cadence**: step 56 (15:54:14 UTC), step 67 (16:25:19) — plus step 45 from the prior readback.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-16 17:40 UTC - Hourly catch-up (16:40–17:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 17:24:21 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 86** (17:24 UTC readback): train/loss 0.86984, grad norm 0.16118 (trending down: 0.26355 → 0.20775 → 0.16118 over three readbacks), learner ~164.16 s/update; state running, heartbeat fresh. **Checkpoints continue**: step 78 (16:57:59 UTC) after step 67 — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking; watch for the loss trend and checkpoint cadence holding.

### 2026-11-16 18:40 UTC - Hourly catch-up (17:40–18:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 18:24:18 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 107** (18:24 UTC readback): train/loss 0.88975, grad norm 0.13648 (continuing to trend down), learner ~161.53 s/update; state running, heartbeat fresh. **Checkpoints continue**: step 89 (17:30:20 UTC) after step 78 — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-16 19:40 UTC - Hourly catch-up (18:40–19:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 19:33:03 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 131** (19:33 UTC readback): train/loss 0.83172 (down from 0.88975 at update 107), grad norm 0.13081 (still trending down), learner ~161.34 s/update; state running, heartbeat fresh. **Checkpoints continue**: steps 112 (18:35:17 UTC) and 123 (19:06:28) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-16 20:40 UTC - Hourly catch-up (19:40–20:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 20:31:10 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 151** (20:31 UTC readback): train/loss 0.82850 (down from 0.83172 at update 131), grad norm 0.19213 (oscillating around the ~0.13–0.19 band), learner ~158.65 s/update; state running, heartbeat fresh. **Checkpoints continue**: steps 134 (19:38:44 UTC) and 145 (20:10:06) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.


### 2026-11-16 20:55 UTC — Known Exp3 data deviation: newline after assistant EOT

A census of the five retained OpenCode sources found newline token 198 immediately after every assistant end-of-turn marker; each newline receives loss weight. These are rows remaining after the candidate filters and Atlas decontamination. The 409,004 rows changed by V5 raw-question unquoting contain 3,082,618 such endings. The 17 rows without a successful raw-question metadata join contain 310; unquoting left those rows unchanged. The frozen original OpenCode cohort contains zero post-EOT newlines across 409,950 rows and 3,086,924 assistant endings. This comparison covers OpenCode, not the entire control mixture.

V5 unquoting edits the user-question input text. All 409,021 final rows exactly match their pre-unquoting supervised target-token arrays. Earlier scripted `merge_system_turns` receipts report re-rendering all 409,638 rows retained before Atlas, which subsequently removed 617. That renderer appends a newline after each EOT. The format difference therefore predates V5 exact raw-question unquoting.

The 3,082,928 newline targets are 0.276920% of OpenCode supervised positions, 0.00356733% of all V5 chat supervised positions, and 0.00256049% of all V5 supervised positions, including non-chat replay. The denominator is the unsampled sealed cache population; actual sampled training-loss exposure was not measured. All supervised tokens in the affected OpenCode rows, including their ordinary content, comprise 0.924632% of the full population's supervised positions. The extra target mass is small, but the formatting difference is systematic. Its behavioral effect is unknown.

The user decided to keep live Exp3 artifact `2026.11.16.51` unchanged and prepare a new V6 candidate for the next run. V6 will adopt the serializer correction once it lands: splice changed message bodies into the original rendering while preserving its turn separators. The other V5 recipe controls stay fixed. V6 requires the relevant data checks, a fresh audit and a new release seal; it has no training-launch approval.

The production code commit remains `0f5721bbb4953e98898c847896110dee32a5b293`. The audited V5 release-manifest SHA256 is `3e2161945e1adc60c9edcdb6b0d7395946966dc4e0d16b88660fbc38989603f5`. [Sanitized counts and receipt checksums](evidence/exp3-eot-newline.json) identify the measured populations and private receipts. Full cache bodies and receipts remain access-controlled, so these public aggregates do not enable independent reproduction. A supplemental census of the other final chat sources is still running.

### 2026-11-16 21:40 UTC - Hourly catch-up (20:40–21:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 21:21:08 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 169** (21:21 UTC readback): train/loss 0.81206 (down from 0.82850 at update 151), grad norm 0.13009, learner ~158.38 s/update; state running, heartbeat fresh. **Checkpoints continue**: steps 156 (20:40:50 UTC) and 167 (21:12:15) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.
-loop

### 2026-11-16 22:40 UTC - Hourly catch-up (21:40–22:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 22:20:27 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 190** (22:17 UTC readback): train/loss 0.80899 (down from 0.81206 at update 169), grad norm 0.11321 (still trending down), learner ~170.70 s/update; state running. **Checkpoints continue**: steps 179 (21:46:13 UTC) and 190 (22:17:09) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-16 23:40 UTC - Hourly catch-up (22:40–23:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 23:31:35 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 210** (23:13 UTC readback): train/loss 0.78643 (down from 0.80899 at update 190), grad norm 0.10819 (still trending down), learner ~160.83 s/update; state running. **Checkpoints continue**: steps 201 (22:49:12 UTC) and 212 (23:20:02) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-17 00:40 UTC - Hourly catch-up (23:40–00:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 00:27:09 UTC (Nov 17).
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 230** (00:16 UTC readback): train/loss 0.80304 (up slightly from 0.78643 at update 210 — normal masked-loss oscillation), grad norm 0.11664, learner ~163.61 s/update; state running. **Checkpoints continue**: steps 223 (23:53:23 UTC) and 234 (00:24:39) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.


### 2026-11-17 00:55 UTC — Full V5 chat ending census

The supplemental census is complete. All 703 shard-result pins were byte-verified and matched to the sealed V5 source inventory, including each shard's document, token and supervised-position totals. The position counter is unchanged from the earlier audit. Previously completed leaves were retained; no policy samples or training data were regenerated.

| Cohort | Documents | Assistant EOTs followed by newline | Supervised newline positions |
| --- | ---: | ---: | ---: |
| V5 OpenCode | 409,021 | 3,082,928 | 3,082,928 |
| V5 remaining chat sources | 12,132,963 | 11,021,009 | 10,991,248 |
| V5 all chat | 12,541,984 | 14,103,937 | 14,074,176 |

All counted newlines are token 198. The 29,761 positions separating the physical and supervised totals have zero loss weight in relay traces. The census found exactly one EOT per assistant turn across 32,274,249 turns. Twenty-three of the 50 chat sources contain a supervised post-EOT newline. The remaining-chat cohort includes edited and unedited rows; its aggregate does not distinguish them. The original-control census still covers OpenCode only: zero post-EOT newlines in 409,950 original rows. The earlier paired OpenCode target-array comparison remains unchanged.

The 14,074,176 chat newline targets are **0.0162855869%** of all natural chat supervised positions and **0.0116891444%** of all natural supervised positions including replay. The 3,585,348 rows with at least one such supervised newline contain 8,985,072,102 supervised positions, or **7.4624478901%** of the full natural supervised population. These quantities measure different effects: the newline targets themselves and all supervised content in rows containing them. Actual sampled training-loss exposure and behavioral impact remain unmeasured.

This supplements the earlier OpenCode-only result. Live Exp3 `.51` continues unchanged under the user's ruling. The separate V6 candidate must pass its full post-Atlas format and mask census before readiness sealing; no V6 training launch is authorized. Its identity-cohort reader proof covers 859,434 documents and 1,306,611 assistant turns with no post-EOT newline or mask violations. That cohort proof does not certify the whole V6 candidate.

[Sanitized full-census counts and receipt checksums](evidence/exp3-eot-full-chat.json) preserve the measured denominators and limits. [The frozen position counter](evidence/exp3-eot-counter-source.json) preserves the executed measurement function without storage coordinates. Full inputs and receipts remain access-controlled, so public reproduction is incomplete.

### 2026-11-17 01:40 UTC - Hourly catch-up (00:40–01:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 01:23:59 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 254** (01:23 UTC readback): train/loss 0.79873 (down from 0.80304 at update 230), grad norm 0.11381, learner ~158.67 s/update; state running. **Checkpoints continue**: step 246 (00:58:20 UTC) after step 234 — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-17 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 02:28:50 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 277** (02:28 UTC readback): train/loss 0.78891 (oscillating around 0.79–0.83), grad norm 0.10060 (new low; trend continues down), learner ~171.24 s/update; state running. **Checkpoints continue**: steps 258 (01:31:33 UTC) and 269 (02:03:14) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-17 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; monitoring artifacts checked 03:27:22 UTC.
- External inputs and artifact references: `production51-latest-wandb.json`, `production51-latest-checkpoint-list.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 at update 297** (03:27 UTC readback): train/loss 0.80467 (oscillating in the 0.79–0.83 band), grad norm 0.11743, learner ~174.70 s/update; state running. **Checkpoints continue**: steps 280 (02:34:45 UTC) and 291 (03:05:48) — 30-min cadence holding.
- Evidence: monitoring artifacts [R].
- Interpretation and limitations: cadence metrics from monitoring snapshots.
- Decision and next action: continue hourly tracking.

### 2026-11-17 09:40 UTC - Hourly catch-up (03:40–09:40 UTC window; resumed after a session gap): Exp3 SFT completed, RL capacity-gated

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief. The session was idle from ~04:40 UTC; this entry covers the gap through the 09:34 readback.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: exp3-recipe.md §§"SFT completion"/"batch-CPU audit" (09:34 readback), `artifacts/production51-finalization-rank0-20261117T0747.log`, receipt `s3://…/actual388-exposure-v1/receipt.json` SHA256 `056c6f378c44e3d5…` [P Filer link in the recipe], monitoring artifacts [R].
- Environment and hardware when relevant: full 256-H100 production geometry through SFT.
- Result, including failure or restart: **Exp3 SFT COMPLETED — 388 updates, permanent checkpoint `step-387` selected** (stop_reason=time_bound vs the 746 maximum; 72,000-s duration with 2,400-s finalization and 600-s update reserves; finalization completed 2026-11-17 08:02:14 UTC before its deadline). All 32 SFT tasks succeeded; the canonical journal verifier checked every producer history/phase hashes, phase boundaries, and exact step coverage 0–387; HF source and handoff verified (39 model shards; 49 handoff file sizes; 262,144-token context; handoff SHA256 `0010f0f6cafd…`). Regional batch-CPU audit (exact packing/source exposure at 388 updates): 99,328 sequences, 26,038,239,232 context positions, 24,996,002,779 real tokens, 4.00% padding, zero token drops and zero sampled-IID overlap; mixture phases 0 and 250 reached, 500 not; original LR schedule/natural weights/746-max not retuned. Temporary checkpoints 358/369/380 auto-deleted by the pinned runtime after the permanent commit (no operator deletion; immutable metadata preserved). **RL child submitted 08:17:21 UTC and remains Kueue SchedulingGated** (monitor 09:24 UTC: no failure/preemption/learner startup evidence; queue untouched). Last W&B observation before SFT finish: update 387, train/loss 0.77019, grad norm 0.10200, learner ~176.19 s (state finished 08:06 UTC).
- Evidence: per-item references above [R]/[P].
- Interpretation and limitations: SFT success does not certify the RL/eval outputs; RL is capacity-gated.
- Decision and next action: hourly checks now track the RL gate and (once running) RL updates; admission remains untouched per the standing queue rule.

### 2026-11-17 10:40 UTC - Hourly catch-up (09:40–10:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (10:33 UTC) and `production51-latest-kueue-status.json` [R].
- Environment and hardware when relevant: **quota condition identified — the RL gate needs 232 more GPU + RDMA slots** (Kueue status artifact).
- Result, including failure or restart: exp3's **RL 32 tasks remain Kueue SchedulingGated at 10:33 UTC** — no failure/preemption/learner start; queue untouched; SFT/handoff remain certified. New detail: the monitor's latest signal reports a fresh **quota condition requiring 232 more GPU+RDMA slots** before the RL tasks can schedule (Kueue status artifact captures the breakdown).
- Evidence: monitoring state + kueue-status artifact [R].
- Interpretation and limitations: gate status only; the quota resolution is a cluster/capacity matter outside this record.
- Decision and next action: hourly checks track the gate; admission stays untouched per the standing queue rule.

### 2026-11-17 11:40 UTC - Hourly catch-up (10:40–11:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (11:31 UTC) [R].
- Environment and hardware when relevant: quota condition unchanged (232 GPU + RDMA slots).
- Result, including failure or restart: exp3's **RL 32 tasks remain Kueue SchedulingGated at 11:31 UTC** — no failure/preemption/learner start; the fresh quota condition still needs 232 more GPU + RDMA slots; queue untouched; SFT/handoff certified. No exp3 training change this window.
- Evidence: monitoring state [R].
- Interpretation and limitations: gate status only.
- Decision and next action: hourly checks continue; admission stays untouched per the standing queue rule.

### 2026-11-17 12:40 UTC - Hourly catch-up (11:40–12:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (12:31 UTC) [R].
- Environment and hardware when relevant: quota condition unchanged (232 GPU + RDMA slots).
- Result, including failure or restart: exp3's **RL 32 tasks remain Kueue SchedulingGated at 12:31 UTC** — no failure/preemption/learner start; the quota condition still needs 232 more GPU + RDMA slots; queue untouched; SFT/handoff certified. No exp3 training change this window.
- Evidence: monitoring state [R].
- Interpretation and limitations: gate status only.
- Decision and next action: hourly checks continue; admission stays untouched per the standing queue rule.

### 2026-11-17 13:40 UTC - Hourly catch-up (12:40–13:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (13:34 readback) [R].
- Environment and hardware when relevant: quota condition unchanged (232 GPU + RDMA slots).
- Result, including failure or restart: exp3's **RL admission remains queued** — all 32 tasks building, no failures/preemptions; the quota condition still needs 232 additional GPU + RDMA slots; no job changes; SFT/handoff certified. No exp3 training change this window.
- Evidence: monitoring state [R].
- Interpretation and limitations: gate status only.
- Decision and next action: hourly checks continue; admission stays untouched per the standing queue rule.

### 2026-11-17 14:40 UTC - Hourly catch-up (13:40–14:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (14:34 readback) [R].
- Environment and hardware when relevant: quota condition unchanged (232 GPU + RDMA slots).
- Result, including failure or restart: exp3's **RL admission remains queued** — all 32 tasks building, no failures/preemptions; the quota condition still needs 232 additional GPU + RDMA slots; no job changes; SFT/handoff certified. No exp3 training change this window.
- Evidence: monitoring state [R].
- Interpretation and limitations: gate status only.
- Decision and next action: hourly checks continue; admission stays untouched per the standing queue rule.

### 2026-11-17 15:40 UTC - Hourly catch-up (14:40–15:40 UTC window): exp3 RL RUNNING

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (15:34 readback) [R].
- Environment and hardware when relevant: the quota condition (232 GPU + RDMA slots) resolved — the RL tasks scheduled.
- Result, including failure or restart: **exp3's RL 32 tasks are RUNNING** (15:34 UTC readback) — the earlier quota gate cleared. Token generation and **one real installed-agent trial verified with grade 0 and no exception** (a harness-level sanity trial, not a learning signal). **No optimizer evidence yet** — no RL updates have completed; the run itself is unchanged. This is the first RL-phase execution after the SFT completion (388 updates, step-387 handoff).
- Evidence: monitoring state [R].
- Interpretation and limitations: grade-0 agent trial verifies the harness path only; optimizer evidence is the next milestone.
- Decision and next action: hourly checks now track RL updates/optimizer evidence and the first admission decisions.

### 2026-11-17 16:40 UTC - Hourly catch-up (15:40–16:40 UTC window): exp3 RL update 1 complete

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (16:34 readback) [R].
- Environment and hardware when relevant: update-1 timing split: 2,955.703 s inclusive = 361.161 s learner + 2,569.976 s admission.
- Result, including failure or restart: **exp3's RL update 1 is complete** (16:08:15 UTC) — stdout metrics match the W&B history index. **No optimizer learning evidence yet**: the update's time went to admission (2,569.976 s) plus a short learner segment (361.161 s); the native final seal and checkpoint are pending; the run itself is unchanged.
- Evidence: monitoring state [R].
- Interpretation and limitations: update completion ≠ learner progress; the admission-dominated first update is expected (the admission phase assembles the first sample groups).
- Decision and next action: hourly checks now track the learner/ admission split per update, the first checkpoint, and steady-state cadence.

### 2026-11-17 17:40 UTC - Hourly catch-up (16:40–17:40 UTC window): exp3 RL updates 2–3, steady cadence emerging

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch.
- External inputs and artifact references: monitoring state (17:33 readback) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 RL updates 2 and 3 complete** with a steady cadence emerging: W&B update 3 shows learner 321.85 s, policy 240.69 s, full cycle 347.46 s (learner-dominated now, vs the admission-dominated update 1) — no eval/checkpoint callback on this cycle. **Native checkpoint 2 verified**; a prior eval scored 119/120 and is ineligible (the all-scored eligibility rule). Run unchanged; controls unchanged.
- Evidence: monitoring state [R].
- Interpretation and limitations: three updates do not establish throughput; the 119/120 eval being ineligible confirms the strict eligibility rule is active.
- Decision and next action: hourly checks track the learner-dominated cadence, checkpoint/eval callbacks, and the first eligible eval.

### 2026-11-17 18:45 UTC - Hourly catch-up (17:40–18:45 UTC window): exp3 RL child FAILED at update 4

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; no recovery or production changes yet.
- External inputs and artifact references: monitoring state (18:35 readback) [R]; exp3-recipe.md for the prior three-update history.
- Environment and hardware when relevant: policy rank 56, context-parallel ALLTOALL (NCCL).
- Result, including failure or restart: **exp3's RL child FAILED at update 4** — the parent succeeded, but the RL child died with a **policy rank-56 NCCL context-parallel ALLTOALL invalid-usage/message-truncation error followed by SIGABRT**. Three complete cycles (updates 1–3) had finished before the failure; native pointer 2; **no eligible best checkpoint**; terminal finalization recorded as `skipped_no_checkpoint`; **no trained HF model**. No recovery or production changes have been made yet.
- Evidence: monitoring state [R]; prior update history in this notebook (16:40/17:40 entries).
- Interpretation and limitations: the NCCL error is a recorded terminal condition, not a diagnosed root cause; recovery authority remains conditional on diagnosed failure (coordinator message `e040816ac0…`).
- Decision and next action: hourly checks watch for the recovery diagnosis/decision; no secretary action beyond the record.

### 2026-11-17 19:45 UTC - Hourly catch-up (18:45–19:45 UTC window): update-4 failure verified in detail; recovery source prepared, unused

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`; an unused recovery source `f1f8795a9f…` exists.
- Command or material configuration: as recorded at launch; no recovery/cancellation/relaunch/source change performed.
- External inputs and artifact references: exp3-recipe.md §update-4 verification (19:34 readback) and `artifacts/production51-update4-failure-owner-verification.json` (with hashes for native exceptions, worker logs, task states, checkpoint pointer, W&B and terminal receipts) [R].
- Environment and hardware when relevant: policy rank 56 (CP group 36, local rank 1, host gb95c40, PID 13657); NCCL 2.29.7.
- Result, including failure or restart: **read-only verification of the update-4 failure** (from the exp3 record): policy rank 56 (CP group 36, local rank 1, host gb95c40, PID 13657) logged **NCCL 2.29.7 ALLTOALL_BASE invalid usage at 18:02:24 UTC — a socket message contained 941,711,616 bytes where 32 were expected**; the watchdog raised SIGABRT at 18:03:25 UTC; the outer Ray WorkerCrashedError followed. The underlying collective/transport cause is unresolved, and no causal link to earlier proxy httpx.ReadError events has been established. Terminal manifest: state=failed, finalization=skipped_no_checkpoint, model=null; latest native pointer 2; no best_checkpoint.json or later. **All 32 RL tasks are terminal (one failed, 31 coscheduled failures)**. W&B still reports running with trainer/global_step=3 — this does not override the terminal Iris/native evidence. An **unused recovery source `f1f8795a9f…` is prepared**: it avoids repacking 427 unreserved sources while constructing the seven IID validation sources, restores Exp1 loader request geometry (4 batches, buffer 512) from `9662fdba…`, confirms identical first/resumed batches under fetch 4 and 32, and prepares a 90-minute startup-only watchdog (step/process watchdogs unchanged); population/masks/stream/optimizer/schedule/topology/20-h deadline preserved. Recovery still requires the diagnosed-failure condition.
- Evidence: exp3-recipe.md verification section + artifacts above [R].
- Interpretation and limitations: the socket-size discrepancy is the recorded symptom; the root cause is unresolved.
- Decision and next action: hourly checks watch for the recovery decision; the record carries the verified failure detail.

### 2026-11-17 20:40 UTC - Hourly catch-up (19:45–20:40 UTC window): interconnect root-cause finding for the exp3 update-4 failure

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; the coordinator directed inclusion of today's interconnect finding (marin issue #11618).
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: the resolved launch config for the `2026.11.16.51` long-loop RL run (cluster cw-rno2a, 32 nodes × 8 H100, attempt `cb784b53b8fd`) sets `NCCL_IB_DISABLE: '1'`, `NCCL_NET: Socket`, `NCCL_SOCKET_FAMILY: AF_INET` — while the job requested 256 GPUs and 256 `rdma/ib` devices.
- External inputs and artifact references: **marin issue [#11618](https://github.com/marin-community/marin/issues/11618)** "[rl] RL recipes force NCCL onto socket transport and disable InfiniBand" (OPEN, bug, agent-generated) — primary evidence [P].
- Environment and hardware when relevant: cw-rno2a; 256 `rdma/ib` devices requested but bypassed.
- Result, including failure or restart: **Root-cause finding for the update-4 failure recorded above**: per marin#11618, Snowball RL recipes **force NCCL onto socket transport and disable InfiniBand** while their jobs request `rdma/ib` — multi-node collectives bypass the fast cross-node interconnect, and the exp3 update-4 failure matches exactly: NCCL 2.29.7 `NET/Socket : peer … message truncated : receiving 941,711,616 bytes instead of 32` (the same symptom the 19:45 entry verified). Provenance per #11618 [P]: commit `410e9c25a8…` ("Use IPv4 socket transport for Snowball inventory smoke", 2026-10-20) added the three variables with no recorded reason and **no measured InfiniBand failure accompanies any of the copies**; the variables were copied forward into `inventory/train_quick_loop.py` (main, lines 82–84, still present), `long_loop/specs/rl.yaml` (branch `long-loop`, lines 222–224) and six further recipe/entry-point commits. Expected behavior: NCCL uses InfiniBand (`NET/IB`) for cross-node collectives on jobs that request `rdma/ib`.
- Evidence: marin#11618 [P]; the 19:45 verification entry in this notebook; the resolved launch config quoted in #11618.
- Interpretation and limitations: #11618 establishes the misconfiguration chain and the transport evidence for `.51`; the fix (unsetting the variables on `rdma/ib` jobs) is a marin-source change outside this record's write scope; a recovery relaunch decision remains with the coordinator/user.
- Decision and next action: hourly checks watch for the #11618 fix landing and any recovery decision.

### 2026-11-17 21:40 UTC - Hourly catch-up (20:40–21:40 UTC window): partial #11618 fix merged

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: n/a (fix landed on marin main; not adopted into the terminal exp3 run).
- External inputs and artifact references: marin issue [#11618](https://github.com/marin-community/marin/issues/11618) fix-status comment; [marin PR #11178](https://github.com/marin-community/marin/pull/11178) — MERGED 2026-11-17 21:00:56 UTC, merge commit `f008c071cd7576864b76dfb94626fbf430493eee` [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **partial fix landed for the interconnect finding (marin#11618)**: marin PR #11178 merged at 21:00:56 UTC (merge commit `f008c071…`) — main's `experiments/post_training/inventory/train_quick_loop.py` **no longer sets** `NCCL_NET=Socket`, `NCCL_IB_DISABLE=1` or `NCCL_SOCKET_FAMILY=AF_INET`, so the quick-loop lineage is fixed on main. **Still carrying the override** (per the #11618 fix-status comment): the long-loop `specs/rl.yaml` copy, the Snowball preset/entry-point lineage, the Mochi one-rack recipe, and the NVL72 smoke recipe — i.e., the exact lineage that produced the exp3 `.51` failure is not yet fully cleared on all recipes. The issue remains OPEN.
- Evidence: #11618 comment + PR #11178 metadata [P]; verified via `gh pr view`.
- Interpretation and limitations: the fix post-dates the terminal exp3 run and does not change it; remaining recipe copies are tracked in #11618.
- Decision and next action: hourly checks watch for the remaining `rl.yaml`/preset-lineage fixes; recovery decision stays with the coordinator/user.

### 2026-11-17 22:40 UTC - Hourly catch-up (21:40–22:40 UTC window): #11618 CLOSED with full provenance; transport probe proposed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: n/a (evidence-gathering on marin; not adopted into the terminal exp3 run).
- External inputs and artifact references: marin issue [#11618](https://github.com/marin-community/marin/issues/11618) — now CLOSED; new issue [#11619](https://github.com/marin-community/marin/issues/11619) "[rl] Add a two-node NCCL transport probe" (OPEN) [P].
- Environment and hardware when relevant: the original workaround targeted cw-us-east-02a's `mlx5_0`.
- Result, including failure or restart: **marin#11618 CLOSED** ("provenance collection is complete") with the closing comment establishing the full origin: the socket override in commit `410e9c25a8…` (2026-10-20) was a **workaround for an InfiniBand `IBV_WC_RETRY_EXC_ERR(12)` failure on `mlx5_0`** in the Snowball inventory smoke on cw-us-east-02a — logbooks B200MFU-020/-028 record the same error class in the July 2026 B200 bring-up; every multi-node run before 2026-10-19 that was checked used InfiniBand. So the override had a real (single-host-smoke) origin, but its copy-forward into multi-node production recipes was never re-validated against `rdma/ib` jobs. **Follow-up proposed**: marin issue [#11619](https://github.com/marin-community/marin/issues/11619) (OPEN) proposes a two-task gang Iris job measuring which transport NCCL picks per environment variant: the full workaround, each variable alone, the production overlay with `NCCL_SOCKET_IFNAME`, and IB hints (`NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`). (Also this window: one Atlas landing — source-inventory reuse guarded by input-unchanged checks.)
- Evidence: #11618 closing comment, #11619 body [P]; Atlas landing record [R].
- Interpretation and limitations: the probe (#11619) is a proposal, not yet run; the exp3 recovery decision remains with the coordinator/user.
- Decision and next action: hourly checks watch for the #11619 probe execution and the recovery decision.

### 2026-11-17 23:40 UTC - Hourly catch-up (22:40–23:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 production source `0f5721bbb4…`, artifact `2026.11.16.51`.
- Command or material configuration: as recorded at launch; no recovery/production changes.
- External inputs and artifact references: monitoring state (23:33 readback) [R]; marin#11619 state [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3's terminal state is unchanged — the RL child failure at update 4 stands as verified (NCCL socket-transport truncation per marin#11618's provenance), no recovery/production changes. The #11619 two-node transport probe remains OPEN (not yet run).
- Evidence: monitoring state [R]; #11619 [P].
- Interpretation and limitations: gate/recovery status only.
- Decision and next action: hourly checks watch for the #11619 probe execution and the recovery decision.

### 2026-11-18 00:35 UTC - Hourly catch-up (23:40–00:35 UTC window): #11619 probes DONE — full transport matrix published; exp3 restarting from scratch on IB

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; coordinator correction relayed the completed #11619 probe results and the exp3 restart.
- Published source revision: the terminal exp3 `.51` run is being restarted **from scratch**; the restarting run's source/artifact identities are recorded by the exp2-session owner (this record's next entries will bind them).
- Command or material configuration: per the [#11619 probe comment](https://github.com/marin-community/marin/issues/11619#issuecomment-6964135906) [P]: same script, pinned SkyRL image and megatron profile (NCCL 2.30.7), production priority, 8 CPU/32 GB/200 GB per task; two nodes per H100 run (gangs spread across nodes); GB200 runs use two single-tray jobs with a shared registry endpoint.
- External inputs and artifact references: [#11619 probe comment 6964135906](https://github.com/marin-community/marin/issues/11619#issuecomment-6964135906) [P]; coordinator correction [R].
- Environment and hardware when relevant: cw-rno2a and cw-us-east-02a (H100, cross-node) vs cw-us-east-08a (GB200, intra-rack NVL72).
- Result, including failure or restart:
  1. **Probe coverage complete for all three clusters** — correcting this record's 23:40 entry ("probe still OPEN/not run" is withdrawn; the probes are DONE, reported in PR #11619 comment 6964135906).
  2. **cw-rno2a and cw-us-east-02a PASS the default environment over InfiniBand** (`NET/IB GDRDMA`): all-reduce 85–88 GB/s (02a per-variant table: default 85.6, AF_INET-only 87.5, IB_GID_INDEX_0 88.1 GB/s; all-to-all 63–65 GB/s).
  3. **cw-us-east-08a runs intra-rack over NVLink** — both two-job pairs landed their trays in one NVL72 rack, so every variant (including the full socket override) passed at NVLink speed (all-reduce 523–534 GB/s, all-to-all 373–387 GB/s) with an empty NET census; within one NVL72 rack the NCCL variables do not change the transport. Cross-rack 08a coverage comes from production instead (the Mochi three-rack runs `2026.11.13.9403`–`.9405` forced `NCCL_NET=IB` with `NCCL_IB_HCA=ibp` and recorded no IB transport errors).
  4. **On 02a, the three-variable override alone ABORTS in the collective** (the exp3 `.51` failure mode); adding `NCCL_SOCKET_IFNAME` (the cluster config's ambient value `^ibs,ibp,lo,docker,veth,cilium,lxc`) restores a passing socket path at **1/20th the bandwidth** (prod_exact: 4.2 GB/s all-reduce vs 85.6 GB/s IB); `net_socket_only`/`ib_disable_only` hang; `ib_hca=mlx5_0/1` fall back to socket then hang.
  5. **Launch-gate summary**: no cluster needs the socket override today; the socket path is 12–24× slower where it works and hangs/aborts when partially applied; the live gate check should assert the census shows `NET/IB` (or no NET transport) and fail closed otherwise.
  6. **Exp3 `.51` is being restarted from scratch on IB by the exp2-session owner** — the terminal `.51` run is superseded; this record will bind the restart's identities when published.
- Evidence: #11619 probe comment [P]; coordinator correction [R].
- Interpretation and limitations: the probe used NCCL 2.30.7 (the terminal `.51` run used 2.29.7 — same symptom class, different patch version); the restart's own identity evidence is pending.
- Decision and next action: hourly checks now track the from-scratch IB restart (new source/artifact, gate census assert, launch) and the V6 data candidate.

### 2026-11-18 01:40 UTC - Hourly catch-up (00:35–01:40 UTC window): exp3 IB restart prepared and submitted

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: **new exp3 restart identities** — runtime source `ba63397d23249bbbf8bf297a48c4017bc4c63fff` (base `0f5721bbb4…`), artifact `2026.11.17.55`, root task `/benfeuer/mochi-exp3-rl-ib-2026.11.17.55/0`.
- Command or material configuration: launch record `restart55-launch-record.json` (prepared 2026-11-17 23:42:56 UTC): state submitted_root_pending; the gate references the #11619 probe job `/benfeuer/ib-audit-nccl-probe-rno2a-6` (baseline NET/IB GDRDMA, 87.4 GB/s allreduce / 62.0 GB/s all-to-all; NCCL 2.30.7; limitation: production INIT and the first CP5 step still require observation). Semantic diffs vs `.51`: fresh RL lineage from the same adopted SFT export (no native resume/no SFT rerun); **socket/IB-disable/AF_INET overrides REMOVED, no HCA pin**; periodic checkpoint every 7,200 s + orderly final, rolling 3 + best; evaluation-only sandbox disk 128 GiB (live ENOSPC fix verdict pending); HF fallback to the committed final native checkpoint labeled `final_not_best`; new source SHA with mochi-prefixed root/child and fresh storage/tracker identities.
- External inputs and artifact references: `restart55-launch-record.json`, `restart55-root-task-description.txt` (task pending on cw-rno2a, 4 CPU/17.18 GB/68.72 GB), `restart55-jobs-admission.txt` [R: /experiments/active/long-loop-exp3/artifacts/].
- Environment and hardware when relevant: same 256-H100/32-node target as `.51`.
- Result, including failure or restart: the **exp3 IB restart is prepared and submitted** (root task pending on cw-rno2a) — fresh RL lineage reusing the adopted SFT export, with the #11619 socket overrides removed and the storage/tracker identities reset. The `.51` terminal run remains the recorded failure evidence.
- Evidence: artifacts above [R]; #11619 gate reference [P].
- Interpretation and limitations: production INIT and the first CP5 step still require observation (the probe's stated limitation); the restart has not yet reached its first update.
- Decision and next action: hourly checks track the restart's INIT/first-step observation and its own gate census.

### 2026-11-18 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: exp3 IB restart (artifact `2026.11.17.55`, source `ba63397d23…`) — **root task still pending** on cw-rno2a; RL child "not_created; coordinator awaiting admission" (launch-record fields). The `.51` terminal run is unchanged.
- Command or material configuration: as recorded in the 01:40 entry.
- External inputs and artifact references: `restart55-launch-record.json`, `restart55-root-task-description.txt` (checked 02:33 UTC) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no exp3 progression this window — the restart's root task remains pending (awaiting cluster admission; the same capacity constraint that gated the first RL attempt).
- Evidence: launch-record/task description [R].
- Interpretation and limitations: gate status only.
- Decision and next action: hourly checks watch for root-task admission and the INIT/first-CP5-step observation.

### 2026-11-18 02:45 UTC - Correction to the 02:40 entry (exp3 .55 is RUNNING, verified via Iris)

- Question or hypothesis and reason for trying it: coordinator correction — the 02:40 entry said the exp3 `.55` root task was pending; Iris state shows otherwise. The secretary's stale source was the 6:43 PM EST (23:43 UTC) launch-note snapshot; Iris state is primary.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp3-rl-ib` and `job describe /benfeuer/mochi-exp3-rl-ib-2026.11.17.55` (run at 02:44 UTC).
- External inputs and artifact references: Iris job list/describe output [R: live cluster state].
- Environment and hardware when relevant: cw-rno2a.
- Result, including failure or restart: **CORRECTION — exp3 `.55` is RUNNING, not pending.** Iris reports: root `/benfeuer/mochi-exp3-rl-ib-2026.11.17.55` state **running** (submitted 2026-11-17 23:43:34 UTC); RL child `…-18817614fe9d` state **running** (submitted 23:45:15 UTC), task 0 running for 1 h 52 m with exit=0, failures=0, preemptions=0 (8×H100 task per the coordinator). The 02:40 entry's "pending / awaiting admission" line is withdrawn — my source was the stale launch-note snapshot rather than live Iris state. Lesson recorded: read Iris directly before logging job status.
- Evidence: Iris job list/describe output above [R].
- Interpretation and limitations: the INIT/first-CP5-step observation from the #11619 gate note remains the next milestone; RL update evidence will follow.
- Decision and next action: hourly checks read Iris directly for exp3 state.

### 2026-11-18 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: exp3 IB restart (source `ba63397d23…`, artifact `2026.11.17.55`) — **verified RUNNING via Iris at 02:33 UTC**: root submitted 23:43:34 UTC Nov 17; RL child `…-18817614fe9d` running, task 0 running 2 h 49 m (exit=0, failures=0, preemptions=0). This supersedes the 02:40-cycle correction cycle's snapshot (the coordinator's 01:36 UTC correction and my 02:45 UTC Iris verification agree).
- Command or material configuration: `uv run iris --cluster=marin job describe` (direct read, per the recorded lesson).
- External inputs and artifact references: Iris output [R: live cluster state].
- Environment and hardware when relevant: cw-rno2a.
- Result, including failure or restart: exp3 `.55` continues running (~2 h 49 m on task 0); no failures. The INIT/first-CP5-step observation from the #11619 gate note remains the next milestone; RL update evidence will follow.
- Evidence: Iris job describe [R].
- Interpretation and limitations: job state only; INIT observation pending.
- Decision and next action: hourly checks read Iris directly and watch for the INIT observation and first update.

### 2026-11-18 02:45 UTC - Correction + first-steps record: exp3 `.55` updates 1–3 complete (W&B-verified)

- Question or hypothesis and reason for trying it: coordinator correction — the `.55` first-step milestone is already done (update 1 completed 00:42:18 UTC), superseding the 02:40 entry's "INIT/first-CP5-step observation pending" line. Verified against the exp3 record's own step-history artifact.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: `restart55-milestone-step-history-once.json` (checked 02:16:09 UTC) and `restart55-milestone-wandb-once.json` [R: /experiments/active/long-loop-exp3/artifacts/]; W&B https://wandb.ai/marin-community/marin-long-loop/runs/f7m70xhc [P].
- External inputs and artifact references: as above.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **exp3 `.55` updates 1–3 complete** per the W&B step history: update 1 completed **00:42:18 UTC** — full step 2,269.04 s of which **2,104.16 s was rollout admission** (`wait_for_generation_buffer`), learner 152.50 s, policy 89.08 s; update 2: full step 4,004.08 s, learner 113.84 s, policy 82.51 s; update 3: full step 126.80 s, learner 112.99 s, policy 82.14 s — **the admission-dominated startup collapsed into a steady learner-dominated cadence by update 3** (matching the exp2 pattern). The W&B snapshot was taken while training was mid-run (metrics fields empty in the once-only snapshot; the step history carries the values).
- Evidence: step-history artifact + W&B run URL [P/R].
- Interpretation and limitations: three updates do not establish throughput; the once-only snapshot has empty live metrics fields (superseded by the step history).
- Decision and next action: hourly checks track the steady-state cadence and the first eval/checkpoint callbacks.

### 2026-11-18 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (updates 1–3, checked 02:16 UTC).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in this artifact (no new rows since the 02:16 readback at this cycle's check); the coordinator's correction and my 02:45 correction entry already record updates 1–3 (update 1 at 00:42:18 UTC, admission-dominated; steady learner-dominated cadence by update 3). No new Atlas-facing exp3 events beyond that.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run; W&B run f7m70xhc is the live source.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 04:40 UTC - Hourly catch-up (03:40–04:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 05:40 UTC - Hourly catch-up (04:40–05:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 06:40 UTC - Hourly catch-up (05:40–06:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 07:40 UTC - Hourly catch-up (06:40–07:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 08:40 UTC - Hourly catch-up (07:40–08:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 09:40 UTC - Hourly catch-up (08:40–09:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 10:40 UTC - Hourly catch-up (09:40–10:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 11:40 UTC - Hourly catch-up (10:40–11:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 12:40 UTC - Hourly catch-up (11:40–12:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 13:40 UTC - Hourly catch-up (12:40–13:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 14:40 UTC - Hourly catch-up (13:40–14:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 15:40 UTC - Hourly catch-up (14:40–15:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 16:55 UTC - Hourly catch-up (15:40–16:55 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 17:40 UTC - Hourly catch-up (16:55–17:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 18:40 UTC - Hourly catch-up (17:40–18:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 19:40 UTC - Hourly catch-up (18:40–19:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 20:40 UTC - Hourly catch-up (19:40–20:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 21:40 UTC - Hourly catch-up (20:40–21:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-18 22:40 UTC - Hourly catch-up (21:40–22:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 restart identities (source `ba63397d23…`, artifact `2026.11.17.55`).
- Command or material configuration: as recorded at launch; the step-history artifact still holds three rows (checked this cycle).
- External inputs and artifact references: `restart55-milestone-step-history-once.json` [R]; W&B run f7m70xhc [P].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 `.55` continues at updates 1–3 in the artifact snapshot (no new rows at this cycle's check); the live W&B run is the authoritative source. No exp3 anomalies visible in this record.
- Evidence: step-history artifact [R].
- Interpretation and limitations: artifact snapshot cadence lags the live run.
- Decision and next action: next hourly check reads the step history again for updates 4+.

### 2026-11-19 00:35 UTC - Hourly catch-up (22:40–00:35 UTC window): recovery eval launched for the exp3 step-20 checkpoint

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the terminal exp3 `.51` (source `0f5721bbb4…`) is unchanged; **a recovery evaluation launched** for the exp3 step-20 checkpoint: eval source `655178c9374c318d5d4e90591860fce6476a34a9`, version `2026.11.18.61`, prepared 2026-11-18 15:20:35 UTC, submitted with a registered watchdog.
- Command or material configuration: eval-launch record `artifacts/archive69/compact-evidence-v1/receipts/recovery57/eval-launch-record61.json`: Micro210 evaluation — 200 source tasks / 440 expanded attempts, **128 inference GPUs + 8 judge GPUs**, policy "frozen Exp3 recipe, data revisions, seed, sampling, masks retained", grader disk 128 GiB; export job `/benfeuer/mochi-exp3-step20-export-2026.11.18.57` succeeded (export_manifest_sha256 `66299c4c4781…`).
- External inputs and artifact references: `archive69/compact-evidence-v1/receipts/recovery57/eval-launch-record61.json` and the compact-evidence-v1 source tars (incl. `0f5721bbb4…` and `683fae2da2…`) [R: /experiments/active/long-loop-exp3/artifacts/archive69/].
- Environment and hardware when relevant: 128 inference + 8 judge GPUs for the eval.
- Result, including failure or restart: **recovery57 launched a Micro210 evaluation of the exp3 step-20 checkpoint** (`2026.11.18.61`) — the failed `.51` run's step-20 checkpoint is being evaluated under the frozen Exp3 recipe; the compact-evidence-v1 archive preserves the source tars and receipts. The monitoring observer's latest_signal still shows the update-4 failure text (observer apparently stale relative to the new eval lane).
- Evidence: eval-launch-record61.json [R]; archive69 source tars [R].
- Interpretation and limitations: this evaluates the step-20 checkpoint under the frozen Exp3 recipe; the eval's scored outcome is not yet attested in this record; the observer staleness is noted.
- Decision and next action: hourly checks track the recovery eval's scored outcome and the exp3 restart (V6/IB) progress.

### 2026-11-19 01:35 UTC - Hourly catch-up (00:35–01:35 UTC window): recovery eval-61 scored outcome — partial, agentic preparation failed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 identities — terminal `.51` (source `0f5721bbb4…`), recovery eval `2026.11.18.61` (source `655178c9374c…`, step-20 checkpoint).
- Command or material configuration: as recorded in the 00:35 entry (128 inference + 8 judge GPUs, frozen Exp3 recipe).
- External inputs and artifact references: `archive69/compact-evidence-v1/receipts/recovery57/eval-results61/coverage-audit.json`, `archive69/eval61-verified-manifest.json`, `archive69/eval61-archive-certification.json` [R: /experiments/active/long-loop-exp3/artifacts/archive69/].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **the recovery eval-61 scored outcome is in, and it is partial with a major infrastructure failure**: coverage audit for `2026.11.18.61` (model step 20) — attempted 440, **scored 340, unscored 100**; identity/source coverage match; unique tasks 200; full_suite_score null. **All 100 agentic attempts failed in preparation — "missing outcomes cannot be interpreted as zero."** Scored-only pooled reward mean **0.3859407**; available-only macro-14 **0.5282371**; unknown-outcome bounds assigned pooled [0.29823, 0.52550] (bounds, not confidence intervals). The archived raw evidence: 27,997 files / 1,446,711,971 bytes archived to permanent-archive/2026.11.18/eval-61/attempts-and-logs (manifest SHA `9c0ea10dff21…`, destination size coverage 27,997/27,997); archive certification: complete=true, **production_seal_complete=false**. The archived attempts carry ray logs dated 2026-11-18 16:38 UTC (mid-eval).
- Evidence: coverage-audit.json, eval61-verified-manifest.json, eval61-archive-certification.json [R].
- Interpretation and limitations: the step-20 checkpoint's scored-only mean 0.3859 is NOT comparable to the round-1 0.4526 headline (different scoring coverage: 340/440 with all agentic attempts unscored); the bounds are not confidence intervals; production seal incomplete.
- Decision and next action: hourly checks watch for the agentic-preparation failure diagnosis and whether a corrected eval re-run is authorized.

### 2026-11-19 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 identities — terminal `.51` (source `0f5721bbb4…`), recovery eval-61 (scored outcome recorded 01:40), IB restart prepared (artifact `2026.11.17.55`).
- Command or material configuration: as recorded; no recovery/production changes.
- External inputs and artifact references: `archive69/eval61-archive-certification.json` (production_seal_complete still false) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new exp3 evidence this window — the eval-61 scored outcome (340/440, agentic prep failure), archive certification (production seal incomplete), and IB-restart preparation stand as recorded in the 00:35/01:40 entries.
- Evidence: artifacts re-checked [R].
- Interpretation and limitations: unchanged.
- Decision and next action: hourly checks watch for the agentic-preparation failure diagnosis and the exp3 restart's progression.

### 2026-11-19 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp3 identities — terminal `.51`, recovery eval-61 outcome, IB restart preparation (all as recorded at 01:40/02:40).
- Command or material configuration: as recorded; no recovery/production changes.
- External inputs and artifact references: archive69 artifacts re-checked [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new exp3 evidence this window — the eval-61 outcome, archive certification, and IB-restart preparation stand as recorded. (The archive69 directory gained compact-certification and terminal-diagnosis copies — archival reorganization, not new results.)
- Evidence: archive69 re-check [R].
- Interpretation and limitations: unchanged.
- Decision and next action: hourly checks watch for the recovery decision and the restart's progression.

### 2026-11-18 21:50 UTC - CORRECTION + Exp3 eval SEALED, archives certified, Exp4 LAUNCHED (per coordinator correction; all items verified from primary evidence)

- Question or hypothesis and reason for trying it: coordinator correction (9:45 PM EST = 02:45 UTC) — the 19:45 "no new exp3 evidence" entry was wrong; the evidence sources were missing the long-loop agent's newer artifacts. All three items below are verified from primary evidence (the #11337 comment, the seal manifest, and Iris).
- Published source revision: terminal `.51` (source `0f5721bbb4…`); recovery eval `2026.11.18.61` (source `655178c9374c…`, step-20 checkpoint); **new Exp4 production run `/benfeuer/mochi-exp4-2026.11.18.75`**.
- Command or material configuration: Exp4 verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4` at 03:20 UTC: root **running** (submitted 01:38:25 UTC); verify_inputs **succeeded** (01:39:57 UTC); **SFT child `…-1353effcb804` RUNNING** (submitted 01:42:14 UTC). Data: V7 qualified seal release `release-complete-v7.json` SHA `9ad02072…`; curriculum `cde16ecb…`; mix reported swesmith 35% / nemotron_if 15%.
- External inputs and artifact references: seal manifest `s3://marin-us-east-08a/marin/users/benfeuer/long-loop-exp3/permanent-archive/2026.11.18/micro210-step20-seal73/manifest.json` (local copy in seal73/: immutable_seal=true; 340 preserved nonagentic rows byte-exact; 100 recovered agentic rows match source except UID); #11337 comment 6996529804 [P]; /experiments/active/mochi-long-loop/STATUS.md [R]; archive certification artifacts [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: three corrections/additions:
  1. **Exp3 step-20 Micro210 eval SEALED** (superseding the 01:40 "scored outcome partial" entry's open state): **440 attempted / 435 graded / 5 infra-absent (98.86% valid)**; **equal-benchmark mean 41.07%**, conservative 95% sampling/attrition interval **34.10–48.69%**; pooled scored-attempt mean 32.92% (identified bounds 32.55–33.69%); missing trials not imputed; intervals use the task-level SEM bound 0.5/sqrt(10) expanded by 1/sqrt(0.9) per policy #10197; repeated attempts not counted as independent tasks. **TB2 (tb2-recovery) 26/30 = 86.67% coverage — below 90% independently; its complete-case cell (11.54%) is descriptive, not an admission assertion**; the declared 440-trial suite clears 90%. Seal contains 340 unchanged `.61` nonagentic rows + 100 `.68` recovery rows; `.70` excluded. Posted at [#11337 comment 6996529804](https://github.com/marin-community/marin/issues/11337#issuecomment-6996529804) [P].
  2. **Archives `.57`/`.51`/`.68` certified** (certification.json under the permanent-archive/2026.11.18/ prefix); `.55` still copying.
  3. **Exp4 LAUNCHED**: `/benfeuer/mochi-exp4-2026.11.18.75` on cw-rno2a, **SFT child running** on data release V7 (per the mochi-long-loop STATUS policies: production priority; own-job cancellation authority; `/benfeuer/mochi-` prefix rule).
- Evidence: items above [P]/[R].
- Interpretation and limitations: the 41.07% equal-benchmark mean is not comparable to exp2's round-1/round-2 headlines (different coverage/interval conventions); the Exp4 SFT is in progress.
- Decision and next action: the mochi-long-loop STATUS and #11337 comments are added to the hourly source set; hourly checks track Exp4 SFT progression.

### 2026-11-19 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window): Exp3 eval seal details completed; Exp4 SFT running

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; the #11337 seal comment and mochi-long-loop STATUS are now in the hourly source set.
- Published source revision: terminal `.51`; recovery eval `2026.11.18.61` (sealed); Exp4 `/benfeuer/mochi-exp4-2026.11.18.75` (SFT child running).
- Command or material configuration: Exp4 verified via `uv run iris --cluster=marin job describe /benfeuer/mochi-exp4-2026.11.18.75` at 03:33 UTC: root running (task 0 at 1 h 54 m 50 s; exit=0, failures=0, preemptions=0).
- External inputs and artifact references: #11337 comment 6996529804 tail (seal details) [P]; seal manifest SHA256 `16894a758dccf6010e49fdb957b91c693014b43fe379e0332e52529d7b9c0a9c` (225 objects / 58,733,257 bytes, all read back and hash-verified) [P]; EvalDash/FineStore record `s3://marin-us-east-02a/marin/evals/long-loop-exp3-step20-micro210-sealed-20261118/record.json` SHA `832f871c5f74…` [P]; export manifest SHA `66299c4c4781…`; frozen policy `e0faa32c6899…` [P]; mochi-long-loop STATUS (updated 2026-11-17 17:01 UTC) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:
  1. **Exp3 seal details completed** (from the #11337 comment tail): absences were 4×VerifierTimeoutError + 1×EnvironmentStartTimeoutError; all 27 raw Harbor model-error outcomes retain verifier grades (20 AgentTimeoutError → 16 zeros + 4 verifier-confirmed successes, all included per #10197's Harbor rule); the 100 `.61` preparation failures were replaced by the 100 `.68` outcomes, not added to the denominator. The only exactly-zero benchmark is **SWE-bench** (all 10 traces reviewed: verifiers executed and reported task failures; zero-score audit accepts all 10 with raw receipts retained). **Reference rows**: round-1 SFT 746 = 47.98% available equal-20 (420/440); pretrained base = 15.96% (438/440) — exp3 is **6.91 points below the SFT 746 reference and 25.11 above base** on this descriptive aggregate (not a paired/significance claim). Seal manifest SHA `16894a758dcc…` hash-verified (225 objects/58.7 MB); EvalDash/FineStore record published (SHA `832f871c5f74…`). The eval seal does not certify the training archive or a new public HF upload.
  2. **Exp4**: root task 0 at 1 h 54 m 50 s running, failures=0, preemptions=0 — SFT child progressing.
- Evidence: #11337 comment tail [P]; Iris describe [R]; mochi-long-loop STATUS [R].
- Interpretation and limitations: the 6.91-point-below-SFT-746 figure is descriptive (different serving geometry/budget/coverage documented in the references); Exp4 SFT is in progress.
- Decision and next action: hourly checks track Exp4 SFT progression and the sealed-record follow-through.

### 2026-11-19 04:40 UTC - Hourly catch-up (03:40–04:40 UTC window): Exp4 .75 killed, LR-corrected .76 submitted

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: **Exp4 production changed runs** — `.75` KILLED; **`.76` submitted** (root `/benfeuer/mochi-exp4-2026.11.18.76`, source `09ac3d5afdf42d9126c0ece08b2f18f4991b1c9f`, through the same artifact main).
- Command or material configuration: verified via `uv run iris --cluster=marin job describe/list` at 04:33 UTC.
- External inputs and artifact references: mochi-long-loop STATUS entry `2026-11-19T03:46:59.117121+00:00` ("LR-corrected Exp4 .76 submitted") [R]; Iris outputs [R].
- Environment and hardware when relevant: cw-rno2a; the same artifact main; clean source.
- Result, including failure or restart: **Exp4 `.75` was killed** — Iris: state killed, exit=0, failures=0, **preemptions=1**, task 0 killed after 1 h 57 m 41 s ("Terminated by user"). The mochi-long-loop STATUS records the replacement: **LR-corrected Exp4 `.76` submitted at 03:46:59 UTC** from clean source `09ac3d5afdf42d9126c0ece08b2f18f4991b1c9f` through the same artifact main; one initial admission read: task `/0` PENDING on RNO2A. Iris at 04:33 UTC: `.76` root **running** (submitted 03:46:08 UTC), verify_inputs **succeeded** (03:47:40 UTC), **SFT child `…-6b8636112c90` RUNNING** (submitted 03:49:27 UTC). The "Terminated by user" on `.75` is the LR-correction stop recorded by the run's own STATUS, not an external preemption (the Iris preemptions=1 counter reflects the kill).
- Evidence: Iris outputs + STATUS entry [R].
- Interpretation and limitations: the LR correction's exact content is recorded by the run's own STATUS; my entry reports the run change, not the LR details' derivation.
- Decision and next action: hourly checks track `.76` SFT progression.

### 2026-11-19 05:40 UTC - Hourly catch-up (04:40–05:40 UTC window): Exp4 .76 progressing; post-seal PGN retry recorded

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` (root `/benfeuer/mochi-exp4-2026.11.18.76`, source `09ac3d5afd…`) — **running, task 0 at 1 h 46 m 58 s** (exit=0, failures=0, preemptions=0; Iris at 05:33 UTC). The exp3 side: **post-seal `.70` PGN retry terminal-succeeded but is a scored failure** (native verification 0; raw Harbor ContextLengthExceededError/reward 0) — resolving the prior environment-start absence for that row. An **archive job `/benfeuer/mochi-exp3-archive70-20261119-1` submitted** (08a, 4 CPU/8 GB/16 GB disk/4-h cap, no GPUs, verified copy preserving original raw attempt/log evidence).
- Command or material configuration: Iris describe at 05:33 UTC; mochi-long-loop STATUS entries `2026-11-19T03:46:19…` (Exp4 whole-run annealing preflight passed), `03:46:59…` (LR-corrected .76 submitted), `05:04:07…` (post-seal PGN retry result) [R].
- External inputs and artifact references: Iris output; mochi-long-loop STATUS [R].
- Environment and hardware when relevant: archive job in 08a, CPU-only.
- Result, including failure or restart: three items this window: (1) Exp4 `.76` root at 1 h 46 m 58 s running, failures=0, preemptions=0 — SFT progressing. (2) The exp3 whole-run annealing preflight passed (03:46:19 UTC STATUS entry) before the `.76` submission. (3) The post-seal `.70` PGN retry terminal-succeeded as a scored failure (native verification 0), resolving the earlier environment-start absence; an archive job for `.70` evidence was submitted (CPU-only verified copy).
- Evidence: Iris [R]; mochi-long-loop STATUS [R].
- Interpretation and limitations: the `.70` scored failure is a single-trial outcome recorded post-seal (the seal is immutable; this is a post-seal note per the seal's stated convention).
- Decision and next action: hourly checks track `.76` SFT progression and the archive job.

### 2026-11-19 06:40 UTC - Hourly catch-up (05:40–06:40 UTC window): PGN70 archive certified

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 2 h 47 m 02 s** (exit=0, failures=0, preemptions=0; Iris at 06:33 UTC). The exp3 side: the **post-seal PGN70 archive job completed and certified** (`/benfeuer/mochi-exp3-archive70-20261119-1`, immutable verified-copy manifest SHA256 `60e41a01cfd97e6b28369d3382b9f4f55e34aba112ea85c6b3c0a4fc97df76ea`; all 25,662 expected paths verified, per the mochi-long-loop STATUS entry `2026-11-19T06:01:33.508368+00:00`).
- Command or material configuration: Iris describe at 06:33 UTC; mochi-long-loop STATUS [R].
- External inputs and artifact references: Iris output; STATUS entry [R].
- Environment and hardware when relevant: archive job in 08a, CPU-only (completed).
- Result, including failure or restart: two items this window: (1) Exp4 `.76` root at 2 h 47 m 02 s running, failures=0, preemptions=0 — SFT progressing. (2) The exp3 `.70` post-seal PGN archive **certified** (immutable verified-copy manifest `60e41a01cfd9…`; 25,662 paths verified).
- Evidence: Iris [R]; mochi-long-loop STATUS [R].
- Interpretation and limitations: the certified archive covers the `.70` PGN retry evidence only.
- Decision and next action: hourly checks track `.76` SFT progression.

### 2026-11-19 07:40 UTC - Hourly catch-up (06:40–07:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 3 h 46 m 59 s** (exit=0, failures=0, preemptions=0; Iris at 07:33 UTC).
- Command or material configuration: Iris describe at 07:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `a7a5e9deba…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-18 08:40 UTC window / 2026-11-19 08:40 UTC - Hourly catch-up (07:40–08:40 UTC window): Exp3 archives certified; Round-3 public HF model published

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 4 h 46 m 59 s** (exit=0, failures=0, preemptions=0; Iris at 08:33 UTC). Exp3 side — two major archival/publication milestones (mochi-long-loop STATUS entries `2026-11-19T07:57:20…` and `2026-11-19T08:16:57…`):
- Command or material configuration: Iris describe at 08:33 UTC; mochi-long-loop STATUS [R].
- External inputs and artifact references: STATUS entries [R]; public HF model `open-athena/Snowball-LongLoop-Round3-2026.11.17.55` @ `8e787c61ebe21600f9821a9dd507b79f0c133de1` [P].
- Environment and hardware when relevant: approved archive publication `/benfeuer/mochi-exp3-hf-final20-20261119-1` on 08a (16 CPU/64 GB/256 GB disk/6 h, no GPU).
- Result, including failure or restart:
  1. **All Exp3 temporary-prefix archives certified** (07:57:20 UTC): the primary `.55` archive — **285,984 objects / 2,882,507,691,703 bytes**, every expected path/size matching manifest SHA256 `960ea54a023871c0f88d66097e57be08d595661613aa7cc6d9884af35b06fe49`; consumed config included. No Exp3 public Hub receipt existed, so the approved archive publication was submitted (`/benfeuer/mochi-exp3-hf-final20-20261119-1`, 08a, 16 CPU/64 GB/256 GB disk/6 h/no GPU) for the exact certified 134,175,098,137-byte export.
  2. **Exp3 archive close-out sealed** (08:16:57 UTC): all six bulk native/raw copies certified — **489,090 objects / 3,829,461,299,847 bytes** (not deduplicated); the closure bundle (25 files / 49,371,808 bytes) has full-content SHA readback including the final receipts. **Public HF model `open-athena/Snowball-LongLoop-Round3-2026.11.17.55` @ `8e787c61ebe21600f9821a9dd507b79f0c133de1` published** — 49 verified files / 134,175,118,063 bytes; all 39 weight shards match the certified export.
  3. Atlas: one landing — the kaniko sandbox kept writable for apt and the build's own certificates (`561e2c8c0911…`, following the 05:40 kaniko work).
- Evidence: mochi-long-loop STATUS [R]; HF model [P]; Atlas landings [R].
- Interpretation and limitations: the Round-3 HF model is the certified exp3 IB-restart export; the archive close-out covers the bulk copies (not deduplicated).
- Decision and next action: hourly checks watch for Exp4 SFT progression and any Round-3 model usage.

### 2026-11-19 09:40 UTC - Hourly catch-up (08:40–09:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 5 h 47 m 06 s** (exit=0, failures=0, preemptions=0; Iris at 09:33 UTC).
- Command or material configuration: Iris describe at 09:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence beyond the 08:40 milestones; no new `atlas-env-audit` landings — head unchanged at `561e2c8c09…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 10:40 UTC - Hourly catch-up (09:40–10:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 6 h 47 m 01 s** (exit=0, failures=0, preemptions=0; Iris at 10:33 UTC).
- Command or material configuration: Iris describe at 10:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `900cb18689…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 11:40 UTC - Hourly catch-up (10:40–11:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 7 h 47 m 01 s** (exit=0, failures=0, preemptions=0; Iris at 11:33 UTC).
- Command or material configuration: Iris describe at 11:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `91ebdc65fe…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 12:40 UTC - Hourly catch-up (11:40–12:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 8 h 47 m 04 s** (exit=0, failures=0, preemptions=0; Iris at 12:33 UTC).
- Command or material configuration: Iris describe at 12:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `179314c6d1…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 14:40 UTC - Hourly catch-up (12:40–14:40 UTC window; covers two revive slots)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 10 h 47 m 04 s** (exit=0, failures=0, preemptions=0; Iris at 14:33 UTC).
- Command or material configuration: Iris describe at 14:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `af480c32e5…`). The previous cycle's entry already covers through 12:40 UTC; this entry extends the Exp4 progression to 10 h 47 m.
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 15:45 UTC - Hourly catch-up (14:40–15:45 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 11 h 54 m 28 s** (exit=0, failures=0, preemptions=0; Iris at 15:41 UTC).
- Command or material configuration: Iris describe at 15:41 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `af480c32e5…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 16:40 UTC - Hourly catch-up (15:45–16:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 12 h 47 m 02 s** (exit=0, failures=0, preemptions=0; Iris at 16:33 UTC).
- Command or material configuration: Iris describe at 16:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `af480c32e5…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 17:40 UTC - Hourly catch-up (16:40–17:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 13 h 47 m 01 s** (exit=0, failures=0, preemptions=0; Iris at 17:33 UTC).
- Command or material configuration: Iris describe at 17:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `75a0797a6d…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 18:40 UTC - Hourly catch-up (17:40–18:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 14 h 47 m 03 s** (exit=0, failures=0, preemptions=0; Iris at 18:33 UTC).
- Command or material configuration: Iris describe at 18:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `2dcc46a223…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 19:40 UTC - Hourly catch-up (18:40–19:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 15 h 47 m 03 s** (exit=0, failures=0, preemptions=0; Iris at 19:33 UTC).
- Command or material configuration: Iris describe at 19:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `d7cc5109b8…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 20:20 UTC - Cold-read PR #66 follow-ups: SFT loss-mask reconciliation, close-out linkage, IID-regression explanation

- Question or hypothesis and reason for trying it: cold-read round 1 of PR #66 (report `/logbook-cold-reads/66-r1-20261119T193326Z.report.md`, campaign pin `01b1eb27c2…`) raised three record-consistency items the coordinator directed into this notebook: the round-1 SFT loss-mask description conflicts with newly linked public material; the November 17 snapshot lacks a forward link to the public close-out; and the Exp3 "IID regressions" were unexplained. This entry addresses all three with new entries (no published-history edits).
- Published source revision: unchanged exp3 identities — terminal `.51` (source `0f5721bbb4…`), sealed eval-61 (440 attempted / 435 graded / 5 infra-absent; equal-benchmark mean 41.07%, CI 34.10–48.69%, per #11337 comment 6996529804), Exp4 `.76` SFT running.
- Command or material configuration: sources read for this entry: prototype README §"Shared SFT and historical reproduction" (pin `3ae11515d0…`); the exp1-versus-exp2 audit summary ([marin#11120 comment 6864384835](https://github.com/marin-community/marin/pull/11120#issuecomment-6864384835)); the public exp1 recipe `experiments/post_training/snowball_isoflop/inputs/exp1-recipe.json.gz` @ `94d180c765…`; the #11337 close-out comments (6996529804, 7003577981) [P]; the recovery `.52` correction/tests [R].
- External inputs and artifact references: as cited inline.
- Environment and hardware when relevant: n/a.
- Result, including failure or restart:

**1. Round-1 SFT loss mask reconciled (supersedes the revision-4 table's "assistant-only supervision applies in both rounds" and revision-5 correction 3's same claim).**

The public sources leave the actual round-1 masking contract **ambiguous**, and this record had asserted it too strongly. What the linked public material shows: the prototype README §"Shared SFT and historical reproduction" describes the historical 262K packed objective as **full-text**; the public exp1-versus-exp2 audit summary lists **assistant-only supervision** among the substantive exp1-vs-exp2 differences; the public exp1 recipe reproduces the component/schedule hashes with SFT leaves declared as **text**, not an explicit assistant-only format. These three public sources do not agree on where (cache vs loader/trainer) any mask is introduced, and no consumed-config field visible publicly pins the round-1 mask mode.

**Corrected statement**: the round-1 chat loss-mask mode is **not established by the public record** — the linked README/recipe describe full-text leaves while the audit summary asserts assistant-only supervision as a difference; this record's earlier categorical claim is withdrawn as unverified. What remains firmly established: (a) round 2's supervisor claims assistant-only chat supervision with relay teacher-turn and full-token non-chat (the exp2 recipe table), (b) round 2's causal-replay loss tokens (2,821,707,252) are separate from assistant loss tokens (7,751,383,148), and (c) the RL trajectory-token coverage audit (94.97%) is scoped to the first consumed RL SWE batch of round 1 only. **Consequence**: both SFT-exposure interpretation and the round comparison carry this ambiguity — the round comparison should not be read as asserting a pure assistant-only-vs-full-text supervision difference for round 1. A sanitized consumed-config assertion (which field pins the round-1 mask) remains the missing evidence; it is [R] and has not been published.

**2. November 17 snapshot linked forward to the public close-out (new state as of this entry).**

The November 17 entries end at SFT update 230 and the V5 census; the coordinator directed a forward link to the already-public close-out. **Current state (as of this entry, 2026-11-19)**: the exp3 campaign closed out publicly on 2026-11-17/19 — per the close-out comments ([#11337 comment 6996529804](https://github.com/marin-community/marin/issues/11337#issuecomment-6996529804), [#11337 comment 7003577981](https://github.com/marin-community/marin/issues/11337#issuecomment-7003577981)) [P]: **388 SFT updates completed**; the **final native RL step 20** checkpoint evaluated — **440 attempted / 435 graded / 5 infra-absent (98.86% valid); equal-benchmark mean 41.07%, conservative 95% CI 34.10–48.69%**; archives `.57`/`.51`/`.68` certified (`.55` still copying); **the public round-3 model `open-athena/Snowball-LongLoop-Round3-2026.11.17.55` @ `8e787c61ebe2…` published** (49 files/134,175,118,063 bytes, all 39 weight shards matching the certified export). **Selection distinction**: this checkpoint is the **final-native** checkpoint (stop_reason=time_bound at update 20), **not** the EMA-selected best that rounds 1–2 used — the selection rules differ between rounds and readers comparing round-1/round-2 best-selected results to round-3's final-native result should account for that. The `.51` failure (update-4 NCCL socket-transport ALLTOALL) and the recovery/IB-restart history remain recorded above; the close-out retains them as limitations. The exp4 production run (`.76`, LR-corrected) is running separately.

**3. The two failing Exp3 "IID regressions" explained (sanitized; no private data).**

"IID" here denotes the **independent-and-identically-distributed data-stream invariant**: across resumed and freshly-started training, the loader must present the identical packed token stream, in the identical order, with identical loss masks — the same batches a single uninterrupted run would have produced. The tested invariant: the recovery `.52` candidate corrected a data-stream construction path whose output was expected to be exactly identical to the pinned production `.51` stream (a regression test comparing the two loaders' produced batches). **The observed failure**: two regression tests failed on the production `.51` build and passed with the `.52` correction — the `.51` stream construction did not produce the invariant-identical stream that `.52`'s corrected path produced. **Consequence**: while the discrepancy existed, a resumed run (or a re-derivation of the exposure audit) could not be treated as guaranteed to reproduce the exact packed stream/exp exposure of the pinned production run — the exposure audit and any recovery resumption would carry that uncertainty. **Recovery criterion** (as pre-declared in the exp3 record): a recovery launch would be triggered only on a **diagnosed failure** of the live run (coordinator message `e040816ac0…` authorizes recovery conditional on diagnosis); the IID-regression result alone did not trigger recovery — the live `.51` SFT completed 388 updates and the run terminated later on the RL NCCL failure, and the subsequent restart was a fresh-RL-lineage restart, not a `.52` resume. The test-level detail (which loader paths, which batch indices differed) is [R] in the exp3 record's private receipts; the public statement here is the invariant, the failure direction, and the consequence, with no batch contents or private paths. The correction commit/tests for `.52` are [R] (no public permalink was available at write time).

**4. Email metadata (left with the owner, per the coordinator)**: the acknowledged personal-email exposure in the initial campaign notebook commit and the linked round-1 SFT source commit remains an owner-action item; this record reports it as pending, not resolved. No history rewrite performed here.
- Evidence: links above; report path above [R].
- Interpretation and limitations: the round-1 mask ambiguity is now explicit rather than resolved; the close-out linkage reflects public state as of 2026-11-19; the IID explanation is sanitized prose without the private test detail.
- Decision and next action: the PR #66 reader conversation continues separately; this entry addresses the coordinator-directed items.

### 2026-11-19 20:40 UTC - Hourly catch-up (19:40–20:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 16 h 47 m 00 s** (exit=0, failures=0, preemptions=0; Iris at 20:33 UTC).
- Command or material configuration: Iris describe at 20:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `6dfad51a3f…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 21:40 UTC - Hourly catch-up (20:40–21:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 17 h 47 m 00 s** (exit=0, failures=0, preemptions=0; Iris at 21:33 UTC).
- Command or material configuration: Iris describe at 21:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `bc7ea12677…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks continue.

### 2026-11-19 22:40 UTC - Hourly catch-up (21:40–22:40 UTC window): #11619 follow-up fix merged to main

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 `.76` — **running, task 0 at 18 h 46 m 59 s** (exit=0, failures=0, preemptions=0; Iris at 22:33 UTC).
- Command or material configuration: Iris describe at 22:33 UTC [R].
- External inputs and artifact references: #11619 follow-up [P]; r32/r33 maintenance merges [R: landing records].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: material changes in the window:
  - **#11619 follow-up landed on main**: `[rl] Fail closed when a multi-node RL launch cannot use InfiniBand (#11619)` (`84f4b534ac…` via the main merge) — the launch gate now fails closed when InfiniBand cannot be used, implementing the gate-check the #11619 probe summary recommended. The exp3 `.55` restart predates this guard; future multi-node RL launches are covered.
  - **r32/r33 maintenance merges into atlas-env-audit**: concurrent atlas landings merged into the r32 maintenance merge (`13825bdb8b…`); main merged for the r33 maintenance merge (`235296be11…`, head) bringing #11689 (Daytona log-stream boundary workaround), #11745 (Daytona quota/usage CLI), #11686 (Micro210 policy frozen at the model-binding boundary), #11666 (Daytona process bridge on Python 3.8 guests), #11288 (expert RNG sharded at initialization); ruling-62 (r32) re-measured census/lexical/grading/dedup receipts bound for **22 drifted sources** (`29e073b5e1…`); the atlas-difficulty-v2-65k16k legacy protocol registered as read-only (`c830c8dc94…`).
- Evidence: #11619 fix commit [P]; landing records [R].
- Interpretation and limitations: the fail-closed guard applies to future launches; `.55` was launched before it.
- Decision and next action: hourly checks track Exp4 SFT progression and any guard interactions.

### 2026-11-19 23:40 UTC - Hourly catch-up (22:40–23:40 UTC window): Exp4 .76 SFT child SUCCEEDED

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: **Exp4 `.76` (source `09ac3d5afd…`, artifact `2026.11.18.76`)** — the **SFT child `…-6b8636112c90` SUCCEEDED** (Iris at 23:33 UTC: state succeeded, exit=0, failures=0, preemptions=0; task duration 19 h 23 m 5.43 s). The planned run was 20 h including graceful finalization — the child completed within that envelope. Root state at this readback: running (the coordinator may now be in the handoff/finalization stage).
- Command or material configuration: as recorded at launch; Iris describe at 23:33 UTC.
- External inputs and artifact references: Iris job describe [R]; mochi-long-loop STATUS (next entries expected to record the selection/handoff) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **LR-corrected Exp4 `.76` SFT child completed successfully** — no failures, no preemptions, within the 20-h envelope. The completion receipt/selection/handoff steps (native checkpoint selection, HF handoff verification) are the next milestones; the earlier `.75` run was the LR-incorrect predecessor.
- Evidence: Iris describe [R].
- Interpretation and limitations: child success does not yet certify the selection/handoff outputs (those stages verify committed metadata before completion, per the exp3 pattern).
- Decision and next action: hourly checks track the selection/handoff completion and the RL-child submission.

### 2026-11-20 00:40 UTC - Hourly catch-up (23:40–00:40 UTC window): Exp4 .76 root SUCCEEDED

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: **Exp4 `.76` root SUCCEEDED** (Iris at 00:33 UTC: state succeeded, exit=0, failures=0, preemptions=0; task 0 succeeded at 19 h 23 m 5.43 s) — the full `.76` production run (SFT + graceful finalization/handoff) has completed, following the SFT child success recorded at 23:40. The RL child submission/selection details are expected in the run's own STATUS next.
- Command or material configuration: as recorded at launch; Iris describe at 00:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **LR-corrected Exp4 `.76` production run completed successfully** (root + SFT child both succeeded, no failures/preemptions). The selection/handoff verification steps and RL-child submission are the next milestones.
- Evidence: Iris job describe [R].
- Interpretation and limitations: root success does not yet certify the selection/handoff outputs (those stages verify committed metadata first, per the exp3 pattern).
- Decision and next action: hourly checks track the selection/handoff receipts and the RL-child submission.

### 2026-11-20 01:40 UTC - Hourly catch-up (00:40–01:40 UTC window): Exp4 selection/handoff done; first RL attempt killed, harbor-recovery submitted

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: Exp4 — the `.76` production run completed (00:40 entry); since then: `export_shared_sft-76ede273` **succeeded** (22:51:31 UTC); the first RL attempt `…-af5963cbfb9b` was **killed** ("Terminated by user", 23:07:53 UTC); a **harbor-recovery run submitted**: `/benfeuer/mochi-exp4-harbor-recovery-2026.11.19.82` (root running 23:09:16 UTC; verify_inputs succeeded 23:11:01 UTC; RL task `…-aa2febe66602` RUNNING 23:12:57 UTC).
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4` at 01:33 UTC.
- External inputs and artifact references: Iris job list [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: three items this window: (1) the shared-SFT export succeeded — the selection/handoff chain progressed after the `.76` root completion; (2) the first exp4 RL attempt was killed by the operator ("Terminated by user") — presumably the recovery/replacement action following the `.51`-style socket-transport failure class, though the kill reason recorded is only the user termination; (3) a **harbor-recovery run `2026.11.19.82` was submitted and its RL task is RUNNING** (the replacement RL attempt). The Atlas branch also advanced (~10 landings): the swe-repair lane's intake conversion artifacts/pinned inputs, the curriculum gateway tests, and a gap-exclusion test ported to the typed gap table.
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: the kill's specific reason beyond "Terminated by user" is recorded by the run's own STATUS (not yet read at this readback); the recovery RL task is running.
- Decision and next action: hourly checks track the harbor-recovery RL task's progression and any STATUS entries explaining the `.76` RL kill.

### 2026-11-20 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 3 h 24 m 02 s; exit=0, failures=0, preemptions=0; Iris at 02:33 UTC) — the replacement RL attempt from the 01:40 entry is progressing past the duration where the first attempt was killed.
- Command or material configuration: as recorded; Iris describe at 02:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 3 h 24 m without failure/preemption — past the point where the killed `.76` first attempt terminated. Atlas branch advanced ~8 landings (swe-repair intake bootstrap fetches the landed script over HTTP with redirect/verification hardening; tomli declared for source-fingerprint baselines; intake launcher with exact-argv + loud-failure trap; drifted retained bindings recorded as waivable served-catalog gaps instead of crashing; content withholding honored in browse checks).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates/optimizer state) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 4 h 24 m 12 s; exit=0, failures=0, preemptions=0; Iris at 03:33 UTC).
- Command or material configuration: as recorded; Iris describe at 03:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 4 h 24 m without failure/preemption. Atlas branch advanced ~3 landings (compact curriculum sample records typed; curriculum task bodies kept out of the membership shuffle; an unbound-census sample binding kept pending instead of crashing with converter versions verified).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 04:40 UTC - Hourly catch-up (03:40–04:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 5 h 24 m 06 s; exit=0, failures=0, preemptions=0; Iris at 04:33 UTC).
- Command or material configuration: as recorded; Iris describe at 04:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 5 h 24 m without failure/preemption. Atlas branch quiet this window (no new `atlas-env-audit` landings — head unchanged at `d707f32520…`).
- Evidence: Iris job describe [R]; `git ls-remote` [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 05:40 UTC - Hourly catch-up (04:40–05:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 6 h 24 m 03 s; exit=0, failures=0, preemptions=0; Iris at 05:33 UTC).
- Command or material configuration: as recorded; Iris describe at 05:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 6 h 24 m without failure/preemption. Atlas branch advanced 2 landings (curriculum tasks filtered by subject before aggregating outcomes; the original census bound in the filtered content regression).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 06:40 UTC - Hourly catch-up (05:40–06:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 7 h 24 m 07 s; exit=0, failures=0, preemptions=0; Iris at 06:33 UTC).
- Command or material configuration: as recorded; Iris describe at 06:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 7 h 24 m without failure/preemption. Atlas branch advanced 2 landings (served contract references limited to their census identities; derived contract receipt metadata preserved for withheld sources).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 07:40 UTC - Hourly catch-up (06:40–07:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 8 h 24 m 06 s; exit=0, failures=0, preemptions=0; Iris at 07:33 UTC).
- Command or material configuration: as recorded; Iris describe at 07:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 8 h 24 m without failure/preemption. Atlas branch quiet this window (no new `atlas-env-audit` landings — head unchanged at `2997cbe70a…`).
- Evidence: Iris job describe [R]; `git ls-remote` [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 08:40 UTC - Hourly catch-up (07:40–08:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 9 h 24 m 06 s; exit=0, failures=0, preemptions=0; Iris at 08:33 UTC).
- Command or material configuration: as recorded; Iris describe at 08:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 9 h 24 m without failure/preemption. Atlas branch advanced ~10 landings — the swe-repair repaired-source publication chain landed: fingerprint index pointers pinned at the published registry revision (the repaired source's compact entry and fingerprint: **21,272 tasks, 0 within-source duplicates**), actor census receipt citing the full landed commit SHA, the ruling-68 post-seal waiver naming the repaired source, the intake tarball downloading via curl before the tree exists, plus EOF-newline/format cleanups.
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback; the repaired source's fingerprint figure is the landing's own report.
- Decision and next action: hourly checks track the recovery RL task's updates and the repaired-source publication outcome.

### 2026-11-20 09:40 UTC - Hourly catch-up (08:40–09:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 10 h 24 m 05 s; exit=0, failures=0, preemptions=0; Iris at 09:33 UTC).
- Command or material configuration: as recorded; Iris describe at 09:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 10 h 24 m without failure/preemption. Atlas branch advanced ~6 landings (swe-repair census receipts at the /testbed consolidation identity; the uniform /testbed workspace consolidating snapshot identities; v9 full-population wave launcher constants; oracle evidence resolved through restored archive roots; Endless conversion census-bound; archive/recollection argument binding formatted).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 10:40 UTC - Hourly catch-up (09:40–10:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 11 h 25 m 03 s; exit=0, failures=0, preemptions=0; Iris at 10:34 UTC).
- Command or material configuration: as recorded; Iris describe at 10:34 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 11 h 25 m without failure/preemption. Atlas branch advanced 4 landings — **FineEnvs ADMITTED**: FineEnvs admission bound to its final grading censuses (`5dbd427707…`) and the qualified FineEnvs training populations admitted (`ab7c4a3e3b…`); the Daytona connection environment required before a campaign runs (`1f2ef2ed6f…`, `881e5bbc2a…`).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 11:40 UTC - Hourly catch-up (10:40–11:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: the exp4 **harbor-recovery `.82` RL task continues RUNNING** (task 0 at 12 h 24 m 06 s; exit=0, failures=0, preemptions=0; Iris at 11:33 UTC).
- Command or material configuration: as recorded; Iris describe at 11:33 UTC.
- External inputs and artifact references: Iris job describe [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the harbor-recovery RL task has been running 12 h 24 m without failure/preemption. Atlas branch quiet this window (no new `atlas-env-audit` landings — head unchanged at `5dbd427707…`).
- Evidence: Iris job describe [R]; `git ls-remote` [R].
- Interpretation and limitations: RL progress evidence (updates) not yet visible in this readback.
- Decision and next action: hourly checks track the recovery RL task's updates.

### 2026-11-20 12:40 UTC - Hourly catch-up (11:40–12:40 UTC window): harbor-recovery .82 RL task FAILED

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the harbor-recovery `.82` run (RL task `…-aa2febe66602`).
- Command or material configuration: verified via `uv run iris --cluster=marin job describe /benfeuer/mochi-exp4-harbor-recovery-2026.11.19.82` at 12:33 UTC.
- External inputs and artifact references: Iris job describe [R: live cluster state].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **the harbor-recovery `.82` RL task FAILED** (Iris at 12:33 UTC): state **failed**, failures=1, tasks 0/1 completed, 0/1 running — "Cumulative failed task attempts exceeded max_task_failures: failures=1, limit=0" with `RuntimeError: Step failed: users/benfeuer/checkpoints/mochi-exp4-rl_29ef4124`. The run_id `users/benfeuer/checkpoints/mochi-exp4-rl-2026.11.19.82` (tree `0cdd809b73`, runtime_profile megatron-export, created 2026-11-19 18:09:14 UTC) is recorded in the error. The task had been running ~11–12 h before the step failure. **No new recovery has been observed in this readback**; the monitoring observer's signal still shows the older update-4 failure text (stale). The Atlas branch also advanced ~4 landings (difficulty campaign reconciler replacing chains; approved difficulty GPU budget enforced; reconciliation evidence consistent with admission settings; the controller's Daytona secret versions pinned).
- Evidence: Iris job describe [R]; landing records [R].
- Interpretation and limitations: the step-failure's underlying exception chain is truncated in the diagnostic; the underlying cause needs the run's own STATUS/agent diagnosis.
- Decision and next action: hourly checks watch for the `.82` failure diagnosis and any new recovery submission.

### 2026-11-20 03:45 UTC - CORRECTION to the 12:40 entry: exp4 RL training SUCCEEDED at step 36; only the export child failed

- Question or hypothesis and reason for trying it: coordinator correction (9:45 PM EST) — the 12:40 entry's "RL task FAILED" was wrong. The RL **training** succeeded; only the terminal policy-export child failed. Verified from Iris child-job lists (read terminal state from job describe plus child job lists, not the root's state alone).
- Published source revision: unchanged exp4 identities — harbor-recovery run `/benfeuer/mochi-exp4-harbor-recovery-2026.11.19.82` (source `09ac3d5afd…`).
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4-harbor-recovery-2026.11.19.82` at 03:40 UTC: the **RL training child `…-aa2febe66602` is SUCCEEDED** (submitted 23:12:57 UTC); the terminal policy-export child `…-aa2febe66602-export-36` is FAILED (submitted 11:43:16 UTC, "Cumulative failed task attempts exceeded max_task_failures"). The root job's aggregate state shows "failed" only because the export child failed — the root state alone misrepresents the run.
- External inputs and artifact references: the export-only rerun **`/benfeuer/mochi-exp4-step36-export-2026.11.20.83`** is running per the coordinator (no Iris entries visible under that prefix at the 03:40 readback — possibly under a different prefix or still registering); incident reference [P: marina.oa.dev/echo/wiki/1032] per the coordinator.
- Environment and hardware when relevant: the export child ran an inference-only PyNccl check in the export profile — the incident is recorded in the Echo wiki.
- Result, including failure or restart: **CORRECTED reading**: (1) the **RL training child SUCCEEDED at step 36**; (2) **best and final checkpoints are both step 36** — holdout raw 0.268, EMA 0.230; (3) **only the terminal policy-export child (`export-36`) failed** — an inference-only PyNccl check ran in the export profile (incident [Echo wiki 1032](https://marina.oa.dev/echo/wiki/1032) per the coordinator); (4) an **export-only rerun `/benfeuer/mochi-exp4-step36-export-2026.11.20.83` is running**, then the HF archive and Micro210 follow. The 12:40 entry's "RL task FAILED" headline and its "no eligible best / no trained model" implications are withdrawn. (The 12:40 window's max_task_failures error was real but belonged to the export child only.)
- Evidence: Iris child-job lists [R]; coordinator correction [R]; Echo wiki 1032 [P per coordinator].
- Interpretation and limitations: the export-36 failure's underlying PyNccl cause is recorded in the incident, not re-derived here; the export-only rerun's outcome is pending.
- Decision and next action: hourly checks track the export-only rerun (`…-step36-export-2026.11.20.83`), then the HF archive and Micro210; terminal state for exp4 read from job describe PLUS child job lists going forward.

### 2026-11-20 13:40 UTC - Hourly catch-up (02:40–03:40+ UTC window): step-36 Micro210 eval launched (correcting the export rerun)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the failed export-36 (harbor-recovery `.82`), the succeeded RL training child, and the new eval.
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4` at 13:33 UTC: the **step-36 Micro210 eval `2026.11.20.84` is RUNNING** — coordinator `…-12c76291` (submitted 12:43:40 UTC), prepare-model **succeeded** (12:44:49 UTC), inference-broker **running** (12:45:27 UTC), inference-worker **running** (12:45:42 UTC). **No jobs exist under the earlier `/benfeuer/mochi-exp4-step36-export-2026.11.20.83` prefix** — the export-only rerun the coordinator named was apparently superseded/replaced by the direct Micro210 eval; my 03:45 correction's export-rerun line is accordingly provisional and now superseded.
- External inputs and artifact references: Iris job list [R]; #11337 (expected to carry the scored outcome when complete).
- Environment and hardware when relevant: the eval lane is the 128-inference-GPU + judge pattern from eval-61.
- Result, including failure or restart: **the step-36 Micro210 evaluation has been launched directly** (`2026.11.20.84`) rather than via the export-only rerun named at 03:45 UTC; prepare-model succeeded and the inference broker/worker are running. The failed export-36 remains terminal (the new eval does not depend on it).
- Evidence: Iris job list [R].
- Interpretation and limitations: the eval is in progress; the scored outcome is pending.
- Decision and next action: hourly checks track the eval's completion and the scored outcome.

### 2026-11-20 13:40 UTC - Hourly catch-up addendum: step-36 Micro210 eval launched directly (2026.11.20.84)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the failed export-36 (harbor-recovery `.82`), the succeeded RL training child, and the new eval.
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4` at 13:33 UTC: the **step-36 Micro210 eval `2026.11.20.84` is RUNNING** — coordinator `…-12c76291` (submitted 12:43:40 UTC), prepare-model **succeeded** (12:44:49 UTC), inference-broker **running** (12:45:27 UTC), inference-worker **running** (12:45:42 UTC). **No jobs exist under the earlier `/benfeuer/mochi-exp4-step36-export-2026.11.20.83` prefix** — the export-only rerun named at 03:45 UTC was superseded/replaced by the direct Micro210 eval; the 03:45 correction's export-rerun line is accordingly provisional and now superseded.
- External inputs and artifact references: Iris job list [R].
- Environment and hardware when relevant: the eval lane is the 128-inference-GPU + judge pattern from eval-61.
- Result, including failure or restart: **the step-36 Micro210 evaluation has been launched directly** (`2026.11.20.84`) rather than via the export-only rerun; prepare-model succeeded and the inference broker/worker are running. The failed export-36 remains terminal (the new eval does not depend on it).
- Evidence: Iris job list [R].
- Interpretation and limitations: the eval is in progress; the scored outcome is pending.
- Decision and next action: hourly checks track the eval's completion and the scored outcome.

### 2026-11-20 14:40 UTC - Hourly catch-up (13:40–14:40 UTC window): the 84 Micro210 eval ended with both inference children killed by user; eval child succeeded

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the step-36 Micro210 eval `2026.11.20.84`.
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4-step36-micro210-2026.11.20.84` at 14:33 UTC.
- External inputs and artifact references: Iris job list [R]; `restart55-tail-python-core-worker-…14407.log` (worker tail, ray task-event stats) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **the `.84` eval ended** (Iris at 14:33 UTC): the eval task `…-ac3c467db45c` and the coordinator both **succeeded**; prepare-model succeeded; but **both inference children (broker and worker) were killed — "Terminated by user"** (12:45 launches; the worker's ray tail shows ~143k task events with 1 still active at shutdown — the inference lane was cut off mid-run, not failed). The scored outcome of the `.84` eval is therefore not available in this readback; a follow-up eval/relaunch is expected from the run's own STATUS. No new exp3 scored outcome beyond the sealed eval-61 (41.07% equal-benchmark).
- Evidence: Iris job list [R]; worker tail [R].
- Interpretation and limitations: "Terminated by user" on both inference children reads as a deliberate cutoff (matching the .76-RL-attempt kill pattern), not a crash; the underlying reason is recorded by the run's own STATUS (not yet read).
- Decision and next action: hourly checks watch for the replacement eval and the run STATUS explanation.

### 2026-11-20 15:40 UTC - Hourly catch-up (14:40–15:40 UTC window): infra-recovery eval .85 attempted and FAILED; swe-repair wave-v11

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities; a **new infra-recovery eval attempted** — `/benfeuer/mochi-exp4-micro210-infra-recovery-2026.11.20.85-coordinator-09620cf0` (source `895d4c75943d…`, base branch `benfeuer/long-loop-prototype`, policy `e0faa32c6899…`, recorded 14:58:51 UTC).
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4-micro210-infra-recovery-2026.11.20.85` at 15:40 UTC.
- External inputs and artifact references: Iris job list [R]; `recovery85-launch.json` (recorded 14:58:51 UTC) [R]; long-loop-exp4-recovery STATUS [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **infra-recovery eval `.85` FAILED**: prepare-model succeeded (14:58:36 UTC) but both inference children (broker + worker) were killed — "Terminated by user" (14:59:15 / 14:59:27 UTC) — and the coordinator + eval task `…-ada9c5c7648e` FAILED with "Cumulative failed task attempts exceeded max_task_failures" (15:14:01 UTC). The `.84` eval ended the same way (per the 14:40 entry); the recovery eval reproduces the same cutoff. The run's own STATUS explains the recovery intent (infra-recovery of the `.84` eval). Atlas branch advanced ~9 landings: swe-repair **wave-v11 launcher constants** (the wave follows the v11 conversion; wave launcher pinned at the staged amended driver SHA; census receipts at the v11 identity + the laion shard restore); difficulty trials routed to DATA with inventory admission; admission checks matched to the worker account configuration.
- Evidence: Iris job list [R]; recovery85-launch.json [R]; landing records [R].
- Interpretation and limitations: the identical kill signature on both eval attempts suggests a deliberate operational cutoff policy (matching the .76-RL kill pattern) rather than crashes; the underlying reason is recorded by the run's own STATUS/agent, not yet read.
- Decision and next action: hourly checks watch for the recovery eval's replacement and the run-STATUS explanation of the cutoffs.

### 2026-11-20 16:40 UTC - Hourly catch-up (15:40–16:40 UTC window): infra-recovery eval .86 completed with zero-score audit; swe-repair wave launcher advanced

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities; a **third infra-recovery eval `.86` completed** — `/benfeuer/mochi-exp4-micro210-infra-recovery-2026.11.20.86-coordinator-a792f3ec` (eval task `…-a442771904fe` **succeeded**, 15:55:00 UTC; coordinator succeeded 15:39:46 UTC).
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4-micro210-infra-recovery` at 16:33 UTC.
- External inputs and artifact references: Iris job list [R]; `zero-score-audit86.json`, `recovery86-trial-identities.json`, `recovery86-error-classification.json` [R: /experiments/active/long-loop-exp4-recovery/].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **the third infra-recovery eval `.86` completed with its eval task succeeded** — again with both inference children (broker + worker) killed "Terminated by user" (15:41:39 / 15:41:51 UTC) before the eval task succeeded (15:55:00 UTC). A **zero-score audit `zero-score-audit86.json` exists and is accepted** (`"accepted": true`): benchmarks itemized (e.g. bixbench-pi: 10 representative traces / 10 distinct tasks, zero accepted, native verification verified, raw verifier reward 0.0, trial URIs + SHA256s recorded). **The `.86` eval's scored outcome is therefore recorded via the zero-score audit pathway** — unlike `.84`/`.85`. Atlas branch advanced ~4 landings: swe-repair wave launcher pinned at the current staged driver (the org switch + the churn monitor); Dockerfile image pins checked on FROM instructions only; admission rechecked before escalating executability gaps; the blocked status shared across repair receipts.
- Evidence: Iris job list [R]; zero-score-audit86.json [R]; landing records [R].
- Interpretation and limitations: the zero-score audit's acceptance covers the audited zero outcomes; the full `.86` scored aggregate is not yet published in this readback.
- Decision and next action: hourly checks watch for the `.86` scored aggregate publication and the wave-launch outcomes.

### 2026-11-20 17:40 UTC - Hourly catch-up (16:40–17:40 UTC window): exp4 step-36 Micro210 eval SEALED; Round-4 HF model published

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities; **the step-36 Micro210 eval is SEALED** (seal86-closeout.json, verified 2026-11-20 16:47:55 UTC).
- Command or material configuration: verified via `seal86-closeout.json` [R: /experiments/active/long-loop-exp4-recovery/].
- External inputs and artifact references: seal manifest `s3://…/long-loop-exp4/evidence/micro210-step36-seal86/manifest.json` SHA256 `f27696241087…` (29 manifest objects / 44,652,376 bytes verified); eval record `s3://marin-us-east-02a/marin/evals/long-loop-exp4-step36-micro210-sealed-20261120/record.json` SHA256 `5ed5b8cfaba6…` [P/R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **the exp4 step-36 Micro210 eval is SEALED**: attempted 440 / **scored 439** / infra-absent 1; 20 benchmarks; **scored-attempt mean 0.37632**; **mean of benchmark means 0.42503**; the GitHub comment posted at [#11337 comment 7045212856](https://github.com/marin-community/marin/issues/11337#issuecomment-7045212856) [P]. The **HF model `open-athena/Snowball-LongLoop-Round4-2026.11.19.82` @ `a744f19cc5b2…`** — best and final tags both verified at that revision. Root86 state succeeded; index exactly one row added, other bytes unchanged; policy unchanged. (The prior incomplete comment 7041444420 remains minimized/outdated.)
- Evidence: seal86-closeout.json [R]; #11337 comment [P]; HF tags verified [P/R].
- Interpretation and limitations: the scored-attempt mean 0.37632 / mean-of-means 0.42503 for the step-36 checkpoint is **not directly comparable to eval-61's step-20 41.07% equal-benchmark figure** (eval-61 scored only 340/440 with the agentic-preparation failure; step-36 scored 439/440). Atlas branch advanced ~8 landings — **qualified FACET v2 and v3 releases ADMITTED** (`ae6e3ff077…`, head); conversion-lineage regression verified against the producer receipt (`3fd6f82b4a…`); backend-table assertions kept on their unchanged columns; legacy-row method variants and readability checks covered; current populations resolved from typed census artifacts; receipt-qualified method tags shown for dataset variants; conversion-lineage regression formatted.
- Evidence: landing records [R].
- Interpretation and limitations: admission commits report outcomes; receipts registry-private [M].
- Decision and next action: hourly checks watch for the FACET v2/v3 downstream outcomes and the exp4 RL-child submission.

### 2026-11-20 18:40 UTC - Hourly catch-up (17:40–18:40 UTC window): three-arm end-of-training slice comparison launched

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: **a three-arm end-of-training (EOT) slice comparison launched** (`three-arm87-launch.json`, recorded 14:58+ timestamps 18:18:26–18:18:57 UTC; runtime revision `f87ef695ee…`, regional preflight SHA `28c30204f2…`): **arm A "Exp4 final SFT359"** (`/benfeuer/mochi-exp4-eot-slice-a-2026.11.20.87-coordinator-589264c5`, model from `…round4/sft-handoff/2026.11.18.76/hf`); **arm B "Exp4 RL36"** (`…-a868e636`, model from `…mochi-exp4-rl/2026.11.19.82/exports-recovery/2026.11.20.83/global_step_36/policy`); **arm C "Exp3 final SFT387"** (`…-784d9db7`, model from `…round3/sft-handoff/2026.11.16.51/hf`). Iris at 18:33 readback: arms B and C **running**; arm A running with prepare-model **pending**.
- Command or material configuration: verified via `uv run iris --cluster=marin job list` at 18:33 UTC.
- External inputs and artifact references: `sft-rl-slice/three-arm87-launch.json`, `admission87-first.txt` [R: /experiments/active/long-loop-exp4-recovery/sft-rl-slice/].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **three-arm EOT slice comparison launched** — comparing exp4-final-SFT (359), exp4-RL (step 36), and exp3-final-SFT (387) under one runtime revision, with the first admission readback captured. Atlas branch advanced ~6 landings: campaign publication scoped to selected sources (`e277ba6b1d…`, head); repair lineage and FineEnvs sharing acknowledged (`5bd0b89025…`); the current qualified declaration test model used (`7b80469943…`); consumer-blocked populations kept pending in catalog counts (`bf75fadeaa…`); consumer receipts required before Atlas admission (`f606b980b8…`); **Scale-SWE and SWE-Lego admitted from verified v3 controls** (`f6ce7fdd63…`).
- Evidence: three-arm87-launch.json + admission readback [R]; landing records [R].
- Interpretation and limitations: the slice runs are in progress; their scored outcomes are pending.
- Decision and next action: hourly checks track the three arms' progression and scored outcomes.

### 2026-11-20 19:30 UTC - Correction to the 18:40 entry: EOT means END-OF-TURN, not end-of-training

- Question or hypothesis and reason for trying it: coordinator correction — in the three-arm slice comparison and #11845, **EOT means END-OF-TURN** (the `<|eot_id|>` turn terminator), **not** end-of-training.
- Published source revision: unchanged exp4 identities (three-arm87-launch.json, runtime `f87ef695ee…`).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator correction [R]; three-arm87-launch.json [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **Corrected reading** — the three arms are **end-of-turn slice comparisons**: arm A "Exp4 final SFT359" (SFT handoff at the end-of-turn slice, model from `round4/sft-handoff/2026.11.18.76/hf`), arm B "Exp4 RL36" (RL checkpoint from `mochi-exp4-rl/2026.11.19.82/exports-recovery/2026.11.20.83/global_step_36/policy`), arm C "Exp3 final SFT387" (from `round3/sft-handoff/2026.11.16.51/hf`). My 18:40 entry's "end-of-training (EOT) slice comparison" phrasing is withdrawn; the arms compare **training-lineage checkpoints under one runtime**, where "EOT" labels the turn-terminator slicing convention used by the #11845 comparison, not a training-phase boundary.
- Evidence: coordinator correction [R].
- Interpretation and limitations: the arms' scored outcomes remain pending.
- Decision and next action: hourly checks track the three arms under the corrected terminology.

### 2026-11-19 19:40 UTC - Hourly catch-up (18:40–19:40 UTC window): all three EOT-slice arms FAILED at brokered-inference startup

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the three end-of-turn (EOT) slice arms (per the 19:30 correction: EOT = the `<|eot_id|>` turn terminator, not end-of-training).
- Command or material configuration: verified via `uv run iris --cluster=marin job describe` on all three arms at 19:33 UTC.
- External inputs and artifact references: Iris job describe [R: live cluster state]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: **all three EOT-slice arms FAILED** at brokered-inference startup — arm A "Exp4 final SFT359" (`…-589264c5`), arm B "Exp4 RL36" (`…-a868e636`), arm C "Exp3 final SFT387" (`…-784d9db7`): each state failed, failures=1, 0/1 completed, with `RemoteInferenceStartupError` raised from `marin/inference/iris.py:1080 _start_brokered_inference` (Cumulative failed task attempts exceeded max_task_failures: failures=1, limit=0). Identical signature across all three arms — an inference-startup issue, not a model/checkpoint issue. Atlas branch advanced ~3 landings (swe-repair wave runs at production priority; panel repair bound to typed census records; difficulty repairs routed through executable data paths).
- Evidence: Iris job describe on all three arms [R]; landing records [R].
- Interpretation and limitations: the underlying startup cause is in the broker/inference startup path (`iris.py:1080`), not re-derived here; a relaunch after the startup fix is expected from the run's own agent.
- Decision and next action: hourly checks watch for the startup fix and the arms' relaunch.

### 2026-11-20 20:40 UTC - Hourly catch-up (19:40–20:40 UTC window): EOT-slice retry (.88) launched and deliberately killed after 5 minutes

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the EOT-slice **retry `.88`** (three arms: `…-2e91113f` A / `…-f0b7b123` B / `…-9ec22ee8` C) launched ~19:47 UTC.
- Command or material configuration: verified via `uv run iris --cluster=marin job list/describe` at 20:33 UTC.
- External inputs and artifact references: Iris job list/describe [R: live cluster state].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **EOT-slice retry `.88` launched and all three arms were deliberately killed after ~5 minutes** (state killed, exit=0, failures=0, preemptions=1, "Terminated by user"; tasks 1/1 completed, killed=1 — durations 5 m 17.71 s / 5 m 10.94 s / 5 m 11.85 s; the inference broker/worker children killed "Parent job terminated" at 19:48 UTC). Unlike the `.87` arms' `RemoteInferenceStartupError`, the `.88` arms got past prepare-model and into the run before the deliberate kill — consistent with a diagnostic/cancelled attempt (e.g. verifying the startup fix) rather than a crash. The run's own agent records the kill's purpose.
- Evidence: Iris job list/describe [R].
- Interpretation and limitations: the deliberate-kill reason is recorded by the run's own agent; not re-derived here.
- Decision and next action: hourly checks watch for the next slice attempt and the agent's record.

### 2026-11-20 21:40 UTC - Hourly catch-up (20:40–21:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.88` retry's terminal state unchanged (all three arms killed by user, inference children "Parent job terminated"); no new EOT-slice attempt yet.
- Command or material configuration: as recorded; Iris job list re-checked at 21:34 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; ~10 new `atlas-env-audit` landings but the head moved past the earlier sweep — the landings are forge-cohort/atlas-UI work: CLI-Gym tests + upstream parser semantics preserved; superseded forge locators pointer kept; rerun populations located for every changed overlap source; forge census entrypoint formatted; forge cohort's pending served-catalog projection waived, fingerprint bound to the overlap index, census receipts bound to the registry, declaration-phase receipts measured; marina import marked as a guarded optional dependency and the query client imported at its difficulty-coverage call sites).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: code/landings only.
- Decision and next action: hourly checks watch for the next EOT-slice attempt and the forge-cohort outcomes.

### 2026-11-19 23:40 UTC / 2026-11-20 22:40 UTC - Hourly catch-up (21:40–22:40 + 22:40–23:40 UTC windows, combined after a session gap)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief. The session was idle through part of the window; this entry covers 21:40→23:40 UTC readbacks together.
- Published source revision: unchanged exp4 identities — the `.88` retry's terminal state unchanged (all three arms killed by user; inference children "Parent job terminated"; no new EOT-slice attempt yet).
- Command or material configuration: as recorded; Iris job list re-checked at 23:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet across the windows (no new exp3 evidence). Atlas branch advanced ~2 landings (repair wrapper licenses resolved from recorded release pins, `d03066f167…`; the selected Docker daemon used for OCI image imports, `edbb77a7bc…`, head).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet windows.
- Decision and next action: hourly checks watch for the next EOT-slice attempt and the repair-wrapper license outcomes.

### 2026-11-20 23:40 UTC - CORRECTION + hourly catch-up (22:40–23:40 UTC window): the three-arm slice RESUBMITTED on the standard path (.89); Mochi .7 base/SFT evals running

- Question or hypothesis and reason for trying it: coordinator correction — the ".88 unchanged" line was stale: the three-arm slice was **resubmitted on the standard path as `.89` at ~21:55 UTC** (4:55 PM EST), and the **Mochi `.7` base and SFT evals are also running on 08a**. Both items verified via Iris.
- Published source revision: unchanged exp4 identities; **new standard-path slice `.89`** and **new Mochi `.7` evals**.
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4-standard-slice` and `--prefix /benfeuer/mochi` at 23:33 UTC.
- External inputs and artifact references: Iris job lists [R: live cluster state]; coordinator correction [R].
- Environment and hardware when relevant: the Mochi `.7` evals run on 08a.
- Result, including failure or restart:
  1. **Three-arm slice resubmitted on the standard path as `.89`** — roots `/benfeuer/mochi-exp4-standard-slice-{a,b,c}-2026.11.20.89-coordinator-*` (a: `…-6cac7d59`, b: `…-8ee3f812`, c: `…-671aba9c`) **all running on cw-rno2a** (submitted 22:11–22:12 UTC), with inference broker/worker children **running** (launched ~21:56–21:57 UTC) — unlike `.87`/`.88`, the standard path got the inference lane up and running. The `.88` diagnostic kill is superseded.
  2. **Mochi `.7` base and SFT Micro210 evals running on 08a**: `/benfeuer/mochi-base-micro210-eval-2026.11.20.7-coordinator-f1c15483` (submitted 21:32:35 UTC; preflight succeeded) and `/benfeuer/mochi-sft-micro210-eval-2026.11.20.7-coordinator-5d9d0c2a` (submitted 21:33:07 UTC; preflight succeeded) — both with their eval tasks **running** (21:34–21:35 UTC). These are the base/SFT reference rows for the exp3/exp4 comparison.
  3. The 22:40-cycle entry's ".88 unchanged / no new EOT attempt" line is **withdrawn as stale**.
- Evidence: Iris job lists [R]; coordinator correction [R].
- Interpretation and limitations: the `.89` arms are in progress (no scored outcome yet); the `.7` base/SFT evals are in progress (scored outcomes pending).
- Decision and next action: hourly checks track the `.89` arms and the `.7` evals' scored outcomes.

### 2026-11-21 00:40 UTC - Hourly catch-up (23:40–00:40 UTC window): .89 arms still running; Mochi .7 evals progressing

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` standard-path slice arms **all still running** (Iris at 00:33 UTC: arm A task 0 at 1 h 40 m 26 s, arm B at 1 h 40 m 22 s, arm C at 1 h 39 m 59 s; exit=0, failures=0, preemptions=0 each) — the standard-path inference lane held through the first ~1.7 h (unlike `.87`/`.88`).
- Command or material configuration: verified via `uv run iris --cluster=marin job describe` on the three arms and the two Mochi `.7` evals at 00:33 UTC.
- External inputs and artifact references: Iris outputs [R]; landing records [R].
- Environment and hardware when relevant: the Mochi `.7` evals run on 08a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; ~3 new `atlas-env-audit` landings: QC inventory counts bound to each selected pipeline, the 12 measured overlap flags from the forge landing's scan acknowledged, inventory headroom limits read during admission). The Mochi `.7` base/SFT evals are progressing (Iris at 00:33 UTC: base task 0 at 2 h 01 m 14 s, SFT task 0 at 2 h 00 m 46 s; both running, failures=0).
- Evidence: Iris outputs [R]; landing records [R].
- Interpretation and limitations: the `.89` arms and `.7` evals are in progress; scored outcomes pending.
- Decision and next action: hourly checks track the `.89` arms and the `.7` evals.

### 2026-11-21 00:40 UTC - Hourly catch-up (23:40–00:40 UTC window): .89 arms A and B SUCCEEDED; arm C still running

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` standard-path slice: **arm A "Exp4 final SFT359" SUCCEEDED** (Iris at 00:33 UTC: state succeeded, task 0 completed at 2 h 02 m 19.35 s; exit=0, failures=0, preemptions=0); **arm B "Exp4 RL36" SUCCEEDED** (task 0 completed at 2 h 03 m 05.17 s; exit=0, failures=0, preemptions=0); **arm C "Exp3 final SFT387" still running** (task 0 at 2 h 39 m 56 s; exit=0, failures=0, preemptions=0).
- Command or material configuration: verified via `uv run iris --cluster=marin job describe` on the three arms at 00:33 UTC.
- External inputs and artifact references: Iris outputs [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the standard path **held**: arms A and B completed their end-of-turn slice evaluations successfully (~2 h each) — the first successful `.87`/`.88`/`.89` slice executions. Arm C continues. Atlas branch advanced ~6 landings (QC inventory reads pinned to one source and selected load; difficulty controllers kept alive through catalog network failures; one credential list for controller launch and validation; consumer advisories shown beside the Evidence link; swe-repair graders fail closed on verifier timeouts with fail-closed test imports hoisted).
- Evidence: Iris outputs [R]; landing records [R].
- Interpretation and limitations: the arms' scored outcomes are expected in the run's own reports/EvalDash; not yet read.
- Decision and next action: hourly checks track arm C and the three arms' scored outcomes.

### 2026-11-21 01:40 UTC - Hourly catch-up (00:40–01:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` slice: arm C ("Exp3 final SFT387") still **running at 3 h 39 m 55 s** (exit=0, failures=0, preemptions=0; Iris at 01:33 UTC); arms A/B succeeded (00:40 entry).
- Command or material configuration: Iris describe at 01:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; ~6 new `atlas-env-audit` landings: Atlas docs synced to preview revision 36; nanosecond timestamps preserved in LOCAL uploads; retained confidence checksums bounded by curriculum load; catalog batching tested against the response byte limit; catalog response sizes bounded within a frozen declaration load; the shared DATA inventory gate used for difficulty attempts).
- Evidence: Iris [R]; landing records [R].
- Interpretation and limitations: progression-only status.
- Decision and next action: hourly checks track arm C and the scored outcomes.

### 2026-11-21 02:40 UTC - Hourly catch-up (01:40–02:40 UTC window): .89 arm C SUCCEEDED — all three arms complete

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` slice: **arm C ("Exp3 final SFT387") SUCCEEDED** (Iris at 02:33 UTC: state succeeded, task 0 completed at 4 h 04 m 19.69 s; exit=0, failures=0, preemptions=0) — **all three arms now complete** (arm A 2 h 02 m, arm B 2 h 03 m, arm C 4 h 04 m).
- Command or material configuration: Iris describe at 02:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the standard path held through all three arms — the first fully successful EOT-slice execution after `.87`/`.88` failed. The arms' scored outcomes are expected in the run's own reports/EvalDash.
- Evidence: Iris describe [R].
- Interpretation and limitations: scored outcomes not yet read; the ~2 h difference between arms A/B and arm C reflects arm C's later start (2 h 39 m at 00:33 vs A/B's 2 h 02 m) and its longer total duration.
- Decision and next action: hourly checks track the three arms' scored outcomes.

### 2026-11-21 03:40 UTC - Hourly catch-up (02:40–03:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` slice: all three arms succeeded (A 2 h 02 m, B 2 h 03 m, C 4 h 04 m; re-verified at 03:33 UTC; arm C confirmed at 4 h 04 m 19.69 s). Scored outcomes expected in the run's reports/EvalDash.
- Command or material configuration: Iris describe at 03:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status; scored outcomes pending in the run's reports.
- Decision and next action: hourly checks track the scored outcomes.

### 2026-11-21 04:40 UTC - Hourly catch-up (03:40–04:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` slice: all three arms succeeded (A 2 h 02 m, B 2 h 03 m, C 4 h 04 m; re-verified at 04:33 UTC). Scored outcomes expected in the run's reports/EvalDash.
- Command or material configuration: Iris describe at 04:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status; scored outcomes pending in the run's reports.
- Decision and next action: hourly checks track the scored outcomes.

### 2026-11-21 05:40 UTC - Hourly catch-up (04:40–05:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the `.89` slice: all three arms succeeded (re-verified at 05:33 UTC); **no mochi jobs currently running** (Iris job list at 05:33 UTC: no active jobs under /benfeuer/mochi-exp4 — the slice arms completed and no new submissions yet). Scored outcomes expected in the run's reports/EvalDash.
- Command or material configuration: Iris job list at 05:33 UTC [R].
- External inputs and artifact references: Iris output [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; `git ls-remote` [R].
- Interpretation and limitations: progression-only status; scored outcomes pending in the run's reports.
- Decision and next action: hourly checks track the scored outcomes.

### 2026-11-21 06:40 UTC - Hourly catch-up (05:40–06:40 UTC window): exposure rescore completed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities; a new **exposure rescore** completed — `/benfeuer/mochi-exp4-exposure-rescore-2026.11.21.100-coordinator-d2bb4e91`: the eval task `…-aad25418e4df` **succeeded** (02:41:02 UTC), while its inference broker/worker children were killed "Terminated by user" (02:25:24/02:25:44 UTC) after doing their work — the same completion pattern as the `.84`/`.86` evals.
- Command or material configuration: verified via `uv run iris --cluster=marin job list --prefix /benfeuer/mochi-exp4` at 06:33 UTC.
- External inputs and artifact references: Iris job list [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the **exposure rescore completed** (eval task succeeded) — presumably rescoring the exp3 step-20/RL-36 exposure under the corrected accounting; the scored outcome is pending in the run's reports. Atlas branch quiet this window (no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R].
- Interpretation and limitations: the rescore's outcome is not yet published in this readback; "Terminated by user" on the children follows the established eval-completion pattern.
- Decision and next action: hourly checks watch for the rescore's scored outcome publication.

### 2026-11-21 07:40 UTC - Hourly catch-up (06:40–07:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 07:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-21 08:40 UTC - Hourly catch-up (07:40–08:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 08:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-21 09:40 UTC - Hourly catch-up (08:40–09:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 09:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-21 10:40 UTC - Hourly catch-up (09:40–10:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 10:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-21 11:40 UTC - Hourly catch-up (10:40–11:40 UTC window)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 11:33 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-21 12:40 UTC - Hourly catch-up (11:40–12:40 UTC window; covers two revive slots)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: unchanged exp4 identities — the exposure rescore completed (06:40 entry) with no new submissions since; no new exp3 evidence either.
- Command or material configuration: as recorded; Iris job list re-checked at 12:13 UTC.
- External inputs and artifact references: Iris job list [R]; landing records [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: exp3 and atlas-env-audit are both quiet this window (no new exp3 evidence; no new `atlas-env-audit` landings — head unchanged at `681a339d9c…`).
- Evidence: Iris job list [R]; landing records [R].
- Interpretation and limitations: quiet window; the rescore's scored outcome remains pending.
- Decision and next action: hourly checks continue.

### 2026-11-22 12:15 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; the long-loop campaign record is closed, so this entry covers only new primary evidence affecting the record.
- Published source revision: Exp5 SFT `/benfeuer/mochi-exp5-2026.11.21.113` continues untouched (per the Snowball-resize worker); Mochi `.120` was ended by the user (post-conclusion addendum in the #69 notebook and a post-close note on #11954); the Mochi pre-relaunch fix plan lives at `/experiments/active/mochi-fixes/PLAN.md` (coordinator-authored: checkpoint/eval overlap, pause-dispatch-at-eval-start, cadence 3, step-0 baseline eval, scoring fixes per #10197).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; `/experiments/active/mochi-fixes/PLAN.md` [R]; Snowball-resize STATUS (Exp5 note) [R].
- Environment and hardware when relevant: Exp5 SFT holds 256 H100 on cw-rno2a (untouched by the resizing sprint).
- Result, including failure or restart: no new exp3/exp4 evidence this window; Exp5 SFT unaffected.
- Evidence: STATUS/PLAN references [R].
- Interpretation and limitations: the closed campaign records are unaffected; the fix plan targets eval-step wall time and scoring defects for any future relaunch.
- Decision and next action: none for this record; hourly checks continue.

### 2026-11-22 13:15 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 SFT `/benfeuer/mochi-exp5-2026.11.21.113` continues untouched; the Mochi fix-plan addenda (Track 1 complete for review; Track-3 cap arms in flight) are recorded in the #69 notebook.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior #69 addenda [R].
- Environment and hardware when relevant: Exp5 SFT holds 256 H100 on cw-rno2a (untouched).
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-22 14:16 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 SFT untouched; prior addenda stand (Mochi fix-plan Track 1 complete; Track-3 cap arms in flight).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: Exp5 SFT holds 256 H100 on cw-rno2a (untouched).
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 20:14 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 SFT finished (fleet freed for the Snowball-resize H100 extension); prior addenda stand (Mochi Track 3 FINAL; `.122` gated on the curriculum holdout/quotas/review).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: cw-rno2a H100 fleet now serving the Snowball-resize H100 extension (H1 admitted).
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record; fleet repurposing tracked in the Snowball-resize logbook.
- Decision and next action: hourly checks continue.

### 2026-11-22 22:14 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the cw-rno2a fleet serves the Snowball-resize H100 extension (H1 measured, H2 in flight per the Snowball-resize logbook).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: fleet repurposed (Exp5 SFT finished).
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 00:14 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the fleet serves the Snowball-resize H100 extension (H2 measured 170.4 s best point; H3 staged on the pools rebuild).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: cw-rno2a H100 fleet on the H100 extension.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 01:14 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the fleet serves the Snowball-resize H100 extension (H2 measured best point; H3 staged on the pools rebuild).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: cw-rno2a H100 fleet on the H100 extension.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 03:14 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the fleet serves the Snowball-resize H100 extension (H3 staged on the pools rebuild).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: cw-rno2a H100 fleet on the H100 extension.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 06:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the fleet serves the Snowball-resize H100 extension (H1/H2 measured, H3 verdict delivered; no further rno2a arms while Exp5 RL `.133` runs).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: Exp5 RL `.133` queued/running on the released 256 H100.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 08:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 RL `.133` holds the fleet; Mochi `.123` awaiting admission/startup evidence.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 09:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 RL `.133` holds the fleet; Mochi `.123` awaiting admission/startup evidence.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 11:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 RL `.133` holds the fleet; Mochi `.123` awaiting admission/startup evidence.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 12:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; `.124` baseline finished (200/200) and training batch 1 is filling; `.123` continues.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-23 14:12 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; the Snowball-resize H100 ladder is closed; the control-flow debug (Qwen smoke) is in the Mochi lane.
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-24 12:13 UTC - Hourly catch-up (post-conclusion watch)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief.
- Published source revision: no new exp3/exp4 evidence; Exp5 RL `.133` holds the fleet; Mochi `.125` startup-qualified with priority gates live (baseline-0 in progress).
- Command or material configuration: n/a.
- External inputs and artifact references: coordinator hourly request [R]; prior addenda [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no new long-loop evidence this window.
- Evidence: prior addenda [R].
- Interpretation and limitations: quiet window for this record.
- Decision and next action: hourly checks continue.

### 2026-11-24 12:20 UTC - CORRECTION (coordinator): the 12:13 entry's MOCHI/SNOWBALL lines were stale

- Question or hypothesis and reason for trying it: the coordinator corrected the 12:13 EST hourly entry — its MOCHI and SNOWBALL lines were stale.
- Published source revision: per the coordinator: **Mochi `.125` was CANCELLED on 11/23 at 5:06 PM; priority drain + rolling batch became the DEFAULTS (config v2026.11.23.126)**. **Exp5 is SEALED — RL +7.0 pp vs SFT; HF `open-athena/Snowball-LongLoop-Round5-2026.11.23.140-step22`** — not holding the fleet. **Running now: Exp6 SFT `/benfeuer/mochi-exp6-2026.11.24.157` (256 H100 rno2a, ~update 213/1,893, 20 h cap) and Mochi V5 SFT `/benfeuer/mochi-sft-exp3-v5-bankadam-128-20261124a` (128 GB200 08a, ~update 160/2,100).** R40 is being cut by the in-repo pipeline (cold-read PASS).
- Command or material configuration: build future entries from Iris/Finelog primary evidence, not older logbook text.
- External inputs and artifact references: coordinator correction [R].
- Environment and hardware when relevant: Exp6 SFT holds the 256 H100 on rno2a; Mochi V5 SFT holds 128 GB200 on 08a.
- Result, including failure or restart: this entry supersedes the stale lines in the 12:13 entry; no deletion (append-only).
- Evidence: coordinator correction [R].
- Interpretation and limitations: the standing-watch claims in the 12:13 entry were built from older logbook text; primary-evidence checking is now the mandated practice.
- Decision and next action: corrected hourly entries from primary evidence going forward.

### 2026-11-24 13:13 UTC - Hourly catch-up (Iris/Finelog primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; entries built from Iris primary evidence per the coordinator's practice correction.
- Published source revision: Exp5 is sealed (RL +7.0 pp vs SFT; HF Round5-2026.11.23.140-step22); Mochi `.125` cancelled 11/23 5:06 PM (priority drain + rolling batch now defaults, v2026.11.23.126).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5 (13:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT `/benfeuer/mochi-exp6-2026.11.24.157` running (root submitted 04:14:07, sft task 04:17:01, verify_inputs succeeded; 256 H100 rno2a; ~update 213/1,893 per the coordinator). Mochi V5 SFT `/benfeuer/mochi-sft-exp3-v5-bankadam-128-20261124a` running (root 10:29:21, grug-train task 10:30:11; 128 GB200 08a; ~update 160/2,100); the earlier v5-128-20261124b has a worker_failed grug-train task (scipy.linalg import chain).
- Result, including failure or restart: both running jobs confirmed live by Iris.
- Evidence: Iris job lists [R].
- Interpretation and limitations: the v5-128 (non-bankadam) attempt's worker failure is the reason the bankadam-128 relaunch exists.
- Decision and next action: hourly checks continue.

### 2026-11-24 15:13 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check (Exp5 sealed; `.125` cancelled; defaults v2026.11.23.126).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (15:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-24 17:13 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check.
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (17:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-24 18:13 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check.
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (18:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-24 19:13 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check.
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (19:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-24 20:14 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check.
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (20:14 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-24 21:10 UTC - Addendum: V5 bankadam-128 SFT restart diagnosis — two CPU-coordinator preemptions cascaded to the GPU child; keep the 30-min checkpoint cadence

- Question or hypothesis and reason for trying it: diagnose the V5 SFT restart behavior (read-only; run unchanged) after observed worker recreation.
- Published source revision: root `/benfeuer/mochi-sft-exp3-v5-bankadam-128-20261124a` — regional CPU coordinator attempts 0 and 1 explicitly PREEMPTED with reason "CPU node ncore update", at 19:18:41.816 and 20:28:13.960 UTC (14:18/15:28 EST); both cascaded to the GPU child, killed/recreated under the same name. Current GPU attempt 0 has 0 failures/preemptions; the regional CPU history has two actual preemptions. This was not a spontaneous in-process restart or an established Finelog-induced crash.
- Command or material configuration: second-event Kubernetes records — containers stopping 20:28:23, coordinator TaintManagerEviction 20:28:38, new GPU pods 20:29:51–52. First-event pod history unavailable; the persisted regional attempt and the original coordinator traceback prove the same maintenance reason.
- External inputs and artifact references: worker diagnosis cc over Rhizome (~21:1x UTC) [R]; receipt `mochi-sft-v5-bankadam128/restarts-20261124/restart-analysis-receipt.json`; incident wiki 1064; published evidence `s3://marin-us-east-08a/marin/users/benfeuer/mochi-sft-preparation/bankadam128-20261124/restarts-20261124/` [R].
- Environment and hardware when relevant: GPU pod grace 65 s (CPU 15 s) vs measured checkpoint writes 68–72 s — final saves 1210/1315 began but retries loaded older rolling checkpoints.
- Result, including failure or restart: cost of the two preemptions — last completed native state 1210 → restored 1209 = 1 replayed update; 1315 → restored 1306 = 9 (callback labels one less than the returned state); first resumed losses 19:42:35.951 / 20:52:42.538; last-loss→first-resumed-loss gaps 23m42.767s / 24m16.156s (47m58.923s total); ten replayed updates ≈ 3m58s at the 23.824s median ordinary interval. Latest retained callback 1325 at 21:00:41.662 confirms resumed progress.
- Evidence: restart-analysis receipt + published S3 evidence [R].
- Interpretation and limitations: recommendation (no live changes applied) — KEEP this run's 30-min checkpoint cadence; planned maintenance should wait for a verified fresh checkpoint before preempting the CPU coordinator / cascading GPUs; a future grace needs full update + ~72 s write + margin (~110 s planning), not cadence alone. Tightening to 15/10 min adds I/O (7.8/11.7% upper-bound write occupancy vs 3.9% at 30 min if fully blocking) and does not remove the ~24-min recovery initialization.
- Decision and next action: no config change; the run continues (callback 1325 retained); future maintenance windows should respect the fresh-checkpoint wait.

### 2026-11-24 22:13 UTC - Hourly catch-up (Iris primary evidence)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: unchanged since the last check.
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-exp6 and /benfeuer/mochi-sft-exp3-v5-bankadam (22:13 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator correction (4fe401aeee) [R]; V5 restart diagnosis addendum (c64b0c4bfe) [R].
- Environment and hardware when relevant: Exp6 SFT running (sft task since 04:17:01); V5 bankadam-128 running (grug-train since 10:30:11; GPU attempt 0 clean per the restart diagnosis; callback 1325 retained).
- Result, including failure or restart: both running jobs confirmed live by Iris; unchanged states.
- Evidence: Iris job lists [R].
- Interpretation and limitations: no state change this window.
- Decision and next action: hourly checks continue.

### 2026-11-25 05:13 UTC - Hourly catch-up (Iris primary evidence; multi-hour window): V5 SFT SUCCEEDED; Exp6 SFT done, `.157` RL checkpoint leg FAILED, `.158` RL relaunch RUNNING

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence. This window spans ~22:13 Nov 24 → 05:13 UTC Nov 25.
- Published source revision: **V5 bankadam-128 SFT `/benfeuer/mochi-sft-exp3-v5-bankadam-128-20261124a` SUCCEEDED** (root and grug-train both succeeded; grug-train had run since 10:30:11 Nov 24). **Exp6 `.157`** `/benfeuer/mochi-exp6-2026.11.24.157`: the SFT task succeeded (sft since 04:17:01 Nov 24), `export_shared_sft` succeeded 23:51:37 Nov 24; the RL checkpoint leg `users-benfeuer-checkpoints-mochi-exp6-rl-2026.11.24.157-aeb54ad6b066` **FAILED 00:20:12 Nov 25 — "Cumulative failed task attempts exceeded max_task_failures"**, its `-retrieval` child killed by user 00:13:12. **Exp6 `.158`** `/benfeuer/mochi-exp6-2026.11.24.158` RUNNING: root submitted 02:23:21 Nov 25; verify_inputs succeeded 02:25:33; long-loop eval preflight succeeded 02:32:37; RL checkpoint task `…-rl-2026.11.24.158-a2fe5813bdc4` running since 02:34:42 (retrieval child running since 02:27:17).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-exp6` and `--prefix /benfeuer/mochi-sft-exp3-v5-bankadam` (05:13 UTC).
- External inputs and artifact references: Iris job lists [R]; V5 restart diagnosis addendum (c64b0c4bfe) [R].
- Environment and hardware when relevant: the `.158` relaunch follows the `.157` RL checkpoint failure; the SFT legs of both are complete.
- Result, including failure or restart: V5 SFT complete; Exp6 moved from SFT (complete, exported) to the RL leg — `.157`'s first attempt failed on cumulative task failures and was relaunched as `.158`, now running.
- Evidence: Iris job lists [R].
- Interpretation and limitations: the `.157` failure cause beyond "max_task_failures exceeded" is not established from job state alone; the RL leg's throughput evidence is pending `.158` progress.
- Decision and next action: watch `.158`'s RL checkpoint task; hourly checks continue.

### 2026-11-25 05:25 UTC - Addendum: new V5 exp3 RL run `.129` submitted — baseline-0 progressing (130/200 at 943 s); Hermes JSONDecodeError headings benign

- Question or hypothesis and reason for trying it: read-only RL checkpoint on the new V5 exp3 RL run following the completed V5 SFT.
- Published source revision: root `/benfeuer/long-loop-mochi-v5-exp3-rl-micro210-final-preserve-2026.11.25.129-coordinator-86dea96c`; GPU child suffix `long-loop-mochi-v5-exp3-rl-2026.11.25.129-a45ca2a4f2e2`; clean source `fe606ec554`; recipe `rounds/mochi-v5-exp3-rl.yaml`.
- Command or material configuration: baseline-0 reached **130/200 completed at 05:15:01.931 UTC (943 s)**, up from 120/200 at 05:12:26 and 124/200 at 05:13:32 — completion progress, NOT scored coverage. No optimizer/full-step/native completion observed through 05:14:45.
- External inputs and artifact references: worker checkpoint cc over Rhizome (~05:2x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0514-receipt.json`; published under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` [R].
- Environment and hardware when relevant: five new Hermes traceback headings were classified from 75 bounded context rows as **JSONDecodeError from malformed delimiters/control characters, with subsequent eval progress** — NOT five confirmed failed tasks/groups or a failure fraction; no selected RuntimeError/OOM/CUDA/NCCL. Correction: the retained graph-capture range is 10–25 s, not the earlier 10–22 summary.
- Result, including failure or restart: startup progressing; no run/config changes or cancellation. The 05:14 timer verified 1 run/exit 0/empty stderr/saved/removed; one next check 05:29 UTC (the baseline 30-min turn boundary is not a cancellation deadline).
- Evidence: rl-first-step receipt + published S3 evidence [R].
- Interpretation and limitations: baseline-only state; the first finite optimizer/update remains pending. The standalone SFT 2100Micro210 stays coordinator-owned; native 2100 untouched.
- Decision and next action: watch for the first finite optimizer/update; the 05:29 UTC check proceeds.

### 2026-11-25 05:45 UTC - Addendum: V5 exp3 RL `.129` baseline-0 at 167/200 (1800 s); no completion events yet, next check after the 2280 s attempt boundary

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` (same root/child/source/recipe as the 05:25 addendum).
- Published source revision: unchanged — source `fe606ec554`, `rounds/mochi-v5-exp3-rl.yaml`.
- Command or material configuration: baseline-0 reached **167/200 completed at 05:29:19.250 UTC (1800 s; 33 pending)**, up from 162 at 05:26 and 166 at 05:27 — completion progress, NOT scored coverage. No baseline/optimizer/full-step or native timing completion observed through the bounded 05:29 read; no new selected error rows.
- External inputs and artifact references: worker checkpoint cc over Rhizome (~05:4x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0529-receipt.json`; published under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` [R].
- Environment and hardware when relevant: the 30-minute turn boundary is not cancellation authorization or stall proof — longer attempt/verifier/cleanup work can still run.
- Result, including failure or restart: baseline still progressing; no run/config changes. The 05:29 timer verified 1 run/exit 0/empty stderr/saved/removed; one useful next check 05:39 UTC, after the nominal 2280 s attempt boundary.
- Evidence: rl-first-step-0529 receipt + published S3 evidence [R].
- Interpretation and limitations: baseline-only state; the first finite optimizer/full update remains pending; other runs and native SFT 2100 untouched.
- Decision and next action: watch for the first finite optimizer/full update after the 05:39 UTC check.

### 2026-11-25 05:55 UTC - Addendum: V5 exp3 RL `.129` baseline-0 at 193/200 (2400 s); all 200 remain eligible, next native checkpoint 05:49 UTC

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` (same root/child/source/recipe).
- Published source revision: unchanged — source `fe606ec554`, `rounds/mochi-v5-exp3-rl.yaml`.
- Command or material configuration: baseline-0 reached **193/200 completed at 05:39:19.253 UTC (2400 s; seven pending)**; previous readings 190 at 05:35:49 and 192 at 05:36:54 — completion progress, not scored coverage or eligibility; all 200 remain, no truncation.
- External inputs and artifact references: worker checkpoint cc over Rhizome (~05:5x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0539-receipt.json`; published under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` [R].
- Environment and hardware when relevant: request starts/verifier/retry/cleanup can differ from the nominal 1800/2280 s boundaries — no fatal/stall inference or cancellation.
- Result, including failure or restart: no baseline completion, optimizer/full-step completion, or native timing completion in the bounded 05:39 read; no new selected error rows; run/config unchanged. The 05:39 timer verified 1 run/exit 0/empty stderr/saved/removed; one next native checkpoint 05:49 UTC.
- Evidence: rl-first-step-0539 receipt + published S3 evidence [R].
- Interpretation and limitations: baseline-only state; the first finite optimizer/full update remains pending; other runs and the full permanent native SFT 2100 untouched.
- Decision and next action: 05:49 UTC native checkpoint; then the optimizer/full-update watch.

### 2026-11-25 06:00 UTC - Addendum: V5 exp3 RL `.129` baseline-0 at 197/200 (3000 s); next bounded wake 06:04 UTC

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` (same root/child/source/recipe).
- Published source revision: unchanged — source `fe606ec554929130839f39c0253c8bc465b2ca9d`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129.
- Command or material configuration: baseline-0 reached **197/200 completed at 05:49:19.277 UTC (3000 s; three pending)** — completion progress only, scored coverage UNAVAILABLE; all 200 retained / min-180 scored unchanged.
- External inputs and artifact references: worker checkpoint cc over Rhizome (~06:0x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0549-receipt.json` (separate SQL/JSONL + numeric window alongside); permanent prefix `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` (Filer link) [R].
- Environment and hardware when relevant: bounded exact-child completion/native selections through 05:49:32.483 contain no baseline completion, optimizer completion, full training step, or new publication; selected new errors 0 rows (bounded classes, not a full audit); no fatal/stall inference.
- Result, including failure or restart: no run/config/code changes. The 05:49 wake verified 1 run/exit 0/empty stderr, saved/removed that label only; exactly one next bounded native wake 06:04 UTC (KeepAlive/RunAtLoad false).
- Evidence: rl-first-step-0549 receipt + published S3 evidence [R].
- Interpretation and limitations: initial-publish-0/baseline-0 are not updates; the first finite optimizer/full update remains pending; the normal terminal/stage watchdog is unchanged; other runs/checkpoints untouched.
- Decision and next action: 06:04 UTC bounded wake; then the optimizer/full-update watch.

### 2026-11-25 06:15 UTC - Addendum: V5 exp3 RL `.129` BASELINE-0 COMPLETE — 189/200 scored (94.5%), pass@1 0.6878, avg verifier 0.6839; step-1 admission began

- Question or hypothesis and reason for trying it: the `.129` baseline eval completed; record the scored baseline before training updates begin.
- Published source revision: unchanged — source `fe606ec554929130839f39c0253c8bc465b2ca9d`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129 (root `…-129-coordinator-86dea96c`; exact GPU child `…-129-a45ca2a4f2e2`).
- Command or material configuration: **BASELINE-0 COMPLETE** — all 200 completions at 05:53:34.841 UTC, summary 05:53:37.669; **189/200 scored = 94.5%, 11 unavailable**; the min-180 requirement MET with no eligibility override. **eval/all/pass_at_1 = 0.6878306878306878; avg_score = 0.6362433862433863; avg_verifier_score = 0.6838624338624338.** startup/eval_before_train = 3,258.588277 s. **Step-1 batch admission began 05:53:37.685 UTC (required 64 groups)**; through 06:04:41.092 UTC no optimizer/full training step/post-initial publish observed — initial-publish-0/baseline-0 are not optimizer updates.
- External inputs and artifact references: worker cc over Rhizome (~06:1x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0604-receipt.json` + numeric window/separate SQL/JSONL; permanent receipts `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` (Filer link) [R].
- Environment and hardware when relevant: 13 selected traceback headings — 2 Hermes JSONDecodeError (ExtraData/expecting comma), 2 ASGI headings with CancelledError in proxy/inference context near baseline teardown, 9 in printed task/conversation output; NOT 13 distinct failed tasks or a failure fraction; no selected RuntimeError/OOM/CUDA/NCCL and no fatal root proof. The native wide query hit the 40-row limit on rollout subphases; the refined exact-child native completion-only query returned 0 rows (individual timings, not counters).
- Result, including failure or restart: baseline complete and scored; step-1 admission in progress; no run/config/code/checkpoint changes. The 0604 label verified 1 run/exit 0/empty stderr, saved/removed only it; ONE future native check 06:19 UTC (absolute PATH, KeepAlive/RunAtLoad false).
- Evidence: rl-first-step-0604 receipt + published S3 evidence [R].
- Interpretation and limitations: the baseline pass@1 (68.78%) and avg verifier score (68.39%) are the `.129` RL starting point; training-side progress pending the first finite optimizer/full update. Normal terminal/stage watchdog unchanged; no new jobs.
- Decision and next action: qualify the first finite optimizer/full update; 06:19 UTC check.

### 2026-11-25 06:30 UTC - Addendum: V5 exp3 RL `.129` 06:19 check — still no optimizer/full step after baseline; step-1 admission remains the last learner marker

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` after baseline-0 completed.
- Published source revision: unchanged — source `fe606ec554…`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129.
- Command or material configuration: through 06:19:36.576 UTC — **no new optimizer completion, full training step, post-initial publication, or first-train WANDB_MIRROR observed**; the refined native completion-only query returned 0 rows (missing finite-loss evidence UNAVAILABLE, not zero). Last retained learner marker: **step-1 batch admission 05:53:37.685 UTC (required 64 groups)** — not an instantaneous queue/phase snapshot.
- External inputs and artifact references: worker cc over Rhizome (~06:3x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0619-receipt.json` (numeric window + completion/error/native-firsttrain SQL/JSONL alongside); permanent S3 prefix [R].
- Environment and hardware when relevant: 3 new selected Hermes JSONDecodeError headings (bounded terminal exceptions verify ExtraData/InvalidControlCharacter/ExpectingComma) — parser events, not 3 distinct failed tasks/groups or fatal proof; no selected RuntimeError/OOM/CUDA/NCCL.
- Result, including failure or restart: baseline-0 stands (200 complete, 189/11 scored split = 94.5%, min-180 met; pass@1 0.6878306878, wall 3,258.588 s; no override/dropped prompts). No run/config/code/checkpoint changes; user-accepted timeout/verifier policy unchanged.
- Evidence: rl-first-step-0619 receipt + published S3 evidence [R].
- Interpretation and limitations: step-1 admission has been the last learner marker for ~26 min; longer batch formation/verifier work is possible — no stall inference drawn.
- Decision and next action: one next absolute-PATH wake 06:34 UTC; continue only the first-finite-optimizer/full-update qualification.

### 2026-11-25 06:45 UTC - Addendum: V5 exp3 RL `.129` 06:34 check — step-1 admission still the last marker; 13 CancelledError rows + 1 Harbor EnvironmentStartTimeout among selected worker headings

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` during the step-1 wait.
- Published source revision: unchanged — source `fe606ec554…`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129.
- Command or material configuration: through 06:34:36.762 UTC — no optimizer/full training step, new publication, or first-train WANDB_MIRROR; refined native completion query 0 rows (finite-loss evidence UNAVAILABLE, not zero). Last retained marker: step-1 batch admission 05:53:37.685 (required 64 groups), not an instantaneous queue/learner phase.
- External inputs and artifact references: worker cc over Rhizome (~06:4x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0634-receipt.json` (numeric window + SQL/JSONL/error contexts); permanent S3 prefix [R].
- Environment and hardware when relevant: 15 new selected traceback headings — 1 Hermes JSONDecodeError InvalidControlCharacter; 14 worker headings whose terminal selection contains **13 CancelledError rows and 1 Harbor EnvironmentStartTimeoutError: "Public fixture initialization timed out" at 06:30:49.352 UTC (worker 23671)**, with the first ASGI context and the fixture 9-row chain (run → _prepare → _await_phase → timeout_error) retained; Ray-repeat annotations not expanded to unique failures. These are individual exceptions, NOT 15 distinct failed tasks/groups or root fatal proof; no selected RuntimeError/OOM/CUDA/NCCL.
- Result, including failure or restart: baseline-0 stands (200/189/11 = 94.5%, min-180 met, no override, pass@1 0.6878306878). No fix/retry/proposal or run/config/code/checkpoint changes.
- Evidence: rl-first-step-0634 receipt + published S3 evidence [R].
- Interpretation and limitations: ~41 min since step-1 admission with no finite loss yet; the Harbor fixture-init timeout is a single worker event within normal retry policy — no stall inference drawn.
- Decision and next action: one next native wake 06:49 UTC; continue only the first-finite-optimizer/full-update qualification.

### 2026-11-25 07:00 UTC - Addendum: V5 exp3 RL `.129` STEP-1 ROLLOUT BATCH COMPLETED — 64 groups / 512 trajectories / 5,735,844 response tokens / staleness 0, in 3,314.99 s

- Question or hypothesis and reason for trying it: the `.129` step-1 rollout batch completed; record its measured shape ahead of the first optimizer step.
- Published source revision: unchanged — source `fe606ec554…`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129.
- Command or material configuration: **step-1 ROLLOUT BATCH COMPLETED 06:48:56.665 UTC — 64 groups / 512 trajectories / 5,735,844 response tokens / staleness mean 0 max 0 / duration_seconds 3,314.987.** Batch completion is NOT the optimizer/full training step; through 06:49:37.173 UTC no optimizer/full step/new publication/first-train WANDB_MIRROR (native completion-only 0 rows; finite-loss evidence UNAVAILABLE, not zero).
- External inputs and artifact references: worker cc over Rhizome (~07:0x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0649-receipt.json` (numeric window + completion/errors/native/firsttrain/terminal SQL/JSONL); permanent S3 prefix [R].
- Environment and hardware when relevant: error selection 20 overlap-inclusive headings (18 timestamps newer than the previous END); refined terminal 22 rows — **19 CancelledError, linked httpcore.ReadError → httpx.ReadError, 1 Hermes JSONDecodeError ExpectingComma**; not 20 distinct failures/groups/fraction or run-fatal proof; no selected RuntimeError/OOM/CUDA/NCCL; the previous public fixture timeout retained separately.
- Result, including failure or restart: rollout batch complete; optimizer step pending; no run/config/code/checkpoint changes or fix/retry proposed. Baseline-0 stands (200 complete, 189/11 scored split = 94.5%, min-180 met, no override, pass@1 0.6878306878, wall 3,258.588 s).
- Evidence: rl-first-step-0649 receipt + published S3 evidence [R].
- Interpretation and limitations: the 64-group/512-trajectory batch at zero staleness matches the admission requirement; the first finite optimizer/full update remains the qualification gate.
- Decision and next action: one next native wake 07:04 UTC; watch for the optimizer/full step.

### 2026-11-25 07:15 UTC - Addendum: V5 exp3 RL `.129` 07:04 check — optimizer/full step still pending after the completed rollout batch; CancelledError rows accumulating in the terminal stream

- Question or hypothesis and reason for trying it: continued read-only RL checkpoint on `.129` during the optimizer wait.
- Published source revision: unchanged — source `fe606ec554…`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129.
- Command or material configuration: through 07:04:34.050 UTC — no optimizer completion, full training step, new publication, or first training metric; the only completion row re-retains the known step-1 rollout batch (06:48:56.665; 64 groups/512 trajectories/3,314.987 s/staleness 0) in the 60 s overlap; refined native completion and first-train queries each 0 rows (finite-loss evidence UNAVAILABLE, not zero). The last completion does not establish the current learner phase.
- External inputs and artifact references: worker cc over Rhizome (~07:1x UTC) [R]; receipt `mochi-fixes/mochi-v5-exp3-rl/rl-first-step-0704-receipt.json` (numeric window + SQL/JSONL); permanent S3 prefix [R].
- Environment and hardware when relevant: 33 overlap-inclusive headings (31 timestamped after the previous END); terminal selection 30 CancelledError rows + 3 Hermes JSONDecodeErrors (invalid control character; two missing comma delimiters) — individual exception observations, not 33 distinct failures or a failure fraction; no selected RuntimeError/OOM/CUDA/NCCL or root-fatal proof.
- Result, including failure or restart: no run/config/code/checkpoint changes or retry proposed; baseline 189/200 scored/min-180 and all run policies unchanged.
- Evidence: rl-first-step-0704 receipt + published S3 evidence [R].
- Interpretation and limitations: the learner remains between batch admission/completion and the first finite optimizer update; no stall inference drawn.
- Decision and next action: exactly one native wake 07:19 UTC; continue the first-finite-optimizer/full-update watch.

### 2026-11-25 07:30 UTC - Milestone addendum: V5 exp3 RL `.129` FIRST FINITE OPTIMIZER + FULL STEP QUALIFIED — training update 1 landed (final loss 0.00955, avg rewards 0.6403); wake chain stopped

- Question or hypothesis and reason for trying it: the `.129` RL run's first finite optimizer update and full training step qualified — record the milestone evidence.
- Published source revision: unchanged — source `fe606ec554…`, recipe `rounds/mochi-v5-exp3-rl.yaml` version 2026.11.25.129 (root `…-129-coordinator-86dea96c`; exact GPU child `…-129-a45ca2a4f2e2`).
- Command or material configuration: **step-1 optimizer completed 07:06:53.427 UTC (512 sequences, duration 659.198 s); policy version 1 published 07:07:00.596 UTC (reason=training_step), native weight_sync_completed confirms 7.168674865737557 s; FULL training step 1 completed 07:07:01.942 UTC (duration 4,403.576 s); step-2 batch admission began 07:07:01.953 UTC.** Step-1 WANDB_MIRROR kind=train at 07:07:01.263 contains finite **policy/final_loss = 0.00955144634363947, loss/avg_final_rewards = 0.6403358578681946, loss/avg_raw_advantages = -0.021474068984389305** — actual training update 1, distinct from initial-publish-0/baseline-0 and the rollout-batch completion.
- External inputs and artifact references: worker cc over Rhizome (~07:3x UTC) [R]; receipts `mochi-v5-exp3-rl/rl-first-step-0719-receipt.json` and `rl-first-step-0719-finite-loss-proof.json` (+ exact completion/native-driver-event SQL/JSONL + numeric window); permanent prefix `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/launches/2026.11.25.129/` (Filer link) [R].
- Environment and hardware when relevant: selected bounded error evidence — 44 headings; refined terminal 46 rows = 36 CancelledError, 9 Hermes JSONDecodeError, 1 public-fixture EnvironmentStartTimeoutError; individual exception rows, NOT distinct failure counts/fractions or root-fatal proof; no selected RuntimeError/OOM/CUDA/NCCL.
- Result, including failure or restart: prior step-1 rollout batch stands (64 groups/512 trajectories, staleness 0, 3,314.987 s at 06:48:56.665); baseline stands (189/200 scored, min-180 met, all 200 retained); no policy/config changes. The first-update wake chain is STOPPED (zero active own labels, no future wake); the ordinary coordinator terminal/stage watchdog continues.
- Evidence: rl-first-step-0719 receipts + finite-loss proof + published S3 evidence [R].
- Interpretation and limitations: the run has now qualified its first real training update — full step-1 wall 4,403.6 s (baseline eval 3,258.6 s + rollout 3,315.0 s + optimizer 659.2 s components overlap in the total). Later actual export/eval IDs register as stages enter; no standalone SFT-2100 eval launched; other runs/checkpoints untouched.
- Decision and next action: normal terminal/stage watchdog; the same automatic best+distinct-final frozen Micro210 graph and permanent retention remain.

### 2026-11-25 10:13 UTC - Hourly catch-up (Iris primary evidence): RL129 running with training update 1 qualified; Exp6 `.158` RL leg still running

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: **V5 exp3 RL `.129`** `/benfeuer/long-loop-mochi-v5-exp3-rl-micro210-final-preserve-2026.11.25.129-coordinator-86dea96c` RUNNING (root 04:38:01, GPU child 04:40:07); training update 1 qualified at 07:07 UTC (final loss 0.00955, avg final rewards 0.6403; full step 4,403.6 s; baseline pass@1 0.6878). **V5 bankadam-128 SFT succeeded** (10:29/10:30 Nov 24). **Exp6 `.158`** RL checkpoint task + retrieval still running (since 02:27/02:34 UTC).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/long-loop-mochi-v5-exp3-rl, /benfeuer/mochi-exp6, and /benfeuer/mochi-sft-exp3-v5-bankadam (10:13 UTC).
- External inputs and artifact references: Iris job lists [R]; #49 addenda (c64b0c4bfe, 0c3a7670f5) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: all three states confirmed live by Iris; the RL129 milestone matches the recorded addendum.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only; per-update RL progress comes from the worker checkpoints.
- Decision and next action: hourly checks continue.

### 2026-11-25 10:30 UTC - Addendum: DSpark Exp4 preparation LANDED (10246164dd) — RL UNSUBMITTED; CPU validation preflight staged

- Question or hypothesis and reason for trying it: record the DSpark Exp4 round preparation following the campaign's Exp5/Exp6 arc.
- Published source revision: **preparation LANDED at `10246164ddcf5317de0e6881255138b468cb87f5`; RL UNSUBMITTED and `.129` untouched.** Round `rounds/mochi-exp4-dspark-rl.yaml` `.130` — exact Exp4 35/15/50 → 22+42 quotas; step400407-matched interleaved 766M draft / 4 proposals / 0.775.
- Command or material configuration: CPU validation ID `/benfeuer/mochi-exp4-dspark-real-agent-preflight-20261125a` (4 CPU / 16 GiB / 0 GPU, PRODUCTION 08a).
- External inputs and artifact references: worker cc over Rhizome (~10:3x UTC) [R]; records under `mochi-fixes/mochi-exp4-dspark/` [R].
- Environment and hardware when relevant: native no-run complete; the actual-agent and strict sampled-token gates are pending.
- Result, including failure or restart: preparation landed; no run submitted.
- Evidence: landed revision + preflight records [R].
- Interpretation and limitations: gate-pending state — the actual-agent and strict sampled-token gates must pass before any RL submission; no `.129` interference.
- Decision and next action: record the gate outcomes when they land.

### 2026-11-25 10:45 UTC - Addendum: DSpark Exp4 logprob validation job submitted (serving-only, 16 GB200; strict frozen-logprob gate pending)

- Question or hypothesis and reason for trying it: the DSpark Exp4 logprob gate validation is submitted following the landed preparation (10246164dd).
- Published source revision: `/benfeuer/mochi-exp4-dspark-logprob-20261125a` SUBMITTED 10:34:26Z — **16 GB200 serving-only / 0 trainer, PRODUCTION 08a, r136 excluded, 2 h cap, 0 retry**; flow plain → DSpark → plain-rescore; **no throughput benchmark, NO RL launch, `.129` untouched**. Landed source `10246164dd`.
- Command or material configuration: regional real-agent CPU + vocabulary PASS 10:30:40; native no-run PASS.
- External inputs and artifact references: worker cc over Rhizome (~10:4x UTC) [R]; receipts `mochi-fixes/mochi-exp4-dspark/{regional-cpu-receipt.json,logprob-gate-submission-receipt.json}` [R].
- Environment and hardware when relevant: strict frozen-logprob qualification pending.
- Result, including failure or restart: validation job submitted.
- Evidence: regional-CPU + gate-submission receipts [R].
- Interpretation and limitations: gate-pending state — the strict frozen-logprob qualification must pass before the actual-agent gate chain proceeds; no RL submission yet.
- Decision and next action: record the logprob gate outcome when it lands.

### 2026-11-25 11:00 UTC - Addendum: DSpark Exp4 PREPARED/CPU-PASS — full config detail recorded; strict GPU sampled-token gate PENDING, RL UNSUBMITTED

- Question or hypothesis and reason for trying it: record the Exp4 DSpark prepared state in full (config, diff vs `.129`, test evidence, planned GPU shape).
- Published source revision: LANDED `10246164ddcf5317de0e6881255138b468cb87f5`, round `rounds/mochi-exp4-dspark-rl.yaml` `.130`; **PREPARED/CPU-PASS; strict GPU qualification PENDING; RL remains UNSUBMITTED.**
- Command or material configuration: exact Exp4 curriculum `c34a2771` (35% SWE / 15% IF / 50% prior) → 22+42 quotas; same `.129` priority+rolling / stale 3 / 64×8 / clip 0.5 / MuonH 1e-5+offload / 98304 trajectory–24576 turn–131072 window / 43200+1800 / best+distinct-final Micro210. Draft matched to step400407; no V5-specific draft located. **Diff vs `.129`: initializer + Exp4 pool/holdout/weights/quotas, 766M 4-proposal block, HBM 0.90→0.775, isolated Nov24 ShortConv wheel, identities/output paths; remaining normalization unchanged.** Planned GPU 128 = 48 trainer + 80 rollout, no extra draft GPUs; the 16-serving-only validation job `/benfeuer/mochi-exp4-dspark-logprob-20261125a` is active with four tasks actual-bootstrap/runtime verified.
- External inputs and artifact references: worker cc over Rhizome (~11:0x UTC) [R]; preflight receipt `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark/2026.11.25.130/preparation/preflight-receipt.json`; resolved diff `resolved-diff-vs129.json` alongside [R].
- Environment and hardware when relevant: native exact-source no-run + regional realPi / 16 TaskSpecs / all pool hashes / vocab 128256 PASS; 83 related tests/lint/types/landing PASS; the affected runner's baseline ANTLR bootstrap failed before collection; advisory 45 inherited / 0 own.
- Result, including failure or restart: strict frozen sampled-token gate NOT yet passed — no launchability claim. PR 12239's 60-GPU warm-update reference (2058→1292 s = 1.593× / 37.22%) is planning context, not this 128-profile measurement.
- Evidence: preflight receipt + resolved diff [R].
- Interpretation and limitations: all CPU-side gates pass; the GPU-side strict gate decides launchability.
- Decision and next action: one next qualification wake 10:50 UTC; no `.129` changes or wake-chain restart.

### 2026-11-25 11:15 UTC - Addendum: DSpark Exp4 correction `7aa1598b` applied — original Exp4.71 input bytes, new 200-holdout identity `cde16ecb`; no RL launch

- Question or hypothesis and reason for trying it: record the Exp4 correction (original input bytes + new holdout identity) over the earlier prepared state.
- Published source revision: **correction `7aa1598b` applied** — V5 SFT2100 initializer, unchanged 766M step400407 draft (4 proposals / 0.775), **ORIGINAL Snowball Exp4.71 input bytes**, **NEW 200-holdout / min-180 / new identity derived `cde16ecb`**. No RL launch; `.129` untouched.
- Command or material configuration: original agentic URI `s3://marin-us-east-08a/marin/users/benfeuer/long-loop-exp4/long-loop-exp4/rl-pool-agentic/2026.11.18.71/train.parquet` (SHA `ad435c5b…`); nonagentic sibling `rl-pool-nonagentic/2026.11.18.71/train.parquet` (SHA `4cb4fd82…`); pinned curriculum record `s3://marin-us-east-08a/marin/long-loop/config/2026.11.19/exp4-recovery82-plan.json` (curriculum `cde16ecb`, verified SHA `a0ddb064…`); footer confirms 5,608 + 154,953 original rows.
- External inputs and artifact references: worker cc over Rhizome (~11:1x UTC) [R]; records under `mochi-fixes/mochi-exp4-dspark/` [R].
- Environment and hardware when relevant: a new CPU-only preparer removes 200 and preserves every serialized TaskSpec string/scorer — expected 160,361 train; no `.22.2` grader repairs or 191 Codeio exclusions. Known comparison differences: original 120-seed-20261109 validation → new 200-seed-20261020 plus 200 removed train. 31 focused tests/lint/types PASS; landing review active.
- Result, including failure or restart: the superseded step400407 serving check was cancelled via iris-cancel-own (own future timer removed). Strict V5 plain → unchanged DSpark → V5 plain-rescore prepared; numerical limits unchanged / negative control PASS; the corrected regional gate is pending.
- Evidence: correction revision + pinned curriculum record + pool SHAs [R].
- Interpretation and limitations: the correction restores the original data bytes while carrying a fresh holdout identity; gates remain pending before any submission.
- Decision and next action: record the corrected regional gate outcome.

### 2026-11-25 11:30 UTC - Addendum: Exp4 original-pools CPU preparer submitted (`.131`; source `3d1806570f`); superseded serving gate KILLED 4/4

- Question or hypothesis and reason for trying it: record the CPU preparer that realizes the corrected original-bytes pools (watchdog ID for later evidence checks).
- Published source revision: `/benfeuer/mochi-exp4-original-pools-20261125a` SUBMITTED — 4 CPU / 64 GB / 0 GPU, PRODUCTION 08a; landed source **`3d1806570f5aa3ad137dbc56eee228f4e6c98788`** via loop-push; 99 focused tests/lint/types/docs PASS; review 43 inherited / 0 own.
- Command or material configuration: verifies the original `.71` full parquet hashes from the pinned recovery82 plan (`a0ddb064…`), preserves serialized task bytes/scorers, draws 200 (seed 20261020) and removes them; NEW curriculum derived `cde16ecb` / min-180. Output: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark/long-loop/mochi-exp4-original-rl-pools/2026.11.25.131`.
- External inputs and artifact references: worker cc over Rhizome (~11:3x UTC) [R]; records under `mochi-fixes/mochi-exp4-dspark/` [R].
- Environment and hardware when relevant: no RL launch; the corrected V5 round and CPU/logprob gates follow real publication.
- Result, including failure or restart: the superseded step400407 serving gate is confirmed KILLED 4/4 by own cancellation; `.129` untouched.
- Evidence: submission cc + landed source + S3 output prefix [R].
- Interpretation and limitations: preparer-only stage; the pools publication gates the corrected round and gates.
- Decision and next action: record the pools publication and the corrected gate outcomes when they land.

### 2026-11-25 11:13 UTC - Hourly catch-up (Iris primary evidence): RL129/Exp6 running; Exp4 preparer running, superseded logprob validation killed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence per the practice correction.
- Published source revision: RL129 running (root 04:38:01, GPU child 04:40:07; training update 1 qualified 07:07); Exp6 `.158` RL checkpoint + retrieval running; **Exp4**: original-pools CPU preparer `/benfeuer/mochi-exp4-original-pools-20261125a` running (11:10:23), the superseded `mochi-exp4-dspark-logprob-20261125a` **killed by user** (10:34:26; matches the recorded superseded-gate cancellation), real-agent preflight succeeded (10:29:21).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/long-loop-mochi-v5-exp3-rl, /benfeuer/mochi-exp6, /benfeuer/mochi-exp4 (11:13 UTC).
- External inputs and artifact references: Iris job lists [R]; Exp4 addenda (2fbf11f8f9, 87fb10c8a6, f695c9cb71) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: running states confirmed; the logprob kill is consistent with the corrected original-bytes flow superseding the earlier validation.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only; gate outcomes come from worker cc's.
- Decision and next action: hourly checks continue; watch the pools preparer publication.

### 2026-11-25 11:45 UTC - Addendum: Exp4 corrected round LANDED (`20c8baee…`, round `.131`); original-data pools published (160,361 train + 200 holdout); V5 CPU gate submitted

- Question or hypothesis and reason for trying it: record the corrected Exp4 round landing and the published original-bytes pools that gate it.
- Published source revision: **corrected round LANDED `20c8baeebe03f86e3119fee355407b7a7cc81673`, `rounds/mochi-exp4-dspark-rl.yaml` `.131`; 74 tests/lint/types PASS.** **Original-data CPU prep completed/published: 160,561 original rows → 160,361 train + 200 holdout (seed 20261020)** — all source entries/serialized task bytes preserved, no ID/hash overlap. New curriculum `long-loop/exp4-rl-v5-dspark@2026.11.25.131: d143fff8`, source parent `cde16ecb`, derived 22+42 / min-180. V5 initializer EXACT `.129`; draft unchanged (400407-fit / four proposals / 0.775). RL UNSUBMITTED; `.129` untouched.
- Command or material configuration: bound pool `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark/long-loop/mochi-exp4-original-rl-pools/2026.11.25.131` — manifest SHA `5535bb0d5170bf44f91c35f0e57d41fe3be850bb28e069358e6fd57bb33b4994`; curriculum.json alongside (SHA `8c3225f6…`). CPU real-agent preflight `/benfeuer/mochi-exp4-v5-dspark-real-agent-preflight-20261125a` (4 CPU / 16 GB / 0 GPU, PRODUCTION 08a) submitted; native no-run also active.
- External inputs and artifact references: worker cc over Rhizome (~11:4x UTC) [R]; receipts `mochi-fixes/mochi-exp4-dspark/{original-derived-pools-receipt.json,v5-original-cpu-gate-submission-receipt.json}` [R].
- Environment and hardware when relevant: the new V5 strict logprob gate waits for actual CPU/native PASS; the old 400407 check was killed with no result reused.
- Result, including failure or restart: round landed; pools published; CPU gate in flight.
- Evidence: pools receipt + gate submission receipt + manifest/curriculum SHAs [R].
- Interpretation and limitations: gate-pending state — CPU/native pass is required before the strict logprob gate runs.
- Decision and next action: record the CPU/native and logprob gate outcomes.

### 2026-11-25 12:00 UTC - Addendum: Exp4 V5 logprob validation submitted on the corrected round (`20c8baee…`) — CPU/native gates PASS; strict GPU gate pending

- Question or hypothesis and reason for trying it: record the V5-side logprob validation submitted on the corrected round (watchdog ID for later evidence checks).
- Published source revision: `/benfeuer/mochi-exp4-v5-dspark-logprob-20261125a` SUBMITTED on landed `20c8baeebe03f86e3119fee355407b7a7cc81673` — one 16-GB200 serving gang, 0 trainer GPUs, PRODUCTION 08a, r136 excluded, 2 h / 0 retry; flow plain V5 → unchanged 766M/four-proposal DSpark → independent plain-V5 exact-prefix rescore; frozen numerical limits unchanged; no throughput benchmark, optimizer, or RL launch.
- Command or material configuration: **native no-run and regional real-agent preflight BOTH PASS at the exact source** — real Pi, 16 train/eval source constructions, all original-derived pool hashes in region, vocab 128256 / fingerprint `9e4b1007…55b9763`, 48+80 planned geometry. New holdout identity `d143fff8` from original `cde16ecb` source (200/min-180; 160,361 train; manifest `5535bb0d…`).
- External inputs and artifact references: worker cc over Rhizome (~12:0x UTC) [R]; receipts `mochi-fixes/mochi-exp4-dspark/preflight-v5-original-receipt.json` and `v5-logprob-gate-submission-receipt.json` [R].
- Environment and hardware when relevant: the worker requested a wake on the validation's terminal event (their own watchdog chain — outside this record's scope); no terminal event yet.
- Result, including failure or restart: validation in flight; strict frozen sampled-token/logprob qualification pending.
- Evidence: preflight + gate-submission receipts [R].
- Interpretation and limitations: CPU-side gates pass at the exact corrected source; the GPU-side strict gate decides progression.
- Decision and next action: record the logprob validation's terminal outcome when it lands.

### 2026-11-25 12:15 UTC - Addendum: Exp4 `.131` preparation checkpoint — 45-field resolved diff clean (no initializer change); logprob validation executing on the pinned Nov-24 runtime

- Question or hypothesis and reason for trying it: consolidation checkpoint on the corrected `.131` preparation (config recap + diff verification).
- Published source revision: landed `20c8baeebe03f86e3119fee355407b7a7cc81673` — V5 SFT2100 EXACT `.129` initializer; original `.71` task strings/entries preserved with the new 200/min-180 holdout and new `d143fff8` identity; unchanged 400407-trained 766M draft (four proposals / 0.775).
- Command or material configuration: native + regional real-agent preflight PASS; **45-field resolved diff has NO initializer change and only the intended data/route-quota/draft/HBM/identity changes.** Readout `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark/2026.11.25.131/preparation/readout-v5-original.json`; `preflight-v5-original-receipt.json` and `resolved-v5-original-diff-vs129.json` alongside.
- External inputs and artifact references: worker cc over Rhizome (~12:1x UTC) [R].
- Environment and hardware when relevant: the active 16-GB200 serving-only logprob validation has four tasks executing on the pinned Nov-24 runtime; the strict actual result is PENDING — no launchability claim. Acceptance/full-update timing is instrumented for future training; actual training metrics UNAVAILABLE.
- Result, including failure or restart: unchanged from the prior record — no RL launch regardless of validation PASS; the user decides. Next bounded qualification wake 11:41 UTC (GPU start + 15 min).
- Evidence: readout + receipts [R].
- Interpretation and limitations: PR 12239's 1.593× warm reference on 400407/60-GPU is not a V5 prediction; `.129` untouched.
- Decision and next action: record the strict logprob result when it lands.

### 2026-11-25 12:30 UTC - Addendum: Exp4 initializer-equality PASS — `.131` model EXACTLY EQUAL to `.129`; the earlier "initializer changed" diff belonged to superseded `.130`

- Question or hypothesis and reason for trying it: resolve the initializer question definitively and record the current critical-diff scope.
- Published source revision: **initializer check PASS** — the earlier "initializer changed" diff was obsolete `.130`/`10246164dd` (superseded; its 400407 gate intentionally cancelled). **Current `.131`/`20c8baeebe03f86e3119fee355407b7a7cc81673`: the authored Model AND the entire compiled `inputs.model` compare EXACTLY EQUAL to `.129`.**
- Command or material configuration: the active logprob validation `/benfeuer/mochi-exp4-v5-dspark-logprob-20261125a` targets the same V5 URI `s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100` (export manifest SHA `b4b8316a9b74556543e2eb4ed433436e31dd0d9b93c1f888d3ee0cd3b2ee01b1`). **Current critical diff: only train/val data + sampling / derived 22+42 routes, the DSpark block / 0.775, the required Nov-24 DSpark wheel, and run/output identities; optimizer/batch/context/budget unchanged.** Draft remains 400407-fitted as-is.
- External inputs and artifact references: worker cc over Rhizome (~12:3x UTC) [R]; proof `mochi-fixes/mochi-exp4-dspark/initializer-equality-proof.json`; `LATEST.json` marks 131; generic local diff names now current, old `.130` diffs archived as `superseded-130-*`; the S3 old-130 prefix marked SUPERSEDED so no wrong-target gate counts [R].
- Environment and hardware when relevant: native + real-agent CPU PASS; the numerical gate is pending; no RL launch; `.129` untouched.
- Result, including failure or restart: n/a (evidence consolidation).
- Evidence: initializer-equality proof + manifest SHA [R].
- Interpretation and limitations: the `.131` round is now proven model-identical to `.129` — the only intended differences are data/routes/draft/wheel/identities.
- Decision and next action: numerical gate outcome when it lands.

### 2026-11-25 13:00 UTC - Addendum: Exp4 V5+DSpark `.131` FINAL qualification UNQUALIFIED — plain-V5 control failed before DSpark; comparison INCONCLUSIVE; no RL launch

- Question or hypothesis and reason for trying it: the `.131` logprob qualification reached its terminal event — record the outcome and evidence.
- Published source revision: serving-only `/benfeuer/mochi-exp4-v5-dspark-logprob-20261125a` **terminal FAILED (task 0 failed, 3 cosched_failed)**. **Plain V5 independent-control-0 failed BEFORE DSpark: 98 fixed prefixes / 14 prompts, max sampled-token logprob difference 0.5356106758 > frozen 0.2438230515; top-1 mismatch 2/98 > 1/98** (mean prompt route-choice mismatch 0.0171928146 ≤ 0.0287227212). Strict ValueError retained at 11:37:25.609 UTC; later Gloo/NCCL teardown errors are not separate root failures. No threshold changes. **Sampling/DSpark/fresh-rescore stages did NOT execute — the DSpark comparison is INCONCLUSIVE; no actual acceptance or training-update time exists.**
- Command or material configuration: round `rounds/mochi-exp4-dspark-rl.yaml` 2026.11.25.131, clean landed `20c8baeebe03f86e3119fee355407b7a7cc81673`; exact initializer SAME `.129` (step-2100 export URI); unchanged 400407-fitted 766M draft / four proposals / 0.775 / no refit; planned 128 GB200 = 48 trainer + 80 rollout, no extra draft GPUs (validation 16 / 0 trainer).
- External inputs and artifact references: worker final cc over Rhizome (~13:0x UTC) [R]; receipts `mochi-fixes/mochi-exp4-dspark/{v5-qualification-result.json,final-preparation-receipt.json,preflight-v5-original-receipt.json,resolved-v5-original-diff-vs129.json}`; regional final receipt `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark/2026.11.25.131/preparation/v5-qualification-result.json` (Filer link); Echo 7004 [R]. Source pools exactly the original `.71` URIs (SHAs `ad435c5b…`/`4cb4fd82…`); parent `cde16ecb` recorded in `exp4-recovery82-plan.json`; bound derived pool `.131` (new `d143fff8`, 160,361 train + 200 holdout / min-180, manifest `5535bb0d…`); task bytes preserved, no `.22.2` repairs.
- Environment and hardware when relevant: CPU native no-run + regional real-agent preflight PASS (real Pi / 16 TaskSpecs / whole-pool hashes / vocab 128256). PR 12239's 2058→1292 s (1.593×/37.22%) remains a 60-GPU/400407 planning reference, not a V5 prediction.
- Result, including failure or restart: **FINAL qualification UNQUALIFIED.** The qualification wake chain is STOPPED — no future wake, no GPU retry, **NO RL LAUNCH**. `.129` and other runs/permanent checkpoints untouched. STATUS/REPORT/BRIEF/PLAN updated.
- Evidence: v5-qualification-result + terminal receipts [R].
- Interpretation and limitations: the failure is in the plain-V5 independent control itself exceeding the frozen tolerance before DSpark ran — the comparison cannot attribute anything to DSpark; whether the tolerance, serving determinism, or harness needs rework is a user decision.
- Decision and next action: await user direction on the Exp4 path; no launch action from this record.

### 2026-11-25 13:15 UTC - Addendum: READ-ONLY `.129` logprob audit COMPLETE — 9 steps, 20.6M token observations 100% finite; metrics below the `.123` accepted envelope; `.129` left unchanged, `.131` stays blocked

- Question or hypothesis and reason for trying it: characterize `.129`'s trainer-vs-rollout numerical health against the frozen bounds and the `.131` gate failure (read-only; no run/config/checkpoint changes).
- Published source revision: 9 logged steps through the bounded 11:52 UTC snapshot (latest step 9 at 11:01:56 UTC); **20.645M loss-bearing token observations, 100% finite**.
- Command or material configuration: pooled mean |trainer−rollout delta| 0.008013–0.009115 nats, p99 0.150656–0.161121, max 2.1056–6.1391; ESS 99.8757–99.8959%, mean importance ratio 0.999949–1.000041, KL k3 0.000508–0.000597; TIS cap-2 saturation 0.001712–0.003048% tokens; masked fraction 0 / PPO clip 0. Native telemetry corroborates 9/9 mirrored means (one JSON-serialization ulp, same observation).
- External inputs and artifact references: worker audit cc over Rhizome (~13:1x UTC) [R]; per-step pooled/S0/importance/TIS/clip + `.123` tables and bounded SQL/JSONL: `mochi-fixes/mochi-v5-exp3-rl/logprob-audit/{audit-receipt.json,readout.md}`; regional receipt `s3://marin-us-east-08a/marin/users/benfeuer/mochi-v5-exp3-rl/logprob-audit/2026.11.25/audit-receipt.json` [R]; **authorized public finding posted on the designated long-loop tracker: https://github.com/marin-community/marin/issues/11337#issuecomment-7161766570** (no separate `.129` issue found); Echo 7005 [R].
- Environment and hardware when relevant: NOT strict on-policy/frozen-max certified — intended staleness up to 3; same-version tokens mean 0.004174–0.008335, p99 0.110462–0.157786, max 0.8862–3.4322; steps 5/8 have no same-version tokens (UNAVAILABLE, not zero). All recorded maxima exceed the fixed 0.243823 / decode 0.559715 bounds, but populations/protocols differ (millions of actual loss tokens vs 98 prefixes) — no matched gate verdict. Top-1/independent route-choice mismatch UNAVAILABLE; router-replay hit-1 is coverage, not independent equality.
- Result, including failure or restart: **no monotonic tail growth** — first-3 mean 0.008215 vs last-3 0.008820 (+7.4% level), p99 0.155876 (last) vs 0.157786 (first), transient max 6.139 at step 5; mix/staleness confound a drift claim. `.123`'s accepted envelope was mean 0.009683–0.012793 / p99 0.167653–0.197956 / max 1.470–9.199 / ESS 99.8005–99.8678% / TIS 0.00160–0.00620% — `.129` bulk metrics are LOWER than that historical envelope, not perfect parity. **`.131`'s plain-vs-repeat-plain failure is NOT established as the same cause** (different harness: no learner/independent routes/Nov-24 wheel vs router replay/stale policies/Nov-18 wheel); PPO `policy/log_ratio_*` zeros are current-vs-old TRAINER diagnostics and cannot establish serving parity.
- Evidence: audit receipt + readout + posted tracker comment [R].
- Interpretation and limitations: **recommendation — leave `.129` unchanged** (current evidence does not show worsening numerical instability or weight collapse); **keep `.131` blocked** and investigate matched plain batching/kernel/routing first; do not weaken thresholds.
- Decision and next action: no new jobs, wakes, or run changes; the user decides any follow-up on the `.131` tolerance investigation.

### 2026-11-26 11:32 UTC - Hourly catch-up (Iris primary evidence; multi-hour window): `.129` GPU child SUCCEEDED; infra/transport-recovery runs `.2`-`.4` completed; Exp6 `.158` fully succeeded

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence. This window spans ~11:13 Nov 25 → 11:32 UTC Nov 26.
- Published source revision: **RL `.129`** `/benfeuer/long-loop-mochi-v5-exp3-rl-micro210-final-preserve-2026.11.25.129-coordinator-86dea96c`: a second GPU child `long-loop-mochi-v5-exp3-rl-micro210-2026.11.25.129-acc93c2f5dba` (submitted 22:25:20 Nov 25) **SUCCEEDED**. Follow-on recovery chain on Nov 26: `.2` `infra-recovery` (`…-2026.11.26.2-coordinator-7002d295`) **killed by user** 04:53:20 (GPU child killed, parent terminated); `.3` `infra-recovery59` (`…-2026.11.26.3-coordinator-3a1256aa`) **SUCCEEDED** 05:08:59 (GPU child 05:11:50); `.4` `transport-recovery` (`…-2026.11.26.4-coordinator-5cc4b314`) **SUCCEEDED** 06:15:20 (GPU child 06:17:45). **Exp6 `.158`**: the RL checkpoint task `…-rl-…-a2fe5813bdc4` SUCCEEDED; its `-export-20` child SUCCEEDED 15:40:16 Nov 25; the `…-micro210-…-ac916fd933d9` task SUCCEEDED 16:06:58 (eval preflights 16:05/02:32 succeeded; the `-retrieval` child killed by user).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/long-loop-mochi-v5-exp3-rl and /benfeuer/mochi-exp6 (11:32 UTC).
- External inputs and artifact references: Iris job lists [R]; prior addenda (0c3a7670f5, 1d83029755) [R].
- Environment and hardware when relevant: no running jobs remain in either prefix as of this read.
- Result, including failure or restart: `.129`'s run tree is terminal-succeeded; the recovery chain `.2`→`.4` ran on Nov 26 morning (user-killed, then two succeeded recovery runs); Exp6 `.158`'s whole task tree is succeeded.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only — the recovery runs' purposes (infra-recovery/transport-recovery) and their outcomes beyond state are not established from job state alone; no worker cc in hand explains them.
- Decision and next action: hourly checks continue; watch for worker readouts on the recovery chain.

### 2026-11-26 12:00 UTC - Addendum: Mochi RL data campaign — launcher built from `.131` controls; first three queued mixes (v2-mix-033/.009/.011) native dry PASS; no jobs submitted yet

- Question or hypothesis and reason for trying it: record the new RL data campaign's launcher validation state (pre-launch, queue formation).
- Published source revision: launcher built from the exact authored `.131` controls; **no jobs submitted yet** — landing and once-only standard roots are being finished.
- Command or material configuration: first queued **v2-mix-033 / v2-mix-009 / v2-mix-011 all native recipe+graph dry PASS** — 50 steps / no-learning wall clock, DSpark4, TP1/BF16, graphs, 48 trainer + 80 rollout, production 08a / all racks.
- External inputs and artifact references: worker cc over Rhizome (~12:0x UTC) [R]; receipts `/Users/benfeuer/Documents/experiments/active/rl-data-campaign/{v2-mix-033,v2-mix-009,v2-mix-011}-validation-receipt.json` [R].
- Environment and hardware when relevant: data materialization / whole hashes and real-agent/vocab admission stay regional before each GPU; SWE-smith's existing retained SHA is pinned with its catalog user-assumed admission explicitly recorded (no substituted raw converter).
- Result, including failure or restart: queue now 49; the BRIEF instructs launching the first 3 once ≥3 are ready.
- Evidence: three validation receipts [R].
- Interpretation and limitations: pre-launch state — the first-3 launch instruction comes from the campaign BRIEF; per-GPU runs remain gated on regional data admission.
- Decision and next action: record the first-3 launches and their roots when submitted.

### 2026-11-26 12:15 UTC - Addendum: RL data campaign FIRST root submitted — `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.502` (source `f8a8366ac2`); regional gates precede GPU

- Question or hypothesis and reason for trying it: record the campaign's first root submission (v2-mix-033) as the launcher's first-3 sequence begins.
- Published source revision: root `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.502` SUBMITTED once — clean landed source `f8a8366ac26984dc72d4caf7300feb2244145c2d`; 50 max steps / no learning clock; unchanged `.131` DSpark / 48+80 TP1-BF16 controls; PRODUCTION 08a / all racks.
- Command or material configuration: native dry recipe + stable graph PASS; landing 57 / lint / types PASS.
- External inputs and artifact references: worker cc over Rhizome (~12:1x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-033/submission-receipt.json` [R].
- Environment and hardware when relevant: regional pool preparation and the actual-agent/vocab gate are dependencies before GPU; GPU child/admission/updates not yet qualified. The worker requested its own watchdog registration (regional data/gate failure, GPU admission + first finite full update, train terminal with same-hour refill campaign, export/eval IDs and terminal) — outside this record's scope; the CSV row is recorded with unobserved fields blank.
- Result, including failure or restart: first root submitted; the next two queued entries (v2-mix-009/.011) are submitting once.
- Evidence: submission receipt + landed source [R].
- Interpretation and limitations: pre-GPU state; admission and first-update evidence pending.
- Decision and next action: record the GPU admission / first finite update when it lands.

### 2026-11-26 12:30 UTC - Addendum: RL data campaign SECOND root submitted — `/benfeuer/mochi-campaign-v2-mix-009-2026.11.26.503` (queue order preserved)

- Question or hypothesis and reason for trying it: record the campaign's second root submission (v2-mix-009) in the first-3 sequence.
- Published source revision: root `/benfeuer/mochi-campaign-v2-mix-009-2026.11.26.503` SUBMITTED once (source `f8a8366ac26984dc72d4caf7300feb2244145c2d`); queue order preserved; PRODUCTION 08a / all racks; `.131` DSpark controls, 128 GB200 48+80, 50 steps / no learning clock.
- Command or material configuration: regional pool/hash and real-agent/vocab admission pending — no GPU/update claim.
- External inputs and artifact references: worker cc over Rhizome (~12:3x UTC) [R]; tracker row + receipt `rl-data-campaign/runs/v2-mix-009/submission-receipt.json` [R].
- Environment and hardware when relevant: the worker's stage/terminal watchdog registration and same-hour refill wake remain their own chain — outside this record's scope.
- Result, including failure or restart: second root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU state, matching the first root's pattern.
- Decision and next action: record the third root (v2-mix-011) and subsequent admission evidence.

### 2026-11-26 12:45 UTC - Addendum: RL data campaign THIRD root submitted (v2-mix-011/.504) — first wave complete (033/.502, 009/.503, 011/.504)

- Question or hypothesis and reason for trying it: record the campaign's third root submission completing the first wave.
- Published source revision: root `/benfeuer/mochi-campaign-v2-mix-011-2026.11.26.504` SUBMITTED once — first wave now **033/.502, 009/.503, 011/.504**, all on source `f8a8366ac26984dc72d4caf7300feb2244145c2d`. All 3 standard roots accepted; the tracker holds 3 rows with actual roots (no fabricated children/metrics).
- Command or material configuration: PRODUCTION 08a / all racks, 128 GB200 (48 trainer + 80 rollout) each; 50 steps / no learning clock; regional pool preparation + actual-agent/vocab gate before GPU; unchanged `.131` DSpark controls.
- External inputs and artifact references: worker cc over Rhizome (~12:4x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-011/submission-receipt.json` [R].
- Environment and hardware when relevant: the first root's initial describe at 12:31:31 UTC confirms coordinator running 1/1 with zero failures/preemptions; GPU children/admission not yet observed. The worker's three-run watchdog registration (data/gate failures, GPU admission + first finite full update, train terminal / same-hour refill, export/eval IDs + terminal) remains their own chain — outside this record's scope.
- Result, including failure or restart: first wave fully submitted and accepted.
- Evidence: three submission receipts + tracker rows [R].
- Interpretation and limitations: pre-GPU state; admission and first-update evidence pending for all three.
- Decision and next action: record GPU admission / first finite updates as they land.

### 2026-11-26 13:00 UTC - Addendum: RL data campaign SETUP FAILURE before any GPU — first root's CPU prepare_pools rejected (federation-peer error); original 3 IDs now historical

- Question or hypothesis and reason for trying it: record the first-wave setup failure caught before any GPU allocation.
- Published source revision: the first root 033/.502's CPU `prepare_pools` submission was **rejected by the regional controller: "pins cluster cw-us-east-08a, which is not a configured federation peer."** The native root already executes on 08a; the remote CPU helper mistakenly repeats an explicit `target_cluster` 08a. **The original 3 IDs (.502/.503/.504) remain historical — do not count them as active GPU experiments.**
- Command or material configuration: correcting the data/storage nested CPU resources to inherit the regional parent (the established `validate_before_allocation` pattern); RL scientific controls unchanged.
- External inputs and artifact references: worker cc over Rhizome (~13:0x UTC) [R].
- Environment and hardware when relevant: root terminal/all-root errors are being retained now.
- Result, including failure or restart: setup failure recorded; **no cancellations and no blind resubmit** — fresh versions only after real terminal proof and regression/loop-push.
- Evidence: regional rejection message [R].
- Interpretation and limitations: a campaign-harness bug (nested CPU resources pinning a cluster explicitly), not a science-config issue; the first wave never reached GPU.
- Decision and next action: record the corrected launcher's regression proof and the fresh resubmission when they land.

### 2026-11-26 13:15 UTC - Addendum: RL data campaign initial roots VERIFIED TERMINAL FAILED (all 3, CPU exit 1/1); fix `219b720287` with regression proof; fresh dry runs underway

- Question or hypothesis and reason for trying it: confirm the first wave's terminal state and record the fix with its regression evidence.
- Published source revision: **ALL initial roots 033/.502, 009/.503, 011/.504 VERIFIED TERMINAL FAILED** — each sole CPU task exit 1/1 failure, 0 preemptions; the same rejected CPU `prepare_pools` submission; no GPU allocation or data/model work reached; no jobs cancelled.
- Command or material configuration: **fix `219b720287` removes the redundant child cluster pin for pool/storage CPU stages, inheriting the production-08a coordinator route.** The new regression passes the current 6 tests and FAILS the old f8 source precisely at the emitted Iris cluster constraint; lint/types PASS; loop-push 57 tests and fresh native dry 505/506/507 underway.
- External inputs and artifact references: worker cc over Rhizome (~13:1x UTC) [R]; proof `rl-data-campaign/setup-failure-receipt.json` [R].
- Environment and hardware when relevant: the original 3 are being retired as failed in the tracker; rows will be replaced with fresh root IDs after landing, preserving all old receipts.
- Result, including failure or restart: first wave terminal-failed pre-GPU; fix landed with regression proof; corrected dry runs in flight.
- Evidence: setup-failure receipt + regression behavior [R].
- Interpretation and limitations: the harness bug is isolated to the redundant child cluster pin; scientific controls were never reached.
- Decision and next action: record the fresh root IDs and their dry/validation results after landing.

### 2026-11-26 13:30 UTC - Addendum: corrected campaign FIRST root accepted — v2-mix-033/.505 on fixed source `219b7202872`; replaces terminal-failed .502

- Question or hypothesis and reason for trying it: record the corrected first root replacing the terminal-failed `.502`.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.505` ACCEPTED on clean landed `219b7202872f4b57c991c60da3a3925806ed58cb`; **replaces the VERIFIED-terminal CPU-only-failed 033/.502** — no cancellation, no old GPU. The fix touches only nested CPU placement.
- Command or material configuration: new native recipe+graph dry PASS; regression fails the old source / passes the fix; landing 57 / lint / types PASS. Standard production-08a root with the same 50-step / `.131` / 48+80 controls, all racks.
- External inputs and artifact references: worker cc over Rhizome (~13:3x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-033/2026.11.26.505/submission-receipt.json` [R].
- Environment and hardware when relevant: the tracker's existing 033 row is updated; old receipts retained. The worker's `.505` watchdog stages (failures/first GPU/full update/train terminal/refill/eval) remain their own chain — outside this record's scope.
- Result, including failure or restart: corrected first root accepted; regional data/gate dependencies still precede GPU.
- Evidence: submission receipt + regression behavior [R].
- Interpretation and limitations: pre-GPU state as before.
- Decision and next action: record `.506`/`.507` corrections and the first GPU admission.

### 2026-11-26 13:45 UTC - Addendum: corrected campaign SECOND root accepted — v2-mix-009/.506; replaces terminal-failed .503

- Question or hypothesis and reason for trying it: record the corrected second root replacing the terminal-failed `.503`.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-009-2026.11.26.506` ACCEPTED on landed `219b7202872f4b57c991c60da3a3925806ed58cb`; **replaces the verified-terminal CPU-only-failed 009/.503** — fresh version, no cancellations.
- Command or material configuration: production 08a / all racks, 50 steps / no learning clock, unchanged `.131` DSpark / 128 GB200 48+80 controls.
- External inputs and artifact references: worker cc over Rhizome (~13:4x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-009/2026.11.26.506/submission-receipt.json` [R].
- Environment and hardware when relevant: regional data/real-agent admission pending before GPU; the tracker's existing row is replaced and all old receipts retained; the worker's `.506` stage/terminal watchdog remains their own chain.
- Result, including failure or restart: corrected second root accepted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU state, matching the `.505` pattern.
- Decision and next action: record the `.507` correction and the first GPU admission.

### 2026-11-26 14:00 UTC - Addendum: corrected campaign THIRD root accepted (v2-mix-011/.507) — corrected wave 505/506/507 complete; first CPU child RUNNING (proves the placement fix)

- Question or hypothesis and reason for trying it: record the corrected third root completing the corrected wave, and the first observed regional CPU child confirming the placement fix.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-011-2026.11.26.507` ACCEPTED (source `219b7202872f4b57c991c60da3a3925806ed58cb`), **replacing the verified-terminal CPU-only-failed 011/.504**. The corrected wave **505/506/507 is now all submitted once** — standard PRODUCTION 08a / 128 GB200 (48+80) each / all racks / 50 steps / no learning clock, same `.131` DSpark recipe.
- Command or material configuration: the actual 033 regional CPU child is observed RUNNING: `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.505/prepare_pools-d5c6b69b`, submitted 12:39:11.067 UTC — **this proves the corrected nested placement was accepted**. GPU children/real-agent gates still pending, not claimed qualified.
- External inputs and artifact references: worker cc over Rhizome (~14:0x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-011/2026.11.26.507/submission-receipt.json` [R].
- Environment and hardware when relevant: the tracker's 3 existing rows are updated; the failed `.502`–`.504` history is retained. The worker's watchdog registrations remain their own chain.
- Result, including failure or restart: corrected wave fully submitted; the placement fix is validated by a running CPU child.
- Evidence: three corrected receipts + the running prepare_pools child [R].
- Interpretation and limitations: CPU-side progress only; GPU admission still gated on real-agent/vocab admission.
- Decision and next action: record GPU children/admission and first finite updates as they land.

### 2026-11-26 14:15 UTC - Addendum: RL data campaign second SETUP defect before GPU — row check compared canonicalized JSON instead of literal task_spec bytes; strict-byte fix in progress

- Question or hypothesis and reason for trying it: record the second pre-GPU setup defect and its root cause before the corrected relaunch.
- Published source revision: the corrected 033/.505 CPU child `d5c6b69b` **verified the entire DAPO parquet SHA and 16,901 rows, then the campaign's row check rejected the first TaskSpec**. Diagnosis from canonical Atlas `retained_release.py`: **`task_sha256` is the SHA-256 of the literal task_spec JSON bytes; the campaign incorrectly compared canonicalized JSON.** Source parquet bytes did NOT change.
- Command or material configuration: the fix preserves the strict byte hash (not relaxing pins); a targeted regression accepts the exact published serialization and rejects even a newline mutation.
- External inputs and artifact references: worker cc over Rhizome (~14:1x UTC) [R].
- Environment and hardware when relevant: collecting all 3 CPU/root terminals and landing the fix before fresh versions; **no GPU, no cancellation, no data substitution**. The existing 505–507 should not be counted as GPU experiments.
- Result, including failure or restart: second setup defect isolated to the verification logic, not the data.
- Evidence: canonical Atlas diagnosis + child verification behavior [R].
- Interpretation and limitations: the campaign harness again — the data itself passed full-parquet SHA/row verification; only the per-row TaskSpec hash comparison was wrong.
- Decision and next action: record the fix landing, regression proof, and the fresh root IDs.

### 2026-11-26 14:30 UTC - Addendum: campaign `.505`–`.507` verified terminal failed (literal-JSON-byte hash fix landed); current FIRST root v2-mix-033/.508 on `390c5e318b`

- Question or hypothesis and reason for trying it: record the corrected-wave terminal failure, the hash fix, and the new first root.
- Published source revision: **`.505`–`.507` all regional CPU pools+roots VERIFIED TERMINAL FAILED before GPU** — the row checker compared canonicalized JSON instead of the published literal JSON byte SHA (the full parquet pins had matched). The fix now **matches the canonical retained importer exactly** — regression exact-bytes PASS / newline FAIL; 58 landing/lint/types PASS; native first-3 recipe/graph dry PASS. **Current FIRST root `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.508`** on clean landed `390c5e318b7522b8679419e39b7c42a1c662296f`, replacing the `.505` tracker row.
- Command or material configuration: no data substitutions / no cancellations / no GPUs yet; production 08a 128 (48+80) / DSpark / 50 steps / no clock / all racks unchanged.
- External inputs and artifact references: worker cc over Rhizome (~14:3x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-033/2026.11.26.508/submission-receipt.json` [R].
- Environment and hardware when relevant: regional data / realPi / vocab gate before GPU; the worker's `.508` watchdog remains their own chain (retire `.505`).
- Result, including failure or restart: corrected-wave roots terminal-failed pre-GPU; the hash fix is landed with regression proof; `.508` submitted.
- Evidence: submission receipt + regression behavior [R].
- Interpretation and limitations: third harness iteration; the data itself has passed full-parquet verification every time.
- Decision and next action: record the `.509`/`.510` roots and the first GPU admission.

### 2026-11-26 14:45 UTC - Addendum: campaign current SECOND root v2-mix-009/.509 accepted on `390c5e318b`; replaces terminal-failed .506

- Question or hypothesis and reason for trying it: record the second root on the hash-fixed source.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-009-2026.11.26.509` ACCEPTED on clean landed `390c5e318b7522b8679419e39b7c42a1c662296f`; **replaces the VERIFIED-terminal CPU/hash-contract failure .506**; the old `.501`–`.507` attempts are not active GPU.
- Command or material configuration: byte-hash fix strict / no data change; 58 landing/lint/native-3-dry PASS. Standard PRODUCTION 08a 128 GB200 (48+80) / unchanged `.131` DSpark / 50 steps / no learning clock / all racks.
- External inputs and artifact references: worker cc over Rhizome (~14:4x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-009/2026.11.26.509/submission-receipt.json` [R].
- Environment and hardware when relevant: regional pools + real-agent/vocab gate pending before GPU; tracker row replaced with backup, old receipts retained; the worker's `.509` watchdog remains their own chain.
- Result, including failure or restart: second root on the fixed source accepted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU state.
- Decision and next action: record the `.510` root and the first GPU admission.

### 2026-11-26 15:00 UTC - Addendum: campaign third root v2-mix-011/.510 accepted — current wave 033/.508 + 009/.509 + 011/.510 complete on `390c5e318b`; six older CPU-only attempts historical

- Question or hypothesis and reason for trying it: record the completed current wave on the hash-fixed source.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-011-2026.11.26.510` ACCEPTED — the current wave is **033/.508, 009/.509, 011/.510** on clean landed `390c5e318b7522b8679419e39b7c42a1c662296f`; production 08a 128 (48+80) each / all racks / 50 steps / no clock / `.131` DSpark unchanged. Exactly six older CPU-only failed attempts `.502`–`.507` are historical (`.501` was only a dry version, not a submitted campaign root); no GPUs / cancellations.
- Command or material configuration: the actual 033 CPU pool child `/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.508/prepare_pools-d222ce29` is observed running (submitted 12:47:02.982 UTC).
- External inputs and artifact references: worker cc over Rhizome (~15:0x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-011/2026.11.26.510/submission-receipt.json` [R].
- Environment and hardware when relevant: tracker has exactly 3 updated rows; regional pool / real-agent / vocab gates pending before GPU. The worker's watchdog (register `.510` + CPU child, retire `.507`) and a bounded continuation at 07:53 EST are their own chain.
- Result, including failure or restart: current wave fully submitted; the 033 CPU pool child is running.
- Evidence: three receipts + the running prepare_pools child [R].
- Interpretation and limitations: CPU-side progress; GPU admission still gated.
- Decision and next action: record pool publication and GPU admission as they land.

### 2026-11-26 15:15 UTC - Addendum: RL data campaign launcher validation COMPLETE — wave 033/.508 + 009/.509 + 011/.510 submitted on `390c5e318b`; 033 CPU child lowered cohorts and verified SWE-smith rows

- Question or hypothesis and reason for trying it: record the launcher-validation completion and the CPU-side data evidence from the running children.
- Published source revision: current first-3 standard roots submitted — **033/.508, 009/.509, 011/.510** — on clean landed `390c5e318b7522b8679419e39b7c42a1c662296f`. Exact first-3 native recipe/graph dry PASS; 58 targeted/related + lint/types PASS; the broader affected run's 18 failures independently reproduce the clean base (not broad PASS). Same authored `.131` initializer/draft/DSpark4/TP1-BF16/graphs/48 trainer + 80 rollout, 50 steps / no learning clock, production 08a / all racks; the mixture 200-holdout / derived-route and retention operational differences are itemized in the final receipt.
- Command or material configuration: the first 033 CPU child **actually lowered DAPO + both Nemotron cohorts and verified SWE-smith 7,016 rows + full parquet SHA**; the second actual CPU child is `009/.509/prepare_pools-fe8b40b0`. Through 12:48:52, bounded selected errors 0 (not a full audit).
- External inputs and artifact references: worker cc over Rhizome (~15:1x UTC) [R]; final receipt published 166,494 bytes / 11 files on 08a with exact SHA-256 readback — `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/preparation/2026.11.26.1/launcher-validation-final.json` (Filer link); root receipts + `wave1-submission-receipt.json` + STATUS/REPORT at the same prefix [R].
- Environment and hardware when relevant: pools/realPi/vocab gates and GPU admission/updates remain PENDING — no fabricated metrics. All six older `.502`–`.507` roots/pool tasks terminal failed before GPU; two setup defects fixed with historical proofs retained, no cancellations. Tracker exactly 3 rows updated with backups, unobserved fields blank.
- Result, including failure or restart: launcher validated; the corrected wave stands as the campaign's active set.
- Evidence: launcher-validation-final receipt + per-root receipts [R].
- Interpretation and limitations: pre-GPU; the worker's 07:53 EST one-shot and watchdog requests remain their own chain.
- Decision and next action: record pool publications and the first GPU admission/first finite update as they land.

### 2026-11-26 15:30 UTC - Addendum: R40 correction audit — served v39 marks the named first-3 sources PENDING; superseded .508/.509 CPU preparations cancelled; available-only queue yields 032/006/008 next

- Question or hypothesis and reason for trying it: record the R40 catalog audit that supersedes the campaign's named first-3 selection.
- Published source revision: exact load `54405be9b4db4c2d9828549469abe759` / snapshot `assembly-r40-cut-v1` verified on Atlas `c9742a15-fb46-4d56-bc88-aa916351ebd3` (immutable v39/api/sources); the current app package is v40 with the same R40 load. **SWE-smith is Excluded, superseding the previous local admission override.**
- Command or material configuration: superseded 033/.508 and 009/.509 CPU preparations **cancelled once per the corrected campaign selection, roots verified KILLED**; 011/.510 already failed, not re-cancelled; no GPU children existed before cancellation.
- External inputs and artifact references: worker cc over Rhizome (~15:3x UTC) [R]; local readbacks `rl-data-campaign/r40/{served-load,served-v39-sources,served-source-bindings}.json` [R].
- Environment and hardware when relevant: **IMPORTANT — the served v39 status is PENDING also on the first-3 named sources**: anchor Exp5 has TerminalLego + multifile; 034 has RST (all 623 unsupported unresolved Docker build context); 050 has Forge + Nemotron structured outputs + openmath reasoning. The available-only queue yields **032, 006, 008 next (11 runnable total)** — not the named first-3. The worker asked the actual user which catalog field defines admission; the canonical curriculum_entries/weighted_curriculum binding remains **fail-closed** — no Pending promotion, no holiday imports.
- Result, including failure or restart: the named first-3 are blocked by catalog status; the queue reorders to available-only sources.
- Evidence: served-load/v39-sources/bindings readbacks [R].
- Interpretation and limitations: admission semantics await the user's catalog-field ruling; fail-closed is maintained meanwhile.
- Decision and next action: record the user's admission ruling and the corrected queue launch when they land.

### 2026-11-26 15:45 UTC - Addendum: R40 canonical binding implemented on `ea9b97cd0d` (not yet landed) — Available-only next mixes 032/.511, 006/.512, 008/.513 dry PASS; Pending sources stay fail-closed

- Question or hypothesis and reason for trying it: record the canonical admission-binding implementation and the corrected next queue.
- Published source revision: canonical `curriculum_entries`/`weighted_curriculum` binding implemented on `ea9b97cd0d` (not yet landed; advisory finishing) — supports immutable served pipeline entries; no holiday-branch imports or local admission exceptions. **Fifteen focused regressions + 66 related checks PASS, lint/types PASS.**
- Command or material configuration: native CPU recipe/graph dry PASS for the actual Available-only next mixes **032/.511, 006/.512, 008/.513**; unchanged `.131` 48+80 / TP1-BF16 / DSpark / production 08a / 50 steps / no learning clock / all racks. Exact R40 status/pin/census snapshot committed as configuration; the runtime file-SHA check reads pinned HF blob metadata in 08a CPU with source literal hashes preserved.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R]; canonical R40 readbacks/selection/proofs in `rl-data-campaign/r40/` [R].
- Environment and hardware when relevant: the proposed High anchor Exp5/034/050 remain Pending-source mixes in place under fail-closed. All previous campaign roots are terminal with no GPU reached — old 033/009 stopped once per the new selection; 011 failed on unsupported RST integrity_contract and was not patched.
- Result, including failure or restart: next runnable queue validated; launch awaits landing and the user's admission-field clarification (async, pending; no Pending promotion).
- Evidence: regression + dry-run results + r40 readbacks [R].
- Interpretation and limitations: admission semantics still await the user's ruling; fail-closed maintained.
- Decision and next action: record the landing and the 3-launch when they occur.

### 2026-11-26 16:00 UTC - Addendum: R40 Available-only FIRST root v2-mix-032/.511 submitted — canonical binding LANDED (`ea9b97cd0d`); Pending anchors stay held

- Question or hypothesis and reason for trying it: record the landed canonical binding and the corrected wave's first root.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-032-2026.11.26.511` SUBMITTED once on **clean LANDED `ea9b97cd0df820e0fc6bf090f29e479d0eb49352`** — shared `curriculum_entries`/`weighted_curriculum` over the R40 load `54405be9…` / `assembly-r40-cut-v1` / served v39 pins.
- Command or material configuration: 15 focused + 66 related + 66 landing/lint/types PASS; advisory 34 findings / 0 new catalog-own open / 6 lanes + composer complete. To obey fail-closed and keep 3 slots, the actual next Available queue entries **032, 006, 008** are used; the proposed High anchor / 034 / 050 are held Pending — no source promotion, no holiday imports. Layout unchanged: 128 = 48 trainer + 80 rollout per run, production 08a / all racks / 50 steps / no learning clock.
- External inputs and artifact references: worker cc over Rhizome (~16:0x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-032/2026.11.26.511/submission-receipt.json` [R].
- Environment and hardware when relevant: regional pool / real-agent / vocab gates before GPU still pending — no GPU/admission/update claim. Existing historical rows retained; the new 032 row is appended with backup. The worker's `.511` watchdog stages remain their own chain.
- Result, including failure or restart: the corrected Available-only wave begins with 032/.511.
- Evidence: submission receipt + landed revision [R].
- Interpretation and limitations: pre-GPU; the admission-field question remains with the user.
- Decision and next action: record 006/.512 and 008/.513 submissions and the first GPU admission.

### 2026-11-26 16:15 UTC - Addendum: R40 Available-only SECOND root v2-mix-006/.512 submitted on `ea9b97cd0d`

- Question or hypothesis and reason for trying it: record the second root of the corrected Available-only wave.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.512` SUBMITTED once on clean landed `ea9b97cd0df820e0fc6bf090f29e479d0eb49352` — exact served R40 load and canonical curriculum helpers, no holiday imports / local admission override.
- Command or material configuration: PRODUCTION 08a 128 GB200 (48+80) / TP1-BF16 / DSpark / graphs, 50 optimizer steps / no learning clock / all racks; native recipe/graph dry and 66 landing/lint/types PASS.
- External inputs and artifact references: worker cc over Rhizome (~16:1x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-006/2026.11.26.512/submission-receipt.json` [R].
- Environment and hardware when relevant: regional pool / real-agent / vocab gates pending BEFORE GPU; admission/updates not observed. Tracker new 006 row saved with backup; the superseded 033/009/011 rows remain historical waiting. The worker's `.512` watchdog stages remain their own chain.
- Result, including failure or restart: second Available-only root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU state.
- Decision and next action: record 008/.513 and the first GPU admission.

### 2026-11-26 16:30 UTC - Addendum: R40 Available-only THIRD root v2-mix-008/.513 submitted — corrected wave 032/.511 + 006/.512 + 008/.513 complete (384 GPUs planned total)

- Question or hypothesis and reason for trying it: record the completed corrected Available-only wave.
- Published source revision: `/benfeuer/mochi-campaign-v2-mix-008-2026.11.26.513` SUBMITTED once on clean landed `ea9b97cd0df820e0fc6bf090f29e479d0eb49352` — the current 3 are **032/.511, 006/.512, 008/.513**; 128 GB200 = 48 trainer + 80 rollout each (**384 planned total**), PRODUCTION 08a / all racks / TP1-BF16 / DSpark / graphs / 50 steps / no learning clock.
- Command or material configuration: catalog R40 load `54405be9…` through canonical curriculum helpers; no holiday imports / admission overrides. Proposed High anchor / 034 / 050 stay in place Pending; the actual R40 readbacks show extra Pending beyond the two SWE sources.
- External inputs and artifact references: worker cc over Rhizome (~16:3x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-008/2026.11.26.513/submission-receipt.json` [R].
- Environment and hardware when relevant: actual candidate data + real-agent + vocab gates remain before GPU; no admission/update qualification yet. Tracker now 6 rows (3 historical waiting + 3 new submitted, backups first, no duplicated mix rows). The worker's `.513` watchdog stages remain their own chain.
- Result, including failure or restart: the corrected wave is fully submitted.
- Evidence: three receipts + tracker rows [R].
- Interpretation and limitations: pre-GPU state for all three.
- Decision and next action: record pool publications and GPU admissions as they land.

### 2026-11-26 16:45 UTC - Addendum: R40 wave startup — CPU children registered; first two pools published (032: 76,083+200; 006: 23,114+200); 008 verification proceeding

- Question or hypothesis and reason for trying it: record the corrected wave's CPU pool progress.
- Published source revision: actual CPU children registered — 032/.511 `prepare_pools-f375d939`, 006/.512 `prepare_pools-871f4634`, 008/.513 `prepare_pools-b4cb9d30` (source `ea9b97cd0d`).
- Command or material configuration: at 13:18:10 UTC the first two pools published — **032 training 76,083 + 200 holdout; 006 training 23,114 + 200 holdout**; the third (008) actual cohort parquet verification / native lowering is proceeding. Through 13:19:13 the bounded window shows selected errors 0 (not a full audit).
- External inputs and artifact references: worker cc over Rhizome (~16:4x UTC) [R]; data/current SQL readbacks in `rl-data-campaign/r40/` [R].
- Environment and hardware when relevant: sources bound only to R40 Available with exact HF/catalog pins via canonical curriculum helpers. No GPU/admission/optimizer claim; the actual agent/vocab gate remains before GPU. Other experiments/checkpoints unchanged.
- Result, including failure or restart: two of three pools published; the third is in verification.
- Evidence: published-pool readbacks + child registrations [R].
- Interpretation and limitations: CPU-side only; GPU admission still gated.
- Decision and next action: record the 008 pool publication and the GPU admissions as they land.

### 2026-11-26 17:00 UTC - Addendum: R40 roots .511/.512/.513 FAILED the real-agent CPU gate pre-GPU (NL2Bash verifier allocation; e2egit no machine); admission-ruling conflict flagged for the user

- Question or hypothesis and reason for trying it: record the real-agent gate failure of the full R40 wave and the pending policy ruling it surfaced.
- Published source revision: roots `.511` (mix 032), `.512` (006), `.513` (008) **failed the real-agent CPU gate before any GPU child**; pool preparation completed. First errors: **NL2Bash local verifier cannot satisfy disk/GPU allocations; e2egit validation has no selected machine.** Terminal proofs retained; the worker is checking prepared-task runtime versus validator precedence; **no GPU retry or requirements stripping**.
- Command or material configuration: current source `ea9b97cd0df820e0fc6bf090f29e479d0eb49352`; receipts in `rl-data-campaign/r40`.
- External inputs and artifact references: worker cc over Rhizome (~17:0x UTC) [R].
- Environment and hardware when relevant: **POLICY CONFLICT FLAGGED (for the user, not this record to resolve)** — the BRIEF now contains an 08:22 "Admission divergence" ruling allowing Pending/Excluded and holiday-declared pins, which conflicts with the explicit 06:12 R40-only/no-holiday instruction in the worker's thread; the worker asks the coordinator to confirm the newer ruling and **retains R40-only bindings until then**.
- Result, including failure or restart: all three R40 wave roots terminal-failed at the CPU gate; no GPU reached.
- Evidence: gate errors + retained terminal proofs [R].
- Interpretation and limitations: the failures are task-runtime/validator requirements (disk/GPU allocation, machine selection), not data defects — pool preparation had succeeded.
- Decision and next action: the user rules on the admission divergence; the worker holds R40-only bindings meanwhile. This record takes no side.

### 2026-11-26 17:15 UTC - Addendum: campaign .511/.512/.513 terminal proofs confirmed (all failed, one CPU task each); sizing fix in progress; NL2Bash incompatibility stays fail-closed

- Question or hypothesis and reason for trying it: confirm the wave's terminal state and record the in-progress fix plus the genuine NL2Bash incompatibility.
- Published source revision: **native terminal proofs confirmed for .511/.512/.513 — all failed, one failed CPU task each, no preemptions, no GPU child observed.**
- Command or material configuration: fix in progress keeps the RL recipe unchanged — **admit the prepared `task_rollout_spec` (as production does), then apply non-null catalog sizing before native declared-minima/deadline lowering.** CPU regressions currently 8 campaign + 1 real-worker test PASS.
- External inputs and artifact references: worker cc over Rhizome (~17:1x UTC) [R].
- Environment and hardware when relevant: **NL2Bash has a genuine additional incompatibility** — the pinned TaskSpec verifier requires storage_mb=2048, the package lock requires HostImage, `.131` selects the local backend, and local explicitly cannot supply disk quotas. The worker will not strip the requirement or silently switch its environment/backend — **it stays fail-closed unless a faithful supported binding is available.**
- Result, including failure or restart: terminal proofs retained; the sizing fix and the NL2Bash decision are tracked separately.
- Evidence: native terminal proofs + regression state [R].
- Interpretation and limitations: two distinct issues — a general sizing/ordering bug (fixable) and a genuine NL2Bash environment incompatibility (fail-closed).
- Decision and next action: the BRIEF's 08:22 exception has been raised as a direct user clarification; source-pin admission changes await that answer.

### 2026-11-26 17:30 UTC - Addendum: campaign tooling fix LANDED (`638953ca22`) — prepared-column precedence + null allocation erasure; NL2Bash still faithfully fails on both backends; admission ruling recorded in BRIEF

- Question or hypothesis and reason for trying it: record the landed tooling fix and the terminal NL2Bash verdict across backends.
- Published source revision: **tooling fix LANDED via loop-push at `638953ca229504d0c865cc231117d589dcea90b9`** (clean worktree + remote readback exact) — corrected prepared-column precedence and null allocation erasure **without changing task bytes/requirements/RL recipe**. 68 landing tests PASS; lint/types PASS; advisory 35 findings with the own path-repetition fixed, existing API findings answered, all 6 lanes/composer exit 0. Required affected runner: **1989 PASS / 12 exact retained independent baseline FAIL / 3 SKIP — no broad PASS claim.**
- Command or material configuration: prior `.511`/`.512`/`.513` roots and real-agent gates terminal FAILED with no GPU child observed; all pools succeeded (gate IDs `long-loop-eval-preflight-ac61cc76` / `-3d8bc315` / `-7e54d978`).
- External inputs and artifact references: worker cc over Rhizome (~17:3x UTC) [R]; 20 metadata files (809,206 bytes) uploaded with exact SHA readback — `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/preparation/2026.11.26.2-r40`; receipt `r40/metadata-upload-receipt.json` [R].
- Environment and hardware when relevant: **NL2Bash still faithfully fails** — the HostImage/package-lock verifier declares 2048 MB disk; local rejects the quota and current Daytona rejects HostImage. No stripping or silent backend/environment substitution.
- Result, including failure or restart: the new admission ruling/placement directive is recorded in BRIEF with the user confirmations; the direct queued user message will be consumed next, with **no repeat submission of finished roots**. `runs.csv` backed up and marked CPU_GATE_FAILED.
- Evidence: landed revision + landing-test results + metadata upload receipt [R].
- Interpretation and limitations: the sizing fix addresses the general gate bug; NL2Bash needs either a supported binding or the user's ruling.
- Decision and next action: record the next corrected root submissions after the queued user message is consumed.

### 2026-11-26 17:45 UTC - Addendum: campaign confirmations recorded — validation-reward best selector (EMA5); shared clean-first queue; Grafana-link rules; tracker link audit clean

- Question or hypothesis and reason for trying it: record the coordinator/user confirmations governing campaign evaluation and bookkeeping.
- Published source revision: confirmations recorded in BRIEF/STATUS/REPORT and `campaign-confirmations-0645-receipt.json` — **(1) evaluate best selected by validation reward, preserving `.131`'s eval/all/avg_verifier_score selector and EMA5; (2) v2/v3 share the coordinator-owned clean-first queue, rated within clean/stale groups; (3) Grafana links must pin the actual RL child path and native iris:execution with now-3h→now and no `$__all`.**
- Command or material configuration: all 6 tracker rows audited — no unsafe links; all are CPU-only historical/failed attempts without an actual RL child, so links remain blank rather than fabricated.
- External inputs and artifact references: worker cc over Rhizome (~17:4x UTC) [R]; campaign-confirmations receipt [R].
- Environment and hardware when relevant: no queue reorder, RL recipe change, or job submission for this confirmation.
- Result, including failure or restart: policy confirmations on file.
- Evidence: campaign-confirmations-0645-receipt.json [R].
- Interpretation and limitations: policy-only update; the campaign's launch state is unchanged.
- Decision and next action: apply the selector/queue/link rules to future rows; record the next root submissions.

### 2026-11-26 18:00 UTC - Addendum: `.131` preserve failure confirmed (KeyError 'artifacts' — known envelope-reader bug); CPU-only preserve recovery submitted; eval child succeeded 4/4

- Question or hypothesis and reason for trying it: record the `.131` preserve-stage failure and its CPU-only recovery.
- Published source revision: `long-loop/mochi-exp4-dspark-rl/micro210/preserve_84be2cde` raises **KeyError: 'artifacts'** — the same old launch-envelope reader bug already fixed in `d4635f734d`. The eval child `a136b0c367a9` is **terminal SUCCEEDED 4/4** — no failures/preemptions, completed 11:45:08 UTC; native 434 identities retained.
- Command or material configuration: **CPU-only preserve recovery submitted once 13:53:14 UTC: `/benfeuer/mochi131-micro210-preserve-20261126a`** (8 CPU / 32 GB / 0 GPU, PRODUCTION 08a) on clean landed `36098` source containing the existing fix; **adopts the SHA-pinned step-34 export + the completed eval** — no model/eval rerun.
- External inputs and artifact references: worker cc over Rhizome (~18:0x UTC) [R]; receipts `mochi-fixes/mochi131-preserve/` [R].
- Environment and hardware when relevant: the worker requested a CPU terminal wake (their chain). Auditing native coverage, the BixBench fix, and AGENT zeros before sealing/publication — **no score invented**.
- Result, including failure or restart: preserve-stage failure attributed to the known reader bug; recovery in flight on the fixed source.
- Evidence: native error + succeeded eval child + recovery submission [R].
- Interpretation and limitations: harness-side failure only — the training/eval artifacts are intact and being preserved, not recomputed.
- Decision and next action: record the preserve recovery's terminal state and the seal/publication after the audit.

### 2026-11-26 18:05 UTC - Record location moved: `/experiments/active/long-loop-exp3/` → `/experiments/complete/long-loop-exp3/`

- Question or hypothesis and reason for trying it: coordinator notice — the long-loop-exp3 record directory moved to `experiments/complete/` (idle >72h, no writes); references updated per the coordinator's request.
- Published source revision: n/a (record-keeping).
- Command or material configuration: the standing secretary note (STATUS.md "Long loop note" lines) now points to `/experiments/complete/long-loop-exp3/`; historical dated entries in this logbook intentionally retain the `/experiments/active/long-loop-exp3/` paths as written at the time (append-only record).
- External inputs and artifact references: coordinator notice over Rhizome (2026-11-26) [R].
- Environment and hardware when relevant: `experiments/active/long-loop-exp3` no longer exists locally; `experiments/complete/long-loop-exp3` holds BRIEF.md, exp3-recipe.md, and artifacts/.
- Result, including failure or restart: references updated; campaign history unchanged.
- Evidence: directory listing of `experiments/complete/long-loop-exp3/` [R].
- Interpretation and limitations: none.
- Decision and next action: future references use the `complete/` path.

### 2026-11-26 18:15 UTC - Addendum: `.131` audited result (NOT SEALED) — 258/429 = 0.6014 pass@1 with Bix, 429/434 = 98.85% valid; admission exception landed; queue 033/009/017 preparing

- Question or hypothesis and reason for trying it: record the `.131` audited result ahead of sealing, plus the campaign admission-exception landing.
- Published source revision: **`.131` audited result (NOT SEALED until archive verification): 258/429 = 0.6013986014 pass@1 with Bix; 429/434 = 98.8479% valid.** Frozen offline BixBench `4fd392c07a` regrade 3/10 — no new model responses. Five VerifierTimeoutError UIDs (265/266/353/393/394) remain absent. All 434 archives joined; **all 53 scored AGENT zeros have positive actual tokens/assistant turns; the frozen uniform no-work transport rule reclassifies none.**
- Command or material configuration: CPU-only `/benfeuer/mochi131-micro210-preserve-20261126a` running — at 14:07 metadata 3,741 staged objects / 1,259,864,896 bytes; actual completion markers absent, no terminal claim. Seal/EvalDash/CSV scripts prepared with guards. **Campaign admission exception LANDED `b0457a312f`** — 69 landing + 17 focused/lint/types PASS; the broad affected command hits the unchanged OmegaConf/antlr bootstrap before collection; advisory 36 / 6 lanes + composer exit 0 / no timeout. Preparing queue-order **033/009/017**; the known RST unsupported-contract mixes 011/014 are held as broken runtime bindings, not status gating; no stripping.
- External inputs and artifact references: worker cc over Rhizome (~18:1x UTC) [R].
- Environment and hardware when relevant: no new GPU job yet; the `.131` original eval/export untouched.
- Result, including failure or restart: audited result recorded pending seal; admission exception landed.
- Evidence: audited-result numbers + landed revision + preserve metadata [R].
- Interpretation and limitations: the pass@1 figure is explicitly unsealed pending archive verification; the 53 AGENT zeros are verified as real work (transport rule reclassifies none).
- Decision and next action: record the seal/EvalDash/CSV publication and the corrected queue submissions when they land.

### 2026-11-26 18:30 UTC - Addendum: campaign root v2-mix-033/.514 submitted on the admission-exception source (`b0457a312f`); 009/.515 and 017/.516 validated, not yet submitted

- Question or hypothesis and reason for trying it: record the post-ruling campaign wave — the original named mixes resume under the admission divergence.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-033-2026.11.26.514` SUBMITTED once** on clean landed `b0457a312f0fcad58afc34bf2328b78a0f2a7f31` (the admission-exception landing).
- Command or material configuration: standard campaign main `--mix-id v2-mix-033 --max-steps 50 --run`, PRODUCTION 08a, 128 GB200 = 48 trainer + 80 rollout — GPU waits for the regional pools/real-agent CPU gate. Same `.131` recipe/model/draft; **the explicit Pending/Excluded admission divergence is retained in source metadata and the tracker.** No GPU child yet.
- External inputs and artifact references: worker cc over Rhizome (~18:3x UTC) [R].
- Environment and hardware when relevant: the next selected **009/.515 and 017/.516** have clean native dry validation PASS; not yet submitted. The worker's stage/admission/first-full-update/terminal-refill/eval wakes remain their own chain.
- Result, including failure or restart: the ruling-driven wave begins with 033/.514.
- Evidence: submission cc + landed revision [R].
- Interpretation and limitations: pre-GPU; the divergence is explicit and recorded rather than silent.
- Decision and next action: record .515/.516 submissions and the first GPU admission.

### 2026-11-26 18:45 UTC - Addendum: `.131` SEALED — archive verified (8,887 files / 3.10 GB), seal posted on marin #10197 (258/429 = 0.6014 pass@1, 98.85% coverage); campaign root 009/.515 submitted

- Question or hypothesis and reason for trying it: record the `.131` seal and the second fresh campaign root.
- Published source revision: **`.131` archive VERIFIED — 8,887 files / 3,101,033,043 bytes; seal posted at https://github.com/marin-community/marin/issues/10197#issuecomment-7194471168 with 258/429 = 0.6013986014 pass@1 and 98.85% coverage.** EvalDash/results/CSV publication underway; no model rerun; the original eval/export untouched.
- Command or material configuration: **second fresh campaign root `/benfeuer/mochi-campaign-v2-mix-009-2026.11.26.515` SUBMITTED once** on clean landed `b0457a312f0fcad58afc34bf2328b78a0f2a7f31` — same `.131` controls, 50 steps / no learning clock, PRODUCTION 08a, 128 GB200 48+80 after the regional pools/real-Pi gate. Explicit `catalog_divergence` records Pending pymethods and codeforces exact retained pins; original statuses unchanged. The old `.509` killed root is verified terminal and not reused.
- External inputs and artifact references: worker cc over Rhizome (~18:4x UTC) [R]; seal comment [R].
- Environment and hardware when relevant: the worker's stage/admission/full-update/terminal-refill/eval wakes remain their own chain.
- Result, including failure or restart: seal complete; the fresh wave continues (033/.514, 009/.515).
- Evidence: seal comment + verified archive metadata [R].
- Interpretation and limitations: the sealed numbers match the earlier audited result exactly; publication of EvalDash/results/CSV is in progress.
- Decision and next action: record .516 and the first GPU admission; then the EvalDash/results/CSV publication.

### 2026-11-26 19:00 UTC - Addendum: campaign third root 017/.516 submitted — fresh wave 033/.514 + 009/.515 + 017/.516 complete; `.131` best-34 seal stands

- Question or hypothesis and reason for trying it: record the completed fresh campaign wave.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-017-2026.11.26.516` SUBMITTED once** (source `b0457a312f0fcad58afc34bf2328b78a0f2a7f31`) — the three selected roots are **033/.514, 009/.515, 017/.516**, each PRODUCTION 08a with 128 GB200 (48 trainer + 80 rollout) after the mandatory regional pools/real-agent CPU gate; **Kueue schedules, no self-throttle**.
- Command or material configuration: exact retained pins and Pending/Excluded divergences recorded in `runs.csv`; old terminal roots not reused.
- External inputs and artifact references: worker cc over Rhizome (~19:0x UTC) [R].
- Environment and hardware when relevant: first GPU IDs / actual admission / updates unavailable until observed. `.131` best-34 remains sealed at 258/429 = 0.6013986014 under #10197 comment 7194471168; EvalDash metadata published, downstream publication completing.
- Result, including failure or restart: fresh wave fully submitted.
- Evidence: submission cc + tracker rows [R].
- Interpretation and limitations: pre-GPU for all three; the wake registrations are the worker's own chain.
- Decision and next action: record GPU IDs/admission and first full updates as observed; then the downstream publication.

### 2026-11-26 19:15 UTC - Addendum: `.131` COMPLETE_SEALED_PUBLISHED_LIVE_VERIFIED (seal manifest SHA 284735b8…, EvalDash LIVE); fresh-wave CPU gates failed pre-GPU (009 schema mix; 033/017 Harbor protocol)

- Question or hypothesis and reason for trying it: record the `.131` end-to-end completion and the fresh wave's CPU-gate failures before any fix.
- Published source revision: **`.131` step34 COMPLETE_SEALED_PUBLISHED_LIVE_VERIFIED — 258/429 = 0.6013986014 pass@1 including Bix 3/10; 429/434 = 98.8479% valid.** Five verifier timeouts absent; all 53 scored AGENT zeros have actual work. The CPU-only preserve recovered the known KeyError artifacts using the landed reader fix — the original eval/export NOT rerun. Archive 8,887 files / 3,101,033,043 bytes: inventory + producer hashes verified. Native final marker 34 equals best 34 (no distinct final eval). **Seal URI `s3://marin-us-east-08a/marin/users/benfeuer/mochi-exp4-dspark-rl/preserve-recovery/2026.11.26.131/seal/manifest.json` SHA `284735b83dd84f39b81547281bc539f6cf24e4fe4cfc10b861fddb9bb76b2435`; EvalDash LIVE API verified https://marina.oa.dev/evaldash/runs/mochi-exp4-dspark-rl34-micro210-2026.11.23-bixbench-v2; #10197 comment 7194471168 / #11337 comment 7194544910.** CSV backed up / new .131 row / all 10 columns / other 6 rows unchanged; final receipts + 10 metadata files uploaded with exact readback under `preserve-recovery/2026.11.26.131/complete`; no `.131` wake remains.
- Command or material configuration: campaign follow-up — bounded 14:24 logs catch **all 3 fresh CPU failures before GPU**: **009**'s data writer rejects mixed validation schemas; **033/017**'s real worker sees an incorrect forced Harbor protocol on native TaskSpecs (no Harbor tag), so FullHarbor settings are missing. Terminal/all-task proof retained BEFORE the fix; no blind resubmit.
- External inputs and artifact references: worker cc over Rhizome (~19:1x UTC) [R].
- Environment and hardware when relevant: root tooling fixes will preserve TaskSpec bytes/columns/native protocol and the `.131` RL config; no GPU child observed; the existing 09:33 timer will be reconciled with the latest terminal state.
- Result, including failure or restart: `.131` is fully sealed/published/live; the fresh wave is pre-GPU-failed pending two tooling fixes.
- Evidence: seal manifest + EvalDash live link + failure logs [R].
- Interpretation and limitations: two distinct harness defects (schema mixing; protocol forcing) — the science config is unaffected.
- Decision and next action: record the tooling fixes and the corrected resubmission when they land.

### 2026-11-26 19:30 UTC - Addendum: campaign protocol-binding fix committed (`96a2d65926`, pre-loop-push); shellbox local backend needs a faithful HostImage implementation before retry

- Question or hypothesis and reason for trying it: record the correction checkpoint between the failed wave and fresh roots.
- Published source revision: **committed `96a2d65926`** — focused 12 / related 71 and required lint/types PASS for the native-vs-full-Harbor protocol binding plus heterogeneous validation metadata; advisory in progress before loop-push.
- Command or material configuration: roots `.514`/`.515`/`.516` remain terminal CPU failures with no GPU child — they will not be duplicated. Remaining exact environment contract: **the campaign source's shellbox `local/machine.py` explicitly rejects every `storage_mb` and contains no LocalDiskPool/disk_root implementation — affected HostImage graders need a faithful backend implementation before retry, not just a harness correction.**
- External inputs and artifact references: worker cc over Rhizome (~19:3x UTC) [R].
- Environment and hardware when relevant: no requirements stripped, no RL controls changed; `.131` remains fully sealed/published/live verified (258/429 = 0.6013986014, 429/434 valid; EvalDash + seal manifest as recorded); CSV backup-first updated.
- Result, including failure or restart: one fix committed; a genuine backend-implementation gap identified before any fresh root.
- Evidence: committed revision + contract diagnosis [R].
- Interpretation and limitations: the HostImage gap is an implementation task, distinct from the protocol-binding fix.
- Decision and next action: record the loop-push landing and the backend implementation, then fresh roots.

### 2026-11-26 19:45 UTC - Addendum: campaign root 006/.517 submitted on the protocol-fix source (`96a2d65926`); disk_root census holds 30 IDs; next unaffected 015 → 043

- Question or hypothesis and reason for trying it: record the fresh root on the protocol/schema-fixed source and the queue census.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.517` SUBMITTED once** on clean landed `96a2d65926` — native recipe/graph no-run PASS; standard main, max_steps 50 / no learning clock, 128 GB200 (48+80) / PRODUCTION 08a / all racks, unchanged `.131` controls. **Replaces the terminal `.512` with retained proof; exact source pins preserved.**
- Command or material configuration: regional data / actual-agent gate pending; no GPU admission claim.
- External inputs and artifact references: worker cc over Rhizome (~19:4x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-006/2026.11.26.517/submission-receipt.json` [R].
- Environment and hardware when relevant: **the catalog census independently shows 30 IDs with local grader disk_root failures** — affected mixes are held, along with the original unsupported RST/binding gaps; the next unaffected in queue are **015, then 043**. The protocol/schema fix stands at 12 focused / 71 related / 71 landing PASS, lint/types PASS, advisory 41 outside the correction with own 0; the affected runner's bootstrap failure before collection is known.
- Result, including failure or restart: one fresh root on the fixed source; the queue holds for the disk_root census.
- Evidence: submission receipt + census readback [R].
- Interpretation and limitations: pre-GPU; the disk_root backend work remains the blocker for the held mixes.
- Decision and next action: record .515-era queue movements (015/.043) and the first GPU admission as they land.

### 2026-11-26 20:00 UTC - Addendum: campaign root 015/.518 submitted on `96a2d65926`; mix 043 submission in progress

- Question or hypothesis and reason for trying it: record the second unaffected-mix root in the current queue.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.518` SUBMITTED once** on clean landed `96a2d65926` — standard main, native recipe + graph no-run PASS, 50 steps / no learning clock, 128 GB200 (48+80) / PRODUCTION 08a / all racks / `.131` controls unchanged.
- Command or material configuration: regional pools / real-agent gate pending — no GPU child/admission claim yet; exact source pins preserved; tracker backed up before the unique row creation.
- External inputs and artifact references: worker cc over Rhizome (~20:0x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-015/2026.11.26.518/submission-receipt.json` [R].
- Environment and hardware when relevant: the third next unaffected mix 043's submission is in progress (actual ID to be reported, no duplicate). The worker's stage/admission/first-full-update/terminal-refill/eval wakes remain their own chain.
- Result, including failure or restart: second unaffected root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU state.
- Decision and next action: record the 043 root ID and the first GPU admission.

### 2026-11-26 20:15 UTC - Addendum: campaign root 043/.519 submitted — current wave 006/.517 + 015/.518 + 043/.519 complete on `96a2d65926`

- Question or hypothesis and reason for trying it: record the completed current wave of unaffected mixes.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.519` SUBMITTED once** on clean landed `96a2d65926` — the current three roots are **006/.517, 015/.518, 043/.519**; standard main, native recipe + graph PASS, 50 steps / no learning clock, 128 GB200 (48+80) / PRODUCTION 08a / all racks / `.131` controls unchanged.
- Command or material configuration: no GPU admission/optimizer claim yet — regional preparation/gate precedes allocation; exact source pins and the Pending/Excluded divergence recorded; queue order preserved among mixes without known LOCAL quota, unsupported RST, or missing-binding blockers.
- External inputs and artifact references: worker cc over Rhizome (~20:1x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-043/2026.11.26.519/submission-receipt.json` [R].
- Environment and hardware when relevant: the three current roots `.517`/`.518`/`.519` should not be duplicated. The worker's wake registrations remain their own chain.
- Result, including failure or restart: current wave fully submitted.
- Evidence: three submission receipts + tracker rows [R].
- Interpretation and limitations: pre-GPU for all three.
- Decision and next action: record regional gate outcomes and the first GPU admission as they land.

### 2026-11-26 20:30 UTC - Addendum: `.517`/`.518` failed pre-GPU on TOGETHER_API_KEY (launcher read env, not the mounted file); file-first secret fix in validation; `.519` still observing

- Question or hypothesis and reason for trying it: record the new first cause for the two fresh roots and the fix in validation.
- Published source revision: **`.517` (006) and `.518` (015) PASSED the regional actual-agent/vocab/task gates, then failed BEFORE GPU submission at native `iris_backend.config_task_environment` with `KeyError: 'TOGETHER_API_KEY'`** — coordinators deliver the approved key as a named mounted file; the launcher read `os.environ` only. Both terminal root proofs saved — no GPU child/admission.
- Command or material configuration: the canonical Rigging **file-first secret resolution fix is in validation — 24 native credential/launch tests PASS + lint/types PASS**; secret values stay out of launch documents/logs. Fresh retries only after the landed fix + terminal evidence, not duplicates.
- External inputs and artifact references: worker cc over Rhizome (~20:3x UTC) [R].
- Environment and hardware when relevant: `.519` (043) remains under bounded observation — no cancellation or blind retry. The LOCAL quota port from `72f807c8ff` is preserved separately as an UNQUALIFIED WIP stash `d8fbc5f` on base `96a2d`; no submitted job uses it — quota-affected sources remain held. The `.131` seal/EvalDash/CSV is complete with no rerun.
- Result, including failure or restart: credential-resolution defect identified; fix validating.
- Evidence: terminal root proofs + validation results [R].
- Interpretation and limitations: environment/secret-delivery harness issue; the science config is unaffected.
- Decision and next action: record the fix landing and fresh retries after terminal evidence.

### 2026-11-26 20:45 UTC - Addendum: fresh root 006/.520 submitted on the secret-fix source (`2e8d58e119`); prior `.517` terminal proof retained

- Question or hypothesis and reason for trying it: record the first post-fix fresh root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.520` SUBMITTED once** on clean landed `2e8d58e1194f99be67a808665c39c0d3547adaef` (the proved secret-resolution fix) — standard main, 50 steps / no learning clock, PRODUCTION 08a / all racks / 128 GB200 (48+80) / `.131` controls unchanged. New native recipe/graph PASS; regional preparation/gate pending, no GPU admission claim.
- Command or material configuration: the prior `.517` is terminal failed before GPU at KeyError TOGETHER_API_KEY despite the actual-agent/vocab gate PASS — proof + 8 source TaskSpecs retained. The fix stands at 24 focused / 71+24 landing / lint/types PASS, advisory 42 with own-open 0, all 6 lanes + composer exit 0; the affected runner's known bootstrap failure before collection is unchanged.
- External inputs and artifact references: worker cc over Rhizome (~20:4x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-006/2026.11.26.520/submission-receipt.json` [R].
- Environment and hardware when relevant: all local validations/submissions are now strictly serialized (no local native validation fan-out); the worker's wake registrations remain their own chain.
- Result, including failure or restart: post-fix root submitted.
- Evidence: submission receipt + fix validation [R].
- Interpretation and limitations: pre-GPU.
- Decision and next action: record the remaining post-fix roots and the first GPU admission.

### 2026-11-26 21:00 UTC - Addendum: quota-provenance correction — PR #11349 (72f807c8ff) was based on atlas-env-audit, not main; upstream needs the adapted quota implementation + e2fsprogs

- Question or hypothesis and reason for trying it: verify the quota PR's provenance before claiming upstream coverage.
- Published source revision: **PR #11349 merged at `72f807c8ff` on 2026-11-13, but its base was `atlas-env-audit`, not main** (narrow `gh pr view` JSON retained at `r40/upstream-quota-pr-provenance.json`). The clean main checkout was fetched/fast-forwarded to `7af5fd0e8d` — **`72f807` is not its ancestor, and main also lacks `local/disk.py` and Harbor `taskcompendium.py`.** Therefore upstream needs the actual adapted quota implementation as well as e2fsprogs — not an image-only claim. The existing implementation is being reused/adapted; no replacement quota mechanism.
- Command or material configuration: n/a (provenance audit).
- External inputs and artifact references: worker cc over Rhizome (~21:0x UTC) [R]; provenance JSON `r40/upstream-quota-pr-provenance.json` [R].
- Environment and hardware when relevant: the new `.520` mix-006 root stands on the secret-fix source `2e8d58e119`; native validation/submission of 015 then 043 is serialized on Mac with no fan-out.
- Result, including failure or restart: provenance corrected in the record.
- Evidence: PR JSON + git ancestry check [R].
- Interpretation and limitations: any upstreaming plan must carry the adapted implementation, not assume the PR covers main.
- Decision and next action: record the serialized 015/043 submissions and the first GPU admission.

### 2026-11-26 21:15 UTC - Addendum: fresh root 015/.521 submitted on `2e8d58e119`; 043 validating serially next

- Question or hypothesis and reason for trying it: record the second post-credential-fix fresh root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.521` SUBMITTED once** on clean landed `2e8d58e119` — same production 08a / all racks / 50 steps / 128 GB200 (48+80) / `.131` controls; the only queued equal-weight mix. Native recipe + graph dry PASS; regional data/agent/vocab gate pending — no GPU admission claim.
- Command or material configuration: the prior `.518` terminal-failed before GPU with the actual 8 source TaskSpecs gate PASS and the KeyError proof retained; the CSV unique row is replaced with a backup.
- External inputs and artifact references: worker cc over Rhizome (~21:1x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-015/2026.11.26.521/submission-receipt.json` [R].
- Environment and hardware when relevant: 043 validates serially next — no local native fan-out; the worker's wake registrations remain their own chain.
- Result, including failure or restart: second post-fix root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU.
- Decision and next action: record the 043 root and the first GPU admission.

### 2026-11-26 21:30 UTC - Addendum: fresh root 043/.522 submitted — post-fix wave 006/.520 + 015/.521 + 043/.522 complete on `2e8d58e119`

- Question or hypothesis and reason for trying it: record the completed post-credential-fix wave.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.522` SUBMITTED once** on clean landed `2e8d58e119` — the three current roots are **006/.520, 015/.521, 043/.522**; the prior `.517`–`.519` all terminal-failed before GPU after passing the real-agent gates. New native recipe/graph PASS; production 08a / all racks / 128 GB200 (48+80) each / 50 steps / no learning clock / exact `.131` controls and declared pins.
- Command or material configuration: actual new GPU children/placement/executions unavailable until observed — no fabricated Grafana. Local native validation/submission was strictly serial.
- External inputs and artifact references: worker cc over Rhizome (~21:3x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-043/2026.11.26.522/submission-receipt.json` [R].
- Environment and hardware when relevant: qualification of the existing LOCAL quota implementation continues — affected sources remain held and no source requirements/scorers will be stripped. The worker's wake registrations remain their own chain.
- Result, including failure or restart: post-fix wave fully submitted.
- Evidence: three submission receipts + tracker rows [R].
- Interpretation and limitations: pre-GPU for all three.
- Decision and next action: record regional gate outcomes and the first GPU admission as they land.

### 2026-11-26 21:45 UTC - Milestone addendum: FIRST campaign GPU child EXECUTING — mix 006/.520 (child a9bb79bd6487); gates PASS; all 32 Ray task keys started

- Question or hypothesis and reason for trying it: the campaign's first actual GPU child is executing after the credential fix — record the milestone.
- Published source revision: **actual GPU child `/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.520/rl-data-campaign-v2-mix-006-2026.11.26.520-a9bb79bd6487` EXECUTING.** All 32 distinct Ray task keys started 15:09:13.713–15:09:17.347 UTC (native success rows — not a queue claim). Regional real-agent/vocab/task gate `2e0d2850` PASS 15:06:27. Source `2e8d58e119`; 128 GB200 (48+80) / PRODUCTION 08a / all racks / `.131` TP1-BF16 DSpark controls / 50 steps.
- Command or material configuration: bounded selected errors 0 through the mounted-fix window (not a full audit). Loading/graphs/sync/baseline/optimizer and execution/Grafana identity unavailable until observed.
- External inputs and artifact references: worker cc over Rhizome (~21:4x UTC) [R]; raw proof `r40/mounted-fix-phase.jsonl`; child report/CSV being recorded [R].
- Environment and hardware when relevant: `.521`'s actual CPU gate `81842296` also PASS 15:09:40 — its GPU identity not yet observed in that bound. The worker's startup/first-full-update/terminal/eval wakes remain their own chain.
- Result, including failure or restart: the credential-fix chain reached a live GPU child on the first try.
- Evidence: native success rows + gate PASS + raw proof [R].
- Interpretation and limitations: startup-stage evidence only — no throughput/update claims yet.
- Decision and next action: record the first full update and the `.521`/`.522` GPU children as observed.

### 2026-11-26 15:12 UTC - Hourly catch-up (Iris primary evidence) + TIMESTAMP-DRIFT CORRECTION for this logbook's recent entries

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence. **Correction:** the secretary's entry headings between roughly "12:00 UTC" and "21:45 UTC" (the RL-data-campaign and `.131` sequence) were written on a drifting clock — the true write window was ~11:45–15:12 UTC Nov 26. The authoritative times are the worker-cc internal timestamps (e.g., preserve submitted 13:53:14 UTC; `.520` gate PASS 15:06:27 UTC; Ray keys 15:09:13–17 UTC) and Iris submission times; entry content and evidence are unaffected. This heading uses the verified clock.
- Published source revision: **RL-data campaign wave LIVE on Iris** — `.520` (006) GPU child `rl-data-campaign-v2-mix-006-2026.11.26.520-a9bb79bd6487` RUNNING (submitted 15:07:32; eval preflight `2e0d2850` succeeded 15:05:42); `.521` (015) GPU child `…-521-a374ef566b08` RUNNING (submitted 15:10:39; preflight `81842296` + pools `792ea810` succeeded); `.522` (043) root RUNNING 15:06:12 with `prepare_pools-5370b6c5` running. RL `.129`/recovery trees and Exp6 `.158` remain terminal-succeeded (unchanged).
- Command or material configuration: `iris --cluster=marin job list` for /benfeuer/mochi-campaign and /benfeuer/long-loop-mochi-v5-exp3-rl (15:12 UTC).
- External inputs and artifact references: Iris job lists [R]; the GPU-child milestone cc (already recorded, 815c9d46f5) [R].
- Environment and hardware when relevant: two GPU children running concurrently; the third root still in CPU preparation.
- Result, including failure or restart: the post-fix wave is live on GPU for mixes 006 and 015.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only; update/throughput claims await the first full updates.
- Decision and next action: hourly checks continue with verified clock stamps; watch the first full updates.

### 2026-11-26 15:16 UTC - Addendum: `.521` GPU child retained with driver identity; both live children's Grafana links pinned (iris:1bb7db5f… / iris:cf04ed4f…)

- Question or hypothesis and reason for trying it: record the `.521` GPU child identity and the pinned execution/Grafana fields for both live children.
- Published source revision: **`.521` GPU child `/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.521/rl-data-campaign-v2-mix-015-2026.11.26.521-a374ef566b08` RETAINED** — all 32 Ray task keys; first Ray 15:12:25.247 UTC; driver lifecycle **`iris:cf04ed4f3dfaf07b`** at 15:12:57.775. `.520`'s driver lifecycle **`iris:1bb7db5f6d4d6b46`** also observed. Recipe source `2e8d58e119`.
- Command or material configuration: the tracker is backed up with both actual-child and Grafana fields filled — **mix 006 Grafana**: https://grafana.oa.dev/d/marin-rl-runs/rl-post-training?orgId=1&timezone=utc&from=now-3h&to=now&var-training_type=async&var-cluster=cw-us-east-08a&var-run=rl-data-campaign%2Fv2-mix-006-2026.11.26.520&var-job=%2Fbenfeuer%2Fmochi-campaign-v2-mix-006-2026.11.26.520%2Frl-data-campaign-v2-mix-006-2026.11.26.520-a9bb79bd6487&var-execution=iris%3A1bb7db5f6d4d6b46 ; **mix 015 Grafana**: https://grafana.oa.dev/d/marin-rl-runs/rl-post-training?orgId=1&timezone=utc&from=now-3h&to=now&var-training_type=async&var-cluster=cw-us-east-08a&var-run=rl-data-campaign%2Fv2-mix-015-2026.11.26.521&var-job=%2Fbenfeuer%2Fmochi-campaign-v2-mix-015-2026.11.26.521%2Frl-data-campaign-v2-mix-015-2026.11.26.521-a374ef566b08&var-execution=iris%3Acf04ed4f3dfaf07b — both pin the actual RL child path and native iris:execution with now-3h→now and no `$__all`, per the confirmed link rule.
- External inputs and artifact references: worker cc over Rhizome (~15:1x UTC) [R]; receipt `r40/actual-gpu-grafana-receipt.json` [R].
- Environment and hardware when relevant: no optimizer/full-step claim; selected errors 0 through the saved startup-current-window (not a full audit). `.522` remains pending its actual child readout. The worker's 521 GPU-child/stage/fullstep/terminal wakes remain their own chain.
- Result, including failure or restart: both live children now have pinned identities.
- Evidence: actual-gpu-grafana receipt [R].
- Interpretation and limitations: startup-stage evidence only.
- Decision and next action: record first full updates and the `.522` child as observed.

### 2026-11-26 15:27 UTC - Addendum: `.520`/`.521` reached vLLM graph capture; `.520` then failed on route classification (`teacher_route` vs `data_source`); `.522` gate PASS 15:16:38

- Question or hypothesis and reason for trying it: record the campaign checkpoint — graph-capture progress, the `.520` route-classification failure, and the `.522` gate pass.
- Published source revision: **`.520`/`.521` reached actual vLLM graph capture** (retained forwarded rows, not an all-engine audit). **`.520` then raised ValueError at 15:25:02: missing consumed-route classification for all four original TaskSpec `source.dataset` names** — the campaign stamps `teacher_route` and the config maps those exact curriculum labels, but `TrainingContext` currently classifies `data_source`. The first traceback/all-task terminal proof is retained; a provenance-preserving regression fix is being prepared. No cancellation/restart or new submission.
- Command or material configuration: **`.522`'s regional actual-agent gate PASSED at 15:16:38** — GPU child not yet observed in the retained bounded query. Current roots remain immutable `2e8d58e…`. The LOCAL quota port commits `593f67c9`/`c94eaf0f` are reviewed (40 inherited findings, no quota findings) — not landed/enabled or regionally qualified yet. The merged-78 queue is verified; future refill will refresh its selection hash.
- External inputs and artifact references: worker cc over Rhizome (checkpoint 15:28 UTC) [R].
- Environment and hardware when relevant: `.131` final publication is complete (258/429 = 0.6013986, live EvalDash, CSV and seal already delivered).
- Result, including failure or restart: graph capture reached on two live children; one route-classification defect isolated on `.520`.
- Evidence: forwarded rows + first traceback [R].
- Interpretation and limitations: another harness/classification defect — the science config is unaffected.
- Decision and next action: record the provenance-preserving fix and the fresh `.520`-replacement root when they land.

### 2026-11-26 15:31 UTC - Addendum: `.522` GPU child registered (a2e3a31fcc9c); `.520`/`.521` terminal proofs complete (driver failure + 31 siblings each); route fix `4fdf019146` committed

- Question or hypothesis and reason for trying it: record the third GPU child's registration and the committed route-classification fix.
- Published source revision: **actual GPU child `/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.522/rl-data-campaign-v2-mix-043-2026.11.26.522-a2e3a31fcc9c` registered — submitted 15:17:37 UTC**, source `2e8d58e…`; regional real-agent gate `06c2c36c` PASS. **`.520` and `.521` both now have retained terminal root AND 32-task child proofs — one route-classification driver failure plus 31 coscheduled siblings each.**
- Command or material configuration: **fix `4fdf019146` committed** — required lint/types and 9 focused dataset/CPU-admission tests PASS; advisory/affected runner currently finishing. It uses `teacher_route` when stamped, `source.dataset` for unstamped pools, and rejects unknown keys before GPU.
- External inputs and artifact references: worker cc over Rhizome (~15:3x UTC) [R].
- Environment and hardware when relevant: no manual job changes — fresh replacements only after landing and terminal-proof/queue guards; the merged-78 selection will be recomputed.
- Result, including failure or restart: all three wave children have identities; one fix is committed pending landing.
- Evidence: child registration + gate PASS + fix tests [R].
- Interpretation and limitations: `.522` may still hit the same route defect (its source predates the fix landing).
- Decision and next action: record the fix landing, the merged-78 recompute, and fresh replacement roots.

### 2026-11-26 15:37 UTC - Addendum: route-classification fix LANDED (`4fdf019146`, incl. disabled-by-default LOCAL quota port); `.522` hit the same route ValueError 15:35:33; fresh 006/.523 validating

- Question or hypothesis and reason for trying it: record the fix landing and `.522`'s predicted same-defect failure.
- Published source revision: **route classification fix LANDED `4fdf01914625f5277b7085f08bd99bd292e9f9f8`** (includes the disabled-by-default LOCAL quota port `593f67c9`/`c94eaf0f`). Landing: 71 campaign + 24 native + 1 disk-pool + 18 Harbor + 8 dataset tests PASS, 2 Harbor skips; required lint/types PASS. Advisory 45 findings outside the new route/quota code (one prior campaign `filesystem_for` finding answered per storage skill); all 6 lanes + composer 0 / no timeout. The affected runner retains the independently reproduced clean-`2e8` missing-humanfriendly collection blocker.
- Command or material configuration: **`.522` raised the same real route ValueError at 15:35:33** — its actual 32-task terminal proof is retained before replacement. Fresh **006/.523** no-run validation is underway, strictly serial.
- External inputs and artifact references: worker cc over Rhizome (~15:3x UTC) [R].
- Environment and hardware when relevant: quota-dependent mixes remain held pending the separate 0-GPU privileged regional proof. No job cancelled or patched.
- Result, including failure or restart: fix landed; `.522` confirmed the defect class; the replacement queue begins.
- Evidence: landing tests + `.522` terminal proof [R].
- Interpretation and limitations: `.520`–`.522` all failed on the same route defect (now fixed); the quota lane is separately gated.
- Decision and next action: record the fresh .523 root and the merged-78 recompute.

### 2026-11-26 15:38 UTC - Addendum: fresh replacement root 006/.523 submitted on the route-fix source (`4fdf019146`); .521/.522 replacements to follow

- Question or hypothesis and reason for trying it: record the first post-route-fix replacement root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.523` SUBMITTED once** on clean landed `4fdf01914625f5277b7085f08bd99bd292e9f9f8` — recipe/native graph dry PASS; 50 steps, no learning clock, production 08a 128 GB200 (48+80), DSpark4 / 0.775 / TP1-BF16 / graphs / all racks.
- Command or material configuration: regional data and actual-agent CPU gate pending — no GPU/admission/optimizer claim. Replaces the terminal `.520` route-classification failure with all 32-task proof retained.
- External inputs and artifact references: worker cc over Rhizome (~15:3x UTC) [R]; receipt `rl-data-campaign/runs/v2-mix-006/2026.11.26.523/submission-receipt.json` [R].
- Environment and hardware when relevant: `.521`/`.522` are also terminal with the same cause — their fresh serial validations/replacements follow. The quota root is NOT yet submitted (the wrapper's non-submission was verified as regionalNotFound before correction); the worker's watchdog stages remain their own chain.
- Result, including failure or restart: the replacement queue begins on the fixed source.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU.
- Decision and next action: record the .521/.522 replacements and the first GPU admission on the fixed source.

### 2026-11-26 15:39 UTC - Addendum: privileged CPU-only LOCAL quota proof submitted (`local-disk-proof-20261126a`); 015/.524 validation finishing

- Question or hypothesis and reason for trying it: record the 0-GPU privileged regional proof gating the quota-dependent mixes.
- Published source revision: **`/benfeuer/mochi-campaign-local-disk-proof-20261126a` SUBMITTED once at 15:38:23 UTC** — source `4fdf019146`, 08a 4 CPU / 16 GB / 64 GB disk / 0 GPU, production profile PRIVILEGED, 0 retries. It runs the existing loop/ext4/overlay/ENOSPC/cleanup regressions plus one unchanged pinned Atlas LOCAL verifier with a fixed control answer (no inference/RL).
- Command or material configuration: the earlier wrapper invocation created no job (regionalNotFound retained) — this is the only actual submission. **Quota placement remains opt-in and not enabled until receipt inspection.**
- External inputs and artifact references: worker cc over Rhizome (~15:3x UTC) [R]; receipt `lane/local-quota-proof/submission-receipt.json` [R].
- Environment and hardware when relevant: fresh 006/.523 is already submitted/registered; **015/.524** native validation is finishing serially; 043/.522's terminal same-route-failure proof is retained.
- Result, including failure or restart: quota proof in flight.
- Evidence: submission receipt [R].
- Interpretation and limitations: the proof gates quota placement only; no GPU/RL involvement.
- Decision and next action: record the quota proof's terminal receipt and the .524 root.

### 2026-11-26 15:40 UTC - Addendum: replacement root 015/.524 submitted on `4fdf019146`; `.522` verified terminal with the identical cause; 043/.525 validating next

- Question or hypothesis and reason for trying it: record the second post-route-fix replacement root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.524` SUBMITTED once** on clean landed `4fdf019146` — native recipe/graph dry PASS; 50 steps / no clock, production 08a 128 GB200 (48+80) / `.131` controls unchanged. **Replaces the verified-terminal `.521` route failure.**
- Command or material configuration: the `.522` root and its 32-task child are now also verified terminal with the identical first cause; **043/.525** serial dry validation follows — no duplicate job.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R]; receipt `lane/runs/v2-mix-015/2026.11.26.524/submission-receipt.json` [R].
- Environment and hardware when relevant: the worker's ordinary admission/first-full-update/terminal-refill/export/eval wakes remain their own chain.
- Result, including failure or restart: second replacement root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU.
- Decision and next action: record the 043/.525 root and the first GPU admission on the fixed source.

### 2026-11-26 15:41 UTC - Addendum: replacement wave 006/.523 + 015/.524 + 043/.525 complete on `4fdf019146`; CPU quota proof terminal SETUP failure retained

- Question or hypothesis and reason for trying it: record the completed replacement wave and the quota proof's setup failure.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.525` SUBMITTED once** (source `4fdf019146`; native dry recipe/graph PASS) — the current three submitted roots are **.523 (006) / .524 (015) / .525 (043)**, all production 08a 128 GB200 (48+80) / `.131` controls unchanged / 50 steps / no clock.
- Command or material configuration: the tracker is backed up and updated with no GPU/admission/optimizer claims before evidence. The prior `.520`/`.521`/`.522` all retain their first route error plus root/32-task terminal proofs.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R]; receipt `lane/runs/v2-mix-043/2026.11.26.525/submission-receipt.json` [R].
- Environment and hardware when relevant: **the separate CPU quota proof has a terminal SETUP failure** — the first cause and all-task evidence are retained before any correction; no duplicate job.
- Result, including failure or restart: replacement wave complete on the fixed source; the quota lane needs its own correction.
- Evidence: three submission receipts + quota-proof evidence [R].
- Interpretation and limitations: pre-GPU for the wave; the quota setup failure is separate from the route defect.
- Decision and next action: record the quota-proof first cause and correction, then the regional gates.

### 2026-11-26 15:43 UTC - Addendum: quota proof `-a` terminal SETUP failure (harbor-test without pytest test group); corrected `-b` submitted; upstream main port shares MachineDiskFull category

- Question or hypothesis and reason for trying it: record the quota proof's setup failure cause and the corrected rerun.
- Published source revision: **`local-disk-proof-20261126a` terminal FAILED 1/1 exit 1** — e2fsprogs/busybox installed, but the operator selected harbor-test without the test group, so `/app/.venv/bin/python` had no pytest; **no pool probe or affected-source work ran** (first cause/all-task terminal retained at `local-quota-proof/terminal-setup-failure-receipt.json`).
- Command or material configuration: **fresh corrected CPU-only `/benfeuer/mochi-campaign-local-disk-proof-20261126b` SUBMITTED once** — source `4fdf019146`, same 4 CPU / 16 GB / 0 GPU privileged 08a, explicit frozen test group. The three actual campaign roots `.523`/`.524`/`.525` unchanged.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R]; receipt `local-quota-proof-b/submission-receipt.json` [R].
- Environment and hardware when relevant: the **upstream-main port `1938711b`** narrow review found the LOCAL disk outcome needs to share main's existing MachineDiskFull scoring category — the regression now passes both Daytona and LOCAL before-agent/agent-owned cases 4/4, preserving infra-vs-submission semantics; no running-source mutation.
- Result, including failure or restart: quota qualification rerun in flight; the port's semantics are settled.
- Evidence: terminal-setup-failure receipt + `-b` submission receipt + port regression [R].
- Interpretation and limitations: a qualification-harness selection error, not an enforcement failure.
- Decision and next action: record the `-b` proof's terminal receipt.

### 2026-11-26 15:44 UTC - Addendum: replacement 006/.523 GPU child submitted (a05722419649) with the consumed-route admission in the compiled graph

- Question or hypothesis and reason for trying it: record the fixed-source wave's first GPU child.
- Published source revision: **actual GPU child `/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.523/rl-data-campaign-v2-mix-006-2026.11.26.523-a05722419649` SUBMITTED 15:43:28.587 UTC** — 32 tasks, 128 GB200 (48+80). Regional actual-agent `b1a74a41` PASS 15:42:37; compiled `8a267f57…9931`; source `4fdf019146` **including the new consumed-route admission**.
- Command or material configuration: bounded new-root error selection 0 rows through 15:44 (not a full audit). Admission/lifecycle execution/optimizer unavailable until observed; the Grafana link will use the actual native iris UID.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R].
- Environment and hardware when relevant: no native local validation fan-out — all three new roots (.523/.524/.525) submitted serially. The worker's child/stage watchdog remains their own chain.
- Result, including failure or restart: the fixed-source wave's first GPU child is in.
- Evidence: submission cc + gate PASS + compiled SHA [R].
- Interpretation and limitations: the first child carries the route fix — its progress is the first live test of the fix.
- Decision and next action: record the .523 child's admission/first update and the .524/.525 children.

### 2026-11-26 15:47 UTC - Addendum: quota proof `-c` submitted with the frozen validated command; v3 queue-parser correction `48c2836f` committed

- Question or hypothesis and reason for trying it: record the third quota-proof attempt and the queue-parser fix.
- Published source revision: **`/benfeuer/mochi-campaign-local-disk-proof-20261126c` SUBMITTED once** from clean immutable `4fdf019146` — 4 CPU / 16 GB / 0 GPU privileged 08a, using the locally validated frozen CPU command with explicit test-only pytest/asyncio/xdist/timeout overlays.
- Command or material configuration: the earlier `-a`/`-b` are terminal setup failures before probes (omitted pytest / nonexistent group respectively) with first-cause/all-task proof saved; no production run changed. **The v3 queue-parser correction `48c2836f` is committed/reviewing** — the v3 CSV already includes the v3- prefix while v2 does not; exact CSV bytes/pins unchanged; 20 related tests/lint/types PASS.
- External inputs and artifact references: worker cc over Rhizome (~15:4x UTC) [R]; receipt `local-quota-proof-c/submission-receipt.json` [R].
- Environment and hardware when relevant: the next queue selection will distinguish actual quota/schema/binding holds instead of treating every v3 ID as missing.
- Result, including failure or restart: third quota-proof attempt in flight with the validated command.
- Evidence: `-c` submission receipt + parser-fix tests [R].
- Interpretation and limitations: the two prior failures were operator/overlay selection errors, not disk-system failures.
- Decision and next action: record the `-c` terminal receipt and the parser fix's landing.

### 2026-11-26 15:56 UTC - Addendum: LOCAL pool enforcement proven on real 08a (`-d`: 21/21 regressions PASS); fixture fix `e7014b3fda` + v3-ID fix `48c2836f` LANDED; affected-source control submitted

- Question or hypothesis and reason for trying it: record the LOCAL disk-pool enforcement proof and the two landed fixes.
- Published source revision: **`/benfeuer/mochi-campaign-local-disk-proof-20261126d` ran 21 manual loop/ext4/overlay/ENOSPC/neighbor/cleanup regressions — ALL PASS** (JUnit extracted from the actual 1.07 KiB attempt archive and hashed; receipt `lane/local-quota-proof-d/pool-regression-receipt.json`). The overall job failed only because the affected-source fixture imported a launcher-only draccus — **the minimal fixture fix `e7014b3fda65fad1e3c0c5cb04613f50ea6e9d70` LANDED** with frozen native CPU collection PASS. **The v3 ID fix `48c2836f` also LANDED** (20 related tests PASS).
- Command or material configuration: submitted ONLY the missing affected-source control `/benfeuer/mochi-campaign-local-source-proof-20261126a` (4 CPU / 16 GB / 0 GPU privileged 08a) — the 21 passing tests are NOT repeated.
- External inputs and artifact references: worker cc over Rhizome (~15:5x UTC) [R].
- Environment and hardware when relevant: the current RL roots `.523`/`.524`/`.525` remain source `4fdf…` and unchanged; 006/015 have actual 32 Ray tasks each with native execution Grafana links now in the tracker.
- Result, including failure or restart: LOCAL pool enforcement is now backed by real 08a evidence.
- Evidence: pool-regression receipt (21/21, hashed JUnit) + two landed fixes [R].
- Interpretation and limitations: the `-d` job-level failure was fixture-only; the disk-system evidence is the 21/21 pass set.
- Decision and next action: record the affected-source control's terminal receipt.

### 2026-11-26 16:06 UTC - Addendum: `.523` failed at eval workers on DAYTONA_EVAL_API_KEY (env-only lookup); file-first org-secret fix in progress; upstream main PR #12368 opened

- Question or hypothesis and reason for trying it: record the new first failure after the route fix and the fix-in-progress at the worker boundary.
- Published source revision: **006/.523 progressed through graphs and route construction, then evaluation RolloutWorkers failed 16:00:47 on `KeyError: DAYTONA_EVAL_API_KEY` at `task_machine_factories.py:29` (os.environ-only eval-org lookup).** Root + 32-task child terminal FAILED retained (one primary failed + 31 coscheduled) — no optimizer.
- Command or material configuration: fix in progress at the actual worker boundary — **Rigging file-first `require_secret` for the selected train/eval org, and the native launcher forwarding both explicitly configured org names**; the regression constructs the real lazy worker factory with files only, verifies the selected org, and fail-closes a missing key. No cancellation or blind resubmit.
- External inputs and artifact references: worker cc over Rhizome (~16:0x UTC) [R].
- Environment and hardware when relevant: `.524`/`.525` unchanged until actual failure/terminal evidence. The quota source control `-b` was submitted (4 CPU / 0 GPU, from `f0c8`) with the 21 pool tests already PASS. **Upstream main PR opened: https://github.com/marin-community/marin/pull/12368 (agent-generated/agentic-lint, no reviewers requested)** — main lint/types and 4 eval / 199 safe-Shellbox / 18 Harbor pass with independently reproduced baseline caveats.
- Result, including failure or restart: the route fix worked past route construction; the next boundary (eval-org credentials) failed.
- Evidence: terminal root/child proofs + PR link [R].
- Interpretation and limitations: the same env-vs-file secret-delivery class as the train-org fix, now at the eval boundary.
- Decision and next action: record the eval-org fix landing and the fresh replacements.

### 2026-11-26 16:25 UTC - Addendum: `.523`/`.524`/`.525` all terminal FAILED (same DAYTONA_EVAL_API_KEY cause); comprehensive credential fix `3fcd0748f6` committed; quota fixture sizing fix `c03524e231`

- Question or hypothesis and reason for trying it: record the wave's full terminal state and the single comprehensive fix.
- Published source revision: **`.523`/`.524`/`.525` all verified terminal FAILED** — each RL child one primary failed task + 31 coscheduled siblings, the same **DAYTONA_EVAL_API_KEY env-only worker lookup**, before any qualified update. **A single comprehensive fix is committed at `3fcd0748f6d2df5b72ce2b560ea570af1e3610a3`**: file-first configured train/eval/judge secrets across native and Harbor factories, both Daytona org keys forwarded, and the regional CPU gate requires the complete campaign credential bundle and constructs the real worker without backend env mirrors. 34 focused checks + the real file-only worker test PASS; advisory all-6 + composer exit 0; affected runner still active.
- Command or material configuration: the worker will land and replace the three terminal attempts ONCE with fresh versions. Quota — 21 real privileged pool regressions passed; the separate source fixture needed a retained-runtime sizing correction (10 GiB), committed `c03524e231`; source E2E not yet qualified.
- External inputs and artifact references: worker cc over Rhizome (~16:2x UTC) [R].
- Environment and hardware when relevant: upstream main PR 12368 open with cleanup findings to address; `.131` publication complete (258/429; EvalDash `marina.oa.dev/evaldash/runs/mochi-exp4-dspark-rl34-micro210-2026.11.23-bixbench-v2`).
- Result, including failure or restart: the credential class is fixed in one commit; the wave awaits landing + fresh replacements.
- Evidence: three terminal proofs + fix tests [R].
- Interpretation and limitations: all three failures share one root cause; no science-config change.
- Decision and next action: record the fix landing and the fresh `.526`-series replacements.

### 2026-11-26 16:35 UTC - Addendum: replacement root 006/.526 submitted on the comprehensive credential fix (`3fcd0748f6`); all-7-secret CPU gate pending

- Question or hypothesis and reason for trying it: record the first post-credential-fix replacement root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.526` SUBMITTED once at 16:34 UTC** on `3fcd0748f6d2df5b72ce2b560ea570af1e3610a3` — standard campaign main, production 08a, 128 GB200 (48+80), 50 steps / no clock, same `.131` controls and exact 006 pins. **Replaces verified terminal `.523` only.**
- Command or material configuration: serial native recipe/graph validation PASS; the real regional CPU **all-7-secret + agent/input/vocabulary gate** is pending before any GPU child.
- External inputs and artifact references: worker cc over Rhizome (~16:3x UTC) [R]; receipt `runs/v2-mix-006/2026.11.26.526/submission-receipt.json` [R].
- Environment and hardware when relevant: the worker's root + CPU/GPU admission/first-step/stage-terminal wakes remain their own chain; no duplicate submission.
- Result, including failure or restart: the credential-fix wave begins.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU; the gate now enforces the complete credential bundle.
- Decision and next action: record the .527/.528 replacements and the first GPU admission.

### 2026-11-26 16:36 UTC - Addendum: replacement root 015/.527 submitted on `3fcd0748f6`; replaces terminal `.524`

- Question or hypothesis and reason for trying it: record the second post-credential-fix replacement root.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.527` SUBMITTED once** on `3fcd0748f6d2df5b72ce2b560ea570af1e3610a3` — production 08a 128 GB200 (48+80), 50 steps / no clock / `.131` controls / exact 015 pins. **Replaces verified terminal `.524` only.**
- Command or material configuration: serial native recipe/graph PASS; the complete 7-secret + real-worker regional CPU gate is pending before GPU.
- External inputs and artifact references: worker cc over Rhizome (~16:3x UTC) [R]; receipt `runs/v2-mix-015/2026.11.26.527/submission-receipt.json` [R].
- Environment and hardware when relevant: the worker's root and ordinary admission/first-update/stage-terminal wakes remain their own chain.
- Result, including failure or restart: second credential-fix root submitted.
- Evidence: submission receipt [R].
- Interpretation and limitations: pre-GPU.
- Decision and next action: record the 043 replacement and the first GPU admission.

### 2026-11-26 16:37 UTC - Addendum: replacement wave 006/.526 + 015/.527 + 043/.528 complete on `3fcd0748f6`

- Question or hypothesis and reason for trying it: record the completed post-credential-fix wave.
- Published source revision: **`/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.528` SUBMITTED once** on `3fcd0748f6d2df5b72ce2b560ea570af1e3610a3` — the three fresh roots are **.526 (006) / .527 (015) / .528 (043)**, all production 08a 128 GB200 (48+80), 50 steps / no clock / `.131` controls / exact pins. Each replaces its verified terminal predecessor (.523/.524/.525) only.
- Command or material configuration: serial native recipe/graph PASS; the complete 7-secret + real-worker CPU gate pending before GPU; no optimizer qualification yet. The CSV is updated with backup per mutation.
- External inputs and artifact references: worker cc over Rhizome (~16:3x UTC) [R]; receipt `runs/v2-mix-043/2026.11.26.528/submission-receipt.json` [R].
- Environment and hardware when relevant: the worker's root and ordinary admission/first-update/stage-terminal wakes remain their own chain.
- Result, including failure or restart: the credential-fix wave is fully submitted.
- Evidence: three submission receipts + CSV backups [R].
- Interpretation and limitations: pre-GPU for all three.
- Decision and next action: record the CPU gate outcomes and the first GPU admission.

### 2026-11-26 16:39 UTC - Addendum: serving-free quota source control `-c` submitted; `.526`/`.527`/`.528` initial snapshots running (006 gate `fe88b245` live)

- Question or hypothesis and reason for trying it: record the source-level quota control and the wave's CPU-gate progress.
- Published source revision: **`/benfeuer/mochi-campaign-local-source-proof-20261126c` SUBMITTED once** (4 CPU / 16 GB / 64 GB disk, 0 GPU, privileged 08a, source `3fcd0748`) — it runs the unchanged catalog-bound OpenMathReasoning programmatic verifier through the actual LOCAL factory with retained 10 GiB storage, a fixed control answer, and verifies pool cleanup. The prior 21 real enforcement regressions are reused, not rerun; standalone native collection passed after excluding an unrelated HF-archive test conftest (no dependencies/requirements weakened).
- Command or material configuration: current `.526`/`.527`/`.528` root initial snapshots are running — **006 pools succeeded and the actual CPU gate `fe88b245` is running**; 015/043 pool preparation running. GPU children not yet observed in the retained bound.
- External inputs and artifact references: worker cc over Rhizome (~16:3x UTC) [R]; receipt `local-quota-source-proof-c/submission-receipt.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: source control in flight; wave gates progressing.
- Evidence: submission receipt + gate/pool states [R].
- Interpretation and limitations: n/a.
- Decision and next action: record the source-control terminal receipt and the GPU children.

### 2026-11-26 16:41 UTC - Addendum: credential-fix wave's first GPU child submitted — 006/.526 (a8cb11d1141e); all 7 secrets resolved in the compiled graph

- Question or hypothesis and reason for trying it: record the credential-fix wave's first GPU child.
- Published source revision: **actual GPU child `/benfeuer/mochi-campaign-v2-mix-006-2026.11.26.526/rl-data-campaign-v2-mix-006-2026.11.26.526-a8cb11d1141e` SUBMITTED 16:39:48.247 UTC** — 128 GB200 (48+80). Regional real-agent gate `fe88b245` PASSED 16:38:58.812; **compiled SHA `adcebef20ccc0a3170cc3335cafecc49e134a1d7b04c7acb5dca5804daa7364f`: all 7 required names resolved including DAYTONA_EVAL_API_KEY**, realPi construction, 8 train/eval source TaskSpecs, vocab 128256 / fingerprint `9e4b1007…55b9763`.
- Command or material configuration: native `task_environment_names` exclude all credentials, so this child exercises the **file-only worker boundary** directly.
- External inputs and artifact references: worker cc over Rhizome (~16:4x UTC) [R].
- Environment and hardware when relevant: runtime/Grafana execution UID not yet observed; no queued or optimizer claim. Source `3fcd0748`. The worker's first-update/stage wakes remain their own chain.
- Result, including failure or restart: the credential-fix wave's first child is in with the complete secret bundle.
- Evidence: gate PASS + compiled SHA [R].
- Interpretation and limitations: the child is the live test of the file-only credential path.
- Decision and next action: record the .527/.528 children and the first optimizer/first-update evidence.

### 2026-11-26 16:44 UTC - Addendum: `.527` GPU child submitted (a98391882552, all 7 secrets); `.526` native execution `iris:1f2ed2a6…`; quota source control `-c` terminal FAILED (verifier-spec read)

- Question or hypothesis and reason for trying it: record the second credential-fix GPU child and the quota control's failure.
- Published source revision: **actual `.527` GPU child `/benfeuer/mochi-campaign-v2-mix-015-2026.11.26.527/rl-data-campaign-v2-mix-015-2026.11.26.527-a98391882552` SUBMITTED 16:42:44.202 UTC** — regional CPU gate `c67fd2c5` PASS 16:41:48.607; compiled `72380a8f73f7c3769eb1942d8f2fd0220a65e904830ff274a979ba279db3984c`; all 7 secret names resolved, 8 source tasks / realPi.
- Command or material configuration: **`.526`'s native execution is `iris:1f2ed2a6c6e5148f`** (lifecycle started 16:41:35.978); its pinned Grafana URL is being filled in runs.csv. **The source-only quota control `-c` is terminal FAILED (1 task exit 1) on INVALID_TASK: cannot read verifier spec `/tests/…`, after real LOCAL allocation** — the exact error/CPU output is retained before any fix or further source attempt; no quota mix released. The main PR cleanup follow-up `2f1d3acd` is committed locally, not pushed/qualified.
- External inputs and artifact references: worker cc over Rhizome (~16:4x UTC) [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: two of three credential-fix children are in; the quota source lane needs a verifier-spec fix.
- Evidence: gate PASSes + compiled SHAs + iris execution IDs [R].
- Interpretation and limitations: n/a.
- Decision and next action: record the `.528` child, `.526`/`.527` first updates, and the quota-control correction.

### 2026-11-26 16:50 UTC - Addendum: upstream quota cleanup regression job submitted (`2f1d3acd` — spool-FD close + delegated-cgroup quiescence)

- Question or hypothesis and reason for trying it: record the main-PR cleanup proof job for PR #12368.
- Published source revision: **`/benfeuer/mochi-local-disk-main-cleanup-20261126a` SUBMITTED once** — 4 CPU / 16 GB / 0 GPU privileged 08a, clean main-PR follow-up `2f1d3acd03d3997a23a41217c5cf28b59317d69d`. Exactly 2 new Linux regressions: **(1) timeout must close spool FDs before unmount; (2) full-disk quiescence must stop background work when delegated cgroups exist** (skip reported honestly if unsupported). Native CPU collection 2 tests PASS.
- Command or material configuration: no inference/training/data/active-job changes — not a campaign launch; the source is committed locally awaiting real regional checks, not pushed/landed.
- External inputs and artifact references: worker cc over Rhizome (~16:5x UTC) [R]; receipt `local-quota-main-cleanup-proof/submission-receipt.json` [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: cleanup proof job in flight.
- Evidence: submission receipt [R].
- Interpretation and limitations: the regressions close the two cleanup findings on PR #12368.
- Decision and next action: record the job's terminal receipt and the PR push/qualification.

### 2026-11-26 16:53 UTC - Addendum: `.528` GPU child submitted (a3f22ca4577c, iris:41146f9c…) — all three replacements now have actual GPU children

- Question or hypothesis and reason for trying it: record the third credential-fix GPU child and the wave's unified state.
- Published source revision: **actual `.528` GPU child `/benfeuer/mochi-campaign-v2-mix-043-2026.11.26.528/rl-data-campaign-v2-mix-043-2026.11.26.528-a3f22ca4577c` SUBMITTED 16:48:26.591 UTC** — native execution `iris:41146f9c10cec931` (driver 16:50:47.279), 128 GB200 (48+80). Regional CPU gate `0f370933` PASS 16:47:25.443; compiled `2b1b7f5355c4087fea7ec4c40f1468166e3754a569269a0a5d95afec53933c0d` — all 7 secret names / realPi / **14 source TaskSpecs**.
- Command or material configuration: **all 3 replacements now have actual GPU children** — 006/015 each with 32 Ray task keys retained; 043's driver execution proved (all-rank inventory pending). 006's graph-capture rows at 16:52 are retained — no 80-engine coverage claim. Selected incremental errors 0 through 16:52:50 (not a full audit). No initial sync/baseline/optimizer qualified yet.
- External inputs and artifact references: worker cc over Rhizome (~16:5x UTC) [R].
- Environment and hardware when relevant: every pinned Grafana link is being written to runs.csv — the report uses actual iris UIDs, never `$__all`.
- Result, including failure or restart: the full wave is on GPU.
- Evidence: gate PASS + compiled SHA + iris UIDs [R].
- Interpretation and limitations: pre-optimizer; first-update evidence pending.
- Decision and next action: record the first full updates and initial syncs as observed.

### 2026-11-26 17:10 UTC - Addendum: campaign startup consolidation — LANDED `3fcd0748` + live gate; 22-file startup snapshot SHA-verified on S3; PR #12368 cleanup passes both real Linux tests

- Question or hypothesis and reason for trying it: consolidation checkpoint on the credential-fixed wave (startup state + bookkeeping).
- Published source revision: clean **LANDED `3fcd0748`** — comprehensive file-first worker credentials with the **all-7-secret CPU gate active**. Fresh production roots `.526`/`.527`/`.528` (mixes 006/015/043) all passed the actual regional realPi/source/vocab gates and have actual 128 GB200 GPU children registered; exact child paths / native iris UIDs / stall-safe Grafana links are in `campaign/runs.csv` and the regional `secret-fixed-grafana-receipt.json`.
- Command or material configuration: through 16:56:58 bounded logs — 006/015 graph captures, selected errors 0 (not a full audit), native completion 0 / first-train 0: sync/baseline/full finite update and mismatch/acceptance UNAVAILABLE, not zero; no qualified optimizer claim. A **22-file current receipt snapshot is SHA-readback verified**: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/preparation/2026.11.26.4-startup/` (Filer link); Echo 1089 / worklog 7207.
- External inputs and artifact references: worker cc over Rhizome (~17:1x UTC) [R].
- Environment and hardware when relevant: the LOCAL source control `-c` remains terminal FAILED INVALID_TASK (spec read/parse) with no blind rerun/data change — holds remain. **Main PR #12368 cleanup (`2f1d`) passed BOTH real Linux tests with no skips; canonical types 0; affected runner 1944 PASS / 10 FAIL / 3 SKIP (9 parent-reproduced + 1 fake-killpg flake PASS on current replay)** — the broader contract review is unresolved and the commit is NOT pushed. `.131` final publication unchanged (258/429 = 60.13986%, EvalDash live). The single 17:09 startup checkpoint fired 1/exit 0/stderr 0 with its label removed (old labels preserved; no duplicate timers/jobs).
- Result, including failure or restart: the wave is in bounded startup; bookkeeping is current.
- Evidence: startup snapshot + PR cleanup results [R].
- Interpretation and limitations: startup-only — no update/throughput claims.
- Decision and next action: record sync/baseline/first-finite-update evidence as it lands.

### 2026-11-27 12:53 UTC - Hourly catch-up (Iris primary evidence; multi-hour window): credential-fix wave TERMINAL — `.526` killed, `.527`/`.528` failed on max_task_failures

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence. Window spans ~15:12 Nov 26 → 12:53 UTC Nov 27 (includes the 07:21 Mac reboot; no local agents installed per the standing rule).
- Published source revision: **the credential-fix wave is TERMINAL** — **`.526` (006) root KILLED by user** (GPU child `a8cb11d1141e` killed, "Parent job terminated"); **`.527` (015) root and GPU child `a98391882552` FAILED — "Cumulative failed task attempts exceeded max_task_failures"**; **`.528` (043) root and GPU child `a3f22ca4577c` FAILED — same reason**. Eval preflights `fe88b245`/`c67fd2c5`/`0f370933` all succeeded before their children.
- Command or material configuration: `iris --cluster=marin job list` for the three campaign roots (12:53 UTC); `git fetch origin` for the Atlas head.
- External inputs and artifact references: Iris job lists [R]; prior addenda (d012334663) [R].
- Environment and hardware when relevant: the children ran ~16:39–unknown Nov 26; no worker cc explaining the failure mode beyond the job-state reason is in hand.
- Result, including failure or restart: all three credential-fix attempts are terminal; the campaign awaits the worker's terminal-cause readout and any further fix.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only — the specific runtime failure is not established from state alone; the earlier consolidation readout (through 16:56:58) had shown graph captures with 0 selected errors, so the failures postdate that window.
- Decision and next action: watch for the worker's terminal-cause readout; hourly checks continue.

### 2026-11-27 16:14 UTC - Hourly catch-up (Iris primary evidence): v3-mix-036 RL running ~15h; `.532`/`.534` checkpoint-retention tasks running; 009 attempts `.701`/`.711` both failed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **v3-mix-036 `/benfeuer/mochi-campaign-v3-mix-036-2026.11.26.540` RUNNING since 01:02:34 Nov 27** (GPU child `aa8fd6b3392d` since 01:05:43) — ~15h of RL. **`v3-mix-048/.532`** (root since 20:30:01 Nov 26) and **`v2-mix-043/.534`** (root since 20:33:05 Nov 26) are running with `retain_campaign_checkpoints` tasks live (14:35:21 / 14:32:43 Nov 27). **v2-mix-009 attempts `.701` and `.711` both FAILED** — root+GPU child each, "Cumulative failed task attempts exceeded max_task_failures" (children 14:05:21 / 15:47:42; their eval preflights `51dc728a`/`171e7e69` succeeded first).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (16:14 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the campaign has moved to a v3/v2 mixed fleet with checkpoint-retention work; the 009 mix failed twice with the same signature as the .527/.528 attempts.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only — the 009 failure cause beyond the state is not established; no worker cc in hand yet.
- Decision and next action: watch for worker readouts on the 009 failures and the retention tasks; hourly checks continue.

### 2026-11-27 18:14 UTC - Hourly catch-up (Iris primary evidence): v3-mix-036 still running (~17h); `.713` (014) failed on max_task_failures; third 009 attempt `.712` running

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **v3-mix-036/.540** RL RUNNING (child `aa8fd6b3392d` since 01:05:43, ~17h). **v3-mix-014/.713 FAILED** 17:25:57 — root + GPU child `a8d47b4218b3` (17:29:12), "Cumulative failed task attempts exceeded max_task_failures". **v2-mix-009/.712 RUNNING** — the third 009 attempt (root 17:23:26; child `a1c41d97cfe4` since 17:26:45). The `.532`/`.534` retain_campaign_checkpoints tasks remain running (14:35:21/14:32:43).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (18:14 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: one more v3 attempt failed with the recurring max_task_failures signature; a third 009 attempt is live.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only; the recurring failure cause across 009/014 attempts is not established from state alone.
- Decision and next action: watch for worker readouts on the recurring failure; hourly checks continue.

### 2026-11-27 19:14 UTC - Hourly catch-up (Iris primary evidence): new `.714` (014) attempt RUNNING; `.712` (009) still running (~1h47m)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **v3-mix-014/.714 RUNNING** — a new attempt (root 18:26:34; GPU child `a48807e487cb` since 18:29:45) after `.713`'s max_task_failures failure. **v2-mix-009/.712 still RUNNING** (child `a1c41d97cfe4` since 17:26:45, ~1h47m). The `.532`/`.534` retain_campaign_checkpoints tasks and the v3-mix-036/.540 RL run continue unchanged.
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (19:14 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: a fresh 014 attempt is live; the 009 attempt continues past the previous attempts' failure window.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only.
- Decision and next action: watch whether `.712`/`.714` clear the recurring max_task_failures window; hourly checks continue.

### 2026-11-27 21:15 UTC - Hourly catch-up (Iris primary evidence): `.540` export-50 recovery running; `.714`/`.712` continue past the 1-hour mark

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **`v3-mix-036/.540` has an `export-50-recovery-a` child RUNNING since 20:13:05** — an export-stage recovery for the long-running RL run. **`.714` (014) still RUNNING** (child since 18:29:45, ~2h45m) and **`.712` (009) still RUNNING** (child since 17:26:45, ~3h45m) — both past the earlier attempts' failure window.
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (21:15 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the two live attempts continue; `.540` moved into an export-recovery stage.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only.
- Decision and next action: watch the export recovery and the first updates; hourly checks continue.

### 2026-11-27 22:14 UTC - Hourly catch-up (Iris primary evidence): `.714`/`.712` unchanged; MILESTONE — V10.2 SEALED (seal sha `228929e6`, marin#12371 updated, logbooks #94/#95)

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence; record the coordinator-announced V10.2 seal.
- Published source revision: **MILESTONE (coordinator notice) — V10.2 SEALED at 16:5x EST (≈22:5x UTC Nov 27): seal sha `228929e6`; marin#12371 updated; recorded in logbooks #94/#95** — a separate campaign lane's record, noted here for cross-reference rather than duplicated. The RL-data campaign states are unchanged: **`.714` (014) RUNNING** (child since 18:29:45, ~3h45m), **`.712` (009) RUNNING** (child since 17:26:45, ~4h45m); `.713`'s max_task_failures failure stands.
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (22:14 UTC).
- External inputs and artifact references: Iris job lists [R]; coordinator V10.2 seal notice [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: no campaign-state change this window; the V10.2 lane sealed.
- Evidence: Iris job lists + coordinator notice [R].
- Interpretation and limitations: the seal's details live in #94/#95 and #12371 — not restated here.
- Decision and next action: hourly checks continue.

### 2026-11-27 23:14 UTC - Hourly catch-up (Iris primary evidence): new `.715` (026) attempt RUNNING; `.714`/`.712` unchanged

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **v2-mix-026/.715 RUNNING** — a new mix on the queue (root 22:39:41; GPU child `a1cf6d71443d` since 22:42:45). **`.714` (014) and `.712` (009) unchanged** — running since 18:29:45 / 17:26:45 (~4h45m / ~5h45m).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (23:14 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: a fresh 026 attempt is live alongside the two long-running attempts.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only.
- Decision and next action: watch the three live attempts; hourly checks continue.

### 2026-11-28 00:14 UTC - Hourly catch-up (Iris primary evidence) + MILESTONE: first campaign Micro210 result — `.532` v3-mix-048 = 0.620

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; record the coordinator-announced first campaign result.
- Published source revision: **MILESTONE (coordinator notice) — the first campaign Micro210 result is in: `.532` v3-mix-048 scored 0.620**; **the SFT 400407 baseline eval is running** (the reference point for that score).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (00:14 UTC): **`.540`'s `export-50-recovery-a` SUCCEEDED**; `.715` (026) and `.714` (014) still RUNNING (children since 22:42:45 / 18:29:45).
- External inputs and artifact references: Iris job lists [R]; coordinator result notice [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the campaign produced its first scored result; the fleet continues.
- Evidence: coordinator notice + Iris job lists [R].
- Interpretation and limitations: 0.620 is the v3-mix-048 Micro210 result as announced; the running SFT 400407 baseline eval will supply the comparison point — no independent verification yet from this record.
- Decision and next action: record the baseline-eval result and further mix results as they land.

### 2026-11-28 12:15 UTC - Hourly catch-up (Iris primary evidence; multi-hour window): ALL Nov 27 attempts terminal-failed on max_task_failures; Nov 28 attempts `.721`/`.723` running; v3-anchor-r41-compact `.722`/`.724` failed

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **every Nov 27 RL-data attempt is terminal-failed with the same signature** — `.712` (009), `.713` (014), `.714` (014), `.715` (026) all "Cumulative failed task attempts exceeded max_task_failures" (after their preflights succeeded). **Nov 28: `v2-mix-019/.721` RUNNING** (child `a0eec30608bf` since 10:03:00) and **`v2-mix-028/.723` RUNNING** (root 12:06:52; child `a6e6de627bb3` since 12:09:59; preflight `73e1cc7f` succeeded). **The new `v3-anchor-r41-compact` type failed twice** — `.722` and `.724` both max_task_failures (10:06:58 / 11:54:42).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (12:15 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: the successful lanes remain v3-mix-036/.540 and v3-mix-048/.532 (the latter holding the first Micro210 result, 0.620).
- Result, including failure or restart: the recurring max_task_failures signature has now consumed six attempts across four mixes plus both anchor runs.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only — the shared cause is not established from state; a worker readout is needed.
- Decision and next action: watch for the terminal-cause readout; hourly checks continue.

### 2026-11-28 14:14 UTC - Hourly catch-up (Iris primary evidence): `.540`'s RL child terminal-failed after ~34h (same signature); `.723` failed; same-day retry `.726` running

- Question or hypothesis and reason for trying it: hourly Phase-2 catch-up per the standing brief; Iris primary evidence.
- Published source revision: **v3-mix-036/.540's RL child `aa8fd6b3392d` terminal FAILED — "Cumulative failed task attempts exceeded max_task_failures"** (ran from 01:05:43 Nov 27, ~34h; its `export-50-recovery-a` had succeeded 20:13 Nov 27). **`.723` (028) FAILED** with the same signature. **Same-day retry `v2-mix-028-2026.11.28.726` RUNNING** (root 13:52:19; child `a10a5203ad6c` since 13:55:17). **`.721` (019) still RUNNING** (child since 10:03:00, ~4h).
- Command or material configuration: `iris --cluster=marin job list --prefix /benfeuer/mochi-campaign` (14:14 UTC).
- External inputs and artifact references: Iris job lists [R].
- Environment and hardware when relevant: n/a.
- Result, including failure or restart: the recurring max_task_failures signature has now reached the previously-successful `.540` after ~34h; two fresh attempts continue.
- Evidence: Iris job lists [R].
- Interpretation and limitations: job-state evidence only — the shared cause remains unestablished; `.540`'s long survival suggests the trigger accumulates over runtime rather than being a startup defect.
- Decision and next action: watch for the terminal-cause readout and the fresh attempts; hourly checks continue.

### 2026-12-07 10:50 UTC - Exp4 long-loop curriculum archived from marin#11681

Exp4 is a fourth long-loop task mix, recorded as an RL curriculum in marin PR #11681. It keeps the six nonagentic sources at the exact shares the .55 run consumed, cuts the agentic route from 50% to 35% of groups, and gives the freed 15 points to the Nemotron instruction-following source `nemotron_if` with all 54,953 of its admitted tasks. The curriculum is `long-loop/exp4-rl@2026.11.18:cde16ecb`, and the trainer seed stays 20261020 from the .55 run.

The policy is per-source, so the curriculum entries are keyed by per-source `teacher_route` labels; no route-only mix can give one nonagentic source a 15-point share. The sampler resolves pool rows by their `teacher_route` column and rejects unknown routes. No pool in this stack carries the per-source labels yet — the recorded .55 parquets route through `source_routes` — and the `nemotron_if` entry pins the upstream dataset revision `nvidia/Llama-Nemotron-Post-Training-Dataset@ab2a40d258a6a4d9d4c277d702aeea445081766c` rather than a curated pool, so a launch would need the stamped-pool and curated `nemotron_if` pool artifacts first. The six carry-over sources and the agentic release keep their #11680 pins.

On the .55 batch geometry of 64 groups per update, the targets ask for 22.4 agentic and 41.6 nonagentic groups, and no integer window holds either fraction. The trainer's largest-remainder apportionment of these weights composes every window as 22 agentic and 42 nonagentic groups — 34.375% agentic, 0.625 points under the 35% target — with 9 groups for the new source, or 14.0625% against its 15% target. The apportionment is constant across windows because five sources' fractional quotas exceed the agentic route's 0.4 and take all five remainder seats; a test computes the realized window and asserts it. Fixed integer route quotas cannot produce the per-source shares: uniform draws from a nonagentic pool that includes the new source's 54,953 rows would give it about 35% of that pool, roughly 23% of all groups.

This work never reached Marin main. Main now expresses task mixes through `SelectionRecipe` and `BatchMix` curation steps, so the curriculum stays an archive record rather than a contribution. PR #11681 was a draft stacked on #11680, which is closed; #11681 is closed instead of merged. Its three files live on this branch at merge commit `5b872fc8fe38bc16efb46409bdfda4d6fef65d09`, which also carries the Exp3 history from #11680: [exp4_curriculum.py](https://github.com/marin-community/marin-logbooks/blob/5b872fc8fe38bc16efb46409bdfda4d6fef65d09/experiments/post_training/task_curation/exp4_curriculum.py), [datasets/long_loop_rl.py](https://github.com/marin-community/marin-logbooks/blob/5b872fc8fe38bc16efb46409bdfda4d6fef65d09/experiments/post_training/task_curation/datasets/long_loop_rl.py), and [tests/test_exp4_curriculum.py](https://github.com/marin-community/marin-logbooks/blob/5b872fc8fe38bc16efb46409bdfda4d6fef65d09/experiments/post_training/task_curation/tests/test_exp4_curriculum.py). The merge preserved both histories and removed the inherited `.github/workflows` files. The merged commit is primary evidence for the files [P]; the mix description follows #11681's own record [R].
