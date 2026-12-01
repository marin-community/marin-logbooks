# Mochi structure-closure redo

Proposed 2026-12-01; coordinator/auditor design review precedes the first submission; each job is registered before submission. This exception to the 09:00 launch stop covers structure-closure only. All jobs are INTERACTIVE on `cw-us-east-08a`; no automatic launches or local pollers.

## Decision and immutable inputs

Can Mochi learn verified closure and continuation repairs without losing content or general correctness? Compare two sequential two-update arms on the same Mochi-native data: A, [#10079](https://github.com/marin-community/marin/issues/10079) FTPO/repair-SFT; B, plain RL plus [#10625](https://github.com/marin-community/marin/pull/10625) marker credit (superseding [#10611](https://github.com/marin-community/marin/pull/10611)). Optional A+B is deferred, not an executable arm. Tracking: [logbooks#104](https://github.com/marin-community/marin-logbooks/issues/104).

- Initializer: `open-athena/Marin-Mochi-535B-A23B@sft-fullab-v2-step-400407`, resolved to **cfc315a0dcd12d8be5eb0023c0693c435af98998**. Use the existing 08a export read-only only after its manifest is verified against this identity; never overwrite or prune the protected 400407 copy.
- Tokenizer/template: `marin-community/marin-tokenizer-tools@3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`. `mochi_assets.py` and `mochi_sft.py` identify this as the training-matched tokenizer/template. The model repository itself has no embedded chat template: bind it explicitly.
- Source benchmark: `Structure-Closure-BFCL-v6@44353e76f5a9a911a6e1473e0fe0d802ad852bca`; source archive/config/split audit: `Complex-Closure-RLVR-Snowball-67B-A2B-Artifacts@d62ce3939fa900b2dad9344428bb7ac16917127a`. Source .18 config is saved beside this design. Reuse task semantics and splits, never Snowball generations, token IDs or selected repairs.
- Implementation starts in dedicated `marin-worktrees/mochi-structure-closure-20261201`, based on Marin **672a9a15af**. The exact integrated commit, container digest, config/asset hashes and role plan must be pinned in the qualification receipt BEFORE submitting qualification; this gate is currently unresolved. The required long-loop runtime fixes must be integrated and pinned; remote long-loop tip observed **874e90330629** is a candidate, not a qualified closure runtime.

## Mochi-native data

Re-render every case from its source task and known reference through the pinned Mochi template. Its native tool syntax is `<tool_call>` JSON with `name`/`arguments`; reasoning uses `<|start_think|>`/`<|end_think|>`. Re-derive delimiter-dependent variants and record the old/new mapping. Use a genuine unfinished assistant message with continuation rendering, without an extra assistant header or premature EOT. Assert exact token-prefix preservation; do not decode away special delimiters before grading.

Preserve the 2,814 training-source / 704 development-validation-source / 123 BFCL-Parity-source identities and zero-overlap audit. Retain all 14,784 validation case identities and original family/control assignments; changed bytes receive a new Mochi manifest, not the old v6 identity. Audit duplicates by source task as well as case ID. The legacy SnowballV01 curation panel with 243 validation rows is not this benchmark.

Reuse the parsers and verified-boundary selector, after gold/adversarial fixtures establish syntax, exact reference-content preservation, trailing-output detection, and unfinished-content continuation. Record all four separately. A syntactically valid but truncated answer does not pass correctness. Verifier reference material stays out of newly introduced prompt fields. Freeze validation bytes before training; train-only prompt changes require a distinct version. This is a reused development benchmark, not an untouched holdout. Unlike the old LR study's in-training cohort, these source-disjoint validation tasks are excluded from training.

## Baseline and objective

Run native closure on the full panel three times with seed vector **[42,43,44]**, BFCL-Parity on all 123 audited tasks for six serving executions, and a fresh canonical Micro210 on this initializer. Freeze seeds, tokenizer, thinking settings and evaluation policy before measurement. Repeated executions measure serving variation, not extra independent tasks. Drop zero-syntax-error families from the syntax-repair training target only if all three baseline passes are at ceiling; retain their evaluation and content/continuation controls and record exclusions. Nonzero-error families remain in the registered target.

**Arm A** uses two updates, 64 prompts/update, one online completion/prompt, seed42, temperature1/top-p1, raw top32 token logprobs, and staleness0. This is 128 prompt draws, not full consumption of the training set. Use Mochi's maintained MuonH/R3 path: proposed constant MuonH LR1e-5, ordinary Adam LR2.307692307692308e-6, weight decay0, clip0.5; preserve output-head/group multipliers. Record this deliberate optimizer difference from Snowball's AdamW4e-6. Start fresh optimizer state; preserve the maintained R3 group map, frozen router query-bias and router replay.

Keep .18's standalone FTPO boundary `verified_closure_and_continuation`, margin2, lambda_mse0.4, lambda_mse_target0.05, tau_mse_target0.5, min_p0.01, at most20 alternatives, rejected/chosen balance0.3/0.5, repair-SFT weight1. Frozen reference, uniform advantages, token-mean reduction; no PPO/whole-trajectory DPO, entropy objective or separate KL loss. Train only verified local preferences and complete multi-token repair spans. Log target coverage, rejected candidates, masks and actual learner contributions per family. Fresh Mochi rollouts carry policy version and tokenizer/template hashes. No eligible targets means no efficacy claim.

## Arm B: plain RL with marker credit

B starts independently from 400407, with the same 64 prompt draws/update, one completion/prompt, seed42, staleness0, two updates, MuonH/Adam rates, batch layout and evaluation gates as A. Use `policy_loss_type=regular`, `advantage_estimator=reward`, token-mean reduction, batch advantage normalization, PPO ratio clip0.2, no FTPO/repair-SFT, no reference KL or entropy objective. The registered reward estimator broadcasts the verifier outcome, so this single-sample design needs no multi-sample RLOO baseline. Use the driver batch builder; the worker builder rejects marker credit. Retain zero-reward eligible rows so marker credit can train them. A versus B compares objective bundles, not an isolated causal effect of the penalty; an RL-without-marker control is outside this initial suite.

The actual current key is `generator.trajectory_reward_shaping.reasoning_span: {target: marker, penalty: p}` (`penalty_target=marker` is the older PR terminology). Set shaping enabled and all unrelated penalties zero. Each located offending reasoning-marker token receives **−p** through `loop_advantages`, added after outcome-advantage normalization and masked to response tokens. The original verifier score remains separate. No new outcome gate or shared penalty cap is assumed for this marker path; report cumulative charge per response. Unlocatable violations fall back to a rollout penalty: report these separately; do not call them localized marker credit.

Pre-register **p∈{0.03,0.10,0.30}**, nominal0.10 in normalized-advantage units. Calibrate during qualification on a fixed train-only 64-prompt fixture, without optimizer updates or validation access. Choose the largest p whose separately measured marker-gradient norm is≤25% of task-reward-gradient norm; require finite, nonzero eligible signal and repeatability. Freeze p and the gradient/count receipt before B; if none qualifies, report B blocked instead of widening the bound. This tunes strength without selecting on evaluation outcomes.

**Scope:** this implementation penalizes malformed reasoning spans (repeated opener, stray closer or unclosed-span endpoint). It does not locate arbitrary wrong JSON/string/fence/tool closing tokens. Test exact optimized token positions, assistant-prefill state, valid completions, padding, masked tokens and missing-location fallbacks; valid closures must receive no marker penalty. Require≥95% localization among observed violations to interpret B as a token-marker test. If fresh Mochi rollouts have no eligible violations, report lack of mechanism coverage; do not fabricate failures. Keep the full closure-family evaluation, including families B does not directly target.

**C, optional:** not runnable as A+B today. Closure suffix substitution rejects sampled-token auxiliary channels, and the FTPO finalization path removes `loop_advantages`. Enabling C requires a separately reviewed implementation that preserves/remaps credit across verified suffix replacement, keeps FTPO/repair and RL losses separate, applies credit exactly once after normalization, and tests prefix/repair offsets and valid-case no-penalty behavior. Do not disable the guard or assume auxiliary FTPO makes it compatible.

## Layout and qualification

**Primary proposal: 176 GB200** =96 policy GPUs (PP24×DP4, TP1/CP1/EP4, sequence-parallel1) +80 inference GPUs (five engines, each TP1/PP1/DP16/EP16). A colocated frozen reference shares the policy allocation; no hidden extra reference gang. BF16 throughout, compilation and CUDA graphs enabled. Generate through learner-owned local vLLM engines for exact token-ID alternatives. **A and B run sequentially**, with separate fresh optimizer states and no checkpoint transfer between arms. One GPU job at a time; enforce an aggregate structure-closure ceiling of256, including evaluation children.

This is a new layout qualification: current FTPO explicitly rejects CP>1 and sample packing. Do not transplant the LR campaign's CP4 packing geometry or weaken that guard. Closure budget is32,768 total tokens /1,024 new tokens, matching .18; BFCL uses its fixed32,768/8,192 policy. No silent truncation of cases to fit. Qualify full-context/unpacked FTPO, reference scoring, multi-token repairs, top32 capture, complete accumulation, backward recomputation and a warmed optimizer. Verify pipeline send/receive shapes, especially after .739's unresolved receive-stride overflow. Enable sizing guards; require ≥10% GPU headroom and host peak≤90% of the declared limit, with bounded pinned cache, shared OCI lowers and cleanup.

If the primary geometry cannot qualify, report its measured failure first. A conditional ≤256 fallback is PP48×DP4/CP1/EP4 policy192 +four16-GPU inference engines64; qualification and registration must precede adoption. No TP or FP8 substitution. Initializer metadata, model dimensions, optimizer/ref memory, legal maximum lengths and timings are measured anew; old exp3-v5 qualification is not evidence for 400407 FTPO.

## Preregistered gates and tolerances

These proposed tolerances are fixed before baseline scoring and reviewed with this design:

1. **Data/contract:** zero split-ID overlap; exact token-prefix agreement; all gold repairs and intentional invalid/early-close/trailing fixtures classified correctly. No invented values or boundary mask spill.
2. **Numerics:** identical frozen inputs for learner/reference/engine. Require mean k3 mismatch≤0.001, p99 absolute logprob difference≤0.05 and max≤0.5 on the fixture, plus identical selected token IDs outside documented ties. Repeat one update to establish the BF16 nondeterminism floor; do not demand bitwise update equality or widen tolerance after failure. Full numerical recipe is pinned in the qualification receipt.
3. **Efficacy:** each non-ceiling target family must reduce syntax failures by≥75% against the candidate's own step0. Report source-clustered bootstrap CIs and low-denominator uncertainty. Also require content-preservation loss≤1 percentage point and premature-close/trailing-output increases≤1 point per family; syntax alone cannot select a checkpoint.
4. **Retention:** Micro210 and BFCL-Parity each have a proposed −2 percentage-point noninferiority margin. The one-sided95% paired task-cluster bootstrap lower bound must exceed−0.02; otherwise retention is inconclusive or failed, not “no harm.” Pair scored intersections, report exclusions, require≥95% scored coverage, and preserve canonical Micro210 policy/judge. Do not count repeats as independent tasks.

For BOTH arms, evaluate closure at steps0/1/2 with exactly three repetitions and the same seed vector [42,43,44], case bytes, serving settings and scorer. Each arm compares its paired three-pass failure counts to its own logged step0; never select the best single repetition. Cluster uncertainty by source task, retaining the paired repetitions. BFCL uses six matched serving executions per model under the frozen policy. Evaluate closure at steps0/1/2; select the best checkpoint satisfying all gates, with final2 also reported. Keep best and final only. No family tuning on validation after seeing results.

## Job names and artifacts

Names below are proposals for coordinator registration, not submitted jobs. CPU preparation/staging is in-region; large weights, data and traces never transit the Mac.

| Root under `/benfeuer/` | Allocation / purpose |
|---|---|
| `mochi-sc-render-20261201-v1` | CPU8/64GiB; native rendering, split/scorer audit, optional fresh regional staging |
| `mochi-sc-qualify-pp24-20261201-v1` | 176 GB200; topology, numerics, targets, memory and timings |
| `mochi-sc-qualify-pp48-20261201-v1` | Conditional256 GB200 fallback; not scheduled by default |
| `mochi-sc-baseline-closure-20261201-v1` | 80 GB200 serving; full native panel |
| `mochi-sc-baseline-bfcl-20261201-v1` | 80 GB200 serving; fixed123-task/six-execution policy |
| `mochi-sc-baseline-micro210-20261201-v1` | Canonical compiled serving allocation, ≤256; run serially |
| `mochi-sc-ftpo-two-step-20261201-v1` | Arm A; qualified176 layout, matched triplicate eval0/1/2 |
| `mochi-sc-marker-two-step-20261201-v1` | Arm B; separate fresh176 run, p frozen by train-only qualification |
| `mochi-sc-export-{a,b}-20261201-v1` | Two separately registered roots; selected policy geometry, best/final export |
| `mochi-sc-final-bfcl-{a,b}-20261201-v1` | Two separately registered roots; matched baseline protocol, serial |
| `mochi-sc-final-micro210-{a,b}-20261201-v1` | Two separately registered roots; canonical policy, serial |

Each root and rendered GPU count needs exact registration before submission. Use the artifact main/explicit role plan and immutable calendar versions, not a second launcher. **Storage gate:** require a fresh08a reading (≤30min old)≥15% before GPU work, and before each training/export require `free − worst-case additional peak ≥ 15% of quota + 1TiB`. Include retained A holdings while B runs, both native best/final, HF exports, staging, temporary copies and existing pending wraps. Budget provisionally about10TiB/arm (two ~3.9TiB native checkpoints plus exports), then replace estimates with measured inventories; ~17% free alone does not cover a worst-case20TiB two-arm reservation on a500TiB quota. Hold training/export if it cannot fit; do not delete protected holdings to force admission. The exact peak reservation and collector timestamp go in the submission receipt; never delete other owners' holdings, protected initializers or pending evaluation inputs. Preserve manifests and a per-object deletion ledger.

Preserve design, configs and decisions on `codex/104-mochi-structure-closure` in logbooks, linked from #104; Status and Decision Log stay current. No new public issue is needed. Publish the Mochi dataset privately as `open-athena/Mochi-Structure-Closure-20261201` with revision-pinned manifests and an in-region mirror. Keep raw traces private; publish only approved aggregate findings and reproducibility references. Existing .735/.745/.739 wraps remain separate and continue under their earlier authorization.
