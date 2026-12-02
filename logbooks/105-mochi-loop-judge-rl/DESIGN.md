# Mochi RL with the LLM loop-judge penalty

Status: draft for Coordinator/auditor review; no GPU jobs submitted. The callback
port is source `6ff713bf056037722870dfaef14d812ced82d756`, based on main
`832da9aaccc37bd6004a7aa0e6e26d5be796819e`. #104 keeps GPU priority.

Question: does the frozen loop/rambling judge add useful signals beyond the
static degeneration family while preserving task reward and transfer?

## Authorized treatment and comparison

The user's treatment is v2-mix-026 with the .715/.131 settings, plus the .744
static loop/nontermination penalties and the LLM judge penalty. It is a hybrid
of .715 optimizer settings and .744 shaping, not a copy of .744's entire run.
MuonH is **1e-5**, ordinary Adam **2.307692307692308e-6**, exact13:3 ratio.
.744 used3e-5/6.923076923076923e-6, so .744 is a historical, confounded
comparison. .715 lacked the new static penalties. Neither is a matched control
for the incremental judge effect. Report those limits explicitly.

A new matched control (same settings/static shaping, judge disabled) is
recommended for causal attribution, but is an additional full training arm:
Coordinator must confirm that budget before it is launched. The treatment is
50steps with canonical Micro210 on best and final and loop incidence versus
.715/.744. No claim of a matched pair without the actual matched control.

## Exact configuration binding

Inputs verified against the campaign's stored .715 and .744 native compiled
configs, not inferred from a current prototype preset:

- .715 MuonH1e-5/Adam2.307692307692308e-6; batch64prompts×8samples,
  seed20261020, staleness3, clip0.5, constant schedule, RLOO-N.
- Initializer is exp3-v5 SFT export2100, not #104's400407:
  `s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100`.
- Pool is the old .731/.709-line v2-mix-026 pool, manifest SHA256
  `52ce81fbcc804e7a9a027bc8d5985b566ca550b431370d231f121c9f08d4cdea`;
  no POLARIS re-pin. The new run must verify this rather than silently rebuild.
- Tokenizer: `marin-community/marin-tokenizer-tools` at
  `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`. Copy remaining .715 settings
  from the actual compiled config and compare resolved group LRs.
- .744 compiled geometry is PP24/CP4/EP4/TP1 (96policy GPUs); PP16/CP4
  was disqualified at legal maximum and is not a future-run default.
  Use the qualified default serving/layout with BF16/TP1 engines and CUDA
  graphs enabled, and requalify GPU/host capacity on the integrated runtime.
  Geometry/runtime differences from .715 are operational caveats.
- .744 static config schema3: loop period512/tail4096/minimum occurrences4,
  penalty1; ngram8/ratio0.5/min64; near-dup Jaccard0.8/window8/chain3;
  nontermination penalty1; reasoning-span0.1 on marker tokens;
  overlong penalty_scale0. Preserve .744’s explicit
  `rloo_clamp_all_fail_positive_advantage=true` as part of this shaping protocol;
  record this difference from .715. Current main832 lacks this complete family and
  `loop.penalty`; byte-equivalent focused adoption/tests are a hard gate.
- **Marker-token penalty (#10625/#10626) is shared shaping in BOTH arms**
  (coordinator user directive 2026-12-02, rhizome message
  `a23971d606b386d55575b6cbd11c3bf4`): `reasoning_span` with
  **penalty 0.1, target marker** — the merged #10626 enablement value —
  rides `trajectory_reward_shaping` in the matched control and the judge arm
  identically. It must not differ between arms: the judge comparison stays
  clean because neither arm's *relative* treatment changes. The .715
  treatment already carried this exact setting (`compiled.yaml`:
  `reasoning_span: {penalty: 0.1, target: marker}`), so the amendment
  formalizes it as protocol, extends it to the matched control, and pins it
  in the recipe-binding test. **#104 arm B's calibration is pending** (#104
  is blocked on FTPO qualification numerics) and may later inform the value;
  record, do not block on it.
- The consumed static implementation at4e27842729 charges only failed outcomes
  and caps loop+nontermination jointly at max(1,1)=1.0. It does not stack
  them to2.0. Verify the actual .744 launch provenance during final binding.

## Reward combination

Judge penalty1.0 equals the static loop penalty. It is additive to the existing
static family: static degeneration≤1 plus judge≤1 yields at most2.0 of combined
degeneration charge on a failed trajectory. A concurrent auditor review approved a−2.0 terminal floor on eligible
failed rows after shaping, with `floor_clipped_delta` instrumentation. Retain
that requirement pending the factual re-review below; do not apply it to passes
or infra-masked rows. Preserve reasoning-marker credit as a separate
post-normalization channel. Log raw verifier reward, composite reward, each
component and overlap (both/static-only/judge-only/neither).

**Marker-token stacking (auditor-confirmed reading, 2026-12-02).** With
`target: marker`, a located reasoning-span violation charges its 0.1 to the
violating token in `loop_advantages` — a post-normalization channel — and
returns 0 to the terminal `reasoning_span` component. The terminal-reward
component is nonzero (−0.1) only when a violation has no locatable marker
token, which then adds to the terminal stack. Worst terminal case on a judged
failed row: joint static cap 1.0 + unlocated reasoning-span 0.1 + judge 1.0 =
2.1 → clamped to the −2.0 floor with `floor_clipped_delta` 0.1 (the
reasoning-span corner the auditor kept −2.0 for). The floor only sees the
terminal reward; marker-token charges in `loop_advantages` do not interact
with it. Both arms stack identically, so the comparison is unaffected.

Passes are never judged or charged. Only verified, eligible failures with
nonpositive raw outcome are judged; infra-masked/missing-verdict rows are skipped.
Only looping or rambling flags charge; off-policy remains diagnostic. Eval
judging records verdicts but never changes evaluation rewards. Every call writes
its input before invocation and its reply/reasoning/verdict/usage before reward
admission. Provider/parse failures mean no penalty, counted and persisted;
trace-storage errors propagate. Trace objects join on trajectory identity.

## Frozen judge and qualification

Rubric R9+G1 SHA256
`23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c`;
GLM `zai-org/GLM-5.3-Flash`; VerifyIt JudgeSpec/JudgeSamplingParams/judge_reply;
endpoint-default sampling, low reasoning effort,8192completion tokens,
600second request deadline,6transport attempts/1800second budget.
`judge_reply` does not retry JSON parsing; the old explicit parse_attempts2
was inert and has been removed. Do not promise a parse retry.

Use the validated replay's endpoint `https://api.together.ai/v1`, with named
secret delivery and explicit aliasing to VERIFYIT_JUDGE_API_KEY. Verify the
resolved endpoint/model and account limits before qualification. A per-worker
semaphore defaults to4; global concurrency is4×actual worker count, not an
assumed16workers. No unsupported provider concurrency/pricing claims.

First qualify on a bounded train-only trace sample: exact input serialization,
reasoning preservation, strict parse rate, provider fail-closed rate, latency,
usage, durable trace completeness, and global concurrency. The online schema
requires three boolean flags/confidence/evidence fields; it is stricter than
the offline harness. An excessive failure rate blocks the training launch for
diagnosis/review; do not automatically weaken the parser to pass a gate.
Proposed delivery gate: fail-closed≤5% on a preregistered100eligible-call fixture,
then report every subsequent5-step window. A live gate breach is escalated to
the Coordinator for disposition; no automatic scientific-result relabeling.

### Call and cost reservation

The452/970 retained rows in the .744 replay are a sample, not the total calls
in50steps.50×64×8=25,600consumed trajectories before filtered/discarded groups
and validation. With an illustrative46.6%eligible-failure rate, that is about
11,930calls; using the upstream reported16.8k prompt-token mean gives about
200Mprompt tokens, not8M. This is a conditional estimate, not measured demand;
pre-admission judging also includes groups later discarded by the trainer.
Measure generated/admitted ratios and actual usage in qualification, verify
provider price/quota, and confirm a token/spend reservation before training.
Do not train an unreported partially judged arm when a budget is exhausted.

## Monitoring and archival

Hook1–3layers of Mochi's existing trainer logprob forward, detach and pool only
response/loss-eligible positions; record early windows plus a full-response
mean. No extra model forward, full activation dump, gradient path, reward or
stopping decision. Fit a linear probe with L+R judge labels and evaluate on a
truly held-out run family. .728 archived text lacks corresponding activations;
it alone cannot serve as a probe feature test set. If a separate family lacks
features, report that evaluation pending rather than use a random within-run
split. Select hooks/representation and overhead bounds before enabling them.

All rollout and judge traces must be archived to private open-athena HF
repositories at completion, with counts/checksums and quota verified first.
Set rollout retention to cover all rows rather than sampled traces; archive
infra/rejected summaries too. Keep model retention at HF best+HF final+one
native final; storage reservation must preserve15%free plus buffer. Register
all exact Iris names before submission, INTERACTIVE; no local pollers.

## Gate state and decision log

- 2026-12-02 — deliberate deviation (user directive via coordinator, marin#12692
  evidence): HARDMath is removed from the #105 mix. 679/683 hardmath rows scored 0
  in .715 with unpassable references. The pool rebuild — one rebuild, after BOTH
  curriculum-easy v2 and terminal-pivot v2 hand off — will carry 5 sources at 1/5
  each in BOTH arms: curriculum-easy v2, math_tir, POLARIS, reasoning_gym,
  Terminal-Pivot v2. No pool change ships in the binding until then; the judge
  ablation stays valid because both arms change identically. Run-branch binding
  commit for the masking change: d86b4690e4.
- 2026-12-02 — deliberate deviation (user directive via coordinator): failed
  wall-clock timeouts are MASKED instead of zero-rewarded. The .715 audit measured
  21% of reasoning_gym and 27% of POLARIS episodes ending on
  stop_reason=total_turn_timeout with failure=None, error_treatment='' on all 341
  sampled timeouts — 20-60k unclosed-think tokens trained as negatives. The fix
  classifies a graded total_turn_timeout with outcome <= 0 through the EXISTING
  error_handling path under its Harbor-era AgentTimeoutError identity (category
  AGENT), so mask_exceptions governs it with no new knob (logbook #91 comment
  7349196888 records the directive). A passing timeout keeps its reward;
  repeat_stall is unchanged. The #105 recipe binds
  error_handling.mask_exceptions=[AgentTimeoutError] in both arms. Shared fix:
  run-branch commit d86b4690e4; main-parity draft PR #12701. Post-launch
  monitoring: generate/task_rollout/masked_timeout_fraction and
  fully_masked_groups per step in the run log.
- 2026-12-02 — r1/r2 boot-probe failures decomposed (math_tir pool, GB200 08a):
  r1 failed at import on campaign-branch shellbox APIs absent from the run
  branch (LocalDiskPool, LOCAL_CGROUP_POOL_SIZE). r2 fixed that and then failed
  at TaskRolloutSpec.model_validate_json: the pool rows carry campaign-schema
  fields the run branch rejects (task.environment_requirements.required_backend,
  task.integrity_contract, limits.repeat_stall_batches). The run branch's own
  training path (skyrl_train/dataset/tasks.py) parses pool rows the same way,
  so the v2-mix-026@2026.11.27.709 bytes cannot be consumed by the run branch
  as-is; the parity port (run105-local-parity) must cover the schema fields or
  the pool rebuild must emit run-branch-compatible rows. Probe now prints its
  full per-row report to stdout (logbooks commit ce12141f0). -r3 is held until
  the parity port lands.
- 2026-12-02 — main-parity basket opened as stacked drafts off main 1106ecb86c:
  #12699 (loop-detector family), #12700 (loop-judge buffer admission, includes
  the two-arm binding), #12701 (timeout classification). All three are
  byte-faithful copies of the run-branch commits; advisory-review findings are
  answered by parity, not fixed in place, to keep the run branch auditable.
- Callback:247initial focused tests;226relevant tests after advisory fixes;
  mechanical lint passed. Review findings fixed/answered; draft PR pending
  broad CPU checks. v1 handoff lacked CW secrets; v2 omitted bundled tracked
  Harbor tests. v3 materializes the exact source in a new disposable job.
- Runtime/recipe, token/spend reservation, monitoring hooks and prelaunch
  auditor review remain pending. No GPU work yet, and #104 has priority.
- 2026-12-02: corrected the initial draft's .744-vs-.715 LR, PP16 geometry,
  static shared cap, main support, endpoint basis, inert parse retry,
  sample-to-total call extrapolation and held-out feature-set assumptions.
  New matched-control compute and any delivery-stop policy require a
  Coordinator ruling. These corrections precede any training implementation.
- 2026-12-02 — the five source-backed corrections, itemized and re-verified
  against source (Codex 01a222a4, relayed by the auditor as
  `3964747465d93559fa40d499b595a8a0`; coordinator wake directive):
  1. **Optimizer.** The treatment uses the .715/.131 baseline LR — MuonH
     `1e-5`, Adam `2.307692307692308e-6` (canonical 13:3), per the .715
     consumed config `control715.yaml`. The BRIEF's "everything else =
     the .715/.131 baseline config" governs; .744 contributes only its
     shaping protocol. .744 ran `3e-5`/`6.923e-6`, so it is a historical,
     LR-confounded comparison, and the earlier draft's arm table ("arms
     use the .744 arm protocol, lr 3e-5") was wrong.
  2. **Parallelism.** PP16 was disqualified in the campaign; the qualified
     Mochi layout is PP24/CP4/EP4/TP1 with 96 policy GPUs
     (`qualified_mochi_round`). The .744 compiled geometry is PP24. The
     earlier draft's "TP1/PP16/CP4/EP4" repeated the .715 geometry.
  3. **Static cap.** The .744 static family caps loop+non_termination
     jointly at `max(1.0, 1.0) = 1.0` (charge semantics landed in
     `406f1ea8f0`), not 2.0. Failed-row worst case: static ≤ 1.0
     + judge 1.0 = 2.0 (plus the reward-path reasoning-span 0.1 corner).
     The −2.0 floor is retained pending the auditor's refreshed review
     on these corrected facts; its original rationale ("the control's
     measured 2.0 worst case") mis-stated the control's static regime,
     which caps at 1.0.
  4. **Static family on main.** main `832da9aac` lacks `loop.penalty` and
     the detector family (`406f1ea8f0..3091168a53` live on the
     E4b/prototype lineage). The port branch must adopt the family as a
     focused cherry-pick with byte-equivalence tests against
     `3091168a53` (which adds only family-rate logging atop
     `4e27842729`'s charge semantics; verify the actual .744 launch
     commit at final binding). Hard gate before recipe binding.
  5. **Judge volume/cost.** 50 steps × 64 prompts × 8 samples = 25,600
     consumed trajectories; at the measured 46.6% eligible-failure rate
     ≈ 11,930 judge calls ≈ 200M prompt tokens at the 16.8k mean
     (pre-admission judging includes groups the trainer later discards).
     The earlier 450-call / 8M-token estimate extrapolated from the
     452/970 retained replay sample and was ~25× low. Rate,
     concurrency, and the cost card must be re-derived from
     qualification measurements before launch; never train an
     unreported partially-judged arm.
- 2026-12-02 — handoff recorded (coordinator wake): callback source
  `6ff713bf05` on `codex/mochi-loop-judge-callback`; design archive
  `bce6fe769b`. The Codex's CPU-checks job leaked 10 Zephyr children (now
  killed); broad checks must materialize the exact source in a fresh
  disposable job with the Iris backend environment isolated (the v3
  approach). Auditor's refreshed review of the corrected facts requested
  before GPU launch; the floor/split implementation proceeds per the
  auditor's relay carve-out ("callback PR + floor/split/checks-v3 can
  continue").
- 2026-12-02 — **Auditor REFRESHED SIGN-OFF GRANTED** on DESIGN.md
  `4162456ae` (all five corrected facts logged; rhizome message
  `93e413c8d51a179521d20b8027f519a2`). Rulings on the three questions:
  (a) **Floor −2.0 KEPT** on failed rows (raw ≤ 0): −1.0 would zero out
  judge penalties on static/timeout-flagged rows, while −2.0 allows full
  1.0 static + 1.0 judge stacking and cleanly clamps the −2.1
  reasoning-span corner. Keep `floor_clipped_delta` logging and the 2×2
  overlap table. (b) **Byte-equivalence gate**: pin charge-semantics
  equivalence to `4e27842729` (the actual .744 charge semantics) AND
  verify `3091168a53`'s family-rate logging parity on top. (c) **Volume
  corrections accepted** (~11,930 calls / ~200M prompt tokens): keep the
  5%/5-step fail-closed gate (at ~1,200 calls per 5-step window, 5% is
  statistically solid) and the 100-call qualification for parse/schema
  validation, PLUS require a sustained-concurrency burst check at launch
  concurrency (e.g. 64 in-flight) and an explicit dollar-cost
  confirmation for 200M prompt tokens with the Coordinator before
  launching the 50-step arm.
- 2026-12-02 — **Cost confirmed by coordinator 2026-12-02, tracked-only**
  (rhizome message `0580b515e9e5a1e5278e0802addbe75d`): ~200M judge
  prompt tokens for the 50-step run approved under the standing user
  rule that budgets are tracked for monitoring, never a gate. The
  sustained-concurrency burst check (429s at launch concurrency) remains
  a real launch gate.
- 2026-12-02 — **First post-sign-off change set IMPLEMENTED** on branch
  `benfeuer/mochi-loop-judge-callback-rl` (off the Codex's
  `6ff713bf05`, pushed to Marin origin, tip `0fcbf608f4`):
  1. **−2.0 reward floor + instrumentation** (`f68e1497ca`):
     `loop_judge.reward_floor` (default −2.0; `0` disables) clamps the
     terminal reward of a judged failed row after the judge penalty,
     applied per row, never on passes/unjudged/eval rows; the per-row
     `loop_judge` component still records the full unclamped charge;
     `generate/loop_judge/floor_clipped_delta` accumulates the clamped
     distance when the floor binds. Behavior tests cover both reward
     schemas, the no-clip shallow-stack case, and floor=0 disabling.
  2. **Fail-closed transport/parse split** (`f68e1497ca`): every
     fail-closed attempt now records `error.cause` (transport = the
     judge_reply provider/transport/deserialization boundary; parse =
     the strict verdict-schema rejection) and counters
     `fail_closed_transport` / `fail_closed_parse` alongside the
     combined `fail_closed`. The combined 5%/5-step gate is unchanged;
     the split is diagnostic attribution.
  3. **Static-family adoption + byte-equivalence gate**
     (`4acb1f3da7`, `8583f403a4`, `0fcbf608f4`): the .744 family
     (`406f1ea8f0` charge semantics + `3091168a53` family-rate logging)
     cherry-picked onto the callback branch (main `832da9aac` lacks it);
     `lib/rolloutengine/repetition.py` is byte-identical to the .744
     launch lineage (`4e27842729`); the joint cap
     `max(non_termination, loop) = 1.0` and outcome gating verified
     identical. New
     `tests/cpu/test_static_family_equivalence.py` pins the .744
     detector constants (512/4096/4; ngram 8/0.5/64; near-dup
     0.8/8/3), the outcome gating, the joint cap, pass-row
     diagnostic-only family logging, and baseline-exclusion, so any
     drift from the launch semantics fails loudly. The repeat-stall stop
     reason joined rolloutengine models (required by the stop-path
     test; same constant as the .744 lineage).
     Validation: 63 skyrl CPU tests (callback + family + RLOO clamp +
     reasoning spans) and 21 rolloutengine family tests pass;
     `./infra/pre-commit.py --changed-files` OK. Broad checks still
     pending — must run in a fresh disposable Iris job with the backend
     environment isolated (v1/v2/v3 attempts are terminal; see the
     Codex HANDOFF.md containment note).
- 2026-12-02 — **Marker-token penalty amendment** (coordinator user
  directive, rhizome message `a23971d606b386d55575b6cbd11c3bf4`;
  clarifications `60dc4eb485579752221b3d78861bf3db`): the #10625
  marker-token penalty (`reasoning_span` **penalty 0.1, target marker**,
  the merged #10626 enablement value) joins BOTH arms — the matched
  control and the judge arm — as shared shaping, so it cannot differ
  between arms and the judge comparison stays clean. The .715 treatment
  already carried this exact setting, so the amendment formalizes it as
  protocol and extends it to the matched control. **#104 arm B's
  calibration is pending** (#104 blocked on FTPO qualification numerics)
  and may later inform the value. Stacking (auditor-confirmed):
  marker-charged violations ride `loop_advantages` (post-normalization,
  outside the floor); the terminal `reasoning_span` component is −0.1
  only when a violation has no locatable token; worst terminal case
  1.0 joint static + 0.1 unlocated span + 1.0 judge = 2.1 → clamped to
  the −2.0 floor with `floor_clipped_delta` 0.1 (the corner the auditor
  kept −2.0 for). Implementation adds a recipe-binding test that both
  arms carry the setting identically. Auditor sign-off on this
  amendment requested before implementation.
- 2026-12-02 — **Auditor APPROVED the marker-token amendment**
  (rhizome message `0d03b8c11ab6a835c6d2a8d9fad48361`): stacking math
  confirmed exact; OK to proceed. One condition added to the
  recipe-binding test: assert BOTH identical config values AND that the
  `loop_advantages` marker-charge path is active/wired identically in
  both arms, and log the marker-hit rate in both arms.
- 2026-12-02 — **Data mix confirmed: all 6 v2-mix-026 sources** (user
  ruling, coordinator relay `19227ca4bdcfd8f7eb68c7b1789ee09f`):
  `pafitis:hardmath@rhs` is NOT license-banned — MIT via the
  sarahmart/HARDMath lineage; the earlier "MISSING license" row in
  #11497 was a license re-keying bug (being fixed in Atlas v11). #105
  uses exactly the .715 mix: curriculum-easy, math_tir, POLARIS,
  reasoning_gym, Terminal-Pivot, and HARDMath@rhs — the pinned
  .731/.709-line pool manifest stands. HARDMath trained in .715 (683
  retained rows; dropped only at trace PUBLICATION by the Atlas
  `content_withheld` filter, not from training). Once Atlas v11
  publishes with HARDMath Available, its #105 rollouts may join the HF
  trace archive like the other sources (supersedes the earlier
  keep-HARDMath-out-of-HF instruction).
- 2026-12-02 — **math_tir was fully masked in .715** (coordinator relay
  `d5b3cf51bb345fe73e925f845d83fe56`; verified against the 3,977-row
  .715 trace sample): all 970/970 math_tir rows are
  `error_treatment=mask` with `TaskMachineError` and a 1-token response
  (the LOCAL amd64 / stateful-Python machine path) — math_tir never
  actually trained in .715, so .715 **effectively trained 5 sources**.
  curriculum-easy shows the contrast: 1 masked row of 1,200
  (EnvironmentStartTimeoutError), a normal infra-flake rate. For #105:
  keep the pool identical — math_tir masks the same way unless the
  machine path is fixed — and **log math_tir's masked fraction per
  arm** so a drift in that path is visible. A separate agent
  (mix026-trace-fix) is measuring the full retained set; this entry's
  numbers are from the steps 1–50 trace sample.


## Concurrent auditor conditions preserved

The remote review update was merged without rewriting its published history.
Its conditional approval requires: one parse attempt (no hidden retry), a−2.0
failed-row terminal floor with clipping instrumentation, combined fail-closed
metrics split into transport and parse causes, static-family equivalence tests,
and explicit historical-control labeling for a one-arm fallback. These are not
yet implemented beyond the core callback. Retain all of these conditions in the
implementation plan.

That review was based on the earlier draft's LR/layout/cap/call-volume facts,
which the actual configs contradict. Coordinator and auditor were notified;
request a refreshed review of these corrected facts before GPU launch. The
proposed2×parse-rate relaxation needs a measured parse-specific offline baseline:
the reported12/557=2.2% is combined fail-closed, not a verified parse-only rate.
Any prelaunch parser calibration change must be documented and re-reviewed,
not silently activated from an unverified threshold. New matched-control
compute remains a Coordinator budget ruling. No GPU submission is implied by
merging this review record.
