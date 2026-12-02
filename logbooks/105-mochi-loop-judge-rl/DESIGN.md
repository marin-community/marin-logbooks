# DESIGN — Mochi RL with the LLM loop-judge penalty

Status: DRAFT for auditor review. Nothing in this document is implemented
beyond the callback port at commit `eb5c60fcdc02f1d4c9e78d33b4161a87de124126`
(see "What exists today"). Implementation of anything else starts only after
the auditor (rhizome `agy-27d3d9571a57`) signs off; every finding and its
resolution is recorded in the decision log at the bottom and posted on
[marin-logbooks#105](https://github.com/marin-community/marin-logbooks/issues/105).

Question: does adding the frozen loop judge (validated in
[marin-logbooks#103](https://github.com/marin-community/marin-logbooks/issues/103))
as an outcome-gated penalty on failed rollouts reduce looping in Mochi RL
beyond what the static detector family already achieves, without hurting task
performance?

## What exists today (the Codex port, unreviewed)

Commit `eb5c60fcd` on this branch, off Marin `832da9aac` (main at workstream
start). Draft-quality: 247 CPU tests pass in a focused suite; the full CPU
check job `/benfeuer/mochi-loop-judge-callback-checks-20261202-v1` (08a CPU,
INTERACTIVE, ≤2h) is registered but not submitted; advisory review pending;
no PR published; no GPU work.

- `vendor/skyrl/skyrl-train/skyrl_train/rollouts/loop_judge.py` —
  `LoopJudgeCallback`: outcome-gated judging of verified failures with
  nonpositive raw outcome and eligible loss mask, run after static shaping
  and before retention/buffer admission. Bounded per-worker concurrency
  (`max_concurrent`, default 4). Every attempted call persists a JSON trace
  (input, reply, provider reasoning, usage, latency, error, penalty) BEFORE
  the penalty can enter training; trace-storage failure propagates (no
  unrecorded learning). Transport/parse failures apply no penalty and count
  as fail-closed. Evaluation records verdicts but never changes eval
  rewards. Only `looping` or `rambling` flags charge; `off_policy` is
  diagnostic.
- `loop_judge_rubric.md` — the frozen R9+G1 rubric, sha256-pinned in code to
  `23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c`;
  the prompt fence is extracted at startup.
- `judge_context` — reproduces the reasoning-faithful replay input: final
  assistant message replaced by the actual response tokens (reasoning
  preserved), exact head/tail truncation (480k limit, 120k head + 120k tail).
- Online parsing is STRICTER than the offline harness: all three boolean
  category flags + confidence + evidence_span required, else fail-closed.
  This must be measured in the online qualification (see D4).
- Wiring: `finalization.py` (callback applied between static shaping and
  retention), `task_worker.py` (config plumbing), `types.py`
  (`loop_judge` reward-shaping component), `trajectory_processing.py`
  (counter aggregation), `sections.py` + `ppo_base_config.yaml` (recipe
  section `generator.loop_judge`: enabled/penalty/max_concurrent/trace_root).
- `lib/verifyit/.../grade_judge.py` — `judge_reply` now surfaces
  `response_message` (provider reasoning) in `JudgeReply.detail` and wraps
  choice/text extraction errors in `GradingInfraError` with full request/
  response detail.
- `docs/dev-guide/skyrl.md` — the "Outcome-gated loop judge" operator
  section.
- `tests/cpu/test_loop_judge.py` — behavior tests: passes/unverified/masked
  never judged; failed flag charges once (both reward schemas) with exact
  judge input persisted; transport/parse/string-flag/off-policy-only leave
  rewards unchanged; eval is diagnostic-only; storage failure blocks
  training; concurrency bounded across simultaneous batches; replay-context
  head/tail policy.

## The experiment

### Hypothesis

Adding `loop_judge.penalty = 1.0` (equal to the static loop penalty) on top of
the .744 static shaping config lowers the loop rate among failed rollouts
and (secondarily) the overall failure rate, without lowering Micro210
task score — because the judge catches semantic looping (repeated reasoning,
rambling) that the static family misses, and the .744 measurement showed
that family flags only 18.7% of failed episodes vs 35.0% unshaped.

### Design — D1 (auditor item i): matched control / treatment arms

Two arms, one treatment factor, matched on everything else:

| arm | config | purpose |
|---|---|---|
| control | .744 static shaping exactly (loop family 512/4096, `loop.penalty` 1.0, `non_termination.penalty` 1.0), NO judge | the static-family baseline at the same steps |
| judge | identical + `generator.loop_judge.enabled = true`, `penalty = 1.0` | the treatment |

Both arms: v2-mix-026 data, .715/.131 consumed settings, v5-sft2100
initializer, 50 steps, INTERACTIVE priority, same seed, same pool, same
evaluation (Micro210 on best-by-val + final).

If the run budget allows only ONE arm, the run is a **combined treatment**
vs the EXISTING .744 run as historical control (same config family, same
steps, same data) and every report of it must say "combined treatment,
historical control" — no matched-pair claim. The default plan is the
matched pair above; the fallback is recorded here so the downgrade is a
decision, not a drift.

### Design — D2 (auditor item ii): penalty combination, floors, no double-charge

Current stacking (as implemented): terminal reward = raw outcome
+ static shaping components + `loop_judge` penalty when flagged. With
`loop.penalty = 1.0` and `loop_judge.penalty = 1.0`, a failed final row
flagged by BOTH the static family and the judge can be charged up to 2.0
total (plus `non_termination.penalty` 1.0 when a timeout is the stop reason).

Decisions to lock before launch:

1. **Reward floor.** Apply a floor of −2.0 per trajectory terminal reward
   (equal to loop 1.0 + judge 1.0, with `non_termination` absorbed): the
   failed-row penalty stack cannot push a reward below −2.0. Rationale:
   RLOO advantages are group-relative; an uncapped stack risks making
   "failed + looping" dominate the group signal and swamping the task
   gradient. The .744 arm ran with loop 1.0 + non_termination 1.0 and an
   implicit 2.0 worst case; the judge arm's worst case is 3.0 without a
   floor. The floor keeps the treatment inside the measured regime of the
   control. IMPLEMENTATION NOTE: this is NOT implemented; it requires a
   `min_reward` clamp in the shaping path or a `loop_judge`-aware floor —
   a design decision the auditor should confirm (see D2.1).
2. **Double-charge semantics.** Keep additive-with-floor rather than
   max(): the two channels detect overlapping but distinct phenomena
   (mechanical tail repetition vs semantic looping). Overlap is measured,
   not assumed: the callback logs `reward_shaping_components.loop_judge`
   and the static `loop` component separately per row (already
   implemented), and the analysis reports the joint distribution
   (both / judge-only / static-only / neither) among failed rows. If
   judge-only flags are ≈0 the judge adds nothing and the run is a null
   result — that is a valid outcome.
3. **`non_termination` interaction.** Unchanged from .744: fires on
   wall-clock/length stop reasons with outcome-gated semantics. The judge
   context sees the true stop reason, so a non-terminating rollout that
   loops is visible to both channels. The floor (1) absorbs the triple
   overlap case.

### Design — D3 (auditor item iii): exact frozen parameters

From `control715.yaml` (the .715 run's consumed config, sha-pinned in the
archive) and the .744 shape1 arm definition
(`experiments/post_training/long_loop/mochi_lr_steps.py`, commit
`3091168a53`):

**Optimizer (canonical ratio):** MuonH matrix weights, AdamH readout,
`adam_lr` separate — the canonical **13:3 ratio**
(`muonh_ratio = 13/3` in `experiments/grug/moe_hero_ep/heuristic.py`).
- Control/treatment arms use the .744 arm protocol: `lr = 3e-5` (MuonH),
  `adam_lr = 6.923076923076923e-6` (= 3e-5 × 3/13).
- `adam_betas (0.9, 0.95)`, `weight_decay 0.0`, `max_grad_norm 0.5`,
  momentum 0.95, nesterov true, `backend_steps 5`, `epsilon 1e-8`,
  `muon_epsilon 1e-8`, `offload_momentum true`,
  `expert_normalization all_experts`.
- Megatron: TP1/PP16/CP4/EP4/ETP1, `dp_reshardable` optimizer sharding,
  `moe_router_replay true`.

**Tokenizer:** `marin-community/marin-tokenizer-tools` @ `3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09`
(the .715 run's pinned revision; `stop_token_ids [128001, 128009]`).

**Initializer:** `v5-sft2100` —
`s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100`
(config sha256 `1a05f3dbaddd2c1aa28064dc0d4140d53d80cf5c25a7c8418b0e013c91b1a43e`,
checkpoint step 2100). NOT #104's 400407.

**Data:** v2-mix-026 pool
`s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-026/pools/2026.11.27.709`
(pool sha256 `52ce81fbcc804e7a9a027bc8d5985b566ca550b431370d231f121c9f08d4cdea`).
Source routes, staleness 3, batch policy rolling, `max_in_flight` 1024, 8
samples/prompt, train batch 64, micro-batch 1/GPU.

**Steps/schedule:** 50 steps, `evaluation_interval` 25, `save_steps` 50,
constant-with-warmup (0 warmup), RLOO-N (`rloo_n`,
`group_advantage_min_size 2`, `rloo_n_filter_zero_reward_groups true`),
`rloo_clamp_all_fail_positive_advantage true` (the .744 addition),
clip 0.2/0.2, TIS off-policy correction, no KL in reward/loss, no entropy
loss, no advantage batch normalize, token-mean loss reduction.

**.744 static shaping (exact values):**
`trajectory_reward_shaping.enabled true`,
`loop.max_period_tokens 512`, `loop.tail_tokens 4096`,
`loop.penalty 1.0` (plus the family defaults: `minimum_occurrences 4`,
`ngram 8`, `ngram_ratio_threshold 0.5`, `ngram_min_tokens 64`,
`near_dup_jaccard 0.8`, `near_dup_window 8`, `near_dup_chain 3`),
`non_termination.penalty 1.0`, `reasoning_span.penalty 0.1` (target
marker), `overlong.penalty_scale 0.0`.

**Hard gate on runtime adoption:** current main's `loop` section carries
the detector family (near-dup chain, periodic, n-gram) as landed by the E4b
work (`benfeuer/mochi-e4b-periodic` → `benfeuer/long-loop-prototype`,
commit `3091168a53`); the .744 run itself was launched from the prototype
branch. The treatment must run from a branch whose `loop` family is
byte-equivalent to the .744 semantics — verified by test, not by copying
the whole prototype. If the family on the launch branch differs, the run
is a combined treatment and must be labeled as such.

**Judge (frozen):** rubric R9+G1 sha256
`23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c`,
model `zai-org/GLM-5.3-Flash`, endpoint-default sampling
(`JudgeSamplingParams()` empty — temperature unset, provider default),
`reasoning_effort low`, `max_completion_tokens 8192`,
`request_timeout 600s`, `transport_attempts 6`, `transport_budget 1800s`,
`parse_attempts 2`, context head/tail 120k/120k at a 480k limit.

### Design — D4 (auditor item iv): judge serving, rate/cost plan, fail-closed gate

**Endpoint:** Together (`https://api.together.xyz/v1`) via
`VERIFYIT_JUDGE_API_KEY`/`VERIFYIT_JUDGE_BASE_URL` job secrets — the same
provider, model and key family the entire #103 program used (the .715/.744
`remote_judge` config also points at Together GLM-5.3-Flash, so no new
dependency). No self-hosted judge (the #103 sweep: self-hosted Gemma failed
every bar; Qwen never served).

**Rate and cost plan (measured basis):** the #103 program ran 26,639 judge
calls totalling 447.9M prompt tokens ≈ **16.8k prompt tokens/call mean**
(~50% of calls carry near the 480k context cap's smaller typical traces;
DEV/TEST contexts were 9–17k mean). A 50-step judge arm has ~452
judge-eligible failed finals per the .744 replay (452 of 970 training
rows), so:

- expected judge calls: ~450–500 per arm (train phase; eval-phase judging
  is diagnostic-only and bounded by eval row counts),
- expected spend: ~8M prompt tokens per arm at the measured mean
  (~$2–6 at Together GLM-5.3-Flash pricing — confirm against the current
  card before launch; the #103 program's whole sweep spent under the
  monitoring cap with the same provider),
- concurrency: `max_concurrent 4` per rollout worker × 16 workers = up to
  64 in-flight calls — well under Together's per-key concurrency for this
  model class; the semaphore is per-worker so the ceiling scales with
  worker count (a misconfiguration risk: record worker count with the
  launch and confirm the provider limit),
- latency: bounded off the training critical path per group (admission
  waits, the worker event loop does not); the #103 measured mean call
  latency was single-digit seconds with `reasoning_effort low`.

**Fail-closed gate (pre-registered):** if the fail-closed rate
(`generate/loop_judge/fail_closed / generate/loop_judge/calls`) exceeds
**5% over any 5-consecutive-step window**, the judge arm is invalid:
judge penalties observed in that window are excluded from analysis, the
run is stopped or the window's data quarantined, and the outcome is
reported as a judge-delivery failure, not a judge-quality result. This
mirrors the #103 fail-closed handling (2.2% on the TEST fire — the
expected operating point is ~0–3%).

Also pre-registered: the online-vs-offline parse-rate check. The online
parser is stricter (all three categories + confidence + evidence). If the
online parse-failure rate exceeds the offline harness's measured 2.2% by
more than 2× on the qualification window, the parse gate is relaxed to
the offline-harness equivalence before the treatment fires (and the change
recorded).

### Monitoring probe (not reward) — scope locked

From the BRIEF §4: pooled hidden states from the trainer's EXISTING logprob
forward pass at 1–3 layers, saved per rollout (a full-response mean plus a
few early windows). No extra forward, no hidden-state dump of the policy
model, no reward/early-stop influence. Labels = judge looping/rambling
flags from the same run. Linear probe fit after the run; AUC/precision/
recall on a genuinely held-out run family (v2-mix-017's .728 arm traces
exist as the candidate family — else mark pending, no within-run split
substitution). This section is design-only until the callback and the RL
run are landed; the probe work must not touch the reward path.

## Qualification sequence (all gates before any GPU launch)

1. CPU checks job (`/benfeuer/mochi-loop-judge-callback-checks-20261202-v1`,
   registered): full lint/type/affected-workspace + the 247-test focused
   suite. Must pass clean.
2. Advisory review of the callback port; findings addressed.
3. Draft PR to marin main (DRAFT, agent-generated, no reviewers, no merge
   without user approval) — callback + wiring + tests + docs.
4. The D2.1 floor decision implemented (or explicitly rejected by the
   auditor) and tested.
5. Recipe binding test: the .744 static shaping values (D3) expressed in
   the launch config, with a test asserting the loop-family constants and
   penalty values match `3091168a53`'s semantics.
6. Storage gate (08a ≥ 15% floor + buffer), trimmed retention (HF best +
   final + final native), INTERACTIVE priority, registered job names.
7. Launch the matched pair (or the labeled combined treatment) — the
   Codex (GPU owner) launches from the merged branch.
8. Post-run: Micro210 best + final; loop incidence vs .715 and .744;
   static/judge flag overlap table; probe fit; archive ALL rollout traces
   + judge traces to private open-athena HF (quota checked first).

## Decision log

- 2026-12-02 — DESIGN.md written per the coordinator directive
  (`0b2209230c2c39de62f9371066f167fd`): design first, no implementation
  beyond the existing Codex port until the auditor signs off. The four
  auditor items are locked as D1 (matched control), D2 (penalty
  combination + floor + overlap measurement), D3 (frozen params: 13:3
  MuonH:Adam ratio, tokenizer, v5-sft2100 initializer, exact .744 penalty
  values), D4 (Together endpoint, measured rate/cost, 5% fail-closed
  gate).
