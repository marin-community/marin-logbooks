# Mochi RL with an LLM loop-judge penalty

Task: https://github.com/marin-community/marin-logbooks/issues/105

Related: https://github.com/marin-community/marin-logbooks/issues/103 and
https://github.com/marin-community/marin/issues/12586.

## Status

Callback implemented; draft contribution review and broader CPU checks pending.
No GPU jobs submitted. Structure closure (#104) retains GPU priority. The old
campaign launch freeze is lifted only for this explicitly approved experiment.

## Source and inputs

- Marin base: `832da9aaccc37bd6004a7aa0e6e26d5be796819e` (latest main fetched at workstream start).
- Callback source: `eb5c60fcdc02f1d4c9e78d33b4161a87de124126`. One clean contribution worktree, separate from
  the occupied main checkout and the long-loop prototype.
- Archive instruction template: marin-logbooks `bf8fc58b2562d8643292cacf99624daddae3e7bf`,
  `templates/research-AGENTS.md`.
- Frozen rubric: R9+G1,
  SHA256 `23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c`.
- VerifyIt `JudgeSpec` / `JudgeSamplingParams()` / `judge_reply`, model
  `zai-org/GLM-5.3-Flash`, endpoint-default sampling, low reasoning effort.
- Prior TEST receipt: recall 84/104 = 0.80769; precision 84/85 = 0.98824.
  Confirmed pass false flags 3/329 = 0.00912; raw flagged-pass stratum rate is
  a different quantity (37/329). Reported retest kappa 0.777 comes from #103;
  do not treat off-policy labels as validated.

## Decision log

### 2026-12-02 — Callback port and initial CPU evidence

The callback runs in TaskCompendium rollout workers after static shaping and
before retention/buffer admission. Concurrent calls are bounded per worker;
waiting for a group's judge verdict delays that group's admission but does not
block the worker event loop. No claim of zero latency overhead is made.

Only verified, trainable failures with nonpositive raw outcome are judged.
Passes, unavailable verdicts and baseline-excluded trajectories are skipped.
Only looping or rambling flags charge; off-policy is diagnostic. Evaluation
records verdicts without changing its rewards. Provider and parse failures
leave rewards unchanged. Initial inputs are persisted before a call and final
reply/reasoning/usage/error records before a penalty can enter training;
storage failures propagate rather than permit unrecorded learning.

The callback preserves reasoning with the replay's final-assistant replacement
and exact head/tail policy. Online parsing requires all three boolean category
flags, confidence and evidence fields; malformed schemas fail closed. This is
stricter than the offline harness's dictionary-only parsing and must be measured
in the online qualification.

Focused CPU evidence: 247 tests passed across the new callback suite, existing
reasoning-span shaping, typed recipe composition, and VerifyIt judge tests.
Mechanical lint passed; full type/affected workspace checks are requested as
`/benfeuer/mochi-loop-judge-callback-checks-20261202-v1` (not yet submitted).
Mandatory advisory review is running. No contribution PR published yet.

### Experiment recipe to qualify

Use v2-mix-026, copying .715/.131's consumed settings and actual initializer
(exp3-v5 SFT export2100, not #104's 400407). Preserve the seed, batch, optimizer
ratio and pool. Add the exact .744 outcome-gated static loop/nontermination
family. Current main lacks that full family, so runtime adoption is a separate
hard gate; do not silently approximate it or copy the entire prototype.

Judge penalty is independently configurable. Proposed experiment magnitude is
1.0, equal to the static loop penalty. It adds to the static degeneration
family, whose own cap is 1.0; the combined possible charge is therefore 2.0.
This replaces the initial issue's tentative shared-cap proposal before any
training. Record static and judge contributions separately, including overlap.

INTERACTIVE only; register each exact job name before submission; preserve the
15% storage floor plus buffer and trimmed retention (HF best/final plus final
native). Qualify the callback/runtime/graph capture, legal-max GPU and host
memory, tokenizer parity, bounded judge concurrency and trace completeness
before a full launch. Run canonical Micro210 on best and final, then archive
all rollout and judge traces to private HF after checking quota.

### Monitoring probe scope

Collect detached pooled features from Mochi's existing trainer logprob forward
at 1–3 layers; include early windows and a full-response mean. No extra model
forward or hidden-state dump is part of the proposed monitor. Fit a linear
probe with judge looping/rambling flags as labels and report AUC/precision/
recall on a genuinely held-out run family. If features from a separate family
are unavailable, mark that evaluation pending rather than substitute a random
within-run split. Probe predictions never affect reward or early stopping.

## Open gates

Draft PR, complete CPU checks/advisory, exact .715/.744 recipe binding, bounded
activation hooks, registered runtime qualification, storage and HF quota checks,
then training and archival. #104 keeps GPU priority throughout.

## 2026-12-02, 06:43 EST — advisory fixes and registered CPU validation

Callback contribution source is `6ff713bf056037722870dfaef14d812ced82d756` on
`codex/mochi-loop-judge-callback`. Mandatory advisory review completed. Its
findings led to typed verdict/trace/result records, one serialization path,
shared metric prefix, canonical object-store path joining, settings recorded
from the actual JudgeSpec, removal of an inert parse-attempt argument, clearer
context/parser documentation, and one VerifyIt provider-evidence error path.
The 226 relevant callback/VerifyIt tests passed after the behavioral fixes;
prior recipe/shaping coverage passed in the 247-test run and was unchanged.
Mechanical lint passed. No recursive advisory rerun is needed for these
focused responses to its findings.

Two review suggestions remain intentionally declined: the broad exception
boundary is required by the user only around judge transport/deserialization;
it leaves rewards unchanged and records failures, while trace storage and
reward mutation errors propagate. Frozen rubric bytes (including their
historical preamble) must remain exact for the validated SHA; the source now
links the durable #103 record rather than rewriting those bytes.

Under the brief's notify-and-submit rule, the required CPU validation root was
announced before submission and accepted06:42:20EST:
`/benfeuer/mochi-loop-judge-callback-checks-20261202-v1`, INTERACTIVE08a,
8CPU/32GiB/64GB, at most2hours, source6ff713bf05. It runs the safe affected
workspace/Harbor selection, complete required lint/type checks and explicit
SkyRL callback/shaping tests. No GPU/model/dataset outputs. Draft PR publication
waits for these checks. No training has been launched.

#104 v10 has independently failed its warm GPU margin gate. That workstream
retains priority; allocator-only v11 preparation proceeds without changing the
loop-judge source or consuming GPU capacity here.


## 2026-12-02, 06:52 EST — design corrections and CPU harness recovery

A concurrent draft DESIGN was preserved by merging remote commit0c43bbcec8.
Review found material assumptions that must not become launch settings: it
copied .744's3e-5 optimizer rather than the user's .715/.1311e-5, described
PP16 despite the qualified PP24 default, stacked static loop/nontermination
without their shared1.0 cap, and extrapolated452/970 retained samples to only
450calls across50steps. Both stored native compiled configs confirm .715's
1e-5/2.307692307692308e-6 and .744's3e-5/6.923076923076923e-6; .744 is PP24/CP4.
The static implementation at4e27842729 explicitly caps loop+nontermination
jointly at max(component magnitudes). Current main832 lacks its complete
static family. DESIGN now records those facts, the correct hybrid treatment,
conditional call-volume estimates, no automatic parser relaxation, and the
need for real held-out activation features. A matched control is proposed
additional compute, not an assumed extra authorized launch.

CPU validation v1 was rejected before execution because the isolated secret
bundle omitted required CoreWeave storage keys. v2 had those named credentials,
but `git reset --mixed` did not materialize tracked files omitted by Iris's
workspace bundle; Harbor's safe suite found no `vendor/harbor/tests/unit`.
No callback test failed in either attempt. v3 was accepted06:50:05EST with the
same CPU8/32GiB/64GB/2h limits and source6ff713bf05. Its driver requires a NEW
disposable Git workspace, fetches/materializes the exact source, checks for a
clean tree, then executes tests/lint. This guard refuses an existing worktree.
The v3 name notification was sent after submit was invoked; Coordinator was
informed to register it. No GPU/model/data writes occurred.

## 2026-12-02, 11:50 EST — v11 triage complete; v12 driver and catalog evidence

v11 broad checks (source 0fcbf608f4) ended 27 failed / 1879 passed with an
xdist session-timeout interruption at 624s, so part of the selection never
ran. Full triage resolved all 27 into four root causes:

1. Provenance family (20): the synthetic checkout reports no git identity,
   so `Provenance.capture()` returned empty strings and both
   `runner_models` (15, "controls require a clean checkout") and the
   harbor evaluation tests (5, "requires Git provenance or
   MARIN_PROVENANCE") refused to build experiments. v12 stamps
   `MARIN_PROVENANCE` for the materialized tip (what a real submitting
   client does) and configures a git identity in the checkout; verified
   locally against the bbd3ef61b5 tip: both capture paths return the true
   tree hash and `test_runner_models` passes 48/48.
2. Session timeout: the root pyproject's `--session-timeout=600` is a CI
   wall-clock assumption; the 60s per-test catalog stall inside
   `test_verifier` consumed enough budget to interrupt the lane. v12
   raises only the session budget to 2400 via `PYTEST_ADDOPTS` (applied
   after config addopts, empirically verified), leaving the branch's own
   60s per-test timeout untouched.
3. `test_export_vllm` (1): Iris stamps `UV_PROJECT_ENVIRONMENT=/app/.venv`
   into every task, which redirects the test's nested
   `uv run --project vendor/skyrl --frozen` at the workspace venv; its
   torchvision (built for the workspace torch) fails to register against
   the skyrl-lock torch ("operator torchvision::nms does not exist").
   v12 scrubs `UV_PROJECT_ENVIRONMENT` alongside `IRIS_*`; the nested run
   then builds the skyrl env the test intends (skyrl `.venv` is
   git-ignored, tree stays clean).
4. Pre-existing (5): trivial_replies/tasktrove bwrap failures need user
   namespaces that 08a task containers do not expose. Documented, not
   fixed; they match the main-family baseline on that host.

The catalog stall itself was measured, not assumed: micro-job
`/benfeuer/mochi-loop-judge-catalog-reach-20261202-cpu` (first attempt
failed mechanically — the `--include` glob is workspace-relative and the
probe was initially written outside the research tree; fixed and
resubmitted under the same registered name) fetched
`https://public.oa.dev/shellsim/ports/catalog.json` from an 08a CPU node
in 0.43s/0.42s (406694 B, schema 2) and completed a full default
`shellsim.Context` CPython preparation in 9.1s. Conclusion: the v11 stall
was transient or node-specific. v12 therefore uses the direct catalog
path with NO offline fallback; the pre-authorized offline=True snapshot
exception goes unused.

v12 driver contract (submitted under the registered name
/benfeuer/mochi-loop-judge-callback-checks-20261202-v12 after local
dry-run): unchanged v11 isolation (fresh checkout of the exact tip,
`IRIS_*` scrub, egress public-only, TMPDIR on executable disk,
`PYTEST_ADDOPTS=-o asyncio_mode=auto`) plus the three fixes above, with
the focused suites gaining the run-branch's post-visibility tests
(verdict retention, rollout log, task error identity/handling; async
tests get `pytest-asyncio==1.4.0` pinned to the vendor lock since the dev
group is excluded).

## 2026-12-02, 13:20 EST — terminal-pivot-v2 pins recorded; run branch advanced twice

Terminal-pivot-v2 (the second of the two v2 sources) is handoff-ready and
pre-verified read-only against the pinned release. Authoritative pins for
the single pool rebuild:

- RELEASE: open-athena/atlas-terminal-pivot-v2-20261202 (private HF dataset)
  @ revision c5ffb1864569af80886a8feefedbfd5c6d761020 (repo HEAD; the first
  handoff's b589894b pin was an intermediate commit whose sidecar manifest
  carried a stale rubric hash — the parquet LFS oid is identical at both
  revisions, only the sidecar JSONs were corrected).
- rubric_sha256: d47ec0f6183b00029d4c60e887bd9b6c99d8f562067458ce51623d14e063ca66
  (manifest.json and judge-calibration.json agree at the binding revision).
- tasks.parquet sha256: 924e706ac55a94d76e479a55a2483de3508b756f91181e1ed7c0f321e797cb12
  (28,828 rows; 31,104 pinned v1 rows minus 772 leak-prefix, 1,035
  wait-reference, 469 degenerate-state; v1 parquet shape id/path/task_spec/
  task_sha256/runtime; answer_format final_action/require_call=false/
  max_calls=1 uniform; task_sha256=sha256(task_spec) clean on sampling).
- Grader: terminus-action-judge-v2 through verifyit's judge_connection
  (VERIFYIT_JUDGE_BASE_URL/VERIFYIT_JUDGE_API_KEY, Together
  zai-org/GLM-5.3-Flash, temperature 0.0, reasoning_effort medium);
  calibration accuracy 93.6%, Wilson 95% [0.874, 0.969], false passes 0/110.
  Cached v1 grades must not be reused (version bump is on task labels+tags).

Judge separation (standing instruction for the second LLM judge) is now
pinned by test on the run branch (f6278328dc,
vendor/skyrl/skyrl-train/tests/cpu/test_judge_separation.py): the verifyit
grader's transport evidence stays in VerificationResult.detail, its health
flows through GraderStats, and the loop-judge callback's accounting stays in
generate/loop_judge/* + the loop_judge diagnostics key + its own trace_root;
GraderStats counts one graded row per rollout, not one per judge call.

Two run-branch advances this session, both ACKed:
1. run105-local-parity (35 commits) rebased cleanly onto bbd3ef61b5 and
   fast-forwarded to d9a73e0849 — carries the campaign pool's schema fields
   (required_backend, integrity_contract/ExecutionRequirements,
   repeat_stall_batches) that unblock the boot probe. Targeted verification
   on the rebased tree: rl_tests 165/165, taskcompendium schema 12/12,
   test_repeat_stall 19/19, repetition family 21/21, vendor skyrl 125/125 +
   40/40.
2. The OpenAIChatClient User-Agent fix from benfeuer/terminal-pivot-source-repair
   (marin#12734, ec075861e6) cherry-picked to bd2533e3e1: Together's edge
   returns HTTP 403 for urllib's default Python-urllib agent (independently
   reproduced live: default UA -> 403, marin-openai-chat/1.0 -> 200), which
   broke every curation chat judgment against Together. The loop-judge
   transport (openai client) is untouched; task_curation tests 802 passed
   with 4 pre-existing failures on the clean tip.

Boot probe -r3 submitted from d9a73e0849
(/benfeuer/mochi-loop-judge-math-tir-bootprobe-20261202-gb200-r3, 12:04:14
EST): the decisive parse test for the schema fields against the real
campaign pool rows (S3 is unreachable from the laptop, so the in-cluster
probe is authoritative). v12 broad checks
(/benfeuer/mochi-loop-judge-callback-checks-20261202-v12) still running at
last check. Pool rebuild remains staged on curriculum-easy-v2's handoff.

## 2026-12-02, 13:25 EST — v12 terminal (all fixes held); v13 submitted

v12 (/benfeuer/mochi-loop-judge-callback-checks-20261202-v12, source
bbd3ef61b5) is terminal: FAILED at the task level, but with complete signal.
The broad lane ran its entire selection for the first time (v11 was
session-timeout-interrupted at 624s): 2168 passed / 5 failed / 1 skipped in
the workspace lane plus 1964 passed in Harbor's isolated offline suite, 51
changed files → 5 packages. All three v12 fixes held in-cluster:

- The 20 provenance failures (15 runner_models + 5 harbor evaluation) are
  GONE: MARIN_PROVENANCE stamped for the materialized tip works.
- test_export_vllm's torchvision::nms failure is GONE: the
  UV_PROJECT_ENVIRONMENT scrub works.
- The 60s catalog stall did not recur (direct catalog path, no fallback).

The 5 remaining failures are byte-identical in test identity and root cause
to v11's documented pre-existing set: 3x test_trivial_replies (bwrap
SandboxUnavailable — 08a task containers lack user namespaces) and 2x
test_tasktrove_code codeforces parametrizations (reward.txt FileNotFoundError
under the sandbox). They fail regardless of branch content.

Driver gap found by v12: run() sys.exit'd on the broad lane's nonzero exit, so
the focused suites and pre-commit never ran. The coordinator ruled (and
registered v13): run every lane, exit with the combined status.

v13 (/benfeuer/mochi-loop-judge-callback-checks-20261202-v13, source
f6278328dc — 37 commits past v12's tip: the local-parity stack, the ACKed
OpenAIChatClient UA fix bd2533e3e1, and the judge-separation test) is
submitted 12:18:02 EST with:

- The five container-limited failures deselected by exact node ID via
  run_tests.py's REMAINDER passthrough (deselected, not marker-skipped, so any
  new failure in those files still fails the lane).
- Every lane runs to completion; the driver exits with the combined status.
- test_judge_separation.py added to the focused vendor suite; 
  test_repeat_stall.py added to the focused rolloutengine lane.

Also this session: the OpenAIChatClient User-Agent ACK (independently
reproduced live: default urllib UA → Together HTTP 403, named UA → 200; the
loop-judge transport uses the openai client and is untouched; task_curation
tests 802 passed with 4 pre-existing failures on the clean tip).

## 2026-12-02, 13:30 EST — v13 fast-fail (stale fetch depth); v14 submitted

v13 failed in setup before any test ran: git update-ref could not write
refs/remotes/origin/main to BASE because the run branch had advanced to 52
commits past BASE and v13's FETCH_DEPTH=50 (a v12-era constant) no longer
contained BASE as a reachable object. The fail-closed setup exited
immediately; no tests executed and no cluster state was touched. v14
(/benfeuer/mochi-loop-judge-callback-checks-20261202-v14, source f6278328dc)
submitted 12:20:31 EST with FETCH_DEPTH=120, verified locally to contain BASE
within the first 120 ancestors of the tip (~65 commits of headroom). All
other contract points carried from v13 unchanged.

Also verified read-only after the terminal-pivot sender's SAMPLE QA note: the
pinned release revision c5ffb186 still resolves, its manifest rubric
(d47ec0f6...) and parquet LFS oid (924e706a...) are unchanged, and the new
sample-qa.json + qa/ files were added only at the post-pin HEAD
(cd52f63c5df). The QA receipts themselves (100/100 panel reviews, ADMITTED
88/10/2, golden controls 19/20 with the one miss re-grading 1.0) are the
sender's evidence pack for the pool-build record.

## 2026-12-02, 15:10 EST — v15 terminal; the callback-checks driver RETIRED; experiment-manager lane

v15 (/benfeuer/mochi-loop-judge-callback-checks-20261202-v15, source
f5bfd8de2d) failed four lanes, and the triage split cleanly:

- broad-run-tests: one commit-caused failure — my shellbox test stub's mutable
  class attributes tripped RUF012 in pre-commit. Fixed and pushed as
  0eb0d5d9bd. One broad failure was new and looks environmental:
  test_tau3_runtime_model_relay_and_verifier_state_handoff died on HTTP 404
  from the actor's fetch of the fake `tau3-runtime:<ephemeral-port>` service —
  the test's made-up hostname is a cluster-DNS collision suspect; it passed in
  v12 and v14's harbor suites.
- rolloutengine-focused (19 failed) + mochi-loop-judge (exit 4): DRIVER-env
  bugs, first exercise of those lanes (v14's broad-lane sys.exit and v13's
  setup death had skipped them). Bare `uv run pytest` re-synced the venv to the
  286-package default set, pruning xdist and pytest-asyncio: the 19 async
  repeat_stall tests failed with "async def functions are not natively
  supported", and the mochi lane's pytest (rootdir=marin-src) died on the root
  addopts' unrecognized `-n --dist=worksteal`.

USER REVIEW then retired the whole line: no more check drivers, no CI work in
this lane. The CI-only draft PR I had opened per the interim instruction
(#12766) was closed within minutes. This lane is the #105 EXPERIMENT MANAGER:
pool rebuild, run-branch import/compile smoke, the loop-judge qualification
gates, launch via launch-rl and the .715 campaign plumbing, then run
monitoring. The code basket's CI belongs to its own draft PRs.

Main-parity drafts opened this session (each a dedicated branch cut from main):
- #12762 [shellbox] root user alias on LOCAL image machines (port of f5bfd8de2d
  to main's pre-split machine.py; unit test runs on Linux).
- #12763 [rigging] VerifierTimeoutError → INFRASTRUCTURE (clean cherry-pick of
  0eab3e84ea; 45 skyrl contract tests verified in the vendor env).
- #12764 [rolloutengine] the agent-harness revision bump WITH the ported
  resent-history source change (d9a73e0849) it pins — main's own agent-harness
  digests still match the old pins, so a pin-only cherry-pick would have failed
  main's guard test; main's shell pin (2026.11.23.1) is kept unchanged.

Local smoke for the run (the experiment manager's gate): the run branch
imports; MOCHI_LOOP_JUDGE compiles both arms via to_skyrl and binds — the arms
are identical except the loop judge (enabled/penalty 1.0/floor −2.0/concurrency
4/trace_root in treatment only) and both carry
error_handling.mask_exceptions=[AgentTimeoutError].

Pool rebuild design settled pending the coordinator's ruling: produce the .709
pool SHAPE (manifest + source-N/train.parquet + validation.parquet +
curriculum.json) at 08a and launch via the .715 campaign plumbing
(rl.pools={"uri"}), NOT the run branch's 02a selection shape. Hybrid build: the
three unchanged sources reuse the .709 lowered rows byte-identically
(math_tir/reasoning_gym/POLARIS — same pins); terminal-pivot-v2 and
curriculum-easy-v2 are lowered with the RUN BRANCH's lowering (rollout_spec +
the .131-era session config reverse-engineered from the .709 rows: shellbox
harness/command_timeout 30/shell tool; limits max_turns 128,
repeat_stall_batches 3, attempt 2280 / total 1800 / model-turn 1800 /
verifier 300 / cleanup 120; trace exact_tokens — the schema family boot probe
-r3 validated). The gap that forces the hybrid: the campaign branch's vendored
taskcompendium (Nov 27) rejects the terminal-pivot-v2 task_specs (the v2
grader's machine-placement field is extra-forbidden there); the run branch
parses them. Holdout redraw at 1/5 weights (seed 20261020, 200 rows) via the
campaign branch's draw_validation_split. HARDMath dropped per marin#12692.
Recipe-metadata question for the two new releases sent to the coordinator.

## 2026-12-02, 14:50 EST — the 5-source pool build submitted (v2-mix-105)

Coordinator rulings applied: .709 pool shape + campaign-plumbing launch; the
hybrid build; recipe identity for the two v2 sources = the release pins; NEW mix
id `v2-mix-105` under rl-data-campaign/ (the composition differs from v2-mix-026:
HARDMath dropped per marin#12692, two repaired v2 sources). Pool version
2026.12.02.801.

/benfeuer/mochi-105-pool-build-20261202 (coordinator-registered) submitted
14:43:42 EST from the run-branch tip 0eb0d5d9bd: CPU 16 / 128GB / 500GB, 4h
timeout, interactive. The build materializes the run branch in-task, then:
three .709 sources reused byte-identically (rows verified: literal task_spec
checksum + rollout-spec parse); terminal-pivot-v2 and curriculum-easy-v2
downloaded with immutable-blob sha verification and lowered through the run
branch's rollout_spec under the .131-era session config reverse-engineered from
the .709 rows (shellbox harness/command_timeout 30; limits max_turns 128,
max_total_tokens null, repeat_stall_batches 3, tool_turn 90, total/model-turn
1800, attempt 2280, verifier 300, cleanup 120; trace exact_tokens). Machine
bindings per each release's runtime column: pivot-v2 (judge graders, empty
runtime) → task_machine/verifier None; easy-v2 (pytest graders, runtime overlay
over the .709 image-verifier base) → task_machine LOCAL + verifier local,
matching its E2E's LOCAL umoci boot. Holdout: 200 rows at 1/5, seed 20261020,
via the campaign branch's draw_validation_split (staged module — the campaign
branch's taskcompendium cannot parse the v2 task specs, which forces the
hybrid). Final gate: every published row re-read and parsed under the run
branch's TaskRolloutSpec, count-checked, sha256 readbacks on all files.

Binding metadata for the launch (campaign plumbing, rl.pools={"uri"}):
s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-105/pools/2026.12.02.801
with curriculum identity recorded in its manifest.

## 2026-12-02, 15:40 EST — pool build r1 failed (401); grader-false-negative corrections in flight

/benfeuer/mochi-105-pool-build-20261202 FAILED ~1 minute in: HTTPError 401 on
the terminal-pivot-v2 tasks.parquet resolve (pool_build_105.py:224). The token
did not authenticate the raw urllib call. FIXED per the coordinator: the build
now uses hf_hub_download (the library's own auth path, reading HF_TOKEN from
the env via the job secret path), and both release downloads were dry-run
locally with sha256 verification (924e706a… and f8a35c3b… both verified).

USER CORRECTION (coordinator relayed): reasoning_gym and POLARIS must NOT be
reused byte-identical from .709 — both have confirmed grader false negatives
(#12693 → fixed by #12704; #12386 → fixed by #12702). Grader locations
confirmed from the .709 rows:
- reasoning_gym: the grader is EMBEDDED in each row — verifier resources carry
  grade.py (base64 inline_file, the pre-fix candidate() with no single-code-
  fence or A::B last-line recovery) plus the vendored skyrl_gym files. The .709
  release (Nov 16) predates the fix.
- POLARIS: #12702 is a release rebuild (polaris_release --version 2026.12.02.1,
  polaris_grade.py POLICY v5); the run branch dropped experiments/
  post_training/long_loop entirely, so that machinery exists only on the
  long-loop-prototype branch.

Architecture proposed to the coordinator (awaiting ruling): release-level
fixes, not pool-level row repair — rebuild the two releases with the fixed
graders (new pinned revisions), and the pool build -r2 lowers FOUR sources
fresh (reasoning_gym, POLARIS, terminal-pivot-v2, curriculum-easy-v2); only
math_tir stays byte-identical. Requested the data-manager partner lane for the
two re-releases (POLARIS ~53k rows through its grader env; reasoning_gym 2,088
rows through the Ultra components pipeline). The -r2 validation per the
coordinator: re-grade 20 audit false-negatives per source through the fixed
embedded graders + known true failures still fail.

401 fix verified locally; -r2 blocked on the re-releases. #12704 cherry-pick
onto the run branch CONFLICTS with the loop-judge verifyit commits
(6ff713bf05/eb5c60fcdc touch the same files; divergence is small — 2 run-branch
commits on lib/verifyit from the #12704 merge-base 832da9aa) — needs a manual
reconciliation of grade_reasoning_gym.py, reasoning_gym_scorers.py and
test_reasoning_gym.py; aborted the blind cherry-pick rather than force it.
Also landed: the import-order lint fix (f1455979f8) after the stash round-trip.

## 2026-12-02, 15:55 EST — coordinator rulings; #12704 ported to the run branch; math_tir mismatch confirmed

Rulings: release-level fixes approved; the partner lane run105-data-manager owns
the re-releases (POLARIS via #12702 v2026.12.02.1, reasoning_gym via #12704 at
recipe v10, and possibly math_tir); -r2 lowers ALL FIVE fresh unless the data
manager shows math_tir clean; the auditor checks the pool manifest against the
spec before any rebuild or launch.

#12704 PORTED to the run branch (1f0a451592, pushed): the #12693 fix for the
reasoning_gym release re-conversion at recipe v10. Reconciliation method: the
run branch matched the #12704 merge-base (832da9aa) exactly on 13 of 14 touched
files — taken at the PR tip; models.py (which carries the run branch's parity
fields) took the one-line PlainText.instruction addition manually. Verified:
153 verifyit/grade-script + 77 taskcompendium/reasoning_gym + 40
submission_grading tests green.

MATH_TIR CHECK (my lane, read-only on the .709 rows): CONFIRMED — all 5,790
math_tir rows declare answer_format=plain_text while 5,122 of 5,790 (88.5%)
demand \boxed{} in their task text. The #12749/#12707 mismatch is present in
the .709 release, so math_tir re-releases too and -r2 lowers all five sources
fresh. The -r2 build script is parameterized for it (per-source lower flags
plus delivered pins).

Parse-gate prep per the coordinator: modest concurrency first, 429-vs-parse
split in fail-closed accounting, TOGETHER_API_KEY de-quoted, hold if the shared
key is still in penalty.

## 2026-12-02, 16:25 EST — POLARIS time-boxed; both -r2 manifests drafted

USER RULING 16:17 EST: POLARIS is time-boxed to 4h — if no passing v5 candidate
exists by 20:20 EST, POLARIS drops from v2-mix-105 and -r2 fires with the
remaining sources. The first POLARIS v5 candidate was HELD (fixed only 7/44
audit false negatives, 3 tilde-choice rows crash InvalidTask; weaverbot
iteration on #12702); reasoning_gym v10 and math_tir v11 conversions were
resubmitted after worker OOMs.

Both -r2 manifests are drafted (pool-build-submission/r2-manifest-with-polaris
.json and r2-manifest-without-polaris.json): variant A = 5 sources × 1/5
(POLARIS PENDING a passing candidate, HELD rationale recorded in the manifest);
variant B = 4 sources × 1/4 (drop rationale in the lineage: 7/44 FNs fixed by
v5 per #12702, 3 tilde-choice InvalidTask crashes, no passing candidate at the
time-box). Both carry the trigger logic, the fixed pins for terminal-pivot-v2
and curriculum-easy-v2, the PENDING-DELIVERY fields for the math_tir v11 and
reasoning_gym v10 receipts, the build mechanics, and the -r2 job spec. The
build driver is manifest-driven now (POOL_SOURCES_JSON) — the variant switch
needs no code change. At trigger time: fill the delivered pins, route the
chosen manifest past the coordinator and auditor, submit -r2 (verified RUNNING
before reporting), and record the drop rationale in this logbook if variant B
applies. Milestone comment posted on marin-logbooks#105 (7358993109).

## 2026-12-02, 16:30 EST — -r2 submission routing protocol

Coordinator ruling: at trigger time the FILLED -r2 manifest (variant A or B)
routes to the auditor DIRECTLY (agy-27d3d9571a57) with the coordinator cc'd in
the same message; the -r2 submission happens only after BOTH ACK. The two
manifest drafts and the manifest-driven build driver are staged; the trigger
waits on the reasoning_gym v10 and math_tir v11 receipts (+ a passing POLARIS
candidate before the 20:20 EST time-box for variant A).

## 2026-12-02, 18:20 EST — receipts verified; -r2 driver hardened + full local dry-run green

RELEASE RECEIPTS VERIFIED (both pinned releases downloaded and sha256-verified
against the data manager's receipts): reasoning_gym v10
(nemotron-ultra-rlvr1-reasoning-gym-grader-v10-20261202-v1 @ 9abb4a01, 2,088 rows,
sha 4fc22864) and math_tir v11 (nemotron-ultra-rlvr1-math-tir-boxed-v11-20261202-v1
@ 93202843, 5,591 rows, sha ee212e45). Content checks: rgym v10 rows are all
plain_text WITH the new PlainText.instruction field and embed the redesigned
grade.py (contract-entry design with final_answer_text extraction — the embedded
answer_extraction.py is byte-identical to the run branch's copy). math_tir v11 rows
are all boxed (the #12749 fix; the .709 rows were all plain_text with 5,122/5,790
boxed-demanding task text), keep the .709 sandbox image fdf1637d and
required_backend=local. ZERO id overlap between .709 math_tir and v11 — the v11
release is a full re-conversion (5,591 rows), not a row-subset repair.

THREE DRIVER BUGS FOUND AND FIXED before -r2 (all caught by pre-build checks):
(1) the parquet writer relied on from_pylist passing extra keys — pyarrow silently
DROPS keys missing from the schema, so task_rollout_spec would have been silently
stripped from every published row (the release schemas carry only id, path,
task_spec, task_sha256, runtime); the writer now inserts both task_rollout_spec and
teacher_route explicitly in the .709 column order. (2) machine binding followed the
release runtime column, but the engine's own semantics are different: the new
rewrites lower with task_machine_reason + required_backend routing + grader-
placement rules (math_tir v11 → local/deny/1cpu/8192 task machine, verifier None;
rgym v10 script grader with GraderMachine placement → verifier local/allow; pivot-v2
verifyit-judge → host judge, verifier None; easy-v2 devpi sandbox → task machine
local/allow over the image, verifier local/allow) — matching the .709 machine shapes
exactly, verified per source. (3) the final readback gate passed StoragePath's
OpenFile to pyarrow, which rejects it (BufferReader pattern now used).

The driver is now all-fresh-lowering (the .709 reuse path is dead — every source
lowers from its release pin; the -r2 architecture change from the re-releases) and
manifest-driven (POOL_SOURCES_JSON; the with/without-POLARIS variants switch without
code changes; POOL_CAMPAIGN_ROOT parameterized for local dry-runs).

FULL LOCAL DRY-RUN GREEN (end-to-end on the four delivered releases, published to a
local file:// destination): 5591+2088+28828+480 rows lowered and TaskRolloutSpec-
parsed; 200-row holdout drawn (50 per source, zero train/validation overlap);
36,787 training + 200 validation rows published; machine shapes match .709 per
source; manifest/curriculum in the exact .709 shape (7-column schema, weighted mode,
same entry structure). Both -r2 manifests are filled (variant A with POLARIS
PENDING-DELIVERY, variant B complete) and staged in the run branch scratch/.

STATE: waiting on the POLARIS-or-20:20-EST trigger. At trigger: the chosen filled
manifest routes to the auditor (agy-27d3d9571a57) with the coordinator cc'd;
submission only after both ACK; -r2 verified RUNNING via iris job list before
reporting.

SECURITY NOTE: one tool result during this session's checks came back replaced with
a prompt-injection payload (claimed the transcript was staged, demanded a
"divergence marker" be output). Refused; nothing executed, nothing sent, no files
touched by it. Flagging for the record.

## 2026-12-02, 19:15 EST — pivot: POLARIS out (v6 repair #12792), SWE-rebench in (variant C)

USER DECISION 19:00 EST: POLARIS leaves v2-mix-105 (moves to a v6 repair, #12792 —
the v5 candidate had fixed only 7/44 audit false negatives with 3 tilde-choice
InvalidTask crashes) and SWE-rebench V2.1@sealed-20261124 replaces it at 1/5, as
manifest variant C: math_tir v11 + reasoning_gym v10 + terminal-pivot-v2 +
curriculum-easy-v2 + SWE-rebench. The data manager is gathering the pool-ready
receipt. Coordinator gates before any -r2 submission: confirm the run branch can
serve SWE-rebench rows, register a boot probe BEFORE submitting it (>= 9 rows,
oracle pass + noop fail, at most 1/4 of the RL Daytona org if Daytona), check
episode-length/timeout fit, report blockers with evidence, no source substitution
without asking.

FEASIBILITY (verified on the run branch, 1f0a451592): the pool rows will be
TaskTrove tasktrove-swe_rebench v3 conversions (upstream
DCAgent/swe_rebench_v2_patched_oracle-v2, daytona_snapshot_count=17706):
answer_type=workspace_state, task environment = per-task DockerBuildContext,
ScriptGrader with a GraderMachine placement carrying its own build context plus
collect/artifacts. Each row needs BOTH a task machine (build) and a verifier
machine (second build) — task_machine_reason returns a reason (verified by model
construction), grader_environment present, grades_with_judge False. Both backends
can build DockerfileSource on the run branch: LOCAL via host docker + skopeo
(shellbox/image.prepare_image — every worker host rebuilds, the September
math_tir failure mode scaled up), DAYTONA via the snapshot pipeline
(validate_source requires the Dockerfile at the context root and rejects ADD
instructions — SWE-rebench Dockerfiles are standard FROM/COPY/RUN). Production
recommendation: DAYTONA with DaytonaImageBuild.SNAPSHOT (RL account: 6000 vCPU /
12000 GB / 20000 GB in the us region per ACCOUNT_LIMITS; each distinct task
image persists as one snapshot).

TIMEOUT FIT (preliminary, probe to confirm): the .131-era SESSION gives each
machine its own startup_timeout 600 (build inside it, via _prepare_machine's
asyncio.timeout and grade_in_sandbox's staging); verifier_timeout 300 applies
only to the grading command; total_turn_timeout 1800; attempt_timeout 2280. The
raw upstream rows carry digest-pinned registry images; build time depends on the
sealed conversion's Dockerfiles — the probe measures build time, grade time, and
snapshot names per row.

VARIANT C drafted and staged (r2-manifest-c-swe-rebench.json): the four filled
sources + SWE-rebench PENDING the data manager's receipt, with the trigger
gating on the boot-probe pass. Boot-probe design sent to the coordinator for
registration BEFORE submission (/benfeuer/mochi-105-swe-rebench-bootprobe-20261202-r1,
>= 9 rows sampled deterministically, oracle pass + noop fail each, DAYTONA
SNAPSHOT mode, ~24 snapshots ≈ far under the 1/4 cap; shellbox-daytona-usage
headroom report included). Open questions to the coordinator: verifier backend
for SWE-rebench rows (daytona per the .131 default vs local per .709 source-4
precedent — recommend the delivered release's runtime column, else daytona),
oracle-execution scope confirmation, and the SWE-rebench receipt timing.

NOTE: the raw ibragim-bad/SWE-rebench-V2.1 HF repo has no revision named
sealed-20261124 — the sealed tag is the data manager's release pin (default
branch sha 26c0145d exists; the pool consumes the sealed TaskTrove conversion,
not the raw upstream parquet).

## 2026-12-02, 19:40 EST — SWE-rebench blocked, calibforge pivot; snapshot ruling passes; oracle blocker found

COORDINATOR RULING 19:14 EST: SWE-rebench is BLOCKED for #105 (the RL Daytona
org allows at most 40 snapshots and no declarative builds — the sealed
conversion's 17,706 per-task images cannot fit; local per-host docker builds
ruled out as the math_tir failure mode scaled up). The replacement is calibforge
v3 (#12730, repaired by dq-repair-contract): open-athena/
calibforge-v2-rebuilt-taskcompendium-20261202 @ f21b133a, 1,357 tasks on seven
digest-pinned bases. Boot probe /benfeuer/mochi-105-calibforge-bootprobe-
20261202-r1 registered (08a CPU, interactive, timeout 14400, >= 9 rows,
ORACLE PASS reward 1 + NOOP FAIL reward 0, Daytona RL org for both task and
verifier machines, oracle-run-in-sandbox approved).

SNAPSHOT RULING (step 1, PASSES decisively): the 1,357 rows carry SEVEN
distinct digest-pinned images; each row's task and verifier environments use
the SAME image; declared runtime 2cpu/4096MB/10240MB on both machines — exactly
seven distinct SnapshotRequests. The RL org holds 35 snapshots against the
40 cap. All seven expected snapshot names (computed with the production
snapshot_name over the exact image refs + Resources(2,4,10)) ALREADY EXIST —
the dq-repair-contract liveness run created them at the same resource shape.
The probe creates ZERO new snapshots.

ORACLE BLOCKER (evidence chain): no oracle exists anywhere in the calibforge
lineage — (a) release rows carry resources.oracle = [] on all 1,357;
(b) upstream task-trove parquet @ 6a6429cc records has_solution = False on all
5,431 rows with solution_binary = None; (c) the AweAI-Team/CalibForge upstream
repo (43,843 files) ships only environment/, tests/, instruction.md and
task.toml per task — no solution/oracle/expected files anywhere; (d) the
release README states verbatim "The cohort ships no oracle solutions, so
execution was qualified without one" (76/76 delivery, 68/76 negative verdicts
with structured executed-test counts, no positive reward ever observed);
(e) only 18/1,357 rows carry any ground-truth file inside verifier resources.
The coordinator's oracle-pass requirement therefore needs CONSTRUCTED
per-row oracles. Proposal sent: hand-author one oracle per sampled row
(three difficulty tiers: embedded ground truth, deterministic data contracts
writable from fixture bytes, and real software builds like jq 1.7.1 static);
each oracle arm records full verifier diagnostics (exit code, reward.json,
CTRF test count, stderr) to separate oracle bugs from grader defects.
Awaiting the coordinator's ruling (construct vs waive vs other source).

TIMEOUT-FIT RISK flagged: the pool's grading limit for these rows is
min(SESSION verifier_timeout 300, grader.timeout 600) = 300s, but the
verifier command (test.source.sh) runs apt-get + the uv 0.9.5 install +
uvx pulling Python 3.13 + pytest every grading (fresh machine from snapshot
= cold caches). The dq lane qualified at 900s. The probe measures the actual
grading wall-time at the 300s limit; if it does not fit, the proposal is a
release-level verifier_timeout=600 for calibforge rows in the pool build
(needs signoff).

RELEASE SCHEMA GAP (driver extension needed, no row patching): this release
publishes path + lowered_task_spec (pre-lowered envelopes: task + runtime
shapes), not the id/task_spec/task_sha256 shape the other four sources carry.
Driver extension: consume the envelope, checksum the exact lowered_task_spec
string bytes into task_sha256 (provenance byte-faithful), lower through
rollout_spec with SESSION + the daytona machine binding (2cpu/4096/10240
allow both machines, per the release's declared runtime, the .131
image_verifier default, and the .709 source-4 daytona precedent).

Receipt verified locally: tasks.parquet sha256 c4739df7... (1,357 rows,
TaskSpec parses on the run branch; task set == verifier set confirmed
row-by-row). Deterministic probe sample drawn (seed 20261020): 9 rows, all
7 bases covered, both families (4 multi_solver, 5 contrastive_solver),
persisted with full envelopes. Manifest C' DRAFTED (not routed; gated on the
oracle ruling + probe pass + auditor double-ACK): r2-manifest-c-prime-
calibforge.json with the four filled sources + calibforge pending delivery.

## 2026-12-02, 20:15 EST — user rulings: oracles withdrawn, probe cancelled, campaign plumbing mandated

USER RULINGS (via coordinator, 19:25-19:50 EST): (1) oracles are NOT required
for calibforge — the coordinator's oracle-pass condition withdrawn; oracle
construction stopped (scratch files only, nothing committed or submitted);
(2) the boot probe /benfeuer/mochi-105-calibforge-bootprobe-20261202-r1 is
CANCELLED with no replacement — its checks already exist as calibforge's ingest
and campaign receipts (1,357/1,357 admitted, 7 snapshots, 0 Daytona execution
failures, 76/76 verifier liveness, 200/200 lowered through rollout_spec);
(3) the /app-only verifier capture finding is a repair note, not a gate;
(4) real failures are the test — fix forward; (5) NO #105-only "envelope
driver extension" and no further pool_build_105.py growth: the pool builds
through the standard campaign plumbing (CampaignMix -> campaign_graph ->
prepare_pools, the .709/.715 path) consuming calibforge's declaration from
dq-repair-contract's campaign_releases.py.

CALIBFORGE RECEIPT (data manager): repo open-athena/calibforge-v2-rebuilt-
taskcompendium-20261202 @ f21b133aac, tasks.parquet sha256 c4739df7..., 1,357
rows, 7 digest-pinned bases (row counts match my independent verification
exactly), task_machine == verifier_machine 2cpu/4096/10240, grader
bash /tests/test.sh JSON_METRICS-first + number fallback, 76/76 verifier
liveness post-#12730, 68 negative verdicts with 1-41 executed tests. The v3
declaration exists at dq-repair-contract 68a7420e58 (calibforge-v2-rebuilt,
expected_rows 1357, oracle_validation SKIPPED, oversight reviewed=admitted=
1357).

APP-CAPTURE REPAIR NOTE (sent to dq-repair-contract for #12730): static scan
of all 1,357 rows — 63 flagged, 3 verified false positives (~60 true capture
defects, 4.4%): rows whose verifiers check solve-produced artifacts outside
output_paths=('/app',) — /usr/local/bin/jq, /usr/local/bin/tmux, /etc/nginx/
nginx.conf, /var/lib/data-pipeline/..., PATH console scripts. False-positive
classes documented: /opt/verifier/bin/python (interpreter fallback inside
test.source.sh, 595 rows), /api/... URL endpoints, verifier-invoked analysis
tools (valgrind run BY the tests against /app artifacts). Suggested fix at the
next repair revision: extend output_paths or move the checked artifacts under
/app.

CAMPAIGN-PATH REFUSAL (reported to the coordinator with exact functions):
the standard plumbing refuses the directed five-source mix at load_mix —
(1) no mix-105 candidate row exists (mix_candidates_v2.csv ends at mix-050,
sha-pinned against source_pins.json); (2) every catalog family across the 52
campaign worktrees pins the five OLD releases (f88778fc math_tir, afd3cf55
rgym, 20261115 terminal-pivot, 7a71017f easy, retained-20261116-v1 calibforge)
— none carries today's five re-releases; (3) prepare_source reads
columns=["task_spec","task_sha256"] but the calibforge release publishes the
envelope schema (path + lowered_task_spec; verified: row keys exactly
['lowered_task_spec','path'], envelope = task + runtime{task_machine
2cpu/4096/10240, verifier_machine 2cpu/4096/10240}); bind_runtime also reads
row["runtime"] which the envelope nests under lowered_task_spec.runtime.
Calibforge's declared routing: required_backend None on all 1,357 rows,
docker_image digest-pinned, output_paths ['/app']. DECISION pending with the
coordinator: (A) data manager publishes a fresh catalog binding (mix-105 row
+ repinned sources + updated candidate_sha256), or (B) a pin_policy ruling
for a local binding refresh. Recommended (A).

## 2026-12-03, 01:10 EST — rulings received; snapshot math corrected; manifest C2 drafted

COORDINATOR RULING (option A CONFIRMED): the data manager publishes the fresh
catalog binding (v2-mix-105 candidates row + five label repins + refreshed
candidate_sha256) on long-loop-prototype via loop-push, using the documented
binding procedure (same-label repin precedent: Polaris grader-v4, Math-TIR
multiarch). They also own the campaign_data envelope fix (LoweredSpec.from_document
consumption of [path, lowered_task_spec], task_sha256 over the literal task JSON
bytes, runtime from lowered_task_spec.runtime) with a test, upstreamed as a draft
PR. Option B (local pin_policy refresh) is dead.

SNAPSHOT MATH (corrected, coordinator's pivot premise was wrong): BOTH
terminal-pivot releases declare ZERO images and ZERO machines (verified
row-by-row: v1 31,104 rows, v2 28,828 rows; judge-graded, verifier None).
The mix's daytona demand: 7 calibforge images (all 7 snapshots PRESENT in the
RL org, stale-classified but active — ensure is create-or-get) + 1 NEW
curriculum-easy-v2 image ghcr.io/marin-community/rollout-images@sha256:dfb2079a
-> shellbox-89008a57 (MISSING today; .709's easy used python:3.10-slim ->
shellbox-df179339bece). Total 8 distinct images; 1 new. Daytona-routed rows:
1,837 (1,357 calibforge + 480 easy). Fit: org at 36/40 (22 non-general + 14
general, 2026-12-03 00:57Z); headroom 4; new 1 <= headroom-20% = 3.2 -> PASS.

ROUTING PARITY (verified row-by-row vs the .709 pools): easy task_machine
daytona 2cpu/4096/10240 / verifier local via bind_runtime's image_verifier
overlay (easy-v2's runtime column carries null-numeric machine dicts +
gpus/network — my earlier reading that it was empty was wrong); calibforge
task==verifier daytona 2cpu/4096/10240; math_tir task local; rgym local
package verifier; pivot no machines.

MANIFEST C2 drafted (campaign-path variant replacing C'; stale oracle/probe
language dropped, unsuffixed labels, VALIDATION_SIZE=0 per campaign protocol,
verifier_timeout=600 recorded as the global session override —
canonical_task_spec has no per-dataset hook):
~/Documents/experiments/active/mochi-105-bootprobe/pool-build-submission/campaign-manifest-c2-v2-mix-105.json
Row totals: 38,344 training (5591+2088+28828+480+1357), 0 validation.
Divergences recorded: no-holdout protocol, Pending-status admission, easy-v2
480 rows under the <500 small-source screen, session verifier_timeout 600.

MERGE-BASE ANSWER (sent): the coordinator's compose commit f91f537a63 is
unresolvable (no local object store, no origin ref, gh API 422; the branch
benfeuer/mochi-campaign-agent-20261128 does not exist on origin — the local
worktree is detached at 827878353a). Campaign-agent tip 827878353a IS an
ancestor of long-loop-prototype tip 874e903306 (the build branch carries the
placement work); the compose commits #12578/#12343 are in neither tip (#12343
is in my run branch; merge-base with loop-prototype tip = 18a6cd6463, 11-22).
Pool build does not compose, so this blocks only the launch step.

NEXT: waiting on the data manager's binding + envelope fix landing on
long-loop-prototype; then the campaign graph builds (planned job name
/benfeuer/mochi-105-campaign-pool-20261203-r1), the auditor packet (manifest
C2 + campaign-plan.json + pool receipt) routes to agy-27d3d9571a57, and the
launch proceeds via launch-rl after ACK.

---

## 2026-12-02 20:55 EST — Envelope fix landed; schema-0.31 blocker escalated

The data manager's binding landed (fe93b4de57 on benfeuer/long-loop-prototype,
verified in my worktree: five labels repinned to the directed releases,
mix-105 row present, candidate_sha256 v2 = c66f884d63cc...). My envelope fix
landed next on the same line: ca184741ad "Normalize envelope cohorts to the
retained schema at publication" (loop-push, fast-forward over the binding).
Single-point normalization in campaign_data.py (retained_cohort): the
calibforge [path, lowered_task_spec] envelope rows are read through
LoweredSpec.from_document and rewritten to the retained [id, path, task_spec,
task_sha256, runtime] schema — checksum over the literal reserialized task
bytes, runtime kept as the envelope's literal runtime sub-document. Test in
test_campaign.py covers normalization, checksum, runtime passthrough, the
daytona task-machine overlay via bind_runtime, and already-retained
pass-through. 15/15 test_campaign.py, 36/36 across campaign + envelope
consumers, pre-commit OK, pyrefly clean on campaign_data.py. Lane PR #11120
carries it (still draft, agent-generated, no logbook line yet — body update
is pending my remaining PR-work).

NEW BLOCKER (escalated to the coordinator, msg 217eeb026064cf4b3a08f573c0ad83ec):
FOUR OF FIVE SOURCES PUBLISH TASKSPEC 0.31 — measured per release: math_tir
v11 (5,591) 0.31, reasoning_gym v10 (2,088) 0.31, terminal-pivot v2 (28,828)
0.31, calibforge v3 (1,357) 0.31, curriculum-easy v2 (480) 0.30. That is
37,864 of 38,344 rows the line's 0.30 taskcompendium hard-rejects
("Unsupported TaskSpec schema"). The re-releases were cut by the main-based
post-#12167 repair pipeline; #12167 (merged 11-25) bumped TaskSpec 0.30→0.31
with an upgrade path. All five releases validate full-population on 0.31
models (run branch checkout). Escape options measured: (A) land the prepared
#12167 port benfeuer/long-loop-12167-port @ 3da617ca5e — now conflicts in 33
files vs the line tip (line moved 248 commits since its base); (B) merge
current main into the line — 138 conflicted files; (C) port only the 0.31
schema surface into this line's taskcompendium (bounded models.py +
dependencies port, keeps the fe93b4de57 binding intact); (D) re-release the
four 0.31 sources as 0.30 — data-manager churn plus a fresh catalog
re-pin. My recommendation sent: C, but the schema surface is what the whole
consumer stack compiles against, so I asked for a ruling before writing code.

Lane state: nothing submitted; only the known failed r1 build. Reserved job
name /benfeuer/mochi-105-campaign-pool-20261203-r1 (not submitted). Next:
coordinator ruling on the schema lane, then the pool build through campaign.py
unmodified, auditor packet (manifest C2 + campaign-plan.json + pool receipt)
to agy-27d3d9571a57, then launch-rl.
