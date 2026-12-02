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
