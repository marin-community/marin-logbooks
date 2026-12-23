# agentic-runner — status

Lane 5 of the seed-task rollout program (#155). Owes: agentic shards in all three regions on Daytona,
quota adherence, idle-sandbox purge, shard ledger.

## Current phase (coordinator 01:30 EST 12/23): both harnesses, pool v3, all eight teachers

The three blockers this lane reported are all resolved for dispatch:
- **OpenCode harness** — #13790 is merged into this lane's run branch, so the 1,920 opencode shards run.
- **Mistral Pi reasoning-effort** — #13791 is merged; the teacher's identity now names `thinking_format:
  openai` with `thinking: max`, so Pi sends top-level `reasoning_effort` instead of chat-template kwargs.
- **Pool v3** — `seed_tasks.filtered.v3.parquet` repairs the staged setup paths (FACET 6,019, toolscale
  4,048, ProgramGym 115, WebUniverse handled separately). Rows still waiting on digest-pinned images stay
  held (13,704 of them).

Merged into `benfeuer/agentic-runner` (no conflicts): `origin/benfeuer/seed-opencode` (#13790),
`origin/benfeuer/seed-mistral-pi` (#13791) and their `seed_case` wiring from
`origin/benfeuer/seed-harness-run`, plus the current `origin/benfeuer/rollout-driver` head (#13782 with
evidence packing). `lib/rolloutengine/tests/test_opencode.py` passes (10 tests); `test_pi.py`'s eight local
failures are macOS `chown --reference`/`chmod --` and a host `pi` binary, which do not exist on BSD.

Manifest from pool v3 (`/benfeuer/seed-agentic-manifest-v3`): **3,150 shards, 1,718,016 tasks, 214,752 per
teacher**, split almost exactly in half between the two harnesses (196-199 pi and 195-196 opencode per
teacher). 35,913 task keys are held, of which 13,704 wait on images.

Fleet: **22 streams**, with Mistral's three back in. All of them run on the **RL account** for now (752
sandboxes, 3,008 vCPU, our half of its 6,000) because the DATA account has no free vCPU at all: 505
sandboxes holding 1,983 of its 2,000 vCPU, most of them orphaned by the two restarts at 04:19 and 04:30 UTC.
A killed runner leaves its sandboxes behind, the provider keeps their activity timestamps fresh so the
one-hour idle purge never matches them, and only the six-hour sandbox TTL reclaims them. While DATA sat at
the ceiling, every create there was refused with `DaytonaValidationError: Failed to create sandbox: Total
CPU limit exceeded. Maximum allowed: 2000` — that is what the bulk of the `MachineOperationFailed` rows in
the archives are. The fleet moves back to DATA as its orphans expire, which is one dispatch.

### The provider defect behind most of the failures

Daytona's sandbox-create limit is **30 per second**, and the response that enforces it is a **400** whose
headers carry `x-ratelimit-limit-sandbox-create: 30`, `remaining`, `reset`. Shellbox classifies that 400 as
`retry_disposition: permanent`, so a restart's creation burst is not retried: every task in flight becomes
`MachineOperationFailed`. A full record:

    provider_sdk_call  daytona_api_client_async.api.sandbox_api.create_sandbox
    provider_rate_limits  {x-ratelimit-limit-sandbox-create: 30, remaining: 22, reset: 1}
    cause_type  DaytonaValidationError   provider_status_code 400   retry_disposition permanent

The fix belongs in shellbox (a 400 carrying `x-ratelimit-*` is transient and should back off like the 429
path). Two cadence changes in this lane came out of it: the dispatcher staggers stream starts by 20 s
(`START_GAP_SECONDS`), and `failure_detail.py --contains provider_rate_limits` is how it was read.

### First graded rates on both new harnesses

Settled window, 07:48–08:20 UTC (finished attempts between two progress snapshots):

| teacher | harness | finished | graded | rate |
| --- | --- | ---: | ---: | ---: |
| mistral | opencode | 85 | 85 | 100% |
| mistral | pi | 10 | 10 | 100% |
| inkling | opencode | 61 | 61 | 100% |
| muse | opencode | 25 | 25 | 100% |
| deepseek | opencode | 8 | 8 | 100% |
| ergo | opencode | 23 | 21 | 91% |
| kimi | opencode | 18 | 9 | 50% |
| hy4 | opencode | 6 | 1 | 17% |
| all teachers | pi | 239 | 237 | 99.2% |
| **all** | **opencode** | **226** | **210** | **92.9%** |

The window totals 465 finished attempts, 447 graded (96.1%). Mistral is the headline: every request to that
teacher used to be refused with `chat_template is not supported for Mistral tokenizers`, and now both of its
harnesses grade every attempt. The remaining low cells are the two streams whose current shard was opened
while the accounts were at their ceilings, not harness faults — their tasks stay pending and the runner's
revisit pass re-runs them.

## Task 1 — the 02a DATA Daytona blocker: what it actually is

**Measured, not inferred.** A probe through Shellbox's own `DaytonaMachineFactory` (never the raw SDK)
on cw-us-east-02a ran both accounts against both build modes at the driver's sandbox shape and at a
smaller one: **all eight creates succeeded** (`/benfeuer/seed-agentic-daytona-probe-02a`, 03:34 UTC).
So there is no account-wide create rejection in 02a, in either mode, and the account has headroom.

| account | per-sandbox max concurrency at 4 vCPU / 8 GiB / 10 GiB, 20% reserve | snapshots |
| --- | --- | --- |
| DATA | 360 | 27 sandboxes; 12 snapshots in `ERROR` |
| RL | 1043 | 122 sandboxes; 0 failed snapshots |

**The real cause is the image registry, and it is DATA-org-specific.** Every failed snapshot in the
DATA account fails the same way, in the provider's own words:

    Snapshot envreg.208261-marin-gpu.coreweave.app/capability-infra/taskforge-authored@sha256:4db9…
    failed to inspect in registry on runner 16e12ddb-… . Error: Error response from daemon:
    Get "https://envreg.208261-marin-gpu.coreweave.app/v2/": tls: failed to verify certificate:
    x509: certificate is valid for 1fd25ce72…

`/benfeuer/seed-agentic-snapshot-report-r2` (all 12 records, `error_reason` verbatim). So the DATA
organization's snapshot runners cannot verify CoreWeave's private registry certificate, and any task
image hosted there (the `envreg.208261-marin-gpu.coreweave.app/…` images, 2 vCPU / 4 GiB records) never
becomes an active snapshot. The RL account's runners do verify it: 0 failed snapshots, 22 fresh, and
its 16 stale entries are ordinary unused records.

This is exactly why the driver saw a permanent 400 in 02a: a snapshot-mode launch whose snapshot is
stuck in `ERROR` is refused on create, the driver's `ensure_snapshot` rebuilds twice and then raises, and
the same image builds fine in rno2a because rno2a's launches went through the RL account. It is not a
quota, region, or request-shape problem.

**Routing decision taken from that evidence:** image pulls, not region, decide the account.
- Sandbox builds use **declarative** mode (`image_build: declarative`), the mode that does not depend on
  snapshot records, for every account.
- A task image that lives in CoreWeave's registry goes to **RL**; everything else starts on **DATA**,
  capped at three quarters of its quota (data) and half of RL's. `/benfeuer/seed-agentic-registry-probe`
  tests one `envreg` digest in both accounts and both modes; its result sets the split.
- The DATA account's 12 `ERROR` records cannot resolve themselves, so a snapshot-mode retry in DATA is
  never worth attempting until the provider's runners verify that certificate.

The 02a region itself is not excluded: `teacher-muse` and `teacher-inkling` serve there, and their
agentic shards move back to 02a as soon as the registry probe shows which images 02a can build.

## Resolved: the Mistral teacher could not serve Pi agent episodes (kept as the evidence trail)

Both west Mistral streams and the rno2a stream died on the first attempt with, from the endpoint:

    400 {'error': {'message': 'chat_template is not supported for Mistral tokenizers.
                          (parameter=chat_template)'}}

The teacher's own catalog entry says why: `mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml` serves with
`--tokenizer-mode mistral` and its header records that "mistral tokenizer mode rejects
chat_template_kwargs"; reasoning effort is set by the top-level `reasoning_effort` request field
instead. Pi's provider file always sends `chatTemplateKwargs` (`PiOptions.thinking_format` only selects
between `chat-template` and `qwen-chat-template`, both of which write that key), so every Pi request to
this teacher is rejected before a turn is served. It is not a load or region problem: the same request
shape fails on rno2a (`/benfeuer/seed-agentic-teacher-mistral-s0`) and on west.

Nobody had run an agentic Mistral episode before this lane: the driver's calibration ran only the
non-agentic half for Mistral, and non-agentic requests carry no chat-template kwargs (`chat_template_kwargs`
is empty for this teacher), which is why 250/250 passed there.

Two ways out, both outside this lane's remit to choose:
1. Serve Mistral with the HF tokenizer and chat template instead of mistral tokenizer mode. The
   program's other Mistral entry (`Mistral-Large-4-1T-A52B.yaml`) already does exactly this, and records
   the same reason: "Requests carry chat_template_kwargs, which vLLM's mistral tokenizer mode rejects, so
   the repo's HF tokenizer and chat template render prompts."
2. Give the Pi harness a provider compat that sends `reasoning_effort` instead of chat-template kwargs,
   and serve this teacher with it.

Until one of them lands, Mistral's 202 agentic shards are **not dispatched**, and their three runners are
cancelled rather than burning sandboxes on guaranteed 400s. Their placement stays in `placement.json`, so
restarting them is one dispatch.

## Resolved: 13,017 pool rows staged setup files where their Dockerfile could not find them (pool v3)

Ergo's first pass-1 shard wrote 380 of 380 tasks as infrastructure errors inside a second each. Reproduced
through Shellbox with the row's own files (`/benfeuer/seed-agentic-env-probe-facet-r4`), the provider's own
chain is

    MachineOperationFailed → DaytonaError: Failed to create sandbox:
        Path does not exist: /tmp/task-build-*/build_scripts/ → FileNotFoundError

The row stages its setup files as `environment/task_file/...` and `environment/build_scripts/...` while its
Dockerfile says `COPY task_file/ ...` and `COPY build_scripts/ ...`. The pool's inlining pass kept the
Hugging Face directory layout, so the build context has one extra `environment/` level and every `COPY`
misses. Data, not infrastructure; retrying cannot help.

Counted in-region (`/benfeuer/seed-agentic-setup-paths-r2`): of 37,098 agentic rows with inline files,
**13,017 stage files under a path their own Dockerfile cannot copy** — FACET-Terminal 6,020 (all of it),
TaskTrove `laion__toolscale-v4` 4,048, WebUniverse-NSL 2,374, ProgramGym 115. (460 more were flagged by a
`COPY .` false positive and are fine. 11,684 rows still keep an external reference, which is the pool
filter's held set.)

The manifest builder now holds these rows the way the pool filter holds unresolved ones: a task enters a
shard only when its staged files include every path its Dockerfile copies from. With 15,730 unresolved and
13,017 unstageable keys (overlapping), the dispatchable set is **1,400 shards / 821,384 tasks / 102,673 per
teacher** (`/benfeuer/seed-agentic-manifest-r4`). The fix belongs to the pool lanes: strip the extra
`environment/` level per source, or make each Dockerfile copy from where its files land — it differs per
source, so it is not a blanket strip.

## Coordinator rulings (23:35 EST 12/23) and how this lane follows them

1. **The opencode harness and the Mistral Pi compat go to a new lane, `seed-harness`**; this lane keeps
   running the pi half. Both are already out of this lane's dispatch: no opencode shard is submitted, and
   Mistral's three runners stay cancelled with its placement intact.
2. **The 13,017 unstageable rows go to env-repair as a pool v3 fix**; this lane keeps holding them until
   v3 lands, which the manifest builder does by construction (`unstageable_keys`).
3. **Muse and Inkling may move to 02a.** They now run on **both**: each teacher keeps its west replicas
   busy and also serves from its 02a home replica (`/serve/teacher-muse`, `/serve/teacher-inkling`), so
   the idle 02a capacity earns its keep instead of one region carrying the pair. Their 02a streams are on
   the RL account's overflow.
4. **The 02a DATA registry-certificate fault is the reason CoreWeave-registry images route to RL.** Recorded
   above with the provider's own error text; no pool image is hosted there today, so the routing costs
   nothing yet, and it is the rule any future source in that registry will follow.

## Fleet before this phase (19 streams, 824 sandboxes; now 22 with Mistral)

| account | sandboxes | streams |
| --- | --- | --- |
| DATA (336 sandboxes, 67% of the 2,000 vCPU ceiling) | 336 | kimi-rno2a 56, glm 88, hy4 72, inkling-west 40, deepseek-rno2a 32, ergo-rno2a 24, muse-w1 24 |
| RL (488 sandboxes, inside our half of 6,000 vCPU) | 488 | kimi-w1..w4 64 each, ergo-w1..w3 24 each, muse-w2/w3 24 each, muse-02a 32, inkling-02a 48, deepseek-west 32 |

Kimi carries the most sandboxes because it frees one fastest (≈200 s per task against ≈800 s for DeepSeek
and ≈1,000 s for Muse), so the fleet maximizes finished tasks per sandbox-hour while every teacher still
drains in pass order. Sizing came from the first two hours' measured wall clock, not from the plan's
non-agentic numbers: at the pre-scale 248 sandboxes the fleet finished ≈1,750 attempts/hour, about 20 days
per pass; 824 at the same mix is ≈8,300/hour, ≈4 days per pass.

**The DATA account's hard CPU ceiling, measured.** The warden's reading at 04:34 UTC: DATA at exactly
2,000 vCPU used with 0 available (its tier limit, not the 3/4 the plan works to) and 500 sandboxes; RL at
3,375 of 6,000 vCPU with 270 more at a 20% reserve. The first scale-up overlapped with the previous fleet's
sandboxes still draining and crossed that ceiling, so four shards recorded their tasks as infrastructure
errors in the provider's own words: `DaytonaValidationError: Failed to create sandbox: Total CPU limit
exceeded. Maximum allowed: 2000` (reproduced for OfficerRL, harness-hub automation-adapter, BirdsQL six-gym
and termgrade, all at 04:32-04:35 UTC). Nothing else was wrong with them.

Two changes came out of that: the DATA streams now carry 336 sandboxes (1,344 vCPU, 67% of the ceiling, so a
restart's overlap fits), and a runner revisits any shard that finished with tasks still pending on
infrastructure (`--revisit-passes 2`), because a task failed on a provider rejection must not be left
unwritten by a stream that has already moved on.

**Healing a lost stream.** `python experiments/seed_rollouts/agentic/dispatch.py --only-missing` submits
only the roots Iris does not report as running, so a died job is restored without disturbing the others.
(Iris does not restart a job whose task fails on its own.)

## What runs now

Pool facts measured in-region (`/benfeuer/seed-agentic-pool-shape-r2`, registry split in `-r4`):
257,343 agentic rows, pi 129,171 and opencode 128,172. **No agentic row declares any CPU, memory or
disk**, so every sandbox is the driver default 4 vCPU / 8 GiB / 10 GiB — declared disk 10 GB, applied
disk 10 GB (the provider cap), and no row exceeds the per-sandbox maximum. Images: 123,501 rows build
from `cr.hf.co`, the rest from docker.io bases (`ubuntu:22.04`, `python:3.12-slim`, `fedora`, `debian`).
15,730 rows are held by the pool filter (external setup files) and are dropped from every shard.

Manifest (`.../rollouts-20261222-agentic/manifest.parquet`, `/benfeuer/seed-agentic-manifest-r3`):
**1,400 dispatchable shards, ~102,673 tasks per teacher (821,384 total)** after holding the unresolved and unstageable rows (see the section above; before the hold it was 1,616 shards and ~943k tasks).
these because
- the opencode-harness half (1,920 shards) needs a Harbor-package path main's rollout code does not
  have — reported, not runnable from this lane as it stands;
- 256 shards on the two special runners (`odr-live-search`, `sysbench-default`, `env_format=missing`)
  need harnesses the driver does not have;
- held rows are removed from each shard.

Placement (20 slots, 248 sandboxes in flight once the smoke's stream joins): every teacher keeps its
home region where it has a replica; Muse and Inkling run on **west-01a against their off-home replicas**
(`teacher-muse-w1..w3`, `teacher-inkling-west`) per the brief, with their 02a entries kept as the
switch-back; DeepSeek, Ergo, Mistral and Kimi split home:west in their node-share proportions
(1:1, 2:6, 1:2, 2:8); GLM and Hy4 are west-only.

### Runners at the previous phase (19 streams, before pool v3 and the opencode harness)

| root | region | endpoint | account |
| --- | --- | --- | --- |
| `/benfeuer/seed-agentic-teacher-deepseek-s0` | cw-rno2a | `/serve/teacher-deepseek` | data |
| `/benfeuer/seed-agentic-teacher-deepseek-west-s1` | cw-us-west-01a | `/serve/teacher-deepseek-west` | rl |
| `/benfeuer/seed-agentic-teacher-ergo-s0` | cw-rno2a | `/serve/teacher-ergo` | data |
| `/benfeuer/seed-agentic-teacher-ergo-w1-s1` `-w2-s2` `-w3-s3` | cw-us-west-01a | `/serve/teacher-ergo-w1..w3` | rl |
| `/benfeuer/seed-agentic-teacher-kimi-s0` | cw-rno2a | `/serve/teacher-kimi` | data |
| `/benfeuer/seed-agentic-teacher-kimi-w1-s1` … `-w4-s4` | cw-us-west-01a | `/serve/teacher-kimi-w1..w4` | rl |
| `/benfeuer/seed-agentic-teacher-muse-s0` | cw-us-east-02a | `/serve/teacher-muse` | rl |
| `/benfeuer/seed-agentic-teacher-muse-w1-s1` | cw-us-west-01a | `/serve/teacher-muse-w1` | data |
| `/benfeuer/seed-agentic-teacher-muse-w2-s2` `-w3-s3` | cw-us-west-01a | `/serve/teacher-muse-w2`, `-w3` | rl |
| `/benfeuer/seed-agentic-teacher-inkling-s0` | cw-us-east-02a | `/serve/teacher-inkling` | rl |
| `/benfeuer/seed-agentic-teacher-inkling-west-s1` | cw-us-west-01a | `/serve/teacher-inkling-west` | data |
| `/benfeuer/seed-agentic-teacher-glm-s0` | cw-us-west-01a | `/serve/teacher-glm` | data |
| `/benfeuer/seed-agentic-teacher-hy4-s0` | cw-us-west-01a | `/serve/teacher-hy4` | data |

Mistral's three streams (`-mistral-s0`, `-mistral-west-s1`, `-mistral-west-s2`) are cancelled and not in
the 19; their placement stays so the harness lane's fix needs one dispatch to restart them.

`/benfeuer/seed-agentic-warden-r4` runs the account warden: an account-wide idle-sandbox purge at a
60-minute threshold for each authorised account plus a quota reading, every 20 minutes, in
`.../rollouts-20261222-agentic/warden.json`. Its first rounds deleted one idle DATA sandbox and skipped
everything unclassifiable or recently active.

## First end-to-end evidence

The smoke's shard `p1-cli_gym__muse-spark-open-nvfp4__pi__shard__000` on west-01a: in the first ten
minutes its archive held 18 attempts, of which **6 finished `graded` with `stop_reason=stop`** and one
`infra_error` ("no final grade tool_calls", the same class the rno2a calibration saw as ~6%), and the
harness built its pinned Pi bundle with npm inside the job. So a pool image with no Pi runs, in the DATA
account, in declarative mode, from a west replica.


## Roots

| root | cluster | what |
| --- | --- | --- |
| `/benfeuer/seed-agentic-daytona-probe-02a` | cw-us-east-02a | 8 creates across both accounts and both build modes, quota and snapshot inventory |
| `/benfeuer/seed-agentic-snapshot-report-r2` | cw-us-east-02a | every snapshot per account with the provider's build-failure reason |
| `/benfeuer/seed-agentic-registry-probe` | cw-us-east-02a | one CoreWeave registry digest through both accounts and modes |
| `/benfeuer/seed-agentic-pool-shape-r2` | cw-rno2a | agentic shapes, harnesses, held rows |
| `/benfeuer/seed-agentic-manifest-r3` | cw-rno2a | dispatchable manifest with placement slots |
| `/benfeuer/seed-agentic-smoke-muse` | cw-us-west-01a | one-shard end-to-end smoke of the queue runner |

Code: marin branch `benfeuer/agentic-runner` (rollout-driver head with #13785's three Pi-install commits
cherry-picked), `experiments/seed_rollouts/agentic/`. Run code and the calibration table are recorded on
the logbooks branch as well.
