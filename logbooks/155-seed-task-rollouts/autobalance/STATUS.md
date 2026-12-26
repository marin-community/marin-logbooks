# 155-autobalance: automatic load balancing for the teacher fleet

Session `ses_d531eae11ffe43s0CDCxLxlKMk` (OpenCode). Coordinator: `610073d-d871-4fd6-a41f-c087d2723ec1`.
Lanes coordinated with: `155-driver-widen` (`ses_d551f29d0ffeYPEMK3sMX3xKUS`),
`155-fleet-widen-2` (`ses_d54ff7f7fffegWotyeTb6cQd0o`).

Today the fleet is rebalanced by hand every 15 minutes: `fleet_guard.py` only repairs dead or short roots,
and the per-stream manifest deals are fixed at dispatch. This lane builds the automatic version in three
layers, each useful alone, shipped in order.

## Layer status

| layer | what | code | state |
| --- | --- | --- | --- |
| 1 | least-outstanding client routing across every registration of an alias, plus dead/unhealthy registration cooldown and a KV-cache admission gate for brokered workers | `lib/marin/src/marin/inference/routing.py`, `lib/marin/src/marin/inference/worker.py` (`KvCacheGate`) | PR https://github.com/marin-community/marin/pull/13865 (agentic-lint); live on the first deepseek root via driver-widen's cherry-pick |
| 2 | one leased, shared shard queue per teacher with atomic claim, heartbeat and stale-lease takeover | `lib/marin/src/marin/rollouts/shard_queue.py` | PR https://github.com/marin-community/marin/pull/13867; plans published for deepseek (157 shards) and mistral (235); smoke passed (8 workers, 5 shards, 5 distinct claims, 0 duplicates); conversion of a static deepseek stream agreed with driver-widen |
| 3 | in-region CPU replica autoscaler driven by vLLM telemetry plus unclaimed queue work | `lib/marin/src/marin/rollouts/replica_scaling.py`, `experiments/seed_rollouts/autobalance/autoscaler.py` | live on cw-rno2a as `/benfeuer/autobalance-rno2a` (180 s pass); holding deepseek and mistral because neither queues |

## Why layer 1 is client resolution, not per-request routing

Every teacher alias has several registrations, one per serving root:

```
/serve/teacher-deepseek  <- teacher-deepseek-scale155-1, -scale155-2, -mm
/serve/teacher-mistral   <- teacher-mistral-scale155-1, -scale155-2, -mm
/serve/teacher-inkling   <- teacher-inkling-scale155-1, -scale155-2, -mm
/serve/teacher-kimi      <- five roots
/serve/teacher-muse      <- teacher-muse-mm, -scale155-1, -widen-1
```

`RemoteClient.resolve_endpoint` and the rollout clients' own `resolve_endpoint` return `instances[0]`,
which is the registry's insertion order. A nonagentic slot resolves once per shard and keeps that base URL
for the shard's whole life, so one registration can carry a teacher while a sibling sits at zero.
The agentic runner refreshes a round-robin transport per request, which spreads but does not account for a
replica that is slower, or nearly out of KV cache, or dead-but-still-listed.

The resolver therefore decides at resolution time: list every registration, read each one's
`vllm:num_requests_running` and `num_requests_waiting`, put non-answering registrations on a cooldown,
pick the minimum, and add a small local penalty for replicas this process already chose since the last
sample so a burst spreads instead of herding. Brokered aliases (`teacher-glm-rno2a`, `teacher-hy4-rno2a`,
`-glm-02a`, `-hy4-02a`) have one registration — their proxy — so the client side cannot fix worker
balance inside them. That half is the broker policy: a brokered worker whose engine KV cache is at or
above 95% stops pulling from the broker until it drains below 85%, so the broker's queue steers the next
request to a worker with spare cache.

## Before numbers (2026-12-25, per-replica engine counters)

Sampled by `load_probe.py` in-region, and independently by fleet-widen-2 over 5-minute windows.

| alias | routing today | observation |
| --- | --- | --- |
| `/serve/teacher-mistral` | `instances[0]` per slot | scale155-1 received **no traffic at all**, scale155-2 peaked 11 running / 9 waiting, mm 2 |
| `/serve/teacher-inkling` | `instances[0]` per slot | scale155-2 88 running / 60 waiting, KV 88%; scale155-1 20/2; mm 21/5 |
| `/serve/teacher-deepseek` | `instances[0]` per slot | mm workers 16/0 both (at the in-flight cap), scale155-1 6-8, scale155-2 6-10 |
| `/serve/teacher-kimi` | round-robin transport | widen-1 read 0 running while scale155-rno-v2-2 sat at 29 running / 4 waiting, KV 98% |
| `/serve/teacher-inkling` | `instances[0]` per slot | 12-sample window 12:37-12:57 UTC, four direct registrations: running means 56.3 / 7.1 / 4.8 / 4.1, spread 52.1, two registrations timing out on some samples |
| `/serve/teacher-hy4-*` | one brokered registration | 02a KV 91-100% on one worker while others near zero (broker not steering off a full cache) |

A single read is not evidence: an idle worker can be packing the shard it just finished. Every
before/after figure in this lane is a window mean and reports the sample count.

## Reconciliation against Hublot (2026-12-25 11:00 EST)

Plans rebuilt from approved **v92** (v76-v92 landed overnight). Every publish passed the owner check and
the disclosed partition, e.g. deepseek 190+12+1,402+147 = 1,751.

| teacher | Hublot total / not_started / tasks | v92 pool | finished | started | reserved | queued |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| deepseek | 1,967 / 1,668 / 592,668 | 1,751 | 190 | 12 | 1,402 | 147 |
| mistral | 1,962 / 1,617 / 592,864 | 1,751 | 188 | 11 | 719 | 833 |
| ergo | 1,944 / 1,697 / 592,561 | 1,734 | 153 | 15 | 1,419 | 147 |
| glm | 1,950 / 1,653 / 589,932 | 1,735 | 146 | 0 | 0 | 1,589 |
| hy4 | 1,965 / 1,755 / 593,401 | 1,747 | 137 | 0 | 0 | 1,610 |
| inkling | 1,966 / 1,542 / 590,875 | 1,752 | 189 | 0 | 0 | 1,563 |
| muse | 1,996 / 1,594 / 591,660 | 1,772 | 227 | 0 | 0 | 1,545 |
| kimi | 646 / 332 / 50,779 | 467 | 167 | 3 | 292 | 5 |

Hublot counts roughly 200 more shards per teacher than v92: the non-agentic chat pool and rows from other
releases are in Hublot but not in the agentic roster, so the two universes differ. This lane will not call
a teacher done, empty or exhausted without Hublot's `not_started` and `tasks_planned` beside its numbers.

**Kimi was wrongly reported as nearly exhausted.** The plan (5 queued) is limited by the release, not by
pinning: v92 has 467 kimi shards / 5,347 tasks (~11 tasks per shard against ~234 for the others), and its
kimi rows are early sample pins. Roots reserving kimi (in-pool): bulk-w1-0 158, bulk-w1-1 158,
volume-daytona-v65 30, kimi-v43-2 10, v59-front 5, volume-daytona-v82 2 (outside v92); union 361, reserved
bucket 292. Hublot's 646 shards / 50,779 tasks exceed v92 by 179 shards and ~45,400 tasks with no approved
row. A full plan needs the lead's full-kimi release; the builder is ready to take it as the pool.

### 30-minute cycle, 16:45 UTC

Plans rebuilt from v92 (release `pool-v92`), owner checks and sums exact (deepseek 197+12+1,399+143=1,751;
mistral 190+11+719+831=1,751; ergo 156+13+1,419+146=1,734; glm 149+1,586=1,735; hy4 137+1,610=1,747;
inkling 195+1,557=1,752; muse 231+1,541=1,772; kimi 171+3+288+5=467). Streams rose to 35 claimants
(mistral 8, inkling 7, deepseek 4, glm 4+2, hy4 3+3, ergo 2, muse 2). hy4-rno2a had a second autonomous
replica added at 16:39 (`teacher-hy4-rno2a-auto-20261225-1638`); it remains setup-bound at ~7.2 running
with ~8 waiting despite 4 registrations and 1,601 unclaimed. Ergo is 1 of 2 queueing passes. Kimi is still
release-starved; no full-kimi release is in the prefix yet.

## v94 Kimi parity (17:16 UTC)

Every plan rebuilt from `manifest.v94.parquet` (release `pool-v94`), owner check pass, sums exact. Hold
applied: source `math_tir` (Math-Proofs-v3-RL, 134 rows) excluded from every plan (16-18 per teacher).
Kimi routing merged: 20 shards carry `backend: local` in their plan rows.

| teacher | v94 pool | finished | started | reserved | queued | excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek | 1,751 | 196 | 12 | 1,384 | 143 | 16 |
| mistral | 1,751 | 190 | 11 | 719 | 815 | 16 |
| ergo | 1,734 | 155 | 13 | 1,404 | 145 | 17 |
| glm | 1,735 | 151 | 0 | 0 | 1,567 | 17 |
| hy4 | 1,747 | 135 | 0 | 0 | 1,595 | 17 |
| inkling | 1,752 | 195 | 0 | 0 | 1,541 | 16 |
| muse | 1,772 | 233 | 0 | 0 | 1,522 | 17 |
| kimi | 2,095 | 176 | 3 | 281 | 1,617 | 18 |

Kimi parity: 2,095 shards / 392,103 tasks in v94; Hublot's 646 / 50,779 is the pre-parity release. The
claimant roots that survive from the old release reserve 281 (bulk-w1-0 158, bulk-w1-1 158,
volume-daytona-v65 30, v43-2 10, v59-front 5). driver-widen was told the plan is live and asked to launch
kimi claiming roots and honor the per-row backend.

## v94 final (12:35-12:40 UTC)

Corrected plans, no exclusions, owner check pass and sums exact: queued deepseek 142, mistral 828, ergo
143, glm 1,582, hy4 1,609, inkling 1,556, muse 1,536, kimi 1,633. `math_tir` is Nemotron Ultra RLVR-1 SFT
math TIR, not the Math-Proofs chat source; the Math-Proofs hold stays with chat-pool dispatch. Kimi keeps
its 20 `backend: local` rows.

## v94 initial publish (superseded)

The first v94 publish excluded the `math_tir` source under the Math-Proofs-v3-RL hold. That was wrong:
`math_tir` rows carry keys `math_tir:nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir-<sha>` and are the
Nemotron Ultra RLVR-1 SFT math TIR source, not Nemotron-Math-Proofs-v3-RL (which is a chat source). The
exclusion was removed from every plan and all eight were republished (owner check pass, no excluded bucket,
sums exact): queued deepseek 142, mistral 828, ergo 143, glm 1,582, hy4 1,609, inkling 1,556, muse 1,536,
kimi 1,633. Kimi keeps its 20 `backend: local` rows. The Math-Proofs hold stays with chat-pool dispatch.

### Per-alias window, 17:24-17:26 UTC

rno2a: deepseek 3 reps 15.5/16.0/13.5; mistral 3 reps 9.7/6.2/6.8; ergo 4 reps 7.3/21.5/6.2/34.5 (one is an
autoscaler replica); glm-rno2a 5.0 on one brokered registration; hy4-rno2a 5 reps 2.8/2.2/1.8/4.3+3.2w/0.3;
kimi 5 reps 9.2/16.0/24.0/0.5/8.0.
02a: glm-02a 5.7; hy4-02a 1.0/2.0; inkling 12.0/11.0/19.2/17.8; muse 20.7/15.0/15.7/18.8.

The autoscaler has now added replicas for hy4-rno2a (two, `-1538` and `-1638`, plus a third at 17:0x) and
for ergo; it will size kimi against 1,633 unclaimed once kimi queues.

## v94 correction (12:35 UTC)

The first v94 publish excluded `math_tir` under the Math-Proofs-v3-RL hold. That was wrong: `math_tir` rows
carry keys `math_tir:nemotron_ultra_rlvr1_ultra_sft_step3200_math_tir-<sha>` (Nemotron Ultra RLVR-1 SFT math
TIR), not Nemotron-Math-Proofs-v3-RL (chat-only). The exclusion was removed and every plan republished with
no excluded bucket: queued deepseek 142, mistral 828, ergo 143, glm 1,582, hy4 1,609, inkling 1,556, muse
1,536, kimi 1,633. Kimi keeps its 20 `backend: local` rows. The Math-Proofs hold stays with chat dispatch.

### 30-minute cycle, 17:46 UTC

Plans rebuilt from v94 (release pool-v94), owner checks and sums exact (deepseek 199+13+1,397+142=1,751;
mistral 193+11+719+828=1,751; ergo 160+13+1,418+143=1,734; glm 153+1,582=1,735; hy4 138+1,609=1,747;
inkling 196+1,556=1,752; muse 238+1,534=1,772; kimi 188+3+280+1,624=2,095). Kimi has five claiming roots
(one failed and is being retried), 6 claimed / 1,617 unclaimed, per-row backend honored. Kimi runs 77 on
5 replicas with no waiting; autoscaler holds. hy4-rno2a runs 5 registrations (two autonomous replicas),
ergo 4 (one autonomous). 41 claiming roots total. Rhizome was UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 18:14 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact. Kimi 200 finished / 3 started / 280
reserved / 1,612 queued; five claiming roots live. Alias windows: deepseek 12.3/13.3/12.2; mistral
15.3/4.5/7.0; ergo 7.3/6.2/5.2/29.3; inkling 17.8/13.5/11.3/19.2; muse 19.7/10.3/8.5/8.2; kimi
9.3/21.8/19.0/5.0/8.7; hy4-rno2a five registrations with one at KV 0.99; glm small. Autoscaler healthy, no
new actions; hy4 autonomous replicas and ergo's remain. Rhizome UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 18:44 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact. Counts: deepseek 201/13/1,396/141; mistral
195/11/718/827; ergo 163/12/1,418/141; glm 159/1,576; hy4 141/1,606; inkling 201/1,551; muse 241/1,531;
kimi 203/3/277/1,612. Alias windows: deepseek 6.5/11.8/7.2; mistral 10.7/5.8/6.5; ergo
11.5/10.2/10.5/26.0; inkling 16.5/15.7/13.8/17.5; muse 19.3/16.5/14.3/12.0; kimi 8.5/26.0/25.3/7.3/8.7;
hy4-rno2a five registrations; glm small. Autoscaler healthy, no new actions. Rhizome UNBOUND; table in
REPORT-latest.md.

### 30-minute cycle, 19:13 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact. New autonomous replica: deepseek crossed
the threshold at 19:02 (waiting 3, unclaimed 129) and the controller submitted
`teacher-deepseek-auto-20261225-1902`. Existing autonomies: hy4-rno2a 1538/1611/1638, ergo 1642. Kimi is
even across five replicas (14.7-17.3, KV<=0.42) and draining the parity plan (204 finished, 1,611 queued,
1,605 unclaimed), not queueing. Alias windows: deepseek 4.3/12.8/8.5; mistral 15.2/5.8/4.7; ergo
6.3/9.7/6.3/25.0; inkling 19.7/20.5/16.2/11.7; muse 25.2/25.3/20.7/23.8; kimi 14.7/16.8/17.3/15.0/15.5.
Rhizome UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 19:43 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact. deepseek's auto replica from 19:02 is now
registered (4 registrations). hy4-rno2a is down to one claiming root and reads only 10.7 running across 5
registrations with 1,594 unclaimed — a feed problem, not capacity. kimi holds 5 replicas with KV up to 1.00
on one worker and 1,604 unclaimed. Alias windows: deepseek 4.8/6.2/7.7/6.5; mistral 15.7/6.5/7.5; ergo
4.8/7.5/6.2/23.7; inkling 9.7/19.7/9.8/22.8; muse 11.0/13.0/10.7/17.0; kimi 10.0/23.2/21.5/9.8/12.7. No new
autoscaler actions. Rhizome UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 20:13 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact. deepseek's autonomous replica is serving
(4 registrations). **hy4-rno2a lost all claiming roots** (driver-widen's five streams stopped/failed) while
11 claims remain and 1,593 shards are unclaimed; it runs 6.5 across 5 registrations, one worker at KV 0.95.
Kimi runs 54.5 across five replicas (spread 19.8), 1,604 unclaimed, not queueing. Alias windows: deepseek
8.8/6.7/12.7/9.0; mistral 15.3/11.2/10.3; ergo 3.7/9.3/3.5/23.7; inkling 17.0/12.5/9.8/15.5; muse
11.0/11.2/10.8/11.5; kimi 8.7/8.7/25.2/5.3/6.7. No new autoscaler actions. Rhizome UNBOUND; table in
REPORT-latest.md.

### 30-minute cycle, 21:03 UTC

Plans rebuilt from v94 (pool-v94), owner checks and sums exact: deepseek 212/13/1,377/149=1,751; mistral
202/11/716/822=1,751; ergo 171/12/1,401/150=1,734; glm 170/1,565=1,735; hy4 144/1,603=1,747; inkling
214/1,538=1,752; muse 252/1,520=1,772; kimi 218/3/264/1,610=2,095. hy4's claiming roots are back (3
driver-widen streams), claims landing again; controller holds hy4 at replicas=6 running=4 waiting=0.
Reservations draining: deepseek s0 1,392 -> 1,377 and amazon 1,415 -> 1,401, released shards returning to
the queue. Alias windows: deepseek 10.8/6.7/9.0/4.2; mistral 11.7/8.5/7.3; ergo 11.8/11.2/10.3/25.7;
inkling 52.2/16.2/16.3/24.2; muse 18.8/15.5/16.5/16.3; kimi 9.5/21.5/20.2/4.0/4.5. No new autoscaler
actions. Rhizome UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 21:17 UTC

v94 is still the newest pool manifest, but the FACET-Terminal dispatch hold (placed 20:24:40, no
`repair-released.json` yet) excludes 16 shards per teacher and 17 for kimi. The builder honors it and every
plan carries an explicit excluded bucket; owner checks pass and finished+started+reserved+queued+excluded =
pool: deepseek 214+13+1,376+132+16; mistral 203+11+714+807+16; ergo 171+12+1,400+135+16; glm 172+1,547+16;
hy4 144+1,587+16; inkling 215+1,521+16; muse 252+1,504+16; kimi 217+3+264+1,594+17.

**Autoscaler acted:** glm-rno2a queued at 21:14 (1 replica, waiting 7, kv 0.84) and the controller submitted
`teacher-glm-rno2a-auto-20261225-2114`, now running. hy4-rno2a's feed oscillates — three claiming roots at
21:00, one now, 4.84 running across five registrations with 1,576 unclaimed; the controller holds. Alias
windows: deepseek 7.8/6.8/10.3/6.7; mistral 15.8/3.7/6.3; ergo 11.7/10.2/11.7/23.0; inkling
49.5/12.7/18.0/19.8; muse 18.7/14.3/15.3/19.3; kimi 4.8/17.5/18.7/1.7/1.5. Rhizome UNBOUND; table in
REPORT-latest.md.

### 30-minute cycle, 21:50 UTC

v94 is still the newest pool manifest and no full-kimi release exists yet, so kimi stays on v94 plus the
`backend: local` routing. The FACET-Terminal hold remains (no `repair-released.json`), leaving 16 held
shards per teacher, 17 for kimi. All eight plans rebuilt (pool-v94), owner check pass, and
finished+started+reserved+queued+held = pool: deepseek 216+13+1,376+130+16; mistral 205+11+714+805+16; ergo
173+13+1,399+133+16; glm 173+1,546+16; hy4 146+1,585+16; inkling 220+1,516+16; muse 258+1,498+16; kimi
222+3+260+1,593+17.

**Correction:** the hy4-rno2a "claimant outage" (20:13) and "oscillating feed" (21:17) were artifacts of
`iris job list --limit 80/90` truncating the oldest rows. With `--limit 500` hy4-rno2a's a/b/c streams have
been running since 13:52 and there are 41 claiming roots; the driver-widen note is retracted. Autoscaler:
glm-rno2a's 21:14 replica is serving but still catching up (4.8 running, 5.8 waiting, kv 0.94), the only
queueing alias; no new actions. Alias windows: deepseek 7.0/3.3/8.8/4.8; mistral 10.2/6.2/6.5; ergo
10.7/12.5/11.0/14.0; inkling 50.8/11.8/22.8/24.5; muse 23.0/23.0/21.0/22.5; kimi 6.3/17.2/15.8/5.8/6.2.
Rhizome UNBOUND; table in REPORT-latest.md.

### 30-minute cycle, 22:19 UTC

v94 remains the newest pool manifest and there is still no full-kimi release, so kimi runs v94 + parity
routing. FACET-Terminal hold persists (16 held per teacher, 17 kimi). All eight plans rebuilt (pool-v94),
owner check pass, and finished+started+reserved+queued+held = pool: deepseek 219+13+1,376+127+16; mistral
207+11+714+803+16; ergo 175+13+1,399+131+16; glm 174+1,545+16; hy4 147+1,584+16; inkling 221+1,515+16; muse
259+1,497+16; kimi 228+3+256+1,591+17.

**glm-rno2a is at its replica cap.** It scaled at 21:14 and 21:45 and now sits at 4 replicas while still
queueing (running 13, waiting 10, kv 1.71 controller / 1.00 in probe); the log says "hold (queueing but
already at 4 replicas)". Raising the cap needs a controller restart, which retires the auto roots it owns
(deepseek -1902, ergo -1642, hy4 -1538/-1611/-1638, glm -2114/-2145), so it is waiting on coordinator
approval. Fleet otherwise well fed: deepseek 62, kimi 69.8, ergo 59.7, inkling 96.6; hy4-rno2a 8.0 across 5
registrations against 1,575 unclaimed with its 3 claimants continuously up (heavy shards, not starvation).
Alias windows: deepseek 25.8/9.2/15.2/11.8; mistral 12.0/9.0/10.7; ergo 13.0/12.3/13.5/20.8; inkling
50.0/7.6/22.0/17.0; muse 9.7/9.7/9.0/9.7; kimi 13.0/16.7/14.8/13.0/12.3. Rhizome UNBOUND; table in
REPORT-latest.md.

### 30-minute cycle and re-shard, 02:34 UTC 12/26

On the coordinator's request every plan is now cut into ~32-task shards (was ~240), so rollout objects land
in minutes instead of once a shard packs. `queue_build.py` grew `--split-target-tasks` / `--split-min-tasks`:
unclaimed shards only, contiguous chunks of the same (task_ids, task_keys), derived ids `--sNNN`, claimed
parents untouched, and `check_split_coverage` proves each parent's task keys appear once across its children.

Kimi plan `.../rollouts-20261222-autobalance/queue/kimi-k3.1-pro-reap50-h100` (pool-v94) is 11,552 shards,
mean 32.9, p50 32, max 256, 380,529 tasks, split from 1,412 parents. Others: hy4 12,172; glm 11,800;
inkling 11,493; muse 11,390; mistral 5,919; amazon 890; deepseek 767. Sum guard and owner check pass on all
eight; Math-Proofs and old-FACET holds untouched; 20 kimi local rows and their children keep backend=local.
driver-widen was given the kimi path (rhizome accepted, message d9f3a126...), coordinator told (6cee28e4...).

Parent-level partitions: deepseek 245+12+1,368+110+16; mistral 233+9+709+784+16; ergo 190+13+1,394+121+16;
glm 193+1,526+16; hy4 153+1,578+16; inkling 243+1,493+16; muse 282+1,474+16; kimi 240+2+248+1,588+17.
Claiming roots rose 41 -> 55. Caps binding: kimi at 7 replicas, glm at 4, both queueing; a cap raise needs a
controller restart that retires the auto roots (deepseek -1902, ergo -1642, hy4 -1538/-1611/-1638, glm
-2114/-2145, kimi -2234). Alias windows: deepseek 14.7/9.2/16.0/10.0; mistral 15.5/13.5/12.0; ergo
19.0/18.7/18.0/25.3; inkling 11.4/11.2/20.7/18.2; muse 26.5/25.7/25.7/28.0; kimi 3.2/6.2/2.2/4.8/0.7/2.8.

### Shard sizing standardized, 03:10 UTC 12/26

Per the user directive, every #155 builder now calls one function in one module:
`marin.rollouts.shard_sizing` with `TARGET_TASKS_PER_SHARD = 32`, `chunk_task_pairs` (builders that cut a pool
row), `split_shard_rows` (builders that refine published rows; never touches claimed shards) and the
`check_split_coverage` / `check_shard_sizes` guards (exactly-once coverage, and no unclaimed shard over the
target). Landed as `f70d81057a3` on fork penfever/marin branch `benfeuer/driver-widen`, the same path the
driver code uses, and ported to PR #13867 as `64ea65f391f`.

Call sites: `env_blueprints/release.py` lost `FIRST_SHARD_SIZE=1` / `SHARD_SIZE=256` and now calls
`chunk_task_pairs` with the per-teacher rotation kept; my `autobalance/queue_build.py` lost its local split
code and the `--split-target-tasks` / `--split-min-tasks` flags and calls the shared function, recording
`target_tasks_per_shard: 32` in every receipt. Stream-partition builders (queue_plan_build, resplit_streams,
redeal_streams, tail_split, priority_shift, manifest) make no size decision and were left alone; mochi_mix's
rows_per_shard is a dataset knob, not a #155 shard. The five legacy static processes were not touched.

Tests: `test_shard_sizing.py` 3 passed (keys exactly once, no output shard over target except claimed, guard
rejections), release tests 3 passed, pre-commit clean. Live republish (cyc14) confirms it: deepseek 755
shards, mistral 5,975, amazon 894, glm 11,909, hy4 12,314, inkling 11,577, muse 11,468, kimi 12,111; owner
check pass, sums exact, mean 31.4-35.1, p50 32, only claimed shards above the target. driver-widen and the
lead were told the module and function (rhizome ee3fd507 / 4fc310d4).

## Queue ownership of the untouched pool (2026-12-25 08:20 EST priority)

The approved pool manifest `manifest.v75.parquet` holds every approved shard per teacher, but live static
manifests reserve most of it. `experiments/seed_rollouts/autobalance/queue_build.py` builds a teacher's plan
as: pool shards minus finished (rollout object or queue receipt) minus started (a ledger row, written at
shard start) minus shards in a live static root's slice (from the lane's published `active-slots.json`,
never from ended job names). It refuses to publish on any overlap and its receipt names the pool, every
live slice and the exclusion counts.

First publish, release `pool-v75`:

| teacher | pool | finished | started | reserved | queued | claimed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek-v4.1-flash-1214 | 1,748 | 177 | 200 | 1,484 | 143 | 0 |
| mistral-5-flash-preview | 1,748 | 174 | 206 | 1,388 | 216 | 0 |

Cutover to full ownership: stop each static root at a boundary and do not relaunch it as static; its slab
leaves the reserved set and enters the queue on the next rebuild, while its in-flight shard stays out
through its ledger row. An abandoned attempt is reclaimed: a ledger row whose root is no longer running in
Iris no longer retains its shard (the row's root is read from the ledger, and the active-slots map carries
root names so liveness comes from the controller). The root on `manifest.parquet` alone reserves ~1,045
deepseek shards. When a teacher's last static root stops, the plan is every not-started shard and no runner
reads a static list.

Full queue ownership after the s0 authorisation (13:53 UTC; release pool-v75, every publish owner-check pass):

| teacher | queued | claimed | unclaimed | claiming streams | running per replica |
| --- | ---: | ---: | ---: | ---: | --- |
| deepseek | 153 | 8 | 145 | 5 | 13.9 / 15.8 / 14.9 (spread 2.4) |
| mistral | 840 | 9 | 831 | 6 | ~12.1 each (spread 1.5) |
| ergo | 153 | 0 | 153 | 0 | 45.6 total, spread 18.9 |
| glm | 1,604 | 0 | 1,603 | 0 | rno2a 0.6, 02a 8.3 |
| hy4 | 1,619 | 10 | 1,608 | new | rno2a 0.4, 02a 2.1 |
| inkling | 1,577 | 0 | 1,574 | 0 | 18.7 total, spread 5.4 |
| muse | 1,562 | 0 | 1,560 | 0 | 31.5 total, spread 14.6 |
| kimi | 5 | 0 | 5 | 0 | 65.5 total, spread 25.9 |

Per-alias window at 14:24-14:26 UTC (6 samples per registration):

| alias | replicas | running per replica | KV max | queue (planned/claimed/unclaimed) | claiming streams |
| --- | ---: | --- | ---: | --- | ---: |
| deepseek | 3 | 9.8 / 14.3 / 8.3 | 0.12 | 153/8/142 | 5 |
| mistral | 3 | 12.0 / 11.7 / 11.5 | 0.17 | 840/8/830 | 6 |
| ergo | 3 | 19.0 / 21.7 / 26.7 | 0.28 | 153/0/153 | 2 |
| glm-rno2a | 1 (brokered) | 11.8 aggregate | 0.69 | 1,604/6/1,595 (teacher) | 4 |
| glm-02a | 1 (brokered) | 11.0 aggregate | 0.94 | shared above | 2 |
| hy4-rno2a | 2 (brokered) | 1.2 then 4 aggregate | 0.44-0.87 | 1,619/10/1,606 (teacher) | 3 |
| hy4-02a | 2 (brokered) | 2.0 / 2.7 (4.7 total) | 0.79 | shared above | 3 |
| inkling | 4 | 9.8 / 17.2 / 10.3 / 14.5 | 0.68 | 1,577/6/1,568 | 5 |
| muse | 4 | 21.5 / 29.2 / 19.5 / 26.3 | 0.11 | 1,562/4/1,555 | 2 |
| kimi | 5 | 8.0 / 17.5 / 25.2 / 0.0 / 4.0 | 0.82 | 5/0/5 | 0 |

glm-rno2a recovered from 0.6 to 11.8 per brokered registration; hy4 stays the laggard at 1-5 running
across 12 in-flight shards with KV well below the gate, so it is setup/absorption-bound and replicas, not
streams, are its lever.

First autonomous replica (15:38 UTC): `/benfeuer/autobalance-rno2a` grew `hy4-rno2a` after two queueing
passes (waiting 13 then 6) with 1,603 unclaimed shards, submitting
`/benfeuer/autobalance-rno2a/teacher-hy4-rno2a-auto-20261225-1538` behind the same endpoint at
interactive priority. The submit path needed two fixes: a task token can only launch descendants, so the
replica is a child of the controller with its cluster/region pins dropped (it inherits the controller's
placement), and growth now requires unclaimed >= 2x current replicas so a nearly exhausted teacher does not
spawn a replica. An auto replica is therefore a descendant of the controller: restarting the controller
retires its auto replicas, and the queue re-admits the work if the alias is still queueing.

Root uptime, not the harness abort, is the wedge: driver-widen re-ran the exact shard an 80-minute-silent
root held as a fresh single-shard root, and attempts landed one minute after the same abort message. The
remedy is a rolling recycle at 3.5 h uptime per claiming root, relying on the queue's stale-lease takeover
so a recycled root costs at most one partial shard per slot and never a shard.

The autoscaler gained a fallback: when a region's Finelog has no recent series for an alias (02a exports
sparsely), it reads the alias's own `/metrics` registrations in-region instead of holding blind.

Two builder defects were found and fixed before they could cost a shard: the pool labels
(`glm-5.3-awq-int4`) and the live map's short labels (`glm`) differ, and `manifest.parquet` uses short
labels for some teachers, so slices were briefly under-reserved and several teachers showed ~1,600
"unowned" shards while their legacy s0 roots were live. The builder now matches both label forms and
filters slices on either, and every publish re-runs the owner check.

First conversions (13:22-13:34 UTC): driver-widen stopped its wedged static roots
`bulk-v5-deepseek-s3/s4`, `bulk-v6-deepseek-s5` and `bulk-v5-mistral-s2/s3/s4/s5`; the rebuilds reclaimed
their abandoned shards and returned the stopped slabs to the queue. Plans after the rebuild: deepseek 153
queued / 5 claimed, mistral 840 queued / 3 claimed. Two claiming roots per teacher, two shards in flight
each. Deepseek's remaining reserved slab belongs to the legacy lane's
`seed-agentic-teacher-deepseek-s0`, which only the coordinator or that lane can stop.

The pool here is the agentic pool only. The non-agentic chat pool (about 208 deepseek shards, 143
untouched) has its own slot-queue ownership map and joins once that lane publishes one.

## Layer 1 measurement

Before, peak running per worker over a five-minute window (fleet-widen-2, 06:50 UTC):

| alias | per-worker peak running |
| --- | --- |
| deepseek | `teacher-deepseek-mm` 16 and 16 (both at the in-flight cap), scale155-1 6 and 8, scale155-2 10 and 6 |
| mistral | mm 2, scale155-1 **no traffic**, scale155-2 11 |

After the router landed on the first deepseek runner root (`bulk-v6-teacher-deepseek-s5`, relaunched by
driver-widen at a shard boundary), a 12-sample window at 10-second spacing (11:32-11:42 UTC):

| alias | replicas | running mean total | spread of per-replica means | replicas at zero |
| --- | --- | --- | --- | --- |
| deepseek | 3 | 22.2 | **0.5** | 0 |
| mistral (not yet on the router) | 3 | 24.0 | 5.1 | 0 |
| ergo (not yet on the router) | 3 | 58.4 | 19.9 | 0 |
| kimi (not yet on the router) | 5 | 56.9 | 24.9 | 0 |

The remaining four deepseek roots move at their own shard boundaries. The window also contains new
driver streams, so the attribution here is "the router's first root is live and deepseek is even", not a
controlled A/B.

## Layer 3 dry run

`autoscaler.py --once --dry-run` in-region on cw-rno2a read deepseek at 3 replicas, 3 running, 149
unclaimed shards and mistral at 3 replicas, 10 running, 227 unclaimed, and held both (no queueing, so no
action). The live job `/benfeuer/autobalance-rno2a` runs the same pass every 180 s; it is holding.
Teachers without a published queue (ergo, kimi, glm, hy4) hold with "remaining work is unknown", and a
teacher whose vLLM series the regional Finelog has not scraped in the window holds as well.

The completion-marker scan had a live-only defect: seed shard ids embed the teacher label (`v4.1`), and
splitting a marker name at its first dot never matched a planned id, so every shard read as unclaimed.
It now strips only the marker's final suffix; deepseek reports 149 of 157 unclaimed and mistral 227 of 235.

## Decisions

- **Layer 1 lives in `marin.inference`, not in a teacher script.** The rollout clients and the broker
  both import it; nothing is per teacher.
- **Cooldown instead of eviction.** A registration that fails its metrics probe is skipped for 60 s; the
  controller's own endpoint lease already removes a dead task within ~10 minutes, and the resolver does
  not need to unregister anything.
- **Proxy registrations are healthy with unknown load.** A brokered proxy answers `/metrics` without vLLM
  gauges; treating that as unhealthy would strand every brokered alias.
- **KV gate uses hysteresis (95/85).** A full engine stops pulling instead of accepting work it will
  preempt; a failed probe never gates.
- **Layer 2 leases use `rigging.filesystem.distributed_lock`.** S3 conditional writes already ship in
  `finestore`, `model_cache` and task-curation; the queue reuses them instead of inventing a lock.
- **The autoscaler only cancels roots it created.** It records every auto root in its own state; lane
  roots and guard roots are never candidates for retirement.

## Layer 2 contract

- Cross-region claim proof: one runner in cw-rno2a and one in cw-us-east-02a claimed from the same
  rno2a-hosted mistral queue at the same time and received two different shards, then released them.
- Conversion protocol (agreed with driver-widen after a near-miss): a plan grows one converted stream at
  a time. The static root stops at a shard boundary and is confirmed gone from Iris, then its slice is
  appended, then the claiming root launches. Until its conversion, a slice is not published at all, so
  the autoscaler's unclaimed count cannot include work a static root is doing; both teacher plans were
  removed while their slices are still owned. Ownership must be read from live Iris roots, never from
  which job names have ended: a relaunch under a new prefix keeps the same slice, and calling a slice
  free from name history almost let two runners write the same rollout parquet. While a slice waits in
  the plan for its conversion, the unclaimed count overstates available work by that slice.
- Queue root: `<root>/queue/<teacher>/` with `plan.json` (release, source manifest, shard count, digest),
  `plan.jsonl` (ordered rows), `claims/<shard>.json` (lease), `done/<shard>.json` (completion receipt).
- The plan is published only from a manifest whose exclusion proof already passed; `source` and `release`
  are recorded in every completion receipt, so the lead's receipt chain stays intact.
- A shard is owned by the claim that holds a live lease; a stale lease (90 s without a heartbeat) is taken
  over by the next claimant. Completion writes the receipt (owner root, region, rollout object, rows)
  before releasing the lease, so the owner record and the rollout parquet always agree.
- `owner_check.py` stays valid for existing receipts; the queue report adds the same owner/rollout pairing
  for shards claimed through the queue.

## Layer 3 contract

- Runs as a small in-region CPU job on `cw-rno2a` and `cw-us-east-02a` only; every action is interactive.
- Telemetry: Finelog `marin-cw` / `telemetry_v1.vllm`, aggregated per `model_name`: `num_requests_running`,
  `num_requests_waiting`, `kv_cache_usage_perc`, `queue_depth`, and counter deltas for
  `request_queue_time_seconds_sum`, `e2e_request_latency_seconds_sum`, `generation_tokens_total`.
- Scale up when a teacher's aliases queue (waiting > 2 or queue-time share > 20% of e2e) for two
  consecutive passes and its queue still has unclaimed shards.
- Scale down when the queue has no unclaimed shard and the alias has shown no running, waiting or
  generated tokens for three consecutive passes.
- Adds and retires whole single-instance roots behind the same endpoint name (the overlap-root swap
  fleet-widen-2 uses); free nodes first, then interactive priority preempting batch/scavenger work.
- Caps per teacher per region, cooldowns after every action, and one JSON action record per change.

## Coordination log

- 2026-12-25 06:10 UTC: asked driver-widen and fleet-widen-2 for root ownership, the manual rebalance
  routine, and the exclusion/owner contract. Both answered; neither has routing code in flight.
- 2026-12-25 06:50 UTC: fleet-widen-2 supplied the layer-1 before numbers above and the overlap-root swap
  procedure. driver-widen supplied the static manifests and `owner_check.py` / `prove_redeal.py`
  semantics, and warned that a `running == 0` read can be a packing shard.
