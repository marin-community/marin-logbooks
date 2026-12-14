---
title: "Refill and staleness for Big Mochi"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/142"
related_issues: ["https://github.com/marin-community/marin/issues/13395"]
research_branch: "codex/142-mochi-refill"
marin_base_revision: "9fc09122c41f3e8890b39814a0544caf08adb225"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: complete
---

# Refill and staleness for Big Mochi

**[Decision and evidence](#2026-12-14-2230-utc--decision-on-the-five-family-recipe)** · Use completion refill, eight dispatch batches, an age limit of 16 for throughput and no centering. Learning at 16 is unresolved. The mixed recipe and ten racks remain untested.

## Question and decision criteria

How much learner wait remains when a complete group can fill the next open slot in its family? Does starting prompts sooner improve trained loss tokens/s? Does top-8 score centering let us train on older tokens?

The [plan](https://github.com/marin-community/marin/issues/13395#issuecomment-7701605630) compares three refill rules under the same active response and outstanding work limits. Every training group contains eight responses to one prompt. Every update has exact family counts. Count age from the generating policy version to the version entering the optimizer step. Publish each update.

Prefer the simplest policy and smallest age limit within 5% of peak useful throughput if learning holds. From the age comparison onward, pair 100 Eval Lite tasks at baseline, midpoint and end. Compare changes at matched training token counts and per allocated GPU-hour. Quantify uncertainty. Keep a close learning comparison open.

## Baseline

In [the full-batch run](https://github.com/marin-community/marin-logbooks/blob/377917dd982e8a18a5ba207ea5b5458802497ccf/logbooks/140-mochi-levanter/notebook.md#L154-L166), 64 learner and 128 inference GB200s trained 32 groups per update. Updates 2–20 spent 1,685 of 2,140 seconds outside evaluation waiting for rollouts. [Evaluation also drained training work](https://github.com/marin-community/marin-logbooks/issues/140#issuecomment-7700351203). Report both time windows.

## Entries

### 2026-12-14 14:27 UTC — Freeze the starting points

| Input | Marin revision |
| --- | --- |
| [Levanter integration](https://github.com/marin-community/marin/pull/13398) | e3146bc029d9c309dce459246c0f36f8aed8791e |
| [Rolling quotas](https://github.com/marin-community/marin/pull/13241) | 14acd981aacbcfd8a11611b596d85425bdc01b4d |
| [Full Big Mochi](https://github.com/marin-community/marin/pull/13199) | 2acd8b174cdaa2103ecf69d8463d453f8e923db5 |
| [Score centering](https://github.com/marin-community/marin/pull/13402) | fd43d9bfb94fafdbf722c55bd04de140663710cb |

The objective and its tests match between the integration and score centering branches. Use the integrated copy. Keep compiled vLLM, plain decoding, routed expert replay and SFT step 400407. Start on the six single-turn families. Add CalibForge before judging feasibility at 128 groups with 36 inference engines.

Replay historical response times on CPU. In parallel, check packing, memory and warm update time on a single learner rack with saved 128 × 8 inputs. These checks cannot establish learning or live scheduler performance.

### 2026-12-14 14:44 UTC — 128 × 8 fits on one learner rack

The [learner replay](evidence/learner.json) on 64 GB200s trained 21,413,330 loss tokens in 159.25 seconds across warm updates 2–4, or **134,466 loss tokens/s**. Including input reads and compilation gives 79,880 loss tokens/s for the same three updates. The benchmark's own rate counts all nonpadding tokens. Each saved batch held 128 prompts × 8 responses. The learner packed these 1,024 sequences into 32 rows of 262,144 tokens. Peak device memory was 110.96 GiB. No expert assignments dropped.

| Update | Saved batch | Loss tokens | Read s | Compile s | Train s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 7,006,444 | 30.84 | 33.35 | 71.00 |
| 2 | 3 | 7,203,443 | 46.47 | 0.01 | 55.03 |
| 3 | 2 | 7,006,444 | 30.60 | 0.01 | 52.81 |
| 4 | 3 | 7,203,443 | 31.74 | 0.01 | 51.40 |

Use [source b9d49cd](https://github.com/marin-community/marin-logbooks/tree/b9d49cd676f965ace2dbbfbc7e66aa4e83a4cf9d) and the [benchmark launcher](../../experiments/post_training/mochi_levanter/README.md). The [Iris coordinator](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-replay-1214a) was `/romain/da9-mochi-replay-1214a` on `marin` targeting `cw-us-east-08a`, interactive priority, 16 hosts with four GPUs each, no retries. The GPU job was `grug-train-mochi-levanter-replay-ppo-2026.12.14.91401`. Its 16 task attempts took 7,588.912 host-seconds in total, including setup. **8.43 allocated GB200-hours** so far. Planning and local checks used CPU only.

```bash
python -m experiments.post_training.mochi_levanter.benchmark --workload replay \
  --objective ppo --replay-passes 2 --context-parallel 16 --microbatch-rows 4 \
  --bank-root "$BANK" --version 2026.12.14.91401 --run
```

The [saved inputs](https://wandb.ai/marin-community/marin-rl/runs/ac12b5b6bada) require authorized access. Use the [pinned manifest and reconstructed routes](../../experiments/post_training/mochi_levanter/replay_bank.py) under `BANK`. Reusing the two equally sized packs avoids a shape change in the warm window. This checks learner capacity. It leaves online weight exchange, exact routes from serving and the longer tool contexts untested.

### 2026-12-14 14:49 UTC — The tool mix changes the simulation

The [432 simulations](evidence/simulation.csv) support testing all three rolling rules. A limit of 8 expires a group when the earliest eligible training update is more than eight policy updates after dispatch. On three racks with six families, releasing individual responses cut idle capacity but roughly doubled expiry compared with group refill. Full batches had the highest rate at 8. Adding CalibForge reversed the result. All three rolling rules beat full batches by about 19% and were within 1% of each other.

| Mix | Rule | Idle slots at 8 | Expired groups at 8 | Tokens/s at 8 | Tokens/s at 16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Six | Full batches | 33% | 0 | 15,577 | 15,577 |
| Six | Group | 33% | 398 | 12,956 | 15,559 |
| Six | Prefetch | 9% | 859 | 14,706 | 17,109 |
| Six | Completion | 9% | 853 | 14,731 | 17,106 |
| Seven | Full batches | 77% | 0 | 4,329 | 4,329 |
| Seven | Group | 67% | 190 | 5,133 | 6,702 |
| Seven | Prefetch | 67% | 183 | 5,154 | 6,712 |
| Seven | Completion | 67% | 183 | 5,154 | 6,712 |

Each row averages three seeds and 100 updates per seed on three racks. Rates exclude update one and count generated tokens in accepted groups before loss masking. Expiry and idle slot fractions cover the whole run. We assumed 20 s for training and publication on three racks and 65 s on ten. Each case also ran at half and twice that duration. The assumed 65 s leaves about 12 s over the measured 53 s of pure training. Publication is still unmeasured at ten racks. The simulated seven-family runs there at limit 16 spent about 81% of warm time waiting at 65 s. This supports keeping one learner rack in the live test.

[Replay](replay.py) uses historical per-response times, including grading and the pauses of the original jobs. It resamples within family with replacement, retries a stale group once using the same trace and counts age from dispatch. It cannot predict new batching speeds, actual loss-token ages or learning. Prefetch queues up to twice the active group count. Completion frees a new prompt after eight responses finish across groups. All arms allow four batches of active responses and eight batches of outstanding groups. Each family has a fixed share of those eight batches.

Use [31cfdeb](https://github.com/marin-community/marin-logbooks/tree/31cfdeb7fca51b2d8347e20764b7e7a868db0b88) for six families and [0b425d9](https://github.com/marin-community/marin-logbooks/tree/0b425d954f0905749501c28a66121d58b014dcf0) for seven. [Extraction](traces.py) reads restricted FineStore snapshots. The first tool join incorrectly required generated tokens to equal the full response length. Tool observations add response positions. The corrected join checks identity, elapsed times, and the upper bound on generated tokens. It matches 192 distinct consumed groups.

| Trace | Attempt | FineStore commit | Groups |
| --- | --- | --- | ---: |
| b128 | a49e670230eb | 132b33c724eb4e7e99910764a5caf9ec | 996 |
| t19b | a6481da8e147 | 15e712a49cb0460d9029c6ab53bb4e8f | 2,120 |
| tools | a12d2e849c65 | ecdf208698094ba892ee1b659a608465 | 192 |

Give each JSON manifest its archive `uri`, `attempt` and `commit`. Include the locked UID-to-family map as `families` for the two single-turn archives. For tools supply the retained `dispositions` and `calls` timing projections for arm B. The script projects token IDs and timestamps, without reading message text. Use the repository's CPU environment with CoreWeave read access.

```bash
L=logbooks/142-mochi-refill
for name in b128 t19b tools; do
  python "$L/traces.py" "$TRACE/$name.json" "$TRACE/$name.times"
done
for mix in six seven; do
  python "$L/replay.py" "$TRACE" --mix "$mix" --seeds 3 > "$TRACE/$mix.jsonl"
done
```

### 2026-12-14 14:56 UTC — Start the refill comparison

[Selection b65b96c](https://github.com/marin-community/marin-logbooks/tree/b65b96cbd43618397f273cc77e19293c18135523) kept all 68,397 single-turn prompts from Big Mochi `2026.12.14.7614012`. The [selection script](../../experiments/post_training/mochi_levanter/rollout_selection.py) checked the parent lock and each retained digest. The derived manifest SHA-256 is `0178b8bc665998be7e87d3509624824aa501954b28c9f95082e3467944f9b138`. The mixed runs add the other 1,283 prompts.

[7d7a559](https://github.com/marin-community/marin-logbooks/tree/7d7a5595ad7260d47e8e1e33e8ab05c55e37b233) separates the outstanding window from the age limit. A lease lasts until the whole group commits. A running response keeps its slot across infrastructure retries. Prefetch can lease 256 prompts and gates individual starts. Completion reserves eight slots before dispatch. Group refill waits for the group to commit. The three-rack screen uses 32 prompts × 8 responses per update. All rules allow at most four batches of active responses (1,024 slots) and eight batches of outstanding work (256 groups including the current batch). Each update takes 6 Goedel, 5 IF Calendar, 5 IFEval, 7 Polaris, 5 Reasoning Gym and 4 STEM MCQA groups. The mixed quotas in that order are 5, 4, 4, 6, 4, 3 plus 6 CalibForge. Multiply each by four at 128 prompts. A late group can miss its deadline even if some of its tokens came from newer weights. Report lease age and token age separately.


The three CPU trainer checks each completed three updates and resumed to six with exact quotas for two families. The tests used the tiny cat-count policy, four responses per prompt, a two-batch window and limit 1. The three-rack [group refill screen](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214a) has started. Forecast for three 16-update screens is 576–1,008 GB200-hours. The screens omit evaluation. Beginning with the age comparison, use the 100 held-out tasks before training, halfway through and at the end.

### 2026-12-14 15:25 UTC — Two startup failures

The first group run failed before training. The filter removed all rows in the first Parquet row group, leaving a zero-row group. The training loader used that size as its batch size. [47ea203](https://github.com/marin-community/marin-logbooks/tree/47ea203350a19f325db3be10b2882e8492aeb836) omits the empty row groups. The real loader failed on the old file and read all 68,397 rows on the new one. The retained task order and manifest hash matched. The failed start cost 9.46 GB200-hours. [Retry](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214b) uses selection `2026.12.14.91403`.

Separately, the first selection, learner replay and failed group run had an extra directory before `tmp/`. That missed the bucket's expiration rule. The retry writes run output and scheduling traces under a run-specific directory in the bucket-root seven-day prefix. SkyRL's attempt scratch uses its three-day prefix. In the group retry, SkyRL also wrote a prepared-task cache in its usual 14-day prefix.

[The first completion launch](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-completion-1214a) at [f88ac3a](https://github.com/marin-community/marin-logbooks/tree/f88ac3aac24f807eebda1d57c8b5b63d803a7216) tried to change the cache directory through a reserved environment variable. The CPU coordinator rejected it before GPU allocation. [ac9987a](https://github.com/marin-community/marin-logbooks/tree/ac9987abbedfad984aaba15e323963fd868c8581) specifies the cache directory as a launch artifact in the seven-day prefix. I checked the rendered paths and ran SkyRL's launch and task-environment validators for completion and prefetch. [Completion retry](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-completion-1214b) uses that revision.

For the two retries, set `MARIN_PREFIX` to a fresh directory under the regional bucket's root `tmp/ttl=7d/`. On CPU, prepare the selection once at 47ea203. Both revisions read the fixed selection version `2026.12.14.91403` under that prefix. Run each training command in a separate Iris coordinator on `marin` targeting `cw-us-east-08a` with 48 four-GB200 hosts reserved, interactive priority, no retries, a privileged container, and the CPU and dedup extras. Use fresh versions for a rerun. The launch uses plain compiled vLLM and Levanter, seed 20261020, 32 prompts per update, eight responses per prompt, age limit 8 and centering off.

```bash
python -m experiments.post_training.mochi_levanter.rollout_selection

# 47ea203
python -m experiments.post_training.mochi_levanter.scheduling \
  --screen --refill group --updates 16 --tier interactive --hours 3 --version 2026.12.14.91411 --run

# ac9987a
python -m experiments.post_training.mochi_levanter.scheduling \
  --screen --refill completion --updates 16 --tier interactive --hours 3 --version 2026.12.14.91414 --run
```

### 2026-12-14 15:47 UTC — The old traces end early for Goedel

[Big Mochi](../../experiments/post_training/mochi_rl.py) allows 32,768 output tokens for Goedel. The old runs stopped at 16,384. In the three-rack input 1,083 of 1,440 Goedel responses reached that cap. In the larger input 2,270 of 2,936 did. The first live group run completed 187 groups across the other five families before finishing its first Goedel group. Each update needs six.

I ran [432 sensitivity cases](evidence/extended.csv) at [8d698b3](https://github.com/marin-community/marin-logbooks/tree/8d698b389351adac4a525eb6020f3fc2efe2c8e4). I doubled token count and generation time for those capped responses and kept grading time fixed. This tests an assumption about the missing tail. Actual lengths and serving speed will depend on the new model and the other requests in flight.

At 20 s per update on the learner, a limit of 8 and six families, mean simulated warm throughput was 11,365 tokens/s for group refill, 11,190 for prefetch and 11,186 for completion. The first batch waited 24 minutes on average. The time to 16 updates was about 75 minutes before setup and shutdown. These are generated tokens. Compare actual loss tokens in all three live runs before choosing. In the live group run the first weight sync finished about 27 minutes after allocation. In the completion run it took about 20 minutes. Both transfers verified version 0 on 64 trainers and 128 receivers.

```bash
for mix in six seven; do
  python "$L/replay.py" "$TRACE" --mix "$mix" --extend-goedel --seeds 3 > "$TRACE/ext-$mix.jsonl"
done
```

### 2026-12-14 16:01 UTC — Goedel needs an image grader even without tools

**Exclude the two running screens from the decision.** The single-turn recipe left out the image sandbox. The Goedel grader tried Docker, which is unavailable on these workers. This changes rewards, masking and completion times. Both [group](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214b) and [completion](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-completion-1214b) logged the same failure.

In [updates 1–3 of group refill](evidence/no-image.json), all 78 Goedel responses that needed a grader machine failed to start it. The other 66 were submission failures, 65 at the length limit. The five other families had 624 graded answers out of 624. The learner still took three steps and verified each publication. On update 1 the six Goedel prompts supplied 688,128 of 847,738 loss tokens and **zero** tokens with nonzero advantage. The learner waited 1,012 seconds for that batch. Every other family had enough work after 140 seconds.

SkyRL's `graded_row_indices` excludes skipped rows but includes `unavailable`. To reproduce the counts, [join the outcomes](outcomes.py) with the group leases that actually trained. Use the restricted launch receipt and scheduling trace directory from attempt `a751a2c95edb`. The [trace](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py) now includes the grade status, verifier status, stop reason and exception category for every committed response. The [reader](measure.py) reports unknown outcomes for earlier traces. The recording adds no verifier calls.

[63e8d19](https://github.com/marin-community/marin-logbooks/tree/63e8d19ae716829b78342a319085b9154bed498f) enables the same image deployment as Big Mochi. For a new group screen I rendered a launch with the same settings and version `2026.12.14.91415`. I ran [one empty submission](check_lean.py) against the first pinned Goedel task in the SkyRL CPU environment, with the RL Daytona credential mounted. The verifier requested 2 CPUs, 4 GiB of memory and 10 GiB of disk. It returned `graded` and reward 0 in 18.94 seconds, including setup and cleanup. This checks one machine. Check grading under load again in each arm. Keep all three comparisons matched, including the eight-batch dispatch window and the seven-day output prefix.

```bash
python "$L/outcomes.py" "$LAUNCH" "$TRACE" 3 --commit 1fd4a03b05324ec89129549fbf014b2e
python "$L/check_lean.py" "$NEW_RENDERED_LAUNCH"
```

Cumulative usage through 16:00 UTC was 296.6 allocated GB200-hours including learner replay and failed starts. The two incomplete screens account for 278.7. Allow roughly another 500–700 GB200-hours beyond the original forecast for the two retries.

### 2026-12-14 16:16 UTC — Test restart across the combined branches

A CPU restart test failed after committing the latest checkpoint marker. The [Big Mochi change](https://github.com/marin-community/marin-logbooks/commit/311dc8a2385ad71e17959630eb78342e82735889) requires the committed step to keep cleanup from counting unfinished checkpoints. The Levanter driver in #13398 still called the earlier signature. This combination would fail at the first scheduled mixed-task save. The [integration fix](https://github.com/marin-community/marin-logbooks/commit/81ac81ae41ec0622058b14fd893fd4b47405273b) passes that step and updates the restart test to use current prompt inputs. Save frequency and retention stay the same.

In the SkyRL CPU environment, all 16 tests passed. A fake learner tests pending prompt regeneration, reuse of committed responses with their original policy versions, marker write failure and rejection of a changed queue or learner digest. This checks the driver. Native sharded state still needs a check on the mixed run.

```bash
cd vendor/skyrl
pytest -c pyproject.toml -n 0 -q ../../experiments/post_training/mochi_levanter/test_restart.py skyrl-train/tests/test_rollout_buffer.py
```

For [learning comparisons](panel.py) use the same 100 tasks and equal weights for the five families. Compare observed changes and changes at the smaller of the two token counts at each assessment. Interpolate linearly between measured scores, report the interpolation weights and avoid extrapolation. Resample tasks within family 10,000 times, keeping each task together across arms and assessments. Report the 95% interval conditional on these runs, plus a separate range allowing each missing score to lie anywhere in [0, 1]. Neither estimates variation across training seeds. Count allocated GPU time for the entire job, including setup and evaluation. The two diagnostic screens have reached updates 11 and 7. At 16:14 UTC cumulative use including replay and failed starts was 387.7 GB200-hours.

### 2026-12-14 16:20 UTC — A short median step can trip the stall detector

Completion attempt `ab83e47f7523` stopped before update 8, after 168.02 allocated GB200-hours. Updates 2–7 each waited less than 0.3 seconds. On update 8 the learner had 30 of 32 groups. The [admission deadline](../../vendor/skyrl/skyrl-train/skyrl_train/group_admission.py) is five times the median recent step, with a ten-minute floor after startup. The median was 39.34 seconds. After 600 seconds without a new admission the run failed. The error reports 31 seconds, the remaining time on the last individual wait.

The closing snapshot had 190 ready groups. Four were Goedel and the quota was six. Another 44 Goedel groups were in flight. A 32,768-token proof takes over 1,000 seconds at 30 tokens/s. This is a real stall risk even while other groups keep finishing. It also shows why measuring just the first few updates can give a misleading answer.

[Hold the first admission timeout of 1,800 seconds](https://github.com/marin-community/marin-logbooks/commit/284b01d5fe0ca2f855882b4b5c3498d0914e1e9a) for every single-turn arm. This sets the failure deadline. It leaves actual admission, expiry, sampling and the three-hour job bound unchanged. The mixed recipe keeps the original agentic deadline. Before submission the rendered group launch had only this difference from the earlier grader-corrected launch apart from identifiers.

### 2026-12-14 16:38 UTC — What the failed screens tell us about quotas

[Group refill](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214b) finished 16 updates. The learner waited 1,856 of 2,344 warm seconds (79.2%). Goedel was last on all 11 warm updates that waited for a commitment. The other four already had all their groups. The buffer expired 48 groups, all from the five faster families. It closed with 129 ready groups and 95 outstanding leases. On the 28.57 million loss tokens the median age was 5 updates, p95 was 7 and p99 was 8.

**Keep both runs out of the ranking.** Of 768 Goedel responses used by group refill, 379 failed to start a grader. The remaining 389 failed submission, including 384 that hit the length cap. Completion refill lost 169 of 336 to the same grader failure. Its six short warm updates ended just before the long quota wait. The [diagnostic records](evidence/diagnostic-screens.json) include the receipts' hashes, exact revisions, sample counts, per-update verification, outcomes joined to trained groups, timing and allocated task seconds by job (four GPUs per task). The runs cost 273.48 and 168.02 GB200-hours.

The [first corrected group attempt](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214c) stopped at vLLM startup after 11.40 GB200-hours. The TCP store on task 43 failed to bind a reserved port (`EADDRINUSE`). No generation or weight update. The next [completion](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-completion-1214c) and [group](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-group-1214d) attempts use [4fcdf7f](https://github.com/marin-community/marin-logbooks/tree/4fcdf7ffced6ddf3ac5c0d1b16172a609990715c), versions `2026.12.14.91416` and `2026.12.14.91418` respectively. Both have the same resolved SkyRL settings apart from the refill option and per-run paths and names. The secret is mounted by name. Use the root seven-day scratch prefix below. Through 16:36 UTC cumulative use reached 500.0 GB200-hours. Allow roughly 1,200–1,500 through the end of the three corrected screens including earlier attempts.

```bash
export MARIN_PREFIX=s3://marin-us-east-08a/tmp/ttl=7d/da9-mochi-01a274ef
# Run from the Iris coordinator with the matching GB200 reservation and DAYTONA_RL_API_KEY.
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 3 --tier interactive --screen --refill completion --updates 16 --version 2026.12.14.91416 --run
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 3 --tier interactive --screen --refill group --updates 16 --version 2026.12.14.91418 --run
```

For throughput, [compare](compare.py) ratios of summed loss tokens to summed training seconds. Use steps 2–16 as primary, with a separate cold step, the full run, steps 2–8, steps 9–16 and successive four-step windows. Resample consecutive blocks of 4 and 8 steps with wraparound, both independently and with aligned starts. A block can include an entire quota wait. Use these ranges to check sensitivity to the timing of waits. With one short run per rule they cannot establish repeatability.

[Marin #13440](https://github.com/marin-community/marin/pull/13440) exposes the dispatch limit on main's rollout policies. Its upper bound is the old default, age limit plus one. Full batches still tie age to their assigned batch. The experimental rolling implementation combines this control with the quotas in [#13241](https://github.com/marin-community/marin/pull/13241). [Marin #13439](https://github.com/marin-community/marin/pull/13439) reports the verified version and counts of trainers and receivers. A receiver is a GPU rank. At ten racks check for both the planned 36 engines and 576 verified receivers.

The dispatch branch passed 155 focused tests. One additional CPU worker test expected a ready group at the instant it saved, and failed that precondition twice. It failed at the same assertion without the dispatch changes. In a local fixture I waited for one ready group before taking the scheduled snapshot. It restored one committed group and three pending prompts and reached step 3. A separate tiny run with a two-batch window and age limit 2 restored eight pending prompts at step 3 and completed six updates.

### 2026-12-14 16:51 UTC — Verify restart and separate evaluation time

The native [recovery test](../../experiments/post_training/mochi_levanter/test_recovery.py) at [52c4b15](https://github.com/marin-community/marin-logbooks/tree/52c4b15181eb35955bb75b47fde060f1af7455a3) restored a small learner across four CPU devices. The next PPO update reproduced the state digest and metrics exactly, including offloaded optimizer state. Perturbing the state, loss or gradient norm broke the check. This and the launch tests passed 15 cases in 69 seconds. The live save audit and the 64-rank restore path are separate checks.

```bash
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-sync python -m pytest -n 0 -q experiments/post_training/mochi_levanter/{test_recovery,test_scheduling}.py
```

Before the first evaluated run I found that step zero would write the evaluation receipt over the initial weight receipt. [Keep both](https://github.com/marin-community/marin-logbooks/commit/11883b58f907a0d0ac59025a25e4fcf2da033a2b). The driver restart suite passed six tests. The two live screens skip evaluation. At later stages subtract the whole evaluation phase once when computing training throughput. The drain occurs inside that phase. Also report throughput including drain, including all evaluation in the updates and over the full allocation.

[Overlap](overlap.py) compares consumed dataset rows across runs on identical inputs. The first seven updates in the two excluded screens shared 208 of 224 rows. Only 92 were used on the same update. Keep the distinction between sharing a seed and seeing the same prompts at the same time. [Outcomes](outcomes.py) estimates coincident verifier and tool use from all recorded training responses, including responses outside the consumed batches. Count setup and grading at the end of a proof attempt and the whole CalibForge attempt. Also add ten seconds on each side to check sensitivity to cleanup and publication timing. Live, missing or abandoned work can escape this estimate. Check service headroom independently before scaling. Ten local analysis tests passed.

```bash
uv run --no-sync python -m logbooks.142-mochi-refill.overlap --steps 7 --arm group "$GROUP_B" --arm completion "$COMPLETION_B"
uv run --no-sync python -m pytest -q -n 0 logbooks/142-mochi-refill
```

### 2026-12-14 16:57 UTC — Identify the planned checkpoints

Both rendered mixed runs use explicit checkpoint callbacks every 12 of 24 updates. The legacy interval is zero. The single-turn runs have no save callbacks. [The read-only audit](checkpoint.py) checks for a committed marker at both ends of the read, the writer's model and optimizer manifest, trainer and rollout state objects and the exact learner mesh. It reads the writer's digest from metadata. A new restore is needed to recompute that digest. Check step 12 while the run is live because terminal retention can remove it after step 24. Both mixed plans passed the callback check. The local analysis suite passed 12 tests.

```bash
uv run --no-sync python logbooks/142-mochi-refill/checkpoint.py "$MIXED/resolved-launch.yaml" 12
```

### 2026-12-14 17:07 UTC — The first eight updates hide the next wait

[Completion refill through update 8](evidence/completion-first-eight.json) trained 18.11 million loss tokens in 1,349 seconds. That is 13,429 tokens/s including the first update, or 60,944/s for updates 2–8. The first update waited 1,000 seconds. Goedel's last group committed **887 seconds** after the last other family. The next seven updates together waited 1.50 seconds. All 64 learner ranks and 128 receiving ranks verified each publication. Keep running to see the next wave. At 17:06 UTC the job had used 123.48 GB200-hours and the experiment had used 691.49 including the other live job.

The Goedel quota consumed all 48 initial groups. Of 384 answers, 181 failed submission. The grader handled 202. Candidate compilation failed on 192, timed out on two and crashed on one. Seven reached verification and were rejected. One other response hit a verifier timeout. Its 24,537 positions contributed zero loss tokens. [Count proof outcomes](outcomes.py) from the grader's fixed status labels, including only the last attempt for each trained repetition. The image service worked for these tasks, though this batch contains no positive control.

Goedel provided 9.54 million loss tokens with no outcome variation. Three of those tokens had nonzero advantage. The recipe can penalize a reasoning marker on a single token even when all eight rewards are zero. Overall 5.43 million tokens had nonzero advantage. Report both rates. Keep the rule, quotas and data fixed.

The first rejection for age happened on update 5. At rejection the STEM group was three versions old. Its earliest open STEM slot would give it age nine. This discarded 8,176 eligible loss tokens in a group with varying rewards. The retry was ready at step 8. [Reconstruct](measure.py) the next slot from successful admissions, keeping the age at rejection distinct from age at use. The 15 local tests include filled future slots, time spent waiting for the last family alone, and the proof outcome parser.

### 2026-12-14 17:23 UTC — Finish the comparison despite the large early gap

[Matched rows and timings](evidence/first-quota-wave.json) for the two corrected runs at 17:22 UTC show why I kept both running. They had trained on exactly the same 256 dataset rows through update 8. Only 102 rows reached the same update. Of 48 Goedel groups, 17 landed on the same update. Over these 384 answers per arm, neither arm had a positive proof reward. Each arm had one verifier timeout. Both were fully masked.

| Refill | Loss tokens over 1–8 | Wait over 2–8 | Loss tokens/s over 2–8 | Loss tokens/s over 1–8 |
| --- | ---: | ---: | ---: | ---: |
| Group | 18,332,289 | 324.75 s | 28,550 | 10,862 |
| Completion | 18,114,451 | 1.50 s | 60,944 | 13,429 |

Completion then waited 837 seconds for Goedel on **update 9**. Its running rate since update 2 fell to 17,885 by update 11. Group had yet to report update 9 at this check. The timing of the next set of proofs matters more than the early speed gap. Do not stop either arm at eight. The first eight steps alone would also miss most early rejections. By update 11 completion had expired 37 groups. Twenty-eight had varying rewards and 1.77 million potential loss tokens. Those counts include work that may be replaced by a later retry.

Cumulative allocation reached 794.3 GB200-hours. The estimate through prefetch remains 1,200–1,500 including startup and failed attempts.

### 2026-12-14 17:32 UTC — Completion refill finished

[Completion](evidence/refill/completion.json) took 192.51 allocated GB200-hours. Startup through the initial weight transfer took 921 seconds. Over updates 2–16 the learner trained 35.25 million loss tokens at **22,966 tokens/s**, including 6,472 tokens/s with nonzero advantage. The warm learner waited for 1,015 of 1,535 seconds (66.1%). Goedel alone accounted for 978 seconds between the last two families’ final commits. Weight transfer took 70.8 seconds including 35.9 seconds of verification. All 16 updated versions reached 64 trainers and 128 receivers. The learner peaked at 113.6 GiB.

Including the first update the rate was 14,010 tokens/s. Including startup and teardown, 10,121 tokens/s or 189,768 loss tokens/GB200-hour. The median loss token age was 5 updates, p95 and p99 were 7, maximum 8. All 4,096 answers matched the archived outcome counts by family. A single masked timeout was the only infrastructure error among consumed answers. No Goedel proof was accepted in the 768 used for training.

The buffer rejected 40 groups for age, all outside Goedel. Twenty-nine carried varying rewards across their eight answers with 1.82 million eligible loss tokens. Thirty retries reached training. The last snapshot still contained 75 ready groups and 149 unfinished, including 42 Goedel groups. Treat these short runs as a comparison at a fixed horizon. Those next proofs could have required another long wait.

[Prefetch](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-prefetch-1214b) took the same three racks after release. It uses [fd18419](https://github.com/marin-community/marin-logbooks/tree/fd18419f02125a9e47e1f89e1b98d76aa0a45dc3), the same prefix as the corrected pair and the same SkyRL settings except for the rule and run paths. Cumulative use was 851 GB200-hours at 17:32 UTC with group and prefetch still running.

```bash
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 3 --tier interactive --screen --refill prefetch --updates 16 --version 2026.12.14.91417 --run
# Use the resolved-launch.yaml and scheduling traces for each completed attempt.
uv run --no-sync python logbooks/142-mochi-refill/measure.py "$TRACE" "$LAUNCH"
uv run --no-sync python logbooks/142-mochi-refill/outcomes.py "$LAUNCH" "$TRACE" 16 --commit "$(jq -r .outcome_audit.commit logbooks/142-mochi-refill/evidence/refill/completion.json)"
```

### 2026-12-14 17:47 UTC — Group refill finished, prefetch restarted

[Group](evidence/refill/group.json) finished 16 updates at 17:43. All 64 learner ranks and 128 inference ranks verified the initial transfer and each of 16 updates. The job took 215.77 GB200-hours. Startup through initial sync took 954 seconds. The warm learner waited 1,414 of 1,926 seconds (73.4%). Goedel closed the quota last 11 times and accounted for 1,413 seconds of the gap from a missing family. Group trained **18,047 loss tokens/s** over updates 2–16, 5,142 with nonzero advantage. Including the cold step the rate was 11,943. Including startup and teardown it was 8,903 or 166,937 tokens/GB200-hour.

All 4,096 outcomes matched the archived event counts. One masked Goedel infrastructure failure. No loss tokens lacked a policy stamp. Median, p95 and p99 ages were 5, 7 and 8. The scheduler rejected 49 groups on age, including 38 with nonuniform rewards (2.13 million eligible tokens). Twenty-four retries trained. At the last snapshot there were 123 ready groups and 101 outstanding, including 42 Goedel groups. Neither arm expired a Goedel group.

Of 512 prompts per run, group and completion shared 506. Only 219 trained in the same update. **All 96 Goedel prompts matched**, 36 in the same update. Their loss tokens were similar (19.14 vs 19.23 million). Neither arm saw a positive proof reward. The six nonzero-advantage proof tokens in each run are consistent with the [0.1 reasoning marker penalty](../../vendor/skyrl/skyrl-train/skyrl_train/trajectory_runners/trajectory_reward_shaping.py#L435). They do not indicate successful proofs. The 16-update throughput difference narrowed considerably beyond update 8. Wait for prefetch before selecting the rule.

The first GPU [prefetch attempt](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-prefetch-1214b) lost 12.00 GB200-hours before generation. Task 39 failed to bind TCPStore port 21452 at 17:32:49, despite the allocator leasing 21449–21454. A separate 08a worker allowed automatic ports from 10240 through 65535. Its excluded ranges did not cover the [20000–23999 pool](../../lib/rigging/src/rigging/port_lease.py). That allows the [documented race](../../docs/references/rl-launching.md#L181), though we did not observe which socket won either collision.

The [retry](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-prefetch-1214c) runs [eacddca](https://github.com/marin-community/marin-logbooks/tree/eacddcae5aaa24cfa3e640781a4af2efa41b3dc1). The resolved training settings match group except for refill and run-specific paths. Its prepared cache, traces, job outputs and unused checkpoint and export roots all use the same seven-day prefix at bucket root. Cumulative allocation reached 900.77 GB200-hours at 17:44. Forecast through prefetch remains below 1,500.

For the evaluated runs only, enable two [engine pool startup retries](../../vendor/skyrl/skyrl-train/skyrl_train/entrypoints/main_base.py#L249). The retry stays inside the existing 1,800-second engine startup deadline. It does not retry training, create another Iris job or change the screen. [Five CPU cases](check_startup.py) exercise success, failure classes and deadline exhaustion with mock actors. Twelve preset and metric tests pass. The normalized age-8 launch plan changed only `trainer.model_load_retry.max_retries` from zero to two. No shared configuration changed.

```bash
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 3 --tier interactive --screen --refill prefetch --updates 16 --version 2026.12.14.91419 --run
uv run --no-sync python -m logbooks.142-mochi-refill.overlap --steps 16 --arm group "$GROUP_D" --arm completion "$COMPLETION_C"
uv run --no-sync python -m pytest -q -n 0 experiments/post_training/mochi_levanter/test_scheduling.py
(cd vendor/skyrl && PYTHONPATH="$PWD/skyrl-train:$PWD/skyrl-gym:$PWD:$PWD/../.." uv run --frozen --extra cpu --extra telemetry --group dev python -m pytest -q -o addopts='' ../../logbooks/142-mochi-refill/check_startup.py)
```

### 2026-12-14 18:08 UTC — Check the native reader against the pinned input

The [header reader](https://github.com/marin-community/marin-logbooks/blob/37c30ca1c7ad9bb7471320283de3082b9da964db/logbooks/142-mochi-refill/checkpoint.py) uses the same storage driver as the learner. On the native SFT input, [all 94 headers](evidence/sft-reader.json) matched the manifest. The reader opened 36 parameter entries, 56 optimizer entries, one pending-beta entry and one scalar step. It read only the scalar value (400407). The export request hashes canonical JSON. The file hash is different. Compare the manifest's chunks with TensorStore's **write** grid. The read grid can be smaller. The focused analysis suite passed 19 tests.

This checks that the loader can open the existing store and verify the shapes, types and chunk grid. It cannot detect corrupt tensor blocks without reading them. For the scheduled mixed saves, check the marker before and after reading, the writer's attempt, model, mesh, provenance, rollout state and headers. [The earlier 64-rank recovery](https://github.com/marin-community/marin-logbooks/blob/377917dd982e8a18a5ba207ea5b5458802497ccf/logbooks/140-mochi-levanter/notebook.md#L41-L84) and the four-device test above give separate evidence of digest agreement. The earlier replay used context parallelism 4 and expert parallelism 16. This online layout uses 16 and 4. The two revisions share identical recovery, checkpoint and serialization code, but differ in learner code. No extra save or export.

```bash
# Run from repository root. SFT is the native source from the step-400407 export request.
JAX_PLATFORMS=cpu uv run --no-sync python -m logbooks.142-mochi-refill.checkpoint --sft "$SFT"
# Use the module form with the native launch file for the scheduled step 12 or 24.
JAX_PLATFORMS=cpu uv run --no-sync python -m logbooks.142-mochi-refill.checkpoint "$MIXED/resolved-launch.yaml" 12
```

### 2026-12-14 18:20 UTC — Queuing a prompt and starting its responses

[All three rules through update 8](evidence/refill/first48.json) consumed the same 256 prompts. Only 105 landed on the same update between prefetch and completion. The [timing comparison](https://github.com/marin-community/marin-logbooks/blob/9c43f266b49f3decd5eb2a50d3c5d0a11c713756/logbooks/142-mochi-refill/proof_timing.py) follows each of the 48 required Goedel prompts. Times below start at the initial weight publication. An answer starts when the rollout worker has its slot. Timing includes the wait for inference, generation, tool use and grading. A prompt commits after the final answer and group processing.

| Refill | Last prompt issued | Last answer started | Last group committed | Warm loss tokens/s | Including step 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Group | 557 s | 557 s | 1,657 s | 28,550 | 10,862 |
| Prefetch | 2 s | 207 s | 1,320 s | 60,884 | 13,639 |
| Completion | 200 s | 200 s | 1,241 s | 60,944 | 13,429 |

The [prefetch worker](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L650-L659) queued all these prompts almost immediately. One prompt waited 205 seconds for its last answer to get a slot. Prefetch and completion ended up within 0.1% on warm throughput through eight updates. The cutoff excludes the second set of 48 proofs. The first eight alone cannot choose a winner. The prefetch run had one masked proof error and no positive proof reward in eight updates.

**Decision rule before reading the second half of prefetch.** Compare loss tokens/s over updates 2–16. Check cold-inclusive rates, rates with startup, nonzero-advantage rates, the last eight updates, expired work and the unfinished tail. Among rules within 5% of the warm peak, prefer group, then completion, then prefetch. Group needs only the original group commit. Completion returns individual slots and needs one reservation per prompt. Prefetch also needs a permit round trip per response and more pending requests at the buffer. Verify learning in the age panel. This is a screen on one seed.

The cost across all attempts was 1,014 GB200-hours at 18:19 UTC. The forecast through refill remains below 1,500. Allow another 768–1,344 for the first two evaluated runs, subject to measured evaluation time.

```bash
uv run --no-sync python -m logbooks.142-mochi-refill.overlap --steps 8 --arm group "$GROUP_D" --arm prefetch "$PREFETCH_C" --arm completion "$COMPLETION_C"
# On the complete 16-update traces, the 1-8 block reproduces the proof timing above.
uv run --no-sync python -m logbooks.142-mochi-refill.proof_timing --arm group "$GROUP_D" --arm prefetch "$PREFETCH_C" --arm completion "$COMPLETION_C"
```

### 2026-12-14 18:43 UTC — Use completion refill for the age comparison

Start another prompt when **any eight responses** have returned their slots. Keep all eight answers to a prompt together at training. [Completion](evidence/refill/completion.json) led on all four time windows below. [Prefetch](evidence/refill/prefetch.json) finished within 2% on warm speed. Use the simpler of those two. [Group refill](evidence/refill/group.json) missed the 5% band. This decision is specific to this recipe and these runs.

| Rule | Warm loss tokens/s | Warm with nonzero advantage/s | Wait | Updates 9–16 | Including step 1 | Whole allocation | GB200-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group | 18,047 | 5,142 | 73.4% | 13,317 | 11,943 | 8,903 | 215.77 |
| Prefetch | 22,544 | 6,413 | 66.8% | 13,933 | 13,780 | 9,994 | 192.25 |
| Completion | 22,966 | 6,472 | 66.1% | 14,633 | 14,010 | 10,121 | 192.51 |

Warm denotes updates 2–16. All rate columns count loss tokens/s. Whole allocation includes setup and teardown. There was no evaluation. [All attempts](evidence/refill/allocations.json) cost **1,083.31 GB200-hours**. The learner replay used 8.43, failed or excluded attempts 474.36 and the three valid screens 600.52. Sum the elapsed seconds of every GPU task attempt, multiply by four GPUs per host and divide by 3,600. CPU coordination, replay simulation, tests, validation and reviews added zero GPU-hours.

![Warm throughput and per-update rollout waits for the three refill rules](evidence/refill/throughput.png)

[Timing the same proofs](evidence/refill/proofs.json) explains most of the gap to group refill. All 48 prompts for updates 9–16 matched across runs. Between group and completion the same prompt finished last. The response that finished last took 1,170 and 1,161 seconds respectively. It started 1,821 and 1,424 seconds after the initial publication. A 397-second earlier start accounts for most of the 406-second earlier group commit. Prefetch finished its final required proof group 11 seconds after completion. In the full [prompt comparison](evidence/refill/overlap.json), prefetch and completion shared 506 of 512 rows. Only 244 trained in the same update.

**The 66% remaining wait matters more than the small lead.** In completion, 978 of 1,015 warm wait seconds fell in gaps when Goedel alone was missing. The 79% full-batch result used a different workload and time window. It is historical context. Across all three screens, each used 768 Goedel attempts, with zero positive proof grades and four masked infrastructure failures in total. The raw throughput includes these long, mostly zero-advantage proofs. We cannot claim learning gains from the speed comparison.

[Block sensitivity](evidence/refill/comparison.json) uses 10,000 circular draws. For the prefetch/completion warm speed ratio, the middle 95% was 0.919–1.020 for four aligned updates per block and 0.933–1.015 for eight. Independent block starts span 0.263–3.633 and 0.313–3.038. Each arm has only two sets of proofs and one seed. The aligned resampling assumes common phases. Independent resampling can count the long wait in just one arm. Neither estimates variation across new runs.

The final prefetch run verified all 128 recipients and 64 trainers on every publication, matched all 4,096 recorded outcomes, and incurred 1,032 warm seconds waiting. It dropped 41 groups for age, 34 with differing rewards and 2.16 million eligible tokens. Twenty-four retries trained. It ended with 75 ready and 149 outstanding, the same counts as completion. The observed Goedel verifier peak was 18, or 63 with an extra ten seconds on both ends.

[Controls](evidence/refill/controls.json) match apart from the refill rule and run-specific IDs and destinations. All 48 updates reported the [MuonH rates](../../experiments/post_training/mochi_levanter/hero_optimizer.py), 1e-5 and 2.3076923e-6, with momentum configured at 0.95 and no weight decay. Router replay hit 100%, with zero assignment drops. PPO clipping was zero. The truncated importance weight cap of two affected 429, 412 and 414 tokens respectively. [Audit code](https://github.com/marin-community/marin-logbooks/tree/6f0603ae976b65a1a4fb0d5fdb71aee3c740085b/logbooks/142-mochi-refill) parses the JSON-formatted launch records as JSON. The YAML parser treated some exponential learning rates as strings. The native runtime reported the intended numeric values. All 20 focused analysis tests pass.

```bash
L=logbooks/142-mochi-refill
D=$L/evidence/refill
uv run --no-sync python "$L/compare.py" --arm group "$D/group.json" --arm prefetch "$D/prefetch.json" --arm completion "$D/completion.json"
uv run --no-sync python -m logbooks.142-mochi-refill.controls "$GROUP_D" "$PREFETCH_C" "$COMPLETION_C"
uv run --no-sync python "$L/refill_plot.py" "$D/throughput.png" "$D/group.json" "$D/prefetch.json" "$D/completion.json"
```

Proceed to the matched 32-update pair. Both plans use completion, constant dispatch of eight batches, 1,024 active slots, 256 outstanding groups, no centering and Eval Lite before training, at 16 and at 32. Neither has checkpoints or exports scheduled. Dry plans validate the seven-day output, trace, prepared cache and checkpoint roots. Their only differences after removing IDs and paths are expiry and the approved priority split. Forecast another 768–1,344 GB200-hours.

### 2026-12-14 18:45 UTC — Start the age comparison

Launch [9b19fcf](https://github.com/marin-community/marin-logbooks/tree/9b19fcf5fa75b3548647ca741e51ababc69be141) on Iris `marin`, `cw-us-east-08a`. Both CPU coordinators and their 48-host GB200 children use the listed priority. The [age 8](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age8-1214a) and [age 16](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age16-1214a) coordinators started 11 seconds apart. The children have disjoint sets of three full racks. At 18:42 the queue had no pending workload. The US tool account had room for 1,228 additional sandboxes of two CPUs, 4 GiB memory and 10 GiB disk. We counted at most 18 simultaneous training graders in a completed screen.

```bash
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier production --refill completion --age 8 --top-k 0 --updates 32 --version 2026.12.14.91421 --run
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier interactive --refill completion --age 16 --top-k 0 --updates 32 --version 2026.12.14.91422 --run
```

Use the [panel analysis](panel.py) on the two terminal records in increasing age order. Match tasks and protocols and compute changes at the smaller cumulative token count, interpolating only between recorded panels. Report raw endpoints, change per 1,000 allocated GB200-hours, matched coverage, missing-score bounds and paired task intervals as well. The unit for resampling is one task within its family, shared across arms and times. If the age-16 run trains loss tokens older than eight, repeat both limits with top-8 centering. For a possible test of 32, count expired groups with different outcomes and eligible loss tokens at 16 separately from unconsumed work at teardown.

### 2026-12-14 18:50 UTC — Verify matched inputs before evaluation

The two recorded launches use the same training and evaluation inputs. Their SkyRL settings differ only in expiry and per-run paths. Attempt IDs are `a2a3b879395e` (age 8) and `aae530ad48be` (age 16). The [comparison recipe](panel.py) hash after removing the treatment fields and output paths is `d9d24d44f4f30a2fa8fb08cfc3ae25fbd1c7dcf5872ee009c297c217385af64f`. The prepared training cache hit in both. All disposable destinations remain on the bucket-root lifecycle rules. Age 8 took another 127 seconds to get its last Ray node after 47 of 48 were ready. Charge it to startup.

Read the held-out input directly. The 100 unique task IDs and raw specifications hash to `79284b287938c9e916677c33c5c0c93249a5227bbec85f57c6408a5eb14ff347` using the [recorded task set encoding](../../experiments/post_training/rl_measurements.py#L148-L156). There are 35 scientific reasoning, 19 structural, 18 competitive coding, 17 general and 11 agent tasks. Give each family 20%. Both requests have one answer per task, temperature 0.7 and top-p 1. Check the actual answer coverage at each evaluation.

### 2026-12-14 19:05 UTC — Remove Goedel from the remaining ladder

Goedel leaves the launch mix. The completed refill comparison still describes the old mix. Its proof waits dominated, so the measured differences need not transfer. Keep its completion winner and restart the age comparison from SFT 400407. At 19:00 UTC both original age jobs stopped before training. All 96 GPU worker records have end times. [The ledger](evidence/stopped-ages.json) includes their 48.88 and 48.35 GB200-hours, bringing total use to 1,180.54. Budget another 768–1,344 for the pair at the planned 2–3.5 h per run.

[Prepare](../../experiments/post_training/mochi_levanter/rollout_selection.py) the training input once per stage. Use the same locked Big Mochi parent. Remove all 940 Goedel tasks, reserving 1,283 CalibForge tasks for the mixed stage. The first stage passes the membership, digest and nonempty row-group checks for 67,457 tasks. Its sorted task hash is `8c514dfc3a38ae9954a7efe032b51fb67f5ee97bc1b9812d8f93f6ca81ad3013`. Use a new task identity and prepared cache directory. Eval Lite stays fixed.

Redistribute the old quotas in proportion to the remaining counts. Give the leftover slots to the largest fractional remainders at 32 prompts. Keep eight responses together. Repeat the 32-prompt block four times at 128.

| Stage | IF Calendar | IFEval | Polaris | Reasoning Gym | STEM MCQA RIMA | CalibForge |
|---|---:|---:|---:|---:|---:|---:|
| Single | 6 | 6 | 9 | 6 | 5 | 0 |
| Mixed | 5 | 5 | 7 | 5 | 3 | 7 |

Use versions 2026.12.14.91425 and 2026.12.14.91426 for ages 8 and 16 respectively. Keep the preceding commands otherwise unchanged. Start with centering off. Check the trained age histogram before deciding whether centering is informative. The new 33-test CPU run covers quota rounding and both layouts alongside the analysis tests.

### 2026-12-14 19:12 UTC — Verify the restarted comparison against the saved launches

Both jobs use [9110b6c](https://github.com/marin-community/marin-logbooks/tree/9110b6c772549d5610022ffddacf9e9a7446a448). The [production age 8](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age8-1214b) and [interactive age 16](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age16-1214b) workers started at 19:07:29 and 19:07:34 UTC on separate sets of three racks. Use the same Iris wrapper, placement, runtime and bucket-root scratch settings as the previous age pair.

```bash
python -m experiments.post_training.mochi_levanter.rollout_selection
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier production --refill completion --age 8 --top-k 0 --updates 32 --version 2026.12.14.91425 --run
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier interactive --refill completion --age 16 --top-k 0 --updates 32 --version 2026.12.14.91426 --run
```

The saved SkyRL settings for attempts `a82ad006f18d` and `a821656ec376` match except for expiry and run-specific fields. They reference the five-family data, contain exactly the quotas above and still use Eval Lite at 0, 16 and 32. The 100 task specifications retain hash `79284b287938c9e916677c33c5c0c93249a5227bbec85f57c6408a5eb14ff347`. Neither job schedules checkpoints or exports. I checked the actual output, trace and checkpoint destinations against the bucket-root expiration rule.

The two heads both missed on the same new key and prepared from the same input. [Check all rows](check_selection.py) with the key from each worker log. [Result](evidence/age/cache.json) matches the pinned manifest and source order for every task digest and family. All prompt lengths fit. Rolling admission can still change the training order.

```bash
python -m logbooks.142-mochi-refill.check_selection --key a890432d42686b72fbc195d19b2b4851651ec7ecd1280a2358cbcd3afd653513 "$AGE8/resolved.yaml" "$AGE16/resolved.yaml"
```

The mixed input prepared with `rollout_selection --mixed` also passed the task and row checks. It retains 68,740 tasks, hash `5673b417c88f7df82ce7bb18025d4d6f9131dac462f000314717dc64744b6c2c`. Dry plans use 56 and 224 CalibForge responses per update at three and ten racks respectively. The machine concurrency limit is 224 across 32 workers. Recheck headroom before each mixed stage.

Recompute the original CPU sensitivity table using just the new counts with the existing timing banks. The historical simulation remains at the revisions recorded at 14:49. This analysis cannot replace the age measurements or isolate the effect of removing proofs on live refill speed.

### 2026-12-14 19:17 UTC — Separate the age of the tokens from the time spent waiting

On the completed proof-inclusive screen, much of the age accumulated **after all eight answers were ready**. Count every publication between a loss token's generation stamp and its use. Split this number at the policy version when the group committed to the buffer. In the completion arm, 116.2 million of 161.7 million token-updates (71.9%) happened after commit. Prefetch had 71.5% and group refill 62.0%. These percentages describe policy updates, not wall time. The earlier part includes generation, grading and waiting for the slowest answer. The [split](evidence/refill/age_split.json) reconciles with the original histograms. I verified the old per-stratum and per-step records were unchanged.

The [five-family timing replay](evidence/simulation-filtered.csv) uses [b1cf993](https://github.com/marin-community/marin-logbooks/tree/b1cf99307536faf65052c9789d5cf001924786d7), the same three seeds and the same 100-update cases as at 14:49. Table entries are accepted response tokens/s after the first update, averaged over seeds. The same clocks, grading pauses, pre-mask counts and dispatch ages limit transfer.

| Three racks | Age 8 | Age 16 |
|---|---:|---:|
| Full batches | 11,877 | 11,877 |
| Group | 10,640 | 12,895 |
| Prefetch | 10,227 | 17,588 |
| Completion | 10,283 | 17,588 |

At age 8 the ranking changed. Group now led the rolling rules by 3.5%, despite 42% idle slots compared with completion's 8%. In this model completion expired 1,160 groups on average compared with 313 for group. Age 16 reduced completion expiries to 1.7 groups. It also put completion 36% ahead of group. This is a reason to check actual expiry and useful tokens, not a reason to change refill mid-comparison. Keep completion on both arms.

```bash
for mix in single mixed; do
  python "$L/replay.py" "$TRACE" --mix "$mix" --seeds 3 > "$TRACE/filtered-$mix.jsonl"
done
```

Before predicting a mixed budget, add a second sensitivity case with 224 concurrent CalibForge responses across both layouts. The 32 workers each allow seven. The model pools those slots FIFO, counts waiting responses against the rollout limit and holds the machine from assignment to the end of the recorded response. Actual historical timings can already include queueing. Use it to check risk. It cannot estimate the new live machine lifetime. The 38 CPU tests include the queue, published-version split, quotas and panel analysis.

Both age runs were loading weights at 19:17. Cumulative allocated use was 1,243 GB200-hours including both superseded starts. Keep the 768–1,344 estimate for the pair until training and eval times are known.

### 2026-12-14 19:18 UTC — Check how much the sandbox limit could cost

Each target update now needs 224 CalibForge responses before retries. There are 224 training machine slots for all outstanding batches together. [Sensitivity to that limit](evidence/machine-slots.csv) uses the same timing bank, learner speed and seeds with and without a separate FIFO limit. Use [86ab9c6](https://github.com/marin-community/marin-logbooks/tree/86ab9c638185c4f69b80e03d884d3179316285cf) and run the command below, then omit `--machine-slots 224` for the baseline. Take elapsed seconds at entries 4, 12 and 24 of each history and divide by 3,600. The speed column uses all 99 warm updates.

```bash
python "$L/replay.py" "$TRACE" --mix mixed --seeds 3 --machine-slots 224 > "$TRACE/slots224.jsonl"
```

| Completion | Age | Hours through 4 at 224 | Hours through 24 at 224 | Hours through 24 without the extra limit | Accepted tokens/s at 224 |
|---|---:|---:|---:|---:|---:|
| 1 + 2 | 8 | 0.69 | 3.02 | 2.85 | 4,288 |
| 1 + 2 | 16 | 0.69 | 2.54 | 2.38 | 5,600 |
| 1 + 9 | 8 | 1.77 | 8.48 | 2.95 | 6,242 |
| 1 + 9 | 16 | 1.77 | 8.23 | 2.42 | 6,513 |

These times exclude startup, checkpoints, evaluation, drains and teardown. Holding the full historical response duration against a slot may overstate use. A shared pool can also understate delays when individual workers fill. The 1 + 9 scenario needs about 5,270–5,430 GB200-hours for training alone at the planned cap. Its 4% speed spread between ages is small. Check real machine use, grades, queue time and the full-run forecast after four updates before spending the rest of each allocation. Retain the original mixed-stage range pending live timings.

### 2026-12-14 19:32 UTC — Check the SFT publication and allow for sampling noise

Initial transfer verified version 0 on 64 learner and 128 receiving ranks in each arm. The age-8 run reached it in 1,303 s (19:29:12 UTC) and age 16 in 1,176 s (19:27:10), measured from the first GPU worker. Transfer took 19.4 and 20.3 s respectively. Median load times were 601 and 599 s. A single serving rank took 741 s at age 8. Include the extra startup in cost. Warm comparisons exclude it. Some auxiliary vLLM dashboard records hit a telemetry queue limit. Use scheduler events, learner counters and the native grade archive for measurements. Verify their coverage separately.

The [engine seed](../../vendor/skyrl/skyrl-train/skyrl_train/inference_engines/configuration.py#L46) is the common trainer seed plus a [rank offset](../../vendor/skyrl/skyrl-train/skyrl_train/inference_engines/ray_wrapped_inference_engine.py#L930). Evaluation uses temperature 0.7 with no task-specific seed. Scheduling can change which stream serves an identical prompt. Report the paired level gap **before** training and at equal exposure alongside the primary change-from-start contrast. [The panel test](test_panel.py) includes a nonzero initial gap and equal scores after training. Its intervals describe uncertainty across tasks at these training seeds.

### 2026-12-14 19:40 UTC — Confirm all starting grades and the first real updates

Both launches returned 100 distinct verified scores on the pinned Eval Lite IDs, no retries. Starting evaluation took 356 s at age 8 and 357 s at age 16. The native record adds the run ID, attempt ID, coordinator and worker-job ID to the saved recipe along with a null index. These initially caused a false mismatch. Validate the IDs against their own launch before excluding them from the [comparison](panel.py). The [test](test_panel.py) also checks that changing input artifacts still breaks a match. The targeted suite passed 39 tests.

The first update used exactly 48, 48, 72, 48 and 40 responses from the five families in the table above, all graded. Both updates reached all 128 receiving ranks. There were 177,077 and 159,207 loss tokens at age 8 and 16 respectively. Polaris was the last family to become ready on both initial batches and both second batches. The pair had used 206.70 GB200-hours through 19:39 UTC, bringing DA9 to 1,387.24. It is too early to measure staleness above eight.

### 2026-12-14 19:51 UTC — Older tokens reach the optimizer

**Run the paired centering test after the plain runs finish.** On update 10 at limit 16, 294,837 loss tokens were nine publications old, spread over 144 responses. Of these, 261,430 had nonzero advantage. That includes 192,374 tokens on normally graded responses and 69,056 on failed model submissions. The failure label is a model outcome. No infrastructure-error loss tokens or unstamped loss tokens entered either arm.

[Matched evidence through update 10](evidence/age/through-10.json) uses the five-family selection. Both arms trained on 320 prompts and 2,560 responses. They shared 289 prompt IDs, with 130 reaching the same update. The scheduler can pick different complete groups even with the same ordered source and seed. The 100 evaluation IDs match exactly.

| Limit | Warm loss tokens/s | Nonzero advantage/s | Warm wait | Expired groups | Expired with varying rewards | Oldest trained age |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 13,330 | 8,141 | 67.3% | 33 | 26 | 8 |
| 16 | 15,289 | 9,243 | 64.0% | 0 | 0 | 9 |

Warm covers updates 2–10. In both runs Polaris was the last family ready for six of these updates. The other three had every family ready at publication. With limit 8 the 33 rejections happened at ages 4–8. Their earliest usable family slots implied ages 9–11. The 26 with varying rewards represented 1.68 million eligible loss positions before retries. At limit 16, every token older than eight crossed that threshold after its group committed. Whether the extra eligibility helps learning is still open.

The learner's independently aggregated age-8-or-older count at update 10 was 537,332 at limit 16. The exact histogram splits it into 242,495 at age eight and 294,837 at nine. The [measurement](measure.py) checks every age bucket, finite scores, masks, quotas, router replay and transfer counts. [Archived outcomes](outcomes.py) match by family. The CPU suite passed 40 tests.

```bash
for run in "$AGE8" "$AGE16"; do
  python "$L/measure.py" "$run/trace" "$run/resolved.yaml" --through 10
  python "$L/outcomes.py" "$run/resolved.yaml" "$run/trace" 10 # use --commit with the recorded ID for that arm
done
python -m logbooks.142-mochi-refill.overlap --steps 10 --arm plain8 "$AGE8" --arm plain16 "$AGE16"
```

Cumulative use at 19:50 UTC was 1,457.26 GB200-hours. With current update times allow about 1.5–2.5 hours total per plain run (576–960 GB200-hours together), including startup, evaluation and room for drains. Allow another 768–1,344 for both centered runs. The dry plans change only behavior candidate capture from 0 to 8 at each fixed age. The learner uses those candidates for [score centering](../../experiments/post_training/mochi_levanter/learner.py#L139-L154). Check the cost of capture and the difference between the two age effects.

### 2026-12-14 20:02 UTC — Reconcile the retry counter

[Reconstruct](measure.py) regeneration by prompt ID. The buffer appends retries in rejection order. The loader handles them at the next admission and reports exhausted retries at the next observation. Those events can straddle a trace boundary.

At limit 8 through update 15 there were 107 age rejections of 96 prompts. I confirmed 29 completed regenerations. Twelve trained, six were ready and 11 expired again. Eight of those 11 had reached the loader's metric, with three still in the buffer. The other 67 prompts lacked a completed retry at this point. Their retry may already be running. Limit 16 had no expiry. Its 1,898,450 loss tokens older than eight were 10.8% of its training exposure. The [test](test_measure.py) exercises a retry crossing a metric boundary. Counts reconcile on the three completed refill traces and both current trajectories. The CPU suite passed 41 tests.

### 2026-12-14 20:18 UTC — Correct the age split during evaluation

**Correction to 19:17.** Prefetch accumulated 71.4% of its age after group commit, previously 71.5%. Completion and group refill are unchanged. [Recomputed split](evidence/refill/age_split.json). The update-10 centering decision still holds. All 294,837 age-nine tokens crossed eight after commit under the corrected timing too.

The [trainer](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1155-L1200) resumes serving with stamp 17 after update 16, before the [post-sync snapshot](../../experiments/post_training/mochi_levanter/training_driver.py#L229-L233). The [buffer](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1417-L1418) advances to 17 only after evaluation. Older generations may finish during this interval with tokens from the newly installed weights. Using the buffer version at group commit alone overstated the waiting part by one update. A consistency check caught it when the implied wait exceeded the age of the token.

Use the post-sync snapshot as the boundary for the split, including commits during a drain. The exact instant of installation within the sync window is unresolved. Use the learner's token stamps for all age totals and the buffer's clock for admission rejections. [The regression test](test_measure.py) uses one answer with two stamps spanning a sync and delayed buffer publication. All 42 CPU tests passed. The correction changes the analysis only.

All 100 tasks scored at midpoint in both arms. At limits 8 and 16 respectively, evaluation took 803 and 785 s including 451 and 426 s draining training work. During the drains 178 and 137 groups finished. Thirteen more groups expired at limit 8. Neither had a live training request at drain completion. One acquired age-8 [lease awaited resumption](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L455-L468).

At 20:18 UTC cumulative use was 1,632 GB200-hours. Through update 16, 12.4% of trained loss tokens at the higher limit were older than eight. Zero groups had expired there. Continue both runs.

### 2026-12-14 20:24 UTC — Check what score centering can change

Through update 26 at limit 16, 4,505,097 of 33,049,346 loss tokens were older than eight. They include 366 of the 856 sampled actions where the importance weight exceeded two. That is 81 caps per million older tokens and 17 per million younger ones. At limit 8, 459 of 29,900,703 were capped. PPO clipped zero sampled actions in both arms. With a single update on the whole batch, the old policy can use the detached current forward pass. The importance ratio still compares against the earlier serving policy.

[Counts from sampled actions](measure.py) match the learner's independent fractions to the nearest token on each step so far and on all 48 refill steps. They give no direct count of affected alternative tokens. [Centering](../../experiments/post_training/mochi_levanter/objective.py#L50-L74) uses eight candidates and the remaining probability mass. The [admission check](../../vendor/skyrl/skyrl-train/skyrl_train/group_admission.py#L318-L336) verifies behavior IDs and finite scores at the requested width on loss positions. The [driver](../../experiments/post_training/mochi_levanter/training_driver.py#L187-L204) fails on a missing head. [Report rejections](controls.py) separately. The 44 analysis and scheduling tests passed.

### 2026-12-14 20:24 UTC — Plan the matched centering pair

Start after both plain jobs release their racks and resource checks clear. Use the same training source as [the previous pair](https://github.com/marin-community/marin-logbooks/commit/9110b6c772549d5610022ffddacf9e9a7446a448), step 400407 and the five-family selection ending in `.91404`. Keep seed 20261020, quotas 6/6/9/6/5, 1,024 active slots and eight dispatch batches. The dry runs differ from each corresponding plain configuration only in per-run identifiers, storage and the count of returned log probabilities. Keep compiled plain decoding. There are no saves or exports of the trained model at this stage. Use the same 100 Eval Lite tasks at 0, 16 and 32.

```bash
export MARIN_PREFIX=s3://marin-us-east-08a/tmp/ttl=7d/da9-mochi-01a274ef
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier production --refill completion --age 8 --top-k 8 --updates 32 --version 2026.12.14.91427 --run
python -m experiments.post_training.mochi_levanter.scheduling --racks 3 --hours 6 --tier interactive --refill completion --age 16 --top-k 8 --updates 32 --version 2026.12.14.91428 --run
```

Use the minimum final loss-token count across all four runs for the main comparison. Estimate the change in the limit-16 versus limit-8 gain contrast when centering is enabled. Also check the within-limit centering gains, the gaps at initialization, actual final scores, and gains per allocated GB200-hour. Use the [paired task resampling procedure](panel.py). A single trajectory per cell and admission order differences limit attribution. Check failures, useful throughput and expiry at limit 16 before considering a longer tail.

At 20:23 UTC DA9 had used 1,663 GB200-hours including excluded runs. The 576–960 GB200-hour forecast for the plain pair still fits, followed by 768–1,344 for the centered pair. Keep the mixed stages sequential.

### 2026-12-14 20:28 UTC — Separate expiry at the next open slot from a late finish

[Rolling quotas](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/buffer.py#L569-L592) use the earliest available slot in the prompt's family. For example, a group leased at version 1 can still be only one update old at version 2. If this family's slots at 2 and 3 have filled, the new group needs a limit of at least 3 to use slot 4. [Test case](test_measure.py).

[Reconstruct the next opening](measure.py) when the buffer rejects each group. Separate openings after the last planned update. Of the 197 rejections at limit 8 through update 29, 193 had openings within the 32-update run. Of those, 114 were still within eight by the buffer's current clock, and 148 had multiple rewards on eligible responses and an opening within 16. Eighty-one of the 193 had already trained on retry. Count attempts here. Changing the limit would also move later openings, so these counts cannot predict incremental trained tokens.

The limit-16 arm has completed the last optimizer update and entered evaluation. Check both arms again after teardown. Count evidence for a longer tail only where a useful group would have an opening within the run. The analysis and scheduling suite passed 44 tests. The centering plans are unchanged.

### 2026-12-14 20:30 UTC — Measure time outside the task engine

For the mixed check, [join the worker and engine clocks](outcomes.py) by group and repetition, including each internal retry. The [worker timer](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L650-L659) covers acquiring a machine slot, running the task and any retry delays. The [engine timer](../../lib/rolloutengine/src/rolloutengine/engine.py#L149-L166) starts inside the slot. The difference includes queueing, orchestration, event handling and backoff. It cannot identify machine wait alone. Also count setup completions and separate missing timing data. Check the absolute clock alignment using the final completion time logged on the worker.

With no machine tasks in training at limit 8, the p95 difference was below 0.6 ms in each family through update 30, with all 7,680 response clocks matched. A [test](test_outcomes.py) covers retries, ordering and missing durations. The 45 local tests passed. No change to training, capacity or the planned pair. Through update 31, the limit-16 arm reached 19,001 warm loss tokens/s versus 15,117 at 8. Both remain allocated. Cumulative use at 20:30 UTC was 1,710 GB200-hours.

### 2026-12-14 20:41 UTC — Include the two evaluation drains in the cost check

The plain limit-16 job succeeded at 20:39 UTC. Its 48 GPU tasks used 292.09 GB200-hours. [Run](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age16-1214b). The two drains took 426 and 459 s. The final drain completed 167 groups, ending with 224 ready groups. None expired. Keep the plain pair comparison pending the other panel.

There may be a larger cost at 1 + 9 when accepted work includes a queue of machine tasks. In [the replay](replay.py), pause new dispatch after the midpoint and final updates. Finish previously dispatched responses including those waiting for a machine slot, keep the ready groups and resume at midpoint. Include these two pauses in elapsed time. Exclude the evaluation tasks, startup, checkpointing and teardown. [Tests](test_replay.py) include a constrained example where a worker must finish four queued groups and the next update starts immediately after the drain.

```bash
python "$L/replay.py" "$TRACE" --mix mixed --seeds 3 --updates 24 --machine-slots 224 --drain-at 12 24 > "$TRACE/with-drains.jsonl"
```

Use this as a stress scenario. The historical machine timings include pauses from a different rollout policy. The four-update checks will use measured grades, timing and live concurrency. Keep all live settings unchanged.

### 2026-12-14 20:42 UTC — Check the time left for evaluation and saves

**The ten-rack run may be limited by drain time.** These [54 CPU cases](evidence/drains.csv) use [e6ba44c](https://github.com/marin-community/marin-logbooks/tree/e6ba44cd5dabe929b2976a5ed933c484162bb759) and the command above. All 54 match the no-pause trajectories exactly through the first 12 training updates. The table takes the mean of the three seeds with learner time 20 s on three racks and 65 s on ten. The first drain shifts the training schedule, so its duration and the no-pause total do not add directly.

| Racks | Limit | Through 24 without pauses, h | Drain after 12, h | Drain after 24, h | Through final drain, h |
|---|---:|---:|---:|---:|---:|
| 1 + 2 | 8 | 3.02 | 0.95 | 1.12 | 4.75 |
| 1 + 2 | 16 | 2.54 | 0.98 | 1.06 | 4.36 |
| 1 + 9 | 8 | 8.48 | 2.91 | 2.87 | 12.28 |
| 1 + 9 | 16 | 8.23 | 2.70 | 2.63 | 11.65 |

At limit 16 the larger layout enters the first drain with about 1,304 responses active, including those already waiting for a machine. Total time ranges from 11.25 to 11.86 hours across seeds, or 7,200–7,591 GB200-hours before the other costs. A 12-hour job would have very little room for startup, evaluation itself, checkpoints and teardown. The [historical timings](traces.py) include waits from older runs. Recompute with live 1 + 2 durations before deciding on 1 + 9. The three-rack mixed test has room for the diagnostic under its ten-hour limit. All 46 analysis and scheduling tests passed.

### 2026-12-14 20:46 UTC — Both limits finish 32 updates

**Limit 16 kept the learner better supplied. Learning is unresolved.** It trained 28.5% more loss tokens/s and 15.8% more on normally graded responses alone. Limit 8 was outside the 5% throughput margin. Neither arm lost a learner update. The higher limit expired zero groups. This pair gives no reason to spend a 48-update comparison on 16 versus 32.

| Quantity | [Limit 8](evidence/age/plain8.json) | [Limit 16](evidence/age/plain16.json) |
|---|---:|---:|
| Iris run | [a82ad006f18d](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age8-1214b) | [a821656ec376](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-age16-1214b) |
| Trained loss tokens | 36,259,478 | 41,408,181 |
| Warm loss tokens/s | 15,074 | 19,363 |
| Warm loss tokens/s including drains | 11,011 | 13,681 |
| Warm loss tokens/s including all in-step evaluation | 9,055 | 11,083 |
| Warm nonzero-advantage tokens/s | 8,616 | 11,184 |
| Warm learner wait | 70.0% | 63.9% |
| Warm sync time across 31 updates | 148 s | 150 s |
| First worker to first dispatch including initial evaluation | 1,660 s | 1,534 s |
| Midpoint + final evaluation, including drains | 1,591 s | 1,592 s |
| Of which drain | 883 s | 885 s |
| Last training metric to worker job exit | 53 s | 55 s |
| Loss tokens/s across allocation | 6,183 | 7,561 |
| Allocated GB200-hours | 312.77 | 292.09 |

[Matched controls](evidence/age/plain-controls.json) passed on [9110b6c](https://github.com/marin-community/marin-logbooks/tree/9110b6c772549d5610022ffddacf9e9a7446a448). All eight serving engines acknowledged every sync, 128 receiver ranks and 64 trainers per arm on versions 0–32. Each run consumed 1,024 groups. [The two runs shared 950 training IDs](evidence/age/plain-overlap.json), 232 on the same update. Admission order matters even with identical input order. The [warm speed ratio](evidence/age/plain-speed.json) for 8 over 16 was 0.778. Resampling aligned four-update blocks gave 0.63–0.96, independent blocks 0.37–1.65. These are sensitivity checks on one trajectory each. The eight-update ratios tell a similar story. The speed gap was only 2% through update 8.

![Trained loss tokens per second, token ages and older-token fractions in each family](evidence/age/plain.png)

Polaris accounted for 1,451 of 1,675 s of warm wait at limit 8 and 1,323 of 1,362 s at limit 16, counting the gap after all other family quotas were ready. Response-slot occupancy was **lower** at 16, 59.9% versus 67.8%. The higher age limit avoided repeated generation at the same dispatch depth. Expiry affected 239 attempts at 8. Of these, 193 had potential openings within the 32 updates, 148 had variable rewards on eligible responses, and 92 retries trained. Of the total, 49 were repeat expirations, including 21 still queued for loader accounting. At shutdown 191 and 224 ready groups remained respectively, plus four leased groups at limit 8. There were zero live training requests. Late work still costs time even if it never expires.

At limit 16, 5,527,185 tokens (13.35%) were older than eight. Of those, 4,498,707 crossed eight after their group was ready, 3,994,388 had nonzero advantage, and 2,550,325 had both nonzero advantage and a normal grade. Median / p95 / maximum token ages were 5 / 7 / 8 and 6 / 10 / 15. The importance weight reached its cap on 541 and 993 sampled actions respectively, 414 of the latter above age eight. PPO clipped none. Mean absolute log probability differences were 0.01287 and 0.01312. The per-run files include the cross of family, length and age.

### 2026-12-14 20:47 UTC — Compare learning at equal exposure

All 600 scheduled answers on the 100 pinned tasks received verified scores. [Equal-family panel](evidence/age/plain-panel.json). The difference in starting scores was 8.12 points in favor of limit 16, with a paired 95% interval of 0.57 to 16.15. This is before either policy updated. Both runs used the same SFT source, task IDs, protocol, temperature 0.7 and trainer seed. The per-request evaluation seed is unset. In units of total task score, the gap amounts to two in agents, two in scientific reasoning and one in each other family. Attribute no initial advantage to the scheduler.

| Eval Lite, points | Limit 8 | Limit 16 | 16 minus 8, paired 95% interval |
|---|---:|---:|---:|
| Initial | 69.67 | 77.78 | +8.12 [0.57, 16.15] |
| Observed after 16 | 74.03 | 75.76 | |
| Observed after 32 | 75.66 | 78.63 | +2.96 [−5.14, 11.07] |
| Level at 36.26M tokens | 75.66 | 77.97 | +2.30 [−4.29, 9.12] |
| Gain at 36.26M tokens | +6.00 | +0.18 | −5.82 [−16.72, 4.92] |
| Observed gain per 1,000 GB200-hours | +19.18 | +2.89 | −16.30 [−56.31, 22.72] |

At limit 16 the matched level interpolates 23.0% midpoint and 77.0% final. Sampling noise at initialization can move the gain and final level in opposite directions. Neither contrast establishes equivalence or a difference in learning. Report both again with the centered arms. [Cumulative cost](evidence/age/plain-cost.json) was 1,785.39 GB200-hours including the 604.86 for this pair.

At 20:46:39 and 20:46:44 UTC the [centered 8](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-center8-1214a) and [centered 16](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-center16-1214a) coordinators submitted on [29c0d3b](https://github.com/marin-community/marin-logbooks/tree/29c0d3b14a0590b6c1802cd758e51b63ed2556e8) using the 20:24 commands. There are no differences outside the logbooks directory from the plain pair's source. Forecast 768–1,344 GB200-hours for the two runs. The limit-8 arm has three production racks. The limit-16 submission requested interactive for both jobs. At 20:51 the regional controller showed its coordinator at interactive and its 48 GPU tasks at batch, waiting for placement. Respect the [effective priority](../../lib/iris/src/iris/cluster/controller/budget.py#L65-L88).

### 2026-12-14 20:51 UTC — Check whether the higher token count reflects failed answers

**87.8% of the extra loss tokens were on model submission failures.** They account for 4,522,586 of 5,148,703 extra tokens. Of 916 failures at 8, 909 reached the length limit. At 16 the corresponding counts were 1,191 and 1,185. These are model outcomes with zero reward. Neither arm trained on an infrastructure error or an unstamped loss token. Long answers can still contribute a negative learning signal.

[Keep the same elapsed time and count only normally graded responses](evidence/age/plain-outcomes.json). Warm loss tokens/s were 8,844 versus 10,240. With nonzero advantage they were 5,159 versus 6,413, a 24.3% advantage for 16. Warm reward per second rose by 6.7% while the sum of rewards over all 32 updates fell from 5,890 to 5,605. The optimizer saw longer answers and more length stops. Use held-out evaluation to judge learning.

To reproduce, place each resolved launch under `resolved.yaml` and its trace JSON under `trace/` in a per-attempt directory. The per-run records include individual file hashes. Use the [outcome audit](outcomes.py) with the recorded FineStore commit to check each response independently. Use [measure.py](measure.py) for token, family, rejection and time summaries. The two run roots below are the corresponding resolved checkpoint roots without the final `/checkpoints` component. Use the full allocated hours in the per-run records.

```bash
M=logbooks.142-mochi-refill
python -m "$M.controls" "$LOW" "$HIGH"
python -m "$M.overlap" --steps 32 --arm plain8 "$LOW" --arm plain16 "$HIGH"
python -m "$M.by_outcome" --steps 32 --arm plain8 "$LOW" --arm plain16 "$HIGH"
python -m "$M.panel" --arm "$LOW_ROOT" 312.7651177777778 --arm "$HIGH_ROOT" 292.0903377777778
python -m "$M.compare" --arm plain8 "$L/evidence/age/plain8.json" --arm plain16 "$L/evidence/age/plain16.json"
python -m "$M.age_plot" plain.png "$L/evidence/age/plain8.json" "$L/evidence/age/plain16.json"
```

The [outcome split](by_outcome.py) counts both types of graded response and preserves masks. Its totals match the learner. The 47 local tests passed. At 20:51 UTC total use had reached 1,796.50 GB200-hours.

### 2026-12-14 20:56 UTC — Check the effect of splitting the 224 machine slots

[Routing](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/workers.py#L242-L284) picks the worker with the fewest pending groups across all families. Its [machine limit](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L863-L887) is seven when 32 workers share the 224-slot allowance. The [responses](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/task_worker.py#L574-L589) of one eight-response group contend for those seven slots. The previous pooled calculation allows eight to start together when the pool has room. Compare both assumptions before using live data. The [test](test_replay.py) checks this effect and that a second worker can finish another group in parallel.

```bash
python "$L/replay.py" "$TRACE" --mix mixed --seeds 3 --updates 24 --machine-slots 224 --drain-at 12 24 --workers 32 > "$TRACE/with-workers.jsonl"
```

Keep the exact historical durations. Leases stand in for worker calls. Ignore worker dispatch and archive overhead. The six replay tests passed. The live recipe already uses 32 workers.

### 2026-12-14 20:58 UTC — Budget using per-worker queues and check initial prompts

[Per-worker scenario](evidence/workers.csv), [source](https://github.com/marin-community/marin-logbooks/commit/acc7a1c9bb10ed7e933f3d23343ec7aad22ce11b). Repeating the shared pool calculation returned byte-identical output. With 32 workers and seven slots each, limit 16 took 6.62 simulated hours including drains on 1 + 2, up from 4.36. At 1 + 9 the estimate rose from 11.65 to 14.83, beyond the planned job bound. The two pauses at that scale lasted 4.12 and 4.20 hours. At limit 8 the corresponding end times were 7.01 and 16.02 hours. These figures stress-test the entire historical interval from first group call to response finish, mean 1,191 s. It can already include queueing and sync pauses. Measure inner task execution before projecting actual costs. The result strengthens the need for a small mixed run before allocating ten racks.

The initial evaluation gap warrants an [additional input check](first_turn.py). Compare the actual tokens in the first prompt of conversation zero, the recorded request options, sampling settings, first answer tokens and relative worker reward. Later turns can change because the policy's first response changed. Use the run-record commit of each archived outcome audit. Print counts and a digest of the full prompt set. Keep all raw inputs and model outputs in the archive.

```bash
python -m logbooks.142-mochi-refill.first_turn --arm plain8 "$LOW/resolved.yaml" "$COMMIT8" --arm plain16 "$HIGH/resolved.yaml" "$COMMIT16"
```

### 2026-12-14 21:01 UTC — Narrow the input audit and prepare the mixed forecast

Stopped the local first-call reader after noticing that a batched key lookup can read all conversations for the attempt. Filter on both key components and conversation index in [one pass](first_turn.py). The comparison and inputs are unchanged.

[Mixed timing analysis](tool_replay.py) will take the worker clocks from each committed group through updates 4, 12 and 24. Replace the CalibForge duration with the sum of measured task-engine durations across internal retries, so a simulated slot need not pay the observed queue delay again. If a clock is missing or inconsistent, count it and use the full wall time. Retain training response times on the other five families. Report seven draws per layout and queue model with the original 20 and 65 s learner assumptions. The first four steps omit unfinished requests. Compare the model to actual 1 + 2 times at each drain, when long responses have also completed. The 51 local tests passed.

```bash
python -m logbooks.142-mochi-refill.tool_replay "$MIXED_RUN" 4
```

### 2026-12-14 21:14 UTC — Check the first calls and move mixed runs to the new full lock

[First responses at step 0](evidence/age/plain-calls.json) use the [auditor at 2c25c0a](https://github.com/marin-community/marin-logbooks/commit/2c25c0a1d0343cfd09be7d6c7cb9506487409b9e). All 100 first prompts, request options and sampling settings matched. Only 12 first answers matched token for token. Age 16 started higher on ten tasks, lower on three and tied on 87. Keep the start levels visible when comparing score gains. The policies were still identical at this point.

[The v2 exclusions](https://github.com/marin-community/marin/issues/13111#issuecomment-7710398699) contain 2,920 unique task IDs. [Join](holdouts.py) each to the locked manifest and independently to the task in each consumed group in the FineStore attempt table. Require all eight response positions and the correct family. The three earlier pools each contained 88 flagged Polaris IDs. [None reached the learner](evidence/holdouts-plain.json) in the three refill runs or the two completed plain age runs, across 3,584 prompt groups. This check covers exact IDs on this list. It cannot rule out other overlap.

The [new full lock](https://github.com/marin-community/marin/blob/2109709caadfd7b10b847328b7111721f1e2cac0/experiments/post_training/task_sets/big-mochi.lock.json) contains exactly the 68,740 mixed preview rows less those 88 Polaris tasks. I checked all 68,652 remaining IDs, families and task digests against the preview and the actual training records. Both this release and the [2,000-task pilot](https://github.com/marin-community/marin/blob/2109709caadfd7b10b847328b7111721f1e2cac0/experiments/post_training/task_sets/big-mochi-pilot.lock.json) have zero v2 hits. Read `big-mochi@2026.12.14.14583276` directly for both mixed scales. Fail planning if its manifest changes. Keep the five single-turn inputs fixed through the current comparison.

| Family | Full tasks | Pilot tasks | Here per 32 | Here per 128 | #13199 per 32 |
|---|---:|---:|---:|---:|---:|
| CalibForge | 1,283 | 375 | 7 | 28 | 6 |
| Calendar | 5,582 | 313 | 5 | 20 | 5 |
| IFEval | 9,937 | 313 | 5 | 20 | 5 |
| Polaris | 48,057 | 500 | 7 | 28 | 8 |
| Reasoning Gym | 1,838 | 312 | 5 | 20 | 5 |
| STEM MCQA | 1,955 | 187 | 3 | 12 | 3 |

Use proportional rounding here. [The pilot gates](https://github.com/marin-community/marin/issues/12798#issuecomment-7710766457) require their own layout, lock, restart and matched Mini-lite receipts. This ladder measures scheduling on the full pool. It uses Eval Lite, ordinary decoding, a 224-slot machine limit, checkpoint callbacks at 12 and 24, and no HF export. Dry plans at age 16 and centering off passed on both layouts. My first cache check compared the remote URI to the local staged path. Checking each separately confirmed the immutable remote source, local Parquet input and bucket-root expiring cache. GPU timeouts are 36,000 and 43,200 seconds respectively. Allow for startup, both drains, evaluation, checkpoint work and teardown when deciding if ten racks fit.

### 2026-12-14 21:22 UTC — Price both clocks and record a staging failure

The [centered age 16 job](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-center16-1214a) entered the regional batch queue despite requesting interactive priority. After 1,598 s in queue it received three intact racks at 21:14:22. Fetching the workspace failed with HTTP 500. All 48 attempts ended at 21:14:36 and the CPU coordinator ended at 21:15:27. No GPU worker recorded a start. About 0.75 GB200-hours of reserved staging time are outside the worker counter. No training or evaluation. The [new ID](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-center16-1214b) uses [da1eb7a](https://github.com/marin-community/marin-logbooks/commit/da1eb7af0d9e2a9ce50c5fed3b7a62d093403135), version `2026.12.14.91429` and the same single-turn settings. The client is retrying a workspace upload error before admission.

A [wall-clock check](wall_budget.py) splits the two completed plain runs into intervals from first worker start through last release. The raw intervals sum to 5,873.5 s at age 8 and 5,485.7 s at age 16. Startup through initial sync took 1,303.0 and 1,176.2 s. Initial evaluation through first dispatch took 357.0 and 358.1 s. The two later evaluations cost 707.7 and 706.9 s after removing the drains, which took 883.3 and 884.7 s. Shutdown took 52.9 and 55.1 s. These figures show why extrapolating train time alone misses the job deadline.

For the mixed decision, compare the 32-worker replay with the three-rack run over the same interval. Check the unadjusted times, separate observed-to-modeled ratios for training and drains, and a sensitivity case that scales up only. Use measured evaluation, checkpoint and launch times, stress longer startup and account for the queue consuming coordinator time. Four updates leave progress biased toward faster responses. The two checkpoints and shutdown are unknown then. The seven seeds measure variation within this timing sample. They cannot cover a different machine failure rate or a delayed engine. Local tests passed 57 cases.

```bash
python -m logbooks.142-mochi-refill.wall_budget "$SMALL_SUMMARY" "$WORKER_PROJECTION" "$TEN_YAML" \
  --coordinator-seconds 46800 --before-workers "$QUEUE_SECONDS" --cold-seconds 33.352
```

### 2026-12-14 22:06 UTC — Limit the claims to the runs that reached a learner

The second centered age 16 launch exhausted its 1,800 s upload timeout at 21:46 UTC. Object storage denied access to the workspace bundle. The regional job table and attempt history contain no job for that ID and there was no GPU reservation. The first attempt and this submission provide no age 16 centering data.

The centered age 8 run passed update 27. It is the last allocation in this study. There will be no retry, mixed run or ten-rack qualification. Leave those layouts as dry plans. The earlier CalibForge timing replay is a sensitivity check. Without worker times and drains measured on the mixed recipe, we cannot predict whether the larger run fits its actual limit. There is no four-update check, no mixed checkpoint and no full-layout sync or pilot signoff here.

[The matched panel](panel.py) now accepts the two plain runs and a centered low limit. It estimates the low-limit centering contrast. It omits the missing centered age comparison and the interaction. [Tests](test_panel.py) reject a mismatched third arm and check that those estimates are absent. The local suite passed all 57 cases.

### 2026-12-14 22:10 UTC — Check how much the prompt selection matters

The rolling buffer selects different rows from the same source order. [Match by family and row ID](matched_prompts.py) after excluding the first update of each run. For each arm divide the tokens on shared prompts by the **entire** warm train time. Do the same for the exclusive prompts. These rates sum to the original speed. Also compare normally graded tokens with nonzero advantage per shared prompt. This describes the selected data and retains the cost of expiry and retries. Conditioning on what trained cannot isolate an effect on learning. The local suite passed 58 tests.

```bash
python -m logbooks.142-mochi-refill.matched_prompts --steps 32 \
  --arm plain8 "$LOW" --arm plain16 "$HIGH" --arm center8 "$CENTER_LOW"
```

### 2026-12-14 22:12 UTC — The higher speed extends to the same prompts

[The two plain arms](evidence/age/plain-prompts.json) shared 908 of 992 warm prompts each. The [auditor](https://github.com/marin-community/marin-logbooks/commit/f8f908453aca34848c22e25b1676fbb2ccc6e849) drops the first update in each arm before matching, so a prompt used in the first batch of one arm and later in the other counts as exclusive in the warm comparison.

| Warm measure on shared prompts | Age 8 | Age 16 | Change |
|---|---:|---:|---:|
| Loss tokens/s | 13,902 | 16,690 | +20.1% |
| Normally graded tokens/s | 8,132 | 9,257 | +13.8% |
| Normally graded tokens/s with nonzero advantage | 4,742 | 5,630 | +18.7% |
| Normally graded responses/s | 2.68 | 2.95 | +10.2% |

On that third measure the shared prompts account for 888 of the 1,254 extra tokens/s. The other 366 come from prompts selected by only one arm. All five families contributed positively among shared prompts. Polaris, the largest source of wait, improved just 3.6% on this narrower clock. Prompt overlap is high enough to check the direction of the result. The answers, policy ages and order of consumption still differ.

[Plot](decision_plot.py) the warm rates beside the paired changes in Eval Lite. Count a loss token in the left panel only when its recorded advantage is nonzero. Keep failed model submissions visible. The initial score gap belongs alongside final levels and gains.

```bash
python "$L/decision_plot.py" "$PANEL" "$OUTCOMES" "$FIGURE"
```

### 2026-12-14 22:30 UTC — Decision on the five-family recipe

**Use completion refill with eight dispatch batches. Choose an age limit of 16 for throughput and keep centering off.** Age 16 is provisional. We measured a useful speed advantage and did not establish that learning holds. Keep 8 as the fallback if that uncertainty is unacceptable. The mixed recipe and ten-rack launch remain unqualified.

Use rolling admission with the same quota in every update. At 32 prompts that means Calendar 6, IFEval 6, Polaris 9, Reasoning Gym 6 and STEM 5. Start a prompt when eight response slots are free across groups. Train all eight responses to one prompt together. Keep 128 active group equivalents (1,024 response slots), at most 256 outstanding groups, and one retry for expiry. Publish every update. Do not let increasing the age limit expand the dispatch window.

![Nonzero-advantage throughput by outcome and Eval Lite differences from uncentered age 8](evidence/age/three.png)

**Throughput.** Only plain age 16 was within 5% of the [fastest observed warm rate](evidence/age/three-speed.json). Long model submission failures account for 87.8% of its extra loss tokens relative to plain age 8. Counting [only normally graded tokens with nonzero advantage](evidence/age/three-outcomes.json), the rate still increased 24.3%. Limiting that count to the [908 prompts trained in both warm windows](evidence/age/three-prompts.json) gives +18.7%. The centered arm was 1.6% slower than plain age 8 on all warm loss tokens and 4.6% slower on the narrower measure. Warm means updates 2–32 with evaluation time, including its drains, removed unless indicated.

| Completion refill | [Age 8](evidence/age/plain8.json) | [Age 16](evidence/age/plain16.json) | [Age 8, centered](evidence/age/center8.json) |
|---|---:|---:|---:|
| Trained loss tokens | 36,259,478 | 41,408,181 | 36,704,418 |
| Warm loss tokens/s | 15,074 | 19,363 | 14,830 |
| Warm graded tokens/s with nonzero advantage | 5,159 | 6,413 | 4,922 |
| Warm wait | 70.0% | 63.9% | 68.0% |
| Expired attempts including retries | 239 | 0 | 260 |
| Token age at median / p95 / max | 5 / 7 / 8 | 6 / 10 / 15 | 5 / 7 / 8 |
| Importance weights at cap | 541 | 993 | 695 |
| PPO clipped actions | 0 | 0 | 0 |
| Mean absolute log probability difference | 0.01287 | 0.01312 | 0.01311 |
| First worker to first dispatch, s | 1,660 | 1,534 | 1,539 |
| Warm weight sync, s | 148 | 150 | 188 |
| Both evaluation drains, s | 883 | 885 | 914 |
| Both in-step evaluations including drains, s | 1,591 | 1,592 | 1,617 |
| Warm loss tokens/s including in-step evaluation | 9,055 | 11,083 | 8,955 |
| GB200-hours | 312.77 | 292.09 | 311.46 |

**Learning.** All 900 scheduled answers received scores. Each evaluation used the same 100 tasks, equal family weights and temperature 0.7. The per-request seed was unset. At step zero the [first prompts, sampling and request options](evidence/age/three-calls.json) matched on all 100 tasks. Across pairs, only 9–12 first responses matched exactly. The starting scores span 8.12 points on the same SFT weights. Compare gains alongside levels.

| Eval Lite, equal-family points | [Age 8](evidence/age/plain8.json) | [Age 16](evidence/age/plain16.json) | [Age 8, centered](evidence/age/center8.json) |
|---|---:|---:|---:|
| Initial | 69.67 | 77.78 | 73.30 |
| After 16 updates | 74.03 | 75.76 | 79.71 |
| After 32 updates | 75.66 | 78.63 | 79.00 |
| Gain at 36.26M loss tokens | +6.00 | +0.18 | +5.72 |
| Observed gain per 1,000 GB200-hours | +19.18 | +2.89 | +18.33 |

The [paired panel](evidence/age/three-panel.json) interpolates scores linearly between recorded evaluations to match 36,259,478 loss tokens. Gains per 1,000 GB200-hours instead use observed endpoints and each arm's full allocation. Brackets give paired 95% intervals from 10,000 task resamples within families. These intervals omit variation across training runs and the uncertainty in interpolation.

| Difference from plain age 8 | Initial | Final level at equal tokens | Gain at equal tokens | Gain per 1,000 GB200-hours |
|---|---:|---:|---:|---:|
| Plain age 16 | +8.12 [+0.57, +16.15] | +2.30 [−4.29, +9.12] | −5.82 [−16.72, +4.92] | −16.30 [−56.31, +22.72] |
| Centered age 8 | +3.63 [−3.88, +11.62] | +3.36 [−5.56, +12.25] | −0.28 [−12.06, +10.89] | −0.85 [−39.01, +35.20] |

The centered age-8 arm started 3.63 points higher and ended 3.36 points higher at equal exposure. Its gain differed by −0.28 points. The interval allows a large effect of either sign. [Both attempts at centered age 16](#2026-12-14-2206-utc--limit-the-claims-to-the-runs-that-reached-a-learner) ended before training.

#### Audit and cost

The [last job](https://iris.oa.dev/#/job/%2Fromain%2Fda9-mochi-center8-1214a), attempt `a264ca7f7dfb`, finished all 32 updates. The top-8 path [requires the behavior head](../../experiments/post_training/mochi_levanter/training_driver.py#L187-L204) and [uses the scored alternatives](../../experiments/post_training/mochi_levanter/learner.py#L139-L159). No missing-head rejection, dropped assignment or failed replay. [All three launches](evidence/age/three-controls.json) matched on source inputs, compiled plain decoding, optimizer, sampling, correction and scheduling controls apart from age and centering. Sync verified all 64 trainers and 128 receiver ranks for versions 0 through 32 in each arm. Each arm used one launch on its assigned racks. Hardware and priority varied across runs.

The [training overlap](evidence/age/three-overlap.json) between centered and plain age 8 was 975 of 1,024 prompts, 382 on the same update. Against the [v2 exclusion list](evidence/holdouts-three.json), none of the 4,608 consumed groups in the three valid refill screens and three age runs matched an excluded task ID. The earlier pools had 88 flagged Polaris IDs. The check covers exact IDs only.

The centered arm expired 260 attempts, including 63 second expirations. Of 213 first or repeated expirations with openings within the run, 160 had varying rewards on eligible responses and an age at most 16 at the opening. It trained 75 retries. The final drain took 450 s and ended with zero live training requests. At shutdown the trace recorded 185 ready groups, 41 queued retries, six leases and one entry still in the dispatcher's in-flight map. [Evaluation resumes dispatch](../../vendor/skyrl/skyrl-train/skyrl_train/trainer.py#L1713-L1725) even after the final evaluation. Five leases appeared between the drain and the [close snapshot](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/context.py#L268-L278). None committed or trained. The close snapshot counts local bookkeeping after cancellation. All 48 worker attempts terminated at or before 22:25:35 UTC and the coordinator succeeded at 22:26:03.

[Final ledger](evidence/age/three-cost.json). A regional query matched all 33 jobs from 18 roots and 706 task attempts. Zero live. This ledger also includes the CPU-only replay plan missing from the earlier intermediate ledgers. That correction changes no GPU hours. The worker total is **2,096.85 GB200-hours**. The priority field records the requested tier. The first centered age-16 worker job received effective batch priority. Count four GPUs per worker host from task start to finish. Separately allow about 0.75 GB200-hours for 14 seconds of reservation before the centered age-16 staging failure. Including that estimate gives **about 2,097.60 GB200-hours**.

| Stage | GB200-hours from worker clocks |
|---|---:|
| Learner replay | 8.43 |
| Three valid refill screens | 600.52 |
| Plain age comparison | 604.86 |
| Centered age 8 | 311.46 |
| Excluded or stopped attempts | 571.58 |

The excluded subtotal includes [97.23 GB200-hours for the stopped pair](evidence/stopped-ages.json). CPU simulation, planning, tests, validation and review added no further GPU allocations. The second centered age-16 upload never created a job. The mixed plans used no GPU hours. No learner checkpoint or model export was created by the three comparison runs.

#### Where the recommendation applies

- **Refill.** In the [16-update screens](#2026-12-14-1843-utc--use-completion-refill-for-the-age-comparison), replacing whole groups reached 18,047 warm loss tokens/s, prefetch reached 22,544 and completion reached 22,966. Prefetch was within 2%. Completion needs one rule for returning slots and led on every measured time window. The difference between those two could reverse on another run. Goedel dominated the wait in those screens and yielded no successful proof. The subsequent five-family comparison used completion throughout. It cannot rank the refill rules again.
- **Expiry.** A cap of 16 removed the 239 expirations seen at 8. The [token audit](evidence/age/plain16.json) found 5.53M trained tokens older than 8, including 2.55M normally graded tokens with nonzero advantage. Of the 5.53M, 4.50M crossed the threshold after their group was ready. A retry regenerates a group and cannot recover its original tokens. There were no remaining expirations at 16 to justify a 16 versus 32 comparison.
- **Learning.** At equal exposure the plain age-16 arm ended higher but gained less. Use 8 if independent repeats show a material loss at 16. A paired repeat should account for variation across training runs and across evaluations of the same SFT policy. Treat normally graded tokens per second as a throughput check. Only evaluations can test whether they help.
- **Centering.** Without a completed age-16 run with top-8 enabled, we cannot estimate whether centering changes the effect of increasing the age limit. Keep it off until the full comparison supports a change.
- **Scale.** The [128 × 8 learner replay](evidence/learner.json) fit on 64 GB200s and reached 134,466 warm loss tokens/s. It did not exercise the live inference fleet. The CalibForge 1 + 2 and 1 + 9 plans stopped before allocation. The historical [32-worker scenario](evidence/workers.csv) took 14.83 simulated hours at 1 + 9, above the 12-hour worker limit before startup, scoring and saves. A credible projection needs measured mixed-worker task times, queue delays, two drains, evaluation, checkpoint, startup and shutdown. The DA9 trials provide no measured forecast for that mix.
- **Pilot.** The [full and pilot locks](evidence/holdouts-three.json) have 68,652 and 2,000 tasks respectively. No pilot signoff here. The [pilot checks](https://github.com/marin-community/marin/issues/12798#issuecomment-7710766457) require their own placement, durable checkpoint, fresh-driver recovery, verified resync and matched Mini-lite evaluations. For 1 + 9, verify 36 engines and all 576 receivers at startup and after each update, alongside 64 trainers. The [CPU recovery tests](#2026-12-14-1651-utc--verify-restart-and-separate-evaluation-time) cover only part of that path.

#### Code and reproduction

[Dispatch window draft #13440](https://github.com/marin-community/marin/pull/13440) separates the outstanding batch count from expiry on main. [#13439](https://github.com/marin-community/marin/pull/13439) added version and rank counts and has since merged. The [completion change](https://github.com/marin-community/marin-logbooks/commit/7d7a5595ad7260d47e8e1e33e8ab05c55e37b233) remains experimental. It combines the dispatch window with [rolling family quotas](https://github.com/marin-community/marin/pull/13241). The three-rack trials used this integration. The standalone dispatch PR does not implement completion.

[Plain launch code](https://github.com/marin-community/marin-logbooks/tree/9110b6c772549d5610022ffddacf9e9a7446a448) and [centered launch code](https://github.com/marin-community/marin-logbooks/tree/29c0d3b14a0590b6c1802cd758e51b63ed2556e8). The per-arm JSON files contain the job IDs, launch arguments, timing, retries and family-by-length age, clipping and drift measurements. All 58 CPU tests passed. The plotting and speed commands below reproduced the published PNG and speed JSON byte for byte from the public aggregates.

```bash
L=logbooks/142-mochi-refill
D=$L/evidence/age
JAX_PLATFORMS=cpu uv run --no-sync python -m pytest -q -n 0 "$L" experiments/post_training/mochi_levanter/test_scheduling.py
MPLBACKEND=Agg uv run --no-sync python "$L/decision_plot.py" "$D/three-panel.json" "$D/three-outcomes.json" decision.png
uv run --no-sync python "$L/compare.py" --arm plain8 "$D/plain8.json" --arm plain16 "$D/plain16.json" --arm center8 "$D/center8.json"
```

An independent reconstruction also requires authorized access to the original job records and task stores. Each local arm directory needs its saved launch as `resolved.yaml` and scheduling JSON under `trace/`. Use [measure.py](measure.py), [controls.py](controls.py), [by_outcome.py](by_outcome.py) and [matched_prompts.py](matched_prompts.py) on these directories. [Panel](panel.py) takes one `--arm ROOT GB200_HOURS` for each run in table order, with the parent of the run's export directory and unrounded worker-hours. The raw seven-day records are temporary. The published aggregates and source stay here.
