# Non-agentic rollout runner

Lane 6 of the seed-task rollout program (#155): every non-agentic (task, teacher) pair, one pass after
another, in the region where that teacher has replicas. Pool, plan and fleet live in
[PLAN.md](../../PLAN.md), the calibration in [../repro/calibration/](../repro/calibration/), and the
replica table in the teacher-fleet lane's `STATUS.md`.

## Shape of the run

- **Slots.** A slot is one serving replica and one long-lived Iris job. It works its own queue of
  shards; the driver's per-shard parquet is its resume point, so a preemption loses only the shards in
  flight. Slots follow the teacher-fleet rebalance: rno2a `deepseek`, `ergo`, `mistral`, `kimi`; 02a
  `muse`, `inkling`; west-01a `glm` (6 instances behind one endpoint), `hy4` (4), `inkling-west` (4),
  `mistral-west` (2), `deepseek-west` (1), `muse-w1..w3`, `ergo-w1..w3`, `kimi-w1..w4`. 33 slots.
- **Placement.** Each teacher's shards go to its home region and to west-01a in proportion to its
  node share (home:west — inkling 1:4, muse 2:6, ergo 2:6, kimi 2:8, deepseek 1:1, mistral 1:2, glm
  and hy4 all west). The split is even across every prefix of the pass order, so pass 1 lands in the
  right proportion from the start. Within a region, a teacher's shards are dealt to its slots by
  cumulative task count, so slots carry similar work.
- **Concurrency.** 16 in-flight attempts per slot, the calibrated batched setting. One slot per
  replica keeps every replica busy without oversubscribing a brokered endpoint.
- **Deadlines and output cap.** 3600 s per rollout, as the plan fixes; a 900 s deadline truncates
  long reasoning replies. `model_turn_timeout` and `total_turn_timeout` are both 3600 s. Every teacher
  whose window is at least 131k runs `max_tokens = 32,768` (the coordinator's 05:30 ruling: a length
  stop scores as a failure, so truncated replies are wasted work); Hy4 keeps `context//8` of its 98k
  window.
- **Priority.** west-01a at BATCH on preemptible capacity; rno2a and 02a interactive, never
  production.
- **Failures.** A shard whose pass records infrastructure failures keeps every finished row and leaves
  the failed tasks pending. The worker revisits its pending shards every ten shards, sweeps them again
  when the queue drains, and a slot stops after three consecutive fast failures instead of marking a
  whole queue failed. Anything still pending is a requeue candidate for a later job.

## Inputs

Pool root `s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/` (pool-filter lane):

- `shards.parquet` — the standard non-agentic shards (`agentic = false`, `harness = chat`,
  `runner = shard`); 3,776 shards, 3,921,440 (task, teacher) pairs.
- `seed_tasks.filtered.v2.parquet` — the shard rows name it as their `pool`, with its sha256 as
  `pool_revision`.

Lane root `.../rollouts-20261222/nonagentic/`:

| path | what |
| --- | --- |
| `configs/<teacher>.json` | the shard run config: served model, tokenizer, effort, 3600 s, concurrency 16 |
| `queues/<slot>.json` | the slot's ordered shard list |
| `corpora/` | the driver's immutable corpora |
| `archives/<shard_id>/evidence.parquet` | one packed object per shard: every finished attempt with its evidence |
| `rollouts/<shard>.parquet` | one shard's rollout table, the resume point |
| `state/<slot>/<shard>.json` | per-shard state the ledger aggregates, read from the packed evidence |
| `handoff.json` | the revision a slot should move to at its next shard boundary |

## Procedure

Run the scripts from the Marin checkout that carries the shard driver (`marin.rollouts.shards`); the
lane's worker module is `experiments/seed_task_rollouts/nonagentic_worker.py` so that it ships in the
job's workspace bundle.

```bash
# 1. Placement: region split, slot queues, per-teacher run configs.
uv run python placement.py --out-root s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic

# 2. Submit one detached job per slot (records roots in the lane dir).
uv run python submit.py --out-root s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic

# 3. Ledger and throughput, for coordinator check-ins.
uv run python ledger.py --out-root s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic

# 4. Supervisor: refresh the ledger, requeue any slot whose job died with shards left.
uv run python supervise.py --out-root s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic
```

`submit.py` submits through the federation hub with `IrisClient.submit`, so every job is detached and
every root is printed and kept in `roots.json`. Block on a job with
`uv run iris --cluster=marin job wait <root>`; never sleep-poll.

`supervise.py` is the durable requeue path: it refreshes the ledger, then resubmits any slot whose root
reached a terminal state while its queue still has shards without a complete record. A shard is complete
whichever job ran it, so attribution never depends on the root. Iris retries preemption and failure on
its own (`max_retries_preemption=1000`, `max_retries_failure=3`); the supervisor only catches a slot
that exhausted those.

The worker is a queue, not a single shard, so a requeue is the same submission with the same queue:
shards already complete are skipped, shards left partial resume from their parquet.

Moving the fleet to a newer revision is a marker, not a restart: write `handoff.json` with the target
commit and every slot stops between shards, where the supervisor's next cycle resubmits it from the new
code. The worker records the revision it was submitted from, so a slot never needs a mid-shard kill to
pick up a code-only change.

## Reading the ledger

The ledger's per-teacher rate is a shard measurement: it uses only shards that finished under the
current code and ran at least two minutes, so it lags for teachers whose first shards take hours (its
`n` column is the number of measured shards). For a serving-side rate, read vLLM
`generation_tokens_total` deltas from Finelog (`marin-cw`); a teacher with one finished 3-task shard
reads as tens of tokens/s there while its engines are running at plan.

`ledger.parquet` (and `ledger.csv`) beside this file carry one row per shard:
`shard_id, teacher, region, root, state, rows_written, failures, pending, n_tasks, pass, ...`, where
`state` is `running`, `complete`, `partial` (some tasks still pending) or `failed`.
`ledger_summary.json` carries per-teacher coverage and the aggregate completion-token rate against the
remaining assignment.

## History

- 2026-12-22: first dispatch. 33 slots, 3,776 shards. See the lane `STATUS.md` for roots, smoke results
  and the throughput report.
