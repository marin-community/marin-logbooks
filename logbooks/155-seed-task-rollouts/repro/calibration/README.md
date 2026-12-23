# Teacher calibration

`calibrate.py` samples a 500-task mixed set per teacher from a seed-task pool, writes one shard
manifest per one-harness part (agentic `pi`, non-agentic `chat`), and runs each part through
`marin.rollouts.shards` against the teacher's served endpoint. It reports tokens per second per
node, mean completion length and failure rate for the rollout plan's replica sizing.

```bash
# Sample every teacher once, in-region next to the pool (cw-rno2a).
uv run python calibrate.py \
  --pool s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/seed_tasks.parquet \
  --teacher-json teachers/*.json --per-teacher 500 \
  --out-root s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-calibration

# Run the parts on the teacher's own cluster (endpoints are cluster-local).
uv run python calibrate.py --run --parts plain --concurrency 16 \
  --out-root s3://.../rollouts-20261222-calibration \
  --teacher-json teachers/amazon-ergo-1.0.json
```

Sample pools are small self-contained parquets with `POOL_TASK_KEY`, so a run reads only its own
sample, not the 618 MB pool. Agentic parts need `--extra daytona` on the job and
`--egress-policy egress_policy_cluster`; the task machine is 4 CPU / 8 GB / 10 GB disk, the
provider's cap.

Teacher identities (`teachers/*.json`) carry the serving-config name, served model name, endpoint,
repository, revision, license, context window, node count per replica and the generation/agent
arguments from the serving YAML. `deepseek-v4.1-flash-1214-west.json` and
`mistral-5-flash-preview-west.json` point at the west-01a fallback replicas.

## Results

| teacher | nodes | half | tasks | wall (s) | tokens/s per node | completion tokens/s per node | mean completion | mean wall/task | failure rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amazon-ergo-1.0 | 2 | non-agentic | 250 | 1243 | 295.7 | 213.3 | 2120.9 | 56.6 | 0.0 |
| inkling-2-small-h100 | 1 | non-agentic | 500 | 4038 | 1389.3 | 1276.0 | 10308.3 | 118.0 | 0.0 |
| deepseek-v4.1-flash-1214 (west) | 1 | non-agentic | 250 | 723 | 1231.6 | 1014.8 | 2935.3 | 148.6 | 0.0 |
| mistral-5-flash-preview (west) | 1 | non-agentic | 250 | 1022 | 1420.6 | 1180.6 | 4827.7 | 52.4 | 0.0 |

Tokens/s counts prompt and completion tokens over the run's wall clock, divided by the replica's
node count. Completion tokens/s counts completion tokens only.

A per-teacher turn deadline matters for reasoning models. The first passes used 900 s, which
cancelled Kimi replies that needed longer: 14 of 32 attempts ended at `total_turn_timeout` with no
recorded tokens, and the run's wall clock was mostly that deadline. Every teacher now uses 3600 s
(`turn_timeout` in its JSON). A direct endpoint probe at 16 concurrency showed `/serve/teacher-kimi`
sustaining 637 completion tok/s with a 512-token cap (about 320/node) and 478 tok/s with the
calibration's own 32,768 cap and reasoning effort max, so the earlier 41 tok/s/node row measured the
deadline, not the server. Corrected rows live under `rollouts-20261222-calibration-long/`.

Agentic parts need the Pi harness to install Pi into task images (marin#13785); without it every
agentic attempt stops at `pi: command not found`.
