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
repository, revision, license, context window, node count per replica, the generation/agent
arguments from the serving YAML, and `turn_timeout` (3600 s). `deepseek-v4.1-flash-1214-west.json`
and `mistral-5-flash-preview-west.json` point at the west-01a fallback replicas.
`image_build` selects the Daytona image path; 02a needs `declarative`.

## Results

| teacher | nodes | half | tasks | tokens/s/node | completion tok/s/node | mean completion | mean wall/task | failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amazon-ergo-1.0 | 2 | non-agentic | 250 | 295.7 | 213.3 | 2121 | 56.6 | 0.0 |
| amazon-ergo-1.0 | 2 | agentic | 16 | 933.8 | 59.6 | 10958 | 463.4 | 6.2% |
| inkling-2-small-h100 | 1 | non-agentic | 16 | 994.9 | 921.8 | 11161 | 109.1 | 0.0 |
| muse-spark-open-816b-a42b-nvfp4-h100 | 1 | non-agentic | 16 | 154.7 | 144.3 | 5082 | 82.5 | 0.0 |
| deepseek-v4.1-flash-1214 | 1 | non-agentic | 250 | 1231.6 | 1014.7 | 2935 | 148.6 | 0.0 |
| mistral-5-flash-preview | 1 | non-agentic | 250 | 1420.6 | 1180.6 | 4828 | 52.4 | 0.0 |
| kimi-k3.1-pro-reap50-h100 | 2 | non-agentic | 16 | — | ceiling ~239 | 1792 | 232.0 | 37.5% |
| glm-5.3-awq-int4 | 1 | non-agentic | 32 | lower bound | lower bound | 1918 | 352.1 | 0.0 |
| hy4-nvfp4-h100 | 1 | non-agentic | 32 | lower bound | lower bound | 4767 | 481.5 | 9.4% |

Tokens/s counts prompt and completion tokens over the run's wall clock, divided by the replica's
node count. Completion tokens/s counts completion tokens only. The 16-task rows use the corrected
3600 s turn deadline; the 32-task GLM/HY4 rows used 900 s, which cancels long reasoning replies and
understates their rates.

### Kimi

The first Kimi pass reported 41.4 tok/s per node. Its archive shows 14 of 32 attempts ending at the
900 s turn deadline with no recorded tokens. A direct probe at 16 concurrency measured
`/serve/teacher-kimi` at 637 completion tok/s with a 512-token cap and 478 with the calibration's
32,768 cap plus reasoning effort max (about 240/node), consistent with teacher-fleet's ceiling of
290/node. At 3600 s, 6 of 16 seed-task replies still failed transiently and mean completion was 1792
tokens, so Kimi is both deadline-sensitive and slow on real long prompts; size from the ceiling and
treat my failure rate as the risk case.

### Gaps

- 02a agentic calibration is blocked: Daytona snapshot creation returns a permanent validation error
  (400) in the 02a DATA org, in both snapshot and declarative image modes.
- GLM/HY4 corrected rows were interrupted by the west-01a resize window (endpoint restarts caused
  request retries); their 32-task rows stand as lower bounds.
- Agentic rows for deepseek and mistral follow their west replicas once staging settles.
