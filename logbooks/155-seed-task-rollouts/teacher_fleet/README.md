# Teacher fleets

Persistent serving endpoints for the eight #13659 teachers, one Iris root job per teacher, placed in the
PLAN home regions. `serve_teacher.py` loads a catalog entry unchanged and lowers it with
`marin.evaluation.serving_config.inference_config_for_model`; nothing here re-encodes serving settings.

## Fleet (one replica per teacher for calibration)

| teacher | catalog entry | cluster | endpoint | layout | GPUs |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash 1214 | `deepseek-ai/DeepSeek-V4.1-Flash-1214.yaml` | cw-rno2a | `/serve/teacher-deepseek` | TP8 | 8 |
| Amazon Ergo 1.0 | `Amazon-FMR/Ergo.yaml` | cw-rno2a | `/serve/teacher-ergo` | DP2 x TP8 | 16 |
| Mistral 5 Flash Preview | `mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml` | cw-rno2a | `/serve/teacher-mistral` | TP8 | 8 |
| Kimi K3.1 Pro REAP-50 | `penfever/Kimi-K3.1-Pro-REAP50.yaml` | cw-rno2a | `/serve/teacher-kimi` | TP8 x PP2 | 16 |
| Muse Spark Open NVFP4 | `unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml` | cw-us-east-02a | `/serve/teacher-muse` | TP8 x PP2 | 16 |
| Inkling 2 Small | `thinkingmachines/Inkling-2-Small-H100.yaml` | cw-us-east-02a | `/serve/teacher-inkling` | TP8 | 8 |
| GLM-5.3 AWQ INT4 | `cyankiwi/GLM-5.3-AWQ-INT4.yaml` | cw-us-west-01a | `/serve/teacher-glm` | TP8 | 8 |
| Hy4 NVFP4 | `RedHatAI/Hy4-NVFP4.yaml` | cw-us-west-01a | `/serve/teacher-hy4` | TP8 | 8 |

### Standby (durable config ready, NOT in rotation)

Verified via `serve_teacher.py` and in-region reasoning + tool-call + fixed-load benchmark, but kept out of `fleet_guard.py`, `TEACHERS`, and active shard rotation until scheduled:

| teacher | catalog entry | cluster | endpoint | layout | GPUs | fixed-load tok/s (c=16) |
|---|---|---|---|---|---|---|
| GLM-5.4 MXFP8 | `zai-org/GLM-5.4.yaml` | cw-us-east-08a | `/serve/teacher-glm54` | TP4 x PP2 (`[54, 52]`) | 8x GB200 (2 nodes) | 977.5 agg / 488.7 per node |

```bash
uv run python logbooks/155-seed-task-rollouts/teacher_fleet/serve_teacher.py \
  --model-config experiments/evaluation/serve/models/zai-org/GLM-5.4.yaml \
  --target-cluster cw-us-east-08a --endpoint-name /serve/teacher-glm54 \
  --priority interactive --description 'teacher-fleet: GLM-5.4 MXFP8 standby replica (#155)'
```

Priority: `interactive` on cw-rno2a and cw-us-east-02a (non-preemptible), `batch` with preemptible
placement on the cw-us-west-01a burst fleet.

## Launch

Run from a Marin checkout at the revision that carries the catalog entries (#13659), because that
checkout is the submitted worker workspace:

```bash
uv run python logbooks/155-seed-task-rollouts/teacher_fleet/serve_teacher.py \
  --model-config experiments/evaluation/serve/models/Amazon-FMR/Ergo.yaml \
  --target-cluster cw-rno2a --endpoint-name /serve/teacher-ergo \
  --priority interactive --description 'teacher-fleet: Ergo calibration replica (#155)'
```

Add `--instances N` to scale a teacher to `N` replicas behind its endpoint; `run_iris_service` then
runs them behind Marin's inference broker. `--dry-run` prints the resolved geometry, vLLM build and
arguments without submitting.

The endpoint is probed at `https://iris.oa.dev/proxy/serve/teacher-<name>/v1/models` from inside the
cluster; the served model name is `teacher-<catalog name>`.

## Health

`probe_fleet.py` runs as a cheap in-region CPU job and prints one line per endpoint: registered or not, the
`/v1/models` ids, live request counters, and the registered serving geometry.

```bash
PROBE=logbooks/155-seed-task-rollouts/teacher_fleet/probe_fleet.py
uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 1 --memory 4g --disk 5g \
  --enable-extra-resources --secret-behavior isolate -- \
  python -c "$(cat $PROBE)" /serve/teacher-deepseek /serve/teacher-ergo
```

The job's workspace is the Marin checkout, so the script text is passed inline (`python -c`) rather than
read from the logbooks path.

## Endpoint access

Endpoints are same-cluster only. A capability URL exists solely behind `https://iris.oa.dev`, which sits
behind Cloudflare Access, so a pod on another cluster cannot reach it (the redirect host does not even
resolve under the pod egress policy), and pod addresses from `list_endpoint_instances` are cluster-local.
A shard must run on the same cluster as the teacher it calls:

```python
inst = iris_ctx().client.list_endpoint_instances("/serve/teacher-ergo")[0]
base_url, api_key, model = inst.address.rstrip("/") + "/v1", "unused", "teacher-amazon-ergo-1.0"
```

Capability URLs are not minted at all (coordinator ruling 2026-12-22): a redirect chain embeds the token,
so an ordinary log line becomes a credential disclosure, and the mechanism buys nothing while endpoints
stay same-cluster.

## Replica plan from calibration

`plan_replicas.py` allocates each region's node budget across its teachers in proportion to
`output_tokens / (tokens-per-second-per-node × nodes-per-replica)`, one replica each first, and reports the
implied wall clock. Its input is the calibration report (tokens/s per node, nodes per replica, outstanding
output tokens per teacher); the figures in any scratch example are placeholders, not measurements.

```bash
uv run python logbooks/155-seed-task-rollouts/teacher_fleet/plan_replicas.py \
  --calibration calib.json --nodes rno2a=40 --nodes 02a=32 --nodes west-01a=39
```

## Readiness and health

`watch_fleet.py` runs in-region, waits for the endpoints to answer (bounded), and prints one `READY` line
with the time to readiness, the served model ids and the registered geometry, then a `HEALTH` line with
live request counters. It exits 0 when the wait ends, so `iris job wait` returns the report:

```bash
WATCH=logbooks/155-seed-task-rollouts/teacher_fleet/watch_fleet.py
uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 2 --memory 8g --disk 5g \
  --enable-extra-resources --secret-behavior isolate -- \
  python -c "$(cat $WATCH)" --timeout-minutes 90 /serve/teacher-deepseek
uv run iris --cluster=marin job wait <the root the command prints>
```

## Throughput sample

`sample_throughput.py` reads the vLLM counters twice, a fixed window apart, and reports aggregate output
and prompt tokens per second, tokens per second per node (pass `--nodes endpoint=N`), requests completed
and live concurrency plus KV-cache occupancy. Run it in-region while real traffic is flowing:

```bash
SAMPLE=logbooks/155-seed-task-rollouts/teacher_fleet/sample_throughput.py
uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 2 --memory 8g --disk 5g \
  --enable-extra-resources --secret-behavior isolate -- \
  python -c "$(cat $SAMPLE)" --seconds 120 --nodes /serve/teacher-ergo=2 /serve/teacher-ergo
```

## Daytona reachability probe

`probe_shellbox_daytona.py` answers whether a job on a given cluster can create and close one sandbox in one
Daytona account, in a chosen image-build mode. It drives `DaytonaMachineFactory`, the class the rollout
harness uses, from a two-line Dockerfile, so a pass here is the harness's own call passing. It prints one
verdict line per step and never the key, the environment, or an exception message.

```bash
PROBE=logbooks/155-seed-task-rollouts/teacher_fleet/probe_shellbox_daytona.py
uv run iris --cluster=marin job run --target-cluster cw-us-east-02a --cpu 2 --memory 8g --disk 20g \
  --enable-extra-resources --secret-behavior isolate --secret-ref secret/tasks/users/me/rl \
  --extra shellbox:daytona --egress-allow app.daytona.io:443 --egress-allow '*.app.daytona.io:443' \
  -- python -c "$(cat $PROBE)" --account rl --image-build declarative
```

Probe through Shellbox, never through the bare SDK. An earlier version of this probe called
`CreateSandboxFromImageParams(image=Image.from_dockerfile(...))` directly; that path raised
`DaytonaNotFoundError` for every Dockerfile build in every account, while the same Dockerfile through
`DaytonaMachineFactory` builds and starts a sandbox in under a minute. The raw call omitted the sandbox
fields the provider's builder expects, so it produced a false negative about account capability.

## Fixed-load serving benchmark

`bench_endpoint.py` sends a fixed number of concurrent completions with a fixed prompt and output budget to
each endpoint and reports completion tokens per second, aggregate and per node. It measures the serving ceiling
at a known concurrency; it is not the rollout mix, which the rollout-driver's calibration measures, and the two
must be reported separately.

```bash
BENCH=logbooks/155-seed-task-rollouts/teacher_fleet/bench_endpoint.py
uv run iris --cluster=marin job run --target-cluster cw-rno2a --cpu 4 --memory 16g --disk 5g \
  --enable-extra-resources --secret-behavior isolate -- \
  python -c "$(cat $BENCH)" --concurrency 16 --max-tokens 512 --rounds 2 \
  --nodes /serve/teacher-ergo=2 /serve/teacher-ergo
```

## Broker concurrency and timeouts

A teacher with more than one replica serves through Marin's inference broker, whose stock policy caps
each replica at 16 in-flight requests and abandons a request after 180 s. Finelog vLLM telemetry showed
that policy, not the engine, limiting three teachers: `inkling-west` held 15.5/16 running with its KV
cache at 5.5%, and `mistral-west` 15.4/16 at 7.5%, both with an empty queue. The 180 s abandon also
discards long generations that the shard client then pays for again: it waits 7,200 s per turn and
retries 8 times.

`serve_teacher.py` therefore exposes `--max-in-flight`, `--worker-request-timeout`, `--lease-timeout`
and `--proxy-request-timeout`, applied only to brokered endpoints (`--instances` above 1); the library
requires `0 < worker < lease < proxy`. Fleet policy for seed-task teachers: worker 1,800 s, lease
2,700 s, proxy 7,200 s, with in-flight set from measured KV headroom (inkling 64, mistral 64, glm 24,
hy4 16 because it is KV-bound).

```bash
uv run python logbooks/155-seed-task-rollouts/teacher_fleet/serve_teacher.py \
  --model-config experiments/evaluation/serve/models/thinkingmachines/Inkling-2-Small-H100.yaml \
  --target-cluster cw-us-west-01a --endpoint-name /serve/teacher-inkling-west --instances 4 \
  --max-in-flight 64 --worker-request-timeout 1800 --lease-timeout 2700 --proxy-request-timeout 7200 \
  --priority batch --preemptible --secret-ref secret/tasks/users/me/hf
```

## Region-local weights

Every CoreWeave cluster resolves the vLLM serving cache to the shared
`s3://marin-us-east-08a/tmp/ttl=14d/quick-serve-models/<slug>` prefix, so a replica on `cw-rno2a` or
`cw-us-east-02a` stages 450-780 GiB across regions at boot (500-2700 s measured). Two flags on
`serve_teacher.py` let a replica read a region-local copy instead, without touching the catalog entry:

- `--worker-env MARIN_TEMP_PREFIX=s3://<cluster-bucket>/marin` moves the serving cache into that cluster's
  own bucket. `stage_regional_weights.py` fills it from a CPU job; it resolves the destination through
  `resolve_cached_model_path`, the same call the replica makes, so the populated path is the one the
  replica reads, and it leaves the completion marker so the replica logs `model cache hit` at boot.
- `--model-location s3://<bucket>/<prefix>` serves the same pinned snapshot straight from an object-store
  directory. That works only for entries with `auto_overrides: false` (Kimi pins it this way): otherwise
  the lowering path reads `config.json` from the location at submit time, which needs object-store
  credentials on the submitting workstation.

The served model alias comes from the catalog `name`, never from the storage path, so a region copy still
advertises the teacher's production name.

## Endpoint naming per region

Endpoints are same-cluster only, and `list_endpoint_instances(name)` returns federated peer rows too while
the rollout client takes `instances[0]`, so one endpoint name must live on exactly one cluster. A copy of a
teacher in another region therefore takes a region-suffixed name (`-west`, `-w1..w3`, `-rno2a`, `-02a`);
the served alias stays the production one.

## Liveness guard

`fleet_guard.py` keeps the fleet whole. One `iris job list` call per pass reports every root's state and
each brokered root's live replica count; a root that looks wrong on three consecutive passes is
resubmitted with the exact flags in its `FLEET` entry. Endpoint HTTP health stays with `watch_fleet.py`,
which must run in-region.

```bash
MARIN_CHECKOUT=~/Documents/marin-worktrees/teacher-fleet uv run python \
  logbooks/155-seed-task-rollouts/teacher_fleet/fleet_guard.py --dry-run
```

It runs every 15 minutes as the `teacher-fleet guard` automation. Edit `FLEET` when replicas move; a
root missing from `FLEET` is never repaired.
