# OpenEnv Phase 2 operational tooling

Archived copies of the scripts that ran the Inkling phase of the OpenEnv bring-up
(December 2026). The canonical versions live in
`experiments/openenv_bringup/`; these are byte copies kept together with the
freeze evidence so the operation can be reconstructed without reading the whole
experiment tree.

- `supervise_fleet.zsh` — loop that probes every replica's `/v1/models` every
  ten minutes, restarts only replicas that fail the probe, and every 45 minutes
  recounts uploaded rows and resubmits the rollout roots with freshly resolved
  endpoint URLs. Replica service ports change on every restart, so the periodic
  root refresh is what keeps clients pointed at live replicas.
- `probe_replicas.py` — one-shot (or looping) `GET /v1/models` probe per replica.
  A healthy idle replica answers in milliseconds; a wedged one times out.
- `submit_inkling_roots.zsh` — resolves the twelve replica URLs from
  `iris endpoints list` and submits one root per environment. It also carries the
  ortools stop-short gate and the pause marker that halts resubmits at teardown.
- `capture_freeze.zsh` / `watch_replica{,s}.zsh` — detect a frozen vLLM engine
  (its ten-second stats line stops) and record the container's process states,
  wait channels, GPU counters, engine log tail and py-spy stacks before any
  restart.

`freezes/` holds the two captures that identified the Inkling parser freeze:
`container.txt` (process state, wait channel, blocked syscall, GPU power and
temperature), `api-server-stacks.txt` / `engine-core-stacks.txt` / `pyspy-*.txt`
(py-spy thread dumps) and `log-tail.txt`. These are the evidence behind the
upstream vLLM issues drafted in the experiment STATUS file.

Secrets: the scripts read `~/Documents/secrets.env` at runtime; no credentials,
tokens or usernames are stored here. Endpoint addresses are cluster-internal IPs.
