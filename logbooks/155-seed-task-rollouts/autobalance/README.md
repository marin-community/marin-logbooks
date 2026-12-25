# 155-autobalance

Automatic load balancing for the #155 teacher fleet. `STATUS.md` records the design, the measured
before/after windows, and the coordination log.

The code lives in the Marin tree so an in-region job imports the same modules the rollout lanes use:

| layer | code |
| --- | --- |
| 1 | `lib/marin/src/marin/inference/routing.py`, `lib/marin/src/marin/inference/worker.py` (`KvCacheGate`) |
| 2 | `lib/marin/src/marin/rollouts/shard_queue.py` |
| 3 | `lib/marin/src/marin/rollouts/replica_scaling.py`, `experiments/seed_rollouts/autobalance/` |

The in-region controller, queue publisher, fleet table and windowed load probe are under
`experiments/seed_rollouts/autobalance/`; its README carries the exact job commands.
