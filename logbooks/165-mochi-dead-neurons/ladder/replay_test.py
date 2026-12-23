import json
import tempfile
from pathlib import Path

import jax
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.launch_scaling_ladder import build_ladder_run
from experiments.grug.moe_hero_ep.train import GRAD_NORM_METRIC, _record_replay, _replay_norms


def config(racks, run_id):
    plan = build_ladder_run(
        run_id=run_id,
        size="d2048",
        num_layers=32,
        num_experts=512,
        num_steps=80680,
        racks=racks,
        batch_size=4096,
        max_grad_norm=1.0,
        checkpoint_every=16136,
        data_store="2026.08.16-us-east-06a",
        version="2026.12.23",
    )
    ctx = StepContext.for_fingerprint(runtime_arg_keys=plan.runtime_args, deps=plan.deps)
    return plan.build_config(ctx), plan.runtime_args["train_resources"]


def main():
    replay, resources = config(1, "md-replay32-test")
    orig, _ = config(2, "original")
    assert orig.model == replay.model
    assert orig.optimizer == replay.optimizer
    assert orig.data == replay.data
    assert replay.trainer.trainer.num_train_steps == orig.stop_step == 80680
    assert replay.trainer.trainer.train_batch_size == 4096
    assert replay.trainer.expert_axis_size == 64 and replay.trainer.replica_axis_size == 1
    assert replay.trainer.trainer.seed == orig.trainer.trainer.seed == 0
    assert not replay.trainer.save_checkpoints and replay.trainer.trainer.load_checkpoint is False
    assert replay.stop_step == 1200
    assert replay.trainer.trainer.watch.interval == 10 and replay.trainer.trainer.watch.is_enabled
    assert replay.max_retries_failure == 0
    print(resources, replay.trainer.trainer.mp, replay.model.capacity_factor, replay.model.latent_dim, flush=True)
    mesh = Mesh(np.array(jax.devices()), ("expert",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(None, "expert", None, None))
        rng = np.random.default_rng(123)
        w = [rng.normal(0, 0.08, size=shape).astype(np.float32) for shape in [(4, 8, 5, 7), (4, 8, 5, 7), (4, 8, 7, 5)]]
        for a in w[:2]:
            a[0, 7, :, 1] = 0
        w[2][0, 7, 1] = 0
        x = [a.astype("bfloat16").astype("float32") for a in w]
        sqs = np.stack([(a * a).sum(axis=-1 if i == 2 else -2) for i, a in enumerate(x)])
        joint = np.sqrt(sqs.sum(0))
        gain = np.arange(20, dtype=np.float32).reshape(4, 5)
        ret = _replay_norms(*(jax.device_put(a, sharding) for a in w), jax.device_put(gain, NamedSharding(mesh, P())))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "dev").mkdir()
            _record_replay(
                tmp,
                0,
                ret,
                {"train/loss": jax.numpy.array(1.0), GRAD_NORM_METRIC: jax.numpy.array(0.9)},
                {
                    f"grad/norm/stacked_blocks.{i}.{k}": jax.numpy.array(0.12)
                    for i in range(32)
                    for k in ("mlp.expert_mlp.w_down", "shared.0.w_down")
                },
            )
            out = json.loads((Path(tmp) / "dev/neurons-0000.json").read_text())
        np.testing.assert_array_equal(out["experts"], (joint < 0.3).any(2).sum(1))
        np.testing.assert_array_equal(out["strict"], (sqs.max(0) < 0.0001).sum((1, 2)))
        for i in range(1, 11):
            np.testing.assert_array_equal(out["below" if i == 3 else f"below{i:02}"], (joint < i / 10).sum((1, 2)))
        np.testing.assert_allclose(out["gain"], np.sqrt((gain * gain).mean(1)), rtol=1e-6)
        print("passed", out["below"], out["strict"], flush=True)


if __name__ == "__main__":
    main()
