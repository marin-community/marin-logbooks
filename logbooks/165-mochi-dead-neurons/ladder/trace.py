from dataclasses import replace

import jax
from levanter.grug.sharding import compact_grug_mesh
from replay_test import config

from experiments.grug.moe_hero_ep import train as t

c, r = config(1, "md-replay32-trace")
c = replace(
    c, model=replace(c.model, attention_implementation="reference"), optimizer=replace(c.optimizer, use_syrk=False)
)
tr = c.trainer.trainer
opt = c.optimizer.build(tr.num_train_steps)
mesh = compact_grug_mesh(expert_axis_size=64, replica_axis_size=1)
with t.set_mesh(mesh):
    state = jax.eval_shape(
        lambda: t.initial_state(
            c.model, optimizer=opt, mp=tr.mp, key=jax.random.PRNGKey(0), ema_beta=None, offload_opt_state=True
        )
    )
    mlp = state.params.stacked_blocks.stacked.mlp
    bank = mlp.expert_mlp
    print("gate", bank.w_gate, "gain", mlp.latent_norm.weight, flush=True)
    n = t._replay_norms.lower(bank.w_gate, bank.w_up, bank.w_down, mlp.latent_norm.weight)
    print("norms lowered", n.out_info["below"], flush=True)
    batch = t._make_synthetic_batch(batch_size=4096, max_seq_len=4096, vocab_size=c.model.vocab_size, seed=0, mesh=mesh)
    step = t._make_train_step(
        opt,
        tr.mp,
        z_loss_weight=c.trainer.z_loss_weight,
        ema_beta=None,
        watch_config=tr.watch,
        max_grad_norm=1.0,
        offload_opt_state=True,
        master_param_mode=c.trainer.master_param_mode,
    )
    a, b, watch = step.eval_shape(state, batch)
    print("loss", b["train/loss"], "norm", watch["grad/norm/stacked_blocks.0.mlp.expert_mlp.w_down"])
    keys = [f"grad/norm/stacked_blocks.{i}.{k}" for i in range(32) for k in ("mlp.expert_mlp.w_down", "shared.0.w_down")]
    assert all(watch[k].shape == () for k in keys)
    assert b[t.MOE_VALID_ASSIGNMENTS_METRIC].shape == b[t.MOE_DROPPED_ASSIGNMENTS_METRIC].shape == (32,)
    print("verified 64 gradient & 32 per-layer drop measurements")
