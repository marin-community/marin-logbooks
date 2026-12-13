import loop_oracle as o
from layer_scan_probe import _tiny_config, SnowballLMHeadModel, Axis, compact_grug_mesh
import jax, jax.numpy as jnp, dataclasses
import haliax as hax
import numpy as np
o.TILE=8
with jax.set_mesh(compact_grug_mesh(expert_axis_size=8)):
    cfg=_tiny_config(num_layers=26, max_seq_len=128)
    model=SnowballLMHeadModel.init(Axis("vocab",cfg.vocab_size), cfg,key=jax.random.key(17))
    ids=jnp.arange(64,dtype=jnp.int32)%47
    full=jax.jit(lambda m,x:m(hax.named(x,('batch','position'))).array)(model,jnp.tile(ids,(8,1)))
    ref=jax.nn.log_softmax(full[0,59:63].astype(jnp.float32),axis=-1)
    forced=None
    for loop in ["scan","scan","group","unroll"]:
        m=dataclasses.replace(model,_config=dataclasses.replace(cfg,inference_compact_loop=loop)).prepare_compact_weights()
        res,rt=o.score(m,ids,jnp.int32(60),forced,loop=loop,dtype=jnp.float32)
        if forced is not None: np.testing.assert_array_equal(rt,forced)
        else: forced=rt
        print(loop,rt.shape,float(jnp.max(jnp.abs(res-ref))),flush=True)
        np.testing.assert_allclose(res,ref,rtol=1e-5,atol=1e-5)
