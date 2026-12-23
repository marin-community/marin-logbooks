# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Untie repeated global keys and values without changing the physical projection shapes.

Grug stores the local KV width in every layer. Each global layer initially ignores the
right-hand columns and repeats each active head for consecutive query groups. The
handoff copies those active columns, including the depthwise key filter, so each group
can subsequently train its own key and value. For a split into R groups, approximate
each group's historical gradient by 1/R of the tied gradient. This divides MuonH
momentum and Adam's first moment by R and Adam's second moment by R².
"""

import dataclasses
import functools
import logging
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard

from experiments.grug.moe_hero_ep.model import GrugModelConfig, _long_layer_schedule
from experiments.grug.moe_hero_ep.train import (
    HANDOFF_METADATA_KEY,
    GrugTrainState,
    _attribute_names,
    _tree_to_memory_kind,
)

logger = logging.getLogger(__name__)

KV_RULE = "repeat-global-kv-split-gradient-v1"
_ATTN = ("stacked_blocks", "stacked", "attn")
_K = (*_ATTN, "w_k")
_V = (*_ATTN, "w_v")
_CONV = (*_ATTN, "sconv_k", "weight")
_MOMENTS = {("momentum_buffer", _K): 1, ("momentum_buffer", _V): 1, ("mu", _CONV): 1, ("nu", _CONV): 2}


@functools.partial(jax.jit, static_argnums=(1, 2, 3, 4, 5))
def _repeat_global(leaf: jax.Array, dim: int, copies: int, every: int, power: int, on_host: bool) -> jax.Array:
    if on_host:
        leaf = _tree_to_memory_kind(leaf, "device")
    spec = jax.typeof(leaf).sharding.spec
    # The convolution is sharded along the channels being copied. Keep the large
    # projection's input dimension sharded, then restore each leaf's original layout.
    layout = P(*spec[:2], None)
    x = reshard(leaf, layout)
    cols = jnp.arange(x.shape[-1])
    indices = cols // (dim * copies) * dim + cols % dim
    repeated = x.at[:, :, indices].get(out_sharding=layout)
    if power:
        repeated = repeated / (copies**power)
    global_layers = _long_layer_schedule(x.shape[0], every)
    result = reshard(jnp.where(global_layers[:, None, None], repeated, x), spec)
    return _tree_to_memory_kind(result, "pinned_host") if on_host else result


@dataclass(frozen=True)
class GlobalKVExpansion:
    source_checkpoint: str
    source_step: int
    size: str
    source_heads: int
    target_heads: int
    head_dim: int
    num_heads: int
    num_layers: int
    global_every: int
    hidden_dim: int
    sconv_kernel: int

    @classmethod
    def for_model(cls, source_checkpoint: str, source_step: int, size: str, model: GrugModelConfig):
        """Bind an unexpanded Mochiko parent and the exact affected head layout."""
        old, new = model.global_kv_heads, model.stored_kv_heads
        if old is None or old >= new or new % old or new != model.local_kv_heads:
            raise ValueError("global KV expansion needs a smaller global head count dividing the local width")
        if not model.sconv or "k" not in model.sconv_sites:
            raise ValueError("expected the Mochiko depthwise key filter")
        if (
            not isinstance(source_checkpoint, str)
            or not source_checkpoint
            or type(source_step) is not int
            or source_step < 0
        ):
            raise ValueError("expected a source checkpoint path and step")
        return cls(
            source_checkpoint.rstrip("/"),
            source_step,
            size,
            old,
            new,
            model.inferred_head_dim,
            model.num_heads,
            model.num_layers,
            model.global_every,
            model.hidden_dim,
            model.sconv_kernel,
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        return {"rule": KV_RULE, **dataclasses.asdict(self)}

    def expand_tree(self, tree, *, optimizer: bool = False):
        """Copy global channels in the expanded static template, verifying every expected slot."""
        slots = _MOMENTS if optimizer else {("", leaf): 0 for leaf in (_K, _V, _CONV)}
        remaining = dict(slots)

        def copy_leaf(path, leaf):
            names = _attribute_names(path)
            for suffix in (_K, _V, _CONV):
                if names[-len(suffix) :] != suffix:
                    continue
                moment = names[-len(suffix) - 1] if optimizer else ""
                power = remaining.pop((moment, suffix), None)
                width = self.sconv_kernel if suffix == _CONV else self.hidden_dim
                if power is None or leaf.shape != (self.num_layers, width, self.target_heads * self.head_dim):
                    raise ValueError(f"unexpected KV layout at {jax.tree_util.keystr(path)} with shape {leaf.shape}")
                return _repeat_global(
                    leaf,
                    self.head_dim,
                    self.target_heads // self.source_heads,
                    self.global_every,
                    power,
                    leaf.sharding.memory_kind == "pinned_host",
                )
            return leaf

        result = jax.tree_util.tree_map_with_path(copy_leaf, tree)
        if remaining:
            raise ValueError(f"missing KV slots {list(remaining)}")
        return result

    def restore(self, state: GrugTrainState, checkpoint: str, metadata: dict) -> GrugTrainState:
        """Only clone the specified permanent parent, leaving tagged subsequent saves intact."""
        cfg = state.params.config
        parent = dataclasses.replace(cfg, global_kv_heads=self.source_heads)
        layout = self.for_model(self.source_checkpoint, self.source_step, self.size, parent)
        if layout != self or cfg.global_kv_heads != self.target_heads:
            raise ValueError("checkpoint handoff requires the expanded KV model template")
        step = int(state.step)
        if step != metadata["step"] or step < self.source_step:
            raise ValueError("KV handoff step does not match checkpoint")
        if HANDOFF_METADATA_KEY in metadata:
            if metadata[HANDOFF_METADATA_KEY] != self.checkpoint_metadata():
                raise ValueError("mismatched global KV expansion on resume")
            logger.info("Restored expanded global KV checkpoint %s", checkpoint)
            return state
        if (
            checkpoint.rstrip("/") != self.source_checkpoint
            or step != self.source_step
            or metadata.get("is_temporary") is not False
        ):
            raise ValueError("untagged checkpoint is not the permanent global KV parent")
        logger.info("Expanding global KV heads from %s to %s in %s", self.source_heads, self.target_heads, checkpoint)
        return dataclasses.replace(
            state,
            params=self.expand_tree(state.params),
            master_params=None if state.master_params is None else self.expand_tree(state.master_params),
            ema_params=None if state.ema_params is None else self.expand_tree(state.ema_params),
            opt_state=self.expand_tree(state.opt_state, optimizer=True),
        )

    @classmethod
    def for_inference(cls, mode: str, checkpoint: str, size: str, model: GrugModelConfig, metadata: dict):
        """Check the parent or trained layout against permanent checkpoint metadata."""
        if metadata.get("is_temporary") is not False:
            raise ValueError("KV inference requires a permanent checkpoint")
        if mode == "clone" and HANDOFF_METADATA_KEY not in metadata:
            return cls.for_model(checkpoint, metadata["step"], size, model)
        recorded = metadata.get(HANDOFF_METADATA_KEY)
        if mode != "expanded" or not isinstance(recorded, dict) or recorded.get("rule") != KV_RULE:
            raise ValueError("global KV inference mode does not match checkpoint handoff")
        plan = cls.for_model(recorded["source_checkpoint"], recorded["source_step"], size, model)
        if recorded != plan.checkpoint_metadata() or metadata["step"] < plan.source_step:
            raise ValueError("global KV checkpoint has a different expansion layout or invalid step")
        return plan
