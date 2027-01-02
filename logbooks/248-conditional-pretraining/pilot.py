# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-device Grug diagnostic, one document per row with equal-length segments."""

import argparse
import math
import time
from enum import StrEnum

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from levanter.grug.attention import attention
from levanter.grug.sharding import Pbatch, Plogits, compact_grug_mesh
from levanter.store.cache import TreeCache

from experiments.grug.base.model import Block, CausalSelfAttention, GrugModelConfig, RMSNorm, Transformer


class Arm(StrEnum):
    PREFIX = "B"
    ISOLATED = "C"
    ENCODER = "F"


FEATURES = 256
SEGMENTS = 4
WINDOW = 128
COUNT = 4


def prefix_mask(document: Array, segment: Array, control: Array, arm: Arm) -> Array:
    """Build the [batch, query, key] reference mask for packed prefixes."""
    same_doc = document[:, :, None] == document[:, None, :]
    positions = jnp.arange(document.shape[1])
    causal = positions[:, None] >= positions[None, :]
    if arm == Arm.PREFIX:
        return same_doc & causal
    if arm != Arm.ISOLATED:
        raise ValueError(arm)
    same_segment = segment[:, :, None] == segment[:, None, :]
    read_control = control[:, None, :] & same_segment
    read_text = ~control[:, :, None] & ~control[:, None, :] & causal
    return same_doc & (read_control | read_text)


def diagnostic_labels(tokens: Array) -> tuple[Array, Array]:
    """Encode frequent and absent token-ID residues as a cheap alignment probe."""
    counts = jax.nn.one_hot(tokens % FEATURES, FEATURES).sum(axis=-2)
    # Break ties deterministically, keeping integer frequency as the primary key.
    rank = counts + jnp.arange(FEATURES) / FEATURES
    positive = jax.lax.top_k(rank, COUNT)[1]
    negative = jax.lax.top_k(-rank, COUNT)[1]
    return jnp.concatenate((positive, negative), axis=-1), counts > 0


def cross_attention(layer: CausalSelfAttention, text: Array, controls: Array) -> Array:
    """Attend within one segment per batch row, using Grug's projection layout."""
    heads = layer.cfg.num_heads
    head_dim = layer.cfg.inferred_head_dim
    q = (text @ layer.w_q).reshape(*text.shape[:2], heads, head_dim)
    k = (controls @ layer.w_k).reshape(*controls.shape[:2], heads, head_dim)
    v = (controls @ layer.w_v).reshape(*controls.shape[:2], heads, head_dim)
    out = attention(q, k, v, None, implementation="reference").reshape(text.shape)
    return jnp.einsum("bsh,hd->bsd", out, layer.w_o, out_sharding=Pbatch)


class Conditional(eqx.Module):
    decoder: Transformer
    encoder: tuple[Block, ...]
    readers: tuple[CausalSelfAttention, ...]
    norms: tuple[RMSNorm, ...]
    features: Array
    negative: Array
    start: Array
    predictor: Array
    arm: Arm = eqx.field(static=True)

    @staticmethod
    def init(cfg: GrugModelConfig, arm: Arm, seed: int) -> "Conditional":
        """Initialize the same control embeddings for the two prefix variants."""
        dec, feat, neg, start, head, enc, read = jax.random.split(jax.random.key(seed), 7)
        depth = cfg.num_layers if arm == Arm.ENCODER else 0
        width = cfg.hidden_dim
        return Conditional(
            Transformer.init(cfg, key=dec),
            tuple(Block.init(cfg, key=k) for k in jax.random.split(enc, depth)),
            tuple(CausalSelfAttention.init(cfg, key=k) for k in jax.random.split(read, depth)),
            tuple(RMSNorm.init(width, cfg.layer_norm_eps) for _ in range(depth)),
            jax.random.normal(feat, (FEATURES, width)) * cfg.initializer_std,
            jax.random.normal(neg, (width,)) * cfg.initializer_std,
            jax.random.normal(start, (width,)) * cfg.initializer_std,
            jax.random.normal(head, (width, FEATURES)) / math.sqrt(width),
            arm,
        )

    def __call__(self, tokens: Array, ids: Array) -> tuple[Array, Array]:
        """Predict every text token and the next segment's full activity vector."""
        batch, segments, length = tokens.shape
        width = self.decoder.config.hidden_dim
        count = ids.shape[-1]
        controls = self.features[ids] + (jnp.arange(count) >= count // 2)[:, None] * self.negative
        # A text-side start query can read prior text even when controls cannot.
        start = jnp.broadcast_to(self.start, (batch, segments, 1, width))
        start = jax.sharding.reshard(start, Pbatch)
        controls = jax.sharding.reshard(controls, Pbatch)
        text = jnp.concatenate((start, self.decoder.token_embed.at[tokens].get(out_sharding=Pbatch)), axis=2)
        if self.arm == Arm.ENCODER:
            memory = controls.reshape(batch * segments, count, width)
            for block in self.encoder:
                memory = block(memory, jnp.ones((batch * segments, count, count), dtype=bool))
            text = text.reshape(batch, -1, width)
            mask = jnp.broadcast_to(jnp.tri(text.shape[1], dtype=bool), (batch, text.shape[1], text.shape[1]))
            for block, reader, norm in zip(self.decoder.blocks, self.readers, self.norms, strict=True):
                text = text + block.attn(block.rms_attn(text), mask)
                query = norm(text).reshape((batch * segments, length + 1, width), out_sharding=Pbatch)
                text = text + cross_attention(reader, query, memory).reshape(text.shape, out_sharding=Pbatch)
                text = text + block.mlp(block.rms_mlp(text))
            text = text.reshape(batch, segments, length + 1, width)
        else:
            per_segment = count + length + 1
            sequence = jnp.concatenate((controls, text), axis=2).reshape(batch, -1, width)
            index = jnp.broadcast_to(jnp.arange(sequence.shape[1]), sequence.shape[:2])
            mask = prefix_mask(jnp.zeros_like(index), index // per_segment, index % per_segment < count, self.arm)
            for block in self.decoder.blocks:
                sequence = block(sequence, mask)
            text = sequence.reshape(batch, segments, per_segment, width)[:, :, count:]
        text = self.decoder.final_norm(text)
        logits = jnp.einsum(
            "bsh,hd->bsd", text[:, :, :-1].reshape(batch, -1, width), self.decoder.output_proj, out_sharding=Plogits
        ).reshape(batch, segments, length, -1)
        predicted = (text[:, :-1, 1:] @ self.predictor).max(axis=2)
        return logits, predicted


def objective(model: Conditional, tokens: Array, ids: Array, active: Array) -> tuple[Array, Array]:
    """Compute conditional text loss and auxiliary next-segment loss."""
    logits, predicted = model(tokens, ids)
    logits = jax.sharding.reshard(logits, jax.P())
    lm = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), tokens).mean()
    aux = optax.sigmoid_binary_cross_entropy(predicted.astype(jnp.float32), active[:, 1:]).mean()
    return lm + 0.1 * aux, lm


def documents(cache_dir: str, n: int) -> np.ndarray:
    """Take one complete window group from each of the first n eligible documents."""
    cache = TreeCache.load(cache_dir, {"input_ids": np.zeros(0, dtype=np.int32)})
    rows = []
    for offset in range(0, len(cache), 256):
        for record in cache.get_batch_sync(range(offset, min(offset + 256, len(cache)))):
            tokens = record["input_ids"]
            if len(tokens) >= SEGMENTS * WINDOW:
                rows.append(np.asarray(tokens[: SEGMENTS * WINDOW], dtype=np.int32).copy())
            if len(rows) == n:
                return np.stack(rows).reshape(n, SEGMENTS, WINDOW)
    raise ValueError("Insufficient eligible documents")


def run(arm: Arm, cfg: GrugModelConfig, batches: np.ndarray, seeds: tuple[int, ...]) -> None:
    """Measure held-out sensitivity to swapping signed features across documents."""
    optimizer = optax.adamw(3e-4)

    def loss(weights, tokens, ids, active):
        compute = jax.tree.map(lambda x: x.astype(jnp.bfloat16), weights)
        return objective(compute, tokens, ids, active)

    @eqx.filter_jit
    def step(weights, opt_state, tokens):
        ids, active = diagnostic_labels(tokens)
        (_, lm), grads = eqx.filter_value_and_grad(loss, has_aux=True)(weights, tokens, ids, active)
        updates, opt_state = optimizer.update(grads, opt_state, weights)
        return eqx.apply_updates(weights, updates), opt_state, lm

    @eqx.filter_jit
    def evaluate(weights, tokens):
        ids, active = diagnostic_labels(tokens)
        correct = loss(weights, tokens, ids, active)[1]
        shuffled = loss(weights, tokens, jnp.roll(ids, 1, axis=0), active)[1]
        return correct, shuffled

    training = batches[1:101]
    validation = batches[101:] if len(batches) > 101 else batches[:1]
    for seed in seeds:
        model = Conditional.init(cfg, arm, seed)
        state = optimizer.init(eqx.filter(model, eqx.is_array))
        params = sum(x.size for x in jax.tree.leaves(model))
        print(f"arm={arm} parameters={params} device={jax.devices()[0].device_kind}", flush=True)

        for i, batch in enumerate(training, 1):
            model, state, lm = step(model, state, jnp.asarray(batch))
            if i == 1 or i % 25 == 0 or i == len(training):
                print(f"arm={arm} step={i} train_nll={float(lm):.5f}", flush=True)
                if not math.isfinite(float(lm)):
                    raise FloatingPointError(arm)
            if i == 1:
                start = time.monotonic()
        elapsed = time.monotonic() - start
        pairs = np.array([evaluate(model, jnp.asarray(batch)) for batch in validation], dtype=np.float64)
        if not np.isfinite(pairs).all():
            raise FloatingPointError(arm)
        correct, shuffled = pairs.mean(axis=0)
        differences = pairs[:, 1] - pairs[:, 0]
        print(
            f"arm={arm} seed={seed} seconds_after_first_step={elapsed:.3f} heldout_nll={correct:.6f} "
            f"shuffled_nll={shuffled:.6f} delta={differences.mean():.6f} "
            f"positive_batches={np.count_nonzero(differences > 0)}/{len(pairs)}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", help="Shuffled Fast Track 16K document cache")
    source.add_argument("--tiny", action="store_true", help="Two-step synthetic CPU check")
    args = parser.parse_args()
    if args.tiny:
        batches = np.random.default_rng(248).integers(0, 64, size=(3, 2, 2, 8), dtype=np.int32)
    else:
        if jax.device_count() != 1 or "H100" not in jax.devices()[0].device_kind:
            raise RuntimeError("The Datakit diagnostic requires one H100")
        batches = documents(args.cache, 133 * 8).reshape(133, 8, SEGMENTS, WINDOW)
    with jax.set_mesh(compact_grug_mesh()):
        for arm in Arm:
            width, depth = (768, 11) if arm == Arm.ENCODER else (1024, 14)
            if args.tiny:
                width, depth = 32, 2
            heads = max(1, width // 128)
            cfg = GrugModelConfig(
                vocab_size=64 if args.tiny else 16384,
                hidden_dim=width,
                intermediate_dim=width * 3,
                num_layers=depth,
                num_heads=heads,
                num_kv_heads=heads,
            )
            run(arm, cfg, batches, seeds=(248,) if args.tiny else (248, 249, 250))


if __name__ == "__main__":
    main()
