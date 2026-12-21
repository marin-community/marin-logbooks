# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired, dropless held-out prefix-muting loss curves for Snowball and Mochiko.

For each checkpoint and each integer N in 0..num_layers, mutes ONLY the routed
expert outputs in layers 0..N-1 while preserving attention, shared expert(s), and
residual connections, then scores the same 64 Paloma held-out documents used in
Logbook 165 (32 C4 English + 32 Dolma programming languages, truncated to 1,024
tokens, 1,023 next-token targets, mean negative log probability in nats/token).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.compat.hf_checkpoints import HfCheckpointIO, RepoRef
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import (
    GrugMoeHfConfig,
    SnowballConfig,
    SnowballTransformer,
    snowball_from_state_dict,
)
from levanter.store.cache import TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_16K, LCE_65K, LCE_262K, lce_model
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import _h100_ladder_model, _h100_ladder_rung
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import DEFAULT_DROPLESS_MOE_IMPLEMENTATION
from experiments.grug.moe_hero_ep.weights import restore_weights

DEFAULT_PALOMA_ROOT = "s3://marin-us-east-02a/marin/paloma"
PALOMA_VERSION = "2026.06.28"
DOMAINS = ("c4_en", "dolma_100_programing_languages")
BATCH_SIZE = 4
SEQ_LEN = 1024
DOCS_PER_DOMAIN = 32
PREFIX_JSONL_TAG = "PREFIX_JSONL:"


@dataclass(frozen=True)
class CheckpointSpec:
    run: str
    family: str  # "mochiko" or "snowball"
    variant: str  # e.g. "d512", "d768", "d1024", "d1536", "67b-a2b"
    stage: str  # e.g. "ctx4k", "ctx16k", "ctx65k", "ctx262k", "sft", "base-65k", ...
    step: int | None
    uri: str
    notes: str = ""


MOCHIKO_SPECS: tuple[CheckpointSpec, ...] = (
    # d512 (6 layers, d=512, latent=256, 384 experts top-8, 2 shared)
    CheckpointSpec(
        run="mochiko-d512-ctx4k",
        family="mochiko",
        variant="d512",
        stage="ctx4k",
        step=3930,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d512-ctx4k/2026.12.11/checkpoints/step-3930",
        notes="Mix25 4K pretraining endpoint (16B tokens)",
    ),
    CheckpointSpec(
        run="mochiko-d512-ctx16k",
        family="mochiko",
        variant="d512",
        stage="ctx16k",
        step=5083,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d512-ctx16k/2026.12.11/checkpoints/step-5083",
        notes="16K context extension (qk_mult=1.48)",
    ),
    CheckpointSpec(
        run="mochiko-d512-ctx65k",
        family="mochiko",
        variant="d512",
        stage="ctx65k",
        step=5267,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d512-ctx65k/2026.12.11/checkpoints/step-5267",
        notes="65K context extension (qk_mult=1.66)",
    ),
    CheckpointSpec(
        run="mochiko-d512-ctx262k",
        family="mochiko",
        variant="d512",
        stage="ctx262k",
        step=5300,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d512-ctx262k/2026.12.11/checkpoints/step-5300",
        notes="262K context extension (qk_mult=1.66 + log scaling)",
    ),
    CheckpointSpec(
        run="mochiko-d512-sft",
        family="mochiko",
        variant="d512",
        stage="sft",
        step=5384,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d512-sft-all-s0/2026.12.14/checkpoints/step-5384",
        notes="262K SFT from ctx262k (MOCHI_SFT scaled to d512)",
    ),
    # d768 (8 layers, d=768, latent=384, 384 experts top-8, 2 shared)
    CheckpointSpec(
        run="mochiko-d768-ctx4k",
        family="mochiko",
        variant="d768",
        stage="ctx4k",
        step=11420,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d768-ctx4k/2026.12.11/checkpoints/step-11420",
        notes="Mix25 4K pretraining endpoint (48B tokens)",
    ),
    CheckpointSpec(
        run="mochiko-d768-ctx16k",
        family="mochiko",
        variant="d768",
        stage="ctx16k",
        step=14769,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d768-ctx16k/2026.12.11/checkpoints/step-14769",
        notes="16K context extension (qk_mult=1.48)",
    ),
    CheckpointSpec(
        run="mochiko-d768-ctx65k",
        family="mochiko",
        variant="d768",
        stage="ctx65k",
        step=15303,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d768-ctx65k/2026.12.11/checkpoints/step-15303",
        notes="65K context extension (qk_mult=1.66)",
    ),
    CheckpointSpec(
        run="mochiko-d768-ctx262k",
        family="mochiko",
        variant="d768",
        stage="ctx262k",
        step=15398,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d768-ctx262k/2026.12.11/checkpoints/step-15398",
        notes="262K context extension (qk_mult=1.66 + log scaling)",
    ),
    CheckpointSpec(
        run="mochiko-d768-sft",
        family="mochiko",
        variant="d768",
        stage="sft",
        step=15642,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d768-sft/2026.12.16.1/checkpoints/step-15642",
        notes="262K SFT from ctx262k (MOCHI_SFT scaled to d768)",
    ),
    # d1024 (12 layers, d=1024, latent=512, 384 experts top-8, 2 shared)
    CheckpointSpec(
        run="mochiko-d1024-ctx4k",
        family="mochiko",
        variant="d1024",
        stage="ctx4k",
        step=30552,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1024-ctx4k/2026.12.11/checkpoints/step-30552",
        notes="Mix25 4K pretraining endpoint (128B tokens)",
    ),
    CheckpointSpec(
        run="mochiko-d1024-ctx16k",
        family="mochiko",
        variant="d1024",
        stage="ctx16k",
        step=39512,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1024-ctx16k/2026.12.11/checkpoints/step-39512",
        notes="16K context extension (qk_mult=1.48)",
    ),
    CheckpointSpec(
        run="mochiko-d1024-ctx65k",
        family="mochiko",
        variant="d1024",
        stage="ctx65k",
        step=40941,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1024-ctx65k/2026.12.11/checkpoints/step-40941",
        notes="65K context extension (qk_mult=1.66)",
    ),
    CheckpointSpec(
        run="mochiko-d1024-ctx262k",
        family="mochiko",
        variant="d1024",
        stage="ctx262k",
        step=41195,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1024-ctx262k/2026.12.11/checkpoints/step-41195",
        notes="262K context extension (qk_mult=1.66 + log scaling)",
    ),
    CheckpointSpec(
        run="mochiko-d1024-sft",
        family="mochiko",
        variant="d1024",
        stage="sft",
        step=41848,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1024-sft-all-s0/2026.12.14/checkpoints/step-41848",
        notes="262K SFT from ctx262k (MOCHI_SFT scaled to d1024)",
    ),
    # d1536 (16 layers, d=1536, latent=768, 384 experts top-8, 2 shared)
    CheckpointSpec(
        run="mochiko-d1536-ctx4k",
        family="mochiko",
        variant="d1536",
        stage="ctx4k",
        step=90767,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1536-ctx4k/2026.12.11/checkpoints/step-90767",
        notes="Mix25 4K pretraining endpoint (381B tokens)",
    ),
    CheckpointSpec(
        run="mochiko-d1536-ctx16k",
        family="mochiko",
        variant="d1536",
        stage="ctx16k",
        step=117386,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1536-ctx16k/2026.12.11/checkpoints/step-117386",
        notes="16K context extension (qk_mult=1.48)",
    ),
    CheckpointSpec(
        run="mochiko-d1536-ctx65k",
        family="mochiko",
        variant="d1536",
        stage="ctx65k",
        step=121631,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1536-ctx65k/2026.12.11/checkpoints/step-121631",
        notes="65K context extension (qk_mult=1.66)",
    ),
    CheckpointSpec(
        run="mochiko-d1536-ctx262k",
        family="mochiko",
        variant="d1536",
        stage="ctx262k",
        step=122385,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1536-ctx262k/2026.12.11/checkpoints/step-122385",
        notes="262K context extension (qk_mult=1.66 + log scaling)",
    ),
    CheckpointSpec(
        run="mochiko-d1536-sft",
        family="mochiko",
        variant="d1536",
        stage="sft",
        step=124326,
        uri="s3://marin-us-east-02a/marin/grug/mochiko-d1536-sft/2026.12.16.1/checkpoints/step-124326",
        notes="262K SFT from ctx262k (MOCHI_SFT scaled to d1536)",
    ),
)

SNOWBALL_SPECS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        run="snowball-base-42150",
        family="snowball",
        variant="67b-a2b",
        stage="base-65k",
        step=42150,
        uri="s3://marin-us-east-02a/marin/exports/grug/june-67b-a2b/step-42150/hf-bf16-vllm/d819cbc63780bd86",
        notes="Snowball 67B-A2B June cooldown base (65K context, step 42,150)",
    ),
    CheckpointSpec(
        run="snowball-sft-s2-thinking-630",
        family="snowball",
        variant="67b-a2b",
        stage="sft-s2-thinking",
        step=630,
        uri="s3://marin-us-east-02a/marin/exports/grug/june-67b-a2b-sft-s2-thinking/step-630/hf-bf16-vllm",
        notes="Snowball 67B-A2B stage-2 thinking SFT (from step 42,150)",
    ),
    CheckpointSpec(
        run="snowball-sft-s3-agentic-1903",
        family="snowball",
        variant="67b-a2b",
        stage="sft-s3-agentic",
        step=1903,
        uri="s3://marin-us-east-02a/marin/exports/grug/june-67b-a2b-sft-s3-agentic/step-1903/hf-bf16-vllm",
        notes="Snowball 67B-A2B stage-3 agentic SFT (step 1,903)",
    ),
    CheckpointSpec(
        run="snowball-datakit-sft-262k-0921",
        family="snowball",
        variant="67b-a2b",
        stage="datakit-sft-262k",
        step=None,
        uri="s3://marin-us-east-02a/models/open-athena--Grug-67B-A2B-Datakit-SFT-262K-2026.09.21",
        notes="Snowball 67B-A2B Datakit SFT 262K (2026-09-21, from 262K LCE base)",
    ),
)

ALL_SPECS: dict[str, CheckpointSpec] = {spec.run: spec for spec in (*MOCHIKO_SPECS, *SNOWBALL_SPECS)}


def mochiko_model_config(
    size: str,
    stage: str,
    *,
    moe_implementation: str = DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
    attention_implementation: str = "gpu_fa4_cute",
) -> GrugModelConfig:
    """Build the exact GrugModelConfig for a Mochiko rung and stage with dropless MoE eval."""
    base = _h100_ladder_model(_h100_ladder_rung(size))
    if stage == "ctx4k":
        cfg = base
    elif stage == "ctx16k":
        cfg = lce_model(base, LCE_16K)
    elif stage == "ctx65k":
        cfg = lce_model(base, LCE_65K)
    elif stage in ("ctx262k", "sft"):
        cfg = lce_model(base, LCE_262K)
    else:
        raise ValueError(f"Unknown Mochiko stage: {stage!r}")
    return dataclasses.replace(
        cfg,
        attention_implementation=attention_implementation,
        moe_implementation=moe_implementation,
        expert_chunks=1,
        num_expert_waves=1,
    )


def load_paloma_docs(
    paloma_root: str,
    domain: str,
    *,
    seq_len: int = SEQ_LEN,
    num_docs: int = DOCS_PER_DOMAIN,
) -> np.ndarray:
    """Load the first ``num_docs`` documents with length >= ``seq_len`` from Paloma validation."""
    path = f"{paloma_root.rstrip('/')}/{domain}-llama3/{PALOMA_VERSION}/validation"
    cache = TreeCache.load(path, exemplar={"input_ids": np.array([1], dtype=np.int32)})
    rows: list[np.ndarray] = []
    for start in range(0, len(cache), 256):
        for row in cache.get_batch_sync(slice(start, min(len(cache), start + 256))):
            ids = row["input_ids"]
            if len(ids) >= seq_len:
                rows.append(ids[:seq_len])
                if len(rows) == num_docs:
                    return np.asarray(rows, dtype=np.int32)
    raise ValueError(f"Too few documents of length >= {seq_len} in {path}: found {len(rows)}, needed {num_docs}")


def mute_mochiko_prefix(model: Transformer, count: int) -> Transformer:
    """Zero only the routed output projection (w_latent_up) in blocks 0..count-1.

    Matches Logbook 165's ``ablate.py:mute_prefix``: attention, shared experts,
    and residual paths remain active.
    """
    if count < 0 or count > model.config.num_layers:
        raise ValueError(f"count must be in [0, {model.config.num_layers}], got {count}")
    if count == 0:
        return model

    def select_up(m: Transformer) -> jax.Array:
        up = m.stacked_blocks.stacked.mlp.w_latent_up
        assert up is not None, "Mochiko expects LatentMoE w_latent_up"
        return up

    return eqx.tree_at(select_up, model, select_up(model).at[:count].set(0))


def mute_snowball_layer(model: SnowballTransformer, layer_index: int) -> SnowballTransformer:
    """Zero only the routed expert output projection (w_down) in block ``layer_index``.

    Preserves attention, the always-on shared expert, and residual connections.
    Calling this incrementally for ``layer_index = 0, 1, ..., N - 1`` mutes the
    prefix 0..N-1 while allocating only one layer's zero array at a time.
    """
    if layer_index < 0 or layer_index >= len(model.blocks):
        raise ValueError(f"layer_index must be in [0, {len(model.blocks)}), got {layer_index}")

    def select_down(m: SnowballTransformer) -> jax.Array:
        return m.blocks[layer_index].mlp.expert_mlp.w_down

    w_down = select_down(model)
    return eqx.tree_at(select_down, model, jnp.zeros_like(w_down))


def mute_snowball_window(model: SnowballTransformer, start: int, stop: int) -> SnowballTransformer:
    """Zero routed outputs in the half-open range [start, stop) on an otherwise intact model."""
    if not 0 <= start <= stop <= len(model.blocks):
        raise ValueError(f"Invalid window [{start}, {stop}) for {len(model.blocks)} layers")
    out = model
    for layer_index in range(start, stop):
        out = mute_snowball_layer(out, layer_index)
    return out


def mute_snowball_prefix(model: SnowballTransformer, count: int) -> SnowballTransformer:
    """Zero routed outputs in the first count layers."""
    return mute_snowball_window(model, 0, count)


@eqx.filter_jit
def score_mochiko(model: Transformer, tokens: jax.Array) -> jax.Array:
    """Mean next-token NLL (nats/token) over the S-1 targets for each document."""
    losses = model.next_token_loss(tokens, loss_weight=None, reduction="none", logsumexp_weight=None)
    return losses[:, :-1].mean(axis=-1)


@eqx.filter_jit
def score_snowball(model: SnowballTransformer, tokens: jax.Array) -> jax.Array:
    """Mean next-token NLL (nats/token) over the S-1 targets for each document."""
    hidden = model(tokens, mask=None)
    labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
    losses = fused_linear_softmax_cross_entropy_loss(
        hidden,
        model.output_proj,
        labels,
        weight=None,
        reduction="none",
        logsumexp_weight=None,
        dtype=jnp.float32,
    )
    return losses[:, :-1].mean(axis=-1)


def load_snowball_hf(
    uri: str,
    *,
    attention_implementation: str = "reference",
    moe_implementation: str = "sonic",
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[SnowballTransformer, SnowballConfig]:
    """Load an HF-format Snowball export directly onto the active explicit mesh."""
    raw_cfg = json.loads((StoragePath(uri) / "config.json").read_text())
    hf_cfg = GrugMoeHfConfig(**raw_cfg)
    cfg = dataclasses.replace(
        SnowballConfig.from_hf_config(hf_cfg),
        attention_implementation=attention_implementation,
        moe_implementation=moe_implementation,
        moe_capacity_factor=None,  # Dropless evaluation
    )
    io = HfCheckpointIO(SnowballConfig, reference_checkpoint=RepoRef(uri), HfConfigClass=GrugMoeHfConfig)
    state_dict = io.load_state_dict(uri, dtype=dtype)

    @eqx.filter_jit(donate="all")
    def _build(sd: dict[str, jax.Array]) -> SnowballTransformer:
        template = SnowballTransformer.init(cfg, key=jax.random.PRNGKey(0))
        return snowball_from_state_dict(template, sd)

    model = _build(state_dict)
    jax.block_until_ready(model)
    return model, cfg


def _emit_record(
    writer: csv.writer,
    file_handle,
    *,
    spec: CheckpointSpec,
    depth: int,
    hidden_dim: int,
    latent_dim: int | None,
    num_experts: int,
    top_k: int,
    num_shared: int,
    domain: str,
    count: int,
    losses: np.ndarray,
) -> None:
    assert losses.ndim == 1 and np.isfinite(losses).all(), f"Non-finite losses for {spec.run} {domain} N={count}"
    step_val = "" if spec.step is None else spec.step
    writer.writerows(
        [spec.run, spec.family, spec.variant, spec.stage, step_val, depth, hidden_dim, domain, i, count, float(v)]
        for i, v in enumerate(losses)
    )
    file_handle.flush()
    payload = {
        "run": spec.run,
        "family": spec.family,
        "variant": spec.variant,
        "stage": spec.stage,
        "step": spec.step,
        "depth": depth,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "num_experts": num_experts,
        "top_k": top_k,
        "num_shared": num_shared,
        "uri": spec.uri,
        "domain": domain,
        "n": count,
        "losses": [round(float(v), 8) for v in losses],
    }
    print(f"{PREFIX_JSONL_TAG}{json.dumps(payload, separators=(',', ':'))}", flush=True)


def evaluate_mochiko(
    spec: CheckpointSpec,
    batches: dict[str, np.ndarray],
    mesh: jax.sharding.Mesh,
    token_sharding: NamedSharding,
    writer: csv.writer,
    file_handle,
) -> None:
    t0 = time.monotonic()
    cfg = mochiko_model_config(spec.variant, spec.stage)
    metadata = json.loads((StoragePath(spec.uri) / "metadata.json").read_text())
    if spec.step is not None and int(metadata["step"]) != spec.step:
        raise ValueError(f"{spec.run}: expected step {spec.step}, got {metadata['step']}")
    policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
    raw_model = restore_weights(spec.uri, digest(metadata), cfg, mesh)
    model = policy.cast_to_compute(raw_model)
    del raw_model
    jax.block_until_ready(model)
    print(
        f"restored {spec.run} step={metadata['step']} depth={cfg.num_layers} "
        f"hidden={cfg.hidden_dim} latent={cfg.latent_dim} qk_mult={cfg.qk_mult} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    device_blocks = {
        domain: [jax.device_put(x, token_sharding) for x in data.reshape(-1, BATCH_SIZE, SEQ_LEN)]
        for domain, data in batches.items()
    }
    for count in range(cfg.num_layers + 1):
        modified = mute_mochiko_prefix(model, count)
        for domain, blocks in device_blocks.items():
            losses = np.concatenate([np.asarray(score_mochiko(modified, block)) for block in blocks])
            _emit_record(
                writer,
                file_handle,
                spec=spec,
                depth=cfg.num_layers,
                hidden_dim=cfg.hidden_dim,
                latent_dim=cfg.latent_dim,
                num_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_token,
                num_shared=cfg.num_shared_experts,
                domain=domain,
                count=count,
                losses=losses,
            )
        del modified
    print(f"prefix complete {spec.run} in {time.monotonic() - t0:.1f}s", flush=True)
    del model
    gc.collect()


def evaluate_snowball(
    spec: CheckpointSpec,
    batches: dict[str, np.ndarray],
    token_sharding: NamedSharding,
    writer: csv.writer,
    file_handle,
    *,
    windows: bool,
) -> None:
    t0 = time.monotonic()
    model, cfg = load_snowball_hf(spec.uri)
    print(
        f"restored {spec.run} depth={cfg.num_layers} hidden={cfg.hidden_dim} "
        f"experts={cfg.num_experts} top_k={cfg.num_experts_per_token} qk_mult={cfg.qk_mult} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    device_blocks = {
        domain: [jax.device_put(x, token_sharding) for x in data.reshape(-1, BATCH_SIZE, SEQ_LEN)]
        for domain, data in batches.items()
    }
    if windows:
        spans = [(0, 0), (0, 11), (0, 15)]
        spans.extend((i, i + width) for width in (4, 1) for i in range(cfg.num_layers - width + 1))
        for start, stop in spans:
            masked = mute_snowball_window(model, start, stop)
            for domain, blocks in device_blocks.items():
                values = np.concatenate([np.asarray(score_snowball(masked, block)) for block in blocks])
                if not np.isfinite(values).all() or len(values) != DOCS_PER_DOMAIN:
                    raise ValueError(f"Invalid scores for {spec.run}, {domain}, [{start}, {stop})")
                writer.writerows((spec.run, domain, i, start, stop, float(x)) for i, x in enumerate(values))
            file_handle.flush()
            print(f"Window complete {spec.run} [{start}, {stop})", flush=True)
            del masked
        return

    current = model
    for count in range(cfg.num_layers + 1):
        if count > 0:
            current = mute_snowball_layer(current, count - 1)
        for domain, blocks in device_blocks.items():
            losses = np.concatenate([np.asarray(score_snowball(current, block)) for block in blocks])
            _emit_record(
                writer,
                file_handle,
                spec=spec,
                depth=cfg.num_layers,
                hidden_dim=cfg.hidden_dim,
                latent_dim=None,
                num_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_token,
                num_shared=1,
                domain=domain,
                count=count,
                losses=losses,
            )
    print(f"prefix complete {spec.run} in {time.monotonic() - t0:.1f}s", flush=True)
    del current, model
    gc.collect()


def resolve_specs(names: list[str]) -> list[CheckpointSpec]:
    specs: list[CheckpointSpec] = []
    for name in names:
        if name == "mochiko-all":
            specs.extend(MOCHIKO_SPECS)
        elif name == "snowball-all":
            specs.extend(SNOWBALL_SPECS)
        elif name in ("mochiko-d512", "mochiko-d768", "mochiko-d1024", "mochiko-d1536"):
            variant = name.removeprefix("mochiko-")
            specs.extend(s for s in MOCHIKO_SPECS if s.variant == variant)
        elif name in ALL_SPECS:
            specs.append(ALL_SPECS[name])
        else:
            raise ValueError(f"Unknown checkpoint or group {name!r}; available: {sorted(ALL_SPECS)}")
    return specs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prefix routed-layer muting evaluation for Snowball and Mochiko.")
    parser.add_argument("targets", nargs="+", help="Checkpoint names or groups (e.g. mochiko-d512, snowball-base-42150)")
    parser.add_argument("--windows", action="store_true", help="Score isolated Snowball windows of 1 and 4 layers")
    parser.add_argument("--paloma-root", default=os.environ.get("PALOMA_ROOT", DEFAULT_PALOMA_ROOT))
    parser.add_argument("--output-dir", default=os.environ.get("IRIS_OUTPUT_DIR", "."))
    parser.add_argument(
        "--verify-metadata-only", action="store_true", help="Check checkpoint metadata/config without GPU eval"
    )
    args = parser.parse_args(argv)

    configure_coreweave_s3()
    specs = resolve_specs(args.targets)

    if args.windows and any(spec.family != "snowball" for spec in specs):
        parser.error("--windows requires Snowball checkpoints")
    if args.verify_metadata_only:
        for spec in specs:
            if spec.family == "mochiko":
                meta = json.loads((StoragePath(spec.uri) / "metadata.json").read_text())
                print(
                    f"OK mochiko {spec.run}: step={meta.get('step')} is_temporary={meta.get('is_temporary')}",
                    flush=True,
                )
            else:
                cfg = json.loads((StoragePath(spec.uri) / "config.json").read_text())
                print(
                    f"OK snowball {spec.run}: model_type={cfg.get('model_type')} "
                    f"layers={cfg.get('num_hidden_layers', cfg.get('num_layers'))} "
                    f"qk_mult={cfg.get('qk_mult')}",
                    flush=True,
                )
        return

    batches = {domain: load_paloma_docs(args.paloma_root, domain) for domain in DOMAINS}
    print("validation", [(k, v.shape) for k, v in batches.items()], flush=True)

    install(cutlass_kernel_cache())
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    assert jax.default_backend() == "gpu", f"Expected GPU backend, got {jax.default_backend()}"
    token_sharding = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))

    out_path = Path(args.output_dir) / ("windows.csv" if args.windows else "prefix.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with jax.set_mesh(mesh), out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        if args.windows:
            writer.writerow(["run", "domain", "doc", "start", "stop", "loss"])
        else:
            writer.writerow(
                ["run", "family", "variant", "stage", "step", "depth", "hidden_dim", "domain", "doc", "n", "loss"]
            )
        for spec in specs:
            if spec.family == "mochiko":
                evaluate_mochiko(spec, batches, mesh, token_sharding, writer, fh)
            elif spec.family == "snowball":
                evaluate_snowball(spec, batches, token_sharding, writer, fh, windows=args.windows)
            else:
                raise ValueError(f"Unknown family {spec.family!r}")


if __name__ == "__main__":
    main()
