# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Depth comparison at d512 using the native hero-EP trainer."""

import base64
import json
import os
import zlib
from dataclasses import replace

import click
import draccus
import jmp
from fray.cluster import ResourceConfig
from levanter.grug.grug_moe import OverflowRounds, ShadowExperts
from marin.experiment.cli import build_options

from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE,
    HERO_NODE_CPU,
    HERO_NODE_DISK,
    HERO_NODE_RAM,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import build_h100_ladder_run
from experiments.grug.moe_hero_ep.launch_scaling_ladder import HERO_TERMINATION_GRACE_SECONDS
from experiments.grug.moe_hero_ep.model import EarlyLayerExperts, NeuronTreatment, ResidualWarmup
from experiments.grug.moe_hero_ep.optimizer import BankOptimizer, ExpertNormalization
from experiments.grug.moe_hero_ep.train import MasterParamMode

STORE = os.environ["REPLAY_ROOT"]


def sample_data(template, recipe):
    data = draccus.decode(type(template), json.loads(zlib.decompress(base64.b64decode(recipe)))["data"])
    weights = data.train_weights[0][1]
    assert weights["c22q0"] < 5e-8
    cells = {
        name: replace(c, cache_dir=STORE + "/cluster=" + c.cache_dir.split("/cluster=")[1])
        for name, c in data.components.items()
        if c.flat_cache and name != "c22q0"
    }
    assert len(cells) == 199
    total = sum(weights[k] for k in cells)
    # Use phase one only and the full regional sample, avoiding sub-sequence-sized slices in rare cells.
    return replace(
        data,
        components=cells,
        train_weights={k: weights[k] / total for k in cells},
        target_budget=None,
        experiment_budget=None,
    )


def build(
    name,
    depth,
    seed,
    recipe,
    length,
    rate,
    steps,
    variant,
    mode,
    waves,
    keep_steps,
    transport,
    device="gb200",
    gpus=4,
    latent=256,
    batch=8,
    window=2048,
):
    base = build_h100_ladder_run(
        size="d512", run_id=name, num_steps=6144, batch_size=32, seed=seed, checkpoint_every=1024, version="dev"
    )
    if device == "h100":
        if variant.startswith("dense"):
            gpus = min(gpus, 2)
            resources = ResourceConfig.with_gpu("H100", count=gpus, cpu=16, ram="200g", disk="200g", replicas=1)
        else:
            assert gpus in (4, 8), f"Expected 4 or 8 H100s on one node, got {gpus}"
            resources = ResourceConfig.with_gpu(
                "H100",
                count=gpus,
                cpu=32 if gpus == 4 else 64,
                ram="400g" if gpus == 4 else "600g",
                disk="400g",
                replicas=1,
            )
    else:
        resources = ResourceConfig.with_gpu(
            "GB200", count=4, cpu=HERO_NODE_CPU, ram=HERO_NODE_RAM, disk=HERO_NODE_DISK, replicas=gpus // 4
        )
        if variant.startswith("dense"):
            gpus = 2
            resources = ResourceConfig.with_gpu("GB200", count=2, cpu=56, ram="420g", disk="400g", replicas=1)

    def config(ctx):
        c = base.build_config(replace(ctx, is_fingerprint=True, _deps=base.deps))
        model = replace(
            c.model,
            num_layers=depth,
            proxy_activations=transport != "original",
            latent_dim=512 if variant == "wide" else latent,
            sliding_window=min(window, length),
            max_seq_len=length,
            num_expert_waves=waves,
            half_bias_layers=3 if variant == "bias" else 0,
            shallow_loss_steps=256 if variant == "aux" else 0,
            llal_steps=512 if variant == "llal" else 0,
            local_warmup_steps=(
                1024 if variant == "local1k" else (256 if variant in ("local16", "local3", "both", "adamh16") else 0)
            ),
            local_warmup_layers=3 if variant == "local3" else 1,
            unit_gain_layers=3 if variant in ("gain", "both") else 0,
        )
        if variant in ("noshare", "sharedonly", "realloc", "dense", "densemid", "denseearly"):
            assert transport in ("pooled", "ring") and (
                depth == 24 or (variant == "dense" and depth == 48 and transport == "pooled")
            )
            model = replace(model, proxy_architecture=variant)
            if variant == "realloc":
                model = replace(model, num_experts=440)
            if variant.startswith("dense"):
                model = replace(model, num_experts=16, num_shared_experts=1, shared_expert_intermediate_dim=2048)
        if variant == "shift128":
            assert transport in ("pooled", "ring") and depth == 24
            model = replace(
                model,
                proxy_architecture=variant,
                num_experts=512,
                early_layer_experts=EarlyLayerExperts(num_layers=8, num_experts=128),
            )
        if variant in ("width256", "width128"):
            assert transport in ("pooled", "ring") and depth == 24
            early_width, late_width = (256, 256) if variant == "width256" else (128, 320)
            model = replace(
                model,
                proxy_architecture=variant,
                intermediate_dim=late_width,
                early_layer_experts=EarlyLayerExperts(
                    num_layers=8, num_experts=model.num_experts, intermediate_dim=early_width
                ),
            )
        if variant == "resbase" or variant in set(ResidualWarmup):
            assert transport in ("pooled", "ring") and depth == 24
        if variant in set(ResidualWarmup):
            model = replace(model, residual_warmup=ResidualWarmup(variant))
        if transport == "ring":
            model = replace(
                model,
                moe_implementation="ring_gather_combine",
                capacity_factor=None,
                pooled_transport_capacity_factor=None,
                num_expert_waves=1,
                shadow_experts=None,
                overflow_rounds=None,
            )
        elif transport not in ("original", "fixed"):
            model = replace(
                model,
                moe_implementation="ragged_all_to_all",
                capacity_factor=None if transport == "pooled" else 1.15,
                pooled_transport_capacity_factor=None,
                num_expert_waves=1,
                shadow_experts=ShadowExperts(count=6, rows_per_token=1) if transport == "shadow" else None,
                overflow_rounds=OverflowRounds(rows_per_token=2) if transport in ("rounds", "shadow") else None,
            )
        if transport != "original":
            assert model.report_capacity_overflow
        if variant == "branches":
            assert transport == "pooled" and mode == "host" and steps == 5420
        if variant in set(NeuronTreatment):
            model = replace(model, neuron_treatment=NeuronTreatment(variant))
        if variant == "capacity":
            model = replace(model, capacity_factor=4.0, pooled_transport_capacity_factor=2.0)
        optimizer = replace(
            c.optimizer, learning_rate=c.optimizer.learning_rate * rate, adam_lr=c.optimizer.adam_lr * rate
        )
        if variant in ("muon", "adam", "adamh"):
            optimizer = replace(optimizer, bank_optimizer=BankOptimizer("relative_" + variant))
        if variant == "adamh16":
            optimizer = replace(optimizer, bank_optimizer=BankOptimizer.RELATIVE_ADAMH)
        if variant == "ns10":
            optimizer = replace(optimizer, backend_steps=10)
        if variant == "per":
            optimizer = replace(optimizer, expert_normalization=ExpertNormalization.PER_EXPERT)
        validate_model_split(model, context_axis_size=1, expert_axis_size=gpus)
        t = c.trainer.trainer
        tracker = replace(
            t.tracker, tags=["grug", "moe", device, "proxy", f"depth-{depth}"], group="mochi-proxy", mode="offline"
        )
        saves = list(map(int, keep_steps.split(",")))
        assert sorted(set(saves)) == saves and saves[-1] == steps
        keep = [dict(every=n, until=n) for n in saves[:-1]] + [dict(every=steps, until=None)]
        master = MasterParamMode.DEVICE if mode == "device" else MasterParamMode.FP32_PINNED_HOST
        policy = jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[master])
        trainer = replace(
            t,
            mp=policy,
            checkpointer=replace(t.checkpointer, keep=keep),
            num_train_steps=12288,
            train_batch_size=batch,
            tracker=tracker,
            watch=replace(t.watch, interval=50),
        )
        if model.neuron_treatment is not None:
            assert steps == 5420 and mode == "host"
            source = f"{os.environ['MARIN_PREFIX']}/users/marin/grug/ml5-base-s{seed}-1221/dev/checkpoints/step-5120"
            trainer = replace(trainer, load_checkpoint=True, load_checkpoint_path=[*t.load_checkpoint_path, source])
        outer = replace(
            c.trainer,
            trainer=trainer,
            save_checkpoints=transport == "original",
            offload_opt_state=False,
            expert_axis_size=gpus,
            master_param_mode=master,
        )
        assert (
            outer.expert_axis_size == gpus
            and trainer.train_batch_size == batch
            and model.latent_dim == (512 if variant == "wide" else latent)
            and model.intermediate_dim == (320 if variant == "width128" else 256)
        )
        assert c.optimizer.backend_steps == 5 and c.optimizer.gate_router_weight_decay == 0.0
        return replace(
            c,
            optimizer=optimizer,
            termination_grace_seconds=None if ctx.is_fingerprint else HERO_TERMINATION_GRACE_SECONDS,
            model=model,
            trainer=outer,
            data=sample_data(c.data, recipe),
            processes_per_task=gpus if device == "h100" else min(gpus, 4),
            stop_after_steps=steps,
            proxy_root=os.environ["MARIN_PREFIX"] if transport != "original" else None,
            proxy_fork_step=5120 if variant == "branches" else None,
            eval=None,
            max_retries_failure=1,
            max_task_failures=1,
        )

    return replace(base, deps=(), build_config=config, runtime_args={"train_resources": resources})


@click.command()
@click.option("--name", required=True)
@click.option("--depth", type=int, required=True)
@click.option("--seed", type=int, required=True)
@click.option("--recipe", required=True)
@click.option("--length", type=int, required=True)
@click.option("--rate", type=float, required=True)
@click.option("--steps", type=int, required=True)
@click.option(
    "--variant",
    type=click.Choice(
        [
            "base",
            "branches",
            "ns10",
            "per",
            "capacity",
            "local16",
            "local3",
            "local1k",
            "gain",
            "both",
            "muon",
            "adam",
            "adamh",
            "adamh16",
            "bias",
            "aux",
            "llal",
            "wide",
            "noshare",
            "sharedonly",
            "realloc",
            "dense",
            "densemid",
            "denseearly",
            "shift128",
            "width256",
            "width128",
            "resbase",
            *[v.value for v in ResidualWarmup],
            *[v.value for v in NeuronTreatment],
        ]
    ),
    required=True,
)
@click.option("--mode", type=click.Choice(["device", "host"]), required=True)
@click.option("--waves", type=int, required=True)
@click.option("--keep-steps", required=True)
@click.option(
    "--transport",
    type=click.Choice(["original", "fixed", "capped", "pooled", "rounds", "shadow", "ring"]),
    default="original",
)
@click.option("--device", type=click.Choice(["gb200", "h100"]), default="gb200")
@click.option("--gpus", type=int, default=4)
@build_options
def main(**kwargs):
    return build(**kwargs)


if __name__ == "__main__":
    main()
