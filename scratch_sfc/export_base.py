"""Export a pre-LCE (8K) Snowflake pretraining checkpoint to the released HF grug_moe format (BF16 safetensors).

Same conversion as export_hf.py, but with the pretraining model config: 8,192-token context and the model's
default qk_mult (1.3), as the june_prep runs were trained. A pending QB router-bias update is applied when the
checkpoint carries one.

Usage: python -m scratch_sfc.export_base <width> <output dir>
"""

import argparse
import dataclasses
import json

import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
from haliax.partitioning import set_mesh
from levanter.checkpoint import load_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig

from experiments.grug_sft.ladder import OVERTRAINED_RUNGS, model_config, stage_plans
from experiments.grug_sft.special_token_lr import TOKENIZER
from experiments.grug_sft.special_token_train import _apply_qb_betas
from experiments.june_tpu_67b_a2b.moe.model import Block, Transformer
from experiments.june_tpu_67b_a2b.moe.rl_model import JuneSnowballConfig, JuneSnowballLMHeadModel
from scratch_sfc.export_hf import RELEASE_CONFIG_FIELDS

PRETRAIN_QK_MULT = 1.3


def base_config(width: int) -> JuneSnowballConfig:
    rung = OVERTRAINED_RUNGS[width]
    training = model_config(rung, stage_plans(rung)[0])
    training = dataclasses.replace(training, max_seq_len=rung.pretrain_context, qk_mult=PRETRAIN_QK_MULT)
    shared = {f.name: getattr(training, f.name) for f in dataclasses.fields(SnowballConfig) if hasattr(training, f.name)}
    shared.pop("reference_checkpoint", None)
    shared.pop("tokenizer", None)
    return JuneSnowballConfig(**shared, tokenizer=TOKENIZER, capacity_factor=training.capacity_factor)


def load_params(config: JuneSnowballConfig, checkpoint: str, mesh) -> Transformer:
    shape = eqx.filter_eval_shape(lambda: Transformer.init(config.training_config(), key=jax.random.PRNGKey(0)))
    num_moe = sum(1 for b in shape.blocks if isinstance(b, Block) and b.mlp is not None)
    betas = jax.ShapeDtypeStruct((num_moe, config.num_experts), jnp.float32)
    loaded = load_checkpoint({"params": shape, "pending_qb_betas": betas}, checkpoint, mesh=mesh, allow_partial=True)
    pending = loaded["pending_qb_betas"]
    if isinstance(pending, jax.ShapeDtypeStruct):
        print("no pending_qb_betas in checkpoint; exporting params as stored")
        return loaded["params"]
    return _apply_qb_betas(loaded["params"], pending)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int)
    parser.add_argument("output")
    args = parser.parse_args()
    rung = OVERTRAINED_RUNGS[args.width]
    config = base_config(args.width)
    print("checkpoint", rung.checkpoint, "max_seq_len", config.max_seq_len, "qk_mult", config.qk_mult)
    mesh = compact_grug_mesh()
    with set_mesh(mesh):
        model = JuneSnowballLMHeadModel(load_params(config, rung.checkpoint, mesh), config)
        config.hf_checkpoint_converter().save_pretrained(model, args.output, save_reference_code=False, dtype=jnp.bfloat16)
    fs, root = fsspec.core.url_to_fs(args.output)
    with fs.open(f"{root}/config.json") as f:
        hf_config = json.load(f)
    hf_config.update(RELEASE_CONFIG_FIELDS)
    with fs.open(f"{root}/config.json", "w") as f:
        json.dump(hf_config, f, indent=2)
    print("exported", args.output, {k: hf_config.get(k) for k in ("qk_mult", "max_position_embeddings", "sliding_window")})


if __name__ == "__main__":
    main()
