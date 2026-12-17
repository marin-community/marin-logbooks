"""Export a Snowflake SFT checkpoint to the released HF grug_moe format (BF16 safetensors).

Applies the pending QB router-bias update before export, as the Snowflake releases did.

Usage: python -m scratch_sfc.export_hf <width> <checkpoint dir> <output dir> [--compare-repo <hf repo>]
"""

import argparse
import dataclasses
import json

import equinox as eqx
import fsspec
import jax
import jax.numpy as jnp
import numpy as np
from haliax.partitioning import set_mesh
from levanter.checkpoint import load_checkpoint
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug_sft.ladder import OVERTRAINED_RUNGS, model_config, stage_plans
from experiments.grug_sft.special_token_lr import TOKENIZER
from experiments.grug_sft.special_token_train import _apply_qb_betas
from experiments.june_tpu_67b_a2b.moe.model import Block, Transformer
from experiments.june_tpu_67b_a2b.moe.rl_model import JuneSnowballConfig, JuneSnowballLMHeadModel
from levanter.models.snowball import SnowballConfig


RELEASE_CONFIG_FIELDS = {"eos_token_id": [128001, 128009], "dtype": "bfloat16", "begin_suppress_tokens": None}


def snowball_config(width: int, tokenizer: str = TOKENIZER) -> JuneSnowballConfig:
    rung = OVERTRAINED_RUNGS[width]
    training = model_config(rung, stage_plans(rung)[-1])
    shared = {f.name: getattr(training, f.name) for f in dataclasses.fields(SnowballConfig) if hasattr(training, f.name)}
    shared.pop("reference_checkpoint", None)
    shared.pop("tokenizer", None)
    return JuneSnowballConfig(**shared, tokenizer=tokenizer, capacity_factor=training.capacity_factor)


def load_params(config: JuneSnowballConfig, checkpoint: str, mesh) -> Transformer:
    shape = eqx.filter_eval_shape(lambda: Transformer.init(config.training_config(), key=jax.random.PRNGKey(0)))
    num_moe = sum(1 for b in shape.blocks if isinstance(b, Block) and b.mlp is not None)
    exemplar = {
        "params": shape,
        "pending_qb_betas": jax.ShapeDtypeStruct((num_moe, config.num_experts), jnp.float32),
    }
    loaded = load_checkpoint(exemplar, checkpoint, mesh=mesh, allow_partial=True)
    return _apply_qb_betas(loaded["params"], loaded["pending_qb_betas"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--compare-repo", default=None)
    # Exports on CoreWeave read the s3 copy of the SFT tokenizer.
    parser.add_argument("--tokenizer", default=TOKENIZER)
    args = parser.parse_args()
    config = snowball_config(args.width, args.tokenizer)
    mesh = compact_grug_mesh()
    with set_mesh(mesh):
        model = JuneSnowballLMHeadModel(load_params(config, args.checkpoint, mesh), config)
        converter = config.hf_checkpoint_converter()
        converter.save_pretrained(model, args.output, save_reference_code=False, dtype=jnp.bfloat16)
    # Match the released Snowflake config: stop on both EOS ids, record the dtype, no suppressed BOS.
    fs, root = fsspec.core.url_to_fs(args.output)
    with fs.open(f"{root}/config.json") as f:
        hf_config = json.load(f)
    hf_config.update(RELEASE_CONFIG_FIELDS)
    with fs.open(f"{root}/config.json", "w") as f:
        json.dump(hf_config, f, indent=2)
    print("exported", args.output)
    if args.compare_repo is None:
        return
    # Parity check against a released export of the same checkpoint: every tensor should match exactly.
    from huggingface_hub import snapshot_download
    from safetensors.numpy import load_file
    import glob, os, tempfile

    ref_dir = snapshot_download(args.compare_repo, allow_patterns=["*.safetensors", "config.json"])
    local = tempfile.mkdtemp()
    fs, root = fsspec.core.url_to_fs(args.output)
    for remote in fs.ls(root):
        if remote.endswith((".safetensors", ".json")):
            fs.get(remote, os.path.join(local, os.path.basename(remote)))
    ours = {}
    for f in glob.glob(os.path.join(local, "*.safetensors")):
        ours.update(load_file(f))
    ref = {}
    for f in glob.glob(os.path.join(ref_dir, "*.safetensors")):
        ref.update(load_file(f))
    worst = max(float(np.max(np.abs(ours[k].astype(np.float32) - ref[k].astype(np.float32)))) for k in ref)
    ref_cfg = json.load(open(os.path.join(ref_dir, "config.json")))
    our_cfg = json.load(open(os.path.join(local, "config.json")))
    cfg_diff = {k: (our_cfg.get(k), v) for k, v in ref_cfg.items() if our_cfg.get(k) != v and k != "transformers_version"}
    print(json.dumps({"tensors_ref": len(ref), "tensors_ours": len(ours), "missing": sorted(set(ref) - set(ours))[:5],
                      "max_abs_diff": worst, "config_diff": cfg_diff}))


if __name__ == "__main__":
    main()
