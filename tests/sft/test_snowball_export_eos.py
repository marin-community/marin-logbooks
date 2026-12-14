# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import jax
from rigging.filesystem.storage_path import StoragePath
from transformers import GenerationConfig

from experiments.post_training.long_loop.sft_runtime.export_writer import ExportConfig, export_weights, read_base_eos_ids
from experiments.post_training.long_loop.sft_runtime.model import GrugModelConfig, Transformer


def test_snowball_export_preserves_base_chat_stop_ids(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 9]}))
    model = GrugModelConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        num_experts=4,
        num_experts_per_token=2,
        max_seq_len=32,
        sliding_window=16,
        global_every=2,
    )
    config = ExportConfig(
        checkpoint="fixture",
        metadata_digest="fixture",
        model=model,
        destination=str(tmp_path / "export"),
        source_revision="a" * 40,
        max_position_embeddings=model.max_seq_len,
        eos_token_ids=read_base_eos_ids(StoragePath(str(base))),
    )
    export_weights(
        config,
        lambda _path, _digest, model, _mesh: Transformer.init(model, key=jax.random.key(0)),
        weights_kind="snowball_sft_frozen_router",
    )

    export = tmp_path / "export"
    assert GenerationConfig.from_pretrained(export).eos_token_id == [1, 9]
    manifest = json.loads((export / "export-manifest.json").read_text())
    assert manifest["request"]["config"]["eos_token_ids"] == [1, 9]
