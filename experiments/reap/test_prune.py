# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from experiments.reap import prune


def test_a_pruned_checkpoint_keeps_the_best_experts_with_their_router_rows(tmp_path, monkeypatch):
    source, destination, scores = tmp_path / "source", tmp_path / "pruned", tmp_path / "scores"
    for folder in (source, scores):
        folder.mkdir()
    layers, experts, keep = 2, 6, 3
    best = [[5, 0, 3], [1, 2, 4]]
    tensors, weight_map = {}, {}
    for layer in range(layers):
        base = f"model.layers.{layer}.mlp"
        shard = {f"{base}.router.weight": torch.randn(experts, 4), f"{base}.router.bias": torch.randn(experts)}
        shard[f"{base}.latent_up_proj.weight"] = torch.randn(4, 4)
        for expert in range(experts):
            for name in ("gate_proj.weight", "gate_proj.weight_scale"):
                shard[f"{base}.experts.{expert}.{name}"] = torch.randn(4, 4)
        save_file(shard, source / f"{layer}.safetensors")
        tensors |= shard
        weight_map |= dict.fromkeys(shard, f"{layer}.safetensors")
        sums = np.ones((experts, 2, 2, 2, 3))
        sums[best[layer], ..., 2] = 9
        np.savez(scores / f"layer-{layer:02d}.npz", sums=sums)
    (source / "config.json").write_text(f'{{"num_hidden_layers": {layers}, "num_experts": {experts}}}')
    (source / "generation_config.json").write_text("{}")
    (source / "model.safetensors.index.json").write_text(prune.json.dumps({"weight_map": weight_map}))
    destination.mkdir()
    monkeypatch.setattr(prune, "configure_coreweave_s3", lambda: None)
    monkeypatch.setattr(
        prune.concurrent.futures, "ProcessPoolExecutor", lambda *_: prune.concurrent.futures.ThreadPoolExecutor(1)
    )
    command = ["prune", "--source", source, "--scores", scores, "--keep", keep]
    command += ["--criterion", "mean", "--destination", destination]
    monkeypatch.setattr(sys, "argv", [str(part) for part in command])
    prune.main()

    pruned = load_file(destination / "0.safetensors") | load_file(destination / "1.safetensors")
    assert prune.read_json(str(destination / "config.json"))["num_experts"] == keep
    assert set(prune.read_json(str(destination / "model.safetensors.index.json"))["weight_map"]) == set(pruned)
    assert (destination / "generation_config.json").exists()
    for layer in range(layers):
        base, kept = f"model.layers.{layer}.mlp", sorted(best[layer])
        assert torch.equal(pruned[f"{base}.router.weight"], tensors[f"{base}.router.weight"][kept])
        assert torch.equal(pruned[f"{base}.router.bias"], tensors[f"{base}.router.bias"][kept])
        assert torch.equal(pruned[f"{base}.latent_up_proj.weight"], tensors[f"{base}.latent_up_proj.weight"])
        for place, expert in enumerate(kept):
            for name in ("gate_proj.weight", "gate_proj.weight_scale"):
                assert torch.equal(pruned[f"{base}.experts.{place}.{name}"], tensors[f"{base}.experts.{expert}.{name}"])
        assert f"{base}.experts.{keep}.gate_proj.weight" not in pruned


def test_the_total_criterion_prefers_a_busy_expert_and_the_mean_a_strong_one():
    sums = np.zeros((1, 2, 1, 1, 1, 3))
    sums[0, 0, ..., 0], sums[0, 0, ..., 2] = 100, 200
    sums[0, 1, ..., 0], sums[0, 1, ..., 2] = 10, 50
    assert prune.kept_experts(prune.expert_scores(sums, "mean"), 1) == [[1]]
    assert prune.kept_experts(prune.expert_scores(sums, "total"), 1) == [[0]]
