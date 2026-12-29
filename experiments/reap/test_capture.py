# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Capture and scoring on a tiny random MoE: records must match a direct calculation."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from experiments.reap.capture import FLUSH_PROMPT, write_table
from experiments.reap.score import Tensors, expert_output, score_layer
from experiments.reap.vllm_plugin import reap_capture

LAYERS, EXPERTS, TOP_K, LATENT = 2, 12, 3, 16


def prompt(rng: np.random.Generator, length: int, samples: int) -> dict:
    sampled = np.sort(rng.choice(np.arange(1, length), samples, replace=False))
    return {
        "input_ids": rng.integers(2000, 9000, length).tolist(),
        "trained": (rng.random(length) < 0.6).tolist(),
        "sampled": np.pad(sampled, (0, 128 - samples), constant_values=-1).tolist(),
    }


@pytest.fixture
def run(tmp_path):
    """Two prompts and one unknown prompt in a padded batch, then a flush, through the recorder's taps."""
    rng, torch_rng = np.random.default_rng(0), torch.Generator().manual_seed(0)
    rows = [prompt(rng, 40, 20), prompt(rng, 25, 24)]
    write_table(rows, tmp_path / "table.npz")
    recorder = reap_capture.Recorder(str(tmp_path / "table.npz"), str(tmp_path), check=True)
    recorder.num_layers = LAYERS
    bias = torch.randn(EXPERTS, generator=torch_rng)
    unknown = rng.integers(2000, 9000, 9)
    ids = np.concatenate([rows[1]["input_ids"], unknown, rows[0]["input_ids"], np.zeros(6, int)])
    places = np.concatenate([np.arange(25), np.arange(9), np.arange(40), np.zeros(6, int)])
    state = {}
    for step, (step_ids, step_places) in enumerate([(ids, places), (FLUSH_PROMPT, np.arange(len(FLUSH_PROMPT)))]):
        recorder.begin(torch.from_numpy(step_ids), torch.from_numpy(step_places))
        for layer in range(LAYERS):
            latent = torch.randn(len(step_ids), LATENT, generator=torch_rng).to(torch.bfloat16)
            logits = torch.randn(len(step_ids), EXPERTS, generator=torch_rng)
            recorder.tap_input(latent, logits, bias, layer, TOP_K)
            recorder.tap_output(latent * 2, layer)
            recorder.finish_layer(layer)
            if step == 0:
                state[layer] = (latent, logits)
    files = list(tmp_path.glob("capture-*.safetensors"))
    assert len(files) == 1
    return rows, bias, state, files[0]


def test_records_match_a_direct_calculation(run):
    rows, bias, state, file = run
    records = load_file(file)
    assert records["rows"].tolist() == [1, 0]
    assert records["samples"].tolist() == [24, 20]
    starts = {1: 0, 0: 34}
    for layer, (latent, logits) in state.items():
        first = 0
        for place, row in enumerate([1, 0]):
            length = len(rows[row]["input_ids"])
            counts = np.zeros((2, EXPERTS))
            for position in range(length):
                scores = logits[starts[row] + position]
                best = torch.argsort(scores + bias, descending=True)[:TOP_K]
                gates = torch.sigmoid(scores[best])
                counts[int(rows[row]["trained"][position]), best] += 1
                if position in rows[row]["sampled"]:
                    assert records[f"experts.{layer}"][first].tolist() == best.tolist()
                    torch.testing.assert_close(records[f"weights.{layer}"][first], 2.5 * gates / gates.sum())
                    assert torch.equal(records[f"latent.{layer}"][first], latent[starts[row] + position])
                    assert torch.equal(records[f"routed.{layer}"][first], 2 * latent[starts[row] + position])
                    first += 1
            assert np.array_equal(records[f"counts.{layer}"][place].numpy(), counts)


def test_a_prompt_that_is_not_in_the_table_is_ignored(run, tmp_path):
    recorder = reap_capture.Recorder(str(tmp_path / "table.npz"), str(tmp_path), check=False)
    recorder.begin(torch.arange(50), torch.arange(50))
    assert not recorder.active and not recorder.flushing


def test_scores_are_the_mean_weighted_output_norm(run):
    *_, file = run
    records = Tensors([str(file)])
    chosen, weights, latent = records.read_all(["experts.0", "weights.0", "latent.0"])
    rng = torch.Generator().manual_seed(1)
    layer = {e: [torch.randn(LATENT, LATENT, generator=rng) for _ in range(3)] for e in range(EXPERTS)}
    up_projection = torch.randn(32, LATENT, generator=rng)
    group = torch.arange(len(chosen)) % 2
    combined = torch.zeros(len(chosen), LATENT)
    sums, combined = score_layer(EXPERTS, chosen, weights, latent, group, 2, layer.__getitem__, up_projection, combined)
    expected, total = torch.zeros(EXPERTS, 2, 3, dtype=torch.float64), torch.zeros_like(combined)
    for token in range(len(chosen)):
        for expert, weight in zip(chosen[token].tolist(), weights[token], strict=True):
            output = weight * expert_output(latent[token].float(), *layer[expert])
            total[token] += output
            expected[expert, token % 2] += torch.stack([torch.ones(()), output.norm(), (up_projection @ output).norm()])
    torch.testing.assert_close(sums, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(combined, total, rtol=1e-3, atol=1e-4)


def test_tensors_join_the_same_name_from_several_files(tmp_path):
    for index in range(2):
        save_file({"rows": torch.tensor([index], dtype=torch.int32)}, tmp_path / f"{index}.safetensors")
    assert Tensors([str(tmp_path / f"{index}.safetensors") for index in range(2)]).read("rows").tolist() == [0, 1]
    assert json.dumps(sorted(Tensors([str(tmp_path / "0.safetensors")]).entries)) == '["rows"]'
