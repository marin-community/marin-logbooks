# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from tokenizers import Tokenizer, normalizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from . import qwen  # noqa: E402 - torch is optional on JAX workers.


@pytest.mark.parametrize(
    ("kernel", "tile", "length"), [(1, 4, 9), (2, 1, 3), (4, 2, 17), (4, 7, 14), (4, 7, 15), (7, 3, 4)]
)
def test_tiled_depthwise_conv_matches_full_output_with_strided_right_padded_inputs(kernel, tile, length):
    channels = 5
    padding = kernel - 1
    budget = (tile + 3 * padding) * channels
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        conv = torch.nn.Conv1d(channels, channels, kernel, padding=padding, groups=channels, dtype=torch.float64)
        # Like projected QKV, time precedes channels in storage. Include an
        # offset and gaps on both axes to catch unbounded views of each tile.
        base = torch.randn(2, 2 * length + 1, 2 * channels, dtype=torch.float64)
    x = base[:, 1::2, ::2].transpose(1, 2)
    x[0, :, length // 2 :] = 0
    expected = conv(x)
    bounded = qwen._TiledConv1d(conv, budget)
    with torch.inference_mode():
        actual = bounded(x)
        x[0, :, length // 2 :] = 10
        changed = bounded(x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual[0, :, : length // 2], changed[0, :, : length // 2], rtol=0, atol=0)


def test_262k_conv_tiles_fit_32_bit_indexing_including_the_padded_tail():
    # Meta tensors exercise the real 35B geometry and module hooks without a
    # multi-gigabyte allocation. Check the input backing storage as well as shape.
    channels, length = 8192, 262144
    conv = torch.nn.Conv1d(channels, channels, 4, groups=channels, padding=3, bias=False, device="meta")
    x = torch.empty((1, length, channels), device="meta").transpose(1, 2)
    sizes = []

    def record(module, args, result):
        (tile,) = args
        assert tile.is_contiguous()
        sizes.append(max(tile.untyped_storage().nbytes() // tile.element_size(), result.numel()))

    with conv.register_forward_hook(record), torch.inference_mode():
        output = qwen._TiledConv1d(conv, qwen._MAX_ELEMENTS)(x)
    assert output.shape == (1, channels, length + 3)
    assert max(sizes) < torch.iinfo(torch.int32).max


@pytest.mark.parametrize("tile_budget", [qwen._MAX_ELEMENTS, 8192])
def test_moe_raw_target_scores_and_greedy_ids_match_multimodal_checkpoint(tmp_path, monkeypatch, tile_budget):
    # The smaller budget forces both convolutions and routed expert GEMMs
    # through multiple tiles in every applicable layer of this tiny model.
    monkeypatch.setattr(qwen, "_MAX_ELEMENTS", tile_budget)
    monkeypatch.chdir(tmp_path)
    repo = "Qwen/Qwen3.5-35B-A3B-Base"
    config = Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=127,
            hidden_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            tie_word_embeddings=False,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000000,
                partial_rotary_factor=1.0,
                mrope_section=[2, 3, 3],
                mrope_interleaved=True,
            ),
        ),
        vision_config=dict(depth=1, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=64),
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(143)
        Qwen3_5MoeForConditionalGeneration(config).bfloat16().save_pretrained(repo)
    raw = "e\u0301"
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, raw: 1, "é": 2}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.NFC()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(repo)
    scorer = qwen.QwenScorer("35B-A3B", device="cpu")
    assert scorer.tokenizer.decode(scorer.tokenizer.encode(raw, add_special_tokens=False)) == raw

    reference = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        repo, dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm"
    ).eval()
    rng = np.random.default_rng(76)
    tokens = rng.integers(1, 127, size=(2, 320), dtype=np.int32)
    # Two unequal prompts, with enough targets to cross the projection chunk boundary.
    positions = np.arange(260, dtype=np.int32)[None, :] + np.array([[9], [35]], dtype=np.int32)
    rows = np.arange(2)[:, None]
    targets = tokens[rows, positions + 1]
    for row, end in enumerate(positions[:, -1]):
        tokens[row, end + 1 :] = 0
    # Bound the routed hidden states observed by the dispatched HF module.
    routed_sizes = []

    def record_routed_sizes(module, args):
        hidden, indices, _ = args
        routed_sizes.append(hidden.numel() * indices.shape[-1])

    with scorer.model.model.layers[0].mlp.experts.experts.register_forward_pre_hook(record_routed_sizes):
        scores, greedy = scorer.score_greedy(tokens, positions, targets)
    assert max(routed_sizes) <= tile_budget
    with torch.inference_mode():
        ids = torch.from_numpy(tokens[:, : positions.max() + 1]).long()
        hidden = reference.model.language_model(input_ids=ids, use_cache=False).last_hidden_state
        logits = hidden.float() @ reference.lm_head.weight.float().T
        expected = logits.log_softmax(-1).numpy()[rows, positions, targets]
        expected_ids = logits.argmax(-1).numpy()[rows, positions]
    np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(greedy, expected_ids)
    tokens[0, positions[0, -1] + 1 :] = 42
    np.testing.assert_array_equal(scorer.score(tokens, positions, targets), scores)
