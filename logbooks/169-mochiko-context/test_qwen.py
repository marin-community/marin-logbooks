# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from tokenizers import Tokenizer, normalizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

from .qwen import QwenScorer  # noqa: E402 - torch is optional on JAX workers.


def test_moe_raw_target_scores_and_greedy_ids_match_multimodal_checkpoint(tmp_path, monkeypatch):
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
    scorer = QwenScorer("35B-A3B", device="cpu")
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
    scores, greedy = scorer.score_greedy(tokens, positions, targets)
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
