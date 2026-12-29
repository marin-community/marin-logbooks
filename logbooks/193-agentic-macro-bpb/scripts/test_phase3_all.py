# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Focused unit tests for Phase 3 perplexity + template-free C10_plain scorer (#193)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_phase3_all as p3


def test_plain_rendering_has_no_xml_and_canonical_args():
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Check repo status."},
        {
            "role": "assistant",
            "content": "Running git status.",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": '{"z": 1, "a": "git status"}'}}
            ],
        },
        {"role": "tool", "name": "bash", "content": "clean"},
    ]
    rendered = p3.format_plain_prefix(msgs)
    assert "<tool_call>" not in rendered
    assert "System:\nBe concise.\n\n" in rendered
    assert "User:\nCheck repo status.\n\n" in rendered
    assert 'Assistant:\nRunning git status.\nAction: bash({"a":"git status","z":1})\n\n' in rendered
    assert "Observation (bash):\nclean\n\n" in rendered
    assert rendered.endswith("Assistant:\n")


def test_strip_chat_args_preserves_serving_flags():
    raw = (
        "--enable-expert-parallel",
        "--default-chat-template-kwargs",
        '{"enable_thinking": true}',
        "--enable-auto-tool-choice",
        "--tool-call-parser=hermes",
        "--compilation-config",
        '{"cudagraph_mode": "FULL_AND_PIECEWISE"}',
    )
    cleaned = p3._strip_chat_args(raw)
    assert cleaned == (
        "--enable-expert-parallel",
        "--compilation-config",
        '{"cudagraph_mode": "FULL_AND_PIECEWISE"}',
    )


def test_all_13_preregistered_base_models_load_cleanly():
    prereg = json.loads(p3.PREREG_JSON.read_text())
    pairs = prereg["base_to_post_pairs"]
    assert len(pairs) == 13
    for pair in pairs:
        model, fam, weights, rev = p3.load_base_model(pair["base_id"])
        assert model.name == pair["base_id"]
        assert model.location == pair["base_weights"] == weights
        assert model.revision == pair["base_revision"] == rev
        assert model.apply_chat_template is False
        assert model.serve.tool_call_parser is None
        assert model.serve.reasoning_parser is None
        assert fam == pair["family"]


def test_summarize_c10_plain_splits():
    # Gold has highest ll/bytes on every question -> acc_norm = 1.0, zbits < log2(6)
    rows = []
    for i, dom in enumerate(p3.FIVE_REAL_DOMAINS):
        for sp in ("dev", "held_out"):
            rows.append(
                {
                    "question_id": f"{dom}-{sp}-{i}",
                    "domain": dom,
                    "split": sp,
                    "turn_third": "mid",
                    "gold_index": 2,
                    "scored_indices": [0, 1, 2, 3, 4, 5],
                    "choice_lls": [-10.0, -9.0, -1.0, -8.0, -11.0, -12.0],
                    "choice_bytes": [10, 10, 10, 10, 10, 10],
                }
            )
    s = p3.summarize_c10_plain(rows)
    assert s["dev"]["n_questions"] == 5
    assert s["held_out"]["n_questions"] == 5
    assert s["full"]["n_questions"] == 10
    assert s["full"]["c10_plain_acc_norm"] == 1.0
    assert s["full"]["c10_plain_zbits"] < math.log2(6)


def test_resolve_explicit_bos_info_local_dirs(tmp_path):
    # Case 1: Gemma-4-it style (bos_token set, add_bos_token omitted -> should return explicit BOS)
    d1 = tmp_path / "gemma_it"
    d1.mkdir()
    (d1 / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>"}))
    (d1 / "config.json").write_text(json.dumps({"text_config": {"bos_token_id": 2}}))
    assert p3.resolve_explicit_bos_info(str(d1), None) == ("<bos>", 2)

    # Case 2: add_bos_token=False -> must not force explicit BOS
    d2 = tmp_path / "no_bos"
    d2.mkdir()
    (d2 / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "add_bos_token": False}))
    (d2 / "config.json").write_text(json.dumps({"bos_token_id": 1}))
    assert p3.resolve_explicit_bos_info(str(d2), None) == (None, None)

    # Case 3: bos_token is dict with content
    d3 = tmp_path / "dict_bos"
    d3.mkdir()
    (d3 / "tokenizer_config.json").write_text(json.dumps({"bos_token": {"content": "<s>"}}))
    (d3 / "config.json").write_text(json.dumps({"bos_token_id": 1}))
    assert p3.resolve_explicit_bos_info(str(d3), None) == ("<s>", 1)
