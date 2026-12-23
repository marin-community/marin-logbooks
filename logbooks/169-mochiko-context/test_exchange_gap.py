# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from .corpus import Example
from .exchange_gap import compare, main
from .long_agents import write_panel
from .prefix_swap import _hash, blocks


def _panel(tmp_path, source, *, count=4, defect=None, checkpoint="step-42"):
    docs = [Example(source, c, {}, "x") for c in "abcdef"[:count]]
    groups = list(blocks(docs))
    for j, group in enumerate(groups):
        for i, ex in enumerate(group):
            recent = " last étagère"
            # One Marin swap has exactly 4096 extra bytes, one has 4098.
            # The Qwen swaps in both pairs have at most 4096 extra bytes.
            bridge = "é" * (2047 + j if source == "book" and i == 0 else 2)
            # Distinct cut characters share their final UTF-8 byte. A bytewise
            # suffix matcher would overcount the Qwen bridge by one byte.
            full = ex.uid.upper() * (2 + i) + chr(233 + 64 * i) + bridge + recent
            target = "a" * (1 + 2 * j) if source == "book" else "ééx"
            group[i] = replace(ex, prompts={"4k": recent, "full": full}, target=target)

    def scores(model):
        qwen = model == "qwen"
        examples, original, swapped = [], [], []
        for j, group in enumerate(groups):
            for i, item in enumerate(group):
                donor = (i + (1 if qwen and defect == "donor" else -1)) % len(group)
                # Both directions transfer the same donor head. Its character length
                # varies by donor as well as tokenizer.
                head = 3 if qwen else 2
                text = group[donor].prompts["full"][: head + donor] + item.prompts["full"][head + i :]
                ex = replace(item, prompts={**item.prompts, "swapped": text})
                if qwen and i == 0 and j == 0:
                    if defect == "target":
                        ex = replace(ex, target="z")
                    elif defect in ("4k", "full"):
                        ex.prompts[defect] = "changed" + ex.prompts[defect]
                examples.append(ex)
                n = len(ex.target.encode())
                shift = 0 if qwen else (1 + 2 * j if source == "book" else 5)
                # A large shared block shift cancels only with paired draws across models.
                base = 10 + 50 * j
                losses = {"4k": base + shift, "full": base - 1 + 2 * shift, "swapped": base + 2 + 4 * shift}
                for cap, loss in losses.items():
                    # Equal and opposite bits cancel only if exchange partners stay together.
                    perturb = (-1) ** i if not qwen and cap == "swapped" and len(group) == 2 else 0
                    row = dict(
                        checkpoint="Qwen/Qwen3.5-2B-Base@" + "a" * 40 if qwen else checkpoint,
                        stage="qwen" if qwen else "ctx65k",
                        size="2B" if qwen else "d2048",
                        source=source,
                        uid=ex.uid,
                        condition=cap,
                        dataset_hash="original",
                        n_bytes=n,
                        n_tokens=1 if qwen else 2,
                        prompt_tokens=4 if cap == "4k" else (28 if qwen else 32),
                        target_hash=_hash(ex.target),
                        prompt_hash=_hash(ex.prompts[cap]),
                        bits=n * loss + perturb,
                    )
                    (swapped if cap == "swapped" else original).append(row)
        corpus, base_path, control = [tmp_path / f"{source}-{model}.{x}" for x in ("gz", "orig", "swapped")]
        digest = write_panel(corpus, examples[::-1] if qwen else examples)
        base_path.write_text("".join(json.dumps(r) + "\n" for r in original))
        control.write_text("".join(json.dumps(dict(r, dataset_hash=digest)) + "\n" for r in reversed(swapped)))
        return corpus, base_path, control

    return *scores("mochiko"), *scores("qwen")


def test_joint_exchange_bootstrap_and_byte_weighted_gap_survive_tokenizer_specific_cuts(tmp_path, capsys):
    books, code = _panel(tmp_path, "book"), _panel(tmp_path, "code", count=2)
    main(["--panel", *map(str, books), "--panel", *map(str, code)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    results = {(r["source"], r["bridge_limit_bytes"]): r for r in rows}
    book = results["book", None]
    assert (book["documents"], book["target_bytes"], book["blocks"]) == (4, 8, 2)
    assert book["max_bridge_bytes"] == {"mochiko": 4098, "qwen": 4096}
    assert book["qwen"]["short"]["value"] == 47.5
    assert book["mochiko"]["full"]["value"] == 51.5
    # Books contribute (1 + 3*3)/4 = 2.5, code contributes 5. Equal domain
    # weighting gives 3.75. The two book blocks yield extrema of 1 and 3.
    gap = results["book_code", None]["mochiko_minus_qwen"]
    slopes = {"short": 1, "full": 2, "swapped": 4, "benefit": 2, "distractor_cost": 3, "gain": -1}
    for key, slope in slopes.items():
        assert gap[key]["value"] == 3.75 * slope
        assert (gap[key]["low"], gap[key]["high"]) == pytest.approx(sorted((3 * slope, 4 * slope)))
    assert gap["gain"]["value"] == gap["benefit"]["value"] - gap["distractor_cost"]["value"]
    filtered = results["book", 4096]
    assert (filtered["documents"], filtered["target_bytes"], filtered["blocks"]) == (2, 2, 1)
    assert filtered["max_bridge_bytes"]["mochiko"] == 4096
    assert results["book_code", 4096]["mochiko_minus_qwen"]["gain"]["value"] == -3


def test_trios_stay_intact_in_primary_and_cannot_leave_partial_pairs_in_sensitivity(tmp_path):
    rows = compare([_panel(tmp_path, "book", count=3), _panel(tmp_path, "code", count=2)])
    by_key = {(r.source, r.bridge_limit_bytes): r for r in rows}
    book = by_key["book", None]
    assert (book.documents, book.blocks) == (3, 1)
    assert by_key["book", 4096].mochiko_minus_qwen is None
    assert ("book_code", 4096) not in by_key


@pytest.mark.parametrize("defect", ["target", "4k", "full", "donor"])
def test_rejects_mismatched_text_or_rotation_even_with_individually_valid_score_hashes(tmp_path, defect):
    panel = _panel(tmp_path, "book", count=3, defect=defect)
    with pytest.raises(ValueError, match=r"Mismatched|donor rotation"):
        compare([panel])


def test_aggregate_rejects_a_change_of_checkpoint_between_domains(tmp_path):
    with pytest.raises(ValueError, match="identical checkpoints"):
        compare([_panel(tmp_path, "book"), _panel(tmp_path, "code", checkpoint="step-43")])
