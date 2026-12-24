# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from dataclasses import replace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from .chunk_boundary import CUT_PILOTS
from .corpus import Example
from .direct_262 import PILOTS
from .exchange_gap import Result, compare, main
from .history_transfer import HistoryTransfer
from .interpolate import Endpoint
from .long_agents import write_panel
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .mrcr_replication import QWEN, QWEN_REVISION
from .prefix_swap import _hash, blocks, write_pairing
from .temporal_mean import TemporalMean


def _panel(tmp_path, source, *, count=4, defect=None, checkpoint="step-42", cap="4k", extra=0):
    docs = [Example(source, c, {}, "x") for c in "abcdef"[:count]]
    groups = list(blocks(docs))
    for j, group in enumerate(groups):
        for i, ex in enumerate(group):
            recent = " last étagère"
            # One Marin swap has exactly 4096 extra bytes, one has 4098.
            # The Qwen swaps in both pairs have at most 4096 extra bytes.
            bridge = "é" * (2047 + j + extra if source == "book" and i == 0 else 2)
            # Distinct cut characters share their final UTF-8 byte. A bytewise
            # suffix matcher would overcount the Qwen bridge by one byte.
            full = ex.uid.upper() * (2 + i) + chr(233 + 64 * i) + bridge + recent
            target = "a" * (1 + 2 * j) if source == "book" else "ééx"
            group[i] = replace(ex, prompts={cap: recent, "full": full}, target=target)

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
                    elif defect is not None and defect in (cap, "full"):
                        ex.prompts[defect] = "changed" + ex.prompts[defect]
                examples.append(ex)
                n = len(ex.target.encode())
                shift = 0 if qwen else (1 + 2 * j if source == "book" else 5)
                # A large shared block shift cancels only with paired draws across models.
                base = 10 + 50 * j
                losses = {cap: base + shift, "full": base - 1 + 2 * shift, "swapped": base + 2 + 4 * shift}
                for name, loss in losses.items():
                    # Equal and opposite bits cancel only if exchange partners stay together.
                    perturb = (-1) ** i if not qwen and name == "swapped" and len(group) == 2 else 0
                    row = dict(
                        checkpoint=f"{QWEN}@{QWEN_REVISION}" if qwen else checkpoint,
                        stage="qwen" if qwen else "ctx262k" if cap == "64k" else "ctx65k",
                        size="2B" if qwen else "d2048",
                        source=source,
                        uid=ex.uid,
                        condition=name,
                        dataset_hash="original",
                        n_bytes=n,
                        n_tokens=1 if qwen else 2,
                        prompt_tokens=4 if name == cap else (28 if qwen else 32),
                        target_hash=_hash(ex.target),
                        prompt_hash=_hash(ex.prompts[name]),
                        bits=n * loss + perturb,
                    )
                    (swapped if name == "swapped" else original).append(row)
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


def test_64k_qwen_uses_tokenizer_specific_cuts_and_reports_empty_strict_filter(tmp_path):
    panel = _panel(tmp_path, "book", cap="64k", extra=3)
    primary, strict = compare([panel], "64k")
    assert isinstance(primary, Result) and primary.mochiko_minus_qwen is not None
    assert primary.mochiko_minus_qwen["gain"].value == -2.5
    assert primary.max_bridge_bytes == {"mochiko": 4104, "qwen": 4102}
    assert (primary.pairs, primary.trios, strict.blocks) == (2, 0, 0)
    assert strict.min_pair_bridge_bytes == 4102 and strict.unavailable
    assert isinstance(strict, Result) and strict.mochiko_minus_qwen is None
    rows = compare([panel, _panel(tmp_path, "code", cap="64k")], "64k")
    pooled = next(r for r in rows if r.source == "book_code" and r.bridge_limit_bytes is not None)
    assert pooled.unavailable and "book" in pooled.unavailable
    assert isinstance(pooled, Result) and pooled.mochiko_minus_qwen is None
    qwen_swap = panel[-1]
    qwen_swap.write_text(qwen_swap.read_text().replace(QWEN_REVISION, "a" * 40))
    with pytest.raises(ValueError, match="Mixed checkpoint"):
        compare([panel], "64k")


def _native(tmp_path, source, *, raw=False, conflict=False):
    corpus, original, swapped = _panel(tmp_path, source, cap="64k")[:3]
    size = "d1536"
    parent, start = DIRECT_65K[size]

    def mean(run, saves, variant="model"):
        directory = f"root/grug/{run}/2026.12.23/checkpoints"
        return TemporalMean(
            tuple(Endpoint(f"{directory}/step-{start+t}", f"{variant}-{t}", "master_params") for t in saves)
        )

    window = (8, 16, 32, 64)
    matched = mean(MATCHED_PILOTS[size], offsets(size)[:4])
    transfer = HistoryTransfer(mean(PILOTS[size], window), matched, mean(CUT_PILOTS[size], window), 0.5)
    if conflict:
        matched = mean(MATCHED_PILOTS[size], offsets(size)[:4], "changed")
    base = {"checkpoint": f"root/{parent}/2026.12.23/checkpoints/step-{start}"} if raw else matched.metadata()
    result = []
    for arm, model in (("a", transfer.metadata()), ("b", base)):
        result.append(corpus)
        for path in (original, swapped):
            dst = tmp_path / f"{arm}-{path.name}"
            with dst.open("w") as out:
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    row.update(size=size, **model)
                    if arm == "a":
                        delta = {"64k": 0.125, "full": -0.5, "swapped": -0.25}[row["condition"]]
                        row["bits"] += delta * row["n_bytes"]
                    out.write(json.dumps(row) + "\n")
            result.append(dst)
    return tuple(result)


@pytest.mark.parametrize("raw", [True, False])
def test_native_transfer_minus_raw_or_matched_mean_keeps_blocks_and_signed_identity(tmp_path, capsys, raw):
    books = _native(tmp_path, "book", raw=raw)
    code = _native(tmp_path, "code", raw=raw)
    main(["--native-pair", "--recent", "64k", "--panel", *map(str, books), "--panel", *map(str, code)])
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    joint = [row for row in results if row["source"] == "book_code"]
    assert [r["blocks"] for r in joint] == [4, 3]
    for row in joint:
        assert row["a_checkpoint"].startswith("history_transfer:")
        assert row["b_checkpoint"].startswith("root/" if raw else "temporal_mean:")
        expected = {
            "short": 0.125,
            "full": -0.5,
            "swapped": -0.25,
            "benefit": 0.25,
            "distractor_cost": -0.375,
            "gain": 0.625,
        }
        for metric, delta in expected.items():
            assert row["a"][metric]["value"] - row["b"][metric]["value"] == pytest.approx(delta)
            assert list(row["a_minus_b"][metric].values()) == pytest.approx([delta] * 3)


def test_native_pair_rejects_reordered_sources_conflicting_manifests_and_target_count_changes(tmp_path):
    conflict = _native(tmp_path, "book", conflict=True)
    with pytest.raises(ValueError, match="Different manifests"):
        compare([conflict], "64k", native_pair=True)
    panel = _native(tmp_path, "code")
    path = panel[2]
    original = path.read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    rows[-1]["matched_sources"].reverse()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="increase strictly"):
        compare([panel], "64k", native_pair=True)
    path.write_text(original)
    for path in panel[-2:]:
        path.write_text(path.read_text().replace('"n_tokens": 2', '"n_tokens": 3'))
    with pytest.raises(ValueError, match="target token counts"):
        compare([panel], "64k", native_pair=True)


def test_native_pair_requires_identical_swaps_even_when_each_rotation_is_valid(tmp_path):
    panel = _panel(tmp_path, "code", cap="64k")
    for path in panel[-2:]:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            r.update(stage="ctx262k", size="d2048", checkpoint="step-44", n_tokens=2)
            r["prompt_tokens"] = 4 if r["condition"] == "64k" else 32
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="same exchanged prompt"):
        compare([panel], "64k", native_pair=True)


def test_cross_tokenizer_pairing_uses_one_native_plan_per_source_in_panel_order(tmp_path, capsys):
    backend = Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    panels, plans = [], []
    args = ["--recent", "64k"]
    for source in ("book", "code"):
        panel = _panel(tmp_path, source, cap="64k")
        plan = tmp_path / f"{source}.plan"
        with gzip.open(panel[0], "rt") as rows:
            write_pairing(plan, [Example(**json.loads(s)) for s in rows], tok, "64k")
        # Each prefix is a single word under the native tokenizer. Its ties
        # preserve the seeded pairs. The other tokenizer has different counts.
        for path in panel[1:3]:
            records = [json.loads(s) for s in path.read_text().splitlines()]
            for r in records:
                r["prompt_tokens"] = 2 if r["condition"] == "64k" else 3
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
        panels.append(panel)
        plans.append(plan)
        args.extend(["--panel", *map(str, panel), "--pairing", str(plan)])
    main(args)
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    pooled = [r for r in rows if r["source"] == "book_code"]
    assert [r["pairs"] for r in pooled] == [4, 3]
    assert pooled[0]["mochiko_minus_qwen"]["gain"]["value"] == -3.75
    with pytest.raises(ValueError, match="one --pairing"):
        compare(panels, "64k", pairings=plans[:1])
    with pytest.raises(ValueError, match="pairing documents"):
        compare(panels, "64k", pairings=plans[::-1])
