# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest

from .corpus import TOKENIZER_REVISION, Example
from .long_agents import write_panel
from .newton_scores import FEATURES
from .policy_comparison import compare, main
from .test_conditional_ensemble import CORRECTED, NATIVE, _mixture, _row

SHIFT = {"4k": 0.03, "16k": 0.02, "32k": 0.01, "full": -0.01}
FITTED = {"4k": [2, 1, 4], "16k": [4, 2, 2], "32k": [3, 4, 1], "full": [1, 1, 3]}


def _panel(root, *sources, stage="ctx65k"):
    shifts = {**SHIFT, "64k": 0.05, "128k": -0.02} if stage == "ctx262k" else SHIFT
    prompts = {cap: cap for cap in shifts}
    examples = [
        Example("book", "a", prompts, "cat"),
        Example("book", "b", prompts, "échoes"),
        Example("code", "a", prompts, "x" * 20),
        Example("agent", "a", prompts, "y" * 8),
    ]
    examples = [ex for ex in examples if ex.source in sources]
    prefix = "-".join(sources)
    corpus = root / f"{prefix}.gz"
    digest = write_panel(corpus, examples)

    def scores(recipe):
        rows = []
        for ex in examples:
            for cap in prompts:
                # Reuse the fixture's token distributions at the new caps, with distinct prompts.
                row = _row(ex, {"64k": "32k", "128k": "16k"}.get(cap, cap))
                row["conditional"]["temperature"] = 16
                row.update(
                    condition=cap,
                    prompt_hash=hashlib.sha256(prompts[cap].encode()).hexdigest(),
                    checkpoint=recipe,
                    dataset_hash=digest,
                    stage=stage,
                    size="d2048",
                    tokenizer_revision=TOKENIZER_REVISION,
                )
                if recipe == "joint":
                    change = row["n_bytes"] * shifts[cap]
                    row["token_bits"][0] += change
                    row["bits"] += change
                    row["first_bits"] += change
                rows.append(json.dumps(row) + "\n")
        path = root / f"{prefix}-{recipe}.jsonl"
        path.write_text("".join(rows if recipe == "standard" else reversed(rows)))
        return path

    return corpus, scores("standard"), scores("joint")


def test_joint_offsets_stay_paired_across_caps_policies_and_split_panels(tmp_path):
    single = _panel(tmp_path, "book", "code")
    split = [_panel(tmp_path, "book", "agent"), _panel(tmp_path, "code")]
    rows = {(r.source, r.candidate, r.reference): r for r in compare(split, 0.125)}
    for r in compare([single], 0.125):
        assert r == rows[r.source, r.candidate, r.reference]
    assert rows["agent", "standard_native", None].bpb_full.value == pytest.approx(6 / 8)
    native = rows["book_code", "standard_native", None]
    # The two books contribute 10 UTF-8 bytes, the single code example 20.
    assert native.bpb_full.value == pytest.approx((12 / 10 + 6 / 20) / 2)
    assert native.bpb_full.low < native.bpb_full.high
    for method in ("native", "bias"):
        delta = rows["book_code", "joint_" + method, "standard_" + method]
        for x, expected in zip(
            (delta.bpb_4k, delta.bpb_16k, delta.bpb_32k, delta.bpb_full, delta.g4, delta.g16),
            (*SHIFT.values(), 0.04, 0.03),
            strict=True,
        ):
            assert (x.value, x.low, x.high) == pytest.approx([expected] * 3)
    # The weaker bias saves 0.01 BPB on both views for each recipe.
    assert rows["book", "joint_both", "joint_native"].bpb_4k.value == pytest.approx(-0.01)
    assert rows["book", "joint_both", "standard_native"].bpb_4k.value == pytest.approx(0.02)
    paired = rows["book", "joint_both", "standard_both"]
    assert paired.bpb_full.value == pytest.approx(rows["book", "joint_ensemble", "standard_ensemble"].bpb_full.value)


def test_stronger_bias_uses_its_own_short_view_per_cap(tmp_path):
    panel = _panel(tmp_path, "code")
    results = {(r.candidate, r.reference): r for r in compare([panel], 0.25)}
    row = results["joint_both", "joint_native"]

    def mixed(cap):
        def adjusted(view):
            first, *rest = CORRECTED[view]
            return [first + SHIFT[view] * 20, *rest]

        return _mixture(adjusted("4k"), adjusted(cap)) / 20

    assert row.bpb_full.value == pytest.approx(mixed("full") - (sum(NATIVE["full"]) / 20 + SHIFT["full"]))
    assert results["joint_both", None].g16.value == pytest.approx(mixed("16k") - mixed("full"))
    assert results["joint_both", "standard_native"].bpb_32k.value == pytest.approx(
        mixed("32k") - sum(NATIVE["32k"]) / 20
    )


@pytest.mark.parametrize("field", ["tokenizer_revision", "size", "prompt_hash", "checkpoint", "temperature"])
def test_rejects_unmatched_settings_or_inputs_across_panels(tmp_path, field):
    book, code = _panel(tmp_path, "book"), _panel(tmp_path, "code")
    path = code[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if field == "temperature":
        rows[-1]["conditional"][field] = 32
    elif field in {"prompt_hash", "tokenizer_revision"}:
        rows[-1][field] = "other"
    else:
        for row in rows:
            row[field] = "other"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=r"tokenizer|Different"):
        compare([book, code], 0.25)


def test_repeated_domain_cannot_overwrite_a_previous_panel(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        compare([_panel(tmp_path, "book", "agent"), _panel(tmp_path, "book", "code")], 0.125)


def _qwen_panel(root, *sources, stage="ctx65k"):
    corpus, standard, joint = _panel(root, *sources, stage=stage)
    qwen = standard.with_suffix(".qwen")
    rows = []
    for row in map(json.loads, standard.read_text().splitlines()):
        # Qwen uses two tokens per target, Mochiko uses three for the same bytes.
        offset = row["n_bytes"] * (0.01 if row["uid"] == "a" else 0.03)
        long_offset = row["n_bytes"] * (0.02 if row["uid"] == "a" else 0.05)
        tokens = {
            "4k": [4 + offset, 5],
            "16k": [1, 3],
            "32k": [4, 3],
            "64k": [3 + long_offset, 5],
            "128k": [1, 4],
            "full": [2, 4],
        }[row["condition"]]
        del row["conditional"], row["tokenizer_revision"]
        row.update(
            checkpoint="Qwen/Qwen3.5-2B-Base@" + "a" * 40,
            stage="qwen",
            size="2B",
            bits=sum(tokens),
            n_tokens=2,
            first_bits=tokens[0],
            token_bits=tokens,
        )
        rows.append(row)
        if row["condition"] == "16k":
            rows.append(dict(row, condition="8k"))
    qwen.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return corpus, standard, joint, qwen


def _add_newton(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["prompt_tokens"] = 701
        conditional = row["conditional"]
        conditional["bank"] = 700
        # Ridge 64 changes both predictors. Ridge 256 stays exactly at the fixed .125 prior.
        index = list(conditional["arms"]).index("blend_0125")
        tokens = zip(FITTED[row["condition"]], row["token_bits"], conditional["token_delta_bits"], strict=True)
        changes = [[fitted - native, fixed[index]] for fitted, native, fixed in tokens]
        row["newton"] = dict(
            coefficient=0.125,
            ridges=[64, 256],
            features=FEATURES,
            bank=188,
            labels=512,
            theta=[[0.25, 0.0, 0.125, 0.25], [0.125] * 4],
            token_delta_bits=changes,
            delta_bits=list(map(sum, zip(*changes, strict=True))),
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_joint_newton_uses_fitted_short_and_long_views_and_preserves_fixed_contrasts(tmp_path):
    panels = [_qwen_panel(tmp_path, "book", "agent"), _qwen_panel(tmp_path, "code")]
    previous = compare(panels, 0.125)
    for panel in panels:
        _add_newton(panel[2])
    extended = compare(panels, 0.125, joint_newton=64)
    assert [r for r in extended if r.ridge is None] == previous
    rows = {(r.candidate, r.reference): r for r in extended if r.source == "book_code"}
    factor = (2 / 10 + 1 / 20) / 2
    expected = {
        "joint_newton": {cap: _mixture(FITTED["4k"], view) * factor for cap, view in FITTED.items()},
        "joint_newton_bias": {cap: sum(view) * factor for cap, view in FITTED.items()},
    }
    for candidate, loss in expected.items():
        level = rows[candidate, None]
        assert level.bpb_4k.value == pytest.approx(sum(FITTED["4k"]) * factor)
        assert level.bpb_full.value == pytest.approx(loss["full"])
        assert level.g16.value == pytest.approx(loss["16k"] - loss["full"])
        for ref in ("standard_native", "joint_native", "joint_both", "qwen_native", "qwen_two"):
            delta = rows[candidate, ref]
            assert delta.bpb_32k.value == pytest.approx(loss["32k"] - rows[ref, None].bpb_32k.value)
            assert delta.g4.value == pytest.approx(level.g4.value - rows[ref, None].g4.value)
            if ref.startswith("qwen"):
                assert delta.g4_distance is not None
                assert delta.g4_distance.absolute.value == pytest.approx(abs(delta.g4.value))


def test_optional_joint_newton_cli_uses_selected_ridge_without_qwen(tmp_path, capsys):
    panel = _panel(tmp_path, "book")
    _add_newton(panel[2])
    args = ["--panel", *map(str, panel), "--coefficient", ".125"]
    main(args)
    original = capsys.readouterr().out.splitlines()
    main([*args, "--joint-newton", "256"])
    extended = capsys.readouterr().out.splitlines()
    assert [line for line in extended if "ridge" not in json.loads(line)] == original
    rows = {(r["candidate"], r["reference"]): r for r in map(json.loads, extended)}
    assert rows["joint_newton", None]["ridge"] == 256
    assert rows["joint_newton_bias", None]["g4"] == rows["joint_bias", None]["g4"]
    assert rows["joint_newton", "joint_both"]["bpb_full"] == {"value": 0.0, "low": 0.0, "high": 0.0}


def test_newton_requires_matching_calibration_on_every_joint_panel(tmp_path):
    panels = [_panel(tmp_path, "book"), _panel(tmp_path, "code")]
    _add_newton(panels[0][2])
    with pytest.raises(ValueError, match="prompt_newton scores"):
        compare(panels, 0.125, joint_newton=64)
    _add_newton(panels[1][2])
    with pytest.raises(ValueError, match="Different calibration settings"):
        compare(panels, 0.25, joint_newton=64)


def test_ordered_ids_make_same_recipe_budget_deltas_auditable(tmp_path, capsys):
    panels = [_qwen_panel(tmp_path, "book"), _qwen_panel(tmp_path, "code")]
    args = ["--identities"]
    for panel in panels:
        args.extend(["--panel", *map(str, panel)])
        for path, step in zip(panel[1:3], (128, 1024), strict=True):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row.update(
                    checkpoint=f"root/16g/checkpoints/step-{222836 + step}",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                )
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    main(args)
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["role"] for r in records] == ["standard", "joint", "qwen"] * 2
    assert [r["scores"] for r in records] == [str(path) for panel in panels for path in panel[1:]]
    assert [r["checkpoint"] for r in records[3:5]] == [
        "root/16g/checkpoints/step-222964",
        "root/16g/checkpoints/step-223860",
    ]
    assert records[1]["stage"] == "ctx65k" and records[1]["size"] == "d2048"
    assert records[1]["log_scaling_n_floor"] == 16384 and records[1]["qk"] == 1.48
    assert records[2]["stage"] == "qwen" and records[2]["tokenizer_revision"] == "a" * 40
    results = {(r.source, r.candidate, r.reference): r for r in compare(panels, 0.125)}
    assert results["book_code", "joint_native", "standard_native"].g4.value == pytest.approx(0.04)

    corpus, first, second, qwen = panels[1]
    swapped = [panels[0], (corpus, second, first, qwen)]
    with pytest.raises(ValueError, match="inconsistent ordered checkpoints"):
        compare(swapped, 0.125)
    with pytest.raises(ValueError, match="inconsistent ordered checkpoints"):
        main(["--identities", "--panel", *map(str, swapped[0]), "--panel", *map(str, swapped[1])])


def test_absolute_gap_changes_after_pooled_gain_crosses_qwen(tmp_path):
    panels = [_qwen_panel(tmp_path, "book", "agent"), _qwen_panel(tmp_path, "code")]
    rows = {(r.source, r.candidate, r.reference): r for r in compare(panels, 0.125)}
    # Standard trails Qwen by .01 BPB on three bytes and .03 on seven bytes.
    # Joint adds .04 BPB, crossing Qwen on both documents.
    assert rows["book", "standard_native", "qwen_native"].g4.value == pytest.approx(-0.024)
    joint = rows["book", "joint_native", "qwen_native"]
    assert joint.g4.value == pytest.approx(0.016)
    assert joint.g4_distance is not None
    change = joint.g4_distance.change_vs_standard_native
    assert (change.value, change.low, change.high) == pytest.approx([-0.008, -0.02, 0.02])
    pooled = rows["book_code", "joint_native", "qwen_native"].g4_distance
    assert pooled is not None
    assert pooled.absolute.value == pytest.approx(0.023)
    assert pooled.change_vs_native_pair.value == pytest.approx(0.006)
    assert rows["code", "qwen_native", None].bpb_32k.value == pytest.approx(7 / 20)
    two = rows["code", "qwen_two", None]
    full = _mixture([4.2, 5], [2, 4]) / 20
    assert two.bpb_full.value == pytest.approx(full)
    assert two.g16.value == pytest.approx(_mixture([4.2, 5], [1, 3]) / 20 - full)
    for method in ("joint_both", "joint_ensemble"):
        delta = rows["code", method, "qwen_two"]
        assert delta.bpb_full.value == pytest.approx(rows["code", method, None].bpb_full.value - full)
        assert delta.g4_distance is not None
        assert delta.g4_distance.change_vs_native_pair.value == pytest.approx(abs(delta.g4.value) - 0.01)
    native = rows["code", "joint_both", "qwen_native"]
    assert native.g4_distance is not None
    assert native.g4_distance.change_vs_joint_native.value == pytest.approx(abs(native.g4.value) - 0.03)


def test_262k_paired_g64_and_qwen_crossing_use_equal_domain_weights(tmp_path):
    panels = [_qwen_panel(tmp_path, source, stage="ctx262k") for source in ("book", "code")]
    rows = {(r.source, r.candidate, r.reference): r for r in compare(panels, 0.125, stage="ctx262k")}
    native = rows["book_code", "standard_native", None]
    assert native.n_docs == 3
    assert native.bpb_64k.value == pytest.approx((16 / 10 + 8 / 20) / 2)
    assert native.bpb_128k.value == pytest.approx((14 / 10 + 7 / 20) / 2)
    assert native.g64.value == pytest.approx((4 / 10 + 2 / 20) / 2)
    delta = rows["book_code", "joint_native", "standard_native"]
    for metric, expected in ((delta.bpb_64k, 0.05), (delta.bpb_128k, -0.02), (delta.g64, 0.06)):
        assert (metric.value, metric.low, metric.high) == pytest.approx([expected] * 3)
    # Native trails by .02 on three book bytes and .05 on seven, then gains .06 on each.
    change = rows["book", "joint_native", "qwen_native"].g64_distance.change_vs_standard_native
    assert (change.value, change.low, change.high) == pytest.approx([-0.022, -0.04, 0.02])
    pooled = rows["book_code", "joint_native", "qwen_native"]
    assert pooled.g64.value == pytest.approx(0.06 - (0.041 + 0.02) / 2)
    assert pooled.g64_distance.change_vs_native_pair.value == pytest.approx(-0.001)
    assert pooled.g4_distance.change_vs_native_pair.value == pytest.approx(0.006)

    # Both models pair each longer history with their own 4K token losses.
    q64 = _mixture([4.2, 5], [3.4, 5]) / 20
    qfull = _mixture([4.2, 5], [2, 4]) / 20
    assert rows["code", "qwen_two", None].g64.value == pytest.approx(q64 - qfull)
    comparison = rows["code", "joint_both", "qwen_two"]
    m64 = _mixture([3.4, 2, 4], [2.8, 1, 5]) / 20
    mfull = _mixture([3.4, 2, 4], [0.6, 3, 2]) / 20
    g64 = (m64 - mfull) - (q64 - qfull)
    assert comparison.g64.value == pytest.approx(g64)
    assert comparison.g64_distance.absolute.value == pytest.approx(abs(g64))
    assert comparison.g64_distance.change_vs_native_pair.value == pytest.approx(abs(g64) - 0.02)


def test_262k_cli_requires_a_complete_matching_stage_and_keeps_65k_output(tmp_path, capsys):
    panel = _panel(tmp_path, "book", stage="ctx262k")
    args = ["--stage", "ctx262k", "--panel", *map(str, panel), "--coefficient", ".25"]
    main([*args, "--identities"])
    assert [r["stage"] for r in map(json.loads, capsys.readouterr().out.splitlines())] == ["ctx262k"] * 2
    main(args)
    rows = {(r["candidate"], r["reference"]): r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert rows["joint_native", "standard_native"]["g64"]["value"] == pytest.approx(0.06)
    main([*args, "--compact"])
    header, *lines = capsys.readouterr().out.splitlines()
    assert "32K | 64K | 128K | full | G4 | G16 | G64" in header
    assert all(line.count("|") == header.count("|") for line in lines)
    with pytest.raises(ValueError, match="ctx65k"):
        compare([panel], 0.25)
    with pytest.raises(ValueError, match="ctx65k"):
        compare([panel], 0.25, stage="ctx262k", joint_newton=64)
    for path in panel[1:]:
        lines = [line for line in path.read_text().splitlines() if json.loads(line)["condition"] != "128k"]
        path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="128k"):
        main(args)
    main(["--panel", *map(str, _panel(tmp_path, "code")), "--coefficient", ".25"])
    for row in map(json.loads, capsys.readouterr().out.splitlines()):
        assert {"bpb_64k", "bpb_128k", "g64", "g64_distance"}.isdisjoint(row)


@pytest.mark.parametrize("error", ["bytes", "missing", "token_losses", "checkpoint"])
def test_qwen_must_score_the_exact_same_utf8_panel(tmp_path, error):
    panel = _qwen_panel(tmp_path, "book")
    path = panel[-1]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if error == "bytes":
        for row in rows:
            row["n_bytes"] = 100
    elif error == "missing":
        rows.pop(next(i for i, row in enumerate(rows) if row["condition"] == "32k"))
    elif error == "token_losses":
        del rows[0]["token_bits"]
    else:
        for row in rows:
            row["checkpoint"] = "Qwen/Qwen3.5-2B-Base@main"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=r"Different evaluation|sets differ|token-losses|pinned tokenizer"):
        compare([panel], 0.25)
