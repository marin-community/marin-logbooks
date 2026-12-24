# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from .corpus import Example
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .induction_effect import compare, main
from .induction_read import InductionRead
from .long_agents import write_panel
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K
from .pool_audit import overlap_digest
from .prefix_swap import _hash, _key, _manifest, blocks
from .repeat_262 import GROUPS, PANELS, _checkpoint

PRIMARY = "induction1_minus_induction2"
NATIVE = "induction1_minus_dir"


def _files(root, size="d768", group="cross"):
    checkpoint = _checkpoint(f"grug/{PILOTS[size]}", DIRECT_65K[size][1] + 64)
    panels = {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        scale = 1 if source == "book" else 2
        docs = [Example(source, uid, dict.fromkeys(HISTORY_GRID, "z"), "") for uid in "abcdefg"]
        lengths = {_key(ex): 1 for ex in docs}
        groups = list(blocks(docs, lengths))
        original, exchanged, index = [], [], {}
        # The first block is a short-bridge trio. Pairs have 4096 and 4097 retained bytes.
        for j, block in enumerate(groups):
            for i, ex in enumerate(block):
                bridge = ("", "é" * 2048, "é" * 2048 + "!")[j] if not i else ""
                ex.prompts["full"] = ex.uid + bridge + "z"
                ex = replace(ex, target=("x" if scale == 1 else "é") * (j + 1))
                original.append(ex)
                prompts = dict(ex.prompts, swapped=block[i - 1].uid + bridge + "z")
                exchanged.append(replace(ex, prompts=prompts))
                index[ex.uid] = i, j
        corpus = root / f"m169-{tag}-v1.jsonl.gz"
        panels[tag] = Panel(corpus, write_panel(corpus, original))
        swapped = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", exchanged)
        (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(_manifest(groups, "64k", lengths)))
        for lag in (0, 1, 2):
            arm = f"induction{lag}" if lag else "dir"
            recipe = InductionRead(lag).metadata() if lag else {"adapter_sha256": None}
            for prefix, digest in (("", panels[tag].sha256), ("m64", swapped)):
                path = root / f"cg169-{prefix}{tag}-{size}-262x16{arm}-u64-a.jsonl"
                caps = HISTORY_GRID if not lag else ("4k", "16k", "64k", "full")
                with path.open("w") as out:
                    for ex in reversed(exchanged) if lag == 1 else exchanged:
                        i, j = index[ex.uid]
                        for cap in (("swapped",) if prefix else caps):
                            value = 1.0 + i + j
                            if cap == "full":
                                value -= scale * (0, (0.0007, 0.0014, 0.0002)[j], 0.0001)[lag]
                            if cap == "swapped" and lag == 1:
                                # Opposing shocks cancel only if the entire block stays together.
                                value += (0.02, -0.02, 0.0)[i] - scale * 0.00005
                            n = len(ex.target.encode())
                            row = dict(
                                source=source,
                                uid=ex.uid,
                                condition=cap,
                                size=size,
                                checkpoint=checkpoint,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                dataset_hash=digest,
                                prompt_hash=_hash(ex.prompts[cap]),
                                target_hash=_hash(ex.target),
                                prompt_tokens=2 if cap in ("full", "swapped") else 1,
                                n_tokens=1,
                                n_bytes=n,
                                distance=None,
                                needles=None,
                                greedy_exact=None,
                                bits=n * value,
                                **recipe,
                            )
                            out.write(json.dumps(row) + "\n")
    return panels, groups[1][0].uid


def _shift(path, cap, delta):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == cap:
            row["bits"] += delta * row["n_bytes"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_both_controls_share_paired_draws_and_each_domain_can_veto(tmp_path):
    panels, _ = _files(tmp_path)
    result = compare(tmp_path, panels, "d768")
    # Within-source byte weights are 3:4:6. Code has twice the effect and twice the bytes.
    gain = (3 * 0.0007 + 4 * 0.0014 + 6 * 0.0002) / 13
    pooled = result.outcomes["book_code"].changes
    assert pooled[NATIVE]["full"].value == pytest.approx(-1.5 * gain)
    assert pooled[PRIMARY]["G64"].value == pytest.approx(1.5 * (gain - 0.0001))
    assert pooled["induction2_minus_dir"]["full"].value == pytest.approx(-0.00015)
    for cap in ("4k", "16k", "64k"):
        assert pooled[PRIMARY][cap].low == pooled[PRIMARY][cap].high == 0
    assert result.both_sources["all"].passed and not result.swapped
    assert 0 < result.both_sources["all"].pass_fraction < 1

    path = tmp_path / "cg169-crossbooks262-d768-262x16dir-u64-a.jsonl"
    _shift(path, "full", -0.0003)
    changed = compare(tmp_path, panels, "d768")
    assert changed.outcomes["book_code"].joint["all"].passed
    assert changed.both_sources[PRIMARY].passed and not changed.both_sources[NATIVE].passed
    assert not changed.both_sources["all"].passed
    assert changed.both_sources["all"].pass_fraction < changed.both_sources[PRIMARY].pass_fraction


@pytest.mark.parametrize(("cap", "delta"), [("16k", 0.0006), ("64k", -0.001)])
def test_short_cost_and_gain_are_independent_guards(tmp_path, cap, delta):
    panels, _ = _files(tmp_path, "d1536")
    _shift(tmp_path / "cg169-crossbooks262-d1536-262x16induction1-u64-a.jsonl", cap, delta)
    result = compare(tmp_path, panels, "d1536")
    assert result.outcomes["book_code"].joint["all"].passed
    assert not result.both_sources["all"].passed


def test_both_exchanges_resample_blocks_and_filter_pairs_by_bytes(tmp_path):
    panels, uid = _files(tmp_path)
    report = compare(tmp_path, panels, "d768", swapped=True)
    whole, strict = report.swapped["all"], report.swapped["pairs4096"]
    assert whole.both_sources["all"].passed and strict.both_sources["all"].passed
    assert whole.coverage["book"].trios == 1 and whole.coverage["book"].documents == 7
    assert strict.coverage["book_code"].documents == 4 and strict.coverage["code"].max_bridge_bytes == 4096
    assert strict.outcomes["book_code"].changes[PRIMARY]["benefit"].value == pytest.approx(1.5 * 0.00125)
    for key in (PRIMARY, NATIVE):
        swapped = whole.outcomes["book_code"].changes[key]["swapped"]
        assert swapped.low == pytest.approx(-0.000075)
        assert swapped.high == pytest.approx(-0.000075)

    skip = overlap_digest(panels["project262"].sha256, uid)
    reduced = compare(tmp_path, panels, "d768", swapped=True, exclude_overlap=skip)
    assert reduced.documents["code"] == 6
    assert reduced.swapped["all"].coverage["code"].documents == 5
    assert reduced.swapped["pairs4096"].both_sources is None
    assert set(reduced.swapped["pairs4096"].outcomes) == {"book"}


def test_swapped_cost_can_veto_even_with_a_benefit_gain(tmp_path, monkeypatch, capsys):
    panels, _ = _files(tmp_path, "d2048", "fresh")
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    _shift(tmp_path / "cg169-m64fresh262-d2048-262x16induction2-u64-a.jsonl", "swapped", -0.0003)
    main(
        ["--panel", "fresh", "--recipient", "d2048", "--swapped", "--root", str(tmp_path), "--corpus-dir", str(tmp_path)]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["both_sources"]["all"]["passed"]
    for variant in result["swapped"].values():
        assert variant["outcomes"]["code"]["changes"][PRIMARY]["benefit"]["value"] > 0.0005
        checks = variant["both_sources"]
        assert checks[NATIVE]["passed"] and not checks[PRIMARY]["passed"] and not checks["all"]["passed"]


def test_validate_late_rows_and_exchange_only_on_request(tmp_path):
    panels, _ = _files(tmp_path)
    for prefix in ("", "m64"):
        path = tmp_path / f"cg169-{prefix}project262-d768-262x16induction2-u64-a.jsonl"
        rows = path.read_text().splitlines()
        last = json.loads(rows.pop())
        for key, value in (
            ("checkpoint", "other"),
            ("induction_lag", 1),
            ("induction_weight", 0.25),
            ("adapter_sha256", InductionRead(1).metadata()["adapter_sha256"]),
            ("dataset_hash", "stale"),
            ("prompt_hash", "stale"),
            ("target_hash", "stale"),
            ("prompt_tokens", 100),
        ):
            path.write_text("\n".join([*rows, json.dumps({**last, key: value})]))
            with pytest.raises(ValueError):
                compare(tmp_path, panels, "d768", swapped=bool(prefix))
        if prefix:
            assert compare(tmp_path, panels, "d768").both_sources["all"].passed
        path.write_text("\n".join([*rows, json.dumps(last)]))
