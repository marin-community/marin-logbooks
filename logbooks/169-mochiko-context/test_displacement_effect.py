# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest

from .corpus import Example
from .direct_transfer import Panel
from .displacement import MOVE_PILOTS
from .displacement_effect import Treatment, compare, main
from .interpolate import Endpoint
from .long_agents import write_panel
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K
from .pool_audit import overlap_digest
from .prefix_swap import _hash, _key, _manifest, blocks
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .repeat_pilots import repeat_pilot
from .temporal_mean import TemporalMean
from .train import REPLAY_PILOTS, TILE_PILOTS


def _files(root, size, group, *, exchanged=False, treatment=Treatment.MENTION):
    seed = 262145 if size == "d1024" or (size == "d768" and treatment == Treatment.REPLAY) else 262144
    runs = {"dirs262145" if seed == 262145 else "dir": repeat_pilot(size, seed, "full")}
    pilots = {Treatment.PASSAGE: TILE_PILOTS, Treatment.MENTION: MOVE_PILOTS, Treatment.REPLAY: REPLAY_PILOTS}[treatment]
    runs.update({f"{treatment}{arm}": pilots[size, arm] for arm in ("far", "near")})
    panels, first = {}, {}
    for tag in GROUPS[group]:
        domain = PANELS[tag][0]
        docs = [Example(domain, c, dict.fromkeys(HISTORY_GRID, "z"), "") for c in "abcd"]
        lengths = {_key(ex): 1 for ex in docs}
        groups = list(blocks(docs, lengths))
        first[domain] = groups[0][0].uid
        scale = 1 if domain == "book" else 2
        records = []
        for j, pair in enumerate(groups):
            for i, ex in enumerate(pair):
                # Exactly 4096 bytes beyond the protected suffix in pair zero, 4097 in pair one.
                bridge = ("é" * 2048 + "!" * j) if i == 0 else ""
                ex.prompts["full"] = ex.uid + bridge + "z"
                target = ("x" if domain == "book" else "é") * (1 + 2 * j)
                records.append((replace(ex, target=target), pair[i - 1].uid, i, j))
        original = root / f"m169-{tag}-v1.jsonl.gz"
        digest = write_panel(original, [ex for ex, *_ in records])
        panels[tag] = Panel(original, digest)
        if exchanged:
            for ex, donor, _, _ in records:
                ex.prompts["swapped"] = donor + ex.prompts["full"][1:]
            swapped_hash = write_panel(root / f"m169-{tag}-m64-marin.jsonl.gz", [ex for ex, *_ in records])
            (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(_manifest(groups, "64k", lengths)))

        for label, pilot in runs.items():
            start = DIRECT_65K[size][1]
            saves = tuple(
                Endpoint(_checkpoint(f"grug/{pilot}", start + t), pilot, "master_params") for t in (8, 16, 32, 64)
            )
            files = [
                ("", "", {"checkpoint": saves[-1].path}, digest),
                ("", "mean", TemporalMean(saves).metadata(), digest),
            ]
            if exchanged and label.startswith(treatment):
                files.append(("m64", "mean", TemporalMean(saves).metadata(), swapped_hash))
            for prefix, suffix, identity, sha in files:
                path = root / f"cg169-{prefix}{tag}-{size}-262x16{label}{suffix}-u64-a.jsonl"
                with path.open("w") as stream:
                    for ex, _, i, j in reversed(records) if prefix else records:
                        for condition in (("swapped",) if prefix else HISTORY_GRID):
                            value = 1.0 + i + j
                            if condition == "full" and label.startswith(treatment):
                                value -= 0.0002
                            if label == f"{treatment}far":
                                # Exchange partners have opposite swapped shocks. Block sums cancel them.
                                change = {
                                    "4k": 0.0002,
                                    "64k": 0.0001,
                                    "full": -scale * (0.0012, 0.0004)[j],
                                    "swapped": (-1) ** i * 0.02 - 0.00005,
                                }.get(condition, 0)
                                value += change if suffix else change / 2
                            n = len(ex.target.encode())
                            record = dict(
                                source=domain,
                                uid=ex.uid,
                                condition=condition,
                                size=size,
                                stage="ctx262k",
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                dataset_hash=sha,
                                target_hash=_hash(ex.target),
                                prompt_hash=_hash(ex.prompts[condition]),
                                n_tokens=1,
                                n_bytes=n,
                                prompt_tokens=2 if condition in ("full", "swapped") else 1,
                                greedy_exact=None,
                                distance=None,
                                needles=None,
                                bits=value * n,
                                **identity,
                            )
                            stream.write(json.dumps(record) + "\n")
    return panels, first


@pytest.mark.parametrize("size,group", [("d768", "cross"), ("d1024", "fresh"), ("d1536", "fresh"), ("d2048", "cross")])
def test_single_width_uses_its_own_control_and_checks_all_domains_and_caps(tmp_path, size, group):
    panels, _ = _files(tmp_path, size, group)
    result = compare(tmp_path, panels, size)
    assert result.seed == (262145 if size == "d1024" else 262144)
    # Within each domain byte weights are 1:3. Code has twice the effect and twice the bytes.
    pooled = result.outcomes["book_code"]["mean"]
    delta = pooled.changes["far_minus_near"]
    assert delta["full"].value == pytest.approx(-0.0009)
    assert delta["G64"].value == pytest.approx(0.001)
    assert pooled.changes["near_minus_original"]["full"].value == pytest.approx(-0.0002)
    assert result.both_sources["mean"]["all"].passed and not result.both_sources["raw"]["all"].passed
    assert not result.swapped
    tag = GROUPS[group][0]
    path = tmp_path / f"cg169-{tag}-{size}-262x16movefarmean-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for cap, shift in [("16k", 0.0006), ("64k", -0.001)]:
        changed = [
            dict(row, bits=row["bits"] + shift * row["n_bytes"]) if row["condition"] == cap else row for row in rows
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in changed))
        altered = compare(tmp_path, panels, size)
        assert not altered.both_sources["mean"]["all"].passed
        assert altered.outcomes["book_code"]["mean"].joint["all"].passed


@pytest.mark.parametrize(
    "treatment,size,pilots", [(Treatment.PASSAGE, "d1536", TILE_PILOTS), (Treatment.REPLAY, "d768", REPLAY_PILOTS)]
)
def test_passage_uses_own_checkpoints_for_native_and_exchanged_history(tmp_path, treatment, size, pilots):
    panels, _ = _files(tmp_path, size, "cross", exchanged=True, treatment=treatment)
    result = compare(tmp_path, panels, size, treatment=treatment, swapped=True)
    assert result.outcomes["book_code"]["mean"].changes["far_minus_near"]["full"].value == pytest.approx(-0.0009)
    assert result.swapped["all"].outcomes["book_code"].far_minus_near["benefit"].value == pytest.approx(0.00085)
    path = tmp_path / f"cg169-project262-{size}-262x16{treatment}far-u64-a.jsonl"
    path.write_text(path.read_text().replace(pilots[size, "far"], MOVE_PILOTS[size, "far"]))
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        compare(tmp_path, panels, size, treatment=treatment)


def test_unchanged_control_can_veto_a_positive_near_comparison(tmp_path):
    panels, _ = _files(tmp_path, "d768", "cross")
    path = tmp_path / "cg169-project262-d768-262x16dirmean-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == "full":
            row["bits"] -= 0.001 * row["n_bytes"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    checks = compare(tmp_path, panels, "d768").both_sources["mean"]
    assert checks["far_minus_near"].passed and not checks["far_minus_original"].passed
    assert not checks["all"].passed
    assert checks["all"].pass_fraction < checks["far_minus_near"].pass_fraction


def test_exchange_blocks_cancel_partner_shocks_and_exclusion_removes_a_whole_pair(tmp_path):
    panels, first = _files(tmp_path, "d1024", "cross", exchanged=True)
    result = compare(tmp_path, panels, "d1024", swapped=True)
    whole, strict = result.swapped["all"], result.swapped["pairs4096"]
    assert whole.both_sources is not None and whole.both_sources.passed
    assert 0 < whole.both_sources.pass_fraction < 1
    pooled = whole.outcomes["book_code"]
    assert pooled.far_minus_near["benefit"].value == pytest.approx(0.00085)
    assert pooled.far_minus_near["swapped"].low == pytest.approx(-0.00005)
    assert pooled.far_minus_near["swapped"].high == pytest.approx(-0.00005)
    assert strict.outcomes["book_code"].max_bridge_bytes == 4096
    assert strict.outcomes["book_code"].far_minus_near["benefit"].value == pytest.approx(0.00175)
    skip = overlap_digest(panels["project262"].sha256, first["code"])
    reduced = compare(tmp_path, panels, "d1024", swapped=True, exclude_overlap=skip)
    assert reduced.documents["code"] == 3
    assert reduced.swapped["all"].outcomes["code"].documents == 2
    assert reduced.swapped["pairs4096"].both_sources is None
    assert set(reduced.swapped["pairs4096"].unavailable) == {"code", "book_code"}


def test_extra_distraction_cannot_count_as_a_success_and_bad_prompts_fail_only_in_exchange(
    tmp_path, monkeypatch, capsys
):
    panels, _ = _files(tmp_path, "d768", "fresh", exchanged=True)
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    path = tmp_path / "cg169-m64fresh262-d768-262x16movefarmean-u64-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["bits"] += 0.0002 * row["n_bytes"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    main(
        ["--recipient", "d768", "--panel", "fresh", "--root", str(tmp_path), "--corpus-dir", str(tmp_path), "--swapped"]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["both_sources"]["mean"]["all"]["passed"]
    swapped = report["swapped"]["all"]
    assert swapped["outcomes"]["code"]["far_minus_near"]["benefit"]["value"] > 0.0005
    assert not swapped["both_sources"]["passed"]
    rows[0]["prompt_hash"] = "wrong"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    compare(tmp_path, panels, "d768")
    with pytest.raises(ValueError, match="Prompt or target"):
        compare(tmp_path, panels, "d768", swapped=True)


def test_using_original_d1024_seed_as_control_is_rejected(tmp_path):
    panels, _ = _files(tmp_path, "d1024", "cross")
    path = tmp_path / "cg169-project262-d1024-262x16dirs262145-u64-a.jsonl"
    path.write_text(
        path.read_text().replace(repeat_pilot("d1024", 262145, "full"), repeat_pilot("d1024", 262144, "full"))
    )
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        compare(tmp_path, panels, "d1024")
