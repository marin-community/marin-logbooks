# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from .corpus import Example
from .cue_training import CUE_PILOTS
from .direct_transfer import Panel
from .evidence_effect import Objective, compare, main
from .history_view import HISTORY_PILOTS
from .interpolate import Endpoint
from .long_agents import write_panel
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K
from .measure import Trial, _record
from .pool_audit import overlap_digest
from .prefix_swap import _key, _manifest, blocks
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .repeat_pilots import repeat_pilot
from .temporal_mean import EVIDENCE_PILOTS, TEACHER_PILOTS, TemporalMean
from .train import DELTA_PILOTS


def _files(root, size="d1024", group="cross", *, swapped=False, objective=Objective.WEIGHTING):
    seed = 262145 if size == "d1024" else 262144
    pilots = {"dirs262145" if size == "d1024" else "dir": repeat_pilot(size, seed, "full")}
    if objective == Objective.TEACHER:
        pilots.update({f"tch{arm}": TEACHER_PILOTS[size, arm] for arm in ("aligned", "randomized")})
    elif objective == Objective.HISTORY:
        pilots.update({f"view{arm}": HISTORY_PILOTS[size, arm] for arm in ("far", "near")})
    elif objective == Objective.CUE:
        pilots.update({f"cue{arm}": CUE_PILOTS[size, arm] for arm in ("aligned", "shifted")})
    elif objective == Objective.DELTA:
        pilots.update({f"delta{arm}": DELTA_PILOTS[size, arm] for arm in ("differential", "late")})
    else:
        pilots.update({f"ev{arm}": EVIDENCE_PILOTS[size, arm] for arm in ("current", "delayed")})
    panels = {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        scale = 1 if source == "book" else 2
        examples = [Example(source, c, dict.fromkeys(HISTORY_GRID, "z"), "") for c in "abcd"]
        lengths = {_key(ex): 1 for ex in examples}
        groups = list(blocks(examples, lengths))
        docs = []
        for j, pair in enumerate(groups):
            for i, ex in enumerate(pair):
                ex.prompts["full"] = ex.uid + ("!" * (4096 + j) if i else "") + "z"
                target = ("x" if source == "book" else "é") * (1 + 2 * j)
                docs.append((Example(source, ex.uid, ex.prompts, target), i, j))
        corpus = root / f"m169-{tag}-v1.jsonl.gz"
        digest = write_panel(corpus, [ex for ex, _, _ in docs])
        panels[tag] = Panel(corpus, digest)
        if swapped:
            for ex, i, j in docs:
                ex.prompts["swapped"] = groups[j][1 - i].uid + ex.prompts["full"][1:]
            exchange = root / f"m169-{tag}-m64-marin.jsonl.gz"
            swap_digest = write_panel(exchange, [ex for ex, _, _ in docs])
            (root / f"m169-{tag}-pairs64.json").write_text(json.dumps(_manifest(groups, "64k", lengths)))
        for label, run in pilots.items():
            saves = tuple(
                Endpoint(_checkpoint(f"grug/{run}", DIRECT_65K[size][1] + t), run, "master_params")
                for t in (8, 16, 32, 64)
            )
            mean = TemporalMean(saves).metadata()
            versions = [("", "", digest, {"checkpoint": saves[-1].path}), ("", "mean", digest, mean)]
            if swapped and not label.startswith("dir"):
                versions.append(("m64", "mean", swap_digest, mean))
            for prefix, suffix, sha, identity in versions:
                path = root / f"cg169-{prefix}{tag}-{size}-262x16{label}{suffix}-u64-a.jsonl"
                with path.open("w") as output:
                    for ex, i, j in docs:
                        for cap in (("swapped",) if prefix else HISTORY_GRID):
                            value = 1.0 - 0.0001 * (cap == "full" and not label.startswith("dir"))
                            if label in ("evcurrent", "tchaligned", "viewfar", "cuealigned", "deltadifferential"):
                                # Large opposite shocks cancel only when retaining the donor pairs.
                                value += {
                                    "64k": 0.0001,
                                    "full": -scale * (0.0012, 0.0004)[j] * (1 if suffix else 0.5),
                                    "swapped": 0.1 * (-1) ** i - 0.00005,
                                }.get(cap, 0.0)
                            trial = Trial(ex, cap, [0, 1] if cap in ("full", "swapped") else [1], [2])
                            logp = -math.log(2) * value * len(ex.target.encode())
                            row = _record(trial, np.array([logp]), None, False)
                            row.update(
                                size=size,
                                stage="ctx262k",
                                dataset_hash=sha,
                                qk=1.48,
                                log_scaling_n_floor=16384,
                                log_scaling_alpha=0.2,
                                log_scaling_power=1.0,
                                **identity,
                            )
                            output.write(json.dumps(row) + "\n")
    return panels


def _shift(path, cap, shift):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["condition"] == cap:
            row["bits"] += shift * row["n_bytes"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.mark.parametrize("size,group", [("d1024", "cross"), ("d1536", "fresh"), ("d2048", "cross")])
def test_registered_mean_and_raw_use_both_controls_and_byte_weighted_domains(tmp_path, size, group):
    panels = _files(tmp_path, size, group)
    result = compare(tmp_path, panels, size)
    assert result.seed == (262145 if size == "d1024" else 262144)
    assert result.both_sources["mean"]["all"].passed and not result.both_sources["raw"]["all"].passed
    assert result.primary_passed is None
    mean = result.outcomes["book_code"]["mean"]
    assert mean.changes["current_minus_delayed"]["full"].value == pytest.approx(-0.0009)
    assert mean.changes["current_minus_delayed"]["G64"].value == pytest.approx(0.001)
    assert mean.changes["delayed_minus_native"]["full"].value == pytest.approx(-0.0001)
    tag = next(t for t in panels if PANELS[t][0] == "code")
    label = "dirs262145" if size == "d1024" else "dir"
    _shift(tmp_path / f"cg169-{tag}-{size}-262x16{label}mean-u64-a.jsonl", "full", -0.0012)
    checks = compare(tmp_path, panels, size).both_sources["mean"]
    assert checks["current_minus_delayed"].passed and not checks["current_minus_native"].passed
    assert not checks["all"].passed


def test_m64_mean_verification_preserves_pairs_and_removes_the_whole_overlap_block(tmp_path):
    panels = _files(tmp_path, swapped=True)
    result = compare(tmp_path, panels, "d1024", swapped=True)
    assert result.primary_passed
    comparison = result.swapped["all"].outcomes["book_code"]
    assert comparison.treatment_minus_placebo["benefit"].value == pytest.approx(0.00085)
    assert comparison.treatment_minus_placebo["swapped"].low == pytest.approx(-0.00005)
    assert comparison.treatment_minus_placebo["swapped"].high == pytest.approx(-0.00005)
    strict = result.swapped["pairs4096"].outcomes["book_code"]
    assert strict.max_bridge_bytes == 4096
    assert strict.treatment_minus_placebo["benefit"].value == pytest.approx(0.00175)
    docs = [Example("code", c, {}, "") for c in "abcd"]
    skip = overlap_digest(panels["project262"].sha256, next(blocks(docs))[0].uid)
    reduced = compare(tmp_path, panels, "d1024", swapped=True, exclude_overlap=skip)
    assert reduced.documents["code"] == 3 and reduced.swapped["all"].outcomes["code"].documents == 2
    assert reduced.swapped["pairs4096"].both_sources is None
    assert set(reduced.swapped["pairs4096"].unavailable) == {"code", "book_code"}


def test_bad_seed_and_short_regression_are_detected(tmp_path):
    panels = _files(tmp_path)
    _shift(tmp_path / "cg169-project262-d1024-262x16evcurrentmean-u64-a.jsonl", "16k", 0.0007)
    result = compare(tmp_path, panels, "d1024")
    assert result.outcomes["book_code"]["mean"].joint["all"].passed
    assert not result.both_sources["mean"]["all"].passed
    path = tmp_path / "cg169-project262-d1024-262x16dirs262145-u64-a.jsonl"
    path.write_text(
        path.read_text().replace(repeat_pilot("d1024", 262145, "full"), repeat_pilot("d1024", 262144, "full"))
    )
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        compare(tmp_path, panels, "d1024")


def test_cli_rejects_excess_distraction_despite_larger_benefit(tmp_path, monkeypatch, capsys):
    panels = _files(tmp_path, "d1536", "fresh", swapped=True)
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    path = tmp_path / "cg169-m64fresh262-d1536-262x16evcurrentmean-u64-a.jsonl"
    _shift(path, "swapped", 0.0002)
    main(
        ["--recipient", "d1536", "--panel", "fresh", "--root", str(tmp_path), "--corpus-dir", str(tmp_path), "--swapped"]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["both_sources"]["mean"]["all"]["passed"]
    delta = result["swapped"]["all"]["outcomes"]["code"]["treatment_minus_placebo"]
    assert delta["benefit"]["value"] > 0.0005 and delta["swapped"]["value"] > 0
    assert result["primary_passed"] is False
    rows = path.read_text().splitlines()
    path.write_text(json.dumps(dict(json.loads(rows[0]), prompt_hash="bad")) + "\n" + "\n".join(rows[1:]))
    with pytest.raises(ValueError, match="Prompt or target"):
        compare(tmp_path, panels, "d1536", swapped=True)


def test_teacher_comparison_rejects_improvement_explained_by_worse_swapped_loss(tmp_path):
    panels = _files(tmp_path, swapped=True, objective=Objective.TEACHER)
    result = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.TEACHER)
    assert result.primary_passed
    changes = result.outcomes["book_code"]["mean"].changes
    assert changes["aligned_minus_randomized"]["G64"].value == pytest.approx(0.001)
    assert changes["randomized_minus_native"]["full"].value == pytest.approx(-0.0001)
    _shift(tmp_path / "cg169-m64project262-d1024-262x16tchalignedmean-u64-a.jsonl", "swapped", 0.0004)
    revised = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.TEACHER)
    assert revised.both_sources["mean"]["all"].passed
    assert revised.swapped["all"].outcomes["code"].treatment_minus_placebo["benefit"].value > 0.0005
    assert not revised.primary_passed


def test_history_comparison_requires_improvement_over_ordinary_and_equal_count_controls(tmp_path):
    panels = _files(tmp_path, swapped=True, objective=Objective.HISTORY)
    result = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.HISTORY)
    assert result.primary_passed
    changes = result.outcomes["book_code"]["mean"].changes
    assert changes["far_minus_near"]["G64"].value == pytest.approx(0.001)
    assert changes["far_minus_native"]["full"].value == pytest.approx(-0.001)
    _shift(tmp_path / "cg169-project262-d1024-262x16dirs262145mean-u64-a.jsonl", "full", -0.002)
    revised = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.HISTORY)
    assert revised.both_sources["mean"]["far_minus_near"].passed
    assert not revised.both_sources["mean"]["far_minus_native"].passed
    assert not revised.primary_passed


def test_cue_equal_source_exchange_gate_uses_both_benefit_and_swapped_loss(tmp_path):
    panels = _files(tmp_path, swapped=True, objective=Objective.CUE)
    path = tmp_path / "cg169-m64project262-d1024-262x16cuealignedmean-u64-a.jsonl"
    _shift(path, "swapped", 0.00008)
    result = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.CUE)
    assert result.primary_passed and not result.swapped["all"].both_sources.passed
    change = result.swapped["all"].outcomes["book_code"].treatment_minus_placebo
    assert change["benefit"].value == pytest.approx(0.00089)
    assert change["distractor_cost"].value == pytest.approx(-0.00011)
    assert change["swapped"].high == pytest.approx(-0.00001)
    assert result.outcomes["book_code"]["mean"].changes["aligned_minus_shifted"]["G64"].value == pytest.approx(0.001)
    assert not result.both_sources["raw"]["all"].passed
    for shift, reason in ((0.00012, "swapped"), (-0.001, "benefit")):
        _shift(path, "swapped", shift)
        revised = compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.CUE)
        delta = revised.swapped["all"].outcomes["book_code"].treatment_minus_placebo
        assert (delta["swapped"].value > 0) == (reason == "swapped")
        assert (delta["benefit"].value < 0.0005) == (reason == "benefit")
        assert revised.both_sources["mean"]["all"].passed and not revised.primary_passed


@pytest.mark.parametrize("size,group", [("d1024", "cross"), ("d1536", "fresh"), ("d2048", "cross")])
@pytest.mark.parametrize(
    "objective,treatment,placebo",
    [(Objective.CUE, "aligned", "shifted"), (Objective.DELTA, "differential", "late")],
)
def test_source_level_short_limits_and_registered_seed(tmp_path, size, group, objective, treatment, placebo):
    panels = _files(tmp_path, size, group, swapped=True, objective=objective)
    result = compare(tmp_path, panels, size, swapped=True, objective=objective)
    assert result.seed == (262145 if size == "d1024" else 262144)
    assert result.primary_passed
    if group == "cross":
        skip = overlap_digest(panels["project262"].sha256, "a")
        reduced = compare(tmp_path, panels, size, swapped=True, objective=objective, exclude_overlap=skip)
        assert reduced.documents["code"] == 3
        assert reduced.swapped["all"].outcomes["code"].documents == 2
    tag = next(t for t in panels if PANELS[t][0] == "code")
    _shift(tmp_path / f"cg169-{tag}-{size}-262x16{objective}{placebo}mean-u64-a.jsonl", "4k", -0.0008)
    revised = compare(tmp_path, panels, size, swapped=True, objective=objective)
    assert revised.outcomes["book_code"]["mean"].joint["all"].passed
    assert revised.both_sources["mean"][f"{treatment}_minus_native"].passed
    assert not revised.both_sources["mean"][f"{treatment}_minus_{placebo}"].passed
    assert not revised.primary_passed


def test_delta_cli_uses_equal_source_exchange_and_reports_strict_pairs(tmp_path, monkeypatch, capsys):
    panels = _files(tmp_path, swapped=True, objective=Objective.DELTA)
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    path = tmp_path / "cg169-m64project262-d1024-262x16deltadifferentialmean-u64-a.jsonl"
    _shift(path, "swapped", 0.00008)
    args = "--objective delta --recipient d1024 --panel cross --swapped".split()
    main([*args, "--root", str(tmp_path), "--corpus-dir", str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert result["primary_passed"] and not result["swapped"]["all"]["both_sources"]["passed"]
    assert result["swapped"]["pairs4096"]["outcomes"]["book_code"]["pairs"] == 2
    changes = result["outcomes"]["book_code"]["mean"]["changes"]
    assert changes["differential_minus_late"]["G64"]["value"] == pytest.approx(0.001)
    _shift(path, "swapped", 0.00012)
    assert not compare(tmp_path, panels, "d1024", swapped=True, objective=Objective.DELTA).primary_passed
