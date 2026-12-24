# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from .adjacent import HISTORY_GRID, adjacent_examples
from .adjacent_effect import fit, main
from .corpus import Example
from .direct_262 import DIRECT_END
from .direct_transfer import Panel
from .handoff_mean import HandoffMean, Scope
from .interpolate import Endpoint
from .long_agents import write_panel
from .measure import Trial, _record
from .mrcr_replication import QWEN, QWEN_REVISION
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .train import DIRECT_65K


def _archive(root, group="cross"):
    name, start = DIRECT_65K["d2048"]
    parent = Endpoint(_checkpoint(name, start), "parent", "params")
    templates, panels = {}, {}
    for tag in GROUPS[group]:
        source = PANELS[tag][0]
        unit = "é" if source == "code" else "x"
        docs = []
        for uid, n in (("b", 3), ("a", 1)):
            prompts = {cap: "!" * i + unit * (4 * n) for i, cap in enumerate(HISTORY_GRID)}
            docs.append(Example(source, uid, prompts, unit * n))
        path = root / f"m169-{tag}-v1.jsonl.gz"
        templates[tag] = docs
        panels[tag] = Panel(path, write_panel(path, docs))

    def save(*, adjacent=True, changed=False, short=False, zero_gap=False):
        mean = TemporalMean(
            tuple(
                Endpoint(_checkpoint(f"grug/{DIRECT_END}", start + t), f"hash{t}-{changed}", "params")
                for t in (256, 512, 1024, 1833)
            )
        )
        native = dict(
            size="d2048", stage="ctx262k", qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1
        )
        arms = [
            ("d2048-65dir-a", dict(native, checkpoint=parent.path), 0),
            ("d2048-262x16dirmean-u1833-a", dict(native, **mean.metadata()), 1),
            (
                "d2048-262x16haboost-u1833-a",
                dict(native, **HandoffMean(parent, mean, Scope.BOOST_GLOBAL).metadata()),
                1.5,
            ),
            ("q2b-tok", dict(size="2B", stage="qwen", checkpoint=f"{QWEN}@{QWEN_REVISION}"), 2),
        ]
        for tag, docs in templates.items():
            digest = panels[tag].sha256
            if adjacent:
                digest, docs = adjacent_examples(docs)
            for stem, metadata, factor in arms:
                path = root / f"cg169-{'adj' if adjacent else ''}{tag}-{stem}.jsonl"
                with path.open("w") as out:
                    for ex in reversed(docs) if factor == 1 else docs:
                        scale = 2 if adjacent and ex.source == "code" else 1
                        gain = (0.004 if ex.uid == "a" else 0.002) * (2 if ex.source == "code" else 1)
                        if zero_gap and factor == 2 and ex.uid == "a":
                            gain = 0.0
                        for cap in ("4k", "16k", "64k", "full") if adjacent else HISTORY_GRID:
                            loss = scale * (0.8 - factor * gain if cap == "full" else 0.82)
                            if short and cap == "16k" and factor == 1.5 and ex.source == "code":
                                loss += 0.0008
                            n = 2 if factor == 2 else 1
                            trial = Trial(ex, cap, [1], [2] * n)
                            logps = np.full(n, -math.log(2) * loss * len(ex.target.encode()) / n)
                            row = _record(trial, logps, None, factor == 2)
                            out.write(json.dumps(dict(row, dataset_hash=digest, **metadata)) + "\n")

    save(adjacent=False)
    return panels, save


def test_paired_adjacent_effects_keep_forecast_and_measure_qwen_gap(tmp_path):
    panels, save = _archive(tmp_path)
    prior = fit(tmp_path, panels)
    assert prior.verification is None
    assert prior.original.target_bytes == {"book": 4, "code": 8, "book_code": 12}
    change = "ordinary_minus_parent"
    assert prior.forecast[change]["copy"]["book_code"]["G64"].value == pytest.approx(0.00375)
    save()
    result = fit(tmp_path, panels, verify=True)
    assert result.original == prior.original and result.forecast == prior.forecast
    checked = result.verification
    assert checked is not None
    assert checked.adjacent.target_bytes == {"book": 8, "code": 16, "book_code": 24}
    assert checked.adjacent.both_sources[change].passed
    code = checked.adjacent.outcomes[change]["code"]
    assert code.initial_gap.value == pytest.approx(0.02)
    assert code.remaining_gap.value == pytest.approx(0.01)
    assert code.fraction_closed.low == pytest.approx(0.5)
    assert checked.adjacent.outcomes["boost_minus_parent"]["book_code"].fraction_closed.value == pytest.approx(0.75)
    assert checked.adjacent.outcomes["boost_minus_ordinary"]["book_code"].difference["full"].value == pytest.approx(
        -0.003125
    )
    effects = checked.comparisons[change]
    assert effects.new_minus_old["book"]["G64"].high < 1e-14
    assert effects.new_minus_old["book_code"]["G64"].value == pytest.approx(0.0025)
    assert effects.errors["code"]["copy"].signed["G64"].value == pytest.approx(-0.005)
    assert effects.errors["book_code"]["scaled"].max_error.high < 1e-14
    assert checked.comparisons["qwen_minus_boost"].new_minus_old["code"]["G64"].value == pytest.approx(0.0025)
    json.dumps(asdict(result), allow_nan=False)


def test_exclusion_resolves_against_original_digest_before_matching_and_guards_both_sources(tmp_path):
    panels, save = _archive(tmp_path)
    save(short=True, zero_gap=True)
    skip = overlap_digest(panels["project262"].sha256, "a")
    checked = fit(tmp_path, panels, exclude_overlap=skip, verify=True).verification
    assert checked is not None
    key = "boost_minus_parent"
    observed = checked.adjacent.outcomes[key]
    assert observed["code"].documents == 1
    assert observed["code"].difference["G64"].value == pytest.approx(0.012)
    assert observed["book_code"].joint.passed and not checked.adjacent.both_sources[key].passed
    assert observed["book"].initial_gap.value > 0 and observed["book"].fraction_closed is None
    assert observed["book"].positive_gap_fraction == pytest.approx(0.75, abs=0.025)
    assert observed["code"].fraction_closed.value == pytest.approx(0.75)


def test_verify_only_rejects_new_manifest_even_when_all_new_arms_agree(tmp_path):
    panels, save = _archive(tmp_path)
    save(changed=True)
    assert fit(tmp_path, panels).verification is None
    with pytest.raises(ValueError, match="Checkpoint manifests differ"):
        fit(tmp_path, panels, verify=True)


def test_adjacent_digest_and_evaluation_bytes_checked_independently_of_scores(tmp_path):
    panels, save = _archive(tmp_path)
    save()
    for path in tmp_path.glob("cg169-adjproject262-*.jsonl"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["condition"] == "64k":
                row["prompt_hash"] = "wrong"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Prompt, target"):
        fit(tmp_path, panels, verify=True)
    save()
    path = tmp_path / "cg169-adjproject262-d2048-65dir-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(dict(row, dataset_hash=panels["project262"].sha256)) + "\n" for row in rows))
    with pytest.raises(ValueError, match="corpus"):
        fit(tmp_path, panels, verify=True)


def test_fresh_cli_and_wrong_qwen_revision(tmp_path, capsys, monkeypatch):
    panels, save = _archive(tmp_path, "fresh")
    save()
    for tag, panel in panels.items():
        monkeypatch.setitem(PANELS, tag, (PANELS[tag][0], panel.sha256))
    main(["--root", str(tmp_path), "--corpus-dir", str(tmp_path), "--panel", "fresh", "--verify"])
    report = json.loads(capsys.readouterr().out)
    assert report["verification"]["adjacent"]["both_sources"]["boost_minus_parent"]["passed"]
    path = tmp_path / "cg169-adjfresh262-q2b-tok.jsonl"
    path.write_text(path.read_text().replace(QWEN_REVISION, "a" * 40))
    with pytest.raises(ValueError, match="pinned revision"):
        fit(tmp_path, panels, verify=True)
