# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import numpy as np
import pytest

from .direct_transfer import Panel
from .interpolate import Endpoint
from .mean_width import WIDTHS, Anchor, _runs
from .mrcr_effect import compare
from .mrcr_width import DISTANT, fit
from .temporal_mean import TemporalMean
from .testing_corpus import mrcr_scores


def _archive(root, recipient, anchor, *, per_cell=12):
    cases = [
        (count, start + i, 2 if i % 2 == 0 else 6, 1, 1, 1)
        for count in (2, 4, 8)
        for start in (4096, 65536, 131072)
        for i in range(per_cell)
    ]
    corpus, scores = mrcr_scores(root, cases)
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    panel = Panel(corpus, rows[0]["dataset_hash"])

    def save(size, terminal, override=None):
        index = WIDTHS.index(size) + 1
        entries = _runs(size, anchor, terminal)
        key = "mean" if terminal else next(iter(entries))
        stem, paths = entries[key]
        path = root / f"cg169-repl262-{size}-{stem}-a.jsonl"
        if override:
            paths = _runs(size, override, terminal)[key][1]
        if key == "parent":
            meta = dict(checkpoint=paths[0])
        else:
            sources = tuple(Endpoint(p, f"digest-{i}", "master_params") for i, p in enumerate(paths))
            meta = TemporalMean(sources).metadata()
        with path.open("w") as stream:
            for row in reversed(rows) if terminal else rows:
                cap = row["condition"]
                bpb = 3 if cap == "4k" else 2.5 - 0.125 * index
                if key == "progress" and cap == "full":
                    bpb -= 0.25
                if key == "staged" and cap == "full":
                    bpb -= 0.5
                if terminal:
                    # The recipient has the mean donor shift plus a constant full-loss shock.
                    factor = index / 2 if size == recipient else index
                    unit = (row["n_bytes"] // 2) * (2 if row["distance"] >= 131072 else 1)
                    if cap == "full":
                        bpb -= unit * factor / 64
                        if size == recipient:
                            bpb += 1 / 32
                    if cap == "4k":
                        bpb += factor / 128
                raw = dict(
                    row,
                    size=size,
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                    bits=bpb * row["n_bytes"],
                    n_tokens=row["n_bytes"] // 2,
                    **meta,
                )
                stream.write(json.dumps(raw) + "\n")
        return path

    for size in WIDTHS:
        reference = save(size, False)
        if size == recipient:
            return panel, reference, save
        save(size, True)
    raise AssertionError(recipient)


@pytest.mark.parametrize("recipient", ["d1024", "d1536", "d2048"])
def test_forecast_seals_endpoint_and_matches_mrcr_bootstrap(tmp_path, recipient):
    panel, reference, save = _archive(tmp_path, recipient, Anchor.PARENT)
    frozen = fit(tmp_path, panel, recipient)
    assert frozen.groups["overall"].actual is None
    assert not frozen.groups[DISTANT].errors
    assert set(frozen.checkpoints[recipient]) == {"parent"}
    n = WIDTHS.index(recipient)
    assert tuple(frozen.checkpoints) == WIDTHS[: n + 1]
    assert frozen.groups["overall"].conversations == 108
    assert frozen.groups[DISTANT].conversations == 36
    for group, distance_factor in (("overall", 4 / 3), (DISTANT, 2)):
        report = frozen.groups[group]
        # Target bytes 2:6, two bytes per token. Distant cases see twice the shift.
        unit = 2.5 * distance_factor / 64
        change = unit * (n + 1) / 2
        base = 2.5 - 0.125 * (n + 1)
        delta = report.forecast["primary"].change
        assert delta["full"].value == pytest.approx(-change)
        assert delta["4k"].value == pytest.approx((n + 1) / 256)
        assert delta["G4"].value == pytest.approx(change + (n + 1) / 256)
        assert report.forecast["primary"].levels["ppl_full"].value == pytest.approx(2 ** (2 * (base - change)))
        assert report.forecast["nearest"].change["full"].value == pytest.approx(-unit * n)
        indices = np.arange(1, n + 1)
        relative = -base * np.mean(unit * indices / (2.5 - 0.125 * indices))
        assert report.forecast["relative"].change["full"].value == pytest.approx(relative)
        if n > 1:
            trend = np.polyfit(np.log([768, 1024, 1536][:n]), -unit * indices, 1)
            extrapolated = np.polyval(trend, np.log(int(recipient[1:])))
            assert report.forecast["log_width"].change["full"].value == pytest.approx(extrapolated)
        else:
            assert "log_width" not in report.forecast

    endpoint = save(recipient, True)
    result = fit(tmp_path, panel, recipient, verify=True)
    json.dumps(asdict(result), allow_nan=False)
    ordinary = {r.group: r for r in compare(panel.corpus, reference, [endpoint]) if r.model == str(endpoint)}
    for name, report in result.groups.items():
        assert report.forecast == frozen.groups[name].forecast
        assert report.actual is not None
        expected = ordinary[name]
        for metric, estimate in [
            ("4k", expected.recent_bpb),
            ("full", expected.full_bpb),
            ("G4", expected.gain_bpb),
            ("ppl_full", expected.ppl_full),
        ]:
            assert asdict(report.actual.levels[metric]) == pytest.approx(asdict(estimate))
        error = report.errors["primary"]["full"]
        assert (error.value, error.low, error.high) == pytest.approx([-1 / 32] * 3, abs=1e-14)


@pytest.mark.parametrize("anchor,branch", [(Anchor.PROGRESS, "dir"), (Anchor.STAGED, "ih")])
def test_progress_forecast_ignores_terminal_even_if_malformed_and_never_needs_other_branch(tmp_path, anchor, branch):
    panel, reference, save = _archive(tmp_path, "d2048", anchor)
    assert reference.name == f"cg169-repl262-d2048-262x16{branch}mean-u128-a.jsonl"
    held = tmp_path / f"cg169-repl262-d2048-262x16{branch}mean-u1833-a.jsonl"
    held.write_text("sealed")
    frozen = fit(tmp_path, panel, anchor=anchor)
    assert set(frozen.checkpoints["d2048"]) == {anchor}
    assert all(set(frozen.checkpoints[d]) == {"progress", "mean"} for d in WIDTHS[:-1])
    primary = frozen.groups[DISTANT].forecast["primary"]
    assert primary.change["full"].value == pytest.approx(0.25 - 10 / 64)
    assert primary.levels["full"].value == pytest.approx(2 - 10 / 64 - 0.25 * (anchor == Anchor.STAGED))
    with pytest.raises(json.JSONDecodeError):
        fit(tmp_path, panel, anchor=anchor, verify=True)
    save("d2048", True, Anchor.PROGRESS if anchor == Anchor.STAGED else Anchor.STAGED)
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panel, anchor=anchor, verify=True)
    save("d2048", True)
    checked = fit(tmp_path, panel, anchor=anchor, verify=True)
    assert checked.groups[DISTANT].forecast == frozen.groups[DISTANT].forecast


@pytest.mark.parametrize(
    "corruption,reason",
    [
        ("metadata", "checkpoint metadata"),
        ("attention", "attention"),
        ("tokenization", "token counts"),
        ("oracle", "evaluation inputs"),
    ],
)
def test_rejects_altered_donor_manifest_or_auxiliary_prompts(tmp_path, corruption, reason):
    panel, _, _ = _archive(tmp_path, "d1024", Anchor.PARENT)
    path = tmp_path / "cg169-repl262-d768-262x16dirmean-u95-a.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if corruption == "metadata":
        rows[-1]["temporal_sources"][0]["metadata_digest"] = "other"
    elif corruption == "attention":
        rows[-1]["log_scaling_alpha"] = 0.16
    elif corruption == "tokenization":
        for row in rows:
            if row["uid"] == rows[-1]["uid"]:
                row["n_tokens"] += 1
    else:
        next(row for row in rows if row["condition"] == "oracle")["prompt_hash"] = "other"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=reason):
        fit(tmp_path, panel, "d1024")


def test_rejects_complete_but_wrong_sized_conversation_cells(tmp_path):
    panel, _, _ = _archive(tmp_path, "d1024", Anchor.PARENT, per_cell=11)
    with pytest.raises(ValueError, match="twelve conversations"):
        fit(tmp_path, panel, "d1024")
