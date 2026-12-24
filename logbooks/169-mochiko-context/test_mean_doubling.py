# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_doubling import fit
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import DIRECT_65K

SAVES = (8, 16, 32, 64, 128, 256, 512, 1024, 1833)


def _archive(root, panel, origin):
    panels, templates = {}, {}
    for tag in GROUPS[panel]:
        folder = root / tag
        folder.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {c: [1] for c in HISTORY_GRID}
        path, corpus = ordinary_panel(folder, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        records = [json.loads(line) for line in path.read_text().splitlines()]
        panels[tag] = Panel(corpus, records[0]["dataset_hash"])
        templates[tag] = records

    def save(update, *, shock=0.0, wrong_manifest=False, last_run=DIRECT_END):
        end = SAVES.index(update) + 1
        sources = []
        for t in SAVES[end - 4 : end]:
            run = PILOTS["d2048"] if t <= 128 else last_run
            path = _checkpoint(f"grug/{run}", DIRECT_65K["d2048"][1] + t)
            digest = "replacement" if wrong_manifest and t == 128 else str(t)
            sources.append(Endpoint(path, digest, "master_params"))
        metadata = TemporalMean(tuple(sources)).metadata()
        for tag, rows in templates.items():
            path = root / f"cg169-{tag}-d2048-262x16dirmean-u{update}-a.jsonl"
            with path.open("w") as stream:
                for row in reversed(rows) if update > origin else rows:
                    scale = (1 if row["uid"] == "a" else 3) * (1 if row["source"] == "book" else 2)
                    slope = {"4k": 1, "16k": 2, "64k": 3, "full": -2}.get(row["condition"], 7)
                    delta = 0.0001 * scale * slope * math.log2(update / 64)
                    if row["condition"] == "full":
                        delta += shock
                    record = dict(
                        row,
                        size="d2048",
                        stage="ctx262k",
                        qk=1.48,
                        log_scaling_n_floor=16384,
                        log_scaling_alpha=0.2,
                        log_scaling_power=1,
                        bits=(0.6 + delta) * row["n_bytes"],
                        conditional={"delta_bits": {"unused": 1}},
                        **metadata,
                    )
                    del record["token_bits"]
                    stream.write(json.dumps(record) + "\n")

    for t in (origin // 4, origin // 2, origin):
        save(t)
    return panels, save


@pytest.mark.parametrize(
    ("panel", "origin", "target"), [("cross", 256, 512), ("fresh", 512, 1024), ("cross", 1024, 1833)]
)
def test_log_prediction_is_sealed_and_paired_through_non_doubling_endpoint(tmp_path, panel, origin, target):
    panels, save = _archive(tmp_path, panel, origin)
    frozen = fit(tmp_path, panels, origin)
    assert not frozen.verification
    save(target, shock=0.0004)
    checked = fit(tmp_path, panels, origin, verify=True)
    assert checked.forecast == frozen.forecast
    json.dumps(asdict(checked), allow_nan=False)
    # Within a source the documents have byte weights 1:3. Book and code
    # contribute equally even with twice as many code bytes.
    for source, scale in (("book", 1), ("code", 2), ("book_code", 1.5)):
        forecast = frozen.forecast[source]
        unit = 0.0001 * 2.5 * scale
        assert forecast["log"]["G64"].value == pytest.approx(unit * 5 * math.log2(target / 64))
        assert forecast["hold"]["G64"].value == pytest.approx(unit * 5 * math.log2(origin / 64))
        assert forecast["hold"]["G64"].value < forecast["inverse_root"]["G64"].value < forecast["log"]["G64"].value
        error = checked.verification[source].methods["log"]
        assert error.error["full"].value == pytest.approx(-0.0004)
        assert error.error["G64"].value == pytest.approx(0.0004)
        # Document-specific slopes must cancel on every paired draw.
        assert error.max_error.high == pytest.approx(0.0004, abs=1e-14)
        assert error.max_error.low == pytest.approx(0.0004, abs=1e-14)


def test_forecast_rejects_inconsistent_shared_saves_and_other_valid_trajectory(tmp_path):
    panels, save = _archive(tmp_path, "fresh", 1024)
    save(1833, last_run=STAGED_END)
    assert fit(tmp_path, panels, 1024).target == 1833
    with pytest.raises(ValueError, match="four-save window"):
        fit(tmp_path, panels, 1024, verify=True)
    save(1024, wrong_manifest=True)
    with pytest.raises(ValueError, match="checkpoint metadata"):
        fit(tmp_path, panels, 1024)


def test_overlap_is_removed_only_after_validating_every_history(tmp_path):
    panels, save = _archive(tmp_path, "cross", 256)
    skip = overlap_digest(panels["project262"].sha256, "a")
    result = fit(tmp_path, panels, 256, exclude_overlap=skip)
    assert result.documents == {"book": 2, "code": 1}
    assert result.forecast["code"]["log"]["G64"].value == pytest.approx(0.0001 * 3 * 2 * 5 * 3)
    save(512)
    path = tmp_path / "cg169-project262-d2048-262x16dirmean-u512-a.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    for row in rows:
        if row["uid"] == "a":
            row["log_scaling_alpha"] = 0.17
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="attention"):
        fit(tmp_path, panels, 256, verify=True, exclude_overlap=skip)
