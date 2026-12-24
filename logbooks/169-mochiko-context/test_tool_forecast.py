# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import asdict

import pytest

from .agent_long import MIN_HISTORY, mean_paths
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .temporal_mean import TemporalMean
from .testing_agent_extension import score_file
from .testing_policy import ordinary_panel
from .tool_forecast import fit


def _tool(root, branch, step=None, *, shock=False):
    raw = score_file(root, branch, step)
    label = "dir" if branch == "direct" else "ih"
    stem = f"262x16{label}mean-u{step}" if step else f"65{label}"
    path = root / f"cg169-agent262-d2048-{stem}-a.jsonl"
    age = 1 + math.log2(step / 128) if step else 0.0
    with path.open("w") as stream:
        for row in map(json.loads, raw.read_text().splitlines()):
            short = row["condition"] == "65k"
            level = 0.60 + 0.0001 * age if short else 0.57 - 0.0003 * age
            level += row["repo"] * (0.002 if short else 0.003)
            if branch == "staged":
                level += 0.022 if short else 0.02
            if shock:
                level += 0.0004 if short else -0.00021
            row["call_bits"] = [
                n * (level if h >= MIN_HISTORY else 100)
                for n, h in zip(row["call_bytes"], row["common_history"], strict=True)
            ]
            stream.write(json.dumps(row) + "\n")
    return path


def _code(root, origin, target, *, digest="digest"):
    caps = {k: [1] for k in HISTORY_GRID}
    raw, corpus = ordinary_panel(root, [("code", "a", "x", caps), ("code", "b", "xyz", caps)])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    for step in (origin, target):
        meta = TemporalMean(tuple(Endpoint(p, digest, "master_params") for p in mean_paths("direct", step))).metadata()
        path = root / f"cg169-project262-d2048-262x16dirmean-u{step}-a.jsonl"
        with path.open("w") as stream:
            for row in rows:
                factor = row["n_bytes"] if step == target else 0
                loss = 0.39 - factor * 0.0003 if row["condition"] == "full" else 0.4 + factor * 0.0002
                entry = dict(
                    row,
                    size="d2048",
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1,
                    bits=loss * row["n_bytes"],
                    **meta,
                )
                del entry["token_bits"]
                stream.write(json.dumps(entry) + "\n")
    return Panel(corpus, rows[0]["dataset_hash"])


@pytest.mark.parametrize("origin,target", [(512, 1024), (512, 1833), (1024, 1833)])
def test_direct_log_and_fixed_project_transfer_use_only_declared_horizons(tmp_path, origin, target):
    _tool(tmp_path, "direct")
    for step in (origin // 4, origin // 2, origin):
        _tool(tmp_path, "direct", step)
    project = _code(tmp_path, origin, target)
    args = tmp_path, "direct", origin, target
    frozen = fit(*args, project=project)
    assert frozen.actual is None and not frozen.errors
    assert frozen.cohort["bytes"] == 849557
    held = frozen.forecast["hold"].levels
    line = frozen.forecast["log"]
    assert held.bpb_65k.low < held.bpb_65k.high
    assert line.minus_origin.g64.value == pytest.approx(0.0004 * math.log2(target / origin))
    assert line.short_guard.passed and line.joint.passed
    # A 1:3 byte ratio and 1:3 effect sizes yield a pooled factor of 2.5.
    # Code deltas stay fixed even when the tool repositories are resampled.
    code = frozen.forecast["code"].minus_origin
    assert (code.g64.low, code.g64.high) == pytest.approx([0.00125] * 2, abs=1e-14)
    scaled = frozen.forecast["code_scaled"].minus_origin
    assert scaled.bpb_65k.value == pytest.approx(held.bpb_65k.value / 0.4 * 0.0005)
    assert scaled.bpb_full.value == pytest.approx(-held.bpb_65k.value / 0.4 * 0.00075)
    assert scaled.g64.high == pytest.approx(held.bpb_65k.high / 0.4 * 0.00125)
    _tool(tmp_path, "direct", target, shock=True)
    checked = fit(*args, project=project, verify=True)
    json.dumps(asdict(checked), allow_nan=False)
    assert checked.forecast == frozen.forecast
    assert checked.actual is not None and not checked.actual.short_guard.passed and not checked.actual.joint.passed
    error = checked.errors["log"]
    assert error.signed.g64.value == pytest.approx(-0.00061)
    assert error.absolute_gain.value == pytest.approx(0.00061)
    # The shared repository effects cancel in every paired draw.
    assert (error.max_error.low, error.max_error.high) == pytest.approx([0.00061] * 2, abs=1e-14)


def test_direct_and_staged_data_pair_across_recipes_without_reading_staged_target(tmp_path):
    _tool(tmp_path, "staged")
    for step in (128, 1833):
        _tool(tmp_path, "direct", step)
    _tool(tmp_path, "staged", 128)
    args = tmp_path, "staged", 128, 1833
    frozen = fit(*args)
    assert frozen.code is None and frozen.actual is None
    target = _tool(tmp_path, "staged", 1833)
    checked = fit(*args, verify=True)
    assert frozen.forecast == checked.forecast
    assert checked.forecast["transfer"].joint.passed
    assert checked.errors["transfer"].max_error.high == pytest.approx(0, abs=1e-14)
    assert checked.errors["copy"].signed.bpb_65k.value == pytest.approx(-0.022)
    assert checked.errors["copy"].absolute_gain.value == pytest.approx(0.002)
    score_file(tmp_path, "staged", 1833, fault="moved").replace(target)
    with pytest.raises(ValueError, match="Changed arguments"):
        fit(*args, verify=True)


def test_code_requires_same_weight_mean_as_tool_forecast_origin(tmp_path):
    for step in (None, 128, 256, 512):
        _tool(tmp_path, "direct", step)
    project = _code(tmp_path, 512, 1024, digest="other")
    with pytest.raises(ValueError, match="Code and tool means"):
        fit(tmp_path, "direct", 512, 1024, project=project)
