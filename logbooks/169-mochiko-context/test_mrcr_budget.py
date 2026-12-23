# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest

from .corpus import Example
from .horizon import _handoff
from .long_agents import write_panel
from .mrcr_budget import fit
from .prefix_swap import _hash

UPDATES = [8, 32, 128]


@pytest.fixture
def panel(tmp_path):
    cases = [
        Example("mrcr", f"2-0-{i}", {"4k": "ask", "full": f"older {i} ask"}, target, 8192, 2)
        for i, target in enumerate(("A", "ééa"))
    ]
    corpus = tmp_path / "panel.gz"
    digest = write_panel(corpus, cases)

    def scores(size, mix, step, *, phase="16k", variant="", extra_tokens=0):
        run = f"cg169-{size}-{phase}-x{mix}-256{variant}-1234abcd"
        absolute = _handoff(size, f"ctx{phase}") + step
        path = tmp_path / f"cg169-p16-{size}-16x{mix}-u{step}-a.jsonl"
        with path.open("w") as f:
            for i, ex in enumerate(cases):
                n = len(ex.target.encode())
                shift = (0.001 if mix == 1 else -0.001) if step == 256 else 0.0
                gain = 0.4 * (i + 1) - 0.4 / math.sqrt(step) + shift
                for condition, prompt in ex.prompts.items():
                    row = dict(
                        uid=ex.uid,
                        source=ex.source,
                        condition=condition,
                        checkpoint=f"root/{run}/version/checkpoints/step-{absolute}",
                        size=size,
                        stage=f"ctx{phase}",
                        bits=n * (2 - i - (gain if condition == "full" else 0)),
                        n_bytes=n,
                        n_tokens=i + 1 + extra_tokens,
                        distance=ex.distance,
                        needles=ex.needles,
                        target_hash=_hash(ex.target),
                        prompt_hash=_hash(prompt),
                        dataset_hash=digest,
                        greedy_exact=None,
                    )
                    f.write(json.dumps(row) + "\n")
        return path

    return corpus, scores


def test_pooled_ppl_and_paired_forecast_errors_for_four_trials(panel):
    corpus, scores = panel
    for size in ("d1536", "d2048"):
        for mix in (1, 16):
            for step in UPDATES:
                scores(size, mix, step)
    blind = fit(corpus, UPDATES, 256, root=corpus.parent)
    for size in ("d1536", "d2048"):
        for mix in (1, 16):
            scores(size, mix, 256)
    report = fit(corpus, UPDATES, 256, root=corpus.parent, verify=True)
    assert [t.forecast for t in blind.trials] == [t.forecast for t in report.trials]
    assert (report.target_bytes, report.target_tokens) == (6, 3)
    trial = report.trials[0]
    measured = trial.observed[256]
    predicted = (0.4 + 5 * 0.8) / 6 - 0.4 / 16
    assert measured["ppl_4k"].value == pytest.approx(2 ** (7 / 3))
    assert measured["ppl_full"].value == pytest.approx(2 ** ((7 - 6 * (predicted + 0.001)) / 3))
    assert trial.forecast["power-0.5"]["gain_bpb"].value == pytest.approx(predicted)
    error = trial.error["power-0.5"]
    assert error["ln_ppl_ratio"].value == pytest.approx(-0.002 * math.log(2))
    assert error["ln_ppl_ratio"].low < error["ln_ppl_ratio"].high
    assert [error["gain_bpb"].low, error["gain_bpb"].high] == pytest.approx([-0.001] * 2)
    # Opposite signed errors at 1x and 16x must contribute equally to MAE.
    rows = {r.method: r for r in report.comparisons if r.metric == "gain_bpb"}
    assert rows["power-0.5"].mae.value == pytest.approx(0.001)
    gap = 0.4 * (1 / math.sqrt(128) - 1 / 16)
    assert rows["last"].mae.value == pytest.approx(gap)
    assert rows["power-0.5"].minus_last.high == pytest.approx(0.001 - gap)
    assert rows["log"].mae.value > gap


def test_custom_growing_trajectory_rejects_token_count_drift_across_checkpoints(panel):
    corpus, scores = panel
    paths = [scores("d768", 16, t, phase="65k", variant="-growing") for t in UPDATES]
    result = fit(corpus, UPDATES, 256, series=[paths])
    assert result.trials[0].forecast["last"] == result.trials[0].observed[128]
    changed = scores("d768", 16, 256, phase="65k", variant="-growing", extra_tokens=1)
    with pytest.raises(ValueError, match="token count"):
        fit(corpus, UPDATES, 256, series=[[*paths, changed]], verify=True)
