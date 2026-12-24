# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import numpy as np
import pytest

from .direct_262 import BUDGETS, DIRECT_END, PILOTS, STAGED_END
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_books import HISTORY_GRID
from .mean_tail import _selection, fit
from .native import QueryTail, inference_attention
from .pool_audit import overlap_digest
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import TemporalMean, parse_args
from .testing_native import small_model
from .testing_policy import ordinary_panel

STEPS = {
    "d768": (11692, 11708, 11740, 11771),
    "d1024": (31096, 31128, 31192, 31318),
    "d1536": (92559, 92687, 92943, 93185),
    "d2048": (225140, 225396, 225908, 226717),
}


def _args(size, *, run=None, steps=None):
    pilot = run or (DIRECT_END if size == "d2048" else PILOTS[size])
    steps = steps or STEPS[size]
    last = _checkpoint(f"grug/{pilot}", steps[-1])
    return [
        *f"--stage ctx262k --size {size} --corpus data --out out --checkpoint".split(),
        last,
        *"--qk 1.48 --log-scale 16384 .20 1 --steps".split(),
        *map(str, steps),
    ]


def test_override_rejects_otherwise_valid_staged_earlier_and_counted_means():
    for argv in (
        _args("d2048", run=STAGED_END),
        _args("d768", steps=(11684, 11692, 11708, 11740)),
        [*_args("d768"), "--history-guard", "0", "--similarity-scale", "16", "--token-losses"],
    ):
        parse_args(argv)
        with pytest.raises(SystemExit):
            parse_args([*argv, "--tail-slope", ".16"])
    # The native control uses the original scale calculation through 262K.
    with pytest.raises(SystemExit):
        parse_args([*_args("d768"), "--tail-slope", ".20"])


def _archive(root, group):
    panels, templates = {}, {}
    for tag in GROUPS[group]:
        directory = root / tag
        directory.mkdir()
        source = PANELS[tag][0]
        unit = "x" if source == "book" else "é"
        caps = {cap: [0.25, 0.75] for cap in HISTORY_GRID}
        path, corpus = ordinary_panel(directory, [(source, "a", unit, caps), (source, "b", unit * 3, caps)])
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        panels[tag] = Panel(corpus, templates[tag][0]["dataset_hash"])

    def save(size, factor):
        for arm, options in (("dir", []), ("tail16", ["--tail-slope", ".16"]), ("tail24", ["--tail-slope", ".24"])):
            args = parse_args([*_args(size), *options])
            sources = tuple(Endpoint(path, path.split("-")[-1], "master_params") for path in args.source_paths)
            meta = TemporalMean(sources).metadata()
            if args.tail_slope is not None:
                cfg = inference_attention(small_model(), qk_mult=args.qk, log_scale=args.log_scale)
                meta.update(QueryTail.from_config(cfg, args.tail_slope).metadata())
            for tag, records in templates.items():
                path = root / f"cg169-{tag}-{size}-262x16{arm}mean-u{BUDGETS[size]}-a.jsonl"
                with path.open("w") as stream:
                    for row in records if arm == "dir" else reversed(records):
                        cap = row["condition"]
                        level = (1 if row["uid"] == "a" else 3) * (1 if row["source"] == "book" else 2)
                        delta = 0.001 * factor * level * {"dir": 0, "tail16": -1, "tail24": 2}[arm]
                        bpb = 1 + delta * {"128k": 0.5, "full": 1}.get(cap, 0)
                        example = dict(
                            row,
                            size=size,
                            stage="ctx262k",
                            qk=args.qk,
                            log_scaling_n_floor=args.log_scale.n_floor,
                            log_scaling_alpha=args.log_scale.alpha,
                            log_scaling_power=args.log_scale.power,
                            bits=bpb * row["n_bytes"],
                            first_bits=0.25,
                            prompt_tokens=(262144 if cap == "full" else int(cap[:-1]) * 1024) - 2,
                            **meta,
                        )
                        del example["token_bits"]
                        stream.write(json.dumps(example) + "\n")

    return panels, save


def test_forecast_opens_only_smaller_widths_then_pairs_errors_across_shuffled_files(tmp_path):
    cross, save = _archive(tmp_path, "cross")
    save("d768", 1)
    save("d1024", 3)
    args = tmp_path, cross, "d1536"
    frozen = fit(*args)
    assert frozen.selected == 0.16 and frozen.observed is None
    assert frozen.donors == ("d768", "d1024")
    save("d1536", 2)
    result = fit(*args, verify=True)
    json.dumps(asdict(result), allow_nan=False)
    assert result.forecast == frozen.forecast
    assert result.observed is not None
    assert result.bootstrap_selection[0.16] == 1
    for source, multiplier in (("book", 1), ("code", 2), ("book_code", 1.5)):
        # Within-domain byte weights are 1:3. Domains get equal weight.
        unit = 0.001 * 2 * 2.5 * multiplier
        assert result.forecast["quadratic"][source][0.16]["full"].value == pytest.approx(-unit)
        assert result.full_quadratic[source]["quadratic"].value == pytest.approx(0.5 * unit)
        assert result.full_quadratic[source]["linear"].value == pytest.approx(1.5 * unit)
        assert result.observed[source][0.16]["G64"].value == pytest.approx(unit)
        assert result.observed[source][0.24]["128k"].value == pytest.approx(unit)
        assert result.max_abs_full_error["nearest"][source].value == pytest.approx(unit)
        assert result.max_abs_full_error["zero"][source].value == pytest.approx(2 * unit)
        # The same per-document residual cancels on every paired draw.
        assert result.max_abs_full_error["quadratic"][source].high < 1e-14


def test_fresh_reuses_cross_choice_and_exclusion_even_when_recipient_reverses_sign(tmp_path):
    cross, training = _archive(tmp_path, "cross")
    fresh, scoring = _archive(tmp_path, "fresh")
    for size in ("d768", "d1024", "d1536"):
        training(size, 1)
    skip = overlap_digest(cross["project262"].sha256, "a")
    frozen = fit(tmp_path, cross, "d2048", exclude_overlap=skip)
    scoring("d2048", -1)
    result = fit(tmp_path, cross, "d2048", verify=True, fresh=fresh, exclude_overlap=skip)
    assert result.selected == frozen.selected == 0.16
    assert result.observed is not None
    assert result.forecast == frozen.forecast
    assert result.documents == {"crossbooks262": 2, "project262": 1, "newbooks262": 2, "fresh262": 2}
    assert result.forecast["quadratic"]["code"][0.16]["full"].value == pytest.approx(-0.006)
    assert result.observed["code"][0.16]["full"].value == pytest.approx(0.005)
    assert result.observed["book_code"][0.24]["full"].high < 0


def test_candidate_must_match_or_improve_both_sources_and_ties_fall_back_to_native():
    delta = np.zeros((2, 3, 3, 3))
    # Even a much bigger pooled win at .16 loses the first vote on code harm.
    delta[0, :, :, 1] = [[0, -10, -2], [0, -2, -1], [0, 0, 1]]
    delta[1, :, :, 1] = [[0, 1, 0], [0, -1, -2], [0, 0, 1]]
    _, choices = _selection(delta)
    np.testing.assert_array_equal(choices, [0.24, 0.20, 0.20])


@pytest.mark.parametrize(
    "cap,field,value,reason",
    [
        ("4k", "bits", 2.000000000001, "Protected losses"),
        ("16k", "first_bits", 0.250001, "Protected losses"),
        ("32k", "bits", 3, "Protected losses"),
        ("64k", "bits", 0.9, "Protected losses"),
        ("64k", "prompt_tokens", 65536, "Invalid visible"),
        ("128k", "tail_slope", 0.24, "query tail"),
        ("full", "prompt_hash", "other", "evaluation inputs"),
        ("full", "temporal_weights", [0, 0, 0, 1], "checkpoint metadata"),
    ],
)
def test_first_width_verification_checks_every_row_before_exclusion(tmp_path, cap, field, value, reason):
    cross, save = _archive(tmp_path, "cross")
    save("d768", 1)
    skip = overlap_digest(cross["project262"].sha256, "a")
    result = fit(tmp_path, cross, "d768", verify=True, exclude_overlap=skip)
    assert not result.forecast and result.selected is None
    path = tmp_path / "cg169-project262-d768-262x16tail16mean-u95-a.jsonl"
    assert result.protected_max_abs_bits[path.name] == {"4k": 0, "16k": 0, "32k": 0, "64k": 0}
    records = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in records if row["uid"] == "a" and row["condition"] == cap)[field] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match=reason):
        fit(tmp_path, cross, "d768", verify=True, exclude_overlap=skip)
