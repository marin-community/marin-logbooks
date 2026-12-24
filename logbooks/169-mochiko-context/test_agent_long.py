# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import numpy as np
import pytest

from .agent_long import (
    MIN_HISTORY,
    QWEN,
    TiledHead,
    cohort,
    long_sessions,
    mean_paths,
    parent_path,
    parse_args,
    score_long,
)
from .agent_score import PANEL_DIGEST, Session, score_calls, write_rows
from .direct_262 import DIRECT_END, PILOTS, STAGED_END
from .interpolate import Endpoint
from .matched_exposure import CONTINUATION, DEFAULT
from .mean_transfer import _mean_id
from .temporal_mean import TemporalMean
from .testing_native import TinyScorer

NATIVE = "--stage ctx262k --size d2048 --qk 1.48 --log-scale 16384 .20 1 --corpus panel --out out --checkpoint".split()
QWEN_ARGS = "--stage qwen --size 2B --corpus panel --out out".split()


class FirstToken:
    """A binary distribution assigning probability 3/4 to the first token in the window."""

    def causal_logits(self, tokens, positions):
        logp = np.log(np.where(tokens[:, :1] == np.arange(2), 0.75, 0.25))
        return np.broadcast_to(logp[:, None, :], (*positions.shape, 2))

    def score(self, tokens, positions, targets):
        return np.take_along_axis(self.causal_logits(tokens, positions), targets[:, :, None], axis=-1)[:, :, 0]


def _session(index):
    ids = np.zeros(65540, dtype=np.int32)
    ids[[0, 1, 65535, 65536, 65538]] = 1
    return Session(
        index=index,
        repo=7,
        sizes=np.array([1, 8, 2, 3]),
        histories=np.array([1, 65535, 65536, 65537]),
        ids=ids,
        targets=np.array([1, 65535, 65536, 65538]),
        calls=np.array([0, 1, 1, 3]),
    )


def test_both_caps_preserve_original_swe_call_denominators_and_sparse_session_indices(tmp_path):
    # One call crosses the half-stride seam. The first eligible call has
    # bytes but no scored token, as can happen with a boundary-straddling token.
    short = replace(_session(0), histories=np.array([1, 65000, 65001, 65002]))
    inputs = [short, _session(1), replace(short, index=2), _session(3)]
    selected = long_sessions(inputs)
    assert cohort(selected) == (2, 1, 4, 10)
    args = parse_args([*QWEN_ARGS, "--conditions", "65k", "262k"])
    scorer = FirstToken()
    full_dev = score_calls(scorer, inputs, MIN_HISTORY, args.batch_tokens, devices=2)
    rows = score_long(args, selected, scorer, None, 2, dict(checkpoint=QWEN, adapter_sha256=None))
    path = tmp_path / "sessions.jsonl"
    write_rows(str(path), rows)
    by_id = {(row["uid"], row["condition"]): row for row in map(json.loads, path.read_text().splitlines())}
    assert set(by_id) == {("1", "65k"), ("3", "65k"), ("1", "262k"), ("3", "262k")}
    low, high = -np.log2([0.75, 0.25])
    for uid in ("1", "3"):
        recent, long = by_id[uid, "65k"], by_id[uid, "262k"]
        for row in recent, long:
            assert row["dataset_hash"] == PANEL_DIGEST and row["checkpoint"] == QWEN
            assert row["min_common_history"] == row["causal_probe_cap"] == 65536
            assert row["max_logit_change"] == 0
            assert row["call_bytes"] == [1, 8, 2, 3]
            assert row["common_history"] == [1, 65535, 65536, 65537]
            assert row["tokens"] == 65540 and row["argument_tokens"] == 4
        assert (recent["stride"], long["stride"]) == (32768, 131072)
        np.testing.assert_array_equal(recent["call_bits"], full_dev[int(uid)])
        np.testing.assert_allclose(recent["call_bits"], [low, low + high, 0, high])
        np.testing.assert_allclose(long["call_bits"], [low, 2 * low, 0, low])


def test_inclusive_paired_cutoff_and_single_window_requirement():
    row = replace(_session(0), histories=np.array([1, 65535, 65536, 65536]))
    assert cohort(long_sessions([row])) == (1, 1, 2, 5)
    with pytest.raises(ValueError, match="long session"):
        long_sessions([replace(row, ids=np.pad(row.ids, (0, 262145 - len(row.ids))))])
    with pytest.raises(ValueError, match="argument positions"):
        long_sessions([replace(row, calls=np.array([0, 1, 1, 4]))])


def test_tiled_projection_matches_single_native_forward_with_padding_and_repeated_positions():
    scorer = TinyScorer()
    rng = np.random.default_rng(488)
    tokens = rng.integers(0, 64, size=(scorer.mesh.size, 16), dtype=np.int32)
    positions = np.tile(np.array([0, 2, 5, 6, 7, 9, 13, 0], np.int32), (len(tokens), 1))
    targets = np.take_along_axis(tokens, positions + 1, axis=1)
    targets[:, -1] = 0
    expected = scorer.score(tokens, positions, targets)
    actual = TiledHead(scorer, chunk=3).score(tokens, positions, targets)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "branch,target,steps,runs",
    [
        ("direct", 128, (224900, 224916, 224948, 225012), [PILOTS["d2048"]] * 4),
        ("direct", 256, (224916, 224948, 225012, 225140), [PILOTS["d2048"]] * 3 + [DIRECT_END]),
        ("direct", 512, (224948, 225012, 225140, 225396), [PILOTS["d2048"]] * 2 + [DIRECT_END] * 2),
        ("direct", 1024, (225012, 225140, 225396, 225908), [PILOTS["d2048"]] + [DIRECT_END] * 3),
        ("direct", 1833, (225140, 225396, 225908, 226717), [DIRECT_END] * 4),
        ("staged", 128, (224900, 224916, 224948, 225012), [DEFAULT] * 2 + [CONTINUATION] * 2),
        ("staged", 1833, (225140, 225396, 225908, 226717), [STAGED_END] * 4),
    ],
)
def test_score_identity_uses_physical_source_of_each_save(tmp_path, branch, target, steps, runs):
    paths = mean_paths(branch, target)
    args = parse_args([*NATIVE, paths[-1], "--steps", *map(str, steps)])
    assert [p.split("/")[-4] for p in args.source_paths] == runs
    mean = TemporalMean(tuple(Endpoint(p, f"meta{i}", "master_params") for i, p in enumerate(args.source_paths)))
    file = tmp_path / "mean.jsonl"
    file.write_text(json.dumps(mean.metadata()) + "\n")
    assert _mean_id(file, list(paths)) == mean.metadata()["checkpoint"]


def test_only_registered_raw_or_exact_mean_checkpoints_are_accepted():
    direct = parse_args([*NATIVE, parent_path("direct")])
    staged = parse_args([*NATIVE, parent_path("staged")])
    assert direct.checkpoint != staged.checkpoint
    last = mean_paths("direct", 256)[-1]
    for argv in (
        [*NATIVE, last],
        [*NATIVE, last, "--steps", "224900", "224916", "225012", "225140"],
        [*NATIVE, parent_path(), "--log-scale", "65536", ".1", "2"],
        [*QWEN_ARGS, "--conditions", "65k"],
        [*QWEN_ARGS, "--size", "0.8B"],
    ):
        with pytest.raises(SystemExit):
            parse_args(argv)
