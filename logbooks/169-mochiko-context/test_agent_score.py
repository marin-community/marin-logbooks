# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .agent_report import read
from .agent_score import Session, score_calls, score_sessions
from .interpolate import Endpoint, Interpolation, Scope, parse_args


class Parity:
    """A binary model with a 3:1 preference for the parity of visible history."""

    def causal_logits(self, tokens, positions):
        parity = np.take_along_axis(np.cumsum(tokens, axis=1) % 2, positions, axis=1)
        return np.log(np.where(parity[:, :, None] == np.arange(2), 0.75, 0.25))

    def score(self, tokens, positions, targets):
        return np.take_along_axis(self.causal_logits(tokens, positions), targets[:, :, None], axis=2)[:, :, 0]


def test_argument_continues_across_two_overlapping_windows():
    # A first call spans tokens 3,4,5. The second starts after a gap at 10.
    # With a four-token cap the predictors see 101, 10, 100, 11 respectively.
    doc = Session(
        0,
        2,
        np.array([12, 1]),
        np.array([3, 10]),
        np.array([1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]),
        np.array([3, 4, 5, 10]),
        np.array([0, 0, 0, 1]),
    )
    (short,) = score_calls(Parity(), [doc], cap=4, batch_tokens=4, devices=2)
    (long,) = score_calls(Parity(), [doc], cap=16, batch_tokens=16, devices=2)
    np.testing.assert_allclose(short, -np.log2([0.75 * 0.25 * 0.25, 0.75]))
    np.testing.assert_allclose(long, -np.log2([0.75 * 0.75 * 0.75, 0.25]))


def test_zero_token_call_still_contributes_its_bytes():
    # A token crossing the end boundary can be wholly assigned to the unscored shell.
    doc = Session(0, 1, np.array([2, 3]), np.array([1, 2]), np.array([0, 1, 1]), np.array([2]), np.array([1]))
    (bits,) = score_calls(Parity(), [doc], cap=4, batch_tokens=4, devices=1)
    np.testing.assert_allclose(bits, [0, -np.log2(0.75)])
    np.testing.assert_allclose(bits.sum() / doc.sizes.sum(), -np.log2(0.75) / 5)


def test_argument_pairing_checks_both_interpolation_endpoints(tmp_path):
    parent = (
        "s3://bucket/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548"
    )
    child = parent.replace("relabelweight-75a69cd1", "relabelswap-e688949b")
    path = tmp_path / "scores.jsonl"
    args = parse_args(
        (
            f"--stage ctx65k --size d768 --corpus data --out {path} --checkpoint {child} "
            f"--tool-arguments --parent-checkpoint {parent} --fraction .5 --conditions 4k 65k"
        ).split()
    )
    left = Endpoint(parent, "first", "master_params")
    right = Endpoint(child, "second", "master_params")
    trial = Interpolation(left, right, 0.5, Scope.ALL)
    ids = np.zeros(4100, dtype=np.int32)
    ids[0] = 1
    doc = Session(0, 1, np.array([3]), np.array([4099]), ids, np.array([4099]), np.array([0]))
    score_sessions(args, [doc], Parity(), None, 1, trial.metadata())
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    np.testing.assert_allclose([row["call_bits"][0] for row in rows], -np.log2([0.75, 0.25]))
    other = Endpoint(parent, "different", "master_params")
    rows[1].update(Interpolation(other, right, 0.5, Scope.ALL).metadata())
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="one checkpoint"):
        read(path, ("4k", "65k"))
