# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .checkpoint import assert_scheduled, inspect_save


def test_explicit_callback_instead_of_legacy_interval():
    cfg = dict(
        ckpt_interval=0,
        hf_save_interval=-1,
        max_steps=24,
        callbacks=[dict(type="checkpoint", save_steps=12), dict(type="evaluation")],
    )
    for step in (12, 24):
        assert_scheduled(cfg, step)
    with pytest.raises(AssertionError):
        assert_scheduled(cfg, 4)
    with pytest.raises(AssertionError):
        assert_scheduled(dict(cfg, callbacks=[]), 12)


def test_manifest_requires_training_state_and_expected_step():
    meta = dict(
        step=12,
        is_temporary=False,
        state_sha256="a" * 64,
        learner=dict(
            format="mochi-learner-v1",
            processes=64,
            mesh=dict(context=16, expert=4),
            provenance={k: "9" * 64 for k in ("algorithm", "data", "sampling", "buffer")},
        ),
    )
    manifest = dict(
        format_version=1,
        array_driver="zarr3",
        kvstore_driver="ocdbt",
        arrays=[
            dict(path="step", shape=[], chunk_shape=[]),
            dict(path="params/layer", shape=[64], chunk_shape=[16]),
            dict(path="opt_state/m", shape=[64], chunk_shape=[16]),
        ],
    )

    def inspect(step):
        return inspect_save(json.dumps(meta).encode(), json.dumps(manifest).encode(), step)

    assert inspect(12)["arrays"] == {"params": 1, "opt_state": 1, "step": 1}
    with pytest.raises(AssertionError):
        inspect(24)
    meta["learner"]["mesh"]["context"] = 1
    with pytest.raises(AssertionError):
        inspect(12)
    meta["learner"]["mesh"]["context"] = 16
    manifest["arrays"].pop()
    with pytest.raises(AssertionError):
        inspect(12)
