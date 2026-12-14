# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .checkpoint import assert_scheduled, inspect_save, provenance_checks, verify_store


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


def test_manifest_uses_write_grid_and_accepts_scalars():
    store = SimpleNamespace(
        shape=(16, 12),
        dtype=SimpleNamespace(name="float32"),
        chunk_layout=SimpleNamespace(
            read_chunk=SimpleNamespace(shape=(4, 2)), write_chunk=SimpleNamespace(shape=(4, 6))
        ),
    )
    entry = dict(path="params/example", shape=[16, 12], dtype="float32", chunk_shape=[4, 6])
    verify_store(entry, store)
    for mismatch in (dict(chunk_shape=[4, 2]), dict(dtype="float64"), dict(shape=[12, 16])):
        with pytest.raises(AssertionError):
            verify_store(dict(entry, **mismatch), store)
    store.shape = ()
    store.chunk_layout.write_chunk.shape = None
    verify_store(dict(entry, shape=[], chunk_shape=[]), store)


def test_provenance_detects_changed_buffer():
    skyrl = dict(
        data=dict(train_data=["train"]),
        trainer=dict(algorithm={"lr": 1e-5}, rollout_buffer={"dispatch_batches": 8}),
        generator=dict(sampling_params={"temperature": 0.7}),
    )
    provenance = dict(
        data=digest(["train"]),
        algorithm=digest({"lr": 1e-5}),
        buffer=digest({"dispatch_batches": 8}),
        sampling=digest({"temperature": 0.7}),
    )
    assert all(provenance_checks(dict(skyrl=skyrl), provenance).values())
    skyrl["trainer"]["rollout_buffer"]["dispatch_batches"] += 1
    check = provenance_checks(dict(skyrl=skyrl), provenance)
    assert [k for k, v in check.items() if not v] == ["buffer"]
