# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training is blocked on measured, hash-pinned worker capture evidence."""

import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import s3fs
import torch
from fsspec.asyn import sync_wrapper
from marin.execution.lazy import StepContext
from skyrlrecipe.cuda_graphs import GRUG_SPLITTING_OPS, validate_cuda_graph_capture

from experiments.post_training.structure_closure.arm_recipe import Arm
from experiments.post_training.structure_closure.assets import MODEL_URI
from experiments.post_training.structure_closure.graph_gate import GraphGateConfig, accept_graph_capture, graph_gate_step
from experiments.post_training.structure_closure.launcher import Stage, build_arm


def receipt():
    return {
        "schema_version": 1,
        "status": "passed",
        "model_uri": MODEL_URI,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 16,
        "expert_parallel_size": 16,
        "expected_workers": 16,
        "workers": [
            {
                "gpu_uuid": f"test-gpu-{rank}",
                "compilation_mode": 3,
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "capture_sizes": [1, 2],
                "capture_triggers": 1,
                "graphs_captured": 2,
            }
            for rank in range(16)
        ],
    }


@pytest.mark.parametrize("defect", ["disabled", "uncaptured", "duplicate", "missing"])
def test_capture_requires_every_actual_worker(defect):
    workers = receipt()["workers"]
    if defect == "disabled":
        workers[-1]["cudagraph_mode"] = "NONE"
    elif defect == "uncaptured":
        workers[-1]["graphs_captured"] = 0
    elif defect == "duplicate":
        workers[-1]["gpu_uuid"] = workers[0]["gpu_uuid"]
    else:
        workers.pop()
    with pytest.raises(ValueError):
        validate_cuda_graph_capture(workers, expected_workers=16)


@pytest.mark.parametrize("stage", [Stage.TRAIN, Stage.QUALIFY])
def test_hash_pinned_graph_evidence_is_a_training_dependency(tmp_path, stage):
    source = tmp_path / "capture.json"
    payload = json.dumps(receipt()).encode()
    source.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    output = tmp_path / "accepted"
    output.mkdir()
    accept_graph_capture(GraphGateConfig(str(output), str(source), digest))
    assert (output / "accepted.json").read_bytes() == payload
    step = build_arm(
        arm=Arm.FTPO,
        version="2026.12.02.9",
        training_data="s3://marin-us-east-08a/test/frozen",
        stage=stage,
        cuda_graph_receipt=str(source),
        cuda_graph_receipt_sha256=digest,
    )
    gate = step.deps[-1]
    assert gate.run is accept_graph_capture
    step.lower()
    corrupted = copy.deepcopy(receipt())
    corrupted["workers"][0]["graphs_captured"] = 0
    source.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="receipt changed"):
        accept_graph_capture(GraphGateConfig(str(output), str(source), digest))


def test_arm_training_cannot_omit_graph_evidence():
    with pytest.raises(ValueError, match="measured CUDA graph capture receipt"):
        build_arm(arm=Arm.FTPO, version="2026.12.02.9", training_data="s3://marin-us-east-08a/test/frozen")


def test_capture_receipt_read_remains_bounded(tmp_path):
    source = tmp_path / "oversized.json"
    source.write_bytes(b"x" * (2**20 + 1))
    with pytest.raises(ValueError, match="exceeds its 1 MiB bound"):
        accept_graph_capture(GraphGateConfig(str(tmp_path), str(source), "unused"))


def test_gate_step_uses_real_s3_factory_and_session(monkeypatch):
    payload = json.dumps(receipt()).encode()
    source = "s3://marin-us-east-08a/test-graph-gate/capture.json"
    output = "s3://marin-us-east-08a/test-graph-gate/accepted"
    objects = {source.removeprefix("s3://"): payload}
    for key in ("CW_KEY_ID", "CW_KEY_SECRET"):
        monkeypatch.setenv(key, "test-only")
    monkeypatch.setenv("CW_S3_ENDPOINT", "http://127.0.0.1:9")
    calls = []

    async def object_request(filesystem, method, *args, **kwargs):
        # Keep the real bucket factory, S3File and AioSession construction. Only
        # object-store requests cross a fake boundary, so no network is used.
        await filesystem.set_session()
        calls.append(method)
        key = kwargs["Bucket"] + "/" + kwargs["Key"]
        if method == "head_object":
            return {"ContentLength": len(objects[key]), "ETag": '"receipt"'}
        if method == "get_object":
            body = SimpleNamespace(read=AsyncMock(return_value=objects[key]), close=lambda: None)
            return {"Body": body, "ETag": '"receipt"'}
        assert method == "put_object"
        objects[key] = bytes(kwargs["Body"])
        return {"ETag": '"receipt"'}

    monkeypatch.setattr(s3fs.S3FileSystem, "_call_s3", object_request)
    monkeypatch.setattr(s3fs.S3FileSystem, "call_s3", sync_wrapper(object_request))
    step = graph_gate_step("2026.12.02.10", source, hashlib.sha256(payload).hexdigest(), output)
    context = StepContext(
        output_path=output,
        prefix=output,
        region="us-east-08a",
        is_fingerprint=False,
        _dep_ref=lambda _dep: "",
        _runtime_args=step.runtime_args,
        _deps=step.deps,
    )
    step.run(step.build_config(context))
    assert objects[output.removeprefix("s3://") + "/accepted.json"] == payload
    assert calls == ["head_object", "get_object", "put_object"]


def test_pinned_vllm_shortconv_guard_keeps_graphs_with_required_split_ops():
    compilation = pytest.importorskip("vllm.config")
    model_config = pytest.importorskip("vllm.model_executor.models.config")
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(sconv=True, grugmoe_artifact_schema_version=3),
        dtype=torch.bfloat16,
        quantization=None,
    )
    kernel = SimpleNamespace(ir_op_priority=SimpleNamespace(rms_norm=[]))
    for ops, expected in [(None, "NONE"), (list(GRUG_SPLITTING_OPS), "FULL_AND_PIECEWISE")]:
        config = compilation.CompilationConfig(mode=3, cudagraph_mode="FULL_AND_PIECEWISE", splitting_ops=ops)
        model_config.GrugMoeForCausalLMConfig.verify_and_update_config(
            SimpleNamespace(model_config=model, kernel_config=kernel, compilation_config=config)
        )
        assert config.cudagraph_mode.name == expected
