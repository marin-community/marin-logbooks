# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training is blocked on measured, hash-pinned worker capture evidence."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from skyrlrecipe.cuda_graphs import GRUG_SPLITTING_OPS, validate_cuda_graph_capture

from experiments.post_training.structure_closure.arm_recipe import Arm
from experiments.post_training.structure_closure.assets import MODEL_URI
from experiments.post_training.structure_closure.graph_gate import GraphGateConfig, accept_graph_capture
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
