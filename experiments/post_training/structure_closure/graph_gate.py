# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Require a hash-pinned, measured graph-capture receipt before training allocation."""

import hashlib
import json
from dataclasses import dataclass

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from skyrlrecipe.cuda_graphs import validate_cuda_graph_capture

from experiments.post_training.structure_closure.assets import MODEL_URI

MAX_RECEIPT_BYTES = 2**20


@dataclass(frozen=True)
class GraphGateConfig:
    output_path: str
    receipt_uri: str
    receipt_sha256: str


def accept_graph_capture(config: GraphGateConfig) -> None:
    """Validate the actual worker counters and pinned Mochi serving geometry."""
    filesystem, key = filesystem_for(config.receipt_uri)
    with filesystem.open(key, "rb") as source:
        payload = source.read(MAX_RECEIPT_BYTES + 1)
    if len(payload) > MAX_RECEIPT_BYTES or hashlib.sha256(payload).hexdigest() != config.receipt_sha256:
        raise ValueError("Graph capture receipt changed or exceeds its 1 MiB bound")
    receipt = json.loads(payload)
    if receipt["schema_version"] != 1 or receipt["status"] != "passed" or receipt["model_uri"] != MODEL_URI:
        raise ValueError("Graph capture receipt is not a passing qualification of the pinned initializer")
    if (
        receipt["dtype"] != "bfloat16"
        or receipt["tensor_parallel_size"] != 1
        or receipt["pipeline_parallel_size"] != 1
        or receipt["data_parallel_size"] != 16
        or receipt["expert_parallel_size"] != 16
        or receipt["expected_workers"] not in (16, 96)
    ):
        raise ValueError("Graph capture receipt does not qualify the registered BF16 TP1/DP16/EP16 engines")
    validate_cuda_graph_capture(receipt["workers"], expected_workers=receipt["expected_workers"])
    filesystem, key = filesystem_for(str(StoragePath(config.output_path) / "accepted.json"))
    with filesystem.open(key, "wb") as destination:
        destination.write(payload)


def graph_gate_step(version: str, receipt_uri: str, receipt_sha256: str, output_prefix: str) -> ArtifactStep[Artifact]:
    return ArtifactStep(
        name=user_owned_name("documents/mochi-structure-closure/cuda-graph-gate"),
        version=version,
        artifact_type=Artifact,
        run=accept_graph_capture,
        build_config=lambda ctx: GraphGateConfig(ctx.output_path, receipt_uri, receipt_sha256),
        output_path_prefix=output_prefix,
    )
