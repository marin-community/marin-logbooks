# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check NVLink domain and stable tray assignment across a distributed replay."""

import pytest
from audit_rack_cohort import audit_rack_placement
from gb200_rack import rack_urls
from iris.actor.resolver import ResolvedEndpoint


def test_refuse_split_fabric_before_replay():
    endpoints = [
        ResolvedEndpoint(f"http://tray-{rank}:9000", str(rank), {"rank": str(rank), "fabric": fabric})
        for rank, fabric in enumerate(("cluster.1", "cluster.2"))
    ]
    with pytest.raises(ValueError, match="multiple NVLink domains"):
        rack_urls(endpoints, 2, "cluster.1")


def test_registration_order_preserves_the_same_physical_trays():
    def tray(rank, port):
        return ResolvedEndpoint(f"http://tray-{rank}:{port}", str(rank), {"rank": str(rank), "fabric": "cluster.1"})

    common = {
        "nvlink_fabric": "cluster.1",
        "endpoint_count": 2,
        "accelerator": "gb200",
        "trays": 2,
        "matched_scheduling": True,
    }
    native = common | {
        "backend": "native",
        "gpus_per_native_replica": 4,
        "endpoints": rack_urls([tray(1, 8000), tray(0, 8000)], 2, "cluster.1"),
    }
    vllm = common | {
        "backend": "vllm",
        "vllm_dp_size": 4,
        "vllm_release": "compiled",
        "endpoints": rack_urls([tray(0, 9010), tray(1, 9020)], 2, "cluster.1"),
    }
    audit_rack_placement(native, vllm, 2, "compiled")
    vllm["endpoints"].reverse()
    with pytest.raises(AssertionError, match="placement changed"):
        audit_rack_placement(native, vllm, 2, "compiled")
