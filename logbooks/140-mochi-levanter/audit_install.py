# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the 24 verified step-400407 installs before comparing timings."""

import argparse
import hashlib
import itertools
import json
import math
import statistics as st
from pathlib import Path

ORIGINAL_RECEIPT = "22b7cd2e043f0d871aa435dbc5280e306ecb9db5d0b4baa5a8b23ddd068be079"
EXPORT_ID = "a9ad15fed82f10a8cdde422e706dceb2cd2504deb8360f0abbd845c8c834fee8"
ARMS = ("stock", "triton", "torch")
FIELDS = ("install_seconds", "verify_seconds", "expert_block_sync/receiver_replay_seconds", "pause_seconds")


def audit(payload):
    """Check version ordering, full byte schedule, rank identities, timings and all post-install probes."""
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    assert payload["export_id"] == EXPORT_ID
    assert payload["context"] == 262144
    assert len(payload["ranks"]) == len(payload["receiver_nccl"]) == 16
    assert len({str(x["device"]) for x in payload["ranks"] + payload["receiver_nccl"]}) == 32
    assert {x["participant"] for x in payload["ranks"]} == set(range(16))
    assert payload["receiver_bytes"] == {str(i): 92_507_013_120 for i in range(16, 32)}
    assert set(payload["root_bytes"]) == {str(i) for i in range(16)}
    assert all(n > 0 for n in payload["root_bytes"].values())
    assert sum(payload["root_bytes"].values()) == 1_070_954_250_240
    for k in ("startup_seconds", "export_comparison_seconds"):
        assert 0 < payload[k] < math.inf
    installs = payload["installs"]
    assert len(installs) == 24
    first = [r["canary"]["first_token"] for r in installs[:2]]
    assert first[0] != first[1]
    for v, x in enumerate(installs):
        assert x["version"] == v and x["comparison"] in ARMS
        assert all(0 < x[k] < float("inf") for k in FIELDS)
        assert x["pause_seconds"] >= x["install_seconds"] + x["verify_seconds"]
        assert x["verify_seconds"] >= x["expert_block_sync/receiver_replay_seconds"]
        assert x["expert_block_sync/trainer_replica_seconds"] == 0
        canary = x["canary"]
        assert canary["policy_step"] == v + 1 and canary["first_token"] == first[v % 2]
        assert len(canary["outputs"]) == 16
        for y in canary["outputs"]:
            assert y["greedy"][0] == first[v % 2]
            assert len(y["tokens"]) == len(y["greedy"]) == len(y["logprobs"]) == 4
            assert all(math.isfinite(t) for t in y["logprobs"])
    assert [x["comparison"] for x in installs[:6]] == list(ARMS) + list(reversed(ARMS))
    blocks = [installs[i : i + 3] for i in range(6, 24, 3)]
    assert {tuple(x["comparison"] for x in block) for block in blocks} == set(itertools.permutations(ARMS))
    return [{x["comparison"]: x for x in block} for block in blocks]


def compare(payload):
    """Print timings and count paired wins within each three-version block."""
    blocks = audit(payload)
    print("wire", payload["receiver_bytes"], "roots", len(payload["root_bytes"]), sum(payload["root_bytes"].values()))
    print("startup, export", payload["startup_seconds"], payload["export_comparison_seconds"])
    print(
        "cold and excluded",
        [
            (x["comparison"], round(x["verify_seconds"], 4), round(x["pause_seconds"], 4))
            for x in payload["installs"][:6]
        ],
    )
    for k in FIELDS:
        print(k)
        timings = {a: [b[a][k] for b in blocks] for a in ARMS}
        for a, array in timings.items():
            print(a, "median", round(st.median(array), 6), "warm", [round(x, 4) for x in array])
        for a, b in itertools.combinations(ARMS, 2):
            before, after = timings[a], timings[b]
            savings = [x - y for x, y in zip(before, after, strict=True)]
            print(
                a,
                "to",
                b,
                "wins",
                sum(x > 0 for x in savings),
                "paired savings median",
                round(st.median(savings), 6),
                "ratio of medians %",
                round((1 - st.median(after) / st.median(before)) * 100, 3),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--sha256", default=ORIGINAL_RECEIPT, help="Expected hash for a separately verified repeat")
    args = parser.parse_args()
    data = args.receipt.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != args.sha256:
        raise ValueError("Unexpected publication receipt digest")
    print(digest)
    compare(json.loads(data))
