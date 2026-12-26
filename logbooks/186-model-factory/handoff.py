# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the reference training handoff with local metadata only. Never submit work."""

import dataclasses
import json
from pathlib import Path
from typing import Any

from marin.execution.lazy import artifact_identity, materialized_config

from experiments.datakit.store.datakit_store import BucketCacheStats, ClusteredStoreData
from experiments.references.reference_training_pipeline import (
    REFERENCE_TRAIN_RESOURCES,
    MixtureWeighting,
    reference_train_on_store,
    store_mixture,
)

ROOT = Path("/tmp/fixture-186")
TOKENIZER = "marin/llama3"
VERSION = "2026.12.26"


def store() -> ClusteredStoreData:
    """Create an intentionally unequal 1:3 token mix with a known training split."""
    buckets = [
        BucketCacheStats(
            cluster_id=cluster,
            quality_bucket=0,
            path=str(ROOT / name),
            total_tokens=tokens,
            total_elements=4,
            n_shards=1,
        )
        for cluster, name, tokens in [(2, "left", 100), (7, "right", 300)]
    ]
    return ClusteredStoreData(
        cache_path=str(ROOT),
        cluster_view=8,
        bucket_edges=[0.5],
        split="train",
        buckets=buckets,
        source_names=["fixture"],
        tokenizer=TOKENIZER,
        counters={},
    )


def cases() -> dict[str, ClusteredStoreData]:
    """Change one field at a time. A repeated key is tried in both orders."""
    base = store()
    left, right = base.buckets
    conflict = right.model_copy(update={"cluster_id": left.cluster_id})
    entries = {
        "original": [left, right],
        "permuted": [right, left],
        "empty": [],
        "key_overlap": [left, conflict],
        "key_overlap_reversed": [conflict, left],
        "path_overlap": [left, right.model_copy(update={"path": left.path})],
        "zero_tokens": [left, right.model_copy(update={"total_tokens": 0})],
    }
    fixtures = {name: base.model_copy(update={"buckets": rows}) for name, rows in entries.items()}
    fixtures["other_split"] = base.model_copy(update={"split": "validation"})
    fixtures["other_tokenizer"] = base.model_copy(update={"tokenizer": "other/tokenizer"})
    return {name: ClusteredStoreData.model_validate(item.model_dump()) for name, item in fixtures.items()}


def independent_errors(source: ClusteredStoreData, mixture: Any, policy: MixtureWeighting) -> list[str]:
    """Compare to the fixed two-cache fixture, without deriving the expected result from its metadata."""
    expected_weights = (1, 3) if policy == MixtureWeighting.TOKEN_PROPORTIONAL else (1, 1)
    parts = mixture.components
    weights = mixture.train_weights
    checks = {
        "split": source.split == "train",
        "tokenizer": mixture.tokenizer == TOKENIZER,
        "positive": all(b.total_tokens > 0 for b in source.buckets),
        "component_map": (
            {name: str(part.cache_dir) for name, part in parts.items()}
            == {"c02q0": str(ROOT / "left"), "c07q0": str(ROOT / "right")}
        ),
        "flat": all(part.flat_cache for part in parts.values()),
        "weights": (
            set(weights) == {"c02q0", "c07q0"}
            and weights["c02q0"] > 0
            and weights["c02q0"] * expected_weights[1] == weights["c07q0"] * expected_weights[0]
        ),
    }
    return [k for k, ok in checks.items() if not ok]


def evaluate(source: ClusteredStoreData, weighting: MixtureWeighting) -> dict[str, Any]:
    """Record native validation first, then the proposed workload-specific check."""
    try:
        mixture = store_mixture(source, weighting=weighting)
    except ValueError as error:
        return {"native": "reject", "reason": str(error)}
    return {
        "native": "constructed",
        "violations": independent_errors(source, mixture, weighting),
        "paths": {k: str(p.cache_dir) for k, p in mixture.components.items()},
        "weights": mixture.train_weights,
    }


def refuse_execution(_config: Any) -> None:
    raise RuntimeError("This comparison inspects handles only")


def identities() -> dict[str, Any]:
    """Hold address fixed and compare what the artifact and the launcher see."""
    base = reference_train_on_store(store(), version=VERSION)
    larger_cpu = dataclasses.replace(REFERENCE_TRAIN_RESOURCES, cpu=16)
    variants = {
        "baseline": base,
        "callable": dataclasses.replace(base, run=refuse_execution),
        "resources": reference_train_on_store(store(), version=VERSION, resources=larger_cpu),
        "weighting": reference_train_on_store(store(), version=VERSION, weighting=MixtureWeighting.UNIFORM),
        "reordered": reference_train_on_store(cases()["permuted"], version=VERSION),
        "split": reference_train_on_store(cases()["other_split"], version=VERSION),
    }
    result = {}
    for label, handle in variants.items():
        cfg = materialized_config(handle, str(ROOT))
        result[label] = {
            "same_identity": artifact_identity(handle) == artifact_identity(base),
            "same_callable": handle.run is base.run,
            "cpu": cfg.resources.cpu,
            "weights": cfg.data.train_weights,
            "component_order": list(cfg.data.components),
        }
    return result


if __name__ == "__main__":
    rows = {mode.value: {n: evaluate(x, mode) for n, x in cases().items()} for mode in MixtureWeighting}
    print(json.dumps({"handoff": rows, "identities": identities()}, sort_keys=True, indent=2))
