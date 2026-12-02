# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train-only frozen fixture and recipe for the full FTPO execution qualification."""

import hashlib
import json
import random
from dataclasses import dataclass
from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from skyrlrecipe import SkyRLRecipe

from experiments.post_training.structure_closure.arm_recipe import DATA_ROOT, Arm, training_recipe

TRAIN_SHA256 = "9e873b57c0794aa9e3c8b3b185c73b76b286f52f511ffddfa714b688926a226e"
FIXTURE_SIZE = 72
MISMATCH_PROMPT_COUNT = 64
FIXTURE_SEED = 42
QUALIFICATION_MODEL_TIMEOUT = 900.0


@dataclass(frozen=True)
class FixtureConfig:
    output_path: str
    input_path: str
    expected_sha256: str


def frozen_fixture(table: pa.Table) -> pa.Table:
    """Sample fixed train identities without looking at rewards, families or validation."""
    indices = random.Random(FIXTURE_SEED).sample(range(len(table)), FIXTURE_SIZE)
    fixture = table.take(indices)
    if set(fixture["split"].to_pylist()) != {"train"}:
        raise ValueError("Qualification/calibration fixture must be exclusively training rows")
    return fixture


def prepare_fixture(config: FixtureConfig) -> None:
    """Execute in the in-region artifact coordinator before any accelerator child starts."""
    content = StoragePath(config.input_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != config.expected_sha256:
        raise ValueError("Frozen source train parquet changed")
    fixture = frozen_fixture(pq.read_table(BytesIO(content)))
    specifications = []
    for encoded in fixture[TASK_ROLLOUT_COLUMN].to_pylist():
        spec = TaskRolloutSpec.model_validate_json(encoded)
        limits = spec.limits.model_copy(
            update={
                "model_turn_timeout": QUALIFICATION_MODEL_TIMEOUT,
                "total_turn_timeout": QUALIFICATION_MODEL_TIMEOUT + 60,
                "attempt_timeout": QUALIFICATION_MODEL_TIMEOUT + 120,
            }
        )
        specifications.append(spec.model_copy(update={"limits": limits}).model_dump_json())
    fixture = fixture.set_column(
        fixture.schema.get_field_index(TASK_ROLLOUT_COLUMN), TASK_ROLLOUT_COLUMN, pa.array(specifications)
    )
    buffer = pa.BufferOutputStream()
    pq.write_table(fixture, buffer)
    payload = buffer.getvalue().to_pybytes()
    if len(payload) > 2**20:
        raise ValueError("Qualification fixture exceeds the bounded1MiB output")
    destination = StoragePath(config.output_path)
    # The internal validation loader feeds the mismatch probe; both files are the
    # same train-only fixture, never the development-validation panel.
    for name in ("train.parquet", "validation.parquet"):
        (destination / name).write_bytes(payload)
    manifest = {
        "source": config.input_path,
        "source_sha256": config.expected_sha256,
        "seed": FIXTURE_SEED,
        "rows": FIXTURE_SIZE,
        "case_ids": fixture["case_id"].to_pylist(),
        "source_task_ids": fixture["source_task_id"].to_pylist(),
        "parquet_sha256": hashlib.sha256(payload).hexdigest(),
        "development_validation_used": False,
        "model_turn_timeout": QUALIFICATION_MODEL_TIMEOUT,
    }
    (destination / "qualification-manifest.json").write_bytes(json.dumps(manifest, indent=2).encode())


def fixture_step(version: str, output_prefix: str) -> ArtifactStep[Artifact]:
    return ArtifactStep(
        name=user_owned_name("documents/mochi-structure-closure/qualification-fixture"),
        version=version,
        artifact_type=Artifact,
        run=prepare_fixture,
        build_config=lambda ctx: FixtureConfig(ctx.output_path, DATA_ROOT + "/train.parquet", TRAIN_SHA256),
        output_path_prefix=output_prefix,
    )


def qualification_recipe(archive_uri: str) -> SkyRLRecipe:
    """Exercise actual FTPO updates plus sampled-token native/repeat/replay scoring."""
    document = training_recipe(Arm.FTPO).to_skyrl()
    trainer = document["trainer"]
    trainer.update(
        epochs=2,
        eval_before_train=False,
        eval_interval=-1,
        ckpt_interval=-1,
        hf_save_interval=-1,
        callbacks=[{"type": "progress", "log_interval": 1}],
        mismatch_probe={
            "enabled": True,
            "prompts": {"count": MISMATCH_PROMPT_COUNT, "samples_per_prompt": 1},
            "seed": FIXTURE_SEED,
            "archive_uri": archive_uri,
            "updates": 2,
            "extra_trainer_modes": ["router_replay"],
            "rescore_prefix_cache": "off",
        },
    )
    document["generator"]["engine_init_kwargs"]["cuda_graph_capture_receipt_uri"] = (
        archive_uri + "/cuda-graph-capture.json"
    )
    document["data"]["shuffle"] = False
    document["generator"]["engine_init_kwargs"]["enable_return_routed_experts"] = True
    document["generator"]["engine_init_kwargs"]["generation_config"] = "vllm"
    return SkyRLRecipe.from_document(document)


def graph_probe_recipe(receipt_uri: str) -> SkyRLRecipe:
    """Capture graphs and decode one train-only closure prompt without a learner."""
    document = training_recipe(Arm.FTPO).to_skyrl()
    document["entrypoint"] = "generate"
    document["trainer"].update(
        callbacks=[],
        eval_num_prompts=1,
        eval_batch_size=1,
        dump_data_batch=False,
        dump_eval_results=False,
        ckpt_interval=-1,
        hf_save_interval=-1,
    )
    document["generator"]["engine_init_kwargs"]["cuda_graph_capture_receipt_uri"] = receipt_uri
    return SkyRLRecipe.from_document(document)
