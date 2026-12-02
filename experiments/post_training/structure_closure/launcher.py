# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the structure-closure training graph; qualification and baseline precede submission."""

import json
from dataclasses import replace
from enum import StrEnum

import click
import yaml
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    IRIS_HUB_CLUSTER_CONFIG,
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    SkyRLGenerationPlan,
    SkyRLRetentionPolicy,
    SkyRLRolePlan,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    skyrl_step,
)
from skyrlrecipe import RLEntrypoint

from experiments.post_training.structure_closure.arm_recipe import DATA_ROOT, Arm, role_plan, training_recipe
from experiments.post_training.structure_closure.assets import (
    MODEL_MANIFEST_SHA256,
    MODEL_URI,
    TOKENIZER,
    TOKENIZER_REVISION,
)
from experiments.post_training.structure_closure.graph_gate import graph_gate_step
from experiments.post_training.structure_closure.qualification import (
    fixture_step,
    graph_probe_recipe,
    qualification_recipe,
)


class Stage(StrEnum):
    QUALIFY = "qualify"
    TRAIN = "train"
    GRAPHS = "graphs"


REGIONAL_OUTPUT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs"


def build_arm(
    *,
    arm: Arm,
    version: str,
    training_data: str,
    marker_penalty: float | None = None,
    stage: Stage = Stage.TRAIN,
    cuda_graph_receipt: str | None = None,
    cuda_graph_receipt_sha256: str | None = None,
) -> ArtifactStep[SkyRLRun]:
    """Bind immutable inputs and required serving evidence to the 192-GPU recipe."""
    gate = None
    if stage is Stage.TRAIN or cuda_graph_receipt is not None or cuda_graph_receipt_sha256 is not None:
        if cuda_graph_receipt is None or cuda_graph_receipt_sha256 is None:
            raise ValueError("Arm training requires a measured CUDA graph capture receipt and SHA256")
        gate = graph_gate_step(version, cuda_graph_receipt, cuda_graph_receipt_sha256, REGIONAL_OUTPUT)
    model = ArtifactStep.adopt(
        user_owned_name("models/mochi-structure-closure/400407"),
        "2026.11.24.400407",
        MODEL_URI,
        config={"manifest_sha256": MODEL_MANIFEST_SHA256},
        read_only=True,
    )
    validation = ArtifactStep.adopt(
        user_owned_name("documents/mochi-structure-closure/validation"),
        "2026.12.01.1",
        DATA_ROOT,
        config={"validation_sha256": "5264e80279aa689ed94d5c6b77ad2cedf2b7300cb229a1e342ed4a6081573142"},
        read_only=True,
    )
    training = ArtifactStep.adopt(
        user_owned_name("documents/mochi-structure-closure/train"), version, training_data, read_only=True
    )
    if stage in (Stage.QUALIFY, Stage.GRAPHS):
        if arm is not Arm.FTPO:
            raise ValueError("The qualification gate exercises the FTPO objective")
        training = validation = fixture_step(version, REGIONAL_OUTPUT)
    plan: SkyRLRolePlan | SkyRLGenerationPlan = role_plan()
    if stage is Stage.QUALIFY:
        # The maintained frozen-token probe accepts the standard wrapper. Both
        # wrappers use BasePPOExp; the task-session data contract is unchanged.
        plan = replace(plan, entrypoint=RLEntrypoint.STANDARD.value)
    if stage is Stage.GRAPHS:
        plan = SkyRLGenerationPlan(
            num_inference_engines=1,
            inference_engine_tensor_parallel_size=1,
            inference_engine_pipeline_parallel_size=1,
            inference_engine_data_parallel_size=16,
            inference_engine_expert_parallel_size=16,
            n_samples_per_prompt=1,
            gpus_per_node=4,
        )
        recipe = graph_probe_recipe(f"{REGIONAL_OUTPUT}/qualification/{version}/cuda-graph-capture.json").with_settings(
            tuple(f"{key}={json.dumps(value)}" for key, value in plan.config_values().items())
        )
    elif stage is Stage.QUALIFY:
        recipe = qualification_recipe(f"{REGIONAL_OUTPUT}/qualification/{version}/mismatch")
    else:
        recipe = training_recipe(arm, marker_penalty=marker_penalty)
    document = recipe.to_skyrl()
    # The artifact adapter renders this from the registered role plan.
    document.pop("entrypoint")
    result = skyrl_step(
        SkyRLSpec(
            name=user_owned_name(f"checkpoints/mochi-structure-closure/{stage.value}-{arm.value}"),
            version=version,
            config_yaml=yaml.safe_dump(document, sort_keys=False),
            model=ArtifactHfModel(
                step=model, relative_path="", tokenizer_uri=TOKENIZER, tokenizer_revision=TOKENIZER_REVISION
            ),
            train_data=() if stage is Stage.GRAPHS else (ArtifactDataSource(training, relative_path="train.parquet"),),
            validation_data=(ArtifactDataSource(validation, relative_path="validation.parquet"),),
            topology=SkyRLTopology(
                num_nodes=plan.num_nodes, gpus_per_node=plan.gpus_per_node, gpu_variant="GB200", role_plan=plan
            ),
            # Both two-step checkpoints survive until best/final exports are sealed.
            # Wrap-up then retains only final native, plus best/final HF, before verified A→02a archiving.
            retention=SkyRLRetentionPolicy(resume_checkpoint_count=2, checkpoints_in_run_output=True),
            seed=42,
        ),
        IrisSkyRLExecution(
            cluster="cw-us-east-08a",
            cluster_config="lib/iris/config/cw-us-east-08a.yaml",
            cpu=120,
            memory="813GiB",
            disk="2TiB",
            priority="interactive",
            max_retries=0,
            target_cluster="cw-us-east-08a",
            parent_cluster_config=IRIS_HUB_CLUSTER_CONFIG,
            coordinator_timeout_hours=2 if stage is Stage.GRAPHS else 8 if stage is Stage.QUALIFY else 72,
            job_timeout_seconds=(2 if stage is Stage.GRAPHS else 8 if stage is Stage.QUALIFY else 72) * 3600,
            required_env_vars=("CW_KEY_ID", "CW_KEY_SECRET", "HF_TOKEN"),
        ),
        export_hf=stage is Stage.TRAIN,
    )
    if gate is not None:
        result = replace(result, deps=(*result.deps, gate))
    return replace(result, output_path_prefix=REGIONAL_OUTPUT)


@click.command(help=__doc__)
@click.option("--arm", type=click.Choice(tuple(arm.value for arm in Arm)), required=True)
@click.option("--stage", type=click.Choice(tuple(stage.value for stage in Stage)), required=True)
@click.option("--training-data", default=None, help="Frozen post-baseline family-filtered regional dataset directory.")
@click.option("--marker-penalty", type=click.Choice(("0.03", "0.10", "0.30")), default=None)
@click.option("--cuda-graph-receipt", default=None, help="Sealed GPU capture evidence; required for arm training.")
@click.option("--cuda-graph-receipt-sha256", default=None, help="Expected SHA256 of the capture receipt.")
@rl_build_options
def main(
    arm: str,
    stage: str,
    training_data: str | None,
    marker_penalty: str | None,
    cuda_graph_receipt: str | None,
    cuda_graph_receipt_sha256: str | None,
) -> ArtifactStep[SkyRLRun]:
    if Stage(stage) is Stage.TRAIN and training_data is None:
        raise click.BadParameter("Arm training requires frozen post-baseline training data")
    return build_arm(
        arm=Arm(arm),
        version=resolve_version("mochi-structure-closure", None),
        training_data=training_data or DATA_ROOT,
        stage=Stage(stage),
        marker_penalty=None if marker_penalty is None else float(marker_penalty),
        cuda_graph_receipt=cuda_graph_receipt,
        cuda_graph_receipt_sha256=cuda_graph_receipt_sha256,
    )


if __name__ == "__main__":
    main()
