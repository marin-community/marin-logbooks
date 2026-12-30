# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run a synchronous Snowball teacher experiment on one H100 host."""

import os
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import fsspec
import yaml
from fray.types import ResourceConfig
from marin.execution.artifact import Artifact
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.execution.remote import remote
from marin.inference.vllm_server import _CUDA_EXEC, _CUDA_NVCC_BOOTSTRAP
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import IrisSkyRLExecution
from rigging.timing import Duration

from experiments.post_training.pedagogical_rl.contest import TRAIN_REVISION
from experiments.post_training.pedagogical_rl.programs import APPS_REVISION
from experiments.post_training.pedagogical_rl.reactions import REVISION as ORD_REVISION
from experiments.post_training.pedagogical_rl.recipe import Run
from experiments.post_training.pedagogical_rl.regression import DATA_REVISION
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION
from experiments.post_training.rl_compose import cluster_config_path

REGION = "cw-rno2a"
EXECUTION = IrisSkyRLExecution(
    cluster=REGION,
    cluster_config=cluster_config_path(REGION),
    cpu=40,
    memory="512GB",
    disk="512GB",
    priority="interactive",
    max_retries=0,
    target_cluster=REGION,
    parent_cluster_config=cluster_config_path("marin"),
    coordinator_timeout_hours=12,
    job_timeout_seconds=36000,
)


@remote(
    resources=ResourceConfig.with_gpu(
        "H100", count=8, cpu=EXECUTION.cpu, ram=EXECUTION.memory, disk=EXECUTION.disk, preemptible=False
    ),
    pip_dependency_groups=["cpu"],
    timeout=Duration.from_seconds(EXECUTION.job_timeout_seconds),
)
def run_teacher(config: Run) -> None:
    """Run in the locked SkyRL environment with the full recipe saved alongside the result."""
    document = yaml.safe_dump(asdict(config))
    with fsspec.open(f"{config.output}/recipe.yaml", "wt") as fp:
        fp.write(document)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "recipe.yaml"
        path.write_text(document)
        run_skyrl(Path(directory), "train", str(path), products=config.data_revision == ORD_REVISION)


def run_skyrl(directory: Path, module: str, *args: str, products: bool = False) -> None:
    """Run a GPU stage with nvcc available and preserve the coordinator environment."""
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            "vendor/skyrl",
            "--frozen",
            "--extra",
            "vllm",
            *(["--with", "rdkit==2025.9.6"] if products else []),
            "python",
            "-c",
            _CUDA_NVCC_BOOTSTRAP + _CUDA_EXEC,
            "python",
            "-m",
            f"experiments.post_training.pedagogical_rl.{module}",
            *args,
        ],
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(directory / "skyrl-env")},
        check=True,
    )


@click.command()
@click.option("--seed", required=True, type=int)
@click.option("--screen", type=str, help="Completed training screen for MATH or coding.")
@click.option("--coding", is_flag=True, help="Use the APPS hard split and the CPU grader.")
@click.option("--prior-student", type=str, help="ORD phase-one student artifact for the second phase.")
@click.option("--products", is_flag=True, help="Predict ORD products with the mixed reachability reward.")
@click.option("--method", type=click.Choice(["teacher", "direct", "privileged"]), default="teacher")
@click.option("--steps", required=True, type=click.IntRange(1, 170))
@click.option("--thinking-budget", required=True, type=click.IntRange(1, 12288))
@rl_build_options
def main(
    seed: int,
    steps: int,
    thinking_budget: int,
    method: str,
    screen: str | None,
    products: bool,
    coding: bool,
    prior_student: str | None,
) -> ArtifactStep:
    """Build the model and teacher artifacts. Use one step for a training smoke."""
    if method == "privileged" and (products or screen):
        raise click.UsageError("The plain privileged prompt is a regression ablation")
    if coding and (not screen or thinking_budget >= 8192):
        raise click.UsageError("Coding requires an APPS screen and a thinking budget below 8192")
    if prior_student and (not products or method != "teacher"):
        raise click.UsageError("Phase two requires a reaction teacher")
    if products and (screen or thinking_budget >= 8192):
        raise click.UsageError("Products require their own dataset and a thinking budget under 8192")
    model = ArtifactStep.adopt(
        "models/snowball-datakit-sft-" + MODEL_REVISION,
        "2026.09.21",
        MODEL,
        read_only=True,
    )

    def build(ctx: StepContext) -> Run:
        recipe = Run(
            ctx.output_path,
            ctx.artifact_path(model),
            MODEL_REVISION,
            TRAIN_REVISION if screen else DATA_REVISION,
            seed,
            steps,
            thinking_budget,
            method,
            screen,
            prior_student,
        )

        if coding:
            return replace(recipe, data_revision=APPS_REVISION)
        if products:
            return replace(recipe, data_revision=ORD_REVISION, prompts=8, samples=4, learning_rate=5e-5, dropout=0.05)
        return recipe

    task = "code-" if coding else "products-" if products else "math-" if screen else ""
    name = f"experiments/prl224/{task}{method}-{seed}-{steps}"
    return ArtifactStep(
        name=name,
        version=resolve_version(name, None),
        artifact_type=Artifact,
        build_config=build,
        run=run_teacher,
        deps=(model,),
        output_path_prefix="s3://marin-rno2a/marin",
        runtime_args={"skyrl_execution": EXECUTION},
    )


if __name__ == "__main__":
    main()
