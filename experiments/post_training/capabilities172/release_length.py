# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply a constrained update followed by a free update to the stopping checkpoint."""

from dataclasses import replace

import click
from marin.execution.build_context import resolve_version
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import ArtifactHfModel

from experiments.post_training.capabilities172 import release_budgets, release_rl

ARM = "ih172-release28-lengthrl"
PILOT_VERSION = "2026.12.31.2"


def experiment(version: str) -> ArtifactStep:
    """Use the verified pilot export and its archived training groups without rerunning it."""
    exports = ArtifactStep.adopt(
        "inputs/ih172-stoprl-exports",
        PILOT_VERSION,
        source=f"{release_rl.ARM}/{PILOT_VERSION}/exports",
        read_only=True,
    )
    model = ArtifactHfModel(
        exports, release_rl.TOKENIZER, release_rl.TOKENIZER_REVISION, relative_path="global_step_2/policy"
    )
    data = apply(
        f"datasets/{ARM}",
        release_budgets.stage,
        version=version,
        source=release_rl.worked_source(),
        exports=exports,
        output=OUT,
    )
    return release_rl.training_step(ARM, version, replace(release_rl.stopping_preset(), model=model), data)


@click.command()
@rl_build_options
def main() -> ArtifactStep:
    return experiment(resolve_version(ARM, None))


if __name__ == "__main__":
    main()
