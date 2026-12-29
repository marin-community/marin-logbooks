# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a Stage 2 export on EvalLite with Snowball's ``eval-short`` preset.

``evallite_answer`` and ``evallite_problem`` are the entry points. The untrained model needs no
wrapper: run ``experiments.post_training.snowball_rl --preset eval-short``.
"""

from marin.execution.lazy import ArtifactStep
from marin.experiment.namespacing import user_owned_name
from marin.training.training import LevanterCheckpoint

from experiments.post_training import rl
from experiments.post_training.snowball_rl import _DEFAULT_MODEL, SNOWBALL, ArtifactHfModel

VERSION = "2026.12.25"
EXPORT_URI = (
    "s3://<bucket>/<run-root>/users/<user>/checkpoints/pedagogical-rl/"
    "stage2-{arm}-lr1e-05/" + VERSION + "/hf/step-119"
)


def main(arm: str) -> int:
    step = ArtifactStep.adopt(
        user_owned_name(f"models/pedagogical-rl-stage2-{arm}"),
        VERSION,
        EXPORT_URI.format(arm=arm),
        kind=LevanterCheckpoint,
    )
    model = ArtifactHfModel(step, _DEFAULT_MODEL.tokenizer_uri, _DEFAULT_MODEL.tokenizer_revision, relative_path="")
    return rl.main(SNOWBALL, init=model, entry_module=f"experiments.post_training.pedagogical_rl.evallite_{arm}")
