# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Local only (score-centering FP8 engine split): eval-lite on the stage-2 bf16 arm's update-30 policy."""

from marin.execution.lazy import ArtifactStep
from marin.rl.skyrl import ArtifactHfModel

from experiments.post_training import rl
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.mochi_rl import MOCHI

U30_EXPORT = (
    "s3://marin-us-east-08a/marin/users/mwittmann/score-centering-fp8-20261201/mochi-stage2/users/marin/"
    "checkpoints/mochi-rl/train-medium-30-7c5d73c25fd-in-d8c7f92a/2026.11.25/exports/global_step_30/policy"
)
U30 = ArtifactHfModel(
    ArtifactStep.adopt("users/mwittmann/mochi-stage2-bf16-u30", "2026.12.03", U30_EXPORT),
    tokenizer_uri=MOCHI_TOKENIZER_URI,
    tokenizer_revision=MOCHI_TOKENIZER_REVISION,
    relative_path="",
)


def main() -> int:
    return rl.main(MOCHI, init=U30, entry_module="experiments.post_training.mochi_engsplit_eval")


if __name__ == "__main__":
    raise SystemExit(main())
