# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: train Snowball on Mochi's finished lessons, as visible answers after an empty thinking request.

Both arms share the checkpoint, optimizer, step count and batch, so they see the same number of token
positions. ``answer`` holds lessons written with the correct answer in the teacher's prompt and
``problem`` holds lessons written from the problem alone. Prints the plan unless ``--run`` is given.
"""

from typing import Any

import click
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, lower
from marin.execution.step_runner import StepRunner
from marin.experiment.namespacing import user_owned_name
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.pedagogical_rl.export_only import ExportOnlyCheckpointerConfig
from experiments.post_training.pedagogical_rl.step0 import MODEL_URI, STOP_TOKEN_IDS
from experiments.post_training.snowball_sft import snowball_mesh, snowball_resources
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, SFTSpec

ARMS = ("answer", "problem")
LESSONS_FILE = "lessons.jsonl.gz"
TRAIN_NODES = 4
SEQ_LEN = 4096
BATCH_SIZE = 8
TASK_TIMEOUT_SECONDS = 2 * 3600


def lesson_row(problem_messages: list[dict[str, str]], lesson: str) -> dict[str, Any]:
    """One training row. The template kwarg keeps the ``/nothink`` system line that serving adds."""
    return {
        "messages": [*problem_messages, {"role": "assistant", "content": lesson}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def build_spec(arm: str, lessons_root: str, *, learning_rate: float, steps: int, version: str) -> SFTSpec:
    lessons = ArtifactStep.adopt(
        name=user_owned_name(f"documents/pedagogical-rl/stage2-{arm}"),
        version=version,
        source=f"{lessons_root.rstrip('/')}/{arm}",
        kind=Artifact,
    )
    return SFTSpec(
        name=user_owned_name(f"checkpoints/pedagogical-rl/stage2-{arm}-lr{learning_rate:g}"),
        version=version,
        model=HFModel(
            model_ref=MODEL_URI,
            # The four-node Snowball presets are tested at this lossy expert capacity.
            model=SnowballConfig(moe_capacity_factor=1.0),
            eos_token_ids=STOP_TOKEN_IDS,
            task_timeout_seconds=TASK_TIMEOUT_SECONDS,
        ),
        chat_template=MARIN_CHAT_TEMPLATE,
        datasets=[ArtifactDatasetSpec(slug=f"lessons-{arm}", artifact=lessons, train_glob=LESSONS_FILE, weight=1.0)],
        optimizer=AdamConfig(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.95,
            epsilon=1e-8,
            weight_decay=0.0,
            max_grad_norm=1.0,
            lr_schedule="cosine",
            min_lr_ratio=0.1,
            warmup=max(1, steps // 10),
        ),
        mesh=snowball_mesh(TRAIN_NODES),
        seq_len=SEQ_LEN,
        pack=False,  # One lesson per sequence, so a batch is BATCH_SIZE lessons.
        batch_size=BATCH_SIZE,
        num_train_steps=steps,
        hf_save_dtype="bfloat16",
        token_weighted_accumulation=True,
        checkpointer=ExportOnlyCheckpointerConfig(save_interval=None, keep=None),
        wandb_project="snowball-sft",
        # The submit script forwards no W&B key; the loss is read from the job log.
        env_vars=(("WANDB_MODE", "offline"),),
    )


@click.command()
@click.option("--arm", type=click.Choice(ARMS), required=True)
@click.option("--lessons-root", required=True, help="Directory holding <arm>/lessons.jsonl.gz.")
@click.option("--learning-rate", type=float, required=True)
@click.option("--steps", type=int, required=True)
@click.option("--version", required=True)
@click.option("--run", is_flag=True, help="Train; without it only the plan is printed.")
def main(arm: str, lessons_root: str, learning_rate: float, steps: int, version: str, run: bool) -> None:
    spec = build_spec(arm, lessons_root, learning_rate=learning_rate, steps=steps, version=version)
    model = SFTPreset(f"stage2-{arm}", spec, snowball_resources(TRAIN_NODES)).model()
    StepRunner().run([lower(model.step)], dry_run=not run)


if __name__ == "__main__":
    main()
