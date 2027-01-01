# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distill successful Snappy traces from admitted Atlas training tasks into Snowball weights."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from heapq import nsmallest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from artifact_sources import BUCKET, TOKENIZER
from evaluate_variant import matched_model
from iris.cluster.client.job_info import get_job_info
from iris.rpc import job_pb2
from levanter.models.snowball import SnowballConfig
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.execution.lazy import ArtifactStep
from marin.execution.step_runner import StepRunner
from marin.inference.iris import remote_inference
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage, grades_in_process
from transformers import AutoTokenizer
from zephyr.readers import load_parquet

from experiments.post_training.curriculum_sft.generation import (
    REASONING_CHAT_SCHEMA,
    sequence_token_counter,
    write_table,
)
from experiments.post_training.curriculum_sft.self_distill import (
    sample_completions,
    split_thinking,
)
from experiments.post_training.snowball_sft import OPENTHOUGHTS_SPEC, snowball_mesh, snowball_resources
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel

ATLAS_SOURCES = {
    "ordinality": (
        "s3://marin-us-east-02a/marin/scratch/atlas-manager/ingest-lc-ordinality/storage-r2/deduped/"
        "marin-lc-ordinality-train/e056f4afdfe3/v2/tasks.parquet",
        "e056f4afdfe35e32d1294f339468b17fab99592a057ee779aff51de321c6b501",
    ),
    "cascade-if": (
        "s3://marin-us-east-02a/marin/scratch/atlas-manager/repair-cascade-ifrl-0101/storage/decontamination/"
        "nemotron-nemotron-cascade-2-rl-data-if-rl/cc46169e-139d-4b0d-8450-dbfa51ee5c2e/"
        "9a99e7b5ad0c651bae7e180b06dbc4914f4cd0d44daa5e3fb93cda6996ff2995/remediated.parquet",
        "24abda14643d3ac0ca86c867c7085f52feca5595735ff35dab4f0d6027bd9dfc",
    ),
}
CLUSTER = "cw-rno2a"
SEED = 24207
PROMPTS_PER_SOURCE = 256
MIN_RETAINED_PER_SOURCE = 32
SEQ_LEN = 32768
MAX_COMPLETION = 4096
CHAT_FILE = "verified-chat.parquet"
RECEIPT_FILE = "teacher-receipt.json"
SFT_STEPS = 20


def ranked_rows(path: StoragePath, source: str) -> Iterator[tuple[bytes, str]]:
    for row in load_parquet(str(path)):
        if row["intended_use"] != "train":
            raise ValueError(f"Unexpected intended use in {source}")
        raw = row["task_json"]
        identity = json.loads(raw)["id"]
        rank = hashlib.sha256(f"{SEED}/{source}/{identity}".encode()).digest()
        yield rank, raw


def sample_tasks(source: str, output: StoragePath, tokenizer) -> list[TaskSpec]:
    """Choose seeded, short-enough prompts from a digest-verified training artifact."""
    uri, expected = ATLAS_SOURCES[source]
    staged = output / f"sources/{source}.parquet"
    if not staged.exists():
        with StoragePath(uri).open("rb") as existing, staged.open("wb") as target:
            while block := existing.read(8 << 20):
                target.write(block)
    with staged.open("rb") as existing:
        if hashlib.file_digest(existing, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for the pinned {source} training source")
    tasks = []
    for _, raw in nsmallest(PROMPTS_PER_SOURCE * 4, ranked_rows(staged, source)):
        task = TaskSpec.model_validate_json(raw)
        if not grades_in_process(task.grader) or not all(
            isinstance(event, TextMessage) and event.role in {"system", "user"} for event in task.context.events
        ):
            continue
        tokens = tokenizer.apply_chat_template(
            [event.chat_message() for event in task.context.events],
            chat_template=MARIN_CHAT_TEMPLATE,
            add_generation_prompt=True,
            enable_thinking=True,
            tokenize=True,
            return_dict=False,
        )
        if len(tokens) <= SEQ_LEN - MAX_COMPLETION:
            tasks.append(task)
        if len(tasks) == PROMPTS_PER_SOURCE:
            return tasks
    raise ValueError(f"Too few eligible short-enough prompts in the {source} training source")


def select_trace(
    task: TaskSpec, completions: list[tuple[str, str]], tokenizer_count: Callable[[dict], int]
) -> dict | None:
    """Keep the first complete, correct teacher trace that fits the training sequence."""
    for finish, completion in completions:
        sections = split_thinking(completion)
        if finish != "stop" or sections is None:
            continue
        reasoning, content = sections
        if not reasoning or not content:
            continue
        reply = TextMessage(role="assistant", content=content)
        attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, reply)))
        grade = grade_answer(task, attempt)
        if grade.status is not Outcome.GRADED or grade.reward != 1.0:
            continue
        row = {
            "id": task.id,
            "messages": (
                [event.chat_message() for event in task.context.events]
                + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
            ),
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if tokenizer_count(row) <= SEQ_LEN:
            return row
    return None


def generate(output: StoragePath) -> None:
    """Serve the full hook and verify its sampled public training traces locally."""
    with TemporaryDirectory(prefix="snowball-teacher-") as directory:
        model_config = Path(directory) / "snappy.yaml"
        model_config.write_text(yaml.safe_dump(matched_model("snappy", TOKENIZER), sort_keys=False))
        model = load_model_config(model_config)
    assert model.tokenizer is not None and model.tokenizer_revision is not None
    tokenizer = AutoTokenizer.from_pretrained(model.tokenizer, revision=model.tokenizer_revision)
    counter = sequence_token_counter(model.tokenizer, model.tokenizer_revision)
    tasks = [(source, task) for source in ATLAS_SOURCES for task in sample_tasks(source, output, tokenizer)]
    accelerator = AcceleratorChoice(platform=Platform.GPU, gpu_type="H100", gpu_count=4)
    inference = inference_config_for_model(
        model,
        accelerator,
        env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
        priority=job_pb2.PRIORITY_BAND_BATCH,
        api_model=model.name,
        request_timeout_seconds=1800,
    )
    with remote_inference(inference) as session, ThreadPoolExecutor(max_workers=24) as pool:
        endpoint = session.model.endpoint
        samples = list(
            pool.map(
                lambda pair: sample_completions(
                    endpoint,
                    [event.chat_message() for event in pair[1].context.events],
                    samples=2,
                    temperature=0.6,
                    max_tokens=MAX_COMPLETION,
                    seed=SEED,
                ),
                tasks,
            )
        )
    retained = Counter({source: 0 for source in ATLAS_SOURCES})
    finish_reasons = Counter(finish for replies in samples for finish, _ in replies)
    closed = sum(split_thinking(reply) is not None for replies in samples for _, reply in replies)
    rows = []
    for (source, task), replies in zip(tasks, samples, strict=True):
        if row := select_trace(task, replies, counter):
            retained[source] += 1
            rows.append(row)
    receipt = {
        "prompts_per_source": PROMPTS_PER_SOURCE,
        "seed": SEED,
        "finish_reasons": dict(finish_reasons),
        "closed_thinking": closed,
        "retained": dict(retained),
    }
    print("SNOWBALL_DISTILL_TEACHER", json.dumps(receipt, sort_keys=True))
    if min(retained.values()) < MIN_RETAINED_PER_SOURCE:
        raise ValueError(f"Too few verified teacher traces: {dict(retained)}")
    write_table(output, CHAT_FILE, rows, REASONING_CHAT_SCHEMA)
    (output / RECEIPT_FILE).write_text(json.dumps(receipt, indent=2))


def train(teacher: StoragePath, output: StoragePath, dry_run: bool) -> None:
    """Run twenty assistant-only SFT updates from the unmodified Snowball checkpoint."""
    if not dry_run and not (teacher / RECEIPT_FILE).exists():
        raise ValueError("The verified teacher receipt must exist before training")
    cohort = ArtifactStep.adopt("documents/snowball-v025-snappy-traces", "2027.01.01.1", str(teacher), read_only=True)
    spec = replace(
        OPENTHOUGHTS_SPEC,
        name="checkpoints/snowball-v025-distilled",
        version="2027.01.01.1",
        model=HFModel(model_ref=TOKENIZER, model=SnowballConfig(moe_capacity_factor=1.0)),
        datasets=(ArtifactDatasetSpec("snappy-teacher", cohort, CHAT_FILE, 1.0),),
        optimizer=replace(OPENTHOUGHTS_SPEC.optimizer, learning_rate=2e-6),
        mesh=snowball_mesh(4),
        seq_len=SEQ_LEN,
        num_train_steps=SFT_STEPS,
        hf_save_dtype="bfloat16",
        env_vars=(("WANDB_MODE", "disabled"),),
    )
    exported = spec.trained(snowball_resources(4), coordinator_cluster=CLUSTER, coordinator_prefix=str(output))
    step = exported.step.lower()
    StepRunner().run([step], dry_run=dry_run)
    assert exported.relative_path is not None
    if not dry_run:
        checkpoint = StoragePath(step.output_path) / exported.relative_path
        if not (checkpoint / "model.safetensors.index.json").exists():
            raise FileNotFoundError("The distilled model HF checkpoint was not exported")
        (output / "distilled-export.json").write_text(json.dumps({"weights": str(checkpoint)}))
        print("SNOWBALL_DISTILL_EXPORT", checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "train"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--teacher")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if get_job_info() is None or any(
        not path.startswith(f"{BUCKET}/marin/") or "/private/" in path
        for path in (args.output, args.teacher or args.output)
    ):
        parser.error("Run on Iris with public Reno storage")
    output = StoragePath(args.output)
    if args.stage == "generate":
        generate(output)
    elif args.teacher:
        train(StoragePath(args.teacher), output, args.dry_run)
    else:
        parser.error("Training requires the verified teacher artifact")


if __name__ == "__main__":
    main()
