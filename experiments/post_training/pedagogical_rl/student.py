# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Assimilate successful demonstrations with per-token surprisal gating."""

import argparse
import hashlib
import json
import logging
import random
import shutil
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import fsspec
import torch
import yaml
from cloud.iris.hf_model_cache import stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from experiments.post_training.pedagogical_rl import programs, reactions
from experiments.post_training.pedagogical_rl.adapters import merged_projections
from experiments.post_training.pedagogical_rl.contest import unsolved
from experiments.post_training.pedagogical_rl.experts import ExpertProjection
from experiments.post_training.pedagogical_rl.objective import completion_logprobs, imitation_loss
from experiments.post_training.pedagogical_rl.policy import add_routed_adapters, load_policy, restore_adapters
from experiments.post_training.pedagogical_rl.regression import WINDOW, dataset, lesson
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION, prompt

LOG = logging.getLogger(__name__)
RANK = 64
EPOCHS = 3
BATCH_SIZE = 8
LR = 2e-5
SLOPE = 1.0
THRESHOLD = -5.0
MAX_ERROR = 1.0


@dataclass(frozen=True)
class Demonstration:
    id: str
    prefix: list[int]
    response: list[int]


def reaction_demonstrations(root: str, tokenizer) -> list[Demonstration]:
    """Regrade correct teacher rollouts and favor problem coverage when limiting to 1,000."""
    fs, path = fsspec.core.url_to_fs(root)
    config = yaml.safe_load(fs.cat_file(f"{path}/recipe.yaml"))
    if config["data_revision"] != reactions.REVISION or config["method"] not in ("teacher", "untrained"):
        raise ValueError("Expected an ORD teacher")
    train = {r.id: r for r in reactions.splits()[0]}
    hits: dict[str, list[Demonstration]] = {}
    for step in range(1, config["steps"] + 1):
        rollouts = json.loads(fs.cat_file(f"{path}/rollouts/{step}.json"))
        if len(rollouts) != config["prompts"] * config["samples"]:
            raise ValueError("Incomplete rollout batch")
        for row in rollouts:
            if row["accuracy"] != 1:
                continue
            example = train[row["id"]]
            text = tokenizer.decode(row["actions"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            demo = example.lesson(text, row["finish"])
            if not demo or not example.correct(demo.target(), row["finish"]):
                raise ValueError(f"Regrading failed for {example.id}")
            target = tokenizer.encode(demo.target(), add_special_tokens=False)
            hits.setdefault(example.id, []).append(
                Demonstration(example.id, prompt(tokenizer, example.student()), target)
            )
    LOG.info("Correct demonstrations for %d of %d reactions", len(hits), len(train))
    rounds = max(map(len, hits.values()), default=0)
    return [group[i] for i in range(rounds) for group in hits.values() if i < len(group)][:1000]


def code_demonstrations(root: str, tokenizer, manifest: dict) -> list[Demonstration]:
    """Check graded code against the exact teacher tokens before placing it in the student context."""
    fs, path = fsspec.core.url_to_fs(root)
    train = {row.id: row for row in programs.hard(manifest["pool"], "train")}
    seen = set()
    retained = []
    for i, digest in enumerate(manifest["digests"]):
        data = fs.cat_file(f"{path}/requests/{i}.json")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Changed submissions")
        for row, correct in zip(json.loads(data), programs.verdicts(fs, path, i, digest), strict=True):
            problem = train[row["id"]]
            if problem.id in seen or manifest["scores"][problem.id] != [correct]:
                raise ValueError("Unexpected verdicts")
            seen.add(problem.id)
            if not correct:
                continue
            text = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            demo = problem.lesson(text, "length" if row["truncated"] else "stop")
            if not demo or demo.code != row["code"]:
                raise ValueError("Lesson differs from graded answer")
            response = tokenizer.encode(demo.target(), add_special_tokens=False)
            retained.append(Demonstration(problem.id, prompt(tokenizer, problem.student()), response))
    if seen != set(train):
        raise ValueError("Missing teacher submissions")
    return retained


def demonstrations(root: str, tokenizer) -> list[Demonstration]:
    """Require one complete teacher pass over the training split. Regrade the actual tokens."""
    fs, path = fsspec.core.url_to_fs(root)
    manifest = json.loads(fs.cat_file(f"{path}/complete.json"))
    if "steps" in manifest:
        return reaction_demonstrations(root, tokenizer)
    if manifest.get("mode") == "teacher":
        return code_demonstrations(root, tokenizer, manifest)
    if manifest.get("split") == "teacher":
        train_math = unsolved(manifest["screen"])
        if manifest["draws"] not in (1, 16):
            raise ValueError("Unexpected MATH demonstration count")
        attempts = [r for r in train_math for _ in range(manifest["draws"])]
        files = [f"{path}/{r.id}-{manifest['seed']+i}.json" for i, r in enumerate(attempts)]
        objects = fs.cat(files)
        retained = []
        for problem, key in zip(attempts, files, strict=True):
            row = json.loads(objects[key])
            text = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            math_demo = problem.lesson(text, row["finish"])
            correct = math_demo is not None and problem.correct(math_demo.target(), row["finish"])
            if row["id"] != problem.id or row["correct"] != correct:
                raise ValueError("Math demonstration failed regrading")
            if correct and math_demo:
                retained.append(
                    Demonstration(
                        problem.id,
                        prompt(tokenizer, problem.student()),
                        tokenizer.encode(math_demo.target(), add_special_tokens=False),
                    )
                )
        return retained
    train, _ = dataset()
    if manifest["count"] != len(train) or len(manifest["budgets"]) != 1:
        raise ValueError("Expected one teacher sample per training example")
    budget = manifest["budgets"][0]
    paths = [f"{path}/{budget}-teacher-{r.id}.json" for r in train]
    objects = fs.cat(paths)
    accepted = []
    for example, name in zip(train, paths, strict=True):
        row = json.loads(objects[name])
        if row["id"] != example.id or row["gold"] != example.score or row["role"] != "teacher":
            raise ValueError(f"Unexpected teacher row for {example.id}")
        text = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        demo = lesson(text, row["finish"], method=manifest["mode"])
        if demo is None or abs(demo.score - example.score) > MAX_ERROR:
            continue
        if len(tokenizer.encode(demo.reasoning, add_special_tokens=False)) < WINDOW:
            continue
        response = tokenizer.encode(demo.target(), add_special_tokens=False)
        accepted.append(Demonstration(example.id, prompt(tokenizer, example.student()), response))
    return accepted


@torch.no_grad()
def export_student(model, base: Path, destination: Path) -> None:
    """Merge one source shard at a time for local vLLM evaluation."""
    destination.mkdir()
    dense = merged_projections(model)
    routed = {f"{name}.weight": m for name, m in model.named_modules() if isinstance(m, ExpertProjection)}
    index = json.loads((base / "model.safetensors.index.json").read_text())
    for source in base.iterdir():
        if source.is_file() and source.suffix in {".json", ".jinja"}:
            shutil.copyfile(source, destination / source.name)
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(str(base / shard))
        for key in tensors:
            if key in dense:
                tensors[key] = dense.pop(key)
            elif key in routed:
                tensors[key] = routed.pop(key).merged().cpu()
        save_file(tensors, str(destination / shard), metadata={"format": "pt"})
    if dense or routed:
        raise RuntimeError("Student export missed trained projections")


def fit(input_uri: str, output: str, directory: Path, seed: int, objective: str) -> None:
    configure_coreweave_s3()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    base = directory / "model"
    stage_artifact_model(MODEL, MODEL_REVISION, str(base))
    tokenizer = AutoTokenizer.from_pretrained(base)
    examples = demonstrations(input_uri, tokenizer)
    if not examples:
        raise ValueError("No qualifying lessons")
    LOG.info("Retained %d demonstrations", len(examples))
    model = load_policy(base, list(range(8)), RANK)
    add_routed_adapters(model, RANK)
    fs_in, source_path = fsspec.core.url_to_fs(input_uri)
    if "steps" in json.loads(fs_in.cat_file(f"{source_path}/complete.json")):
        prior = yaml.safe_load(fs_in.cat_file(f"{source_path}/recipe.yaml")).get("prior_student")
        if prior:
            restore_adapters(model, f"{prior}/student.safetensors", directory / "previous.safetensors")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, fused=True)
    updates = 0
    for epoch in range(EPOCHS):
        rng.shuffle(examples)
        for batch in batched(examples, BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for row in batch:
                logp = completion_logprobs(model, row.prefix, row.response)
                loss = (-logp.mean() if objective == "sft" else imitation_loss(logp, SLOPE, THRESHOLD)) / len(batch)
                loss.backward()
                total += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("Student gradient vanished")
            optimizer.step()
            updates += 1
            LOG.info("epoch=%d update=%d loss=%.5f norm=%.5f", epoch + 1, updates, total, norm.item())
    fs, path = fsspec.core.url_to_fs(output)
    parameters = {key: p.detach().cpu() for key, p in model.named_parameters() if p.requires_grad}
    local = directory / "student.safetensors"
    save_file(parameters, str(local))
    fs.put_file(str(local), f"{path}/student.safetensors")
    summary = {
        "updates": updates,
        "examples": len(examples),
        "coverage": len({x.id for x in examples}),
        "source": input_uri,
        "seed": seed,
        "objective": objective,
        "epochs": EPOCHS,
        "lr": LR,
        "rank": RANK,
    }
    if objective == "gated":
        summary.update(slope=SLOPE, threshold=THRESHOLD)
    fs.pipe_file(f"{path}/fit.json", json.dumps(summary).encode())
    export_student(model, base, directory / "merged")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--objective", choices=("sft", "gated"), required=True)
    args = parser.parse_args()
    fit(args.input, args.output, args.directory, args.seed, args.objective)
