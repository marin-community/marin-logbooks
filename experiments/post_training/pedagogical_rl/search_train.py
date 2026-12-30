# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train the search teacher, imitate its useful actions and compare two student RL initializations."""

import argparse
import json
import logging
import random
from dataclasses import asdict
from pathlib import Path
from statistics import pstdev
from tempfile import TemporaryDirectory

import fsspec
import torch
from cloud.iris.hf_model_cache import stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from safetensors.torch import save_file
from transformers import AutoTokenizer

from experiments.post_training.pedagogical_rl.objective import (
    completion_logprobs,
    group_advantages,
    imitation_loss,
    jump_score,
    teacher_loss,
)
from experiments.post_training.pedagogical_rl.policy import frozen_student, load_policy, restore_adapters
from experiments.post_training.pedagogical_rl.retrieval import SearchIndex
from experiments.post_training.pedagogical_rl.search import engine, evaluate, play, start, summary
from experiments.post_training.pedagogical_rl.search_episode import IMITATION_LIMIT, Episode
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION
from experiments.post_training.pedagogical_rl.train import sync

LOG = logging.getLogger(__name__)
SEED = 22401
RANK = 16
PROMPTS = 8
SAMPLES = 4
TEACHER_STEPS = 150
STUDENT_STEPS = 500
IMITATION_STEPS = 200
BATCH_SIZE = 6
CHECKPOINT = 25


def save(model, fs, path: str, directory: Path) -> None:
    local = directory / "adapters.safetensors"
    save_file({k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}, str(local))
    fs.put_file(str(local), f"{path}/adapters.safetensors")


def lessons(source: str, questions: dict, tokenizer, index) -> list[Episode]:
    fs, path = fsspec.core.url_to_fs(source)
    result = json.loads(fs.cat_file(f"{path}/complete.json"))
    if result["stage"] != "teacher" or result["steps"] != TEACHER_STEPS:
        raise ValueError("Expected a complete search teacher")
    rows = []
    for step in range(1, TEACHER_STEPS + 1):
        batch = json.loads(fs.cat_file(f"{path}/rollouts/{step}.json"))
        if len(batch) != PROMPTS * SAMPLES:
            raise ValueError("Incomplete rollout batch")
        for data in batch:
            row = Episode(**data)
            if row.early or row.recall < 0.1 or not row.actions:
                continue
            prefix = start(tokenizer, questions[row.id], index, False)
            row.tokens = row.tokens[: row.actions[-1] + 1]
            if len(prefix) + len(row.tokens) <= IMITATION_LIMIT:
                row.private = []
                row.private_count = 0
                rows.append(row)
    random.Random(SEED).shuffle(rows)
    if not rows:
        raise RuntimeError("No eligible teacher traces")
    LOG.info("Retained %d of %d qualifying traces", min(len(rows), 999), len(rows))
    return rows[:999]


def update(optimizer, params) -> float:
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if norm > 0:
        optimizer.step()
    return norm


def imitate(model, tokenizer, index: SearchIndex, source: str) -> dict:
    """Optimize only actions, conditioning on the same snippets the teacher retrieved."""
    questions = {q.query_id: q for q in index.train}
    data = lessons(source, questions, tokenizer, index)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5)
    rng = random.Random(SEED)
    stream = []
    for step in range(1, IMITATION_STEPS + 1):
        while len(stream) < BATCH_SIZE:
            rng.shuffle(data)
            stream.extend(data)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(BATCH_SIZE):
            row = stream.pop()
            prefix = start(tokenizer, questions[row.id], index, False)
            lp = completion_logprobs(model, prefix, row.tokens)[row.actions]
            loss = imitation_loss(lp, 1.0, -5.0) / BATCH_SIZE
            loss.backward()
            total += loss.item()
        norm = update(optimizer, params)
        if norm == 0:
            raise RuntimeError("Student gradient vanished")
        LOG.info("imitation step=%d loss=%.6f grad_norm=%.5f", step, total, norm)
    return dict(steps=IMITATION_STEPS, examples=len(data), coverage=len({r.id for r in data}), source=source)


def optimize(model, llm, tokenizer, index: SearchIndex, teacher: bool, fs, path: str, directory: Path) -> dict:
    steps = TEACHER_STEPS if teacher else STUDENT_STEPS
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-5 if teacher else 2e-5)
    rng = random.Random(SEED)
    updates = sampled = hits = 0
    for step in range(1, steps + 1):
        questions = [q for q in rng.sample(index.train, PROMPTS) for _ in range(SAMPLES)]
        rows = play(llm, tokenizer, index, questions, SEED + step * 100000, teacher, 0.9)
        if teacher:
            with frozen_student(model) as base:
                for q, row in zip(questions, rows, strict=True):
                    if row.recall > 0:
                        prefix = start(tokenizer, q, index, False)
                        row.reachability = jump_score(base, prefix, row.tokens, beta=0.25, positions=row.actions)
        stats = summary(rows)
        sampled += stats["sampled"]
        hits += sum(r.recall >= 0.1 and not r.early for r in rows)
        fs.pipe_file(f"{path}/rollouts/{step}.json", json.dumps([asdict(r) for r in rows]).encode())
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(rows), SAMPLES):
            group = rows[offset : offset + SAMPLES]
            rewards = [r.reward if teacher else r.recall for r in group]
            for row, advantage in zip(group, group_advantages(rewards), strict=True):
                if advantage == 0:
                    continue
                q = questions[offset]
                prefix = start(tokenizer, q, index, teacher)
                actions = list(range(row.private_count)) + [i + len(row.private) for i in row.actions]
                if not actions:
                    continue
                lp = completion_logprobs(model, prefix, row.private + row.tokens)[actions]
                if not teacher:
                    advantage /= (pstdev(rewards) + 1e-4) * len(actions)
                (teacher_loss(lp, advantage) / len(rows)).backward()
        norm = update(optimizer, params)
        if norm > 0:
            sync(llm, model, directory)
            updates += 1
        LOG.info("step=%d grad_norm=%.5f updates=%d eligible=%d %s", step, norm, updates, hits, stats)
        if step % CHECKPOINT == 0:
            save(model, fs, f"{path}/step-{step}", directory)
            if updates == 0:
                raise RuntimeError("No nonzero updates through the first checkpoint")
    return dict(steps=steps, updates=updates, rollouts=steps * PROMPTS * SAMPLES, sampled=sampled, eligible=hits)


def run(data: str, output: str, directory: Path, stage: str, source: str | None) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    torch.manual_seed(SEED)
    weights = directory / "model"
    stage_artifact_model(MODEL, MODEL_REVISION, str(weights))
    tokenizer = AutoTokenizer.from_pretrained(weights)
    llm = engine(weights, SEED)
    index = SearchIndex(data, directory, 7)
    model = load_policy(weights, [4, 5, 6], RANK)
    if stage == "checkpoint":
        assert source
        restore_adapters(model, f"{source}/adapters.safetensors", directory / "initial.safetensors")
        sync(llm, model, directory)
        fs.pipe_file(f"{path}/source.json", json.dumps(dict(source=source, data=data, seed=SEED)).encode())
        evaluate(llm, tokenizer, index, fs, path)
        return
    if stage == "student":
        assert source
        with fsspec.open(f"{source}/complete.json", "rt") as fp:
            if json.load(fp)["stage"] != "imitate":
                raise ValueError("Student RL must start from imitation")
        restore_adapters(model, f"{source}/adapters.safetensors", directory / "initial.safetensors")
        sync(llm, model, directory)
    if stage == "imitate":
        assert source
        result = imitate(model, tokenizer, index, source)
        sync(llm, model, directory)
    else:
        result = optimize(model, llm, tokenizer, index, stage == "teacher", fs, path, directory)
    save(model, fs, path, directory)
    metadata = dict(result, stage=stage, data=data, rank=RANK, seed=SEED, source=source)
    fs.pipe_file(f"{path}/complete.json", json.dumps(metadata).encode())
    if stage != "teacher":
        evaluate(llm, tokenizer, index, fs, f"{path}/eval")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("teacher", "control", "imitate", "student", "checkpoint"), required=True)
    parser.add_argument("--source")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if bool(args.source) != (args.stage in ("imitate", "student", "checkpoint")):
        parser.error("Provide a source for imitation, student RL and checkpoint evaluation only")
    with TemporaryDirectory() as tmp:
        run(args.data, args.output, Path(tmp), args.stage, args.source)
