# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Synchronous group-centered teacher updates with frozen Snowball reachability."""

import json
import logging
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import pstdev
from tempfile import TemporaryDirectory

import fsspec
import torch
import yaml
from cloud.iris.hf_model_cache import stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from safetensors.torch import save_file
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from experiments.post_training.pedagogical_rl import programs, reactions
from experiments.post_training.pedagogical_rl.adapters import merged_projections
from experiments.post_training.pedagogical_rl.contest import MAX_TOKENS, TRAIN_REVISION, Problem, unsolved
from experiments.post_training.pedagogical_rl.objective import (
    completion_logprobs,
    group_advantages,
    jump_score,
    teacher_loss,
)
from experiments.post_training.pedagogical_rl.policy import (
    frozen_student,
    load_policy,
    restore_adapters,
    student_replica,
)
from experiments.post_training.pedagogical_rl.recipe import Run
from experiments.post_training.pedagogical_rl.regression import (
    DATA_REVISION,
    END_THINK,
    THINK,
    WINDOW,
    Example,
    dataset,
    lesson,
    prediction,
    reachability,
    visible,
)
from experiments.post_training.pedagogical_rl.snowball import CONTEXT, MAX_NEW, prompt

LOG = logging.getLogger(__name__)


@dataclass
class Rollout:
    id: str
    actions: list[int]
    forced: int | None
    finish: str
    accuracy: float = 0.0
    reachability: float = 0.0

    @property
    def reward(self) -> float:
        return self.accuracy * self.reachability


def generate(engine, tokenizer, prefixes: list[list[int]], config: Run, seed: int) -> list[Rollout]:
    """Continue after a forced close only when the private budget runs out."""

    def sample(tokens, limit, offset):
        params = [
            SamplingParams(
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=n,
                seed=seed + offset + i,
                stop_token_ids=[128001, 128009],
            )
            for i, n in enumerate(limit)
        ]
        requests = [{"prompt_token_ids": ids} for ids in tokens]
        return [r.outputs[0] for r in engine.generate(requests, params, use_tqdm=False)]

    limit = reactions.LIMIT if config.data_revision == reactions.REVISION else MAX_TOKENS if config.screen else MAX_NEW
    if config.data_revision == programs.APPS_REVISION:
        limit = programs.LIMIT
    start = tokenizer.convert_tokens_to_ids(THINK)
    end = tokenizer.convert_tokens_to_ids(END_THINK)
    first = sample(prefixes, [config.thinking_budget] * len(prefixes), 0)
    rows = [Rollout("", list(item.token_ids), None, item.finish_reason) for item in first]
    pending = [i for i, row in enumerate(rows) if row.finish == "length" and len(row.actions) < limit - 1]
    for i in pending:
        row = rows[i]
        if start in row.actions and end not in row.actions:
            row.forced = len(row.actions)
            row.actions.append(end)
    if pending:
        rest = sample(
            [prefixes[i] + rows[i].actions for i in pending],
            [limit - len(rows[i].actions) for i in pending],
            len(rows),
        )
        for i, output in zip(pending, rest, strict=True):
            rows[i].actions.extend(output.token_ids)
            rows[i].finish = output.finish_reason
    return rows


def score(model, tokenizer, example: Example | Problem | reactions.Reaction, row: Rollout, method: str) -> None:
    text = tokenizer.decode(row.actions, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if method == "direct":
        row.reachability = 1.0
        if isinstance(example, (Problem, reactions.Reaction)):
            row.accuracy = float(example.correct(text, row.finish))
        else:
            estimate = prediction(text, row.finish)
            row.accuracy = 0.0 if estimate is None else 1 - abs(estimate - example.score) / 10
        return
    if isinstance(example, reactions.Reaction):
        product_demo = example.lesson(text, row.finish)
        if product_demo is None or not example.correct(product_demo.target(), row.finish):
            return
        reasoning = tokenizer.encode(product_demo.reasoning, add_special_tokens=False)
        if len(reasoning) < WINDOW:
            return
        start = tokenizer.encode(THINK, add_special_tokens=False)
        prefix = prompt(tokenizer, example.student()) + start
        privileged = prompt(tokenizer, example.privileged()) + start
        jump = jump_score(model, prefix, reasoning, 1.0, reactions.first_occurrences(reasoning))
        leak = reachability(
            completion_logprobs(model, prefix, reasoning).tolist(),
            completion_logprobs(model, privileged, reasoning).tolist(),
        )
        row.accuracy = 1.0
        row.reachability = (jump * leak**5) ** (1 / 6)
        return
    if isinstance(example, Problem):
        math_demo = example.lesson(text, row.finish)
        if math_demo and example.correct(math_demo.target(), row.finish):
            tokens = tokenizer.encode(math_demo.reasoning, add_special_tokens=False)
            prefix = prompt(tokenizer, example.student()) + tokenizer.encode(THINK, add_special_tokens=False)
            row.accuracy = 1.0
            row.reachability = jump_score(model, prefix, tokens, beta=1.5)
        return
    demo = lesson(text, row.finish, method=method)
    if demo is None:
        return
    tokens = tokenizer.encode(demo.reasoning, add_special_tokens=False)
    if len(tokens) < WINDOW:
        return
    start = tokenizer.encode(THINK, add_special_tokens=False)
    plain, informed = [
        completion_logprobs(model, prompt(tokenizer, context) + start, tokens).tolist()
        for context in (example.student(), example.privileged())
    ]
    row.reachability = reachability(plain, informed)
    row.accuracy = 1 - abs(demo.score - example.score) / 10


def score_programs(
    model, tokenizer, examples: list[programs.Program], rows: list[Rollout], direct: bool, fs, output: str, index: int
) -> None:
    """Reward passing submissions and apply the jump penalty only to demonstrated reasoning."""
    requests = []
    lessons = []
    for example, row in zip(examples, rows, strict=True):
        row.id = example.id
        text = tokenizer.decode(row.actions, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        lesson = example.lesson(text, row.finish)
        lessons.append(lesson)
        answer = visible(text) if direct else lesson.code if lesson else ""
        requests.append(dict(id=example.id, code=answer if row.finish == "stop" else ""))
    digest = programs.submit(fs, output, index, requests)
    passed = programs.verdicts(fs, output, index, digest)
    for example, row, demo, correct in zip(examples, rows, lessons, passed, strict=True):
        if not correct:
            continue
        row.accuracy = 1.0
        if direct:
            row.reachability = 1.0
        else:
            assert demo
            prefix = prompt(tokenizer, example.student()) + tokenizer.encode(THINK, add_special_tokens=False)
            reasoning = tokenizer.encode(demo.reasoning, add_special_tokens=False)
            row.reachability = jump_score(model, prefix, reasoning, beta=0.5)


def sync(engine, model, directory: Path) -> None:
    weights = merged_projections(model)
    path = str(directory / "merged.safetensors")
    save_file(weights, path)
    loaded = engine.collective_rpc("load_prl_projections", args=(path,))
    if sorted(name for names in loaded for name in names) != sorted(weights):
        raise RuntimeError("Incomplete learner to vLLM transfer")


def run(config: Run, directory: Path) -> None:
    configure_coreweave_s3()
    coding = config.data_revision == programs.APPS_REVISION
    if coding and config.screen:
        train = programs.hard(config.screen, "train")
    elif config.data_revision == reactions.REVISION:
        train = reactions.splits()[0]
    elif config.screen and config.data_revision == TRAIN_REVISION:
        train = unsolved(config.screen)
    elif config.data_revision == DATA_REVISION:
        train = dataset()[0]
    else:
        raise ValueError("Unexpected data revision")
    randomizer = random.Random(config.seed)
    torch.manual_seed(config.seed)
    fs, output = fsspec.core.url_to_fs(config.output)
    path = directory / "model"
    LOG.info("Staging %s", config.model)
    stage_artifact_model(config.model, config.model_revision, str(path))
    tokenizer = AutoTokenizer.from_pretrained(path)
    assert torch.cuda.device_count() == config.generator_devices + config.learner_devices
    engine = LLM(
        model=str(path),
        tensor_parallel_size=1,
        pipeline_parallel_size=config.generator_devices,
        distributed_executor_backend="mp",
        worker_extension_cls="experiments.post_training.pedagogical_rl.transfer.ProjectionTransfer",
        dtype="bfloat16",
        max_model_len=CONTEXT,
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        seed=config.seed,
    )
    devices = list(range(config.generator_devices, config.generator_devices + config.learner_devices))
    model = load_policy(path, devices, config.rank, config.dropout)
    student = None
    if config.prior_student:
        with fsspec.open(f"{config.prior_student}/fit.json", "rt") as fp:
            fit = json.load(fp)
        source = fit["source"]
        with fsspec.open(f"{source}/recipe.yaml", "rt") as fp:
            previous = Run(**yaml.safe_load(fp))
        if previous.data_revision != reactions.REVISION or previous.model_revision != config.model_revision:
            raise ValueError("Unexpected first-phase recipe")
        checkpoint = f"{source}/step-{previous.steps}/adapters.safetensors"
        restore_adapters(model, checkpoint, directory / "prior-teacher.safetensors")
        sync(engine, model, directory)
        student = student_replica(model, devices, fit["rank"])
        restore_adapters(student, f"{config.prior_student}/student.safetensors", directory / "prior-student.safetensors")
        student.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
    direct = config.method == "direct"
    updates = 0
    for step in range(1, config.steps + 1):
        group = randomizer.sample(train, config.prompts)
        examples = [example for example in group for _ in range(config.samples)]
        if config.method == "privileged":
            prefixes = [prompt(tokenizer, example.privileged()) for example in examples]
        else:
            prefixes = [prompt(tokenizer, example.student() if direct else example.teacher()) for example in examples]
        LOG.info("Generating step %d", step)
        rows = generate(engine, tokenizer, prefixes, config, config.seed + 1000 * step)
        with frozen_student(model, student) as scorer:
            if coding:
                score_programs(scorer, tokenizer, examples, rows, direct, fs, output, step - 1)
            else:
                for example, row in zip(examples, rows, strict=True):
                    row.id = example.id
                    score(scorer, tokenizer, example, row, config.method)
        LOG.info("step=%d sampled_tokens=%d", step, sum(len(r.actions) - int(r.forced is not None) for r in rows))
        fs.pipe_file(f"{output}/rollouts/{step}.json", json.dumps([asdict(r) for r in rows]).encode())
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(rows), config.samples):
            rewards = [r.reward for r in rows[offset : offset + config.samples]]
            LOG.info("step=%d id=%s rewards=%s", step, rows[offset].id, rewards)
            for i, advantage in enumerate(group_advantages(rewards), offset):
                if advantage == 0:
                    continue
                row = rows[i]
                lp = completion_logprobs(model, prefixes[i], row.actions)
                if row.forced is not None:
                    lp = torch.cat([lp[: row.forced], lp[row.forced + 1 :]])
                # One on-policy GRPO update at unit ratio, without KL or replay.
                if direct:
                    advantage /= (pstdev(rewards) + 1e-4) * lp.numel()
                (teacher_loss(lp, advantage) / len(rows)).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if norm.item() > 0:
            optimizer.step()
            sync(engine, model, directory)
            updates += 1
        LOG.info("step=%d grad_norm=%.5f updates=%d", step, norm.item(), updates)
        interim = 110 if direct and config.data_revision == reactions.REVISION else 25 if direct else 10
        if step in (interim, config.steps):
            if updates == 0 and not config.prior_student:
                raise RuntimeError("No nonzero update. Inspect the per-prompt rewards.")
            if updates == 0:
                LOG.warning("Phase two still has the original phase-one teacher weights at step %d", step)
            adapter_path = directory / "adapters.safetensors"
            save_file(
                {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}, str(adapter_path)
            )
            fs.put_file(str(adapter_path), f"{output}/step-{step}/adapters.safetensors")
    if coding:
        fs.pipe_file(f"{output}/sent.json", json.dumps(config.steps).encode())
    fs.pipe_file(f"{output}/complete.json", json.dumps({"steps": config.steps, "updates": updates}).encode())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    with TemporaryDirectory() as folder:
        run(Run(**yaml.safe_load(Path(sys.argv[1]).read_text())), Path(folder))
