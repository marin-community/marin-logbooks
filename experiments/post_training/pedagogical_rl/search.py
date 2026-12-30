# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Run a Snowball search agent on the fixed BrowseComp-Plus corpus."""

import argparse
import json
import logging
from dataclasses import asdict
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
from cloud.iris.hf_model_cache import stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from experiments.post_training.pedagogical_rl.regression import END_THINK, THINK
from experiments.post_training.pedagogical_rl.retrieval import Question, SearchIndex
from experiments.post_training.pedagogical_rl.search_episode import (
    CONTEXT,
    PRIVATE_TOKENS,
    TASK,
    TEACH,
    TURN_TOKENS,
    TURNS,
    Episode,
)
from experiments.post_training.pedagogical_rl.snowball import MODEL, MODEL_REVISION, prompt

LOG = logging.getLogger(__name__)
EVAL_SEED = 22401


def engine(path: Path, seed: int):
    return LLM(
        model=str(path),
        tensor_parallel_size=1,
        pipeline_parallel_size=4,
        distributed_executor_backend="mp",
        worker_extension_cls="experiments.post_training.pedagogical_rl.transfer.ProjectionTransfer",
        dtype="bfloat16",
        max_model_len=CONTEXT,
        max_num_batched_tokens=8192,
        max_num_seqs=32,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        seed=seed,
    )


def start(tokenizer, row: Question, index: SearchIndex, teacher: bool) -> list[int]:
    task = TASK + row.query
    if teacher:
        docs = "\n\n".join(index.docs[key][:1200] for key in row.gold_docs)
        task = TEACH + task + "\n\nPrivate documents:\n" + docs[:12000]
    return prompt(tokenizer, task) + tokenizer.encode(THINK, add_special_tokens=False)


def sample(llm, prompts: list[list[int]], seeds: list[int], private: bool, temperature: float):
    params = [
        SamplingParams(
            max_tokens=PRIVATE_TOKENS if private else TURN_TOKENS,
            temperature=temperature,
            top_p=0.95,
            stop_token_ids=[128001, 128009],
            stop=[END_THINK] if private else ["</search>", "</answer>"],
            skip_special_tokens=False,
            include_stop_str_in_output=True,
            seed=seed,
        )
        for seed in seeds
    ]
    return [
        item.outputs[0]
        for item in llm.generate([{"prompt_token_ids": prefix} for prefix in prompts], params, use_tqdm=False)
    ]


def play(
    llm, tokenizer, index: SearchIndex, questions: list[Question], seed: int, teacher: bool, temperature: float
) -> list[Episode]:
    """Generate a batch turn by turn. Observations are appended to the context only."""
    prefixes = [start(tokenizer, q, index, teacher) for q in questions]
    episodes = [Episode(q.query_id) for q in questions]
    if teacher:
        private = sample(llm, prefixes, [seed + i for i in range(len(episodes))], True, temperature)
        for row, output in zip(episodes, private, strict=True):
            row.private = list(output.token_ids)
            row.private_count = len(row.private)
            if tokenizer.convert_tokens_to_ids(END_THINK) not in row.private:
                row.private.extend(tokenizer.encode(END_THINK, add_special_tokens=False))
            row.private.extend(tokenizer.encode("\n<student_thinking>\n", add_special_tokens=False))
    active = list(range(len(questions)))
    for turn in range(TURNS):
        if not active:
            break
        contexts = [prefixes[i] + episodes[i].private + episodes[i].tokens for i in active]
        seeds = [seed + (turn + 1) * 1000 + i for i in active]
        outputs = sample(llm, contexts, seeds, False, temperature)
        searches = {}
        for i, output in zip(active, outputs, strict=True):
            row, q = episodes[i], questions[i]
            query = row.advance(list(output.token_ids), output.text, q.answer, q.query)
            if query:
                searches[i] = query
            elif output.finish_reason == "length":
                row.limited = True
        active = []
        if not searches:
            break
        matches = index.retrieve(list(searches.values()))
        for i, docs in zip(searches, matches, strict=True):
            row = episodes[i]
            snippets = "\n".join(f"[{key}] {index.docs[key][:600]}" for key in docs)
            body = tokenizer.encode(snippets.replace("<|", "< |"), add_special_tokens=False)[:512]
            result = (
                tokenizer.encode("\n<results>\n", add_special_tokens=False)
                + body
                + tokenizer.encode("\n</results>\n", add_special_tokens=False)
            )
            total = len(prefixes[i]) + len(row.private) + len(row.tokens)
            row.observe(docs, result[: CONTEXT - total], questions[i].gold_docs)
            if total + len(result) + TURN_TOKENS <= CONTEXT and turn + 1 < TURNS:
                active.append(i)
            else:
                row.limited = True
    return episodes


def summary(rows: list[Episode]) -> dict:
    return dict(
        count=len(rows),
        recall=sum(r.recall for r in rows) / len(rows),
        early=sum(r.early for r in rows),
        limited=sum(r.limited for r in rows),
        calls=sum(len(r.retrieved) for r in rows),
        searched=sum(bool(r.retrieved) for r in rows),
        sampled=sum(len(r.actions) + r.private_count for r in rows),
    )


def evaluate(llm, tokenizer, index: SearchIndex, fs, path: str) -> None:
    rows = []
    for batch in batched(index.test, 32):
        rows.extend(play(llm, tokenizer, index, list(batch), EVAL_SEED + len(rows), False, 0.6))
        LOG.info("Evaluation %s", summary(rows))
    if len({r.id for r in rows}) != 150:
        raise ValueError("Incomplete retrieval test")
    for r in rows:
        fs.pipe_file(f"{path}/episodes/{r.id}.json", json.dumps(asdict(r)).encode())
    fs.pipe_file(f"{path}/complete.json", json.dumps(summary(rows)).encode())


def run(data: str, output: str, directory: Path) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    weights = directory / "model"
    stage_artifact_model(MODEL, MODEL_REVISION, str(weights))
    tokenizer = AutoTokenizer.from_pretrained(weights)
    llm = engine(weights, EVAL_SEED)
    index = SearchIndex(data, directory, 7)
    for teacher in (False, True):
        rows = play(llm, tokenizer, index, index.train[:12], EVAL_SEED, teacher, 0.9)
        LOG.info("Training probe teacher=%s %s", teacher, summary(rows))
        fs.pipe_file(f"{path}/probe-{teacher}.json", json.dumps([asdict(r) for r in rows]).encode())
    evaluate(llm, tokenizer, index, fs, path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        run(args.data, args.output, Path(tmp))
