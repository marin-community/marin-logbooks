# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Raw completion probe for retrieving one record at controlled text distances."""

import asyncio
import json
import random
from pathlib import Path

import aiohttp
import click
import yaml
from rigging.auth import CfAccessTokenProvider

from experiments.post_training.capabilities172 import transfer_client
from experiments.post_training.capabilities172.constraint_distance import archive

DISTANCES = ("short", "near", "far")


def cases(seed: int = 1722026, count: int = 48) -> tuple[str, ...]:
    """Create 48 stable keys with an A and B counterfactual for each."""
    if count <= 0:
        raise ValueError("count must be positive")
    keys = [f"K{index:03d}" for index in range(count)]
    random.Random(seed).shuffle(keys)
    return tuple(keys)


def prompt(key: str, answer: str, distance: str, record: str) -> str:
    """Place a counterfactual key-value row before, after, or without an archive."""
    if distance not in DISTANCES:
        raise ValueError(f"unknown distance: {distance}")
    target = f"Record: {key}={answer}\n"
    if distance == "short":
        context = target
    elif distance == "near":
        context = record + "\n\n" + target
    else:
        context = target + "\n\n" + record
    demos = "Example record: DEMO1=A\nQuery: DEMO1\nAnswer: A\n\n" "Example record: DEMO2=B\nQuery: DEMO2\nAnswer: B\n\n"
    return f"{demos}{context}\nQuery: {key}\nAnswer:"


def tasks(seed: int = 1722026, count: int = 48) -> tuple[tuple[str, str, str], ...]:
    """Return stable (id, prompt, expected) rows for all paired conditions."""
    result = []
    for index, key in enumerate(cases(seed, count)):
        record = "\n\n".join(archive(random.Random(index + offset * count)) for offset in range(2))
        if len(record.split()) <= 2048:
            raise ValueError("far archive must exceed 2,048 whitespace tokens")
        for answer in ("A", "B"):
            for distance in DISTANCES:
                result.append((f"{key}/{answer}/{distance}", prompt(key, answer, distance, record), answer))
    return tuple(result)


async def collect(
    endpoint: str, model_id: str, output: Path, *, seed: int = 1722026, count: int = 48, workers: int = 8
) -> dict[str, dict[str, object]]:
    """Preflight the advertised model, then save raw greedy completions as JSONL."""
    if workers < 1:
        raise ValueError("workers must be positive")
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    auth = CfAccessTokenProvider(hub)
    rows = tasks(seed, count)
    output.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, object]] = {}
    expected = {task_id: text for task_id, text, _ in rows}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            saved = json.loads(line)
            task_id = saved["id"]
            if task_id not in expected or saved["model"] != model_id or saved["prompt"] != expected[task_id]:
                raise ValueError("Scratch output contains a row for a different panel or model")
            if task_id in results:
                raise ValueError("Scratch output contains a duplicate task")
            results[task_id] = saved
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as session:
        transport = transfer_client.iris_transport(session, hub, endpoint, auth.get_token)
        advertised = await transport("/models", None)
        if model_id not in {item["id"] for item in advertised.get("data", [])}:
            raise ValueError(f"Server does not advertise model {model_id}")
        semaphore = asyncio.Semaphore(workers)

        write_lock = asyncio.Lock()

        async def request(task_id: str, text: str, target: str, stream) -> None:
            if task_id in results:
                return
            async with semaphore:
                response = await transport(
                    "/completions",
                    {"model": model_id, "prompt": text, "temperature": 0, "top_p": 1.0, "max_tokens": 1},
                )
            (choice,) = response["choices"]
            row = {
                "id": task_id,
                "model": model_id,
                "prompt": text,
                "expected": target,
                "answer": choice["text"],
                "finish_reason": choice["finish_reason"],
                "usage": response.get("usage", {}),
            }
            results[task_id] = row
            async with write_lock:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()

        with output.open("a", encoding="utf-8") as stream:
            await asyncio.gather(*(request(*row, stream) for row in rows))
    return results


def summarize(rows: dict[str, dict[str, object]]) -> dict[str, tuple[int, int]]:
    """Count keys where both counterfactual values are correct at each distance."""
    keys = {task_id.split("/")[0] for task_id in rows}
    scores = {distance: 0 for distance in DISTANCES}
    for key in keys:
        for distance in DISTANCES:
            if all(rows[f"{key}/{value}/{distance}"]["answer"].strip() == value for value in ("A", "B")):
                scores[distance] += 1
    return {distance: (scores[distance], len(keys)) for distance in DISTANCES}


def paired_both(rows: dict[str, dict[str, object]]) -> dict[str, int]:
    """Count keys with both values right at both distances in each comparison."""
    keys = {task_id.split("/")[0] for task_id in rows}
    return {
        f"{left}+{right}": sum(
            all(
                rows[f"{key}/{value}/{distance}"]["answer"].strip() == value
                for value in ("A", "B")
                for distance in (left, right)
            )
            for key in keys
        )
        for left, right in (("short", "near"), ("short", "far"), ("near", "far"))
    }


@click.command()
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True, help="Iris serve endpoint name.")
@click.option("--model", "model_id", required=True, help="Exact ID advertised by /v1/models.")
@click.option("--seed", type=int, default=1722026, show_default=True)
@click.option("--items", type=click.IntRange(min=2), default=48, show_default=True)
@click.option("--workers", type=click.IntRange(min=1), default=8, show_default=True)
def main(output: Path, endpoint: str, model_id: str, seed: int, items: int, workers: int) -> None:
    """Run a raw /v1/completions probe; OUTPUT must be private scratch storage."""
    rows = asyncio.run(collect(endpoint, model_id, output, seed=seed, count=items, workers=workers))
    for distance, (correct, total) in summarize(rows).items():
        click.echo(f"{distance} {correct}/{total}")
    for pair, both in paired_both(rows).items():
        click.echo(f"both {pair} {both}/{items}")


if __name__ == "__main__":
    main()
