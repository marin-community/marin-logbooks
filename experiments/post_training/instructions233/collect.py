# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the work order development screen via the Iris proxy."""

import asyncio
from collections import defaultdict
from pathlib import Path
from statistics import mean

import aiohttp
import click
import yaml
from rigging.auth import CfAccessTokenProvider

from experiments.post_training.instructions233 import client, screen

MODELS = {
    "parent": "open-athena/Marin-Snowball-67B-A2B-v0.2@b6bec6aa5681a117ac511ed92538df652684c877",
    "coldparent": "ih233-workshop-coldparent@2027.01.01.76-step-255",
    "coldmerge": "ih233-workshop-coldmerge@2027.01.01.77-step-255",
    "renewal": "ih233-workshop-renewal@2027.01.01.81-step-255",
    "renewal2": "ih233-workshop-renewal2@2027.01.01.82-step-255",
    "retractions": "ih233-workshop-retractions@2027.01.02.90-step-255",
    "retractions2": "ih233-workshop-retractions2@2027.01.02.91-step-255",
    "decisions": "ih233-workshop-decisions@2027.01.02.88-step-255",
    "decisions2": "ih233-workshop-decisions2@2027.01.02.89-step-255",
    "snowball": "open-athena/Marin-Snowball-67B-A2B-v0.25@e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2",
    "contrast": "ih233-events-contrast@2026.12.31.1-step-23",
    "direct": "ih233-events-direct@2026.12.31.1-step-23",
    "gentle": "ih233-workshop-gentle@2026.12.31.1-step-23",
    "standard": "ih233-workshop-standard@2026.12.31.1-step-23",
    "actions": "ih233-workshop-actions@2026.12.31.37-step-63",
    "short": "ih233-workshop-short@2026.12.31.41-step-31",
    "broad": "ih233-workshop-broad@2026.12.31.42-step-31",
    "permissions": "ih233-workshop-permissions@2027.01.01.44-step-31",
    "prompted": "ih233-workshop-prompted@2027.01.01.45-step-31",
    "grades": "ih233-workshop-grades@2027.01.01.46-step-31",
    "index": "ih233-workshop-index@2027.01.01.48-step-31",
    "dropless": "ih233-workshop-dropless@2027.01.01.49-step-31",
    "repeat": "ih233-workshop-repeat@2027.01.01.50-step-255",
    "average": "ih233-average@2027.01.01.72",
    "variety": "ih233-workshop-variety@2027.01.01.51-step-255",
    "variety2": "ih233-workshop-variety2@2027.01.01.54-step-255",
    "variety3": "ih233-workshop-variety3@2027.01.01.55-step-255",
    "intact": "ih233-workshop-intact@2027.01.01.59-step-255",
    "retained": "ih233-workshop-retained@2027.01.01.60-step-255",
    "crossed": "ih233-workshop-crossed@2027.01.01.61-step-255",
    "linked": "ih233-workshop-linked@2027.01.01.62-step-255",
    "prior": "ih233-workshop-prior@2027.01.01.63-step-255",
    "fields": "ih233-workshop-fields@2027.01.01.66-step-255",
    "fields2": "ih233-workshop-fields2@2027.01.01.67-step-255",
    "fields3": "ih233-workshop-fields3@2027.01.01.68-step-255",
    "records": "ih233-workshop-records@2027.01.01.69-step-255",
    "clauses": "ih233-workshop-clauses@2027.01.01.73-step-255",
    "records2": "ih233-workshop-records2@2027.01.01.70-step-255",
    "clauses2": "ih233-workshop-clauses2@2027.01.01.74-step-255",
    "records3": "ih233-workshop-records3@2027.01.01.71-step-255",
    "clauses3": "ih233-workshop-clauses3@2027.01.01.75-step-255",
    "mixed": "ih233-workshop-mixed@2026.12.31.1-step-23",
    "rehearsal": "ih233-rehearsal@2026.12.31.3-step-25",
    "revision": "ih233-revision@2026.12.31.4-step-25",
    "drafts": "ih233-drafts@2026.12.31.6-step-25",
    "guided": "ih233-guided@2026.12.31.30-step-75",
    "guided2": "ih233-guided@2027.01.01.52-step-75",
    "partial": "ih233-partial@2026.12.31.40-step-75",
    "transcript": "ih233-transcript@2026.12.31.43-step-75",
    "recorded": "ih233-recorded@2027.01.01.47-step-75",
    "static": "ih233-static@2027.01.01.56-step-75",
    "negotiated": "ih233-negotiated@2027.01.01.58-step-75",
    "together": "ih233-together@2027.01.01.64-step-75",
    "spaced": "ih233-spaced@2027.01.01.65-step-75",
    "editions": "ih233-editions@2027.01.01.79-step-75",
    "editions2": "ih233-editions@2027.01.01.83-step-75",
    "qwen": "Qwen/Qwen3.6-35B-A3B@995ad96eacd98c81ed38be0c5b274b04031597b0",
}
CHECKPOINTS = [model for model in MODELS if model not in {"snowball", "parent", "qwen"}]
BUDGET = client.Budget(4096, 12288, 16384)
MAX_PROXY_CONNECTIONS = 40


async def collect(
    tasks: list[client.Task],
    model: client.Binding,
    endpoint: str,
    path: Path,
    workers: int,
    *,
    budget: client.Budget = BUDGET,
) -> dict:
    """Store first answers locally without reasoning traces."""
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    auth = CfAccessTokenProvider(hub)
    connector = aiohttp.TCPConnector(limit_per_host=MAX_PROXY_CONNECTIONS)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=520)) as session:
        transport = client.iris_transport(session, hub, endpoint, auth.get_token)
        # Start the request timeout only when a connection slot is available.
        return await client.run(
            tasks, model, budget, endpoint, path, transport, workers=min(workers, MAX_PROXY_CONNECTIONS)
        )


def report(trials: list[screen.Trial], rows: dict) -> None:
    """Score only a complete panel, including generation limits as failed answers."""
    if len(rows) != len(trials):
        raise ValueError(f"Received {len(rows)} of {len(trials)} expected answers")
    click.echo("prompt skill pairs_pass pairs_total apply keep units total preserve unfinished generated_tokens")
    for prompt in screen.Prompt:
        for skill in [*screen.Skill, None]:
            pairs = defaultdict(dict)
            grades = []
            tokens = []
            for t in trials:
                if t.prompt != prompt or (skill and t.skill != skill):
                    continue
                row = rows[t.task.id]
                if any(value for key, value in row["flags"].items() if key.endswith("budget_exceeded")):
                    raise ValueError(f"Token budget exceeded on {t.task.id}")
                grade = screen.grade(t, row["answer"], row["finish_reason"], row["flags"]["unclosed_think"])
                pairs[t.skill, t.pair][t.changed] = grade.correct
                grades.append(grade)
                tokens.append(row["usage"]["completion_tokens"])
            joint = sum(p[True] and p[False] for p in pairs.values())
            click.echo(
                f"{prompt} {skill or 'all'} {joint} {len(pairs)} "
                f"{sum(p[True] for p in pairs.values())} {sum(p[False] for p in pairs.values())} "
                f"{sum(g.units for g in grades)} {sum(g.total for g in grades)} "
                f"{sum(g.others for g in grades)} {sum(not g.complete for g in grades)} {mean(tokens):.2f}"
            )


@click.command()
@click.argument("model", type=click.Choice(list(MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--size", type=click.IntRange(1, 40), default=40)
@click.option("--workers", type=click.IntRange(1, 96), default=64)
@click.option("--mode", type=click.Choice(["collect", "report", "preview"]), required=True)
def main(model: str, endpoint: str, output: Path, size: int, workers: int, mode: str) -> None:
    """Evaluate a pinned model on a fixed set of development inputs."""
    trials = screen.panel(size)
    tasks = [t.task for t in trials]
    binding = client.Binding(MODELS[model], MODELS[model].split("@")[1])
    if mode == "preview":
        for skill in screen.Skill:
            t = screen.trial(skill, 0, False, screen.Prompt.NATIVE)
            click.echo((t.task.messages, t.separator.join(t.expected)))
        click.echo(f"{len(tasks)} requests")
        return
    if mode == "collect":
        rows = asyncio.run(collect(tasks, binding, endpoint, output, workers))
    else:
        rows = client.load_rows(output, tasks, binding, BUDGET, endpoint)
    report(trials, rows)


if __name__ == "__main__":
    main()
