# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the reserved instruction panel after model and prompt selection."""

import asyncio
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, compare, screen


@click.command()
@click.argument("key", type=click.Path(path_type=Path, exists=True))
@click.argument("model", type=click.Choice(["snowball", *collect.CHECKPOINTS]))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--prompt", type=click.Choice([prompt.value for prompt in compare.COMMITMENTS]), required=True)
@click.option("--presentation", type=click.Choice([v.value for v in compare.Presentation]), required=True)
def main(key: Path, model: str, endpoint: str, output: Path, prompt: str, presentation: str) -> None:
    cases = compare.verified_cases(key, screen.Prompt(prompt), compare.Presentation(presentation))
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    rows = asyncio.run(collect.collect([c.task for c in cases], binding, endpoint, output, 64))
    click.echo(f"Completed {len(compare.problems(cases, rows))} problems with both branches and plain controls")


if __name__ == "__main__":
    main()
