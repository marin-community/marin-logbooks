# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross both Snowball initializers with the v0.25 generation configuration on practice."""

from marin.evaluation.runner import EvaluationBatch

from . import release_practice

GENERATION_CONFIG_SHA = "10d646e33c42199e505a7c83177409ba678a3052a47d00f498dd73e596bcfd7e"


def request_options(item: dict, index: int) -> dict:
    """Hold the matched prompts, reasoning modes, seeds and caps fixed."""
    return {**release_practice.request_options(item, index), "temperature": 0.6, "top_p": 0.95}


def run(batch: EvaluationBatch, items: list[dict], destination: str) -> None:
    """Use the v0.25 server stop IDs and explicit request sampling settings."""
    size = release_practice.ITEMS
    if [row["family"] for row in items] != ["algebra"] * size + ["gsm"] * size:
        raise ValueError("Wrong practice order or size")
    if any(set(row) != {"question", "family"} for row in items) or len({row["question"] for row in items}) != len(items):
        raise ValueError("Duplicate or unexpected practice input")
    options = [request_options(item, i) for i, item in enumerate(items)]
    release_practice.collect_groups(batch, options, destination, {"algebra": size, "gsm": size})
