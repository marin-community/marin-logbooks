# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Version a shop panel with trusted prior-turn evidence checks and category-aware tag grading."""

import argparse
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.office.shop import INTERFACE, Check, ReviewRule, ShopProvider
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import desk_catalog
from experiments.post_training.festival.corpus import state_task


def reviewed_task(task: TaskSpec, *, invalid_through: dict[Check, int] | None = None) -> TaskSpec:
    """Upgrade a shop task whose standing instructions require review before changes.

    For resumed tasks, specify which observations the concurrent event invalidates
    and the last historical turn. Plain tasks have no inherited turns.
    """
    source = task.environment_requirements.tool_providers["festival"]
    event = task.context.events[0]
    if source.action_interface != INTERFACE or not isinstance(event, TextMessage) or event.role != "system":
        raise ValueError("Expected a shop task with standing instructions")
    if not isinstance(source.initial_state, dict):
        raise ValueError("Invalid shop configuration")
    expected = task.grader.parameters["expected"]
    if not isinstance(expected, dict) or "missing_checks" in expected or "review" in source.initial_state:
        raise ValueError("Expected original shop outcomes")
    (ticket,) = {key for table, key, field, _ in expected["edits"] if table == "tickets" and field == "status"}
    rule = ReviewRule(review_ticket=ticket, invalid_through=invalid_through or {})
    initial = dict(source.initial_state, review=rule.model_dump(mode="json"))
    upgraded = state_task(
        task.id,
        event.content,
        INTERFACE,
        ShopProvider(),
        initial,
        dict(expected, missing_checks=[]),
        task.labels,
        dataset="shop",
        version="shop-review-v2",
    )
    if task.interaction_tools != upgraded.interaction_tools:
        raise ValueError("Changing the grader would change the tool menu")
    return task.model_copy(
        update=dict(
            environment_requirements=upgraded.environment_requirements,
            grader=upgraded.grader,
            source=task.source.model_copy(update={"importer_revision": upgraded.source.importer_revision}),
        )
    )


def build(archive: Path, digest: str, output: Path):
    """Write a standalone panel with unchanged prompts, tool schemas, and splits."""
    tasks = desk_catalog(archive, digest)
    table = pa.table({"task_spec": [reviewed_task(t).model_dump_json() for t in tasks.values()]})
    with output.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd", row_group_size=20)
    assert pq.read_table(output).equals(table)
    print(len(tasks), sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    build(**vars(parser.parse_args()))
