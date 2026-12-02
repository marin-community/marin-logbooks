# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Own one Ray reservation across the sequential save and export actor groups."""

from collections.abc import Iterator
from contextlib import contextmanager

import ray
from ray.util.placement_group import PlacementGroup, placement_group, remove_placement_group


@contextmanager
def checkpoint_placement(bundles: list[dict[str, float]], *, timeout: int) -> Iterator[PlacementGroup]:
    """Reuse a reservation across phases and release it on success or failure."""
    group = placement_group(bundles, strategy="STRICT_SPREAD")
    try:
        ray.get(group.ready(), timeout=timeout)
        yield group
    finally:
        remove_placement_group(group)
