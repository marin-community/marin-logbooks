# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-turn constraints for Snowball's two frozen practice headers."""

from .release_meter import END_THINK, START_THINK

THINK = [128000, 128006, 9125, 128007, 26197, 287, 25, 611, 27963, 128009]
DIRECT = [128000, 128006, 9125, 128007, 26197, 287, 25, 611, 2201, 27963, 128009]
STOPS = (128001, 128009)
BLOCK = float("-inf")


def constrain(prompt, output, logits):
    """Restrict only recognized single-turn modes. Leave worker health checks alone."""
    if prompt[: len(THINK)] == THINK:
        if not output:
            logits[:START_THINK] = BLOCK
            logits[START_THINK + 1 :] = BLOCK
            return logits
        if END_THINK not in output:
            logits[START_THINK] = BLOCK
            if len(output) == 1:
                logits[END_THINK] = BLOCK
            for stop in STOPS:
                logits[stop] = BLOCK
            return logits
        if output[-1] == END_THINK:
            for stop in STOPS:
                logits[stop] = BLOCK
    elif prompt[: len(DIRECT)] != DIRECT:
        return logits
    logits[START_THINK] = BLOCK
    logits[END_THINK] = BLOCK
    return logits
