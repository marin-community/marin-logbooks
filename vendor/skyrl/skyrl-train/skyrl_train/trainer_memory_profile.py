"""Warm-state trainer sizing that restores training state before admitting rollouts."""

import random
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch


class Stateful(Protocol):
    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> Any: ...


@contextmanager
def preserve_training_state(
    objects: Sequence[Stateful], *, optimizer_parameters: Sequence[torch.Tensor], cuda_devices: list[int]
) -> Iterator[None]:
    """Restore model/optimizer/scheduler and process RNG state after a sizing attempt.

    Snapshots live on local disk; serialization stages one storage at a time and
    mmap restoration avoids holding another complete model/optimizer in RAM.
    Distributed RNG trackers must be preserved by the strategy alongside this process-local state.
    """
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    with tempfile.TemporaryDirectory(prefix="trainer-sizing-state-") as directory:
        paths = [Path(directory) / f"state-{index}.pt" for index in range(len(objects))]
        for obj, path in zip(objects, paths, strict=True):
            torch.save(obj.state_dict(), path)
        # DistributedOptimizer.state_dict() omits master parameters. Serialize the
        # supplied shards directly rather than retaining another CPU clone of each.
        master_path = Path(directory) / "masters.pt"
        torch.save([parameter.detach() for parameter in optimizer_parameters], master_path)
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                try:
                    yield
                finally:
                    masters = torch.load(master_path, mmap=True, map_location="cpu", weights_only=False)
                    with torch.no_grad():
                        for parameter, original in zip(optimizer_parameters, masters, strict=True):
                            parameter.copy_(original)
                    del masters
                    for obj, path in zip(objects, paths, strict=True):
                        state = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
                        obj.load_state_dict(state)
                        del state
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)


def warm_state_profile(
    valid_token_counts: Sequence[int],
    *,
    step: Callable[[int], None],
    measure: Callable[[int, Callable[[], None], bool], dict],
) -> list[dict]:
    """Initialize the optimizer once, then measure an optimizer-inclusive step for each token count."""
    if not valid_token_counts:
        raise ValueError("Trainer memory profile requires at least one token count")
    smallest = min(valid_token_counts)
    reports = [measure(smallest, lambda: step(smallest), False)]
    reports.extend(measure(tokens, lambda tokens=tokens: step(tokens), True) for tokens in valid_token_counts)
    return reports
