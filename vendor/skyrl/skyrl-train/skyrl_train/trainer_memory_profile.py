"""Warm-state trainer sizing that restores training state before admitting rollouts."""

import random
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from skyrl_train.ftpo import FTPOTargets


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


def sizing_ftpo_targets(response_ids: torch.Tensor, vocabulary_size: int) -> FTPOTargets:
    """Exercise one real FTPO boundary plus a maximal remaining repair span."""
    batch, response = response_ids.shape
    width = min(32, vocabulary_size - 1)
    candidates = torch.zeros((batch, response, width), dtype=torch.long, device=response_ids.device)
    candidates[:, 0] = (
        response_ids[:, :1] + torch.arange(1, width + 1, device=response_ids.device)
    ) % vocabulary_size
    chosen = torch.zeros_like(candidates, dtype=torch.bool)
    chosen[:, 0, : min(20, width)] = True
    repair = torch.ones_like(response_ids, dtype=torch.bool)
    repair[:, 0] = False
    return FTPOTargets(candidates, chosen, torch.zeros((batch, vocabulary_size), device=response_ids.device), repair)


def sizing_replay_routes(
    *, batch_size: int, response_tokens: int, layers: int, topk: int, experts: int, device: torch.device
) -> torch.Tensor:
    """Replay distinct experts with balanced synthetic load; this is not a captured-route qualification."""
    if not 2 <= topk <= experts:
        raise ValueError("Sizing replay requires distinct top-k experts and the unambiguous sentinel convention")
    token = torch.arange(response_tokens, device=device)[:, None, None]
    layer = torch.arange(layers, device=device)[None, :, None]
    rank = torch.arange(topk, device=device)[None, None, :]
    routes = ((token * topk + layer + rank) % experts).unsqueeze(0)
    return routes.expand(batch_size, -1, -1, -1).contiguous()


def cgroup_memory(proc_root: Path = Path("/proc")) -> dict[str, int]:
    """Read the current process's own v2 cgroup, including kernel high-water memory."""
    own = next(
        line.split(":", 2)[2] for line in (proc_root / "self/cgroup").read_text().splitlines() if line.startswith("0::")
    )
    for line in (proc_root / "self/mountinfo").read_text().splitlines():
        mount, filesystem = line.split(" - ", 1)
        if filesystem.split()[0] != "cgroup2":
            continue
        fields = mount.split()
        if own == "/":
            relative = Path(".")
        elif Path(own).is_relative_to(Path(fields[3])):
            relative = Path(own).relative_to(Path(fields[3]))
        else:
            continue
        directory = Path(fields[4]) / relative
        if not (directory / "memory.current").exists():
            continue
        return {
            name: int((directory / filename).read_text())
            for name, filename in (
                ("current_bytes", "memory.current"),
                ("peak_bytes", "memory.peak"),
                ("limit_bytes", "memory.max"),
            )
        }
    raise RuntimeError("Cannot measure the policy container's actual cgroup v2 memory")

