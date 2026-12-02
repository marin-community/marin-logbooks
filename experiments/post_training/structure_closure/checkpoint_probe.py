# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check or run the registered full-policy save/export gate."""

import argparse
import json
from pathlib import Path

from cloud.iris.role_plan import derive_num_nodes, derive_policy_export_role_plan
from omegaconf import OmegaConf

from experiments.post_training.structure_closure.checkpoint_probe_config import probe_config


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--driver", action="store_true")
    args = parser.parse_args()
    cfg = probe_config(args.output_prefix)
    plan = derive_policy_export_role_plan(OmegaConf.to_container(cfg, resolve=True))
    if derive_num_nodes(plan) != 24:
        raise ValueError("Checkpoint probe must claim exactly24 four-GPU policy nodes")
    if args.check_config:
        print(json.dumps({"cpu_construction": "passed", "nodes": 24, "gpus_per_node": 4, "training_qualified": False}))
        return
    # The execution path needs CUDA/Megatron; the construction gate runs in the CPU profile.
    from experiments.post_training.structure_closure import checkpoint_probe_gpu  # noqa: PLC0415 - optional CUDA runtime

    if args.driver:
        checkpoint_probe_gpu.driver(args.output_prefix)
    else:
        checkpoint_probe_gpu.task(args.output_prefix)


if __name__ == "__main__":
    main()
