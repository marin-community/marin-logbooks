# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Container accounting follows the process's cgroup namespace and mount root."""

from pathlib import Path

import pytest

from experiments.post_training.structure_closure.checkpoint_probe import cgroup_memory


@pytest.mark.parametrize("namespace_root", [False, True])
def test_cgroup_receipt_reads_the_own_container_peak(tmp_path: Path, namespace_root: bool):
    mount = tmp_path / "cgroup"
    target = mount if namespace_root else mount / "pod/worker"
    target.mkdir(parents=True)
    for name, value in (("memory.current", 1700), ("memory.peak", 2300), ("memory.max", 4000)):
        (target / name).write_text(str(value))
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    own = "/" if namespace_root else "/tenant/pod/worker"
    root = "/tenant/pod/worker" if namespace_root else "/tenant"
    (proc / "self/cgroup").write_text(f"0::{own}\n")
    (proc / "self/mountinfo").write_text(f"42 20 0:36 {root} {mount} rw - cgroup2 cgroup rw\n")
    assert cgroup_memory(proc) == {"current_bytes": 1700, "peak_bytes": 2300, "limit_bytes": 4000}
