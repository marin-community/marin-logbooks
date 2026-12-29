# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Per-node gang bootstrapper for loop-sae v2 activation collection / causal sweep on 4x gb200-4x."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, "/app/logbooks/203-mochi-loop-v2/scripts")
from f1_node_entry import (
    _iface_for_ip,
    _node_rank,
    _num_nodes,
    _own_ip,
    _rendezvous_master_addr,
    _stage_hf_metadata,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--rendezvous-uri", required=True)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--master-port", type=int, default=29500)
    args, extra = parser.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]

    node_rank = _node_rank()
    nnodes = _num_nodes()
    own_ip = _own_ip()
    iface = _iface_for_ip(own_ip)
    if iface and not os.environ.get("GLOO_SOCKET_IFNAME"):
        os.environ["GLOO_SOCKET_IFNAME"] = iface

    meta_dir = Path("/tmp/mochi_sft2_meta")
    _stage_hf_metadata(args.model_source_uri, meta_dir)
    master_addr = _rendezvous_master_addr(args.rendezvous_uri, node_rank, own_ip)
    torchrun = str(Path(sys.executable).parent / "torchrun")
    cmd = [
        torchrun,
        f"--nnodes={nnodes}",
        f"--nproc_per_node={args.gpus_per_node}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={args.master_port}",
        args.script,
        "--model-source-uri",
        args.model_source_uri,
        "--local-metadata-dir",
        str(meta_dir),
        *extra,
    ]
    os.execv(torchrun, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
