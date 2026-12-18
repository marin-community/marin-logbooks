# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload collected rollout files to object storage from an in-region Iris task.

The task workspace carries the gzipped trajectories; this script writes them to
the configured S3 prefix so no object-storage traffic originates on the laptop.
"""

import argparse
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--s3", required=True)
    args = parser.parse_args()
    base = StoragePath(args.s3)
    uploaded = 0
    for path in sorted(args.local.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(args.local)
        destination = base / relative.as_posix()
        destination.upload_from(str(path))
        print(f"{path} -> {destination}", flush=True)
        uploaded += 1
    print(f"uploaded {uploaded} files", flush=True)


if __name__ == "__main__":
    main()
