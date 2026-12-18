# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit trace-repair batch jobs: one Iris job per chunk of a family's block slice."""

import argparse
import subprocess

CHUNK = 25
CLUSTER = "marin"
TARGET = "cw-rno2a"


def submit(
    family: str, offset: int, limit: int, version: str, retries: int, workers: int, extra: tuple[str, ...]
) -> None:
    name = f"bigmochi-trace-repair-{version}-{family}-{offset}"
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        f"--cluster={CLUSTER}",
        "job",
        "run",
        "--no-wait",
        f"--target-cluster={TARGET}",
        "--priority",
        "interactive",
        "--cpu",
        "4",
        "--memory",
        "16GB",
        "--disk",
        "64GB",
        "--enable-extra-resources",
        "--secret-behavior",
        "isolate",
        "--tracking-category",
        "evaluation",
        f"--job-name={name}",
        f"--description=Trace repair {family} offset {offset}",
    ]
    for item in extra:
        command.append(item)
    command.extend(
        [
            "--",
            "python",
            "-m",
            "experiments.bigmochi_trace_repair.run",
            "--family",
            family,
            "--offset",
            str(offset),
            "--limit",
            str(limit),
            "--version",
            version,
            "--retries",
            str(retries),
            "--workers",
            str(workers),
        ]
    )
    subprocess.run(command, check=True)
    print(f"submitted {name} {offset}+{limit}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--version", default="block1")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("--chunk", type=int, default=CHUNK)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    offset = args.start
    while offset < args.total:
        limit = min(args.chunk, args.total - offset)
        submit(args.family, offset, limit, args.version, args.retries, args.workers, tuple(args.extra))
        offset += args.chunk


if __name__ == "__main__":
    main()
