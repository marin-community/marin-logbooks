# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Delete exact killed packed-train-v1 output prefixes and report GB freed + smoke/probe leftovers."""

import argparse
import json
import logging
import tempfile
from pathlib import Path

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

logger = logging.getLogger(__name__)

# Hard-coded exact prefixes from killed /benfeuer/sftscale134-packed-train-v1 (2026.12.17.1).
DELETE_PREFIXES = (
    "s3://marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node/2026.12.17.1/",
    "s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node/2026.12.17.1/",
)

# Read-only audit prefixes (NEVER deleted by this script).
INSPECT_ONLY_PREFIXES = (
    "s3://marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node-smoke/",
    "s3://marin-rno2a/marin/checkpoints/snowball/packed-snowball-speed-probe/",
    "s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/snowball/packed-snowball-262k-16node-smoke/",
    "s3://marin-us-east-08a/tmp/ttl=14d/checkpoints-temp/marin-rno2a/marin/checkpoints/snowball/packed-snowball-speed-probe/",
)


def _prefix_stats(uri: str) -> dict:
    fs, path = fsspec.core.url_to_fs(uri)
    path = path.rstrip("/")
    if not fs.exists(path):
        return {"prefix": uri, "exists": False, "num_files": 0, "total_bytes": 0, "total_gb": 0.0}
    entries = fs.find(path, detail=True)
    files = [info for info in entries.values() if info.get("type") == "file"]
    total_bytes = sum(int(info.get("size", 0)) for info in files)
    return {
        "prefix": uri,
        "exists": True,
        "num_files": len(files),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 3),
    }


def _delete_prefix(uri: str) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    path = path.rstrip("/")
    if fs.exists(path):
        fs.rm(path, recursive=True)


def run_cleanup(delete_prefixes: tuple[str, ...], inspect_prefixes: tuple[str, ...]) -> dict:
    deleted = []
    for uri in delete_prefixes:
        before = _prefix_stats(uri)
        logger.info("BEFORE DELETE %s: %d files, %.3f GiB", uri, before["num_files"], before["total_gb"])
        if before["exists"] and before["num_files"] > 0:
            _delete_prefix(uri)
        after = _prefix_stats(uri)
        logger.info("AFTER  DELETE %s: %d files, %.3f GiB", uri, after["num_files"], after["total_gb"])
        freed_bytes = before["total_bytes"] - after["total_bytes"]
        deleted.append(
            {
                "prefix": uri,
                "before": before,
                "after": after,
                "freed_bytes": freed_bytes,
                "freed_gb": round(freed_bytes / (1024**3), 3),
            }
        )

    leftovers = []
    for uri in inspect_prefixes:
        st = _prefix_stats(uri)
        if st["num_files"] > 0:
            leftovers.append(st)
            logger.info("LEFTOVER (read-only) %s: %d files, %.3f GiB", uri, st["num_files"], st["total_gb"])

    return {
        "deleted": deleted,
        "total_freed_gb": round(sum(d["freed_bytes"] for d in deleted) / (1024**3), 3),
        "leftovers_read_only": leftovers,
    }


def _run_dry_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d1 = root / "del1"
        k1 = root / "keep1"
        (d1 / "sub").mkdir(parents=True)
        k1.mkdir(parents=True)
        (d1 / "sub" / "a.bin").write_bytes(b"x" * 1024)
        (k1 / "b.bin").write_bytes(b"y" * 2048)
        res = run_cleanup((str(d1),), (str(k1),))
        assert res["deleted"][0]["before"]["total_bytes"] == 1024
        assert res["deleted"][0]["after"]["total_bytes"] == 0
        assert res["leftovers_read_only"][0]["total_bytes"] == 2048
        assert (k1 / "b.bin").exists()
        print("LOCAL DRY-RUN OK:", json.dumps(res))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _run_dry_run()
        return
    configure_coreweave_s3()
    report = run_cleanup(DELETE_PREFIXES, INSPECT_ONLY_PREFIXES)
    print("CLEANUP_REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
