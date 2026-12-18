# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count repair outcomes per family and version from the published rows."""

import argparse
import gzip
import json
import logging
from collections import Counter
from typing import Any

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

FAMILIES = (
    "calibforge",
    "polaris",
    "reasoning_gym",
    "ifeval",
    "stem_mcqa_rima",
    "swe_rebench",
    "if_calendar",
    "taskforge",
    "structural",
)


def rows(version: str, family: str) -> list[dict[str, Any]]:
    names = sorted(
        str(path) for path in common.StoragePath(f"{common.OUTPUT}/repaired/{version}/{family}/*.jsonl.gz").glob()
    )
    out = []
    for name in names:
        with common.StoragePath(name).open("rb") as handle:
            out.extend(json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[stats] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--versions", default="block1,block1b")
    args = parser.parse_args()
    totals: Counter = Counter()
    for version in args.versions.split(","):
        for family in FAMILIES:
            family_rows = rows(version, family)
            if not family_rows:
                continue
            status = Counter()
            retries = Counter()
            for row in family_rows:
                grade = row.get("grade") or {}
                reward = grade.get("reward")
                if row.get("status") == "skipped":
                    status["skipped"] += 1
                elif row.get("status") == "running" and reward == 1.0:
                    status["passed"] += 1
                elif row.get("status") == "running":
                    status["graded_zero" if reward == 0.0 else "graded_partial"] += 1
                else:
                    status[f"no_answer:{row.get('stage')}"] += 1
                retries[str(row.get("retries_used"))] += 1
            logger.info("%s %-16s %s retries=%s", version, family, dict(status), dict(retries))
            totals.update(status)
    logger.info("TOTAL %s", dict(totals))
    tried = sum(value for key, value in totals.items() if not key.startswith("skipped"))
    passed = totals["passed"]
    logger.info("passed=%d tried=%d rate=%.1f%%", passed, tried, 100.0 * passed / max(1, tried))


if __name__ == "__main__":
    main()
