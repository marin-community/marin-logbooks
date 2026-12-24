# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cross-check three public allocation ledgers from task start and end clocks.

Run with Python 3.12. Only #29's main cohort has individual clocks in this
check. Do not add these results to the campaigns that already include them.
"""

import json
import math
from datetime import datetime
from urllib.request import urlopen

ROOT = "https://raw.githubusercontent.com/marin-community/marin-logbooks"
SCORE_CENTERING = (
    f"{ROOT}/4885c973e753a4c68012ef12a68f36205d0056d5/logbooks/17-sc-default-study/allocation-campaign-final.json"
)
AGENTX = (
    f"{ROOT}/2ae5ed7be2e979e9ecc08e7aff1de0165e5ed84e/logbooks/"
    "19-hero-agentx-throughput/results/resource-accounting-native-history-20261101-final.json"
)
PROBES = f"{ROOT}/3641d33d551a7408d6404c387610c64be92b701c/logbooks/29-async-probe-cost/final-cohort-allocation.json"
AGENTX_GPUS_PER_HOST = 4


def ledger(url: str) -> dict:
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def utc_seconds(clock: str) -> float:
    moment = datetime.fromisoformat(clock)
    if moment.utcoffset() is None:
        raise ValueError("Missing clock offset")
    return moment.timestamp()


def checked_hours(start: float, finish: float, devices: int, recorded: float) -> float:
    hours = (finish - start) * devices / 3600
    if devices <= 0 or hours < 0 or not math.isclose(hours, recorded, abs_tol=1e-6):
        raise ValueError("Check device count and recorded attempt interval")
    return hours


def main() -> None:
    seen: set[str] = set()
    for label, url, field, total_field in (
        ("#17 H100", SCORE_CENTERING, "tasks", "reconstructed_executed_task_H100_hours"),
        ("#19 GB200", AGENTX, "started_attempts", "all_native_attempt_interval_gpu_hours"),
        ("#29 cohort H100", PROBES, "attempts", "terminal_allocated_H100_hours"),
    ):
        data = ledger(url)
        charges = []
        for job in data["jobs"]:
            for task in job[field]:
                uid = task["attempt_uid"]
                if not uid or uid in seen:
                    raise ValueError("Absent or duplicate attempt UID")
                seen.add(uid)
                if url == SCORE_CENTERING:
                    hours = checked_hours(
                        utc_seconds(task["start_utc"]), utc_seconds(task["end_utc"]), task["gpus"], task["H100_hours"]
                    )
                elif url == AGENTX:
                    hours = checked_hours(
                        task["started_unix"],
                        task["finished_unix"],
                        AGENTX_GPUS_PER_HOST,
                        task["native_attempt_gpu_hours"],
                    )
                else:
                    hours = checked_hours(
                        utc_seconds(task["scheduled"]),
                        task["controller_finished_at_ms"] / 1000,
                        task["gpus"],
                        task["allocated_H100_hours"],
                    )
                charges.append(hours)
        total = math.fsum(charges)
        if not math.isclose(total, data[total_field], abs_tol=1e-5):
            raise ValueError(f"{label} total differs from published hours")
        print(f"{label}  {len(charges)} unique attempts  {total:.6f} accelerator-hours")
    print(f"All scopes  {len(seen)} unique attempts")


if __name__ == "__main__":
    main()
