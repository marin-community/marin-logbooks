# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract CoreWeave inventory and covered-time averages from weekly reports."""

import collections
import re
from pathlib import Path

DURATION = re.compile(r'title="CoreWeave GPU capacity over (\d+)h,([^"]+)"')
CLUSTER = re.compile(
    r": (\d+) (H100|GB200) = [\d.e+]+ FLOPs"
    r"(?:, tensor-active (\d+)%, util (\d+)%, telemetry coverage (\d+)%)?\."
)


def main() -> None:
    totals = collections.defaultdict(collections.Counter)
    reports = sorted((Path.home() / ".cache/marin/summaries").glob("summary-2026-*.html"))
    for path in reports:
        if not "2026-09-07" <= path.stem[8:18] <= "2026-11-30":
            continue
        match = DURATION.search(path.read_text())
        assert match, path
        hours = int(match[1])
        clusters = CLUSTER.findall(match[2])
        assert len(clusters) == 3, path
        for count, gpu, tensor, util, coverage in clusters:
            print(path.stem[8:18], hours, count, gpu, tensor, util, coverage)
            data = totals[gpu]
            capacity = hours * int(count)
            data["listed"] += capacity
            if coverage:
                covered = capacity * float(coverage) / 100
                data["observed"] += covered
                data["tensor"] += covered * float(tensor) / 100
                data["util"] += covered * float(util) / 100
    for gpu, data in totals.items():
        print(
            gpu,
            data["listed"],
            data["observed"],
            data["observed"] / data["listed"],
            data["tensor"] / data["observed"],
            data["util"] / data["observed"],
        )


if __name__ == "__main__":
    main()
