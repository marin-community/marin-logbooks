# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read monthly provisioned slice-hours from Figure 4 of Cluster Scheduling with Iris."""

import datetime as dt
import hashlib
import sys
from pathlib import Path

from PIL import Image

path = Path(sys.argv[1])
assert (
    hashlib.sha256(path.read_bytes()).hexdigest() == "e1148b0133085cfed51569c8f37e3d16e64f32e374fff592be3cdfd32ea650bb"
)
im = Image.open(path).convert("RGB")
start = dt.date(2026, 1, 1)
for month in range(1, 6):
    totals = []
    for base in (592, 1160):
        first = (dt.date(2026, month, 1) - start).days
        stop = (dt.date(2026, month + 1, 1) - start).days
        total = 0
        for day in range(first, stop):
            # Jan 1 and June 1 are 151 daily ticks apart. Exclude the y-axis itself.
            x = max(202, round(200 + day * (1806.5 - 200) / 151))
            # Both panels have 400 slices over 415 pixels. Ignore grid and legend.
            y0 = base - (445 if x < 1100 else 476)
            for y in range(y0, base):
                rgb = im.getpixel((x, y))
                if min(rgb) < 190:
                    total += (base - y) * 400 / 415 * 24
                    break
            else:
                raise ValueError(day)
        totals.append(total)
    print(month, *(round(t) for t in totals), round(sum(totals) / 2 / (stop - first) / 24, 1))
