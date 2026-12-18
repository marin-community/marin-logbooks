# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Supervise one interruption on the two cached PRs. Never change the first launch's limits."""

import hashlib
import sys
import time

from common import CODE, CONTROL_SECONDS, ROOT, read, save
from supervise import supervise

PAIR_SHA = "4d02e6cf5ba891f0cc67516c3ef09337a8a060290d530adf42e9011c809dc27a"
LABEL = "p12757-recovery-" + PAIR_SHA[:12]
CAP = 2 * 3600


def bounds(created):
    return dict(sha=PAIR_SHA, workers=1, created=created, deadline=created + CAP, seconds=CAP, control_seconds=900)


def verify(root):
    assert root.name == "live-recovery-20261218" and CONTROL_SECONDS == 900
    assert hashlib.sha256((root / "converted.json").read_bytes()).hexdigest() == PAIR_SHA
    assert not any(root.glob("stage-*.json"))
    limits = read(root / "limits.json")
    assert limits == bounds(limits["created"])
    return limits


if __name__ == "__main__":
    path = ROOT / "limits.json"
    if not path.exists():
        assert ROOT.name == "live-recovery-20261218" and not (ROOT / "attempts").exists()
        assert not (ROOT / "supervision.json").exists()
        save(path, bounds(time.time()))
    command = [sys.executable, "-B", str(CODE / "live_controls.py"), "worker"]
    raise SystemExit(supervise(ROOT, command, delays=(30,), admit=verify))
