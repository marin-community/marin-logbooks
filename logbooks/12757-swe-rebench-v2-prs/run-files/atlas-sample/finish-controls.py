# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue the same draw after the first dispatcher releases its attempts."""

import json
import os
import select
import subprocess
import sys
from pathlib import Path

panel = Path(__file__).resolve().parent
root = panel.parents[2]
unit = "marin-12757-expansion-wave1.service"
pid = int(subprocess.check_output(["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"]))
if pid:
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        pass
    else:
        try:
            select.select([fd], [], [])
        finally:
            os.close(fd)

try:
    subprocess.run(["bash", str(panel / "run-controls.sh")], cwd=root, check=True)
finally:
    subprocess.run([sys.executable, "logbooks/12757-swe-rebench-v2-prs/atlas_qualification.py"], cwd=root, check=True)
    counts = json.loads((panel / "qualification.json").read_text())["counts"]
    status = json.loads((panel / "replay/status.json").read_text())
    (panel / "control-checkpoint.json").write_text(json.dumps({"counts": counts, "dispatch": status}, indent=2))
