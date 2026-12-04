# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report the one corrected-deadline attempt once the owning launcher exits."""

import json
import os
import select
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
trial = root / "p12757deadline-8529-oracle-1"
record = trial / "record.json"
if not record.exists():
    pid = int(
        subprocess.check_output(
            ["systemctl", "--user", "show", "marin-12757-lighthouse-deadline.service", "-p", "MainPID", "--value"]
        )
    )
    if pid:
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            pass
        else:
            with os.fdopen(fd, "rb") as stream:
                select.select([stream], [], [])
r = json.loads(record.read_bytes())
assert r["instance_id"] == "googlechrome__lighthouse-8529" and r["agent"] == "oracle"
msg = [
    "🤖 **Lighthouse #8529 reference control with the full test allowance**",
    "",
    f"The single 1-vCPU, 4-GiB attempt finished in {r['reserved_elapsed_seconds']/60:.1f} minutes, "
    "including setup and teardown.",
]
if r["graded"]:
    msg.append(f"The packaged grader returned reward **{r['reward']:g}**.")
else:
    msg.append(f"The control ended without a grade. Recorded exception: `{r['exception']}`.")
if r["command_exit"] is not None:
    msg.append(f"The supplied test command exited **{r['command_exit']}**.")
if r["reported"]:
    a, b = r["f2p"]
    c, d = r["p2p"]
    msg.append(f"The reference run passed {a}/{b} listed regression tests and {c}/{d} listed preservation tests.")
msg.extend(["", "The runner confirmed sandbox teardown. The earlier short-deadline runs remain recorded separately."])
body = root / "completion-comment.md"
body.write_text(msg[0] + "\n\n" + " ".join(msg[2:-2]) + "\n\n" + msg[-1] + "\n")
urlfile = root / "completion-comment-url.txt"
if not urlfile.exists():
    url = subprocess.check_output(
        ["gh", "issue", "comment", "12757", "--repo", "marin-community/marin", "--body-file", str(body)], text=True
    ).strip()
    urlfile.write_text(url + "\n")
else:
    url = urlfile.read_text().strip()
comment_id = url.split("issuecomment-")[-1]
comment = json.loads(subprocess.check_output(["gh", "api", "repos/marin-community/marin/issues/comments/" + comment_id]))
assert comment["body"].strip() == body.read_text().strip()
print(url, flush=True)
