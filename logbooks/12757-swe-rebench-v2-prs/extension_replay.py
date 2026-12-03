# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Interleave frozen PRs across repositories and keep at most one DATA sandbox alive."""

import json
import subprocess
import sys
from itertools import chain

from inventory import HERE, OUT
from read_control import evidence
from replay_panel import complete


def panel():
    samples = json.loads((HERE / "three-repo-extension.json").read_text())["sample"]
    root = OUT / "extension" / "replay" / "attempt-1"
    root.mkdir(parents=True, exist_ok=True)
    for row in chain.from_iterable(zip(*samples.values(), strict=True)):
        key = row["instance_id"]
        repo = row["repository"].split("/")[1]
        for i in (1, 2):
            for role in ("nop", "oracle"):
                name = f"p12757-{repo}-{key.rsplit('-', 1)[1]}-{role}-{i}"
                trial = root / name
                if not trial.exists():
                    if any(not complete(d) for d in root.iterdir() if d.is_dir()):
                        raise RuntimeError("A previous sandbox needs reconciliation")
                    subprocess.run(
                        [sys.executable, str(HERE / "run_control.py"), key, role, str(i), "--extension"], check=True
                    )
                if not complete(trial):
                    raise RuntimeError(f"Unconfirmed sandbox release: {name}")
                result = evidence(trial / "results" / name, key, role)
                (trial / "observations.json").write_text(json.dumps(result, indent=2) + "\n")
                print(name, result["outcome"], result["reward"], flush=True)
                if result["exception"]:
                    raise RuntimeError(f"Inspect infrastructure result for {name}")


if __name__ == "__main__":
    panel()
