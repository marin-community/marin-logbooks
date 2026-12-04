# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Execute one approved DATA control with a shared wall-clock deadline and ownership log."""

import argparse
import asyncio
import fcntl
import json
import logging
import os
import time

from harbor.host_capabilities import host_capabilities_from_environment
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial
from prepare_control import HERE, OUT, prepare
from shellbox.backends.daytona.connection import DEFAULT_DAYTONA_API_URL

BUDGET_SECONDS = 4 * 3600
TEARDOWN_RESERVE = 180


async def run(config_path, deadline, *, sandbox_ttl_minutes=None, attempt_limit=1200):
    data = json.loads(config_path.read_text())
    seconds = min(attempt_limit, int(deadline - time.time() - TEARDOWN_RESERVE))
    if seconds < 60:
        raise ValueError("The approved allocation window is exhausted")
    if sandbox_ttl_minutes is not None:
        data["environment"]["kwargs"]["ttl_minutes"] = sandbox_ttl_minutes
    data["trial_attempt_timeout_sec"] = seconds
    config_path.write_text(json.dumps(data, indent=2) + "\n")
    config = TrialConfig.model_validate(data)
    host = host_capabilities_from_environment(
        {
            "DAYTONA_API_KEY": os.environ["DAYTONA_DATA_API_KEY"],
            "DAYTONA_TARGET": "us",
            "DAYTONA_API_URL": DEFAULT_DAYTONA_API_URL,
        },
        model_authentication={},
    )
    trial = await Trial.create(config, host_capabilities=host)
    result = await asyncio.wait_for(trial.run(), timeout=seconds + 90)
    print(
        json.dumps(
            {
                "trial": config.trial_name,
                "reward": result.verifier_result.rewards if result.verifier_result else None,
                "exception": result.exception_info.exception_type if result.exception_info else None,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance")
    parser.add_argument("agent", choices=["nop", "oracle"])
    parser.add_argument("repeat", type=int, choices=[1, 2])
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--scipy-repair", action="store_true")
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    root = OUT / "replay"
    root.mkdir(exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clock = root / "started"
        if not clock.exists():
            clock.write_text(str(time.time()))
        deadline = float(clock.read_text()) + BUDGET_SECONDS
        sample = {r["instance_id"]: r for r in json.loads((HERE / "pilot.json").read_text())["sample"]}
        if args.extension:
            samples = json.loads((HERE / "three-repo-extension.json").read_text())["sample"]
            item = next(r for rs in samples.values() for r in rs if r["instance_id"] == args.instance)
            base = OUT / "extension"
            repo = item["repository"].split("/")[1]
            cfg = prepare(
                base / "replay" / f"attempt-{args.attempt}",
                item,
                args.agent,
                args.repeat,
                spec_dir=base / "specs",
                suffix="-" + repo,
            )
        elif args.scipy_repair:
            base = OUT / "scipy-repair"
            cfg = prepare(
                base / f"attempt-{args.attempt}",
                sample[args.instance],
                args.agent,
                args.repeat,
                spec_dir=base / "specs",
                suffix="s",
            )
        else:
            cfg = prepare(root / f"attempt-{args.attempt}", sample[args.instance], args.agent, args.repeat)
        logging.basicConfig(level=logging.WARNING)
        logger = logging.getLogger("shellbox.backends.daytona.lifecycle")
        logger.setLevel(logging.INFO)
        ledger = logging.FileHandler(cfg.parent / "lifecycle.log")
        ledger.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(ledger)
        asyncio.run(run(cfg, deadline))
