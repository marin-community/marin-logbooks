# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Constants for the 213-PR qualification preflight only."""

import hashlib
import json
import os
import time
from pathlib import Path

if not __debug__:
    raise RuntimeError("The preflight requires Python assertions.")

ROOT = Path(os.environ["ROOT"])
CODE = Path(__file__).resolve().parent
DRAW_SHA = "6f63a9e0b42f2a025c1fac182bf2e845e4e87f30776ad3d26a8ceecbd551cd47"
LABEL = "p12757-preflight-" + DRAW_SHA[:10]
MISSING = {"parse_log_cpp", "parse_log_sbt", "parse_log_ocaml_v3"}
BUDGET = 100 * 3600
CONCURRENCY = 24
CONTROL_SECONDS = 15 * 60
# A cancelled control may outlive the client. Retain the original TTL plus cleanup margin.
RESERVE = 2100


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def manifest():
    raw = (ROOT / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DRAW_SHA:
        raise ValueError("Wrong cohort")
    return json.loads(raw)


def stage_limits():
    file = ROOT / "limits.json"
    if not file.exists():
        if (ROOT / "attempts").exists() or any(ROOT.glob("stage-*.json")):
            raise ValueError("Missing original limits")
        now = time.time()
        save(
            file,
            dict(
                sha=DRAW_SHA,
                created=now,
                deadline=now + 8 * 3600,
                seconds=BUDGET,
                workers=CONCURRENCY,
                control_seconds=CONTROL_SECONDS,
            ),
        )
    return admission()


def admission(root=ROOT):
    bounds = read(root / "limits.json")
    if (
        bounds["sha"] != DRAW_SHA
        or bounds.get("control_seconds") != CONTROL_SECONDS
        or bounds["workers"] > CONCURRENCY
        or bounds["seconds"] > BUDGET
        or bounds["deadline"] > bounds["created"] + 8 * 3600
    ):
        raise ValueError("Invalid limits")
    return bounds
