# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
from pathlib import Path

from replay_exact_a import PANEL, execute

root = Path(__file__).resolve().parent
(item,) = (
    r
    for r in json.loads((PANEL / "manifest.json").read_bytes())["sample"]
    if r["instance_id"] == "googlechrome__lighthouse-8529"
)
logging.basicConfig(level=logging.WARNING)
life = logging.getLogger("shellbox.backends.daytona.lifecycle")
life.setLevel(logging.INFO)
life.propagate = False
asyncio.run(execute((item, "one", 1, "oracle", "deadline"), root=root))
