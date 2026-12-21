# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
import zlib
from pathlib import Path

raw = json.loads(Path(os.environ["LADDER_CONFIG"]).read_text())
recipe = {"data": raw["data"]}
print(base64.b64encode(zlib.compress(json.dumps(recipe).encode())).decode())
