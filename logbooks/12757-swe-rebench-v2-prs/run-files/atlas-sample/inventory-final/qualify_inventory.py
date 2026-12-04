# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import tarfile
from pathlib import Path

from export_atlas_inputs import main as export
from inventory_atlas_sample import build_inventory
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

configure_coreweave_s3()
prefix = StoragePath(os.environ["SUPPLEMENT_OUTPUT_ROOT"].rstrip("/"))
with (prefix / "qualified-specs-v1.tar").open("rb") as stream:
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        archive.extractall(Path.cwd(), filter="data")
target = Path("/tmp/qualified-inputs.jsonl.gz")
sys.argv = ["export_atlas_inputs", str(target)]
export()
with target.open("rb") as reader, (prefix / "qualified-inputs-v1.jsonl.gz").open("wb") as writer:
    import shutil

    shutil.copyfileobj(reader, writer)
build_inventory(str(target), str(prefix / "inventory-v1"))
