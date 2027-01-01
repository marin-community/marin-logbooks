# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the frozen Snowball brake-head-only intervention with the archived editor."""

import argparse
import importlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_sources import TOKENIZER, fetch_audit_sources
from mechanism import EAST_CHECKPOINT, MOCHI, RANK_SOURCES
from rigging.filesystem.storage_path import StoragePath


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=(TOKENIZER, EAST_CHECKPOINT), default=TOKENIZER)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    bucket = "/".join(args.checkpoint.split("/")[:3])
    output = args.output.rstrip("/")
    if "IRIS_OUTPUT_DIR" not in os.environ or not output.startswith(
        f"{bucket}/marin/experiments/snowball-v025-followup/"
    ):
        parser.error("Run the editor in the region of the immutable base checkpoint")
    if StoragePath(f"{output}/model.safetensors.index.json").exists():
        raise FileExistsError("Use a fresh output version for each edited checkpoint")
    with TemporaryDirectory(prefix="snowball-static-weights-") as temporary:
        directory = Path(temporary)
        pin = RANK_SOURCES[MOCHI]["step4_edit_checkpoint"]
        fetch_audit_sources(directory, {MOCHI: {"step4_edit_checkpoint": pin}})
        sys.path.insert(0, temporary)
        editor = importlib.import_module("step4_edit_checkpoint")
        sys.argv = [
            str(directory / "step4_edit_checkpoint.py"),
            "--src-s3",
            args.checkpoint,
            "--dst-s3",
            output,
            "--edit-spec-json",
            str(Path(__file__).with_name("arm-c.json")),
        ]
        return editor.main()


if __name__ == "__main__":
    raise SystemExit(main())
