"""Export one Mochiko SFT checkpoint to HF format for serving (scratch).

Usage: python -m scratch_olymp.export_sft <size> <checkpoint s3 path> <destination s3 path> <source revision>
The model config is the Mochiko SFT stage's, from experiments.grug.moe_hero_ep.mochiko on this checkout.
"""

import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from marin.execution.build_context import BuildContext, VersionCodex, build_context
from marin.execution.lazy import StepContext
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug.moe_hero_ep.mochiko import mochiko_stages
from experiments.grug.moe_hero_ep.ops.export_cpu import CpuExportConfig, export
from experiments.grug.moe_hero_ep.ops.upload_hf import write_tokenizer_metadata
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI

GIB = 1024**3


def main() -> None:
    size, checkpoint, destination, source_revision = sys.argv[1:5]
    configure_coreweave_s3()
    configure_logging(logging.INFO)
    # The SFT stage defers its version; any value resolves the handle, and only the model config is read from it.
    with build_context(BuildContext(versions=VersionCodex(default="2026.12.16"))):
        handle = mochiko_stages(size)[-1]
        config = handle.build_config(StepContext.for_fingerprint(handle.runtime_args.keys(), handle.deps))
    metadata_digest = digest(json.loads((StoragePath(checkpoint) / "metadata.json").read_text()))
    target = StoragePath(destination)
    with TemporaryDirectory() as directory:
        metadata = Path(directory)
        generation_config = write_tokenizer_metadata(metadata, repo_id=MOCHI_TOKENIZER_URI, revision=MOCHI_TOKENIZER_REVISION)
        export(
            CpuExportConfig(
                checkpoint=checkpoint,
                metadata_digest=metadata_digest,
                model=config.model,
                destination=destination,
                source_revision=source_revision,
                generation_config=generation_config,
                read_host_budget_bytes=40 * GIB,
                export_host_budget_bytes=16 * GIB,
            ),
            accept_completed=True,
        )
        # Tokenizer files and generation config sit beside the weights, as in the Mochi SFT export.
        for path in metadata.rglob("*"):
            relative = path.relative_to(metadata)
            if path.is_file() and ".cache" not in relative.parts:
                (target / relative.as_posix()).upload_from(str(path))
    print(f"EXPORTED {size} {checkpoint} -> {destination}", flush=True)


if __name__ == "__main__":
    main()
