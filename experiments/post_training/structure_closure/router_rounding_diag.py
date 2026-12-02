# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the registered, no-generation router-logit rounding discriminator."""

import argparse
import json
from pathlib import Path

from finestore.rl.mismatch_probe import ManifestRow
from rigging.filesystem.s3_compat import configure_coreweave_s3
from skyrl_train.mismatch_probe.archive import read_frozen_probe

from experiments.post_training.structure_closure.numerics_diag import ARCHIVE, NUM_TASKS, diagnostic_config

MODULE = "experiments.post_training.structure_closure.router_rounding_diag"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--manifest-json", type=Path)
    args = parser.parse_args()
    configure_coreweave_s3()
    manifest = (
        ManifestRow.model_validate_json(args.manifest_json.read_text())
        if args.manifest_json is not None
        else read_frozen_probe(ARCHIVE).manifest
    )
    cfg = diagnostic_config(args.output_prefix, manifest)
    if args.check_config:
        print(
            json.dumps(
                {
                    "gpus": 8,
                    "phases": 4,
                    "new_generations": 0,
                    "optimizer_updates": 0,
                    "ablation": "router dot FP32→hidden BF16→FP32 before bias and sigmoid",
                }
            )
        )
        return
    from experiments.post_training.structure_closure import (  # noqa: PLC0415 - optional CUDA runtime
        checkpoint_probe_gpu,
        router_rounding_diag_gpu,
    )

    if args.driver:
        router_rounding_diag_gpu.driver(args.output_prefix, cfg)
    else:
        checkpoint_probe_gpu.task(args.output_prefix, module=MODULE, num_tasks=NUM_TASKS)


if __name__ == "__main__":
    main()
