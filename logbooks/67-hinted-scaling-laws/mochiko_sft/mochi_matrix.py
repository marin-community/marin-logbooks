# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score step 400407 on the same completion prompts and sampler as Mochiko d2048."""

import dataclasses
import logging
import subprocess
import sys
from pathlib import Path

from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.model_config import load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference

CATALOG = Path("experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml")
MATRIX = "s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2"


def serving_config():
    model = load_model_config(CATALOG)
    serve = dataclasses.replace(model.serve, max_model_len=8192, max_num_seqs=128)
    model = dataclasses.replace(
        model, serve=serve, tokenizer="scratch_olymp/tokenizer", tokenizer_revision=None, apply_chat_template=False
    )
    return inference_config_for_model(
        model,
        AcceleratorChoice(platform=Platform.GPU, gpu_type="GB200", gpu_count=4),
        env_vars={},
        priority=priority_band_value("batch"),
    )


def main(tag: str, exclude: list[str]) -> None:
    logging.basicConfig(level=logging.INFO)
    with remote_inference(serving_config()) as session:
        session.wait_until_ready()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scratch_olymp.sample",
                "--label",
                "mochi_sft_completion",
                "--urls",
                session.model.endpoint.base_url.rstrip("/").removesuffix("/v1"),
                "--requests",
                f"{MATRIX}/inputs/requests_paper_protocol.json.gz",
                "--out",
                f"{MATRIX}/mochi-sft-400407",
                "--tag",
                f".{tag}",
                "--concurrency",
                "192",
                "--graders",
                "12",
                "--exclude",
                *exclude,
            ],
            check=True,
        )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
