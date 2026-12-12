# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the separate eight-H100 evaluation after a size-sweep fit has succeeded."""

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = "s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge"
TRAINING_SHA256 = "dcd107a2fe46b0c1306188a99945d8ed7092cbff4aa987091740d8729ba7573c"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("2b", "4b"), required=True)
    parser.add_argument("--submit-log", type=Path, required=True)
    args = parser.parse_args()
    code = Path("experiments/post_training/loop_rubric_judge/reward_train.py")
    assert hashlib.sha256(code.read_bytes()).hexdigest() == TRAINING_SHA256
    output = f"{ROOT}/reward-model-scale-v1/{args.size}/fit-v1"
    command = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster",
        "marin",
        "job",
        "run",
        "--target-cluster",
        "cw-rno2a",
        "--no-wait",
        "--job-name",
        f"loop-rubric-judge-rm-scale-eval-{args.size}-v1",
        "--priority",
        "interactive",
        "--gpu",
        "H100x8",
        "--extra",
        "gpu",
        "--cpu",
        "32",
        "--memory",
        "256GB",
        "--disk",
        "192GB",
        "--timeout",
        "43200",
        "--enable-extra-resources",
        "--tracking-category",
        "evaluation",
        "--tracking-gh-issue",
        "https://github.com/marin-community/marin-logbooks/issues/130",
        "--description",
        f"Frozen 27078-example evaluation of the saved Qwen3.5 {args.size} reward model",
        "-e",
        "MARIN_PREFIX",
        "s3://marin-rno2a/marin",
        "-e",
        "MARIN_TEMP_PREFIX",
        "s3://marin-rno2a",
        "--",
        "python",
        "-m",
        "experiments.post_training.loop_rubric_judge.reward_runtime",
        "--processes",
        "8",
        "evaluate",
        "--initial-weights",
        output + "/model",
        "--output",
        output,
        "--catalog",
        ROOT + "/reward-model-v1/bootstrap-catalog.json",
        "--seed",
        "17",
        "--sharding",
        "ddp",
        "--training-receipt",
        output + "/TRAINING.json",
        "--training-code-sha256",
        TRAINING_SHA256,
    ]
    with args.submit_log.open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
