# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable model, tokenizer and qualification identities; safe in the CPU coordinator."""

MODEL_URI = "s3://marin-us-east-08a/marin/models/mochi-sft/hero-sft-fullab-step393k-v2/step-400407/2af3f828aa-cpu-a1"
MODEL_IDENTITY = "sha256:3879f304fff801ffb9421c21027d39fe50adc7503a60523a85d1d97dfe774f78"
MODEL_MANIFEST_SHA256 = "e3147f9f6d1ecd1b1aca40d9f8bf8a4a73eb161960f86beb5d96d1534c1d58ec"
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
MODEL_LOCAL_PATH = "/tmp/mochi-sc-checkpoint-metadata"
NUM_TASKS = 24
GPUS_PER_TASK = 4
OUTPUT_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/"
