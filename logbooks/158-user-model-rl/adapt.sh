#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Run from the archive root with a private pilot directory and a unique run name.
set -euo pipefail
umask 077
dir=logbooks/158-user-model-rl
run=${2:?provide a unique run name}
[[ "$run" =~ ^user158-[a-z0-9-]+$ ]]
work=$(mktemp -d)
pilot=${1:?provide a pilot directory}
if [[ $# == 3 ]]; then
    uv run python "$dir/agent_data.py" --pilot "$pilot" --answers "$3" --output "$work/examples.gz"
    description='Warm-start Qwen3-32B on paired clarification and direct answers'
else
    uv run python "$dir/clarification_data.py" --pilot "$pilot" --output "$work/examples.gz"
    description='Adapt UserLM-8b on masked user replies and paired clarification preferences'
fi
sha256sum "$work/examples.gz"
cp "$dir/train_userlm.py" "$work/"
mkdir "$work/config"
cp config/coreweave.yaml config/marin.yaml "$work/config/"
root=$PWD
cd "$work"
env -u HF_TOKEN -u WANDB_API_KEY uv run --project "$root" iris --config "$root/lib/iris/config/marin.yaml" job run \
    --target-cluster cw-rno2a --no-wait --no-sync --secret-behavior isolate --include examples.gz \
    --job-name "$run" --enable-extra-resources --gpu H100x1 --cpu 12 --memory 144GB --disk 240GB \
    --timeout 2700 --max-retries 0 --tracking-category sft \
    --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/158 \
    --description "$description" \
    -- uv run --no-project --python 3.12 --script train_userlm.py examples.gz "$run"
