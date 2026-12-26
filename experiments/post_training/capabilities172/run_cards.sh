#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
if [[ $# -ne 2 || ! $1 =~ ^(history|reminder)$ || ! $2 =~ ^(preview|submit)$ ]]; then
    echo "Usage: run_cards.sh history|reminder preview|submit" >&2
    exit 2
fi
unset HF_TOKEN WANDB_API_KEY
export MARIN_PREFIX=s3://marin-us-east-02a/tmp/ttl=7d/ih172-cards
recipe=experiments.post_training.capabilities172.constraint_sft
uv run --no-sync python -m "$recipe" --preset "$1"
if [[ $2 == preview ]]; then
    exit 0
fi
name=ih172-cards-$1-20261226-1
jobs=$(uv run --no-sync iris --cluster=marin job list --prefix /dlwh/ih172-cards --limit 500)
if grep -Fq "/dlwh/$name" <<<"$jobs" || grep -Eq '[[:space:]](pending|building|running|assigned)[[:space:]]' <<<"$jobs"; then
    echo 'A cards run exists or is active. Check its status.' >&2
    exit 1
fi
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$name" \
    --target-cluster cw-rno2a --priority batch --cpu 4 --memory 16G --disk 25G \
    --enable-extra-resources --extra cpu --max-retries 0 --timeout 43200 \
    --tracking-category sft --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 \
    --description 'Test whether earlier edit permissions change which field update Snowball applies' \
    --exclude '^scratch/' -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- python -m "$recipe" --preset "$1" --run
