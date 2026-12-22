#!/usr/bin/env bash
# Run from the Marin worktree. Pass --submit only after checking the original checkpoint directories.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1
seed=$2
length=$3
rate=$4
mode=$5
waves=$6
variant=$7
keep=$8
port=$9
steps=${keep##*,}
depth=${12:-24}
if [[ "$depth" != 24 && ( "$variant" != dense || "$depth" != 48 || "${11:-}" != pooled ) ]]; then
  echo "Only the uniform dense control supports 48 layers" >&2
  exit 2
fi
: "${REPLAY_ROOT:?Set the root of the regional Harrier replay sample}"
: "${MARIN_PREFIX:?Set the regional artifact prefix}"
recipe=$(uv run --no-sync python "$here/recipe.py")
args=(--length "$length" --rate "$rate" --mode "$mode" --waves "$waves" --variant "$variant" --keep-steps "$keep" --steps "$steps" --name "$name" --depth "$depth" --seed "$seed" --recipe "$recipe" --version dev)
args+=(--transport "${11:-original}")
if [[ "${10:-}" != --submit ]]; then
  PYTHONPATH="$PWD:$PWD/lib/levanter/src" uv run --no-sync python "$here/fast.py" "${args[@]}"
  exit
fi
uv run --no-sync iris --cluster=marin job run --no-wait --enable-extra-resources \
  --target-cluster cw-us-east-08a --priority batch --cpu 2 --memory 8GB --disk 32GB \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 --tracking-category pre-training --job-name "$name-coord" \
  --description "Measure $variant at depth $depth and length $length and rate multiplier $rate at d512 for evidence of early MLP collapse during early pretraining" \
  --secret-behavior isolate \
  -e IRIS_PORT_JAX "$port" -e MARIN_PREFIX "$MARIN_PREFIX" -e REPLAY_ROOT "$REPLAY_ROOT" \
  -- python -c "$(cat "$here/fast.py")" "${args[@]}" --run
