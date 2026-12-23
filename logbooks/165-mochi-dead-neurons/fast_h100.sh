#!/usr/bin/env bash
# Pass the allocated H100 cluster after --submit. Historical runs default to Reno.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=$1
seed=$2
variant=$3
steps=$4
port=$5
gpus=${6:-4}
submit=${7:-}
cluster=${8:-cw-rno2a}
case "$cluster" in
  cw-us-west-01a|cw-us-east-02a|cw-rno2a) ;;
  *) echo "Unsupported H100 cluster: $cluster" >&2; exit 2 ;;
esac

if [[ "$name" != mdh-* ]]; then
  echo "Refusing non-mdh job name: $name" >&2
  exit 1
fi
if [[ -z "${IRIS_USER:-}" ]]; then
  echo "Set IRIS_USER explicitly before launch" >&2
  exit 1
fi

: "${REPLAY_ROOT:?Set the root of the Harrier replay sample}"
: "${MARIN_PREFIX:?Set the artifact prefix (for Paloma eval and mdh JSON summaries)}"
: "${LADDER_CONFIG:?Set LADDER_CONFIG to d512-H100-config.json}"

mode=host
if [[ "$variant" == dense* ]]; then
  mode=device
fi

recipe=$(uv run --no-sync python "$here/recipe.py")
args=(
  --length 4096
  --rate 1
  --mode "$mode"
  --waves 3
  --variant "$variant"
  --keep-steps "$steps"
  --steps "$steps"
  --name "$name"
  --depth 24
  --seed "$seed"
  --recipe "$recipe"
  --version dev
  --transport ring
  --device h100
  --gpus "$gpus"
)

if [[ "$submit" != --submit ]]; then
  PYTHONPATH="$PWD:$PWD/lib/levanter/src" uv run --no-sync python "$here/fast.py" "${args[@]}"
  exit
fi

uv run --no-sync iris --cluster=marin job run --no-wait --enable-extra-resources \
  --exclude '^logbooks/.*[.]html$' \
  --target-cluster "$cluster" --priority batch --cpu 2 --memory 8GB --disk 32GB \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/165 \
  --tracking-category pre-training \
  --job-name "$name-coord" \
  --description "H100 dropless parity/replication ($variant s$seed, ${gpus}xH100, $steps steps) at d512/24L for #165" \
  --secret-behavior isolate \
  -e IRIS_PORT_JAX "$port" \
  -e MARIN_PREFIX "$MARIN_PREFIX" \
  -e REPLAY_ROOT "$REPLAY_ROOT" \
  -- python -c "$(cat "$here/fast.py")" "${args[@]}" --run
