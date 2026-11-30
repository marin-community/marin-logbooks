#!/usr/bin/env bash
set -euo pipefail

device_type=$1
run=$2
seed=$3
output_dir=$4

export JAX_PLATFORMS=tpu,cpu
case "$device_type" in
    'TPU v5 lite'|'TPU v5')
        export LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=50000 --xla_tpu_use_enhanced_launch_barrier=true'
        ;;
    'TPU v6 lite')
        export LIBTPU_INIT_ARGS='--xla_tpu_scoped_vmem_limit_kib=98304 --xla_tpu_use_enhanced_launch_barrier=true'
        ;;
    'TPU v4')
        export LIBTPU_INIT_ARGS=--xla_tpu_use_enhanced_launch_barrier=true
        ;;
    *)
        echo "Unknown TPU device kind: $device_type" >&2
        exit 2
        ;;
esac

implementations=(--implementation upstream --implementation atomic_blr --implementation candidate)
if [[ "$seed" == 1 ]]; then
    implementations=(--implementation candidate --implementation atomic_blr --implementation upstream)
fi

case "$run" in
    smoke)
        grid=(--shape 1,256,1,128 --bt 128 --mb 16 --blr-mb 8 --blr-mb 16 --warmup 1 --repetitions 2)
        ;;
    sweep|sweep-batch8)
        grid=(--shape 8,4096,6,128
              --bt 128 --bt 256 --mb 16 --mb 32 --blr-mb 8 --blr-mb 16 --blr-mb 32
              --warmup 2 --repetitions 20)
        if [[ "$run" == sweep ]]; then
            grid=(--shape 4,4096,6,128 "${grid[@]}")
        fi
        ;;
    confirm)
        grid=(--shape 4,4096,6,128 --shape 8,4096,6,128
              --bt 128 --mb 32 --blr-mb 8 --warmup 2 --repetitions 20)
        ;;
    confirm-v5e|confirm-v5e-batch8)
        batch=4
        if [[ "$run" == confirm-v5e-batch8 ]]; then
            batch=8
        fi
        grid=(--shape "$batch,4096,6,128" --bt 128 --mb 16 --mb 32 --blr-mb 8
              --blr-max-chunks 4 --blr-b3-dot highest --warmup 2 --repetitions 20)
        ;;
    segmented|segmented-highest)
        implementations=(--implementation atomic_blr)
        chunks=8
        if [[ "$device_type" == 'TPU v4' || "$device_type" == 'TPU v5 lite' ]]; then
            chunks=4
        fi
        grid=(--shape 4,4096,6,128 --shape 8,4096,6,128 --bt 128 --blr-mb 8
              --blr-max-chunks "$chunks" --warmup 2 --repetitions 20)
        if [[ "$run" == segmented-highest ]]; then
            grid+=(--blr-b3-dot highest)
        fi
        ;;
    *)
        echo "Unknown run: $run" >&2
        exit 2
        ;;
esac

uv run --frozen --no-dev --package marin-levanter --extra tpu --with atomic-ops==0.2.0 \
    python lib/levanter/scripts/bench/bench_atomic_gdn2.py \
    --reference-device cpu --device-type "$device_type" --seed "$seed" \
    --dtype float32 --dtype bfloat16 "${implementations[@]}" "${grid[@]}" \
    --output "$output_dir/$run-seed$seed.jsonl"
