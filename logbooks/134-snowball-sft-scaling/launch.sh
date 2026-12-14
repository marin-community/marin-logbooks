#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Register the exact root name and resources with the coordinator before each invocation.
set -euo pipefail

stage=${1:?stage: prepare|import|tokenize|smoke|train|train-series|export|export-cpu|evaluate|analyze|metadata-shared|metadata-isolated|daytona-declarative}
traces=${2:-1000}
lane=logbooks/134-snowball-sft-scaling
prefix=s3://marin-rno2a/marin/experiments/sftscale134
common=(--cluster=marin job run --target-cluster cw-rno2a --priority interactive --timeout 0 --no-wait
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/134
  --secret HF_TOKEN secret:HF_READ_TOKEN --enable-extra-resources -e PYTHONPATH .)

case "$stage" in
  prepare)
    uv run iris "${common[@]}" --job-name sftscale134-prepare-v3 --tracking-category data-processing \
      --description 'Stage pinned inputs and construct nested OT-Agent subsets in Reno' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu \
      -- python "$lane/prepare.py" --root "$prefix/inputs-v1"
    ;;
  import)
    uv run iris "${common[@]}" --job-name sftscale134-import-v1 --tracking-category data-processing \
      --description 'Import the pinned 10/05 base; verify all HF tensors after native restore' \
      --gpu H100x8 --cpu 32 --memory 128GB --disk 32GB --extra gpu \
      -- python -m experiments.post_training.sft_scaling import
    ;;
  train-series)
    uv run iris "${common[@]}" --job-name sftscale134-train-series-v1 --tracking-category sft \
      --description 'Run all five fixed Snowball SFT arms sequentially, at most 128 H100' \
      --cpu 2 --memory 4GB --disk 8GB --extra cpu \
      -e MARIN_PREFIX "$prefix" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python -m experiments.post_training.sft_scaling train-series
    ;;
  tokenize|smoke|train)
    launch_version=v1
    if [[ "$stage" == smoke ]]; then launch_version=v4; fi
    uv run iris "${common[@]}" --job-name "sftscale134-$stage-n$traces-$launch_version" --tracking-category sft \
      --description "Snowball #134 $stage, $traces nested traces, archived Exp1 settings" \
      --cpu 2 --memory 4GB --disk 8GB --extra cpu \
      -e MARIN_PREFIX "$prefix" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python -m experiments.post_training.sft_scaling "$stage" --traces "$traces"
    ;;
  export)
    source_revision=${3:?full published source commit SHA}
    steps=$(( (traces + 199) / 200 ))
    uv run iris "${common[@]}" --job-name "sftscale134-export-n$traces-v1" --tracking-category data-processing \
      --description "Export the permanent Snowball #134 n$traces endpoint" \
      --gpu H100x8 --cpu 32 --memory 128GB --disk 32GB --extra gpu \
      -- python -m experiments.post_training.sft_scaling export \
      --checkpoint "$prefix/runs-v1/sftscale134-n$traces/checkpoints/step-$steps" \
      --source-revision "$source_revision" --destination "$prefix/exports/n$traces-v1/hf"
    ;;
  export-cpu)
    source_revision=${3:?full published source commit SHA}
    steps=$(( (traces + 199) / 200 ))
    uv run iris "${common[@]}" --job-name "sftscale134-export-cpu-n$traces-v2" --tracking-category data-processing \
      --description "Export the permanent Snowball #134 n$traces endpoint on a 512 GiB CPU task" \
      --cpu 32 --memory 512GB --disk 32GB --extra cpu -e JAX_PLATFORMS cpu \
      -- python -m experiments.post_training.sft_scaling export \
      --checkpoint "$prefix/runs-v1/sftscale134-n$traces/checkpoints/step-$steps" \
      --source-revision "$source_revision" --destination "$prefix/exports/n$traces-v1/hf"
    ;;
  evaluate)
    uv run iris "${common[@]}" --job-name "sftscale134-eval-n$traces-v7" --tracking-category evaluation \
      --description "Snowball #134 n$traces, frozen Terminus-2, 1116 Harbor assignments" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/evaluate.py" --traces "$traces"
    ;;
  analyze)
    uv run iris "${common[@]}" --job-name sftscale134-analyze-v1 --tracking-category evaluation \
      --description 'Validate all runtime task locks and fit the Snowball SFT scaling curves' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu -- python "$lane/collect.py" "${@:3}"
    ;;
  analyze-v2)
    uv run iris "${common[@]}" --job-name sftscale134-analyze-v2 --tracking-category evaluation \
      --description 'Wait for the recovered seal watcher and fit the frozen Snowball scaling study' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/collect.py" --wait-for-seals --watcher sftscale134-seal-watch-v2
    ;;
  audit-endpoints)
    uv run iris "${common[@]}" --job-name sftscale134-audit-phase2-3-endpoints-v1 --tracking-category development \
      --description 'Verify the three completed permanent Phase 2 and 3 checkpoints' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu -- python "$lane/checkpoint_audit.py"
    ;;
  analyze-v3)
    uv run iris "${common[@]}" --job-name sftscale134-analyze-v3 --tracking-category evaluation \
      --description 'Fit Snowball model points from the recovered immutable score seals' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu -- python "$lane/collect.py" --wait-for-seals --watcher sftscale134-seal-watch-v3
    ;;
  analyze-with-base)
    uv run iris "${common[@]}" --priority batch --job-name sftscale134-analyze-with-base-v1 --tracking-category evaluation \
      --description 'Recompute Snowball scaling with the zero-trace base and paired dose comparisons' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu -- python "$lane/collect.py" \
      --destination s3://marin-rno2a/marin/experiments/sftscale134/analysis-v2
    ;;
  phase2-stage-base)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-stage-base-v1 --tracking-category data-processing \
      --description 'Stage the pinned September Snowball base directly into Reno S3' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu -- python "$lane/phase2_inputs.py"
    ;;
  phase2-stage-data)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-stage-data-v1 --tracking-category data-processing \
      --description 'Stage the author-pinned Open-SWE-Traces v1.2 MiniSweAgent source into Reno S3' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu -- python "$lane/phase2_inputs.py" data
    ;;
  phase2-prepare)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-prepare-v1 --tracking-category data-processing \
      --description 'Select native teacher successes and failures and build the pinned September token cache' \
      --cpu 8 --memory 32GB --disk 32GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase2-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -- python "$lane/phase2_prepare.py"
    ;;
  phase2-import)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-import-v1 --tracking-category data-processing \
      --description 'Import the pinned September base and verify HF/native tensor parity' \
      --gpu H100x8 --cpu 32 --memory 128GB --disk 32GB --extra gpu \
      -- python "$lane/phase2_train.py" import
    ;;
  phase2-train)
    source_revision=${2:?full published source commit SHA}
    uv run iris "${common[@]}" --job-name sftscale134-phase2-train-v2 --tracking-category sft \
      --description 'Four nominal epochs of native MiniSweAgent SFT from the September Snowball base' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase2-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python "$lane/phase2_train.py" train --source-revision "$source_revision"
    ;;
  phase2-export)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-export-v1 --tracking-category data-processing \
      --description 'Export the permanent four-epoch September Snowball checkpoint as BF16' \
      --gpu H100x8 --cpu 32 --memory 192GB --disk 32GB --extra gpu \
      -- python "$lane/phase2_evaluate.py" export
    ;;
  phase2-evaluate)
    arm=${2:?model arm: base or sft}
    [[ "$arm" == base || "$arm" == sft ]]
    uv run iris "${common[@]}" --job-name "sftscale134-phase2-eval-$arm-v1" --tracking-category evaluation \
      --description "September Snowball $arm: matched Harbor MiniSweAgent on SWE-bench Verified" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/phase2_evaluate.py" "$arm"
    ;;
  phase2-score)
    uv run iris "${common[@]}" --job-name sftscale134-phase2-score-v1 --tracking-category evaluation \
      --description 'Seal matched September Harbor SWE results and bootstrap pass@1 and pass@8' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu -- python "$lane/phase2_scores.py"
    ;;
  phase3-stage-data)
    uv run iris "${common[@]}" --job-name sftscale134-phase3-stage-data-v1 --tracking-category data-processing \
      --description 'Stage and inventory the seven pinned non-AAI DeepSeek Synthetic splits in Reno' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu -- python "$lane/phase3_inputs.py"
    ;;
  phase3-prepare)
    arm=${2:?Phase 3 arm: pooled or deepswe}
    size=${3:?Phase 3 trace count or max}
    [[ "$arm" == pooled || "$arm" == deepswe ]]
    uv run iris "${common[@]}" --job-name "sftscale134-phase3-prepare-$arm-n$size-v1" \
      --tracking-category data-processing --description "Tokenize the Phase 3 $arm $size whole-trajectory subset" \
      --cpu 8 --memory 32GB --disk 32GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase3-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -- python "$lane/phase3_prepare.py" "$arm" "$size"
    ;;
  phase3-train-first-dose)
    source_revision=${2:?full published source commit SHA}
    uv run iris "${common[@]}" --job-name sftscale134-phase3-train-first-dose-v1 --tracking-category sft \
      --description 'Run the matched Phase 3 1000-trace arms sequentially after the Phase 2 allocation clears' \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase3-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python "$lane/phase3_train.py" --source-revision "$source_revision"
    ;;
  phase3-train)
    arm=${2:?Phase 3 arm: pooled or deepswe}
    size=${3:?Phase 3 trace count or max}
    source_revision=${4:?full published source commit SHA}
    launch_version=${5:-v1}
    uv run iris "${common[@]}" --job-name "sftscale134-phase3-train-$arm-n$size-$launch_version" --tracking-category sft \
      --description "Phase 3 $arm $size fixed Exp1 SFT ($launch_version)" \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase3-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python "$lane/phase3_train.py" --source-revision "$source_revision" \
      --dose "$arm" "$size" --launch-version "$launch_version"
    ;;
  phase3-export)
    arm=${2:?Phase 3 arm: pooled or deepswe}
    size=${3:?Phase 3 trace count or max}
    uv run iris "${common[@]}" --job-name "sftscale134-phase3-export-$arm-n$size-v1" \
      --tracking-category data-processing --description "Export the permanent Phase 3 $arm $size endpoint as BF16" \
      --gpu H100x8 --cpu 32 --memory 192GB --disk 32GB --extra gpu \
      -- python "$lane/phase3_export.py" "$arm" "$size"
    ;;
  daytona-declarative)
    uv run iris "${common[@]}" --job-name sftscale134-metadata-daytona-declarative-v1 --tracking-category development \
      --description 'Verify frozen task pins and one declarative Daytona sandbox without model serving' \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python -c 'import os, subprocess; from marin.evaluation.harbor.driver_config import harbor_runtime_command; subprocess.run(harbor_runtime_command("logbooks/134-snowball-sft-scaling/daytona_probe.py"), check=True, env={**os.environ, "PYTHONPATH": "lib/marin/src:."})'
    ;;
  metadata-shared|metadata-isolated)
    runtime_mode=${stage#metadata-}
    uv run iris "${common[@]}" --job-name "sftscale134-metadata-env-$runtime_mode-v1" --tracking-category development \
      --description "Compare $runtime_mode Harbor preflight and coordinator HTTP metadata serving" \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/metadata_probe.py" "$runtime_mode"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
