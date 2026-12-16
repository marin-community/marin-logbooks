#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# Register the exact root name and resources with the coordinator before each invocation.
set -euo pipefail

stage=${1:?stage: prepare|import|tokenize|evaluate|analyze|metadata-shared|metadata-isolated|daytona-declarative}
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
  train-series|smoke|train|phase2-train|phase3-train-first-dose|phase3-train)
    printf '%s\n' 'New SFT requires main’s experiments.post_training.snowball_sft and an explicit Exp1 SFTPreset.' >&2
    exit 2
    ;;
  export|export-cpu|phase2-export|phase3-export)
    printf '%s\n' 'Use the consolidated Grug exporter on main once available through marin #13422.' >&2
    exit 2
    ;;
  tokenize)
    uv run iris "${common[@]}" --job-name "sftscale134-tokenize-n$traces-v1" --tracking-category sft \
      --description "Snowball #134 $traces nested traces, archived Exp1 settings" \
      --cpu 2 --memory 4GB --disk 8GB --extra cpu \
      -e MARIN_PREFIX "$prefix" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e IRIS_PORT_JAX 32741 -- python -m experiments.post_training.sft_scaling tokenize --traces "$traces"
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
  tb2-full-eos)
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-tb2-full-eos-n$traces-v1" --tracking-category evaluation \
      --description "Snowball #134 full 89-task TB2 (3 trials/task), EOS-repaired n$traces" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/tb2_full_evaluate.py" --traces "$traces"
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
  phase2-evaluate)
    arm=${2:?model arm: base or sft}
    [[ "$arm" == base || "$arm" == sft ]]
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase2-eval-$arm-v4" --tracking-category evaluation \
      --description "September Snowball $arm: matched Harbor MiniSweAgent on SWE-bench Verified" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/phase2_evaluate.py" "$arm" --paired-v4
    ;;
  phase2b-base)
    uv run --no-sync python "$lane/phase2b_submit.py"
    ;;
  phase2b-base-v4)
    uv run --no-sync python "$lane/phase2b_submit.py" \
      --job-name sftscale134-phase2b-base-v4 --priority interactive \
      --revision 47ad4c318bef87a5e1659daa87c66c12c2652edb
    ;;
  phase2b-timeout8x)
    uv run --no-sync python "$lane/phase2b_submit.py" --arm timeout8x \
      --job-name sftscale134-phase2b-base-timeout8x-v1 --priority interactive --revision "${2:-HEAD}"
    ;;
  phase2b-prepare)
    ver=${2:-v2}
    uv run iris "${common[@]}" --job-name "sftscale134-phase2b-prepare-$ver" \
      --tracking-category data-processing --description 'Render and tokenize the October SWE corpus in Reno' \
      --cpu 32 --memory 96GB --disk 192GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase2b-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -- python "$lane/phase2b_prepare.py"
    ;;
  phase2b-train)
    ver=${2:-v2}
    seed=${3:-0}
    prepare_root=${4:-sftscale134-phase2b-prepare-v2}
    source_revision=$(git rev-parse HEAD)
    uv run iris "${common[@]}" --job-name "sftscale134-phase2b-train-seed$seed-$ver" \
      --tracking-category sft --description 'Train the October SWE recipe on 128 Reno H100s' \
      --cpu 4 --memory 12GB --disk 20GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase2b-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp -e IRIS_PORT_JAX 32741 \
      -- python "$lane/phase2b_train.py" --prepare-root "$prepare_root" --seed "$seed" --source-revision "$source_revision"
    ;;
  phase2b-export)
    ver=${2:-v1}
    seed=${3:-0}
    uv run iris "${common[@]}" --job-name "sftscale134-phase2b-export-seed$seed-$ver" \
      --tracking-category data-processing --description 'Export the October SWE endpoint in Reno' \
      --cpu 32 --memory 512GB --disk 32GB --extra cpu \
      -e MARIN_PREFIX "$prefix/phase2b-v1" -e MARIN_TEMP_PREFIX s3://marin-rno2a/tmp \
      -e JAX_PLATFORMS cpu -e TMPDIR /cache \
      -- python "$lane/phase2b_export.py" --seed "$seed"
    ;;
  phase2b-evaluate)
    ver=${2:-v1}
    seed=${3:-0}
    revision=${4:-HEAD}
    uv run --no-sync python "$lane/phase2b_submit.py" --arm sft --seed "$seed" \
      --job-name "sftscale134-phase2b-eval-seed$seed-$ver" --priority interactive --revision "$revision"
    ;;
  phase2-score)
    uv run iris "${common[@]}" --priority batch --job-name sftscale134-phase2-score-v4 --tracking-category evaluation \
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
  phase3-imo)
    arm=${2:?arm: base|pooled|deepswe}
    size=${3:-1000}
    ver=${4:-eos-v4}
    size=${size#n}
    mid=$arm
    extra_args=()
    if [[ "$arm" != base ]]; then
      mid="$arm-n$size"
      extra_args=(--size "$size" --eos-repaired)
    fi
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-eval-$mid-imo-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: IMO AnswerBench (399x4) + ProofBench (60x8)" \
      --egress-allow codeload.github.com --egress-allow raw.githubusercontent.com \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu \
      -- python "$lane/phase3_imo.py" "$arm" ${extra_args[@]+"${extra_args[@]}"}
    ;;
  phase3-health)
    arm=${2:?arm: base|pooled|deepswe}
    size=${3:-1000}
    ver=${4:-v3}
    size=${size#n}
    mid=$arm
    extra_args=()
    if [[ "$arm" != base ]]; then
      mid="$arm-n$size"
      extra_args=(--size "$size" --eos-repaired)
    fi
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-eval-$mid-health-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: HealthBench stratified 1000-item rubric eval" \
      --egress-allow codeload.github.com --egress-allow '*.githubusercontent.com' \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 4 --memory 16GB --disk 32GB --extra cpu \
      -- python "$lane/phase3_health.py" "$arm" ${extra_args[@]+"${extra_args[@]}"}
    ;;
  phase3-agentic-prepare)
    ver=${2:-v2}
    shift 2 || true
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-prepare-$ver" \
      --tracking-category data-processing \
      --description 'Prepare immutable Phase 3 Agentic Four corpora (TB2.1, SWE-bench Pro V2, SWE-bench Science, PaperBench)' \
      --egress-allow ofhuhcpkvzjlejydnvyd.supabase.co \
      --egress-allow codeload.github.com \
      --egress-allow '*.githubusercontent.com' \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 8 --memory 64GB --disk 96GB --extra cpu \
      -- python "$lane/phase3_agentic.py" prepare "$@"
    ;;
  phase3-agentic-run)
    bench=${2:?benchmark: tb21|swebench-pro|swebench-science|paperbench}
    arm=${3:?arm: base|pooled|deepswe}
    size=${4:-1000}
    ver=${5:-v2}
    wait_prep=${6:-phase3-agentic-prepare-v2}
    mid=$arm
    [[ "$arm" != base ]] && mid="$arm-n$size"
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-$bench-$mid-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: $bench (full set, Pi 132k + finish notice, declarative Daytona EVAL)" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 8 --memory 32GB --disk 32GB --extra cpu --extra daytona \
      -- python "$lane/phase3_agentic.py" run --benchmark "$bench" --arm "$arm" --size "$size" --wait-prepare "$wait_prep"
    ;;
  phase3-agentic-grade-paperbench)
    arm=${2:?arm: base|pooled|deepswe}
    size=${3:-1000}
    ver=${4:-v2}
    wait_run=${5:-}
    mid=$arm
    [[ "$arm" != base ]] && mid="$arm-n$size"
    extra_args=()
    [[ -n "$wait_run" ]] && extra_args+=(--wait-run "$wait_run")
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-paperbench-grade-$mid-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: PaperBench Code-Dev Qwen 3.8 27B SimpleJudge grading" \
      --egress-allow codeload.github.com \
      --egress-allow '*.githubusercontent.com' \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 8 --memory 32GB --disk 32GB --extra cpu \
      -- python "$lane/phase3_agentic.py" grade-paperbench --arm "$arm" --size "$size" ${extra_args[@]+"${extra_args[@]}"}
    ;;
  phase3-agentic-prepare-pro-repaired)
    ver=${2:-v1}
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-prepare-pro-repaired-$ver" \
      --tracking-category data-processing \
      --description 'Prepare repaired 642-task SWE-bench Pro V2 corpus (Alpine musl Node 22.23.5 + Debian glibc Pi 0.87.0)' \
      --egress-allow codeload.github.com --egress-allow '*.githubusercontent.com' \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 8 --memory 64GB --disk 96GB --extra cpu \
      -- python "$lane/phase3_agentic.py" prepare-pro-repaired
    ;;
  phase3-agentic-repair-pro)
    arm=${2:?arm: base|pooled|deepswe}
    size=${3:-1000}
    ver=${4:-v1}
    wait_prep=${5:-phase3-agentic-prepare-pro-repaired-v1}
    wait_primary=${6:-}
    mid=$arm
    [[ "$arm" != base ]] && mid="$arm-n$size"
    extra_args=()
    [[ -n "$wait_primary" ]] && extra_args+=(--wait-primary "$wait_primary")
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-repair-pro-$mid-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: rerun 77 repaired Alpine SWE-bench Pro V2 tasks (declarative Daytona EVAL) and seal" \
      --secret DAYTONA_EVAL_API_KEY secret:DAYTONA_API_KEY \
      --secret DAYTONA_API_KEY secret:DAYTONA_API_KEY \
      --egress-allow app.daytona.io --egress-allow '*.app.daytona.io' \
      --egress-allow s3.us-east-1.amazonaws.com:443 \
      --egress-allow huggingface.co --egress-allow '*.hf.co' \
      --cpu 8 --memory 32GB --disk 32GB --extra cpu --extra daytona \
      -- python "$lane/phase3_agentic.py" repair-pro --arm "$arm" --size "$size" --wait-prepare "$wait_prep" ${extra_args[@]+"${extra_args[@]}"}
    ;;
  phase3-agentic-score)
    bench=${2:?benchmark: tb21|swebench-pro|swebench-science|paperbench}
    arm=${3:?arm: base|pooled|deepswe}
    size=${4:-1000}
    ver=${5:-v1}
    mid=$arm
    [[ "$arm" != base ]] && mid="$arm-n$size"
    uv run iris "${common[@]}" --priority batch --job-name "sftscale134-phase3-agentic-score-$bench-$mid-$ver" \
      --tracking-category evaluation \
      --description "Phase 3 $mid: seal $bench under #10197 rules" \
      --cpu 4 --memory 8GB --disk 16GB --extra cpu \
      -- python "$lane/phase3_agentic.py" score --benchmark "$bench" --arm "$arm" --size "$size"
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
