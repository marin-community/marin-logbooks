#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Adapted from the #172 serve_transfer.sh recipe. No persistent weight mirror.
set -euo pipefail
unset HF_TOKEN WANDB_API_KEY
name=${1:?supply a unique run name}
gpu=H100x4
dp=4
batch=7168
hours=1
limits=()
placement=(--target-cluster cw-us-west-01a --cpu 32 --memory 320g)
if [[ "${3:-}" == --confirmation ]]; then
    [[ "$2" =~ ^(snowball|rehearsal|revision|drafts)$ ]] || exit 2
    [[ $# == 3 || ( $# == 4 && "$4" == --dry-run ) ]] || exit 2
    placement=(--target-cluster cw-us-east-02a --cpu 32 --memory 320g)
    hours=3
elif [[ "${3:-}" == --east ]]; then
    [[ "$2" == snowball ]] || exit 2
    [[ $# == 3 || ( $# == 4 && "$4" == --dry-run ) ]] || exit 2
    placement=(--target-cluster cw-us-east-02a --cpu 32 --memory 320g)
fi
if [[ "${3:-}" == --pair && "$2" != qwen ]]; then
    gpu=H100x2
    dp=2
    batch=2048
    hours=3
    placement=(--target-cluster cw-rno2a --cpu 4 --memory 160g)
    limits=(--vllm-arg=--gpu-memory-utilization=0.93 --vllm-arg=--max-num-seqs=32)
fi
case "${2:?snowball, parent, coldparent, coldmerge, qwen, contrast, direct, gentle, standard, mixed, actions, short, broad, permissions, prompted, grades, index, dropless, repeat, average, variety, variety2, variety3, intact, retained, crossed, linked, prior, fields, fields2, fields3, records, records2, records3, clauses, clauses2, clauses3, renewal, renewal2, decisions, decisions2, retractions, retractions2, rehearsal, revision, drafts, guided, guided2, partial, transcript, recorded, static, negotiated, together, spaced, editions or editions2}" in
    snowball|parent|contrast|direct|gentle|standard|mixed|actions|short|broad|permissions|prompted|grades|index|dropless|repeat|average|variety|variety2|variety3|intact|retained|crossed|linked|prior|fields|fields2|fields3|records|records2|records3|clauses|clauses2|clauses3|renewal|renewal2|decisions|decisions2|retractions|retractions2|coldparent|coldmerge|rehearsal|revision|drafts|guided|guided2|partial|transcript|recorded|static|negotiated|together|spaced|editions|editions2)
        model=open-athena/Marin-Snowball-67B-A2B-v0.25
        rev=e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2
        if [[ "$2" == parent || "$2" == coldparent ]]; then
            model=open-athena/Marin-Snowball-67B-A2B-v0.2
            rev=b6bec6aa5681a117ac511ed92538df652684c877
        fi
        served="$model@$rev"
        weights=(--vllm-arg="--revision=$rev")
        if [[ "$2" != snowball && "$2" != parent ]]; then
            if [[ $dp == 4 ]]; then placement=(--target-cluster cw-us-east-02a --cpu 32 --memory 320g); fi
            weights=(--tokenizer "$served")
            root="${MARIN_PREFIX:?set the training storage prefix}/checkpoints/ih233"
            if [[ "$2" == average ]]; then
                model="$root/average/2027.01.01.72"
                served="ih233-average@2027.01.01.72"
                uv run --no-sync fsutil cat --raw "$model/merge-manifest.json" | \
                    jq -e '.tensor_count == 502 and .total_size == 134157765632' >/dev/null
            elif [[ "$2" =~ ^(rehearsal|revision|drafts|guided|guided2|partial|transcript|recorded|static|negotiated|together|spaced|editions|editions2)$ ]]; then
                step=25
                version=2026.12.31.3
                if [[ "$2" == revision ]]; then version=2026.12.31.4; fi
                if [[ "$2" == drafts ]]; then version=2026.12.31.6; fi
                if [[ "$2" == guided ]]; then version=2026.12.31.30; step=75; fi
                if [[ "$2" == partial ]]; then version=2026.12.31.40; step=75; fi
                if [[ "$2" == transcript ]]; then version=2026.12.31.43; step=75; fi
                if [[ "$2" == recorded ]]; then version=2027.01.01.47; step=75; fi
                if [[ "$2" == static ]]; then version=2027.01.01.56; step=75; fi
                if [[ "$2" == negotiated ]]; then version=2027.01.01.58; step=75; fi
                if [[ "$2" == together ]]; then version=2027.01.01.64; step=75; fi
                if [[ "$2" == spaced ]]; then version=2027.01.01.65; step=75; fi
                family=$2
                if [[ "$2" == guided2 ]]; then family=guided; version=2027.01.01.52; step=75; fi
                if [[ "$2" == editions ]]; then version=2027.01.01.79; step=75; fi
                if [[ "$2" == editions2 ]]; then family=editions; version=2027.01.01.83; step=75; fi
                model="$root/$family/$version/exports/global_step_$step/policy"
                served="ih233-$family@$version-step-$step"
            else
                family=events
                if [[ $2 =~ ^(gentle|standard|mixed|actions|short|broad|permissions|prompted|grades|index|dropless|repeat|variety|variety2|variety3|intact|retained|crossed|linked|prior|fields|fields2|fields3|records|records2|records3|clauses|clauses2|clauses3|renewal|renewal2|decisions|decisions2|retractions|retractions2|coldparent|coldmerge)$ ]]; then family=workshop; fi
                step=23
                version=2026.12.31.1
                if [[ "$2" == actions ]]; then step=63; version=2026.12.31.37; fi
                if [[ "$2" == short ]]; then step=31; version=2026.12.31.41; fi
                if [[ "$2" == broad ]]; then step=31; version=2026.12.31.42; fi
                if [[ "$2" == permissions ]]; then step=31; version=2027.01.01.44; fi
                if [[ "$2" == prompted ]]; then step=31; version=2027.01.01.45; fi
                if [[ "$2" == grades ]]; then step=31; version=2027.01.01.46; fi
                if [[ "$2" == index ]]; then step=31; version=2027.01.01.48; fi
                if [[ "$2" == dropless ]]; then step=31; version=2027.01.01.49; fi
                if [[ "$2" == repeat ]]; then step=255; version=2027.01.01.50; fi
                if [[ "$2" == variety ]]; then step=255; version=2027.01.01.51; fi
                if [[ "$2" == variety2 ]]; then step=255; version=2027.01.01.54; fi
                if [[ "$2" == variety3 ]]; then step=255; version=2027.01.01.55; fi
                if [[ "$2" == intact ]]; then step=255; version=2027.01.01.59; fi
                if [[ "$2" == retained ]]; then step=255; version=2027.01.01.60; fi
                if [[ "$2" == crossed ]]; then step=255; version=2027.01.01.61; fi
                if [[ "$2" == linked ]]; then step=255; version=2027.01.01.62; fi
                if [[ "$2" == prior ]]; then step=255; version=2027.01.01.63; fi
                if [[ "$2" == fields ]]; then step=255; version=2027.01.01.66; fi
                if [[ "$2" == fields2 ]]; then step=255; version=2027.01.01.67; fi
                if [[ "$2" == fields3 ]]; then step=255; version=2027.01.01.68; fi
                if [[ "$2" == records ]]; then step=255; version=2027.01.01.69; fi
                if [[ "$2" == clauses ]]; then step=255; version=2027.01.01.73; fi
                if [[ "$2" == records2 ]]; then step=255; version=2027.01.01.70; fi
                if [[ "$2" == clauses2 ]]; then step=255; version=2027.01.01.74; fi
                if [[ "$2" == records3 ]]; then step=255; version=2027.01.01.71; fi
                if [[ "$2" == clauses3 ]]; then step=255; version=2027.01.01.75; fi
                if [[ "$2" == coldparent ]]; then step=255; version=2027.01.01.76; fi
                if [[ "$2" == coldmerge ]]; then step=255; version=2027.01.01.77; fi
                if [[ "$2" == renewal ]]; then step=255; version=2027.01.01.81; fi
                if [[ "$2" == renewal2 ]]; then step=255; version=2027.01.01.82; fi
                if [[ "$2" == retractions ]]; then step=255; version=2027.01.02.90; fi
                if [[ "$2" == retractions2 ]]; then step=255; version=2027.01.02.91; fi
                if [[ "$2" == decisions ]]; then step=255; version=2027.01.02.88; fi
                if [[ "$2" == decisions2 ]]; then step=255; version=2027.01.02.89; fi
                model="$root/$family-$2/$version/hf/step-$step"
                served="ih233-$family-$2@$version-step-$step"
            fi
        fi
        engine=(--tensor-parallel-size 1 --data-parallel-size "$dp" --vllm-source marin-fork
            --vllm-arg=--reasoning-parser=grug --vllm-arg=--enable-expert-parallel
            --vllm-arg=--load-format=runai_streamer --vllm-arg='--model-loader-extra-config={"distributed":true}')
        ;;
    qwen)
        gpu=H100x2
        dp=1
        if [[ "${3:-}" == --teacher ]]; then
            gpu=H100x4
            dp=2
            hours=2
            placement=(--target-cluster cw-us-east-02a --cpu 24 --memory 300g)
        fi
        model=Qwen/Qwen3.6-35B-A3B
        rev=995ad96eacd98c81ed38be0c5b274b04031597b0
        served="$model@$rev"
        weights=(--vllm-arg="--revision=$rev")
        engine=(--tensor-parallel-size 2 --data-parallel-size "$dp" --vllm-arg=--reasoning-parser=qwen3
            --vllm-arg='--limit-mm-per-prompt={"image":0,"video":0}')
        ;;
    *) exit 2 ;;
esac
shift 2
if [[ "${1:-}" == --east || "${1:-}" == --confirmation ]]; then shift; fi
if [[ "${1:-}" == --teacher && "$dp" == 2 && "$gpu" == H100x4 ]]; then shift; fi
if [[ "${1:-}" == --pair && "$dp" == 2 ]]; then shift; fi
if [[ ${1:-} == --compact ]]; then
    placement=(--target-cluster cw-rno2a --cpu 8 --memory 256g)
    if [[ "$gpu" == H100x2 ]]; then placement=(--target-cluster cw-rno2a --cpu 4 --memory 128g); fi
    shift
fi
if [[ ${1:-} == --west ]]; then
    placement=(--target-cluster cw-us-west-01a --cpu 8 --memory 256g)
    shift
fi
if [[ ${1:-} == --tools ]]; then
    engine+=(--vllm-arg=--enable-auto-tool-choice --vllm-arg=--tool-call-parser=hermes)
    shift
fi
if [[ ${1:-} == --timeout-hours ]]; then
    hours=${2:?supply a positive duration in hours}
    shift 2
fi
if [[ $# -gt 1 || ( $# == 1 && $1 != --dry-run ) ]]; then exit 2; fi
uv run --no-sync marin-serve iris "$model" --served-model-name "$served" \
    "${placement[@]}" --name "ih233-$name" --cluster marin --priority interactive --gpu "$gpu" --disk 320g \
    "${engine[@]}" "${weights[@]}" "${limits[@]}" --max-model-len 16384 --max-num-batched-tokens "$batch" \
    --tracking-category inference --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/233 \
    --description 'Measure paired decisions and execution on multi-turn instructions' \
    --timeout-hours "$hours" --max-retries-preemption 16 --no-cache --no-wait "$@"
