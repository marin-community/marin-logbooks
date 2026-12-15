#!/bin/bash
# Start (or restart) one idempotent driver per model for the v2 hinted OlympiadBench rerun.
SP=/tmp/claude-1000/-home-exedev-src-marin-marin--claude-worktrees-bridge-cse-01LHiaX399NAxUrJQwYxALjw/a70df76a-4293-52fc-9fbf-7ef4420345ce/scratchpad
COMP='{"cudagraph_mode":"PIECEWISE","splitting_ops":["vllm::unified_attention_with_output","vllm::unified_kv_cache_update","vllm::grug_moe_short_conv"]}'
E=s3://marin-us-east-02a/marin/exports/grug/hinted-ladder
GRUG=(--vllm-source marin-fork "--vllm-arg=--compilation-config=$COMP")
while read -r family label model tp reps mem kind; do
  [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $label " && continue
  case $kind in
    plain) extra=();;
    grug) extra=("${GRUG[@]}");;
    snowball) extra=(--tensor-parallel-size 1 --data-parallel-size 8 --disk 400g "${GRUG[@]}" --vllm-arg=--enable-expert-parallel '--vllm-arg=--model-loader-extra-config={"distributed":true}');;
  esac
  bash $SP/v2/rung.sh $family $label $model $tp $reps $mem "${extra[@]}" >> $SP/v2/logs/$label.log 2>&1 &
  sleep 2
done <<R
delphi delphi_3e18 marin-community/delphi-3e18-447Mparams-1.2Btokens 1 2 64g plain
delphi delphi_9e18 marin-community/delphi-9e18-550Mparams-2.9Btokens 1 2 64g plain
delphi delphi_2e19 marin-community/delphi-2e19-837Mparams-3.6Btokens 1 2 64g plain
delphi delphi_3e19 marin-community/delphi-3e19-998Mparams-5Btokens 1 2 64g plain
delphi delphi_5e19 rohithck/delphi-5e19-1.2Bparams-7.4Btokens 1 2 64g plain
delphi delphi_9e19 marin-community/delphi-9e19-1.4Bparams-10.6Btokens 1 2 64g plain
delphi delphi_2e20 marin-community/delphi-2e20-1.9Bparams-14.8Btokens 1 2 64g plain
delphi delphi_3e20 marin-community/delphi-3e20-2.5Bparams-18.6Btokens 1 2 64g plain
delphi delphi_6e20 rohithck/delphi-6e20-2.9Bparams-29.9Btokens 1 2 64g plain
delphi delphi_1e21 marin-community/delphi-1e21-3.4Bparams-46.3Btokens 1 2 64g plain
delphi delphi_1e22 marin-community/delphi-1e22-9.7Bparams-160Btokens 1 4 128g plain
delphi delphi_1e23 marin-community/delphi-1e23-25Bparams-628Btokens 2 4 256g plain
mix25 mix25_d512 $E/mix25-d512-step3930/hf-bf16/ 1 4 64g grug
mix25 mix25_d768 $E/mix25-d768-step11420/hf-bf16/ 1 4 64g grug
mix25 mix25_d1024 $E/mix25-d1024-step30552/hf-bf16/ 1 4 64g grug
mix25 mix25_d1536 $E/mix25-d1536-step90767/hf-bf16/ 1 4 128g grug
snowflake snowflake_d512 open-athena/Snowflake-d512-Base-262K-2026.10.19 1 4 64g grug
snowflake snowflake_d768 open-athena/Snowflake-d768-Base-262K-2026.10.19 1 4 64g grug
snowflake snowflake_d1024 open-athena/Snowflake-d1024-Base-262K-2026.10.19 1 4 64g grug
snowflake snowball_base open-athena/snowball-67b-a2b-base-262k-qk175-skew8 8 3 512g snowball
R
wait; echo ALL-DONE
