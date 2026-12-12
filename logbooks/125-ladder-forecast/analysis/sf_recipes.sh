#!/bin/bash
# Launch the Snowball recipes of #125 that the cold-start knobs cover, on Snowflake d512 and d768 at three data seeds.
# Short-tier recipes (Snowball's 150-update arms) train 30 / 87 updates; long-tier recipes (500-update arms) 100 / 290.
# The S1 control also runs at half and double the short tier. Learning rate is 0.362% of each rung's peak pretraining
# rate. Seeds 0 and 1 run on cw-us-east-02a, seed 2 on cw-rno2a. S10 and S13 are launched by sf_pilot.sh.
cd "$(dirname "$0")/../../.."
run() {  # recipe-id width steps seed flags...
  local id=$1 w=$2 n=$3 s=$4; shift 4
  local lr=1.92e-5; [ "$w" = 768 ] && lr=1.19e-5
  local cluster=cw-us-east-02a; [ "$s" = 2 ] && cluster=cw-rno2a
  CLUSTER=$cluster bash logbooks/125-ladder-forecast/analysis/sf_run.sh "lf125-$id-d$w-u$n-s$s" "$w" "$n" "$s" \
    --recipe cold --learning-rate "$lr" --tag="-lf125-$id-u$n" "$@"
}
tier() {  # tier recipe-id flags...
  local t=$1 id=$2; shift 2
  local a=30 b=87; [ "$t" = long ] && { a=100; b=290; }; [ "$t" = half ] && { a=15; b=44; }; [ "$t" = double ] && { a=60; b=175; }
  for s in 0 1 2; do run "$id" 512 $a $s "$@"; run "$id" 768 $b $s "$@"; done
}
M="--bank-optimizer muonh"; A="--bank-optimizer adam"; R=0.2047
tier short s1 $M --replay-fraction $R
tier half s1 $M --replay-fraction $R
tier double s1 $M --replay-fraction $R
tier short s2 $M --replay-fraction 0.05
tier short s3 $M --replay-fraction 0.1
tier short s4 $M --replay-fraction 0.4
tier short s5 $M --replay-fraction 0.6
tier long s6 $M --replay-fraction $R
tier long s7 $M --replay-fraction 0.1
tier long s8 $M --replay-fraction 0.4
tier short s9 $A --replay-fraction $R
tier short s11 $A --replay-fraction 0
tier long s12 $A --replay-fraction $R
tier short s14 $A --replay-fraction $R --bank-lr-multiplier 0.3
tier short s15 $A --replay-fraction $R --bank-lr-multiplier 3
tier short s16 $A --replay-fraction $R --bank-lr-multiplier 10
tier short s17 $M --replay-fraction $R --bank-lr-multiplier 10
tier short s18 $M --replay-fraction $R --bank-lr-multiplier 100
tier short s19 $M --replay-fraction $R --bank-lr-multiplier 300
tier short s20 $M --replay-fraction $R --muonh-lr-multiplier 3
tier short s21 $M --replay-fraction $R --muonh-lr-multiplier 10
tier short s22 $M --replay-fraction $R --muonh-lr-multiplier 30
tier short s23 $M --replay-fraction $R --muonh-lr-multiplier 100
tier short s24 $A --optimizer-family adam --replay-fraction $R
tier short s25 --bank-optimizer rmsprop --replay-fraction $R
tier long s26 --bank-optimizer rmsprop --replay-fraction $R
tier short s27 $M --param-dtype bfloat16 --replay-fraction $R
