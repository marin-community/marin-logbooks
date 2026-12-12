#!/bin/bash
# Launch the Mochi recipes of #125 on every Mix25 rung at three data seeds, with the exact replay draw.
# m1f: M1 again (the first M1 runs drew 16.4% replay for a planned 20.35%), at half, short, double and full budget.
# m2-m7, m9: short tier only (30 updates at d512 scaled by the rung budget ratio). The from-base arms warm up over
# 0.5% of the run (at least one update), as the large runs did over 5 of 1,000.
# Seed 0 runs on cw-us-east-02a (interactive), seed 1 on cw-rno2a (interactive), seed 2 on cw-rno2a (production).
cd "$(dirname "$0")/../../.."
export VERSION=2026.12.12.1
run() {  # recipe-id width steps seed flags...
  local s=$4 cluster=cw-us-east-02a priority=interactive
  [ "$s" != 0 ] && cluster=cw-rno2a
  [ "$s" = 2 ] && priority=production
  CLUSTER=$cluster PRIORITY=$priority bash logbooks/125-ladder-forecast/analysis/m25_run.sh "$@"
}
WIDTHS=(512 768 1024 1536)
SHORT=(30 90 240 690)
FRESH="--lr-multiplier 0.426 --adam-muon-ratio 0.2308 --optimizer-state fresh"
for s in 0 1 2; do
  for i in 0 1 2 3; do
    w=${WIDTHS[$i]}; n=${SHORT[$i]}; warm=$(( n / 200 )); [ $warm -lt 1 ] && warm=1
    for t in "$(( n / 2 ))" "$n" "$(( n * 2 ))"; do run m1f $w $t $s; done
    run m2 $w $n $s $FRESH --warmup $warm --replay-fraction 0.2047 --bank-optimizer adam
    run m3 $w $n $s $FRESH --warmup $warm --replay-fraction 0.10 --bank-optimizer adam
    run m4 $w $n $s $FRESH --warmup $warm --replay-fraction 0.05 --bank-optimizer adam
    run m5 $w $n $s $FRESH --warmup $warm --replay-fraction 0.2047
    run m6 $w $n $s $FRESH --warmup $warm --replay-fraction 0.2047 --bank-lr-multiplier 10
    run m7 $w $n $s $FRESH --warmup $warm --replay-fraction 0.2047 --bank-lr-multiplier 100
    run m9 $w $n $s --bank-lr-multiplier 10 --stores-manifest 2026.12.08 --replay-fraction 0.13
  done
  for spec in "512 93" "768 271" "1024 725" "1536 2153"; do set -- $spec; run m1f $1 $2 $s; done
done
