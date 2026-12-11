#!/bin/bash
# Pilot for #125: recipe M1 (Mochi rule, restored optimizer, 20% replay) on every Mix25 rung at three data seeds and
# three budgets: 0.5x, 1x and 2x the short tier (30 updates at d512, scaled by the rung budget ratio).
# Also the full SFT budget (the M1 long tier) at seeds 1 and 2 for d512-d1024; seed 0 is #119's run.
cd "$(dirname "$0")/../../.."
for s in 0 1 2; do
  for spec in "512 15 30 60" "768 45 90 180" "1024 120 240 480" "1536 345 690 1380"; do
    set -- $spec; w=$1; shift
    for n in "$@"; do
      [ "$w $n $s" = "512 15 0" ] && continue  # the canary
      bash logbooks/125-ladder-forecast/analysis/m25_run.sh m1 "$w" "$n" "$s"
    done
  done
done
for s in 1 2; do
  for spec in "512 93" "768 271" "1024 725"; do set -- $spec; bash logbooks/125-ladder-forecast/analysis/m25_run.sh m1 "$1" "$2" "$s"; done
done
