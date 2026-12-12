#!/bin/bash
# Poll the #125 Mix25 training jobs and submit a held-out scoring job for each one that succeeds.
# Usage: m25_score_when_done.sh <state file>   (lists labels already submitted)
cd "$(dirname "$0")/../../.."
state=$1; touch "$state"
start() { case $1 in 512) echo 5267 ;; 768) echo 15303 ;; 1024) echo 40941 ;; 1536) echo 121631 ;; esac; }
for i in $(seq 1 600); do
  jobs=$(env -u MARIN_PREFIX uv run iris --cluster=marin job list --limit 4000 --prefix /dml/lf125-m 2>/dev/null | grep -v '^I2026' | awk 'NR>1{print $1, $2}' | grep -v -e '/grug-train' -e 'lf125-score')
  [ -z "$jobs" ] && { sleep 300; continue; }
  echo "$jobs" | while read -r job st; do
    name=${job#/dml/}; label=${name#lf125-}
    [ "$st" = succeeded ] || continue
    grep -q -x "$label" "$state" && continue
    w=$(echo "$label" | sed -E 's/.*-d([0-9]+)-u.*/\1/'); n=$(echo "$label" | sed -E 's/.*-u([0-9]+)-s.*/\1/')
    step=$(( $(start "$w") + n ))
    # Fresh-optimizer recipes (m2-m7) count steps from zero.
    case $label in m[2-7]-*) step=$n ;; esac
    bash logbooks/125-ladder-forecast/analysis/m25_score.sh "$w" "s3://marin-us-east-02a/marin/grug/$name/${VERSION:-2026.12.11.1}/checkpoints/step-$step" "$label" | grep -q 'Job submitted' && echo "$label" >> "$state"
  done
  echo "$jobs" | awk '{print $2}' | grep -q -E 'running|pending|building' || break
  sleep 300
done
echo "final:"; env -u MARIN_PREFIX uv run iris --cluster=marin job list --limit 4000 --prefix /dml/lf125-m 2>/dev/null | grep -v '^I2026' | awk 'NR>1{print $2}' | sort | uniq -c
