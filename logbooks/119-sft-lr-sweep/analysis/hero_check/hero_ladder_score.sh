#!/bin/bash
# Score Mix25 ladder checkpoints (base, Mochi rule 1x, 16x, d1536 32x) on the hero's held-out set. Labels h_d<w>_<arm>.
T=/home/exedev/.claude/jobs/b94ca210/tmp; G=s3://marin-us-east-02a/marin/grug
export DOCS=s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval/docs_hero_heldout.jsonl PRIORITY=production
declare -A END=([512]=5360 [768]=15574 [1024]=41666 [1536]=123784)
declare -A BASE=(
  [512]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d512-ctx65k/2026.12.01/checkpoints/step-5267
  [768]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d768-ctx65k/2026.12.01/checkpoints/step-15303
  [1024]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1024-ctx65k/2026.12.01/checkpoints/step-40941
  [1536]=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1536-ctx65k/2026.12.01/checkpoints/step-121631
)
for w in 512 768 1024 1536; do
  bash $T/m25_score.sh d$w "${BASE[$w]}" "h_d${w}_base" cw-rno2a | tail -1
  for m in 1 16; do bash $T/m25_score.sh d$w "$G/mix25-sft-d$w-lr${m}x/2026.12.09.1/checkpoints/step-${END[$w]}" "h_d${w}_lr${m}x" cw-rno2a | tail -1; done
done
bash $T/m25_score.sh d1536 "$G/mix25-sft-d1536-lr32x/2026.12.09.1/checkpoints/step-123784" h_d1536_lr32x cw-rno2a | tail -1
