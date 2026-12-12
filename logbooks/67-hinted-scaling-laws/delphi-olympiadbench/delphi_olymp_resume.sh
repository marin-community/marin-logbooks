#!/bin/bash
# Resume drivers for unfinished rungs: wait on running samplers, fill, cancel servers. nohup-safe.
SP=/tmp/claude-1000/-home-exedev-src-marin-marin--claude-worktrees-bridge-cse-01LHiaX399NAxUrJQwYxALjw/a70df76a-4293-52fc-9fbf-7ef4420345ce/scratchpad
while read -r label repo tp reps mem; do
  bash $SP/delphi_olymp.sh $label $repo $tp $reps $mem >> $SP/logs/delphi-$label.log 2>&1 &
  sleep 3
done <<'R'
2e20 marin-community/delphi-2e20-1.9Bparams-14.8Btokens 1 2 64g
3e20 marin-community/delphi-3e20-2.5Bparams-18.6Btokens 1 2 64g
6e20 rohithck/delphi-6e20-2.9Bparams-29.9Btokens 1 2 64g
1e21 marin-community/delphi-1e21-3.4Bparams-46.3Btokens 1 2 64g
1e22 marin-community/delphi-1e22-9.7Bparams-160Btokens 1 4 128g
1e23 marin-community/delphi-1e23-25Bparams-628Btokens 2 4 256g
R
wait; echo ALL-DONE
