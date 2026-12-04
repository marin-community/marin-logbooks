#!/bin/bash
set -eu -o pipefail
for spec in oracle-1 nop-1 nop-2 oracle-2; do
  agent=${spec%-*}
  repeat=${spec#*-}
  root=artifacts/issue-12757/scipy-repair/attempt-1/p12757s-456-$spec
  if ! test -d "$root"; then
    bash artifacts/issue-12757/launch-one.sh xgcm__xgcm-456 "$agent" "$repeat" --scipy-repair
  fi
  PYTHONPATH=logbooks/12757-swe-rebench-v2-prs python - "$root" "$agent" <<'PY'
import json,sys
from pathlib import Path
from replay_panel import complete
from read_control import evidence
p=Path(sys.argv[1])
assert complete(p), "Unresolved teardown"
r=evidence(p/"results"/p.name,"xgcm__xgcm-456",sys.argv[2])
(p/"observations.json").write_text(json.dumps(r,indent=2)+"\n")
print(p.name,r["outcome"],r["reward"],r["other_failures"])
assert r["outcome"]=="pass" and not r["other_failures"]
PY
done
