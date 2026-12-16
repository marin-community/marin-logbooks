#!/bin/bash
# Submit both policies on the 10/05 Snowball base. Usage: launch-base-evals.sh [--dry-run]
set -e -o pipefail
cd ~/Documents/marin-worktrees/policy-evals-1005  # detached at f052653e264876725c368c1aa59fe76d9bd4888b
AWS_SHARED_CREDENTIALS_FILE=$(mktemp "${TMPDIR:-/tmp}/marin-cw.XXXXXXXX")
export AWS_SHARED_CREDENTIALS_FILE AWS_PROFILE=coreweave AWS_ENDPOINT_URL=https://cwobject.com
trap 'rm -f "$AWS_SHARED_CREDENTIALS_FILE"' EXIT
uv run iris --cluster=marin auth cw-s3-creds --duration 3600 2>/dev/null \
  | jq -er '"[coreweave]", "aws_access_key_id=\(.AccessKeyId)", "aws_secret_access_key=\(.SecretAccessKey)", (select(.SessionToken) | "aws_session_token=\(.SessionToken)")' \
  > "$AWS_SHARED_CREDENTIALS_FILE"
for p in marin-2026-12-10 marin-2026-11-20-trial; do
  echo "== $p"
  uv run python -m experiments.evaluation.cli policy launch --policy $p \
    --model-config ~/Documents/experiments/active/packed-snowball/model-1005-base.yaml \
    --priority batch --federated-cluster cw-rno2a --secret-ref secret/tasks/users/me/evals "$@"
done
