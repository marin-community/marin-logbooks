# source me: mints 12h CoreWeave S3 creds into a private profile file (docs/ops/coreweave-user-migration.md §3)
unset CW_KEY_ID CW_KEY_SECRET AWS_ENDPOINT_URL FSSPEC_S3 MARIN_PREFIX
export AWS_SHARED_CREDENTIALS_FILE=/tmp/claude-1000/-home-exedev-src-marin-marin--claude-worktrees-bridge-cse-01LHiaX399NAxUrJQwYxALjw/a70df76a-4293-52fc-9fbf-7ef4420345ce/scratchpad/.cwcreds AWS_PROFILE=coreweave
if [ ! -s "$AWS_SHARED_CREDENTIALS_FILE" ] || [ -n "$(find "$AWS_SHARED_CREDENTIALS_FILE" -mmin +600)" ]; then
  (umask 077; /home/exedev/src/marin/marin/.claude/worktrees/bridge-cse_01LHiaX399NAxUrJQwYxALjw/.venv/bin/iris --cluster=marin auth cw-s3-creds --duration 43200 2>/dev/null | jq -er '"[coreweave]", "aws_access_key_id=\(.AccessKeyId)", "aws_secret_access_key=\(.SecretAccessKey)"' > "$AWS_SHARED_CREDENTIALS_FILE")
fi
