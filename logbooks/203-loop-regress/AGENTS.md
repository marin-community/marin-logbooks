# Research archive guidelines

This directory holds the regression-audit notebook and supporting analysis scripts for
[marin-community/marin-logbooks#203](https://github.com/marin-community/marin-logbooks/issues/203)
(`loop-regress` lane). Marin's root guidelines govern source changes elsewhere in this branch.

- Keep notebook entries in chronological order and link every claim to a committed script and
  evidence JSON/S3 artifact.
- Before running an in-region analysis job, commit and push its source and config to
  `logbooks` branch `codex/203-loop-regress`.
- Never commit secrets, credentials, or bulk trace dumps; store large outputs under
  `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/` (or `02a` for 02a runs).
- Keep inherited `.github/workflows` removed on this research branch.
- Agent comments on `#203` start with `🤖`. Do not edit the `#203` body directly; send the
  updated `Regressions` table to `mochi-loop-v2` over Rhizome.
