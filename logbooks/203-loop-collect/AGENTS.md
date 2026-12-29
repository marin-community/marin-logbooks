# Research archive guidelines

This directory holds the notebook and supporting work for the loop-collection
arm of `marin-community/marin-logbooks#203`.

- Keep notebook entries in chronological order. Include rejected approaches,
  failed runs, and restarts when they change the interpretation or next step.
  Record material corrections as new entries.
- Before executing an experiment, commit and push its source and configuration.
  Record that exact revision, command, material environment details, and
  external inputs. Commit the resulting notebook entry and supporting evidence
  before posting an issue milestone; link to the published evidence commit.
- Preserve published history. Never rebase published commits, force-push, or
  use `--mirror`.
- Keep `.github/workflows` removed on this research branch.
- Keep large artifacts in S3 (`s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/vN/`).
  Record exact URIs, SHA-256 checksums, and access notes. Publish no secrets,
  credentials, personal data, or restricted links.
- Do not edit the `#203` issue body directly; post milestones as `🤖` comments
  and coordinate issue-body updates with `mochi-loop-v2`.
