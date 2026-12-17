# Base-only Git checkouts for two TaskTrove campaign releases

The SWE-smith and GAIR OpenSWE tasks in these two releases gave the solver a
Git checkout that still held the reference fix or the hidden tests. These
scripts are the one-time rebuilders that produced their replacements. They are
not part of Marin `main`: the catalog pins the published, repaired releases.

| Release on `main` before | Repaired release |
| --- | --- |
| `open-athena/swesmith-verifier-repaired-v5-0bfcd894-taskspec-20261124g@aab66e36` (7,016 rows) | `open-athena/swesmith-verifier-repaired-v5-base-only-20261215-v1@ca34178e` |
| `open-athena/tasktrove-gair-openswe-oss-qc-drop-20261207-v1@3fcf1875` (36,715 rows) | `open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1@f63e3037` |

What the leak was:

- SWE-smith `environment/long-loop-swe/grading.py` cloned the task branch from a
  depth-two mirror and pointed `origin` at the SWE-smith repository, so `HEAD~1`
  held the reference tree and the tests the bug commit deleted.
- GAIR OpenSWE `environment/repository/Dockerfile` cloned the whole upstream
  repository and checked out the base commit, so every merged commit after the
  base, including the fix, stayed readable in `/testbed/.git`.

What the rebuilds change:

- SWE-smith: `git init` plus a depth-one fetch of `pins.bug` into `/testbed`,
  checked out on the task branch. No parent commit, no remote.
- GAIR OpenSWE: `git init` plus a fetch of `<base>:refs/heads/base` and a
  detached checkout. Base ancestry only, no remote.

Both rewrites fail closed: a row that does not match the released checkout
recipe, or a repaired row that still contains a clone, aborts the rebuild.
Task IDs, grader bytes and the row counts are unchanged; only the checkout
recipe and each row's `task_sha256` differ.

Usage, in a region that holds the source Parquet:

    uv run --package marin-core python swesmith_v5_rebuild.py <source> <destination>
    uv run --package marin-core python openswe_oss_rebuild.py <source> <destination>

Both scripts pin the source file's SHA-256 and refuse to overwrite an existing
output. Issue: [marin#13065](https://github.com/marin-community/marin/issues/13065).
