# Reproduce the selective update pilots

Use the Marin-derived branch, from its repository root, with Python 3.12, uv,
Git, Docker and a clean scratch directory. These commands use CPU only.
The archive contains public source references and aggregate data. The pilot
bundle lives separately in Marin storage. A rebuild uses public inputs alone.

```bash
set -euo pipefail
b=logbooks/245-natural-state
d=$(mktemp -d)
mkdir -p "$d/raw" "$d/out"
uv run --no-project --python 3.12 --with tinycss2==1.5.1 "$b/sources.py" "$d/input" "$d/out/notices"
uv pip install --target "$d/pw" --python-version 3.12 playwright==1.57.0
docker pull mcr.microsoft.com/playwright/python@sha256:3de745b23fc4b33fccbcb3f592ee52dd5c80ce79f19f839c825ce23364e403c1
for source in bootstrap bulma cargo django ts flask; do
  uv run "$b/pilot.py" "$d/input" "$d/raw" "$source" --deps "$d/pw"
done
uv run "$b/pilot.py" "$d/input" "$d/raw" lichess --limit 25000
uv run --no-project --python 3.12 --with tinycss2==1.5.1 "$b/responsive.py" "$d/input" "$d/raw" "$d/pw"
uv run --no-project --python 3.12 "$b/screen.py" "$d/input" "$d/raw"
uv run "$b/history.py" "$d/input" "$d/out"
uv run "$b/pack.py" "$d/raw" "$d/out"
uv run "$b/export.py" "$d/out"
uv run --no-project --python 3.12 "$b/diagnose.py" "$d/out/suite"
(cd "$d/out" && sha256sum -c SHA256SUMS)
```

Use Linux with a matching Python wheel architecture for the browser container.
The measured host was Linux ARM64, Cortex-X925/A725, CPython 3.12.13, Git
2.43.0, SQLite 3.53.1. The container uses Chromium 143.0.7499.4 and Firefox
144.0.2. Chromium's native sandbox failed on the host. Run the pinned
container as an unprivileged user with networking off, capabilities dropped,
a read-only root, resource limits and only the harness and dependencies
mounted read-only. Playwright also blocks requests and workers. The harness
constructs allowed tags via DOM APIs, supplies CSS as text and runs only our
observation code. Never open a downloaded page. Archive code and repository
scripts are never executed. Use trusted inputs and a disposable VM at scale.

## Which files to use

- `text/{A,B,C,D}/{css,history,games}.jsonl.gz` contains one ordinary `text`
  per origin, joined across treatments by `id`. Choose **one** view per ID.
  Random branch selection uses the first 32 bits of the raw digest. Keep IDs,
  provenance and branch metadata out of tokenization. A preserves a source
  projection. B adds an observation on that projection. C adds the intervention
  trace and final artifact. D renders that same branch in controlled prose.
- `train/` stores paired research records. `*-history` groups commits. The
  plain repository files hold the earlier single-commit alternative on the
  same inputs. `*-full` holds supplemental CSS interactions on overlapping
  elements. Never combine these as independent data. In `hits`, values are
  wide intact, wide ablated, narrow intact, narrow ablated. Use the pinned
  stylesheet and the tag plus classes to replay.
- `diagnostic/` holds unused source groups. `suite/` selects 64 cases per
  main family and 28 Git exceptions. Score both branches blind to metadata.
  Present only `prompt` or `projection`, and compare against `answer` or
  `projected`. Score SQL as ordered rows with totals and CSS as ordered
  strings. Compare games on the exact FEN piece-placement field. For ignore
  files compare the ignored paths in query order. Keep the two SQL tasks
  separate because their underlying commits overlap. Treat this public suite
  as development data. Keep future confirmation sources closed.
- Root JSON reports give counts, histograms, shortcut successes and token
  totals. `strong_joint` counts pairs. `correct_*` counts individual branches.
  `field_*` counts individual values, including one SQL total. `restore` in
  a history records rollback to a prior snapshot, which may remove a new key.
  `restored_existing` counts cases where a path appears on both sides of the
  rollback boundary. `survive` for long histories marks a separate final edit.
  Distance is measured in intervening operations. `checkpoint_distance` is
  in plies. Bindings are tracked properties, paths or pieces, with peak path
  count as a proxy for SQL. Depth counts savepoints or an intervention scope.
  These are task-local proxies. Do not pool them as a universal difficulty score.
- `notices/` contains the archive hashes, repository revisions and upstream
  notices. The [pinned source definitions](sources.py) use Bootstrap and Bulma
  under MIT, Cargo's MIT option, TypeScript under Apache-2.0, Django and Flask
  under BSD terms and the [Lichess exports](https://database.lichess.org/) under
  CC0. The [Git ignore templates](https://github.com/github/gitignore/tree/69439cbd0a51cfc2078162a8179bcfba68ceeb42)
  are CC0. Retain notices with derivatives. CSS rows point to a path and
  character offset. Commits and ordered per-row hashes identify Git sources.
  Game IDs hash the full SAN sequence without PGN headers. `SHA256SUMS` checks
  this bundle. Compare decompressed records across runs because gzip headers
  and wall times change.

The inputs occupy several GB, mostly bare Git clones. Sources must finish
before consuming logs. A GitHub tag archive with a changed digest requires
source review. The pilot fetched the same pinned inputs in stages, including
`--repo django` and `--repo flask` after the TypeScript clone finished.
Use `--limit 100` for smoke runs of `pilot.py` and `--limit 15` for `history.py`.

## Trace expansion

Keep the pilot outputs in place to exclude previously used inputs. The
expansion uses additional repositories and at most the first 125,000 game
lines per month. Supply pre-fetched clones or let the script fetch them.

```bash
uv run "$b/scale.py" "$d/input" "$d/scale" games --workers 8
for project in numpy rails pandas go spark; do
  uv run "$b/scale.py" "$d/input" "$d/scale" "$project"
done
uv run "$b/release.py" "$d/out" "$d/scale" "$d/expansion" numpy rails pandas go spark
(cd "$d/expansion" && sha256sum -c SHA256SUMS)
```

Combine expansion `text/*.jsonl.gz` only with pilot `text/C/*.jsonl.gz`.
The sidecars in `sources/` join by `id`. Game rows retain the month, digest of
the move sequence and opening group. SQL rows retain ordered Git commit IDs.
The release checks both raw hashes and selected prompts against pilot train
and diagnostic records. The PGN reader discards headers and excludes held-out
opening groups. Additional Git inputs are [NumPy](https://github.com/numpy/numpy),
[pandas](https://github.com/pandas-dev/pandas) and [Go](https://github.com/golang/go)
under BSD terms, [Rails](https://github.com/rails/rails) under MIT and
[Spark](https://github.com/apache/spark) under Apache-2.0. Keep `notices/`
with these files. Git logs use public paths and numerical line changes only.
Verify each revision and any bundled or historical license exceptions before
broader redistribution. No raw sources, datasets or private locations are
committed in this archive.
