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

## Rebuild the non-game extension

Keep the bare clones and pilot diagnostics from above. Clone
[dotnet/runtime](https://github.com/dotnet/runtime) separately for the
reserved Git histories. Its revision and MIT notice are pinned in `scale.py`.
Use a fresh directory for new outputs. The code never checks out repository
files or imports their modules. The locale parser reads regular archive
members into memory and ignores source plural expressions and headers.

```bash
git clone --bare --no-tags --single-branch https://github.com/dotnet/runtime.git "$d/input/runtime.git"
uv run "$b/withdraw.py" "$d/input" "$d/withdraw" flask runtime django cargo ts go pandas numpy spark rails
cp "$d/scale/spark-NOTICE" "$d/withdraw/"
uv run "$b/catalogs.py" "$d" "$d/catalogs.jsonl.gz"
uv run "$b/regional.py" "$d"
for sha in dd5776f650183c9172abe2a57313ed41619d41fb e1d37acce5dae468c414172be53b666d58d45be8 2ef784e3a4168bc2a43cd1b5b9839b6636f5899c; do
  curl -fsSL "https://codeload.github.com/unicode-org/cldr/tar.gz/$sha" -o "$d/input/$sha.tgz"
done
uv run "$b/locales.py" "$d"
uv run --no-sync python "$b/non_game.py" "$d"
```

Use the `text` column of `candidate.jsonl.gz` only. The Git ID joins to
`stop` in the matching `withdraw/` sidecar. These sidecars include
rejected rows and entire reserved projects. The message and CLDR IDs join
to `catalog-train.jsonl.gz` and `locales.jsonl.gz`. Keep all notices.
The [Unicode license](https://github.com/unicode-org/cldr/blob/2ef784e3a4168bc2a43cd1b5b9839b6636f5899c/LICENSE)
covers CLDR. Review bundled exceptions and translated text before wider use.
Recheck rights, near matches and overlaps with other mixtures separately.

For the exploratory Stack pass, use the original Stack v3 raw directory
from [#161](https://github.com/marin-community/marin-logbooks/issues/161)
and a fresh output object in the same east region. Run only where the source
terms and credentials permit. Set `raw` and `out` to those locations.
Apply the actual workspace revision in the notebook to recover the dependency
versions and submitted source. This pass writes restricted research records
separately. Only the aggregate counts entered the report.

```bash
uv run --no-sync iris --cluster=marin job run --target-cluster cw-us-east-02a --priority batch \
  --job-name state245-py8a --no-wait --tracking-category data-processing \
  --description "Measure method override and partial withdrawal yield from permissive Stack v3 snapshots" \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/245 \
  --enable-extra-resources --cpu 4 --memory 24GB --disk 20GB --timeout 1800 \
  --secret-behavior isolate --include 'logbooks/245-natural-state/inherit.py' --no-sync -- \
  uv run --no-project --python 3.12 --with ./lib/rigging --with pyarrow==22.0.0 \
  python "$b/inherit.py" "$raw" 8 "$out"
```

## Recompute evaluation

Use the Marin environment with `uv sync`, Iris access and the Hub tokenizer
files for the two exact commits in `compare.MODELS`. The original CPU pilot
ends before this section. Only the following evaluation uses GPUs.
Keep the directory name `regional` for the normalized secondary suite.
Use empty output directories when changing the source, tokenizer or model.
The client resumes a partial run by row ID. The commands below reuse two
time-limited endpoints. Launch only for an authorized evaluation with the
names free, or skip serving and use `stats.py` and `choice.py --report`
with the archived per-row records. GPU batching can change close decisions.

```bash
PYTHONPATH="$b" uv run --no-sync python - <<'PY'
from transformers import AutoTokenizer
import compare
for spec in compare.MODELS.values():
    name, revision = spec.split("@")
    AutoTokenizer.from_pretrained(name, revision=revision)
PY
for m in snow qwen; do
  uv run --no-sync python "$b/compare.py" "$d" "$m" --check
done
for m in snow qwen; do
  (
    bash "$b/serve.sh" "$m"
    uv run --no-sync python "$b/compare.py" "$d" "$m"
    uv run --no-sync python "$b/compare.py" "$d/regional" "$m"
    uv run --no-sync python "$b/compare.py" "$d" "$m" --prefill
    uv run --no-sync python "$b/choice.py" "$d" "$m"
  ) &
done
wait
uv run --no-sync python "$b/stats.py" "$d"
uv run --no-sync python "$b/stats.py" "$d/regional"
```

The first two losses from `stats.py` are artifact bits per UTF-8 byte
and changed-token nats per tokenizer token. The final column estimates
changed-span bits per byte. The regional suite has no prefill run.
In that case the prefill fields repeat the direct run and should be ignored.
The six numeric columns of `choice.py` count prompts, A preferences across
both orders, correct after averaging margins, correct in both orders,
pairs correct after averaging, and pairs correct in all four presentations.

## Mine CSS and HTML from the stitched code source

Use raw Stack v3 train snapshots at the pin identified above. The normalized
text already places files together, but raw file boundaries simplify resolving
relative references and retaining license metadata. As in the earlier CPU scan,
supply an authorized `raw` prefix from #161, a fresh `out` prefix in the same
region, and the dependency directory `$d/pw` prepared above. The broad HTML
census ran at `30b0f8ba32`, the first component pass at `db75ea10be` and
the first 64-shard pass at `5464ddcb6a`. The second 64-shard pass at
`1951fd5bde` accepts every license label and requires source markup.
Each enumerates sorted Parquet shard
midpoints. The first two read the same eight shards. Declare the matching
source and job arguments before submitting. Commands for a new run follow.

```bash
scan_styles() {
  uv run --no-sync iris --cluster=marin job run --target-cluster cw-us-east-02a \
    --priority batch --job-name "state245-$1" --replicas "$3" --no-wait \
    --tracking-category data-processing --description "Measure HTML and CSS linkage in Stack v3" \
    --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/245 \
    --enable-extra-resources --cpu 4 --memory 24GB --disk 20GB --timeout 1800 \
    --secret-behavior isolate --include 'logbooks/245-natural-state/inherit.py' \
    --include 'logbooks/245-natural-state/web_pairs.py' --no-sync -- \
    uv run --no-project --python 3.12 --with ./lib/rigging --with pyarrow==22.0.0 \
    python "$b/web_pairs.py" "$raw" "$2" "$out/$1.jsonl.gz" "${@:4}"
}
# Use the corresponding revision for each submission.
scan_styles web8a 8 1
scan_styles components8 8 1
scan_styles web64 64 8
scan_styles html64 64 8 --mode markup
# For a new web64 run on the latest extractor, use scan_styles web64 64 8 --mode pilot.
```

After each job succeeds, use the [documented local storage profile](../../docs/ops/coreweave-user-migration.md)
for the small projected files. Retain extraction outputs in their original
region. At the final research revision, replay the projections in networkless
Docker. Example commands use Bash brace expansion. The full CSS is private
input to the isolated browser, never interpolated into program text. Only
our static harness and allowed DOM tags execute. Do not open source HTML.

```bash
mkdir -p "$d/web64out"
uv run fsutil cp "$out/components8.jsonl.gz" "$d/components8.jsonl.gz"
uv run "$b/web_check.py" "$d/pw" "$d/components8-replay.jsonl.gz" "$d/components8.jsonl.gz"
uv run --no-sync python "$b/web_quality.py" "$d/components8-replay.jsonl.gz"
uv run "$b/web_priority.py" "$d/pw" "$d/components8.jsonl.gz" "$d/components8-replay.jsonl.gz" "$d/priority8.jsonl.gz"
uv run fsutil cp "$out"/web64-{0..7}.jsonl.gz "$d/web64out/"
uv run "$b/web_scale.py" "$d/web64out" "$d/pw" --prefix web64
uv run "$b/web_pack.py" "$d/web64out" "$d/components8.jsonl.gz"
mkdir -p "$d/html64out"
uv run fsutil cp "$out"/html64-{0..7}.jsonl.gz "$d/html64out/"
uv run "$b/web_scale.py" "$d/html64out" "$d/pw" --prefix html64
uv run "$b/web_pack.py" "$d/html64out" "$d/components8.jsonl.gz"
uv run "$b/web_supply.py" "$d/html64out" "$d/components8.jsonl.gz" "$d/web64out/web-text.jsonl.gz"
```

Use clean, separate directories for the two passes. The markup-only
pass retains license metadata and excludes generated selector probes.
The supply audit checks each selected text against its paired branches
and its source split. It partitions the 64 sorted source shards into
interleaved pools, then reapplies signature deduplication and the
repository cap per pool. Context deduplication and reserve exclusions stay
global. Compare summed counts across pool sizes to measure duplication
within this sample. These are dependent subsamples.

Use only `web-text.jsonl.gz` for candidate text. `web-pairs.jsonl.gz` includes
reserved items, rejected examples, competing treatments and source metadata.
The `id` joins both files. Join `page` to the original component record to
recover per-sheet paths as hashes, content IDs, commit and repository IDs.
The CSS location is a zero-based stylesheet and rule index. The generated
document contains only the matched rule projection. `sheet` in its event
trace means the projected stylesheet, `element` the selected node.
`priority` and `removal` are alternatives on the same input. `selector`
uses generated markup. `markup` uses real tag, ID and class attributes.
No source scripts, free text or event handlers enter the exported projection.
Keep these research artifacts access-controlled. Verify the underlying
licenses and retain required source notices before any distribution.
