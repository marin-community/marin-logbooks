# Long-context evaluation coverage and decontamination infrastructure — audit

Scope: what Marin can measure today for long-context extension (LCE), and what it can decontaminate
against. Every claim cites a file and line in `/Users/benfeuer/Documents/marin` unless marked
**unverified**. License and dataset-availability facts were checked against the public Hugging Face
and GitHub APIs on 2026-12-19 and are marked with the repo they come from.

Read-only audit. No cluster jobs, no object-storage listings, no credentials were used.

---

## Part A — Long-context evaluation coverage

### A.0 Where the catalog lives and how a run is named

The catalog is code, not data: `experiments/evaluation/catalog.py:56-100` lists the benchmark
*families* it aggregates, and `evaluation_benchmarks()` (`catalog.py:107-118`) returns
`dict[benchmark name] -> EvaluationBenchmark`. Each family module exposes `benchmarks()` and is
responsible for its own pins, protocols and population. The current catalog holds **107 benchmark
names** (measured by calling `evaluation_benchmarks()` in this checkout).

Selection resolution (`experiments/evaluation/evals.py:125-142`):

1. a named entry in `experiments/evaluation/configs/evaluations.yaml` (`EVALS`), else
2. a bare catalog benchmark name (`evaluation_benchmarks()`), else
3. a suite name (`SUITES`, `evaluations.yaml:303-341`; `standard` includes `mrcr` and `graphwalks`
   at lines 339-340 but **not** `longbench-v2`, `gpqa` or `imo-answerbench`).

So `--evals mrcr` selects the default protocol variant, while `--evals mrcr-32k` selects the YAML
entry that pins protocol `32k` (`evaluations.yaml:162-167`). A protocol that has no YAML entry can
only be reached through an `--evaluation-config` document.

Execution is the curated TaskSpec path, not Harbor: `experiments/evaluation/README.md:100-110`
describes corpora compiled by TaskCompendium, and the exported datasets are run by
`marin.rollouts.evaluation` (see `docs/explanations/evaluation.md`). Benchmarks that need an agent
loop instead live in `experiments/evaluation/benchmarks/agentic.py`; none of the six benchmarks in
this audit are agentic.

### A.1 MRCR — in the catalog, but only up to the 64K bucket

**Identity**

| Item | Value | Source |
| --- | --- | --- |
| Module | `experiments/evaluation/benchmarks/long_context.py` | `long_context.py:4` |
| Builder | `mrcr_source(*, name, max_context)` | `long_context.py:93-141` |
| Catalog entries | `mrcr`, protocol variants `evalchemy`, `32k`, `65k` | `long_context.py:203-216` (measured) |
| YAML keys | `mrcr-32k`, `mrcr-65k` | `evaluations.yaml:162-167` |
| Source | `openai/mrcr` @ `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`, 6 parquet files: `2needle/2needle_{0,1}`, `4needle/4needle_{0,1}`, `8needle/8needle_{0,1}` | `long_context.py:52-61` |
| Population | 2,400 rows (pinned, full) | `docs/references/evaluation-tasks.md:342` |
| Protocol version | `2026.11.24` | `long_context.py:118` |
| Operation | `CHAT_GENERATION`, final answer only, history reasoning emptied | `long_context.py:119`; `lib/taskcompendium/.../evalchemy/long_context.py:88-96` |
| Sampling | temperature/top_p/top_k `None` (served defaults), `max_tokens=4096`, `enable_thinking=False` | `long_context.py:120-127` |
| Trials | 1 | `long_context.py:128` |
| Metrics | `accuracy` (continuous, higher better), `prefix_hit_rate` (binary); primary `accuracy`; summary MEAN | `long_context.py:129-134` |
| Grader | `BASIC_GRADER` packaged scorer `mrcr` | `long_context.py:113`; scorer `lib/taskcompendium/.../scorers/long_context.py:36-43` |
| Dashboard metric | run metric `mrcr_accuracy` canonicalized to `accuracy` | `lib/evalrecords/src/evalrecords/metric_selection.py:44-45, 90-93` |

**Which variant/version.** This is OpenAI's open MRCR ("multi-round co-reference resolution",
`openai/mrcr`), MIT-licensed and ungated (HF API: `cardData.license = "mit"`, repo sha equals
`MRCR_REVISION`). The dataset card credits the eval to Gemini's long-context paper (arXiv 2409.12640)
and states the file set is 2/4/8 needles. Those six parquet files are the repo's entire data set at
that revision (HF API `siblings`: `README.md` plus the six parquets), so no other needle count is
reachable from this pin (`long_context.py:54-61`).

**Length buckets.** Buckets are assigned from the *official* o200k token count of the whole prompt
JSON plus the answer (`lib/taskcompendium/.../evalchemy/long_context.py:30-45`), then mapped to the
published bins by `mrcr_bin`:

- `MRCR_BIN_UPPER_BOUNDS = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)`
  (`scorers/long_context.py:15`), with the implicit first bin starting at 4,096 (`mrcr_bin`,
  lines 26-33) — so the buckets are 4–8k, 8–16k, 16–32k, 32–64k, 64–128k, 128–256k, 256–512k,
  512k–1M.
- `MRCR_NEEDLE_COUNTS = (2, 4, 8)` (`scorers/long_context.py:16`).
- `MRCR_COHORT` declares one `TaskGroup` per (bin, needles) pair with
  `minimum_context=<bin upper>` and round-robin ordering: 8 × 3 = **24 groups**
  (`long_context.py:64-75`).

**How a run actually selects buckets — the important part.** Selection clamps the model window to
the protocol window and then drops groups whose `minimum_context` exceeds it:

- `lib/taskcompendium/src/taskcompendium/evaluation/selection.py:330-331`:
  `if protocol.context_window is not None: context_window = min(context_window, protocol.context_window)`.
- `selection.py:287`: `group.minimum_context <= context_window`.
- `lib/evalrecords/src/evalrecords/policy_runs.py:137-138`: a declared protocol window **replaces**
  the served window outright (`effective_context_window` returns `protocol_window`).

Consequences, all reachable from the three `max_context` values at `long_context.py:146-148`:

| Catalog variant | `protocol.context_window` | Active bins | Active groups | Effective window on any model |
| --- | --- | --- | --- | --- |
| `MRCR-32k` | 32,704 | 4–8k, 8–16k | 6 | 32,704 |
| `MRCR-65k` | 65,472 | + 16–32k | 9 | 65,472 |
| `MRCR` (default) | 73,728 | + 32–64k | 12 | 73,728 |

Items in the 64–128k bin and above match no active group and are recorded as excluded with reason
`group_filter` in the selection ledger — they do not silently shorten the prompt and they do not
error (`experiments/evaluation/test_corpus_selection.py:229-266` asserts exactly this behaviour, and
`:270-284` asserts every row is accounted for when nothing fits).

**So: a run at 128k+ is not configured anywhere today.** Two independent caps apply:

1. No variant declares a window above 73,728 tokens (`long_context.py:146-148`), so bins ≥ 131,072
   never activate.
2. The protocol window overrides even a 262k-token model (`policy_runs.py:137-138`), so a 262k model
   (`experiments/evaluation/serve/models/Qwen/Qwen3.5-35B-A3B-262K.yaml`) spends at most 73,728
   tokens of its window on MRCR.

A model served *below* 73,728 is rejected for `mrcr` outright — `_incompatibility` returns
`"served at N, below benchmark window M"` (`experiments/evaluation/policy/plan.py:157-162`) — which
is why the 32k/65k variants exist.

To add a 128k bucket, the arithmetic from the existing variants is: `window ≥ bin_upper +
max_tokens + context_reserve`, i.e. `131072 + 4096 + 64 = 135,232`; the 64–128k bin needs a served
window of at least that. Code changes needed (all small):

- `experiments/evaluation/benchmarks/long_context.py:144-148` — add
  `mrcr_source(name="MRCR-128k", max_context=135232)` to `sources()`.
- `long_context.py:203-216` — add the matching `fixed_benchmarks([...], "128k", {"MRCR-128k": "mrcr"})`.
- `experiments/evaluation/configs/evaluations.yaml:162-167` — add the `mrcr-128k` entry
  (`benchmark: mrcr`, `protocol: 128k`).
- `experiments/evaluation/policy/campaigns`/policy version YAMLs if the new variant should be part
  of a released policy (`experiments/evaluation/policy/versions/marin_2026_12_10/evaluations.yaml:101-105`
  currently pins only the default `mrcr` and `longbench-v2` thinking).
- Nothing in `lib/` needs to change: the bins and grader already cover up to 1,048,576
  (`scorers/long_context.py:15`).

**Metric definition and caveats.**

- Per item, `accuracy` is a `difflib.SequenceMatcher` ratio between the response and the expected
  string *after* stripping a random nonce; a reply that does not start with the nonce scores 0
  (`scorers/long_context.py:36-43`). `prefix_hit_rate` records whether the nonce was echoed.
- The headline is a **row mean**, so 64–128k rows contribute as much as 4–8k rows; the (bin, needles)
  cell means are separate summaries with no equal-weighting of cells
  (`docs/references/evaluation-tasks.md:446-448`).
- `docs/evaluations/runtime.md:149` lists MRCR under the `OutputFit.REQUIRE` ("full-budget fit")
  policy. The code does not: `mrcr_source` sets no `context_policy`, and `ContextPolicy.output_fit`
  defaults to `OutputFit.SHRINK` (`lib/taskcompendium/src/taskcompendium/evaluation/spec.py:324`),
  so MRCR *shrinks* `max_tokens` per item (test asserts `max_tokens == 4006` for a 12,314-token
  prompt in a 16,384 window: `test_corpus_selection.py:246-248`). **That doc line is stale for MRCR**
  (it is correct for GraphWalks, which does declare `OutputFit.REQUIRE`,
  `long_context.py:77-90`). Practical effect: length-stop counts matter for MRCR —
  check `length_stop_fraction` (`docs/references/evaluation-tasks.md:455-459`).
- The default variant's 73,728 window is the reason a 128k model's MRCR number is *not* a 128k
  number; any LCE comparison that quotes "MRCR" is quoting 4–64k.

### A.2 RULER — absent from the catalog

`rg -i ruler` over all `.py`/`.md`/`.yaml` outside `lib/iris/src/iris/rpc/*.py` (protobuf blobs) and
front-end CSS/JSX returns **no hits**. There is no module, no protocol, no decontamination source and
no config entry.

Facts that matter for adding it:

- RULER is a *generation harness*, not a fixed dataset. `NVIDIA/RULER` is Apache-2.0 (GitHub API,
  `license.spdx_id = "Apache-2.0"`, not archived). Its 13 tasks are declared in
  `scripts/synthetic.yaml` (13 `synthetic` entries in `scripts/config_tasks.sh`):
  `niah_single_1/2/3`, `niah_multikey_1/2/3`, `niah_multivalue`, `niah_multiquery`, `vt`, `cwe`, `fwe`,
  `qa_1`, `qa_2`.
- Its haystacks come from Paul Graham essays (NIAH), SQuAD and HotpotQA (QA), per the upstream README
  "Download data" section.
- Adding it to the catalog is therefore *not* a "pin a HF repo" job: it needs a pinned rendered task
  set (a fixed seed, `num_samples=500` per task per `config_tasks.sh`) published as an immutable
  corpus, plus a scorer for the per-task metrics (RULER reports per-task scores and a weighted
  average in its own `eval/` scripts).

Minimum viable RULER entry, concretely: publish 13 tasks × N samples at a pinned length ladder as a
JSON/parquet artifact; add `experiments/evaluation/benchmarks/ruler.py` with a `benchmarks()` that
returns one protocol per length bucket (RULER's own ladder is 4k…128k); add the loader/scorer under
`lib/taskcompendium/src/taskcompendium/importers/`; register the family in
`experiments/evaluation/catalog.py:56-100`.

### A.3 LongBench v2 — in the catalog, with length strata and pre-truncated prompt rungs

| Item | Value | Source |
| --- | --- | --- |
| Module | `experiments/evaluation/benchmarks/longbench.py` | `longbench.py:4` |
| Builder | `longbench_source(protocol_name, sampling, seed)` | `longbench.py:70-114` |
| Catalog entry | `longbench-v2`, protocols `no-thinking` (seed `None`) and `thinking` (seed 42) | `longbench.py:117-121` (measured) |
| YAML key | `longbench-v2-thinking` | `evaluations.yaml:168-170` |
| Source | `zai-org/LongBench-v2` @ `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`, file `data.json`, streamed with `ijson` | `longbench.py:40,88`; `importers/longbench_v2.py:47-53` |
| Population | 503 multiple-choice items | `docs/tutorials/run-lm-evals.md:69` |
| Length strata | labels `short`, `medium`, `long` (`LONGBENCH_V2_LENGTHS`), plus difficulty and domain labels | `importers/longbench_v2.py:31-34, 85-90` |
| Protocol version | `2026.11.13` | `longbench.py:101` |
| Sampling | `no-thinking`: T=0, `max_tokens=4096`, thinking off. `thinking`: T=1.0, top_p 0.95, top_k 20, `max_tokens=32768` | `longbench.py:50-67` |
| Metric | `accuracy` (binary), MEAN | `longbench.py:105-107` |
| Truncation | each item ships the full prompt plus middle-truncated copies at
  `round(120_000 × 1.25^k)`, k ∈ [-12, 9] (~8K…894K o200k tokens); a run sends the largest variant that fits | `importers/longbench_v2.py:42-44, 94-127`; `docs/tutorials/run-lm-evals.md:71-77` |

This is the only *long-context* benchmark in the catalog with ranked pre-truncated prompt
variants selected by the served context, via `prompt_selection="fit_context"`
(`docs/evaluations/runtime.md:150`, `importers/longbench_v2.py:121`; the only other `fit_context`
user in the tree is the MMLU-Pro few-shot ladder,
`lib/taskcompendium/src/taskcompendium/importers/evalchemy/reasoning.py:229-245`). It is also the
benchmark whose corpus already carries the raw
`context` text — but see Part B: that corpus is for *evaluation*, not for decontamination, and
LongBench v2 is not registered as a decon source.

Caveat: `longbench-v2` is **not** in the `standard` suite (`evaluations.yaml:303-341`) and lands in
Evaldash's "Other" column bucket, not "Long context": `EVAL_SUITES["Long context"] = ("mrcr",
"graphwalks")` (`infra/marina/apps/evaldash/metrics.py:95`). LongBench v2 and GPQA/IMO charts have to
be picked by hand.

### A.4 AA-LCR — not in the eval catalog at all; it *is* in the decontamination corpus

Catalog: absent. `evaluation_benchmarks()` has no `aa-lcr` key and no benchmark module references it;
the only real hits for `rg -i "aa-lcr|aalcr|aa_lcr"` in the checkout are in the decontamination corpus
(`experiments/datakit/decontam/prepare_eval_corpus.py:247-259`; the remaining matches are protobuf
blobs under `lib/iris/src/iris/rpc/` and front-end assets).

Decon corpus (not an evaluation): `AA_EVALS` includes

```python
AAEvalConfig(
    name="AA-LCR", subdir="aa_lcr",
    source_revision="bdae010bbce259820c0e34c1d7cce210d966fb75",
    expected_records=100, official_records=100,
    hf_id="ArtificialAnalysis/AA-LCR", subset=None, split="test",
    text_fields=("question", "answer"),
    coverage_note="All public questions and answers. Public source documents are prompt context and are not indexed.",
)
```
(`prepare_eval_corpus.py:247-259`.)

**Correction (2026-12-19 21:40, coordinator relay):** AA-LCR **does** publish its report documents —
they are the `extracted_text/AA-LCR_extracted-text.zip` archive in the same Apache-2.0 repo. The
`coverage_note` above ("are not indexed") describes *our build*, not upstream availability: the
loader reads only `AA-LCR_Dataset.csv`, so the documents are downloadable and indexable, and simply
never fetched. The decontamination gap is therefore ours to close, not a licensing or availability
limit. Read the note as "the current decon build indexes questions only".

Verified facts (HF API): `ArtificialAnalysis/AA-LCR` is **Apache-2.0**, ungated; files are
`AA-LCR_Dataset.csv` and `extracted_text/AA-LCR_extracted-text.zip`; the card says 100 questions over
document sets averaging ~100k tokens. The pinned revision `bdae010…` was last modified
**2025-12-08**; the live repo head is `9a77ef56…` (2026-09-04) and its card announces **Version 1.1**
with "sixteen corrected answer keys". So the decon corpus indexes the **v1.0** question/answer set.
The loader reads only the CSV via `load_dataset(..., split="test")`
(`prepare_eval_corpus.py:487`), i.e. the documents zip is published but never downloaded by our build.

What adding AA-LCR to the *evaluation* catalog needs (all paths named):

1. `lib/taskcompendium/src/taskcompendium/importers/aa_lcr.py` (new): pin `ArtificialAnalysis/AA-LCR`
   at a 40-char commit; read `AA-LCR_Dataset.csv` for question/answer and join the
   `extracted_text/AA-LCR_extracted-text.zip` documents per question; render the upstream prompt
   (AA publishes its harness in their `artificialanalysis` eval repo — **unverified** here, check
   before writing the prompt); build a `TaskSpec` with the document set as the chat context.
2. A scorer: free-text LCR answers, so either an LLM judge rubric (`requires_judge=True`, pattern
   `benchmarks/simpleqa.py`) or the paper's exact-match/containment check. Register it in
   `lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/main.py` and
   `.../evalchemy/grader.py` if it is a packaged scorer.
3. `experiments/evaluation/benchmarks/aa_lcr.py` (new) or a function in `long_context.py`: an
   `EvaluationProtocol` with `context_window` set large enough for ~100k-token document sets
   (mirroring `longbench.py`), `max_tokens` matching AA's harness, and the metric.
4. `experiments/evaluation/catalog.py:17-27, 56-100`: import the module and add it to the family list.
5. `experiments/evaluation/configs/evaluations.yaml`: an optional named entry and suite membership.
6. Tests: `lib/taskcompendium/tests/test_evalchemy_aa_lcr.py` (prompt rendering vs. a copied reference
   output; scorer cases for correct/incorrect/unparseable) per
   `docs/tutorials/add-evaluation.md:44-52`.
7. Validation per `.agents/skills/add-eval/SKILL.md`: reference implementation pinned, local corpus
   build compared character by character, `--limit 50` smoke on `qwen3-0.6b`, full-population run,
   20-response grader spot check.

Blocker to flag up front: AA's harness/prompt is not vendored in this repo, and the pinned decon
revision predates the v1.1 answer-key corrections — pin a specific revision and say which one.

### A.5 GPQA — two independent protocols

| Entry | Kind | Source | Protocol | Metric |
| --- | --- | --- | --- | --- |
| `gpqa-diamond` | generative MCQ | `Idavidrein/gpqa` @ `83022cef…`, `gpqa_diamond.csv` (`reasoning.py:45,190`) | `CHAT_GENERATION`, thinking on, `max_tokens=None` (run cap), trials **3** and **1** (`reasoning.py:162-179, 199-200`) | `accuracy` (`reasoning.py:175`) |
| `gpqa` | likelihood, partitions `diamond`/`main`/`extended` | same repo, `gpqa_{diamond,main,extended}.csv` (`reasoning.py:78-88`) | `CHOICE_LIKELIHOOD` with `gpqa_likelihood_template()` | `acc_norm,none` (character-normalized), i.e. "normalized_accuracy" (`reasoning.py:56,84`) |

Both are registered through `fixed_benchmarks(..., names={"GPQADiamond": "gpqa-diamond", "leaderboard_gpqa": "gpqa"})`
(`reasoning.py:222`). `gpqa-diamond` is in the `standard` suite (`evaluations.yaml:334`); the
likelihood `gpqa` is not. Trial-count selection is validated in
`experiments/evaluation/test_one_trial_variants.py:13-45`.

GPQA Diamond is also a decontamination source (AA corpus, `prepare_eval_corpus.py:288-300`) and a
`micro210` reference (`pinned_references.py:69`).

### A.6 IMO AnswerBench — judged short answers

| Item | Value | Source |
| --- | --- | --- |
| Module | `experiments/evaluation/benchmarks/imobench.py` | `imobench.py:4-10` |
| Builder | `answerbench_source(*, trials)` → `_source(...)`, `benchmark="IMO-AnswerBench"` | `imobench.py:117-130` |
| Catalog entry | `imo-answerbench`, protocols `evalchemy` with trials **4** and **1** | `imobench.py:149-159` |
| Source | `https://raw.githubusercontent.com/google-deepmind/superhuman/9b620a92…/imobench/answerbench_v2.csv`, SHA-256 pinned | `imobench.py:43-45, 79-86` |
| Population | 399 problems (malformed `algebra-036` rejected) | `imobench.py:118` |
| Sampling | served defaults, `max_tokens=None`, thinking on | `imobench.py:96-105` |
| Judge | `requires_judge=True` — the run's judge, with the paper's autograder prompts; scores are comparable only under the same judge | `imobench.py:6-9, 92` |
| Metric | `accuracy` (binary), MEAN; groups per `problem_id` and `category` | `imobench.py:128`; `importers/imobench.py:219-224` |

Note this is the *answer* benchmark only. `imo-proofbench` is a judged proof score over 7
(`imobench.py:133-146`). `imo-leanproofbench` exists in the catalog but is declared in the Lean family
(`experiments/evaluation/benchmarks/lean.py:28-31, 147-152`), not here — it is graded by Lean kernel
replay, not by a judge, and is not long-context coverage.

### A.7 Coverage verdict

| Benchmark | In eval catalog | Long-context relevant config | Length buckets available today |
| --- | --- | --- | --- |
| MRCR | yes (`mrcr`) | `max_tokens=4096`, thinking off | 4–8k, 8–16k, 16–32k, 32–64k (24 groups, 12 active at the default window) |
| RULER | **no** | — | none |
| LongBench v2 | yes (`longbench-v2`) | prompt variants 8K…894K, `fit_context` | short/medium/long labels + per-run truncation rung |
| AA-LCR | **no** (decon corpus only) | — | none |
| GPQA | yes (`gpqa-diamond`, `gpqa`) | n/a | n/a |
| IMO AnswerBench | yes (`imo-answerbench`) | `max_tokens=None` | n/a |

Long-context *coverage* in the catalog is therefore MRCR (≤64K) + LongBench v2 + GraphWalks
(`graphwalks`, 128k/256k–1M files, F1 metric, `long_context.py:149-199`) + NUPA
(`nupa-loose`/`nupa5k-loose`) + PDBThink + LEXam. There is **no 128K–1M needle-retrieval
measurement** and **no AA-LCR measurement**.

### A.8 How results are recorded and published (so a mixture proposal can name commands)

Producer side:

- Every evaluation writes `{records_prefix}/{run_id}/record.json`
  (`experiments/evaluation/README.md:140-158`; `docs/tutorials/run-lm-evals.md:282-300`).
- Prefixes (`lib/evalrecords/src/evalrecords/records.py:31-42`): GCP default
  `gs://marin-eval-metadata/evals`; **CoreWeave `s3://marin-us-east-02a/marin/evals`** (where
  `cw-*` runs write); two legacy roots. Evaldash scans all four.
- The result directory holds a FineStore archive: `samples`, `evaluation_attempts`,
  `evaluation_selection`, `evaluation/run.json`, `steps`, `rollouts_v1`
  (`experiments/evaluation/README.md:160-172`).
- Producer metric maps are intentionally empty; scores are derived downstream
  (`README.md:150-160`, `docs/explanations/evaluation.md` "Score computation").

Consumer side: Evaldash ingests records + archives into its own Postgres catalog and serves
`/evaldash/` on `marina.oa.dev` (`infra/marina/apps/evaldash/README.md:1-40`). It reconciles metric
aliases — including MRCR's `mrcr_accuracy` → `accuracy` — and refuses to compare runs whose recorded
corpus identities differ (`evaldash/README.md:30-33`).

Commands a proposal should name:

```bash
# Plan first (prints selections, excludes anything the model cannot serve).
uv run python -m experiments.evaluation.cli launch \
  --model <model-key> \
  --evals mrcr,mrcr-32k,mrcr-65k,longbench-v2,longbench-v2-thinking,gpqa-diamond,gpqa,imo-answerbench \
  --platform gpu --accelerator H100x8 --federated_cluster cw-us-east-02a \
  --run-id lcemix-<date> --version <label> --dry-run

# Submit the same command without --dry-run, then read derived scores:
uv run python -m experiments.evaluation.cli scores s3://marin-us-east-02a/marin/evals/<run_id>
```

Metrics to compare, per benchmark (all MEAN over scored rows unless said otherwise):

| Benchmark | Headline key | Also read |
| --- | --- | --- |
| `mrcr` / `mrcr-32k` / `mrcr-65k` | `accuracy` (from `mrcr_accuracy`) | `prefix_hit_rate`; per-cell (bin × needles) group means; `length_stop_fraction` |
| `longbench-v2`, `longbench-v2-thinking` | `accuracy` | coverage per `short`/`medium`/`long`; which truncation rung was used (it changes with the served window) |
| `gpqa-diamond` | `accuracy` (3 trials) | trial dispersion; per-category groups |
| `gpqa` | `normalized_accuracy` (`acc_norm,none`) | raw `acc` |
| `imo-answerbench` | `accuracy` | judge identity from the record; `length_stop_fraction` |

Comparison hygiene: two runs are only comparable when protocol identity matches; the policy planner
records exclusions and reason codes per evaluation (`plan.py:157-200`), and the selection ledger keeps
every exclusion (`evaluation_selection`). For an LCE claim, quote coverage next to the score, because
MRCR silently loses bins above the protocol window.

---

## Part B — Decontamination infrastructure

### B.1 The datakit decontamination stage

**Location.** Implementation `lib/marin/src/marin/datakit/decon.py` (832 lines), key machinery
`lib/marin/src/marin/datakit/decon_keys.py`, wiring
`experiments/datakit/reference_pipeline.py:749-830`, policy constants
`experiments/datakit/decontam/config.py`, models
`experiments/datakit/decontam/encoder_models.py`. Research/measurements:
`experiments/datakit/decontam/encoder/README.md`.

**Input format.** Two inputs, both parquet:

1. *Normalized source shards* — `NormalizedData.main_output_dir`, each row at least `id` and `text`
   (`decon.py:491-516` reads `columns=["id","text"]`; `decon.py:602-612` enumerates the shards).
   Shard basenames must be unique because outputs reuse them (`decon.py:602-612`).
2. *The eval item table* — one row per eval record, schema at `decon.py:94-108`:
   `id, eval, suite, question, choices(list), answer, prompt, passage, choices_mode, reason`.
   Built by `experiments/datakit/decontam/items.py` from three required corpora: the AA Intelligence
   Index v4.1.1 set, the Uncheatable subsets, the lm-eval-harness tasks
   (`prepare_eval_corpus.py:1-56`), plus the "atlas" pinned references
   (`pinned_references.py`). Version identity: `ITEMS_VERSION = "{EVAL_CORPUS_VERSION}+{COVERAGE_VERSION}+r{ITEM_BUILDER_REVISION}"`
   (`items.py:85-87`), directory `datakit/decontam/items/<version>` (`items.py:87`).

**Matching method.** Two stages. It is *not* n-gram overlap with a threshold; it is a rarest-window
key filter followed by a learned pair classifier.

Stage 1 — keys (`decon_keys.py`):

- Text is reduced to a stream: lowercase letters and digits after NFKC folding, LaTeX commands
  removed (`decon_keys.py:82-85` `text_stream`). Punctuation, spacing and markup therefore do not matter.
- Window width `WINDOW = 20` characters (`decon_keys.py:37`). Up to `WINDOWS_PER_ITEM = 16`
  candidate windows per item (`:48`).
- Each item gets up to three streams: the question; the question + letter-free choices when the
  question is shorter than a window; the passage (*and only when no reference record holds its key*)
  (`decon_keys.py:108-115`; `encoder/README.md:9-17`).
- The key is the **rarest** window counted over *reference shards* — 2 shards per source, fixed seed
  (`config.py:33-35`; `decon.py:360-430`). Windows that all of an eval's items share (the prompt
  template) are excluded before choosing (`decon_keys.py:171-193` `template_bounds`, called from
  `decon.py:330-340`), and ties go to the window the fewest *other items* hold
  (`decon.py:211-219` `shared_holders`).
- Records are read three ways: as-is, JSON-unescaped once, twice (`ESCAPE_DEPTH = 2`,
  `decon_keys.py:43`), because `\n` before a word otherwise reads as a LaTeX command and hides a
  third of a JSON dump's windows (`encoder/README.md:22-25`).
- Records longer than `MAX_DOC_CHARS = 5_000_000` are read in overlapping pieces
  (`decon_keys.py:49,75`, `decon.py:500-504`); excerpt windows are 1,500 chars before and 3,000 after
  the hit (`decon_keys.py:73-74`).
- A 2^26-bit (64 MB) hash pre-filter cuts the table lookup ~14× (`decon_keys.py:50-53`).

Stage 2 — scoring (`decon.py:447-478, 648-676`, `encoder_models.py`):

- `PairScorer` protocol (`decon.py:437-449`) scores each (item, excerpt) pair. The production scorer is
  `EncoderModels`: two seeds of a fine-tuned `mmBERT-base` sequence classifier, 1024 input tokens,
  batch 64, mean of the seeds' `label_q` probabilities (`encoder_models.py:22-27, 40-89`); models live
  at `datakit/decontam/models/{encoder-it16-s0,encoder-it16-s1}` with `MODELS_VERSION="it16-s0-s1"`
  (`config.py:19-22`). All later models score only pairs the first model rates ≥ 0.01
  (`encoder_models.py:24-27`).

**How benchmark texts are supplied.** Only through the item table. Concretely:

- AA Intelligence Index v4.1.1 benchmarks: `prepare_eval_corpus.py:186-321` (`AA_EVALS`), each entry a
  pinned HF commit (or URL + SHA-256 for non-HF sources) with `expected_records` / `official_records`
  and a `coverage_note`; `load_dataset(..., revision=...)` at `:487`. Mandatory: a count mismatch
  aborts preparation (`prepare_eval_corpus.py:19-24`).
- Uncheatable Eval subsets pinned to an upstream commit (`prepare_eval_corpus.py:10-13`,
  `experiments/datasets/uncheatable.py`).
- lm-eval tasks from `experiments/evals/task_configs.py`: test split, else validation, else train
  (`prepare_eval_corpus.py:26-33`); a fixed leaf-task count per task (`LMH_LEAF_TASK_COUNTS`), with an
  explicit best-effort exclusion table for tasks that cannot load on `datasets` 4 (`:44-55`).
- Atlas pinned references (`pinned_references.py:54-137`): 10-row `micro210-<benchmark>` task specs
  from `open-athena/Marin-Micro-Eval-210`, plus SWE-bench variants and one RL holdout.

New benchmark text therefore requires *rebuilding the item table* — a per-region copy of one build
(`items.py:28-40`) — not just adding a flag.

**How items are flagged and how consumers filter.**

- Marks are a co-partitioned attributes dataset, one file per input shard, schema at
  `decon.py:109-117`: `id, partition_id, contaminated(bool), max_score, matched_items(list)`
  (version `v6`, `decon.py:81`). A record is contaminated when its best pair score ≥ cutoff
  (`decon.py:518-544`). Cutoff `CUTOFF = 0.6` (`config.py:27-31`), chosen by the pre-registered rule in
  `encoder/README.md:172-182`.
- A flagged sample of up to `FLAGGED_SAMPLE_SIZE = 8` records per shard keeps the best excerpt for
  human review (`decon.py:117-125`; `config.py:36`).
- Store-side filtering is a row-level drop keyed by `id`, inside the co-partitioned join:
  `experiments/datakit/store/datakit_store.py:141-144` reads `["id","contaminated"]`, and
  `:302, 338-340` drops the document (`contaminated_dropped` counter at `:237-245`). Wrong or
  misaligned inputs raise (`:306-357`), so filtering cannot silently change population.
- SFT stores filter the same way in `experiments/sft_new_mix/decontaminate_1005.py:1-50, 182-215`.
- A lighter pattern exists for non-store caches: `experiments/tokenize/smoke_test_decon_filter_store.py:1-80`
  loads contaminated ids into a set and filters the tokenize attributes before `build_from_datasets`.

### B.2 Other overlap tooling usable for benchmark decontamination

| Tool | What it does | Params / cost | Fit for benchmark decon |
| --- | --- | --- | --- |
| `decon` (above) | rarest 20-char key → encoder | see B.4 cost | **the intended tool** |
| Exact dedup — `experiments/datakit/global_exact_dedup.py:1-30` | record IDs are content hashes, so equal IDs are exact duplicates; keeps the first occurrence; version 3 | cheapest pass; a shuffle over IDs (`:84-170`) | catches only byte-identical (post-normalization) copies of a whole record; a benchmark question embedded in a longer doc is invisible |
| MinHash + LSH — `lib/marin/src/marin/processing/classification/deduplication/fuzzy_minhash.py` | threshold fuzzy dedup within a store | `num_perms=286`, `num_bands=26`, `ngram_size=5`, `text_cap_chars=500_000`, seed 42 (`:143-145`); 5-gram shingles on cleaned text (`:152-172`) | compares documents *to each other inside the store*; it does not take an external reference set, so it cannot decontaminate against a benchmark |
| Cluster verify — `.../cluster_verify.py:259-320` | full-text confirmation of fuzzy clusters, keeping `dup_jaccard` (`:68,201`) | extra materialize + solve pass | same limitation: intra-store only |
| Atlas "exact rules" | question + every choice block match on the same pairs | reported recall 45%/68% at lower precision than the classifier at 0.9 (`encoder/README.md:296-302`) | a cheap sanity check, not a replacement |

So: exact dedup and MinHash are **dedup**, not decontamination. The only external-reference matcher
in the repo is `marin.datakit.decon`. The task-curation side says the same thing about itself:
"These rules provide exact overlap checks, not semantic decontamination"
(`docs/references/task-curation.md:155`).

### B.3 What is registered today for the four long-context benchmarks

| Benchmark | Registered decon source? | What text is indexed | Coverage of the contamination surface |
| --- | --- | --- | --- |
| MRCR | **yes, but tiny**: `micro210-mrcr`, 10 records from `open-athena/Marin-Micro-Eval-210` @ `4564ed08…` (`pinned_references.py:54-76, 79-93`, `"mrcr"` at `:71`) | `TextPolicy.TASK_SPEC`: the task's system+user message texts only (`pinned_references.py:164-181`) | 10 of 2,400 published prompts; assistant turns of the multi-turn haystack are **not** extracted (`:173-176` filters `role in {"system","user"}`) |
| RULER | **no** | — | none; and RULER has no fixed corpus to register (A.2) |
| LongBench v2 | **no** | — | the 503 `context` documents are not in `AA_EVALS`, not in `task_configs.py`, not in the atlas catalog |
| AA-LCR | **partially**: `AAEvalConfig(name="AA-LCR")`, 100 rows, `text_fields=("question","answer")` (`prepare_eval_corpus.py:247-259`) | question + answer text as the *question* stream; `passage` stays empty for AA rows (`items.py:383-400`) | the ~100k-token document sets — almost all of the bytes — are **not indexed by our build**, although upstream publishes them (`extracted_text/AA-LCR_extracted-text.zip`, Apache-2.0). This is a build gap we can close, not a publication gap. |

Also relevant: GPQA Diamond *is* fully indexed (`prepare_eval_corpus.py:288-300`, 198 rows with
question + all four options) and is also a `micro210` reference (`pinned_references.py:69`).

### B.4 Licenses and in-region obtainability

Verified against public APIs on 2026-12-19; nothing here comes from a credential or a bucket listing.

| Benchmark | License | Gated | Files | Obtainable in-region? |
| --- | --- | --- | --- | --- |
| `openai/mrcr` | **MIT** (`cardData.license`) | no | `README.md` + `{2,4,8}needle/*.parquet` (6 files) | yes — already fetched by the eval corpus build; decon could pin the same 6 files |
| `ArtificialAnalysis/AA-LCR` | **Apache-2.0** | no | `AA-LCR_Dataset.csv`, `extracted_text/AA-LCR_extracted-text.zip` | yes; the decon build already reads the CSV, the zip is not downloaded |
| `zai-org/LongBench-v2` | **Apache-2.0** | no | `data.json` (465 MB) | yes — already fetched by the eval corpus build |
| RULER (`NVIDIA/RULER`) | **Apache-2.0** code | n/a | no dataset; generated from Paul Graham essays + **SQuAD** (`cc-by-sa-4.0`) + **HotpotQA** (`cc-by-sa-4.0`) | the code and sources are obtainable; the *rendered* benchmark is not a published artifact |

Licensing notes worth carrying into the proposal:

- MRCR's MIT license and AA-LCR's/LongBench v2's Apache-2.0 allow both evaluation and
  decontamination use. SQuAD and HotpotQA are CC-BY-SA-4.0 (share-alike) — fine to *use* as a haystack
  source and fine to index for internal decontamination; do not republish derived corpora without
  honoring share-alike.
- The repo's own rule is to record the license in the benchmark module docstring
  (`docs/tutorials/add-evaluation.md:81`). `long_context.py` and `longbench.py` do **not** do this;
  `lexam.py:6-8` and `imobench.py:4` are examples that do. Minor hygiene gap.
- Catalog pin drift: AA-LCR is pinned at the 2025-12-08 revision (v1.0) while the card advertises v1.1
  with 16 corrected answers. Any new AA-LCR work should pin explicitly and state the version.

### B.5 Minimal viable decontamination recipe for a new LCE store

Assumption: the LCE store is built from datakit-normalized sources (`id`+`text`), as
`build_clustered_store` expects (`reference_pipeline.py:990-1020`). Two variants; A is the honest one.

**Step 0 — one-time corpus work (prerequisite, per region).**

1. Extend the decon item sources so the long-context documents are actually indexed:
   - LongBench v2: add an `AAEvalConfig`-shaped entry (or a new suite in `items.py`) that pins
     `zai-org/LongBench-v2` @ `2b48e494…`, 503 rows, with the `context` field routed to `passage`
     (the lm-eval rule already treats a field named `context` as a passage, `items.py:101-103,
     303-317`) and `question`/`answer` from `question`/`answer`.
   - AA-LCR: add a second source over the same pin that reads
     `extracted_text/AA-LCR_extracted-text.zip` and stores each document set as `passage`. Re-pin to
     whichever revision the evaluation will use.
   - MRCR: replace or supplement the 10-row `micro210-mrcr` reference with a `ReferenceSource` over
     `openai/mrcr` @ `f4c69fae…`, policy = parse the JSON `prompt` field and join all message contents
     (`pinned_references.py:164-181` currently drops assistant turns).
   - RULER: register the *materials*, not a corpus — SQuAD dev, HotpotQA dev and Paul Graham essays
     as reference sources — or render the 13 tasks once at a fixed seed and register that artifact.
2. Bump `ITEM_BUILDER_REVISION`/`ITEMS_VERSION` (`items.py:85-87`) and the atlas `COVERAGE_VERSION`
   (`pinned_references.py:27`), rebuild
   `python -m experiments.datakit.decontam.items`, copy the item table to each region
   (`items.py:28-40`), then rebuild the keys (`decon-keys`) because the item set changed.
3. Keep the same models and cutoff (`config.py:19-31`) so results stay comparable.

**Step 1 — per-store run (repeatable, cheap relative to step 0).**

```text
normalize(LCE sources)                      -> NormalizedData per source
decon_keys_step(items, reference sources)   -> reuse the rebuilt keys artifact
decon_scan_step(normalized, keys)           -> pairs + stats per shard
decon_score_step(scan, keys, EncoderModels) -> scores (H100 or CPU workers)
decon_mark_step(normalized, scores, cutoff=0.6, flagged_sample_size=8) -> attributes
```

Wiring references: `reference_pipeline.py:749-830` (the same five-step shape),
step builders `decon.py:710-832`, GPU/CPU worker profiles `config.py:44-52`.

**Step 2 — filter.** Drop `id`s whose `contaminated` is true before writing the tokenized cache
(`experiments/tokenize/smoke_test_decon_filter_store.py:60-110`) or feed the marks into the datakit
store join (`datakit_store.py:302, 338-340`). Write the flagged sample to an object-storage prefix and
read 20-30 excerpts per source before trusting the pass.

**Step 3 — safety net.** Run `global_exact_dedup` against any benchmark text that is copied verbatim
into the LCE store (e.g. if the MRCR-style synthetic generator or a long-doc QA set reuses benchmark
passages). Exact dedup costs one shuffle and catches the pathological case where a benchmark file
lands in the store wholesale.

**Cost anchors (measured, from `encoder/README.md`):**

- Stage 1 scan: ~4,100 CPU worker-hours for the 1.9e10-record catalog; 0.108% of records get a
  candidate with the production keys; 5.5e7 pairs (`README.md:191-200`).
- Stage 2: 34 H100-hours per model for 5.5e7 pairs; production ≈ **50 GPU-hours per pass** at ~425
  pairs/s per H100 (`config.py:44-50`).
- Whole-catalog reality: 18.97e9 records, 9.84e13 characters, 65.0e6 pairs all scored
  (`README.md:246-250`); 293,105 records over 5M chars are read in a second piecewise pass.
- Derived scan rate: 4,100 CPU worker-hours for 9.84e13 characters is ≈ 0.04 CPU-hours per 1e9
  characters, so a 400e9-character (≈100B-token) store scans in roughly 17 CPU-hours before candidate
  scoring. This is an arithmetic derivation from the two published catalog totals, **not** a repo
  measurement, and it ignores the piecewise second pass over >5M-character records.
- Both the keys and the encoder weights are prebuilt artifacts, so the marginal cost of one more store
  is its own scan plus encoder time for the candidates that scan produces.

**Variant B (if step 0 is out of scope now):** run steps 1-2 with the *existing* item table. This is
exactly what a break-glass pass looks like: it catches verbatim reuse of GPQA (fully indexed), AA-LCR
question/answer text, and the 10 MRCR samples, and nothing else on the long-context side. Say so
explicitly in the proposal rather than implying four-benchmark coverage.

### B.6 Residual risk

Even with step 0 done, the following remain:

1. **No-paraphrase guarantee.** Recall is 98.1% on "clear" catalog copies at 0.6
   (`encoder/README.md:286, 314`) but only 64% on *edited* copies at 0.5 (`:241`); paraphrased and
   translated copies are neither planted nor measured (`:223, 344`).
2. **Key-width blind spots.** 1,052 items (0.07%) have no key at all because every stream is shorter
   than a 20-character window (`encoder/README.md:327-329`); copies in a numbered or JSON layout are
   missed for short Chinese items (ZhoBLiMP, `:330`).
3. **Precision floor.** 0.6 was chosen as the lowest cutoff passing a 0.75 weighted-precision floor;
   the fresh check measured 0.852 [0.818 5% bound] (`config.py:27-31`, `encoder/README.md:280-288`). Roughly
   1 in 7 flagged records is not a copy — for a small LCE store that means a handful of good documents
   are lost, which is an acceptable price but should be stated.
4. **MRCR's synthetic haystacks are not the benchmark's documents.** MRCR is procedurally generated;
   after step 0 the item table holds the *published prompts*, so a *similar-but-different* sample drawn
   from the same generator has no key match. The real defence is procedural distinctness in our own
   generator (the brief's requirement that templates and sources differ from `openai/mrcr`), not decon.
5. **RULER is not decontaminable in the usual sense.** Its haystacks (Paul Graham essays, SQuAD,
   HotpotQA) are legitimate pretraining data; removing them would be wrong. What matters is that our
   own pipeline does not ingest RULER's *rendered* task files, and that needle–answer pairs are not
   repeated in training. That is a provenance rule (exclusion list), not a similarity scan.
6. **LongBench v2 and AA-LCR documents are real-world text that is also in pretraining.** A long
   document copy will usually be flagged only if it appears verbatim (or near-verbatim) in one record;
   a document split across many records, or lightly edited (OCR, truncation), can pass. Expect to
   *keep* some overlap and be explicit that LongBench v2/AA-LCR scores include a residual memorization
   component.
7. **Ordinary-prompt boilerplate.** The decon keys explicitly subtract the shared prompt template, so a
   document that only matches the template is not flagged (by design, `decon_keys.py:171-193`). That also
   means a benchmark item reduced to template + short stem is unprotected.
8. **5M-character records.** Records above `MAX_DOC_CHARS` are read in pieces; a copy straddling a
   piece boundary is caught only because pieces overlap by 9,000 characters
   (`decon_keys.py:75`) — safe, but the second pass is a separate job and easy to forget
   (`README.md:246-256`).
9. **Item-table staleness.** The item table is versioned and copied per region; any benchmark change
   (e.g. AA-LCR v1.0 → v1.1) silently leaves old text indexed until someone bumps the version. There
   is no automatic drift check between the pinned HF commits of the eval catalog and the decon corpus.

---

## Part C — Practical implications for the LCE mix proposal

1. **Do not claim 128K MRCR.** Today `mrcr` measures 4–64k only, on any model, because the protocol
   window is 73,728 and overrides the served window (`policy_runs.py:137-138`,
   `long_context.py:146-148`). Two options: (a) add `MRCR-128k`/`MRCR-256k` variants (Section A.1,
   six-line change) plus YAML entries; (b) report `mrcr` at 4–64k and say so, and use LongBench v2's
   long stratum + GraphWalks 128k for the long end. Recommend (a) if the user expects a 128k number.
2. **RULER and AA-LCR are genuine gaps.** Neither is measurable and neither is decontaminable today.
   AA-LCR is the cheaper of the two to add (fixed 100-row corpus, Apache-2.0, documents in the same
   HF repo); RULER needs a rendered, pinned task set first.
3. **The decon pipeline is strong where it is registered and empty where it matters for LCE.** MRCR has
   10 sample prompts, LongBench v2 nothing, AA-LCR questions only, RULER nothing. Any claim of
   "decontaminated against MRCR/RULER/LongBench v2/AA-LCR" needs Section B.5 step 0 first, and even
   then the honest claim is "verbatim and near-verbatim copies removed at ~85% precision, ~98% recall
   on clear copies".
4. **Name the comparison artifacts, not just commands.** Score comparisons must pin `run_id`,
   records prefix, and the recorded corpus identity; Evaldash refuses incompatible corpus identities
   (`evaldash/README.md:30-33`), and the selection ledger holds the per-bin exclusions that make an
   MRCR number interpretable.

---

### Appendix — primary citations

| Claim | Path:line |
| --- | --- |
| Catalog families and entry point | `experiments/evaluation/catalog.py:56-118` |
| MRCR source pin and files | `experiments/evaluation/benchmarks/long_context.py:52-61` |
| MRCR cohort (bins × needles) | `experiments/evaluation/benchmarks/long_context.py:64-75` |
| MRCR protocol (sampling, metrics, window) | `experiments/evaluation/benchmarks/long_context.py:116-137` |
| MRCR variants | `experiments/evaluation/benchmarks/long_context.py:146-148, 203-216` |
| MRCR bins and grader | `lib/taskcompendium/src/taskcompendium/importers/evalchemy/scorers/long_context.py:15-43` |
| MRCR official tokenizer bin assignment | `lib/taskcompendium/.../evalchemy/long_context.py:30-96` |
| Window clamp / group filter | `lib/taskcompendium/src/taskcompendium/evaluation/selection.py:287, 330-331` |
| Protocol window replaces served window | `lib/evalrecords/src/evalrecords/policy_runs.py:130-141` |
| Policy incompatibility check | `experiments/evaluation/policy/plan.py:157-200` |
| LongBench v2 protocol | `experiments/evaluation/benchmarks/longbench.py:40-121` |
| LongBench v2 truncation ladder | `lib/taskcompendium/src/taskcompendium/importers/longbench_v2.py:42-44, 94-127` |
| GPQA (both protocols) | `experiments/evaluation/benchmarks/reasoning.py:45, 78-88, 186-200` |
| IMO AnswerBench | `experiments/evaluation/benchmarks/imobench.py:43-49, 117-130, 149-159` |
| AA-LCR decon config | `experiments/datakit/decontam/prepare_eval_corpus.py:247-259` |
| Evaldash suite mapping | `infra/marina/apps/evaldash/metrics.py:95` |
| Metric canonicalization (`mrcr_accuracy`) | `lib/evalrecords/src/evalrecords/metric_selection.py:44-45, 90-93` |
| Records prefixes | `lib/evalrecords/src/evalrecords/records.py:31-42` |
| Decon stage docstring | `lib/marin/src/marin/datakit/decon.py:4-30` |
| Decon item/attribute schemas | `lib/marin/src/marin/datakit/decon.py:94-121` |
| Decon keys (window, escapes, caps) | `lib/marin/src/marin/datakit/decon_keys.py:29-75, 108-115` |
| Decon cutoff and models | `experiments/datakit/decontam/config.py:19-52` |
| Encoder scorer | `experiments/datakit/decontam/encoder_models.py:22-89` |
| Item table build/version | `experiments/datakit/decontam/items.py:28-45, 85-87` |
| Atlas references incl. `micro210-mrcr` | `experiments/datakit/decontam/pinned_references.py:54-93, 137-181` |
| Store-side drop | `experiments/datakit/store/datakit_store.py:141-144, 302, 338-340` |
| Decon filter smoke pattern | `experiments/tokenize/smoke_test_decon_filter_store.py:1-110` |
| MinHash params | `lib/marin/src/marin/processing/classification/deduplication/fuzzy_minhash.py:143-172` |
| Exact dedup | `experiments/datakit/global_exact_dedup.py:1-30` |
| Measured decon cost/precision/limits | `experiments/datakit/decontam/encoder/README.md:172-315` |
