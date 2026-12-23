# MIX-PROPOSAL — a new long-context-extension mix for Snowball and Mochi

Status: **final mix, approved decisions 2026-12-20; built and re-published as `2026.12.22-r2`.** 200B
tokens, all languages, 30% code (15% natural long code + 15% cross-repo), 15% synthetic (30B / ≈280k
samples). **Proposal only:** no training run is launched until the coordinator relays the user's
approval for the ablation.

Program issue: [marin-logbooks#162](https://github.com/marin-community/marin-logbooks/issues/162).
Cross-repo component: [#161](https://github.com/marin-community/marin-logbooks/issues/161).
Notebook and evidence: `codex/162-lce-mix-natural` in `marin-community/marin-logbooks`,
`logbooks/162-lce-mix-natural/`.

## 1. Why the current stages are not enough

| Stage | Long-context data | Tokens | Result |
| --- | --- | --- | --- |
| Snowball (10/05 base) | ordinary datakit phase-1 mix, **no long-document selection** | ~211B at 64k | MRCR 18% overall, **3.9% at 64k–131k** |
| Mochi | Harrier cooldown weights, documents **>65,536 tokens upweighted 4x** | ~5.2T at 16k, ~835B at 65k, ~148B at 262k | still weak at length |
| SFT replay evidence (#134) | raw pretraining replay (V10.2 gt_64k) | — | MRCR 64k–131k 9.1% → 22.2%, **but GPQA length stops 2% → 43%** |

Three things follow, and they set the design constraints:

1. **Packing short documents to length does not teach long-range retrieval.** Snowball had no long
   selection at all, and Mochi's 210k-token window was mostly short documents packed together.
   The mix must select *documents* by length, and the training log must show the share of tokens
   that come from a single document rather than from packing.
2. **Upweighting by length alone is a blunt instrument.** Mochi's 4x skew over `>65,536` moves
   document *count* into the long bucket but leaves the 128k+ and 256k+ bands supplied by whatever
   the corpus happens to contain, and it re-reads the same long documents many times. The new mix
   sets explicit band targets instead.
3. **The looping guard is part of the mix, not an afterthought.** Raw replay recovers MRCR and
   destroys GPQA by teaching "continue until the budget ends". The mix therefore caps replay, adds
   short-answer synthetic data, and measures length-stop rate on every evaluation.

A fourth constraint is measurement, not data: **we cannot currently measure MRCR above ~64k.**
`experiments/evaluation/benchmarks/long_context.py` runs `openai/mrcr@f4c69fa` with
`max_context=73728`. `evalrecords.policy_runs.effective_context_window` returns the declared
protocol window in place of the served window, and `taskcompendium.evaluation.selection` keeps only
cohort groups whose `minimum_context` fits that window — so every bin above 64k is dropped even on a
262k model. Any LCE gain we claim past 64k would be unmeasurable today. Adding a 128k and a 256k
MRCR variant is a prerequisite, not a nice-to-have (§7.1).

## 2. What we already have (evidence, not guesswork)

### 2.1 Natural long supply available to us

`dolma3_longmino_pool` is the largest long-document pool we can reach, and it arrives pre-bucketed
by document length (`experiments/datasets/longmino.py`, citing Olmo 3's token assessments). The
Marin-tokenizer caches are now built for the five buckets at and above 64k
(`dolma3_longmino_marin/<bucket>@2026.12.19`, `experiments/datasets/longmino_marin.py`), and their
lengths are measured exactly from document offsets (job `/benfeuer/lcemix-longmino-stats`,
`inventory.py caches`):

| bucket | documents | tokens | above 32k | above 64k | above 128k | above 256k |
| --- | --- | --- | --- | --- | --- | --- |
| 64k–128k | 539,110 | 48.7B | 48.7B | 48.0B (98.6%) | — | — |
| 128k–256k | 206,251 | 35.4B | 35.4B | 35.4B | 34.6B (98.0%) | — |
| 256k–512k | 57,205 | 19.7B | 19.7B | 19.7B | 19.7B | 19.3B (97.9%) |
| 512k–1M | 18,986 | 13.0B | 13.0B | 13.0B | 13.0B | 13.0B |
| 1M+ | 6,410 | 11.3B | 11.3B | 11.3B | 11.3B | 11.3B |
| **total** | **827,962** | **128.1B** | **128.1B** | **126.6B** | **78.6B** | **43.6B** |

So the tokenized Longmino long buckets supply **126.6B tokens in documents above 64k, 78.6B above
128k and 43.6B above 256k**, all with exact per-document lengths and no packing.

**Resolved: the card counts a pre-filter pool; our tokenize is faithful.** Exact counts over every
shard of two buckets settled it (job `/benfeuer/lcemix-raw-audit --exact`, no sampling, no
tokenization):

| bucket | raw shards | raw documents | cache documents | cache/raw | card documents | raw/card | empty text | parse errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512k–1M | 1,784 | 18,986 | 18,986 | **1.0000** | 30,200 | 0.629 | 0 | 0 |
| 1M+ | 627 | 6,408 | 6,410 | **1.0003** | 12,200 | 0.525 | 0 | 0 |

The cache *is* the raw corpus: same document count to within two documents, no empty texts, no parse
errors. The dataset card advertises 1.6x and 1.9x those counts for the same buckets, so its totals
describe a pre-filter pool rather than what the published files contain. The 12-shard sample over all
five buckets agrees: cache/raw never falls materially below 1 (0.93–2.79, with shard-size variance
dominating), while raw/card runs 0.50 / 0.65 / 0.54 / 0.40 / 0.19 for
64k–128k / 128k–256k / 256k–512k / 512k–1M / 1M+. The mix is therefore sized against the measured
caches, which is what training actually reads.

Per-source sampled measurement (`experiments/lce_mix_natural/inventory.py`, job
`/benfeuer/lcemix-sources`, 4 shards x up to 4,096 documents per source over 292 sources; 257
produced measurements, 147 with any long-token supply) covers the rest of the corpus. Long text is
concentrated, not scarce:

| source | category | est. above 64k | above 128k | above 256k |
| --- | --- | --- | --- | --- |
| `institutional_books` | book | 240B | 222B | 178B |
| `ghalogs/public` | other | 162B | 147B | 130B |
| `sec-edgar` | other | 144B | 138B | 125B |
| `dolma4pdfs` | other | 211B | 133B | 59B |
| `swe-rebench-contree` | code | 118B | 108B | 94B |
| `finepdfs` | other | 82B | 54B | 31B |
| `cp/biodiversity` | other | 8B | 6B | 4B |
| `cp/pre_1929_books` | book | 9B | 6B | 3B |
| `common_corpus/english` | other | 7B | 5B | 4B |
| `cp/library_of_congress` | legal | 6B | 4B | 2B |

By category over the 147 measured sources: books 253B above 64k / 231B above 128k / 182B above 256k;
"other" (books-adjacent collections, PDFs, filings, logs) 619B / 485B / 355B; code 126B / 112B /
96B; legal 8B / 4.5B / 2B; papers 1.4B / 0.6B / 0.3B; web 0.6B / 0.2B / 0.0B.

Two conclusions follow, and they are not the ones the early smoke test suggested:

- **Long supply is not scarce; it is concentrated.** A handful of sources (institutional books, SEC
  filings, GitHub event logs, full-text PDFs, SWE-rebench repositories) hold nearly all of it, while
  general web and papers are effectively short. The mix should therefore *select* these sources
  rather than upweight by length over everything.
- **Papers and web contribute diversity, not length.** Their 128k+ bands are negligible, so the
  long stages cannot be built from a "uniform sample of everything with a long tail".

Sampling caveat, stated because it bounds the numbers: each source is measured from a contiguous
prefix of a few shards and scaled by shard count. Shards are heterogeneous — `common_corpus/english`
estimated 104.7B from one shard and 221B from four — so treat these as band shares per source
(±2x on totals), not as an accounting of exact tokens. The per-cell inventory the brief asked for
cannot be produced at all (§2.2).

The full per-source table, with the sampling caveat, is in
`research/eval-and-decon-audit.md`'s companion output and in the job's `SUMMARY.md`
(`s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/sources/`). Treat it as a ranking of
supply, not an accounting of exact tokens.

### 2.2 A finding that changes the plan: the Harrier store is gone

`HARRIER_MIX_2026_08_18_STORE` adopts `s3://marin-us-east-02a/marin/datakit/store_4d2e363d`, which
no longer exists. The named path
`datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16/2026.08.18` holds only a
schedule-time stub (`.artifact.json` with a null result, `.executor_info`, `.executor_status`) and
no `cluster=*/quality=*` cells; every other Harrier store version is the same stub. Only
`datakit/store/harrier-oss-v1-0.6b-50m-k40-q5-v1` (40 clusters x 5 qualities) has materialized
cells.

I searched for a surviving copy, in the order the user specified:

| Probe | Result |
| --- | --- |
| `s3://marin-us-east-08a/marin/datakit/store_4d2e363d`, `store_81e7e39a` | absent |
| `s3://marin-us-east-08a/marin/datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16` | same stub (3 sidecar files, no cells) |
| `s3://marin-rno2a/marin/datakit/store_4d2e363d`, `store_81e7e39a` | absent |
| 02a named stores (`-k40-q5`, `-fuzzy-dedup`, `-exempt16`, `datakit-mixture-3-recompute`) | stubs only |
| 02a `datakit/hero_tok` | survives, but holds sequence-packed caches (`v16384`, `v32768`, `v65536`, `v131072`), not `(cluster, quality)` cell caches; document provenance is lost in them |
| GCS mirror | not probed: a CoreWeave task has no GCS credentials, and using the workstation's personal credentials is out of scope for this lane |

So the store is not recoverable from what this lane can reach, and the mix is expressed **over
per-source tokenized caches plus length buckets**. The reproducibility gap is recorded on #162 as
the user asked: Mochi's LCE mix cannot be reproduced from the store, and the proposal's substitute
is per-source caches with document-length bands.

### 2.3 New license-clean natural data worth adding

Full survey: `research/hf-natural-long-survey.md` (45 candidates, every length figure marked
measured / card-derived / inferred). The shortlist:

| repo@revision | license | why it earns a slot | caveat |
| --- | --- | --- | --- |
| `PleIAs/English-PD@0d45147` | public domain | 736,214 books, measured median ~87k tokens, ~38% of docs above 128k — the only large corpus whose **median** is past 64k | probably overlaps `common_corpus/english`; needs dedup before weighting |
| `PleIAs/French-PD-Books@21abfb3`, `German-PD@c0bff20`, `Spanish-PD-Books@001eaf1`, `Italian-PD@4dc027b`, `Latin-PD@954f5ab` | public domain | genuinely new: our `common_corpus` step keeps only `language == "English"` | OCR quality varies; language mix must be argued, not assumed |
| `HFforLegal/case-law@dc0151f` | CC-BY-4.0 | longest per-document legal text with a credible tag (25.8 GB) | ~5% of docs above 32k; overlaps `cp/caselaw` |
| `do-me/EUR-LEX@eea924e` + `dennlinger/eur-lex-sum@33ecb2d` | CC-BY-4.0 | a jurisdiction we do not have, 24 languages, document/summary pairs | 16.9 GB and 35.6 GB; short-to-medium documents |

Banned on license or provenance despite looking attractive: `pile-of-law` (CC-BY-NC-SA),
`Geralt-Targaryen/books3` (MIT tag over a shadow-library dump), `anon-rabbit/annual_reports`
(apache-2.0 tag over in-copyright PDFs), `AlgorithmicResearchGroup/s2orc_full` (ODC-BY claim over
publisher full text), `MedRAG/textbooks` (no license), doctoral-thesis sets (metadata only, no full
text). Papers, legal and QA corpora add **diversity, not length**: their medians sit at 5–15k
tokens.

### 2.4 Synthetic long-context material

Full survey and generator design: `research/synthetic-long-instructions.md`.

| set | license | verdict |
| --- | --- | --- |
| `LongCite-45k` | Apache-2.0 | usable (citation-grounded) |
| `LongReward-10k` | Apache-2.0 | usable (preference) |
| `LongWriter-6k`, `LongWriter-Zero-RLData` | Apache-2.0 | usable (length control, short answers) |
| `Nemotron` long-context transduction, PG19-translation | OpenMDW-1.1 | usable (fully programmatic, 2k→131k) |
| `DocQA-RL-1.6K` | Apache-2.0 | usable, but it burns MuSiQue/MultiHopRAG/DocMath — check eval overlap first |
| `LumiOpen/synth-long-context-SFT` | Apache-2.0 (LICENSE verified) | **best candidate, blocked on provenance**: 1.04M rows, p50 33k, 25.5% at 128–256k, but the card never says how the long inputs were built |
| `LongAlign-10k` | **no data license** (code repo only is Apache-2.0) | BAN |
| `ChatQA2`, `LongAlpaca-12k` | CC-BY-NC | BAN |
| `LongMIT-128K` | Apache-2.0 stamp over ScienceDaily/Baike/Pile-PMC | BAN (license laundering) |
| `prolong-ultrachat-64K`, `LongDocumentQA`, `barbet-long-context-sft` | none | BAN |
| `WildLong` | no published artifact | unavailable |

Two facts matter for budgeting. First, the famous "long" SFT sets are mostly short: LongAlign-10k
measures a 12.6k-token median with ~0% of rows above 64k, and LongAlpaca's median is ~8k. Second,
nothing off the shelf teaches multi-turn *instance recall* at 128k+. That is the gap our own
generator fills.

That generator is no longer only a design: `experiments/lce_synth/` (PR #13710) implements five
procedural families, and its smoke run at
`s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19c/` produced 5,005 samples /
534M tokens with zero decontamination hits. The chosen family weights and the resulting generation
scale are in §5.3.

### 2.5 Cross-repo code contexts (from the #161 lane)

From the lane's own report (`agy-3351f8936801`): output
`s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/`, schema includes
`context_id, language, root_repo_id, root_commit_id, text, total_tokens, length_bucket,
dependency_depth, num_repos, num_files, cross_repo_tokens, included_repos_json,
included_files_json`. Natural-length dependency closures bounded by a per-bucket maximum, with
definitions before uses across repos; no mid-file truncation. License policy is per-file
`license_type == permissive` with every detected license in a permissive allowlist
(MIT/Apache-2.0/BSD/ISC/Unlicense/CC0/CC-BY-4.0/Zlib/BSL), zero `no_license`, zero copyleft.

The lane's 1% census finds only ~1.8% of repos (~3.05M) and ~3.1% of files (~69M) pass that strict
filter. Their preliminary permissive-only yields: ~512k Python, ~409k JS/TS, ~114k Go, ~59k Rust
repos. A full census and a 1,000-context pilot are in flight; a full build is ~1–2 hours of batch
CPU once approved.

**User decision (2026-12-19):** the cross-repo contexts follow the same license policy as our
existing Stack v3 pretraining use, so repositories with no detected license are included, and each
file's license fields stay in `included_files_json` so a permissive-only variant remains
buildable. New external data still excludes non-commercial or unclear licenses.

The lane's completed full census of all 8,196 Stack v3 shards (2.58 TiB) gives the supply the
shares depend on. Under the primary (pretraining-policy) filter, file-level addressable tokens by
length bucket:

| Bucket | Go | Rust | Python | JS/TS | Total |
| --- | --- | --- | --- | --- | --- |
| 32k–64k | 5.7B | 0.3B | 9.0B | 13.4B | **~28.4B** |
| 64k–128k | 30.3B | 1.9B | 86.9B | 72.1B | **~191B** |
| 128k–256k | 49.9B | 0.8B | 68.9B | 56.6B | **~176B** |
| 256k–1M | 75.5B | 0.2B | 13.7B | 50.9B | **~140B** |
| 1M+ | cap-packable into 256k/512k/1M; raw sums overlap on popular upstream libraries | | | | hundreds of B, deduplicated |

Cross-repo import resolvability (primary | permissive-only): Go 76.5% | 48.9%, Rust 96.4% | 87.6%,
Python 87.6% | 55.3%, JS/TS 79.1% | 59.7%. Under permissive-only, supply drops to ~1.11M repos /
14.3M files and ~10–30B deduplicated tokens across 64k–1M+.

That settles the question the shares hinge on: the 15% component is ~30B tokens at the 200B budget,
which fits inside the 64k–128k bucket alone at well under one epoch, with the 128k–256k bucket
carrying the 128k stage's code share independently.

The lane's 1,000-context pilot (`s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/sample_1000_v5/`)
confirms the shape survives contact with real contexts. It deduplicated 1,309 candidates down to 531
contexts (157.6M tokens; 395 Python, 136 Go), rejecting 778 at Jaccard > 0.50:

| bucket | contexts | tokens | mean dependency depth | repos/context | cross-repo token share |
| --- | --- | --- | --- | --- | --- |
| 64k–128k | 275 | 31.7M | 2.74 | 4.0 | 77.8% |
| 128k–256k | 174 | 42.8M | 2.88 | 4.6 | 83.9% |
| 256k–1M | 30 | 15.6M | 4.63 | 5.9 | 81.4% |
| 1M+ | 52 | 67.4M | 3.98 | 7.9 | 89.6% |

Mean cross-repo token share is 81.1% and mean 5-line shingle overlap against plain single-repository
Stack v3 documents is 9.7%, so these are genuinely cross-repository contexts rather than re-serialized
repository dumps. Production build ETA is 1–2 hours on 32–48 batch CPU replicas for 25B–150B tokens.

## 3. Final mix: 200B tokens (user decision 2026-12-20)

| Component | Share | Tokens | What it is | Sources and licenses |
| --- | --- | --- | --- | --- |
| **A. Natural long prose** | 45% | 90.0B | books, full-text PDFs, filings, CI diagnostic logs, Longmino buckets | public-domain books (`institutional_books`, `cp/project_gutenberg`, `cp/pre_1929_books`, `cp/doab`, `cp/library_of_congress`), `dolma4pdfs`/`finepdfs`/`sec-edgar`/`ghalogs` as already licensed in pretraining, Longmino `odc-by`, new `PleIAs/*-PD` public domain, `HFforLegal/case-law` and EUR-Lex `CC-BY-4.0` |
| **B1. Natural long code** | 15% | 30.0B | long code documents at natural length: repository files and file groups, `swe-rebench-contree`, `starcoder2/*`, `eai-taxonomy-code-w-dclm`, `dolma_code_prose` | Stack v3 pretraining license policy (permissive + no-license, zero copyleft/non-commercial, per-file license fields retained) |
| **B2. Cross-repo code contexts** | 15% | 30.0B | dependency-linked, definition-before-use contexts from #161 (OctoLong style) | same Stack v3 pretraining policy, with `included_files_json` carrying every file's license |
| **C. Synthetic long instructions** | 15% | 30.0B | procedural generators (`experiments/lce_synth/`, PR #13710) at fixed family weights, plus license-clean sets | self-generated; `LongCite-45k`, `LongWriter-6k`, `LongReward-10k` (Apache-2.0), Nemotron transduction (OpenMDW-1.1) |
| **D. Short-data replay** | 10% | 20.0B | the ordinary phase-1/cooldown mixture at short lengths | unchanged pretraining mixture |
| **total** | 100% | **200.0B** | | |

**Code is 30% of the mix (60.0B): 15% natural long code plus 15% cross-repo contexts.** Snowball's
64k stage used the ordinary phase-1 mix with no long-code emphasis, and Mochi's cooldown weights did
not privilege code at length; 30% is roughly triple what those stages spent on long code and is the
decision this program takes explicitly.

**Multilingual: 22.5B (11.3% of the mix), all inside component A**, from public-domain and
`CC-BY-4.0` sources: the non-English `PleIAs/*-PD` book sets (French, German, Spanish, Italian,
Latin), EUR-Lex and `dennlinger/eur-lex-sum` (24 languages), and the 18 language subsets already in
`finepdfs`. English stays the majority because the current evaluation suite is English-only; this is
a first-run share to grow, not a ceiling.

### Length bands

| band (stage) | A prose | B1 natural code | B2 cross-repo | C synthetic | D replay | band total | code share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32k (S0) | 20.0 | 9.0 | 6.0 | 5.0 | 10.0 | 50.0 | 30% |
| 64k (S1) | 27.0 | 9.0 | 9.0 | 9.0 | 6.0 | 60.0 | 30% |
| 128k (S2) | 30.0 | 8.0 | 10.0 | 10.0 | 2.0 | 60.0 | 30% |
| 256k (S3) | 13.0 | 4.0 | 5.0 | 6.0 | 2.0 | 30.0 | 30% |
| **total** | **90.0** | **30.0** | **30.0** | **30.0** | **20.0** | **200.0** | **30%** |

Band split of the multilingual share: 5.0 / 6.0 / 7.0 / 4.5 across 32k / 64k / 128k / 256k.

**As built (2026-12-22).** Component A's 32k stage is the only band that needed new prose caches
(the 11 prose sources at 32k–64k); its 64k/128k/256k stages read the tokenized Longmino buckets,
which already exceed every target. B2's 256k stage reads its 131,072+ population, because the
cross-repo lane built 64k–128k and 128k–256k contexts and nothing above 262,144. The 22.5B
multilingual share is **not** sourced: the 18 `finepdfs` language subsets were not in the A band
plan, and adding them changes every prose source's sampling modulus, so it is a follow-up build
rather than a reallocation. `mix.py` derives exactly the caches the plan built, so parity reports
these as measured supply, not as intent.

### Measured parity of the built mix (2026-12-22)

`mix.py stats` measured all 87 cuts and published `length_stats.json`, `data.json` (four-stage
curriculum) and `data-262k.json` (fixed-length collapse) to
`s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22/`. Planned totals land on the §3 targets exactly:
A 90.01B, B1 29.99B, B2 30.00B, C 30.00B, D 19.99B, 199.99B in all; stages 49.99 / 60.00 / 60.01 / 29.99.

| component | stage | supply (B) | planned (B) | passes |
| --- | --- | --- | --- | --- |
| A | 32k | 63.50 | 20.00 | 0.31 |
| A | 64k | 47.99 | 27.00 | 0.56 |
| A | 128k | 34.63 | 30.00 | 0.87 |
| A | 256k | 43.60 | 13.01 | 0.30 |
| B1 | 32k | 32.74 | 9.00 | 0.27 |
| B1 | 64k | 22.06 | 8.99 | 0.41 |
| B1 | 128k | 19.15 | 8.01 | 0.42 |
| B1 | 256k | 6.36 | 3.99 | 0.63 |
| B2 | 32k | 0.87 | 6.00 | **6.90** |
| B2 | 64k | 16.51 | 9.00 | 0.55 |
| B2 | 128k | 6.81 | 10.00 | 1.47 |
| B2 | 256k | 6.86 | 5.00 | 0.73 |
| C | 32k | 5.17 | 5.00 | 0.97 |
| C | 64k | 9.29 | 9.01 | 0.97 |
| C | 128k | 10.31 | 10.00 | 0.97 |
| C | 256k | 6.19 | 5.99 | 0.97 |
| D | 32k | 50.33 | 9.99 | 0.20 |
| D | 64k | 50.33 | 6.00 | 0.12 |
| D | 128k | 50.33 | 2.00 | 0.04 |
| D | 256k | 50.33 | 2.00 | 0.04 |

Three results change what a training run should watch:

1. **B2's 32k stage is at 6.90 passes** (0.87B supply against a 6.0B target). The cross-repo lane's
   (32,768, 65,536] population is under 1B tokens, so the 32k stage resamples the same contexts about
   seven times. Nothing is stitched or duplicated in the store, but it is the one build warning in the
   mix and a diversity risk for S0. Either cap the cut (diluting cross-repo signal in S0) or ask the
   cross-repo lane for a short-context topup.
2. **B2's 128k stage is at 1.47 passes** (6.81B supply, 10.0B target) — under one epoch but above one.
3. **The 22.5B multilingual share is 0.00B as built.** The A band plan predates the 18 `finepdfs`
   language subsets, and adding them changes every prose modulus; closing it is a re-planned A band-0
   build, not a reallocation.

The full 144-row cut-stage table, with per-cut lower/upper bounds and weights, is in
`research/mix-parity-2026-12-22.md` and in the published `mix/SUMMARY.md`.

### Revision r2: the B2 band top-up (2026-12-22)

The user rejected resampling B2's short band. The #161 lane therefore built a fresh top-up
(`prod_v1_band_topup/`: 127,316 contexts in (32k, 64k] and 16,186 in (128k, 256k]), which is
tokenized in region into a second B2 cache and enters the mix as three extra cuts — (32k, 64k] in the
32k stage, (128k, 256k] in the 128k and 256k stages. B2's per-stage target is re-split across the old
and new caches by measured supply, so the old cuts are simply read fewer times; nothing is capped,
stitched, duplicated or resampled.

Published as `2026.12.22-r2`: `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r2/`
(`length_stats.json`, `data.json`, `data-262k.json`, `mix/SUMMARY.md`), measured by
`/benfeuer/lcemix-stats-r2` over 90 cuts / 147 cut-stage rows. Per-component planned tokens are
unchanged (A 90.01B, B1 29.99B, B2 30.00B, C 30.00B, D 19.99B = 199.99B; stages 49.99 / 60.00 / 60.01
/ 29.99), so the §3 curriculum and shares still hold exactly.

| B2 stage | r1 supply (B) | r2 supply (B) | r1 passes | r2 passes |
| --- | --- | --- | --- | --- |
| 32k | 0.87 | 6.21 | **6.90** | **0.97** |
| 64k | 16.51 | 16.51 | 0.55 | 0.55 |
| 128k | 6.81 | 9.33 | 1.47 | **1.07** |
| 256k | 6.86 | 9.39 | 0.73 | 0.53 |

The 32k cut is fixed: the r1 build warning (seven passes over 0.87B of short contexts) is gone. The
128k cut improves from 1.47 to 1.07 passes and remains the only cut in the mix above one pass: it is
0.67B short of the 10.0B target. The top-up's own measured distribution explains the gap — 143,502
documents and 8.446B tokens split as 0.32B at ≤32,768; 5.34B in (32,768, 65,536]; 0.26B in
(65,536, 131,072]; 2.52B in (131,072, 262,144]; 0.008B above 262,144 — so the lane's quoted 7.19B and
≥3.5B run about 28% above what the Marin tokenizer measures, which puts contexts they labelled 128k
just under our 131,072 threshold. Closing the 128k stage needs ~0.7B more unique
(131,072, 262,144] tokens; it is a top-up request, not a reallocation.

Every other component stays under one pass: A 0.30–0.87, B1 0.27–0.63, C 0.97, D 0.04–0.20. The
22.5B multilingual share is still 0.00B for the reason in the r1 table: the A band plan predates the
`finepdfs` language subsets. The full 147-row table is in `research/mix-parity-2026-12-22-r2.md`.

### Revision r3: the second B2 top-up, and the first mix with no cut above one pass (2026-12-22)

#161 then published a second top-up, `prod_v1_band_topup_v5`: 1.156B measured Marin tokens in 5,803
contexts, all inside (131,072, 262,144] and nothing in any other band. It is tokenized in region into
a third B2 cache (`s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_band_topup_v5@2026.12.22`,
5,803 documents) and enters the mix as two extra cuts — the 128k stage's (128k, 256k] cut and the
256k stage's 131k+ cut. B2's target re-splits by measured supply across all three caches by exactly
the r2 rule: no cap, no resample, no stitching.

Published as `2026.12.22-r3`: `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r3/`
(`length_stats.json`, `data.json`, `data-262k.json`, `mix/SUMMARY.md`), measured by
`/benfeuer/lcemix-stats-r3` over 92 cuts / 149 cut-stage rows and read back by
`/benfeuer/lcemix-mixman-r3`.

| B2 stage | r2 supply (B) | r3 supply (B) | r2 passes | r3 passes |
| --- | --- | --- | --- | --- |
| 32k | 6.21 | 6.21 | 0.97 | 0.97 |
| 64k | 16.51 | 16.51 | 0.55 | 0.55 |
| 128k | 9.33 | 10.49 | 1.07 | **0.95** |
| 256k | 9.39 | 10.55 | 0.53 | 0.47 |

The 128k stage lands where the coordinator projected: 10.49B of supply (6.81B prod_v1 + 2.52B first
top-up + 1.16B v5) against the 10.0B target, so every B2 cut in that stage is read 0.95 times. The
highest pass count anywhere in the mix is now 0.97 (B2's 32k cut and every C cut); r1's 6.90-pass B2
32k cut and r2's 1.07-pass B2 128k cut are both retired.

Per-component planned tokens are unchanged again (A 90.01B, B1 29.99B, B2 30.00B, C 30.00B, D 19.99B =
199.99B; stages 49.99 / 60.00 / 60.00 / 29.99), which is the property that makes r3 a supply fix
rather than a policy change. The full 149-row table is in `research/mix-parity-2026-12-22-r3.md`.
The multilingual gap (0.00B of 22.5B) and the unrun mix-level decon scan are unchanged from r2.

Rules that apply to the whole mix:
1. **Length provenance is logged.** Every batch records the share of tokens drawn from a single
   document (`longest_document_token_fraction`). The acceptance criterion at 128k is ≥70% of
   sequences with at least half their tokens from one document; at 256k, ≥80%.
2. **No cross-band leakage.** A document above 256k must not be consumed by the 32k stage. Bands
   read disjoint cursors so the 32k stage cannot silently exhaust the long pool.
3. **Cap re-reads.** Cross-repo contexts are the one component that may need more than one pass: at
   30B tokens against 191B/176B/140B available at 64k–128k/128k–256k/256k–1M, it stays well under
   one epoch of unique material. Any component above 2 epochs triggers a build warning.
4. **Replay is the phase-1 mixture, not a fresh sample** — it preserves the short-context
   distribution the model already learned, and its 10% share is the looping-risk compromise.
5. **Synthetic share is fixed across bands**, so a stage never becomes "all synthetic" at the
   longest length.

### Length curriculum

| Stage | seq len | tokens | why this length |
| --- | --- | --- | --- |
| S0 | 32k | 50.0B | cheapest stage; positions warm up and short-context skills are rehearsed |
| S1 | 64k | 60.0B | matches Snowball's stage length, so it is comparable to the 3.9% MRCR baseline |
| S2 | 128k | 60.0B | the first band MRCR cannot currently measure; the main long-range learning happens here |
| S3 | 256k | 30.0B | most expensive per token; kept short, drawing on 43.6B measured Longmino material above 256k plus books |

Rationale for the shape: attention cost per token grows with sequence length, so the 256k stage is
the least data-efficient per token; 25/30/30/15 spends compute where learning per FLOP is highest
while still reaching 256k. The Grug/Hero stack already supports staged context via
`ContextPhaseConfig` and `prior_context_phases` (`harrier_mix_2026_08_18.py`), so the *schedule* is
a configuration, not a new mechanism. Band selection needs a small library addition:
`levanter.data.text.length_bucket` already exposes `LengthBucketIndex` and
`LengthBucketTokenSeqDataset`, which yield sequences drawn only from documents above a threshold, so
a band is a threshold plus a phase. The gap is a component that mixes several banded streams under
one per-stage weight vector (today `LengthSkewDatasetComponent` supports only a short/long split
with a skew factor). That is the one code change the mix requires, and it is independent of any new
data.

## 4. Token-budget options

**Decided: 200B tokens** (user, 2026-12-20). The alternatives remain documented because they bound
the decision:

| Option | LCE tokens | S0/S1/S2/S3 | What it buys | Cost/risk |
| --- | --- | --- | --- | --- |
| 100B (not chosen) | 100B | 25/40/30/5 | a direction on MRCR-32k and MRCR-65k and a looping check; ~1 pass over the natural-long slice | the 256k band would see only 5B tokens; directional only |
| **200B (chosen)** | **200B** | **25/30/30/15** | full curriculum with a real 256k stage (30B) and ~2 passes at 128k; matches Mochi's 148B@262k in scale with a better distribution, and funds 30B of cross-repo code | needs the #161 Phase 2 build of 30B tokens |
| 500B (deferred) | 500B | 20/30/32/18 | saturation: repeated passes over 43.6B above 256k and 78.6B above 128k of tokenized Longmino plus books | only after 200B shows the curve still rising; unique-document supply becomes binding |

Why 200B: Mochi spent ~835B at 65k and ~148B at 262k and still failed at length, so the problem is
distribution, not raw long-token count. 200B is the smallest budget that exercises the 256k band
meaningfully (30B) while funding the new code and synthetic components at the shares decided above.

## 5. Data construction details

### 5.1 Natural long documents

- Selection is by measured document length in Marin tokens, not by source reputation. The supply is
  concentrated (§2.1), so this is a selection problem: institutional books, SEC filings, CI
  diagnostic logs, full-text PDFs and SWE-rebench repositories carry the 128k+ mass; general web and
  papers do not.
- Books: keep the existing `cp/project_gutenberg`, `cp/pre_1929_books`, `cp/doab`,
  `cp/library_of_congress` and institutional books; add `PleIAs/English-PD` **only after** a
  dedup pass against `common_corpus/english` (same provenance family, high duplicate risk).
- Longmino: consume the 64k–128k, 128k–256k, 256k–512k, 512k–1M and 1M+ buckets as the backbone
  of the 128k and 256k stages. **Approved and in progress (2026-12-19):** the user approved
  tokenizing them in region, so `experiments/datasets/longmino_marin.py` defines a Marin-tokenizer
  family (`dolma3_longmino_marin/<bucket>@2026.12.19`, raw pin
  `allenai/dolma3_longmino_pool@bb7828777019d4a2a0bfd81412a11395d09f705f`, license `odc-by`),
  built by job `/benfeuer/lcemix-longmino-build` at batch priority on `cw-us-east-02a`. Per-bucket
  token totals above 32k/64k/128k/256k are measured from the resulting caches' document offsets
  (`inventory.py caches`, output `…/lcemix/inventory/2026.12.19/caches/`). The existing
  llama3-tokenizer handles in `experiments/datasets/longmino.py` keep their identities unchanged.
- Non-English documents: **decided in** at 22.5B tokens (11.3% of the mix, inside component A), from
  the non-English `PleIAs/*-PD` book sets, EUR-Lex and `dennlinger/eur-lex-sum` (24 languages), and
  the 18 `finepdfs` language subsets. They are read at their natural lengths, so the language mix
  differs by band (5.0 / 6.0 / 7.0 / 4.5B across 32k / 64k / 128k / 256k).

### 5.2 Cross-repo contexts — what Phase 2 must build

**Sizing: 30.0B tokens of cross-repo contexts**, split by band 6.0 / 9.0 / 10.0 / 5.0B across
32k / 64k / 128k / 256k.

The lane's pilot implies the unit cost: 531 deduplicated contexts carried 157.6M tokens, i.e. ~297k
tokens per context. At that density, 30B tokens is **≈101,000 contexts** (≈20,000 at 32k, ≈30,000 in
64k–128k, ≈34,000 in 128k–256k, ≈17,000 in the 256k+ remainder). For reference, the pilot produced
531 contexts in one build attempt, so Phase 2 is two orders of magnitude larger and should be
staged: a 1B-token slice first to validate throughput, then the remaining 29B.

Supply check against the census: 191B tokens at 64k–128k, 176B at 128k–256k and 140B at 256k–1M
under the pretraining policy, so 30B is well under one epoch of unique material and needs no
re-reading. Language scope stays Python/Go/JS-TS/Rust; if the multilingual decision is extended to
code later, that is a new decision, not part of this build.

- Consume the #161 output as a tokenized cache over its text column with the Marin tokenizer.
- Require `included_files_json` at build time so decontamination can run per-file (§6).
- Bound longest-context usage by `num_files`/`cross_repo_token_fraction` so "cross-repo" does not
  degenerate into a single huge repository.

### 5.3 Synthetic long instructions and the MRCR-style generator

Full design in `research/synthetic-long-instructions.md`; the load-bearing decisions:

- **Question families:** instance recall by ordinal, by content, ordering, counting,
  set-difference between two near-duplicate request streams, subsequence checks, and
  ignore-instruction variants where the conversation instructs the model to disregard an earlier
  request.
- **Sources and templates differ from `openai/mrcr`:** mrcr uses synthetic nonce-marked
  conversations over generated text. Ours uses operational artifacts (postmortems, migrations,
  manifests, run logs, changelogs) over opaque generated subject ids, in a different register and
  with a different task surface. No mrcr text, template, or string namespace is reused.
- **No LLM in the loop.** Every payload is generated by a deterministic grammar so the answer is
  exactly derivable and verifiable, which is also what keeps eval text from leaking in.
- **Shortcut-closing invariants, asserted at build time:** ordinals are uniform across position
  bands, and payload length is independent of ordinal. Without these, a model can learn position
  heuristics instead of retrieval.
- **Difficulty as six stratified knobs:** needle count (to 32), payload length, distractor
  density, position band, and `confusability` (same subject, different version).
- **Answer format:** short, exact span plus a one-line justification; this is the anti-looping
  format and the reason the synthetic share can sit at 15% without teaching "keep writing".

#### Implemented families and chosen weights

The generator is being built in `experiments/lce_synth/` (PR #13710): five families —
`instance_recall`, `state_tracking`, `aggregation`, `doc_qa`, `structure_queries` — with a
declared default weight vector of 0.40 / 0.20 / 0.15 / 0.10 / 0.15 and a smoke run at
`s3://marin-us-east-02a/marin/experiments/lcsynth/smoke-2026.12.19c/` (5,005 samples, 534M tokens,
0 decontamination hits; ~107k tokens per sample).

**Component C weights chosen here:**

| family | default | **chosen** | why |
| --- | --- | --- | --- |
| `instance_recall` | 0.40 | **0.40** | the MRCR-shaped skill and the metric we are failing; keep the mass |
| `state_tracking` | 0.20 | **0.15** | RULER's tracking tasks are already covered by `aggregation` + `structure_queries` at this share; 20% over-weighted one non-target skill |
| `aggregation` | 0.15 | **0.15** | RULER aggregation/counting; keep |
| `doc_qa` | 0.10 | **0.15** | the only family that transfers to LongBench v2 and AA-LCR; raised with the 0.05 taken from state tracking |
| `structure_queries` | 0.15 | **0.15** | relational queries over natural long text; keep |

These weights are a first-run choice, not a measurement. Arm D of the ablation (§7.3) is the
place to sweep them; a single smoke run cannot rank families.

**Scale this implies:** at the decided 200B budget, component C is **30.0B tokens**
(15%), all from the generator (the license-clean off-the-shelf sets stay as a fallback, not as a
separate allocation). At the smoke run's ~107k tokens per sample that is **≈280,000 samples**
(280,374 to be exact).

| family | weight | tokens | samples (≈107k tokens each) |
| --- | --- | --- | --- |
| `instance_recall` | 0.40 | 12.0B | 112,000 |
| `state_tracking` | 0.15 | 4.5B | 42,000 |
| `aggregation` | 0.15 | 4.5B | 42,000 |
| `doc_qa` | 0.15 | 4.5B | 42,000 |
| `structure_queries` | 0.15 | 4.5B | 42,000 |
| **total** | 1.00 | **30.0B** | **≈280,000** |

By band the samples split 5.0 / 9.0 / 10.0 / 6.0B across 32k / 64k / 128k / 256k.

**Generation budget.** The unit of work is text assembly plus tokenization for stats and
decontamination; 30B tokens is ~120 GB of text (4 chars/token), which lands as tens of GB of
parquet. Cost is CPU-only and embarrassingly parallel, so the honest form is a core-hour figure at a
measured rate:

| per-core throughput | core-hours for 30B tokens | wall clock at 1,000 cores | at 2,000 cores |
| --- | --- | --- | --- |
| 1,000 tokens/s | 8,300 | 8.3 h | 4.2 h |
| 2,000 tokens/s | 4,200 | 4.2 h | 2.1 h |
| 5,000 tokens/s | 1,700 | 1.7 h | 0.8 h |

The smoke run (5,005 samples, 534M tokens) is the calibration point: its wall clock and worker count
give the real rate, and the row that matches should replace this table before the build is sized.
Generation is cheaper than tokenizing the same volume, because the payloads are assembled rather
than read and parsed; the decontamination pass over 30B tokens is the larger downstream cost and is
budgeted with the rest of component decontamination (§6).

**Haystack source, per the 21:40 addendum:** at 256k and 1M the smoke used books because Longmino
had not landed. Longmino now supplies the better haystack — four buckets are built
(`64k-128k`, `128k-256k`, `256k-512k`, `512k-1M`) and `1M+` is rebuilding — so generators should
read `dolma3_longmino_marin` for ≥256k targets and keep `institutional_books` as the fallback.

### 5.4 Short-data replay

The replay component is the existing phase-1 mixture (same tokenizer, same normalizer), sampled at
short lengths. Its share is the single most consequential knob for the looping risk, so the
diagnostic run must include a replay-share sweep at 10% / 15% / 25% on a small model, scoring MRCR
and length-stop rate together.

## 6. Decontamination

Full audit: `research/eval-and-decon-audit.md`.

### 6.1 Current facts

- Datakit's decontamination stage (`lib/marin/src/marin/datakit/decon.py`,
  `experiments/datakit/decontam/`) matches rarest 20-character windows over reference shards, then
  scores candidate pairs with two mmBERT seeds at a 0.6 cutoff, writing a `contaminated` attribute
  that the store and SFT builds drop by id.
- Coverage against our four targets is poor: **MRCR** → only the 10 `micro210` prompts are indexed;
  **LongBench v2** → nothing; **AA-LCR** → questions only (the report documents are published as
  `extracted_text/AA-LCR_extracted-text.zip` under Apache-2.0 but our loader never fetches them, so
  this is a build gap we can close); **RULER** → nothing at all.
- MinHash and exact dedup are intra-store dedup, not benchmark decontamination.

### 6.2 Recipe for this store

1. One-time corpus fix: index the full `openai/mrcr` prompts, LongBench v2 contexts and question
   sets, AA-LCR report documents (`extracted_text/*.zip`), and a pinned RULER rendered task set.
   Bump `ITEMS_VERSION`, rebuild items and keys **in each region** (in-region jobs only).
2. Run normalize → scan → score → mark (0.6) → drop on the LCE components, with exact dedup as a
   safety net.
3. For the cross-repo component, run the same matcher over `included_files_json` so a hit drops the
   whole context rather than a fragment.
4. For our own generator, enforce separation by construction: template namespaces, frozen
   13-gram manifests of every eval document (one hit fails the build), vocabulary denylists, and
   MinHash dedupe against eval sources.

### 6.3 Residual risk, stated plainly

Recall is ~64% on edited copies, paraphrased near-duplicates are unmeasured, precision is ~85%, and
1,052 eval items have no key. A synthetic needle-retrieval item is, by construction, undetectable
by n-gram matching — which is exactly why the generator's sources, templates and namespaces must be
disjoint from `openai/mrcr` rather than merely deduplicated against it.

## 7. Evaluation plan

### 7.1 Prerequisites (scope only — nothing here is built until the proposal is approved)

Status 2026-12-22: all three are now implemented on `lce-mix-natural`; no smoke run has been
launched from this data-only lane, so none has a validated score yet.

1. **Add MRCR at 128k and 256k.** MRCR's protocol window is 73,728 today, and the declared window
   replaces the served window, so bins above 64k never run. Add `MRCR-128k` (`max_context=135232`)
   and `MRCR-256k` (`max_context=262144`) variants in
   `experiments/evaluation/benchmarks/long_context.py` and the catalog/YAML, and verify a 262k
   model actually serves the 128k bins. **Done:** they are protocols `128k` and `256k` of `mrcr`.
2. **Add RULER.** It is absent repo-wide; it needs a pinned rendered task set (13 tasks over
   Paul Graham essays, SQuAD and HotpotQA), not an HF pin. Minimum viable subset: NIAH-multikey,
   NIAH-multivalue, variable tracking, aggregation, and the long-context QA tasks.
   **Done as `ruler`:** `self-long/RULER-llama3-1M@5da49ee` (MIT) covers all 13 tasks at
   32k/64k/128k (`202k` protocol) and 256k. The render is chat-templated, so the wrapper is
   stripped back to RULER's own prompt bytes; the upstream `string_match_all` /
   `string_match_part` metrics and per-task grouping are used. Scores are comparable across
   Marin runs, not to the paper's table (its decode caps differ).
3. **Add AA-LCR** to the eval catalog (importer + scorer + benchmark module + catalog line + YAML +
   tests). It is Apache-2.0 and already used as a decon source, so the pin exists; only the
   evaluation path is missing. **Done as `aa-lcr`:** documents joined from the pinned
   `extracted_text` archive, the publisher's version 1.1 equality-checker judge prompts used
   verbatim, `requires_judge=True` with the Together binding in `evaluations.yaml`. The publisher
   does not release its harness input format, so the document presentation is Marin's own and is
   stated in the module docstring.


### 7.2 Primary metrics per run

| Metric | Protocol | Notes |
| --- | --- | --- |
| MRCR accuracy by bin x needles | existing `mrcr` variants + new 128k/256k | report 8k/16k/32k/64k/128k/256k separately; the 64k–131k bin is the one Snowball failed (3.9%) |
| RULER | new | report per-task and mean |
| LongBench v2 | existing (`no-thinking`, `thinking`) | short/medium/long labels already supported |
| AA-LCR | new | 100 questions, accuracy |
| GraphWalks | existing | structural retrieval, cheap sanity check that cross-repo data helps rather than distorts |
| GPQA (generative + likelihood) | existing | **looping guard** |
| IMO AnswerBench | existing (LLM-judged) | reasoning guard; judge identity matters |
| Length-stop rate | Finelog generation telemetry | the #134 tripwire: 2% → 43% is the failure mode being avoided |

### 7.3 Ablation design

| Arm | What it is | Purpose |
| --- | --- | --- |
| A (baseline) | Mochi recipe: cooldown weights, `>65,536` upweighted 4x, at matched 200B tokens | reproduces the current stage at the same budget |
| B (proposal) | the §3 200B table, same model, same schedule | the effect of the mix |
| C (B without cross-repo) | B minus B2's 30B, mass redistributed to A and B1 | isolates the #161 contribution |
| D (B without synthetic) | B minus C's 30B, mass redistributed to A and B1 | isolates procedural-instance teaching |
| E (replay sweep) | B at replay 10% / 15% / 25% (mass to/from A) | picks the replay share on MRCR + length stops together |

Run order: small model on the materialized OSS store first (A/B at a scaled-down budget, then C/D/E
at the winning replay share) → full model at 200B only if the small-model direction is positive.
Every arm evaluates through §7.2, including the guards. A single-arm, single-seed result is a
direction, not a decision.

An existing `mix25` long-context ablation already exists under
`s3://marin-us-east-02a/marin/experiments/longctx-ablation/` (`control` vs `lctx50`, three seeds at
d512/d1024/d1536, with `loss-eval-lctx` CSV output). Its harness and seed structure are the right
starting point for this ablation; its results were not re-derived here, so the proposal does not
claim them as evidence.

## 8. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Looping from replay (2% → 43% stops) | replay ≤15% by default with a measured sweep; short-answer synthetic format; length-stop rate is a gate, not a diagnostic |
| Cross-repo supply collapses under strict licensing | decision D2; census measures both policies before the build |
| Syntactic/semantic contamination of MRCR by our generator | disjoint sources, templates and namespaces; 13-gram frozen manifests; generator never reads eval files |
| 256k natural supply is thin (books + Longmino only) | S3 is only 15% of the budget; accept fewer passes on unique material; do not fake length by stitching unrelated books into one "document" |
| Measured Longmino supply is ~54% of the dataset card's totals (128.1B vs 239.9B across the five buckets) | **resolved**: exact counts show the cache equals the raw corpus (18,986 vs 18,986 and 6,408 vs 6,410 documents in the two buckets checked over every shard), so the card counts a pre-filter pool. Size against the measured caches. |
| MRCR gain does not transfer past 64k | prerequisites in §7.1; the 128k/256k variants gate the claim |
| Long-context data degrades short-context skills | replay share and the GPQA + length-stop guards; compare A/B on short-context evals as well |
| Duplicate books between `PleIAs/English-PD` and `common_corpus/english` inflate the book share | dedup pass before weighting; if overlap is high, English-PD is a refresh, not an addition |

## 9. Decisions needed

| # | Decision | Status | Outcome |
| --- | --- | --- | --- |
| D1 | Rebuild the 23T Harrier store, or express LCE mixing over per-source caches + length buckets? | **decided** | Do not rebuild. Per-source caches with length bands; surviving-copy search already run and documented in §2.2. |
| D2 | Cross-repo licensing: permissive-only, or the pretraining policy? | **decided** | Pretraining policy for Stack v3; per-file license fields retained for a permissive-only variant. New external data still excludes non-commercial or unclear licenses. |
| D3 | Budget | **decided 2026-12-20** | **200B tokens.** 100B would give the 256k band only 5B tokens; 500B is deferred until 200B shows the curve still rising. |
| D4 | Languages | **decided 2026-12-20** | **All languages.** 22.5B tokens (11.3% of the mix) of non-English material inside component A, from public-domain and CC-BY sources. |
| D5 | Add the >64k MRCR variant, RULER and AA-LCR before the ablation? | **decided in scope** | Add them to the plan as prerequisites; scope only, no builds until approval |
| D6 | Approve tokenizing Longmino's length buckets in region? | **done 2026-12-20** | All five buckets at 64k+ are built with the Marin tokenizer: `dolma3_longmino_marin/{64k-128k,128k-256k,256k-512k,512k-1M,1M+}@2026.12.19` (`experiments/datasets/longmino_marin.py`; jobs `/benfeuer/lcemix-longmino-build`, `-build2`). Measured supply 126.6B tokens above 64k, 78.6B above 128k, 43.6B above 256k. `1M+` needed 32 GiB workers and a batch-8 flush after nine OOM kills. 32k–64k and shorter buckets remain available if the 32k stage needs them. |

## 10. Immediate next steps on approval

1. Add MRCR-128k/256k variants, RULER, and AA-LCR to the evaluation catalog (§7.1).
2. Extend the decontamination corpus (MRCR full prompts, LongBench v2 contexts, AA-LCR documents,
   RULER set) and rebuild items/keys in-region.
3. Commission the #161 Phase 2 build for **30B cross-repo tokens** (≈101k contexts; 1B-token slice
   first, then the remainder).
4. Build the length-selected natural component (90B prose incl. 22.5B multilingual, 30B natural
   long code) and the **30B-token / ≈280k-sample** generator run.
5. Run the ablation at 200B (A/B first, then C/D/E); the small-model arms can run on the
   `harrier-oss-v1-0.6b-50m-k40-q5-v1` ladder as the cheap preliminary.
6. Add the eval prerequisites (§7.1) before judging anything past 64k.
