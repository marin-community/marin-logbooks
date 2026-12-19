# Natural long-form data on Hugging Face: survey for the LCE mix

Survey date 2026-12-19. Scope: books, long scientific/technical/legal documents,
long-document QA and summarization, and long multi-turn dialogue. This is the
input survey for `MIX-PROPOSAL.md`; it is not the proposal.

**Bottom line.** Almost all permissively licensed natural long text on HF is
books. The `PleIAs/*-PD` book collections are the only large, clean, openly
licensed source of natural documents whose *median* length is already above
64k tokens, and they are the only realistic way to add natural 128k+ token mass
without stitching. Papers, legal documents, regulatory filings and QA/summary
datasets all cluster at 5-15k tokens per document: they add domain diversity,
not length. Long multi-turn dialogue with a clean license essentially does not
exist above ~16k tokens; AMI is the only clean source and it peaks around 13k
tokens per meeting. Above 256k tokens the natural pool is books plus the
Longmino pool we already use.

## Marin baseline (what "overlap" is measured against)

Read from `lib/marin/src/marin/datakit/sources.py` and
`lib/marin/src/marin/datakit/download/*.py`. Sources relevant to this survey:

| Group | Registry entries |
|---|---|
| Books | `common_corpus/english` (PleIAs Common Corpus, English + Open{Science,Government,Culture} only, 1,015B tok), `institutional_books` (204B), `cp/project_gutenberg` (4.9B), `cp/pre_1929_books` (10.6B), `cp/doab` (2.9B), `cp/pressbooks` (0.1B), `cp/library_of_congress` (8.1B), plus dolma `gutenberg` |
| Papers / technical | `finepdfs` (1,186B + 18 language subsets), `dolma4pdfs` (1,804B), `cp/arxiv_papers` (6.6B), `cp/peS2o` (40.7B), `cp/pubmed` (38.1B), `biocorpus` (9.1B), dolma `arxiv`/`pes2o` |
| Legal / regulatory | `cp/caselaw` (17.6B), `cp/uspto` (142.4B), `cp/usgpo` (7.8B), `cp/regulations` (1.3B), `cp/uk_hansard` (2.1B), `sec-edgar` (334.9B) |
| Dialogue | `cp/stackexchange` (21.9B), `cp/ubuntu_irc` (1.8B), `agenttrove` (9.0B) |
| Long pools | `dolma3_longmino_pool` (8k-16k 144B, 16k-32k 118B, 32k-64k 138.9B, 64k-128k 96B, 128k-256k 60.8B, 256k-512k 35.1B, 512k-1M 21.5B, 1M+ 26.9B) |

Consequence for reading the tables: Longmino already gives us **144.3B tokens
in >128k-token documents** and **83.5B tokens in >256k-token documents**
(bucket totals from `experiments/datasets/longmino.py`, which cites the Olmo 3
report). Any new natural source has to justify itself by *domain or language
diversity*, not by length mass.

## Candidates

Column key:

- **len @32k/64k/128k/256k** = share of *documents* above that token threshold.
- Evidence marker on every length figure: **M** measured (HF `datasets-server`
  statistics: median/mean/max of the text column in characters, converted at
  4.3 chars/token, or the dataset's own token column), **C** derived from the
  dataset card's word/title totals, **I** inferred by lognormal fit from
  (median, mean) or by document type. Token-weighted shares (larger than
  document shares) are given in the per-category sections.
- **overlap** = whether a Marin registry entry has the same provenance. This is
  a provenance judgement, not a measured n-gram overlap.

### 1. Books

| repo@rev | cat | license | verdict | size | len @32k/64k/128k/256k | overlap | quality notes |
|---|---|---|---|---|---|---|---|
| `PleIAs/English-PD@0d45147` | books EN | public domain, no HF tag (card: pre-1884, EU CDSM Art.14) | ALLOW | 736,214 books / 78.6B words / 360 GB | 79/60/38/19% (M sample + I) | partial: `common_corpus/english` | IA OCR, PleIAs claims spelling/format repair; duplicate editions across IA scans; 19th-c. orthography |
| `manu/project_gutenberg@164853d` | books mul | Project Gutenberg licence (PD in US) | ALLOW | 68,105 books / 31 GB (en 61,340 / 25.6 GB) | mean 97k (C+M), no median | YES: `cp/project_gutenberg`, dolma `gutenberg` | hand-proofread; PG header/footer boilerplate per book |
| `PleIAs/French-PD-Books@21abfb3` | books FR | public domain | ALLOW | 289k books / 16.4B words / 76 GB | 49/30/15/6% (M 16k rows + I) | none (datakit drops non-EN) | Gallica OCR; explicit `ocr` flag; median 301 pages |
| `PleIAs/German-PD@c0bff20` | books + periodicals DE | public domain | ALLOW | 260,638 texts / 37.7B words / 199 GB | mean 144k words ≈ 192k tok (C) | none | IA + European national libraries; OCR |
| `PleIAs/Latin-PD@954f5ab` | books LA | public domain | ALLOW | 159,070 titles / 16.5B words / 92 GB | mean 104k words ≈ 138k tok (C) | none | OCR; Latin |
| `PleIAs/Italian-PD@4dc027b` | books IT | public domain | ALLOW | 171,113 titles / 12.9B words / 60 GB | mean 75k words ≈ 100k tok (C) | none | OCR |
| `PleIAs/Spanish-PD-Books@001eaf1` | books ES | public domain | ALLOW | 302,640 texts / 13.9B words / 55 GB | mean 46k words ≈ 61k tok (C) | none | BDH + IA; OCR |
| `histde/1k-books-corpus@1548de5` | books DE 1800-79 | CC Public Domain Mark | ALLOW | 1,111 books / 299,610 pages / 348 GB (incl. page images + hOCR) | page-level only; needs book stitching | none | MDZ scans; high-quality hOCR; token volume tiny |
| `franciscojmavila/alba-v2-corpus-pd-books@3b992fb` | books | none stated | NEEDS-REVIEW | 3.5 GB | not measured | unknown | no licence statement, no provenance |
| `Geralt-Targaryen/books3@669aefe` | books (Books3) | tagged MIT, actually pirated in-copyright | BAN | 55.8 GB | — | overlaps `cp/pre_1929_books` conceptually | Books3 is the shadow-library dump; the MIT tag is false |

Best three: `PleIAs/English-PD` (only large natural corpus with median >64k),
`manu/project_gutenberg` (cleanest English long text, but already covered),
`PleIAs/French-PD-Books` + the other non-English `*-PD` sets (real diversity at
zero licence risk, and currently excluded from our pipeline by the English-only
filter in `common_corpus`).

### 2. Long scientific / technical / legal documents

| repo@rev | cat | license | verdict | size | len @32k/64k/128k/256k | overlap | quality notes |
|---|---|---|---|---|---|---|---|
| `HFforLegal/case-law@dc0151f` | US+FR case law | CC-BY-4.0 | ALLOW | 25.8 GB (us split 9.1 GB) | ~5% / ~0 / ~0 / ~0 (I: opinions 5-30k tok) | partial: `cp/caselaw` | CAP-derived text; clean; FR subset included |
| `allenai/us-patents@19aea30` | patents | ODC-BY | ALLOW | 124 GB, 1M-10M rows | ~0 / ~0 (I: 5-15k tok/patent) | YES: `cp/uspto` (142B tok) | structured claims/abstract/description; cleaner than common-pile uspto |
| `PleIAs/WTO-Text@f7c825d` | trade law/technical | CC0 | ALLOW | 5.5 GB | ~10% / ~2% (I: 5-50k tok) | partial: Common Corpus OpenGovernment | digital-born, clean; narrow domain |
| `do-me/EUR-LEX@eea924e` | EU legislation | CC-BY-4.0 | ALLOW | 16.9 GB | ~10% / ~2% (I) | none | HTML/TXT extraction; CELEX metadata |
| `dennlinger/eur-lex-sum@33ecb2d` | EU law + summaries | CC-BY-4.0 | ALLOW | 35.6 GB, 24 languages | ~10% / ~2% (I) | none | document/summary pairs; good for long summarization |
| `coastalcph/multi_eurlex@d0318b7` | EU law | CC-BY-4.0 | ALLOW | 12.5 GB, 24 languages | ~10% / ~2% (I) | none | doc-level labels; multilingual |
| `abigailhaddad/federal-register@dab20ecd` | US rules/notices | none stated (US Gov work, PD) | ALLOW | 19.7 GB | ~5% / ~1% (I: rules 2-20k tok) | partial: `cp/regulations`, `cp/usgpo` | API full text, 1994-present, per-document |
| `kvenanzi/congressional-record-speeches-1995-2026@c1f5c72` | floor proceedings | CC0 | ALLOW | 3.2 GB, 10.8M speeches | 0 (M: median 100 chars / 18 words per speech) | partial: `cp/library_of_congress` | speech-segmented; must concatenate by day/section to be long |
| `open-data-benchmarks/us-supreme-court-opinions-dataset@1564078` | case law | CC-BY-4.0 | BAN | 0.3 GB | unusable (M: 72 unlabelled columns, `text` median 106 chars) | redundant with `cp/caselaw` | scraped CSV with a broken schema |
| `pile-of-law/pile-of-law@2e96169` | legal mix | CC-BY-NC-SA-4.0 | BAN | 70.5 GB | — | overlaps several `cp/*` legal entries | non-commercial |
| `anon-rabbit/annual_reports@6e30680` | annual reports (PDF) | tagged apache-2.0, actually copyrighted | BAN | 386 GB | — | overlaps `sec-edgar` | 180 tar shards of PDFs; licence tag false |
| `AlgorithmicResearchGroup/s2orc_full@88eb8ca` | full-text papers | ODC-BY as tagged | BAN | 1.4 TB | ~0 / ~0 (I: 3-10k tok) | YES: `cp/peS2o` (40.7B) | "decontented" text (citations stripped); publisher full text under an ODC-BY claim is not a licence we can rely on |
| `Mearman/OpenAlex@bdf0ed5` | paper metadata | CC0 | ALLOW (not for long docs) | 2.0 TB | n/a: abstracts only, ~200 tok | partial: `common_corpus/english` | no body text; useful for metadata joins only |
| `Zenodo-ML/Doctoral-Theses-France-1985-2025@a9de913` | thesis metadata | other | BAN | 0.59 GB | n/a: no full text | none | titles/abstracts/jury only — does not fill the thesis gap |
| `FrancophonIA/French_Doctoral_Theses@d76dfc1` | thesis metadata | none | BAN | 1.36 GB | n/a | none | no licence; metadata-level |
| `crumb/openstax-text@8f502ca` | textbooks | CC-BY-4.0 | ALLOW | 2.5 GB, 3.35M sentence rows | needs reassembly (M: median 30 chars/row) | none | 76 OpenStax books only; ~15M tokens total |
| `MedRAG/textbooks@9c72838` | medical textbooks | none | BAN | 1.05 GB | chunks ≤1000 chars | none | copyrighted textbooks, chunked |
| `ccdv/arxiv-summarization@240aaf1` (document config) | papers | none | NEEDS-REVIEW | 26.1 GB, 148,896 docs | ~1% / ~0 (M: median 27.3k chars ≈ 6.4k tok) | YES: arXiv | decontented; abstract column only |

Best three: `HFforLegal/case-law` (longest per-document legal text with a
credible CC-BY tag), `do-me/EUR-LEX` + `dennlinger/eur-lex-sum` (a whole
jurisdiction we do not have, multilingual, clean reuse terms), and
`PleIAs/WTO-Text` (small but genuinely long technical-legal prose).
`allenai/us-patents` is high quality but duplicated by `cp/uspto`.

### 3. Long-document QA / summarization

| repo@rev | cat | license | verdict | size | len @32k/64k/128k/256k | overlap | quality notes |
|---|---|---|---|---|---|---|---|
| `ccdv/govreport-summarization@4e21184` | long summarization | none stated (CRS reports are US Gov PD) | ALLOW | 1.06 GB, 17,517/973/973 docs | 3/0/0/0% docs, 9/1/0/0% tokens (M+I) | none | CRS reports; TOC/pagination boilerplate; median 9.9k tok |
| `launch/gov_report@32feeae` | long summarization | CC-BY-4.0 | ALLOW | 13.5 GB | same documents | none | adds extractive segment annotations |
| `kensho/DocFinQA@64ebaff` | long-doc QA (finance) | MIT | ALLOW | 6.0 GB | ~10% / ~0 (I: 10-K/10-Q 20-60k tok) | YES: `sec-edgar` | QA over full filings; filings themselves are public |
| `bigai-nlco/LooGLE@4b50b4c` | long QA/summ eval | CC-BY-SA-4.0 | NEEDS-REVIEW | 3.5 GB | ~5% (I) | mixed | share-alike; eval-oriented |
| `zai-org/LongBench@5e628be` | long-doc eval | none | NEEDS-REVIEW | 0.62 GB, 4,750 items | card: most tasks 5-15k | mixed upstream | eval only |
| `zai-org/LongBench-v2@2b48e49` | long-doc eval | apache-2.0 | NEEDS-REVIEW | 0.66 GB | card: up to ~2M words | mixed, incl. in-copyright books | eval; licence tag does not cover upstream inputs |
| `princeton-nlp/HELMET@dddb209` | long-doc eval | none | NEEDS-REVIEW | 27.1 GB | mixed | mixed | eval only; no licence statement |
| `PrincetonPLI/LongProc@44680d4` | long generation | apache-2.0 | ALLOW | 0.14 GB | mixed | none | model-generated outputs over real long documents; not natural text |
| `GEM/squality@fe55e9a` | long QA/summ | CC-BY-4.0 | ALLOW | script-only | card: ~5k tok docs | none | too short to matter for LCE tokens |
| `caskcsg/LongMagpie_multidoc_longcontext_dataset@70b3bf3` | multi-doc long context | none | NEEDS-REVIEW | 12.7 GB | not measured | unknown | no licence statement, no provenance |

Best three: `ccdv/govreport-summarization` (cleanest long-document supervision
we can lawfully use, but short), `kensho/DocFinQA` (long filings with QA), and
`GEM/squality` for a small human-written long summarization eval. None of these
adds meaningful >32k token mass; they are SFT/eval material.

### 4. Long multi-turn dialogue

| repo@rev | cat | license | verdict | size | len @32k/64k/128k/256k | overlap | quality notes |
|---|---|---|---|---|---|---|---|
| `allenai/WildChat-4.8M@c827c6d` | in-the-wild chat | ODC-BY | BAN | 15.3 GB, 781,368 conversations | 0 across all (M: `turn` mean 2.32, median 1, max 249) | none | derivative of ChatGPT outputs plus real PII; the ODC-BY tag cannot cure the upstream terms |
| `lmsys/lmsys-chat-1m@200748d` | in-the-wild chat | "other", gated | BAN | 142.7 GB | — | none | gated custom terms; not a usable training licence |
| `Salesforce/dialogstudio@71e5a7e` | dialogue aggregation | tagged apache-2.0 | BAN | 354 GB | — | none | re-hosts ~80 corpora with heterogeneous terms; the tag cannot cover them |
| `edinburghcstr/ami@46f28f2` | multi-party meetings | CC-BY-4.0 | ALLOW | 48 GB (audio) + transcripts, ~100 h | ~1% / 0 (I: ~13k tok per 1h meeting) | none | manual transcripts; utterance-level rows need stitching; best clean long-dialogue source |
| `PleIAs/YouTube-Commons@9addbab` | spoken transcripts | CC-BY-4.0 (per-video `license` column) | ALLOW | 168 GB, ~250k videos | ~0 (I: 1.5-7k tok/video) | none | ASR transcripts, 6 languages with >1B tokens each; monologue-heavy |
| `zai-org/LongAlign-10k@12f17c4` | long instructions | none | NEEDS-REVIEW | 2.3 GB, 9,888 rows | 13/2/0/0% (M: `length` median 12,564, mean 17,569, max 65,510 tok) | none | built from real long documents; the only honest token-level length column I found |
| `pszemraj/qmsum-cleaned@d926f9c` | query-based meeting summ | tagged apache-2.0 | NEEDS-REVIEW | 0.05 GB, 1,257 rows | ~4/0/0/0% (M: `input_token_count` median 13,219, max 40,347) | none | upstream QMSum terms are research-flavoured |

Best three: `edinburghcstr/ami` (the only clean, genuinely long human-human
multi-party corpus), `PleIAs/YouTube-Commons` (clean CC-BY spoken long-form,
multi-lingual), and `pszemraj/qmsum-cleaned` as eval only. This category is
otherwise a dead end for training data — see Gaps.

## Gaps

1. **Above 256k tokens, natural data is books plus Longmino.** Measured or
   inferred medians: English-PD 87k tokens, French-PD-Books 31k, papers ~6-8k,
   legal opinions ~10-25k, meetings ~13k, long-instruction sets ~12k. Only
   English-PD (and, per card totals, German/Latin/Italian PD) has a tail above
   256k. Even there, my lognormal fit says ~19% of documents and ~64% of tokens
   exceed 256k, and only ~8% of documents exceed 512k.
2. **No openly licensed full-text thesis corpus exists on HF.** Every hit for
   "theses" is metadata plus abstracts (`Zenodo-ML/Doctoral-Theses-France-*`,
   `FrancophonIA/French_Doctoral_Theses`). A 150-300 page thesis is 40-120k
   tokens — exactly the 64k-128k band where natural supply is thinnest. These
   would have to be harvested from national ETD repositories under their own
   terms, not from HF.
3. **No standards/specifications corpus.** ISO/IEC/ANSI/EN are paywalled; IETF
   RFCs are freely readable but carry IETF Trust terms and no maintained HF
   corpus exists (`ufca-llms/Ulysses-RFCorpus` is a Portuguese retrieval set
   with no licence); W3C/WHATWG specs are permissive but nobody has packaged
   them. This is a build-it-yourself gap, small in tokens but high in
   "reference-document structure" diversity.
4. **No technical manuals.** Nothing with a usable licence.
5. **Long multi-turn dialogue is essentially unavailable.** WildChat and LMSYS
   are both licence-blocked and, from measured turn counts, mostly 1-3 turns
   anyway. AMI is clean but caps at ~13k tokens per meeting. Anything at 32k+
   in this category has to be constructed (concatenated meetings, procedural
   MRCR-style generation), not sourced.
6. **Long-document QA/summarization datasets are all below 32k.** GovReport
   median 9.9k, arXiv-summarization 6.4k, QMSum 13.2k, LongAlign 12.6k. They
   are supervision signal, not length mass.
7. **Multilingual long books are on the table and we are not using them.** The
   `common_corpus` download step keeps only `language == "English"`, so
   French/German/Italian/Spanish/Latin PD books are excluded even though the
   licence position is the best in this whole survey.

Implications for mixture design: natural long documents should be sized as
"books + PDFs (+ code from the cross-repo lane)" and treated as the backbone of
the 64k-256k stages; every other natural source is a diversity term at a few
percent. If the 256k+ stage needs more than ~80-150B tokens of natural text, it
must come from stitching (book series, multi-document packs, repo-level code),
not from more corpora. And because `PleIAs/English-PD` probably overlaps
`common_corpus/english`, its marginal contribution must be measured with a
dedup pass before it is weighted as new data.

## Method and limitations

**Metadata.** Every row's repo id, revision (`sha`, first 8 chars of the repo's
current `main` commit), licence tag, `usedStorage` and `size_categories` come
from `https://huggingface.co/api/datasets/<repo>` on 2026-12-19. `size` in the
tables is `usedStorage` in bytes converted to GB — it includes images, audio and
duplicated formats, so it is an upper bound on text bytes. Where a card states
word or title totals I quote the card and mark it **C**.

**Length distributions.** Nothing was downloaded. Character-level length
statistics come from
`https://datasets-server.huggingface.co/statistics?dataset=…&config=…&split=train`,
which returns `mean`, `median`, `min`, `max` for a string column — it does not
return quantiles, so the threshold shares are never directly observed. I convert
characters to tokens at 4.3 chars/token (English prose under a Llama-3-class
tokenizer; 3.8-4.2 for the Romance/Germanic sets, so non-English figures are
slightly optimistic) and mark those **M**. Shares above 32k/64k/128k/256k are a
lognormal fit through (median, mean); they are marked **I** and should be read
as order-of-magnitude. Two exceptions carry true token counts from the
dataset's own columns: `QMSum` (`input_token_count`) and `LongAlign-10k`
(`length`). For those, means/medians/max are exact and only the threshold
shares are fitted.

**Coverage caveat.** The statistics endpoint only sees the parquet files it
converted. For `PleIAs/English-PD` that was 7,000 of 736,214 books (~1%); the
repo shards are 1,000 randomly selected books each, so the sample should be
representative, but I did not verify that. Several repos have no converter
(`ccdv/mediasum`, `manu/project_gutenberg`, `Zenodo-ML/*`, `kensho/DocFinQA`
exceeds the 1 GB JSON limit, `do-me/EUR-LEX` timed out, `PrincetonPLI/LongProc`
not found), so their length figures are inferred from document type and size
only.

**Licence verdicts.** I applied the programme rule "when in doubt, ban". Two
consequences worth calling out. Public-domain book corpora whose HF card has no
`license:` field are marked ALLOW because the card documents the public-domain
basis (pre-1884 publication, EU CDSM Art. 14, CC Public Domain Mark) — that is
the whole design of those collections. Repos that re-host third-party text under
a permissive tag they cannot legally grant (`Geralt-Targaryen/books3` "mit",
`anon-rabbit/annual_reports` "apache-2.0", `Salesforce/dialogstudio`,
`pile-of-law`'s NC tag on otherwise-PD material) are BAN or NEEDS-REVIEW
regardless of the tag.

**Overlap.** Determined by comparing provenance against
`lib/marin/src/marin/datakit/sources.py`. "none" means no registry entry shares
that provenance; it does not mean no n-gram overlap. The one overlap I consider
material and unresolved is `PleIAs/English-PD` vs `common_corpus/english`,
since the Common Corpus "OpenCulture" component (967B tokens) covers public
domain books from cultural-heritage repositories.

**Not measured.** Dedup rate, OCR error rate, language mix and boilerplate share
are qualitative, drawn from dataset cards and the corpora's known construction.
No quality or toxicity filtering was attempted.
