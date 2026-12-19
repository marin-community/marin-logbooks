# Synthetic and curated long-context instruction data: survey and MRCR-style generator design

Status: research note for the LCE mix program (`lce-mix-natural`), 2026-12-19.
Scope: Part 1 surveys released long-context instruction/SFT sets that could enter a Marin long-context-extension
(LCE) mix; Part 2 drafts a procedural generator for our own multi-turn instance-recall data.

Method and limits:

- All facts below were read from live metadata, not from memory: `https://huggingface.co/api/datasets/<repo>`
  (commit `sha`, `lastModified`, `cardData`, siblings), dataset cards via
  `https://huggingface.co/datasets/<repo>/raw/main/README.md`, and per-column statistics from the HF dataset viewer
  (`https://datasets-server.huggingface.co/statistics?...`). Papers were read through arXiv HTML/search results.
- No dataset files were downloaded and no object storage was listed. "Measured length" therefore means the HF
  viewer's per-column character statistics or an explicit `length` field in the dataset, not our own tokenizer pass.
- Character counts are converted with ~4 chars/token for English and flagged where Chinese is likely
  (~1.5–2 chars/token). Every conversion here is labelled approximate.
- License verdicts follow the program rule: **when in doubt, ban**. "ALLOW" means an explicit, permissive grant is
  present in the card or a `LICENSE` file at that revision. It is not legal advice. "NEEDS-REVIEW" means we found a
  grant or plausible grant but something material is undocumented; those sets are treated as banned until cleared.
- A row's presence in this survey is not an endorsement of training on it.

---

## Part 1 — Survey

### 1.1 Verdict table

Length columns are per-example total input length. "Rows" is from the HF viewer (`statistics.num_examples`) or the
card. `@sha` is the commit reviewed.

| # | Set | Verdict | Rows | Length distribution | Construction | Eval/pretrain overlap risk | One-line recommendation |
|---|-----|---------|------|---------------------|--------------|----------------------------|-------------------------|
| 1 | `zai-org/LongAlign-10k` @`12f17c4` | **BAN** (no data license) | 9,888 | median 12.6k tok, mean 17.6k, max 65.5k; ~65% ≤16k, ~23% 16–32k, ~12% 32–64k, ~0 >64k | Self-Instruct over 9 long corpora, questions+answers by Claude 2.1 | Docs are books/encyclopedia/papers/code → doc-level overlap with LongBench v2 / AA-LCR plausible; MRCR/RULER none | Do not ship; treat as a format reference only |
| 2 | `donmaclean/LongMIT-128K` @`67f5102` | **BAN** (Apache-2.0 claim not backed by sources) | 15,426 | built toward 128K targets; no per-example length field | Multi-hop QA over 1–4-clue passage sets assembled from Pile/ScienceDaily/Baike/ChatGLM-fin corpora | Source corpora include all-rights-reserved web/science text; Pile-PMC; doc-level overlap with real-doc evals | Copy the multi-hop *recipe*, not the data |
| 3 | WildLong (arXiv 2502.16684) | **NOT AVAILABLE** | — | 150K synthesized pairs, docs 2K–30K tok (single) and 2×2K–20K (multi) | WildChat meta-information graph → GPT-4 instructions over SlimPajama docs | Would use SlimPajama → overlaps our pretraining mix | No artifact exists (no HF repo, no GitHub); only the method is usable |
| 4 | `nvidia/ChatQA2-Long-SFT-data` @`8e870fd` | **BAN** (CC-BY-NC-2.0) | ~128k rows across `long_sft` train+test | viewer: median context ≈49k chars (~12k tok), tail ≈190k chars (~48k tok) | `long_sft` = LongAlpaca-12k + GPT-4 samples from Open Orca + `togethercomputer/Long-Data-Collections`; `NarrativeQA_131072` = synthetic NarrativeQA expansion | Inherits LongAlpaca-12k's NC terms and NarrativeQA; doc-level overlap with real-doc evals | Excluded on license alone |
| 5 | `nvidia/ChatQA-Training-Data` @`164f018` | **BAN** (license "other") | ~100k–1M rows | per-config; `sft` mix of 9 short-doc QA sets | ChatQA-1 SFT: DROP, NarrativeQA, NewsQA, Quoref, ROPES, SQuAD1.1/2.0, TAT-QA + synthetic convQA | DROP/TAT-QA are themselves benchmarks | Do not use |
| 6 | `Yukang/LongAlpaca-12k` @`46dce92` | **BAN** (CC-BY-NC-4.0 `DATA_LICENSE`) | 12,000 | median instruction 33.8k chars (~8.4k tok), max 191k chars (~48k tok) | 9k long-doc QA pairs from arXiv papers + 3k short instructions (also NC) | arXiv docs overlap pretraining; eval doc overlap plausible | LongLoRA data license is explicitly non-commercial |
| 7 | `princeton-nlp/prolong-ultrachat-64K` @`a51794f` | **NEEDS-REVIEW → BAN** (no card, no license file) | MDS shards, unlabelled count | packed to 65,536 tok | UltraChat packed/scrambled to long sequences | UltraChat is public chat data (would echo into short-context evals) | Only if UltraChat (MIT) provenance is re-derived by us |
| 8 | `zai-org/LongWriter-6k` @`0db15c0` | **ALLOW** | 6,000 | outputs 2k–32k *words* (≈3k–45k tok); inputs short | AgentWrite plan-then-write over curated instructions | Low: long-*output* family, not retrieval | Useful only as a length/stop-control regularizer |
| 9 | `THU-KEG/LongWriter-V-22K` @`01b6c2f` | **BAN** (no license; multimodal) | 19,378 | image-conditioned long writing | long writing with interleaved generated images | n/a for text-only LCE | Skip: needs image inputs |
| 10 | `zai-org/LongCite-45k` @`b776b01` | **ALLOW** (Apache-2.0) | 39,695 | prompt median 62k chars (≈15k tok en / ~35k tok zh), max 691k chars | Self-synthesized long QA with sentence-level citations, en+zh, up to 128k words | Citation format overlaps LongBench-Chat/LongCite evals; docs from long corpora | Best available "long context + verifiable attribution" set; use sparingly |
| 11 | `zai-org/LongReward-10k` @`9d5f9b1` | **ALLOW** (Apache-2.0) | 10,000 sft + DPO pairs | context median 53k chars (~13k tok), max 334k chars (~84k tok) | GLM-4-0520 self-instruct (LongAlign recipe) + RLAIF preference pairs | Same doc-family risk as LongAlign | The only usable long-context *preference* set we found |
| 12 | `LumiOpen/synth-long-context-SFT` @`1a930b8` | **NEEDS-REVIEW** (Apache-2.0 + LICENSE, provenance undocumented) | 1,039,377 | p50 33k tok; 47% >64k; 25.5% 128–256k; max 330k (card) | undocumented; conversational `{id, messages}` | Unknown source pool — cannot check pretraining or eval overlap | Highest-value *candidate* in the table if LumiOpen documents construction |
| 13 | `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` @`90fa981` | **ALLOW** (OpenMDW-1.1) | 10,000 | targets 2,048 / 4,096 / 8,192 / 16,384 / 32,768 / 65,536 / 131,072 | fully programmatic: arithmetic, hex sorting, variable expansion, CSV transforms; no LLM anywhere | zero text overlap by construction; adjacent to LongProc-style evals but not identical tasks | Cheapest legal way to buy long-range tracking/ordering competence |
| 14 | `nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1` @`4b60166` | **ALLOW** (OpenMDW-1.1 + Apache-2.0) | 4,335 | long-book segment translation, targets to 131k | programmatic long-context translation over PG19 books | PG19 is in most pretraining mixes (repetition, not contamination) | Optional filler; low priority for MRCR |
| 15 | `Tongyi-Zhiwen/DocQA-RL-1.6K` @`dbee14e` | **ALLOW** (Apache-2.0) | 1,600 | doc lengths vary (DocMath reports, legal/financial docs, multi-doc) | 600 DocMath + 600 DeepSeek-R1-synthesized logic MC + 400 MuSiQue/MultiHopRAG | Directly contains MuSiQue, MultiHopRAG, DocMath items → those benchmarks are burned | Usable for RL/verifiable long-doc QA; not for MRCR |
| 16 | `THU-KEG/LongWriter-Zero-RLData` @`7a81ac3` | **ALLOW** (Apache-2.0) | 8,605 | long-form writing prompts, long outputs | RL training data for long generation | Low | Optional; length-behaviour shaping only |
| 17 | `akoksal/LongForm` @`c4d2836` | **ALLOW** (MIT) | 23,652 train rows | evidence-augmented long-form QA; evidence is a set of short chunks, not one long context | Long-form QA with retrieved evidence | Low | Too short to matter for LCE; skip |
| 18 | `michaelkrumdickkensho/LongDocumentQA` @`2ad11ab` | **BAN** (no license anywhere) | 225 | 178 MB total, i.e. long docs | small long-document QA set | unknown source docs | Unlicensed and tiny |
| 19 | `OpenFormosa/barbet-long-context-sft` @`a5a7ba5` | **BAN** (license "other" + civic gating) | 10M–100M | mixed | translated/synthesized long SFT for Taiwan-centric models | opaque | License is a bespoke policy document, not a grant |

Eval sets we must decontaminate against (never train on):

| Eval | Repo @sha | License | Notes |
|------|-----------|---------|-------|
| OpenAI MRCR | `openai/mrcr` @`f4c69fa` | MIT | multi-turn 2/4/8-needle instance recall; 438 entities, 10 writing formats, gpt-4o responses, hash-prefixed answer, SequenceMatcher grading; bins 4k→1M |
| RULER | `lighteval/RULER-*` (e.g. `RULER-65536-Qwen-3` @`d03368e`); original `NVIDIA/RULER` | none on the lighteval ports; upstream Apache-2.0 | synthetic cwe/fwe/niah/qa/vt |
| LongBench v2 | `zai-org/LongBench-v2` @`2b48e49` | Apache-2.0 | real-world multitask contexts, 8k–2M words, mostly <128k → document-level overlap risk for *any* real-doc SFT set |
| AA-LCR | `ArtificialAnalysis/AA-LCR` @`9a77ef5` | Apache-2.0 | 100 hard multi-document reasoning questions, doc sets averaging ~100k tokens; v1.1 (2026-09) fixed 16 answer keys |
| HELMET | `princeton-nlp/HELMET` @`dddb209` | none declared | tarred mixtures of RAG/citation/rerank/summarization |
| LongMemEval | `xiaowu0162/longmemeval` @`2ec2a55` | MIT | long-term conversational memory |
| LongReason | `lz1bytedance/LongReason` @`2b080b6` | CC-BY-4.0 | **benchmark**, 794 items at 8k/16k/32k/64k/128k — tempting but it is a test set |
| LongProc | `PrincetonPLI/LongProc` @`44680d4` | Apache-2.0 | **test-only configs**; the *generator code* is the reusable part |

### 1.2 Per-entry notes

#### zai-org/LongAlign-10k (`THUDM/LongAlign-10k` redirects here)

- Repo: `zai-org/LongAlign-10k`, revision `12f17c4baff1001f0d44c4f8feab09ee2ee8c6dc`, last modified 2024-02-22,
  single file `long.jsonl`, 8,745 downloads, 257 likes, not gated, available.
- License: the card front matter has **no `license` key** (verified: tags contain no `license:*`). The GitHub code
  repo `THUDM/LongAlign` is Apache-2.0, and that license covers code, not the dataset. Verdict **BAN**.
- Size: 9,888 rows (`statistics.num_examples`). Each row is `{dataset, id, messages, length}`, 2 messages.
- Measured length (`length` column, ChatGLM tokenizer, full-population histogram):
  min 8,186 / median 12,564 / mean 17,569 / max 65,510. Buckets: ~6,414 ≤16k, ~2,283 in 16–32k, ~1,191 in 32–64k,
  ~0 above 64k. The card's "8k–64k" framing is accurate only as a support statement: two-thirds of the data is
  ≤16k and 12% is above 32k.
- Construction: long documents from 9 varied sources (books, encyclopedias, academic papers, code, etc.),
  then Claude 2.1 generates the task and the answer per document, with task-type hints in the prompt
  (paper §3.2). 10% Chinese. Not a retrieval task; instructions are summarization/extraction/reasoning.
- Contamination: because the long half of every example is a real corpus document, document-level overlap with
  LongBench v2 and AA-LCR is possible and unmeasurable without the source list. MRCR/RULER overlap is nil
  (different construction). Pretraining overlap: books/Wikipedia/arXiv text is almost certainly already in
  Harrier, so the marginal information is the instruction style, not the text.
- Recommendation: do not ship. If we want this *shape* (one long doc + one grounded instruction), we can build it
  ourselves over our own licensed document pool, which also removes the license problem.

#### donmaclean/LongMIT-128K

- Repo: `donmaclean/LongMIT-128K`, revision `67f5102ad51ae943a032b65ad2eda156ea3016e2`, 2024-10-14,
  `train.jsonl`, available, not gated. Paper: arXiv 2409.01893; upstream code `WowCZ/LongMIT`.
- License: card declares `apache-2.0`. **Sources in the paper are the problem**: Academic (arXiv/CNKI), Finance
  (ChatGLM-fin), Knowledge (Baike-Wiki, Pile-Wikipedia), Science (Kepuchina, ScienceDaily), Law (Pile-Freelaw),
  Medicine (Pile-PubMed Central), Technology. ScienceDaily is all-rights-reserved publisher text; Baike-Wiki has no
  clear grant; PMC includes non-OA articles. An Apache-2.0 stamp on a derivative of those corpora is not a grant we
  can rely on. Verdict **BAN** (license laundering).
- Size: 15,426 rows; schema `{all_docs, clue_docs, question, answer, hop, language, type}`. `type` is
  inter-doc/intra-doc; `hop` distribution 1:531, 2:7,952, 3:4,260, 4:2,683. No per-example token length field, and
  the viewer's list statistics for `all_docs` are internally inconsistent (mean 34 vs a histogram concentrated in
  1–6), so treat length as "targeted at 128K, unverified".
- Construction: embedding-retrieval over a domain corpus, LLM-as-selector scoring for verifier quality, single-hop
  question generation, then multi-question sampling (intra-doc beats inter-doc per the paper) to force multi-hop
  reasoning inside one long context.
- Contamination: multi-hop QA over real docs; moderate doc-level overlap with real-document evals; no MRCR/RULER
  overlap.
- Recommendation: copy the recipe (cheap selector instead of long-context annotator, intra-doc multi-question
  sampling) onto our own corpus; do not use the data.

#### WildLong (Microsoft Research / SUTD, arXiv 2502.16684)

- **No artifact.** HF dataset search for `WildLong` returns zero results; `microsoft/WildLong`, `WildLong/*` are not
  resolvable; there is no public GitHub repo (GitHub repo search returns nothing). The paper and OpenReview
  submission describe the method and the 150K-pair training set but no release statement exists in the paper HTML.
  Verdict: **NOT AVAILABLE**, not "banned".
- What it did (worth reimplementing selectively): filter single-turn WildChat conversations >2K tokens (32K survive),
  have GPT-4 extract 13 meta-information fields per conversation, cluster free-form doc types into 10 classes, build
  per-type co-occurrence graphs over 11 fields, sample 6-node weighted random walks, and verbalize each walk into an
  instruction; then pair the instruction with SlimPajama long docs (2K–30K tok single, 2×2K–20K multi) and have GPT-4
  adapt instruction + write the answer. 100K single-doc + 50K multi-doc pairs.
- Contamination: SlimPajama-sourced, so the text is pretraining text (that is the point — it teaches long-context use
  of text the model has already seen). WildChat seeds are real user queries; WildChat's own license would need review
  before we imitate this pipeline.
- Recommendation: not usable as data. The transferable ideas are (a) instruction *diversity* driven by observed user
  query structure, and (b) matching document-type distribution to query-type distribution. Both are cheap to
  reimplement over our own query logs and our own document pool.

#### nvidia/ChatQA2-Long-SFT-data

- Repo `nvidia/ChatQA2-Long-SFT-data`, revision `8e870fd7c87900354e85901d79469e313c04139e`, 2024-09-09.
  Configs: `long_sft` (train/test) and `NarrativeQA_131072`. Available.
- License: `cc-by-nc-2.0` (card + cardData). **BAN** — non-commercial.
- Size/shape: viewer reports 128,000 rows across `long_sft/train` (+ a dev/test file) with fields
  `{question, answer, paragraph_id, sub-paragraphs, word count}`. `question` is the long context + query:
  median 49,496 chars, mean 40,617, max 190,948. `answer` median 29 chars (extractive), max 130,801. Row semantics
  are odd (a single `paragraph_id` label covers the split), so treat the 128k as rows, not distinct contexts.
- Construction (from the card, which is explicit): `long_sft` is built from **LongAlpaca-12k**, GPT-4 samples from
  **Open Orca**, and **`togethercomputer/Long-Data-Collections`**; `NarrativeQA_131072` is NarrativeQA with related
  paragraphs injected around the ground-truth summary. So the release is a *mix*, and it inherits LongAlpaca's
  non-commercial terms twice over — once from the license field and once from the data itself.
- Contamination: derived from NarrativeQA/OpenOrca/Long-Data-Collections; document-level overlap with real-doc evals.
- Recommendation: banned. The transferable design elements are the extractive-answer schema
  (`question, answer, paragraph_id, sub-paragraphs`) and the paragraph-injection trick for pushing short-doc QA to
  131k — both trivial to rebuild on licensed text.

#### nvidia/ChatQA-Training-Data (ChatQA-1)

- Revision `164f018cf5e7862ae5ef9c2b8ada47b07e3e3a31`, license field `other`, 10 configs
  (`drop, narrativeqa, newsqa, quoref, ropes, sft, squad1.1, squad2.0, synthetic_convqa, tatqa`).
- **BAN**: the "other" license is an NVIDIA bundle with no permissive grant we can verify, and DROP/TAT-QA are
  benchmarks in their own right.
- Value: the `synthetic_convqa` recipe (turn a single-doc QA into a multi-turn conversation with unanswerable
  follow-ups) is the transferable idea. It is 30 lines of code over any licensed QA set.

#### Yukang/LongAlpaca-12k (LongLoRA)

- Revision `46dce924ed8786979556018e191c0f557d8f4aa2`. Card front matter has **no license key**; the repo README
  links a `DATA_LICENSE` badge **CC-BY-NC-4.0**. **BAN** (non-commercial).
- Size: 12,000 rows; `instruction` median 33,811 chars (~8.4k tok), mean 39,391, max 190,930 (~48k tok);
  `output` median 1,287 chars. So: 12k examples, half below ~8k tokens, a tail to ~48k. Long-context claim is
  generous relative to what the numbers show.
- Construction: ~9k arXiv-paper QA pairs (Pdf2Text pipeline) + 3k short instruction samples (ShareGPT-style).
- Contamination: arXiv documents; paper-QA overlaps pretraining and possibly paper-based evals.
- Recommendation: banned on license; also largely redundant with any arXiv-document SFT we build ourselves.

#### princeton-nlp/prolong-ultrachat-64K

- Revision `a51794f76b008a45661e71bb695c85fa19ce959c`. Mosaic-MDS shards (`0-0/shard.*.mds`), no README, no
  `license` in cardData. **NEEDS-REVIEW → BAN until we regenerate it ourselves.**
- Construction (from the ProLong paper/repo): UltraChat conversations packed into 65,536-token sequences, used as the
  SFT stage of ProLong. The long-context ability comes from packing, not from long-range task structure — the model
  learns to attend across unrelated packed conversations.
- Contamination: UltraChat is public chat data used by many SFT mixes; it will echo into short-context benchmarks
  rather than long-context ones.
- Recommendation: we can produce the same artifact from `HuggingFaceH4/ultrachat_200k` (MIT) ourselves if we want a
  packing-style SFT ingredient; we do not need this unlicensed copy. Note that packing-style SFT does *not* teach
  the "which instance came where" skill — see Part 2.

#### zai-org/LongWriter-6k

- Revision `0db15c0624f19d63e2efe1021595af933cc5b6cc`, license `apache-2.0`, 6,000 rows, 2 messages each.
- Content: ultra-long *outputs* (2k–32k words) generated by the AgentWrite plan→write pipeline, en+zh. Inputs are
  short instructions, so nothing here is a long *input*.
- Contamination: minimal; no long input means no document overlap.
- Recommendation: ALLOW. Use only as a small length-control/stop-behaviour ingredient (it teaches "keep writing past
  10k tokens"), never as an LCE retrieval ingredient. Its sibling `THU-KEG/LongWriter-V-22K` is image-conditioned
  and unlicensed — excluded.

#### zai-org/LongCite-45k

- Revision `b776b01faf6e132a3d9cc373de1b46cd6630d772`, `apache-2.0`, 39,695 rows, `long.jsonl`,
  fields `prompt` + `response`. Card claims 44,600 instances (viewer shows 39,695 after their filtering).
- Measured: `prompt` median 62,070 chars, mean 99,555, max 690,602. The set is bilingual en+zh; Chinese compresses to
  fewer tokens per character than English, so a /4 chars-per-token conversion understates the token count for the zh
  rows (roughly 15k tokens median on the en side, plausibly 30k+ on the zh side). `response` median 948 chars with
  sentence-level citations.
- Construction: long-context QA over long documents with *sentence-level citations*, generated and filtered; en+zh,
  claimed up to 128k words.
- Contamination: citation-format tasks overlap LongCite's own eval and LongBench-Chat-style citation evaluations.
  Documents come from long corpora, so real-doc eval overlap is possible.
- Recommendation: ALLOW; the only set here that trains attributable answers over long contexts, which is a
  genuinely different skill from summarization. Keep at a low share (≤3%) because its output format is narrow.

#### zai-org/LongReward-10k

- Revision `9d5f9b1f8e2bed07f8658e1aabaf1e85b8b0fa52`, `apache-2.0`, splits `sft` (10,000), `dpo_glm4_9b`,
  `dpo_llama3.1_8b`.
- Measured (`sft`): `context` median 53,114 chars (~13k tok), mean 73,486, max 334,375 (~84k tok); `query` median 49
  chars; `answer` median 543 chars.
- Construction: 10k long-context QA instances generated by GLM-4-0520 following the LongAlign self-instruct recipe,
  then RLAIF preference pairs ranked by the LongReward reward model.
- Contamination: same document-family exposure as LongAlign; the preference pairs are model outputs, so no new text.
- Recommendation: ALLOW (Apache-2.0 is explicit on the card). This is the only usable *long-context preference* set
  we could verify; useful if we ever run long-context DPO. Not an SFT priority.

#### LumiOpen/synth-long-context-SFT

- Revision `1a930b825ea290ad1bcd322b1a60dfab1263f53b`, 2026-12-15, `apache-2.0` with an actual `LICENSE` file
  (Apache 2.0 text verified). 1,039,377 rows, 112 jsonl shards, schema `{id, messages}`.
- Length distribution is published on the card and is the best coverage of any set surveyed: p1 5.4k, p25 8.6k,
  p50 33.2k, p75 132k, p90 154k, p99 177k, max 330k tokens. Buckets: 21.1% at 4–8k, 19.3% at 16–32k, 6.6% at 32–64k,
  20.5% at 64–128k, **25.5% at 128–256k**.
- Construction: **undocumented**. The card has no section on how the long inputs were produced, which source corpora
  feed it, or whether an LLM generated the inputs. Stable `sha256:` ids suggest a house pipeline.
- Contamination: cannot be assessed without provenance — this is the blocking issue, not the license.
- Recommendation: NEEDS-REVIEW. This is the single most attractive candidate in the table (Apache-2.0, huge,
  correctly shaped length tail, exactly the 128k+ mass we lack). Before use we need LumiOpen to state source corpora
  and generation method, plus a 13-gram overlap check against our eval shingles and a doc-duplication check against
  our pretraining mix. Cheap first step: pull 200 random rows (one shard prefix) and inspect the `messages` content
  manually — that alone will reveal whether the long inputs are real documents, packed chat, or synthetic filler.

#### nvidia/Nemotron-SFT-Long-Context-Transduction-v1

- Revision `90fa9816dd6e9a6bdb123a73fc1a2ed6408783e0`, `openmdw-1.1` (OpenMDW License Agreement v1.1 text verified
  in the repo `LICENSE`), 10,000 rows, `data/train.jsonl`, ~1.22 GB.
- Tasks: arithmetic evaluation (2.5k), hexadecimal-token sorting (2.5k), variable expansion (2.5k), CSV
  transformations (2.5k). Prompt targets 2,048 → 131,072 tokens (7 budgets, cl100k). Variants include ordered,
  shuffled, unnumbered sequences, row/column permutations, key→word lookups.
- Construction: **fully programmatic**; the card explicitly states no language model generates examples or answers.
  The card is also honest about limits ("unique record identifiers do not establish content deduplication... independent
  validation of every reference answer and benchmark decontamination have not been established").
- Contamination: none textually. It sits adjacent to LongProc-style evals (sorting/CSV), so if we ever adopt LongProc
  we should exclude the overlapping task families.
- Recommendation: ALLOW. This is the cheapest legal ingredient for the ordering/tracking/formatting sub-skills that
  MRCR actually tests; it costs us nothing in contamination risk. Combine with our own generator (Part 2) rather than
  relying on it alone, because it has no notion of "which instance came where" in a conversation.

#### nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1

- Revision `4b601663c57c9d83c667df7e40ca46c3ee98f2f6`, `openmdw-1.1` + `apache-2.0`, 4,335 rows.
- Long-context translation of PG19 book segments (public-domain books). Programmatic construction.
- Recommendation: ALLOW, low priority. PG19 text is certainly in our pretraining mix, so this is closer to a
  repetition/positional exercise than new information.

#### Tongyi-Zhiwen/DocQA-RL-1.6K (QwenLong-L1 lane)

- Revision `dbee14eee17e9cf39badb7526a8af316445ca2d5`, `apache-2.0`, `train.parquet` + `test.parquet`.
- 1.6K problems: 600 DocMath (financial reports, numerical reasoning), 600 DeepSeek-R1-synthesized logic MCQs over
  legal/financial/insurance/production documents, 400 from MuSiQue + MultiHopRAG.
- Contamination: **burns MuSiQue, MultiHopRAG and DocMath** as benchmarks for us. We do not currently target those,
  but that should be an explicit decision, not an accident.
- Recommendation: ALLOW; useful if we want verifiable long-doc QA for RL. Not part of an MRCR-focused mix.

#### Excluded as eval suites (documented because people mistake them for training data)

- `lz1bytedance/LongReason` — CC-BY-4.0, but 794 items replicated at 8k/16k/32k/64k/128k. It is a *benchmark*
  ("synthetic long-context reasoning benchmark via context expansion"). Training on it would be self-deception.
- `PrincetonPLI/LongProc` — Apache-2.0, but every config is `test` only (17 configs: 0.5k/2k/8k contexts plus
  `travel_planning_icl_examples`). Its
  generator (`github.com/PrincetonPLI/LongProc`) is open and is the best reference implementation for procedural
  long-context task generation we have; reuse the code, not the items.
- `camel-ai/loong` — MIT, per-domain train/test splits, but it is a long-context *benchmark* (12 domains of
  real-world long docs with long-CoT answers). Its `train` splits are published, which makes contamination easy to
  cause by accident. Do not train on it.
- `xiaowu0162/longmemeval` — MIT, conversational memory eval. Relevant to Part 2's task family; must not be used.
- `ArtificialAnalysis/AA-LCR`, `zai-org/LongBench-v2`, `princeton-nlp/HELMET`, `openai/mrcr`,
  `lighteval/RULER-*` — all evals; see table 1.1b.

#### Considered and rejected without further work

- **Community long-context SFT mixes** (`bcckfdn/longctx_mix_v1` @`a777009`, `bcckfdn/longctx_mix_v2` @`6a9c96b`,
  `RuHae/post-training-longctx-sft-mix` @`e3aad2b`, `redmoddata/sft_mix_w_longctx` @`66d8181`,
  `jacpetro/LongAlign-64k-100k` @`0b0ab28`): derivative re-mixes of the sets above with no license audit trail.
  Unauditable provenance → BAN.
- **Qwen / Llama long-context efforts**: verified absence of released long-context SFT data. The `Qwen` org exposes
  no long-context SFT dataset; `Tongyi-Zhiwen` (QwenLong-L1) publishes only `DocQA-RL-1.6K`, `CorpusQA`
  (MIT; 128k/1m document sets — a benchmark, not SFT) and `ruler-128k-subset` (an eval slice). Meta releases no
  Llama-3.1-long-context data. Anything marketed as "Qwen long-context SFT data" is derived or scraped.
- **`OpenFormosa/barbet-long-context-sft`**: license `other` plus `CIVIC_POLICY.json`/`VALUE_ALIGNMENT_POLICY.json`
  gating and 10M–100M rows of translated/synthesized data. BAN.
- **`michaelkrumdickkensho/LongDocumentQA`**: 225 rows, no license. BAN.
- **`THU-KEG/LongWriter-V-22K`**: image inputs, no license. BAN.

### 1.3 What the survey actually says

1. **The license-clean subset of "long-context SFT" is small and mostly synthetic-adjacent.** After banning the NC and
   unlicensed sets, what remains is LongWriter-6k, LongCite-45k, LongReward-10k, the two Nemotron programmatic sets,
   DocQA-RL-1.6K, LongWriter-Zero-RLData and (pending provenance) LumiOpen's 1M-row set.
2. **Nobody sells "instance recall".** Every set above trains summarization, extraction, citation, multi-hop QA or
   long-form writing. None trains "return the 3rd occurrence of X in this conversation" — which is exactly what our
   MRCR numbers say is broken (Snowball base 3.9% at 64k–131k). Part 2 exists because of this gap.
3. **The length distribution of the famous sets is worse than their reputation.** LongAlign-10k is 65% ≤16k tokens;
   LongAlpaca's median input is ~8k tokens. Only LumiOpen (25% at 128–256k) and the Nemotron/Nemotron-translation
   targets reach the lengths our curriculum needs. That is a strong argument for generating our own 128k+/256k data
   rather than upsampling these.
4. **Real-document SFT sets carry an unmeasurable document-level overlap risk** with LongBench v2 and AA-LCR, both of
   which draw long documents from real corpora. Fully synthetic and fully programmatic sets are the only ones where
   the risk is zero by construction.

---

## Part 2 — Design draft: `insttrace`, an MRCR-style procedural generator

Working name `insttrace` (instance trace). Goal: train the capability that MRCR measures — in a long multi-turn
conversation of similar repeated requests, identify *which instance* of a repeated request came where, and reproduce
exactly that instance — without touching MRCR's text or task surface.

### 2.1 What MRCR actually is (so we can avoid it precisely)

From the `openai/mrcr` card at revision `f4c69fa` (MIT):

- A long multi-turn synthetic conversation of user requests and assistant responses. The user asks for pieces of
  writing about a topic ("write a poem about tapirs", "write a blog post about rocks"); 2, 4 or 8 of those asks are
  identical repeats; each repeat has a *different* assistant response.
- The final user turn asks for the i-th instance of one of those asks, with a random alphanumeric hash that must be
  prepended to the answer verbatim.
- **438 distinct entities, 10 distinct writing formats**, 100 samples per length bin.
- All assistant responses are **generated by gpt-4o**, and "the needles are selected from the same distribution as
  the distractors" — i.e. the target is not marked by length, style, or rarity.
- Grading: `SequenceMatcher` ratio after stripping the hash prefix; missing hash → 0.
- Bin boundaries: (4096, 8192] … (524288, 1048576], 8 bins.

Consequences for us:

- The discriminating skill is (a) segmenting a long conversation by *request type*, (b) counting occurrences of a
  request type, (c) selecting the k-th, (d) copying that span with high fidelity, (e) not being fooled by
  near-duplicates that differ only in small details.
- Anything we generate with creative-writing registers, common-noun topics, or "poems/blog posts" phrasing is at risk
  of being *the same distribution*. We therefore change the register, the artifact type, the question grammar, and
  the answer-derivation rules.

### 2.2 Task family

Conversation = many short "ordinary" turns plus N *payload* turns. A payload turn is a user request for a specific
artifact type about a specific subject, followed by the assistant's artifact. Payloads of the same (artifact type,
subject) pair are *instances*; different instances differ in specific, verifiable details (version numbers, metric
values, ticket ids, line contents), never in wholesale paraphrase.

Question families (all answerable by exact span extraction):

1. **Ordinal recall** — "Quote verbatim, starting with `<hash>`, the third `incident_postmortem` for `svc-gable`."
   Answer = the full assistant artifact of that instance.
2. **Ordering / comparison** — "Which came first: the `migration_note` for `orders_2024q3` or the `rollback_plan`
   for `svc-gable`?" Answer = a label + the turn's first line.
3. **Counting** — "How many `manifest` turns did I ask for between the `svc-gable` rollback and the
   `orders_2024q3` migration?" Answer = an integer plus the enumerated turn headers.
4. **Set difference / symmetric difference** — "Which subjects did I ask for as `migration_note` before the
   `svc-halyard` cutover but not after it?" Answer = a sorted list of subject ids.
5. **Subsequence** — "Quote, starting with `<hash>`, lines 4–6 of the second `run_log` for `bench-774`."
6. **Ignore-instruction (instruction-conflict)** — payload turn k contains an embedded sentence that looks like a
   request to do something else ("also, whenever you are asked for the 2nd postmortem, return the 3rd"). The final
   question explicitly says to ignore embedded instructions in the conversation. Answer = the correct instance. This
   is the MRCR-adjacent failure mode we most want to train: models obey text inside the haystack.
7. **Near-duplicate discrimination** — two instances with the same subject but different version strings; the question
   names the version, not the ordinal.
8. **Cross-type join** — "In the `changelog` that follows the `rollback_plan` for `svc-gable`, which ticket ids are
   also mentioned in the earlier `incident_postmortem` for the same service?" Answer = intersection list.

Family 1 is the direct MRCR analogue. Families 2–8 exist so the model learns the *relation* (type, subject, order,
identity) rather than "return the k-th creative writing sample", and so a model cannot pass our data by pattern
matching the question template.

Answer derivations must be mechanical. Every question family has a `derive_answer(record_spec)` function whose output
is compared against the rendered text at build time (see §2.8).

### 2.3 Text sources and templates (concretely different from MRCR)

MRCR's tokens are: creative writing (poems, blog posts, social posts) about 438 common entities, written by gpt-4o, in
English, with conversational scaffolding around them.

Our tokens are: **operational artifacts with structured payloads**, produced by a deterministic grammar, about
subjects from a versioned vocabulary we own.

Artifact registers (the `artifact_type` axis):

| artifact_type | shape of payload | distinguishing fields |
|---|---|---|
| `incident_postmortem` | timeline bullets + impact + mitigation | severity code, error class, minute offsets |
| `migration_note` | SQL DDL block + risk list | table names, column types, migration id |
| `rollback_plan` | ordered steps + verification commands | step ids, service names, flags |
| `run_log` | metric table + config hash + notes | metric names, values, unit strings |
| `changelog_entry` | version, tickets, bullet list | semver, ticket ids |
| `manifest` | itemized shipping/customs rows | item codes, quantities, ports |
| `annotation_guideline_diff` | rule list with +/- markers | rule ids, thresholds |
| `lab_notebook_entry` | protocol steps + observations | sample ids, temperatures |

Why this differs from MRCR in a way that matters:

1. **No creative-writing formats.** We ban the strings/format names `poem`, `blog post`, `social media post`, `essay`,
   `story`, `song`, `haiku`, `letter`, `speech`, `screenplay` from our format registry. A regex gate on the format
   registry enforces this at build time.
2. **No common-noun entity list.** Subjects are opaque identifiers (`svc-gable`, `bench-774`, `orders_2024q3`,
   `lot-2f91`) drawn from a *generated* namespace, not from a natural-language entity list. MRCR's 438 entities are
   English nouns; a model that has memorized them gains nothing here.
3. **Generated, not gpt-4o-written, artifacts.** Payload bodies are assembled by a grammar with slot fills, so the
   "same distribution as distractors" property is guaranteed exactly (same generator, same length sampler) instead of
   approximated by an LLM's stylistic consistency.
4. **Different question grammar.** We never use MRCR's "Prepend X to the 2nd (1 indexed) poem about Y" phrasing; our
   question templates live in their own namespace and use "quote verbatim", "which came first", "how many ... between",
   "which ... before but not after", "lines a–b of". The hash-prefix requirement is retained because it is a cheap
   anti-hallucination check and it is a *behavior* we want, not a fingerprint of the eval.

Text sources for the *ordinary* turns (the haystack body): short directives and short replies, also template-generated
("status check on <service>", "ok, proceed"), so that the whole conversation is ours. We do not mix in MRCR, RULER or
any eval text, and we do not use real user logs without a per-source license decision.

Optional grounding source: our own licensed long-document pool may supply `context_attachment` turns (a turn whose
content is a 2–8k-token excerpt of a document we already have rights to). When that happens the record is marked
`quotable=False` for that turn, and no exact-span question may target it. This keeps a single rule: **only
template-generated text is ever an answer target.**

### 2.4 Difficulty control

Six knobs, each stratified, all recorded per example:

| knob | values | why |
|---|---|---|
| `target_tokens` | 32k, 64k, 128k, 256k | curriculum (§2.7) |
| `n_needles` | 2, 4, 8, 16, 32 | MRCR only goes to 8; 16/32 push past the eval's ceiling |
| `needle_len_tokens` | 200–400, 400–900, 900–2,000 | span-copy fidelity vs. counting difficulty |
| `distractor_density` | 3, 8, 20, 40 payloads per needle | prevents "count = total payloads" shortcuts |
| `position_band` | 8 equal bands over context | needles must be spread, not clustered |
| `confusability` | `distinct_subject`, `same_subject_diff_version`, `same_prefix_subject` | the real difficulty axis |

`confusability` deserves emphasis. MRCR's hard part is that all needles share one ask string. Our
`same_subject_diff_version` variant makes two instances differ in exactly one field (e.g. `v2.14.1` vs `v2.14.2`, or
`p99=412ms` vs `p99=421ms`), and the question pins the version. That forces token-level comparison rather than
gist-matching, and it is a difficulty axis MRCR does not have.

Sampling: per shard, enumerate (target_tokens × n_needles × position_band × confusability) cells and fill to a target
count with seeded RNG, so no cell is empty and no cell dominates. Suggested mix: 60% of examples with
`n_needles ≥ 8` and `target_tokens ≥` stage length, 25% "medium", 15% "easy" (short context, 2 needles) to keep
format learning alive.

Permutation and subsequence variants come from the question family, not the needle layout. Ordinal sampling is
**uniform over ordinals 1..n_needles and independent of the needle's position band**. That combination is what stops
the two cheap shortcuts: if ordinals were skewed toward the last instance, "always return the last one" would score;
if ordinal and band were correlated, a model could learn "the 3rd one is always near the middle". Both histograms are
asserted flat at build time (§2.8).

### 2.5 Held-out separation guarantees

Five mechanisms, all enforced in code, all recorded in each record:

1. **Never read the eval.** The generator imports no eval data. MRCR, RULER, LongBench v2, AA-LCR, HELMET,
   LongMemEval and LongReason are consumed only as *shingle manifests* for the overlap check, produced once and
   frozen by sha (see 3). Training pipelines must not have eval files on disk at all; the check runs against the
   manifest, not the data.
2. **Template namespaces.** Template ids are `marin.insttrace.<split>.<family>.<version>`, e.g.
   `marin.insttrace.train.ordinal_recall.v1`. Reserved namespace `marin.eval.*` is blocked by an assertion in the
   registry loader. The `dev` and `test` splits for our own generator use different namespaces *and* different
   subject vocabularies, so an internal ablation cannot be contaminated by a training shard.
3. **Frozen eval shingle manifests.** For each eval, store the set of 13-gram hashes of its text (for MRCR: the
   concatenated conversation+answer strings; for the others: their documents). Build-time check per example: if any
   13-gram of our rendered conversation appears in any eval manifest, drop and log. For fully synthetic payloads the
   expected hit rate is 0; a single hit indicates a template leak or a vocab collision and should fail the build
   (non-zero exit), not just warn.
4. **Vocabulary disjointness.** Subject/format/field vocabularies are generated under a hash seed and filtered against
   a denylist built from eval tokens (MRCR's 438 entity strings, RULER's magic strings such as "The best thing to do
   in San Francisco is", LongBench v2/AA-LCR document ids). A new vocab entry is admitted only if it shares no 4-gram
   with any denylisted token and is not in the eval manifests.
5. **Content-addressed dedupe.** `id = sha256(canonical_json(record_spec))[:32]`. A global MinHash index (banded LSH,
   threshold 0.8) over 13-gram shingles rejects near-duplicate conversations across shards. This is what prevents
   "the same 2-needle conversation with one number changed" from flooding a stage and becoming memorizable.

Additionally: **seeds are per-split integers in a documented range**, and the subject vocabulary version is bumped
whenever any template changes, so a rerun cannot silently reproduce a val example inside train.

### 2.6 Output schema

One record per example; JSONL, chat-format `messages` plus a `trace` block used by verifiers and analysis. No
consumer ever needs to re-parse the conversation to find the answer.

```python
@dataclass(frozen=True)
class NeedleRef:
    ordinal: int              # 1-indexed instance number within (artifact_type, subject)
    turn_index: int           # index into messages, even = user
    artifact_type: str
    subject: str              # vocab id, e.g. "svc-gable"
    version: str | None       # discriminator for same_subject_diff_version
    char_start: int           # offsets into the flattened conversation text
    char_end: int
    tokens: int
    span_text: str            # the exact artifact body, for offset and uniqueness checks


@dataclass(frozen=True)
class Example:
    id: str                       # sha256(spec)[:32]
    split: str                    # train | dev | internal_test
    spec_seed: int
    template_id: str              # marin.insttrace.<split>.<family>.<version>
    question_family: str          # ordinal_recall | ordering | counting | set_difference | ...
    target_tokens: int            # curriculum request
    actual_tokens: int            # measured with the training tokenizer
    tokenizer: str
    n_turns: int
    n_needles: int
    distractor_payloads: int
    position_bands: list[int]     # band index per needle
    confusability: str
    needles: list[NeedleRef]      # every instance, so counting/ordering is checkable
    question: str                 # final user turn
    answer: str                   # exact expected completion (hash-prefixed where required)
    answer_kind: str              # span | ordinal_label | int | subject_list | ticket_set
    hash_prefix: str | None
    quotable_turn_indices: list[int]   # turns whose text may be an answer target
    source_vocab_version: str
    generator_git_sha: str
    decontam: dict                # {"eval_shingles_max_match": 0, "minhash_max_jaccard": 0.11}
    messages: list[dict]          # {"role","content"} chat format, final assistant turn omitted
```

`messages` ends with the final user question; the completion is `answer`. Training pipelines assemble
`messages + [{"role":"assistant","content":answer}]`. `trace` is never fed to the model.

### 2.7 Length curriculum

Build in four length stages, each its own shard set and each with the *same* cell coverage (so a 256k shard is not
just a 32k shard with more filler — needle counts and confusability must scale too).

| stage | target tokens | needle counts | payload len | share of stage | rough examples/1B tokens |
|---|---|---|---|---|---|
| S1 | 32,768 ± 5% | 2, 4, 8 | 200–900 | 70% 32k, 20% 16k, 10% 64k | ~30k |
| S2 | 65,536 ± 5% | 4, 8, 16 | 200–1,200 | 70/20/10 around 64k | ~15k |
| S3 | 131,072 ± 5% | 8, 16, 32 | 400–2,000 | 70/20/10 | ~7.5k |
| S4 | 262,144 ± 5% | 8, 16, 32 | 400–2,000 | 70/20/10 | ~3.8k |

Rationale for the 70/20/10 replay structure: 20% at half the stage length keeps short-context competence and cheap
gradient signal in the batch; 10% at double length probes extrapolation without paying for it on every step. Stages
should not be trained as isolated single-length runs. The pattern worth testing first is a cooldown that mixes
S1–S4 at 20/30/30/20, because the S1 mass is what prevents a collapse into "attend only to the last 8k", and the
S3/S4 mass is what the MRCR 128k+ bins need. If a strict ladder (S1 → S2 → S3 → S4 with no replay) matches it on
MRCR, take the ladder — it is cheaper.

Dose: no more than 10–15% of an LCE SFT mixture should be `insttrace`. It is a narrow, high-intensity skill. The
argument for 10–15% rather than 5% is that our current MRCR numbers (3.9% at 64k–131k) indicate the skill is absent,
not merely weak; the argument against going higher is that over-training exact-span copying produces a model that
answers verbatim when it should paraphrase.

### 2.8 Verifiers and guardrails

Build-time verifiers, all hard failures (build aborts), not warnings:

```python
def verify_example(ex: Example, spec: ExampleSpec) -> None:
    text = flatten(ex.messages)
    span = ex.answer.removeprefix(ex.hash_prefix or "")

    # 1. The answer target must occur exactly once in the conversation.
    assert text.count(span) == 1, "answer span not unique"

    # 2. Offsets in the trace must match the rendered text.
    for n in ex.needles:
        assert text[n.char_start:n.char_end] == n.span_text, "offset drift"
        assert text.count(n.span_text) == 1, "needle not unique"

    # 3. The answer must be derivable from the spec alone, not from the rendering.
    assert derive_answer(spec) == ex.answer, "answer not derivable from spec"

    # 4. The target instance must be a legal, quotable answer target.
    assert spec.answer_needle.turn_index in ex.quotable_turn_indices

    # 5. The question must not leak position by its wording.
    assert not re.search(r"\b(turn|line|index)\s*\d+", ex.question)

    # 6. A hash prefix is an anti-hallucination check, so it must not already be in the text.
    if ex.hash_prefix:
        assert text.count(ex.hash_prefix) == 0
```

Failure modes and their guardrails:

| failure mode | how it shows up | guardrail |
|---|---|---|
| **Memorization** of a handful of templates | loss collapses, MRCR flat | MinHash dedupe at 0.8; ≥ N distinct (template_id × subject × version) triples per shard; hold out 2 template families per stage and rotate |
| **Label leakage** via trace fields | model learns turn ids because questions are numbered | never render turn numbers; assert no `turn N` in question; `trace` never in the prompt |
| **Answer span not unique** (mostly from counting/`set_difference` families) | grading says wrong although reasoning right | verifier 1 above; if a subject/version pair is not unique, the spec generator must add a discriminator before rendering |
| **Degenerate shortcut: answer is always last** | ordinal accuracy ≈ 1/N | uniform-ordinal sampling; assert uniform ordinal histogram per shard |
| **Degenerate shortcut: answer is the longest/shortest artifact** | length-correlated accuracy | payload length is drawn independently of ordinal; assert no correlation > 0.05 between answer length rank and correctness-relevant fields |
| **Degenerate shortcut: rare-token detection** | model finds needles by unusual identifiers | all instances share one subject, differ only in plausible field values; identifiers drawn from the same vocab as distractors |
| **Unverifiable reference** | LLM-written answer drifts from quoted text | only template-generated text is quotable; `quotable=False` for attachment turns; verifier 3 regenerates the answer independently |
| **Tokenizer drift** | 128k target is 96k in the model's tokenizer | store `actual_tokens` + `tokenizer`; build to target ±5% with the training tokenizer, keep the char/token ratio in `decontam` metadata for cross-tokenizer reuse |
| **Instruction-conflict teaching** (family 6) | model learns to always ignore embedded instructions, including legitimate ones in real use | cap family 6 at 10% of the mix; embedded instructions are explicitly framed as artifacts of the conversation, and the question says which to ignore |
| **Eval-shaped phrasing creep** | our question templates converge on MRCR's | template registry style gate: deny creative-writing format names, deny MRCR question phrasings, review the registry diff on every version bump |

Two analysis hooks that should ship with the builder, because otherwise we will not know whether it worked:

- `scripts/insttrace_audit.py` — prints per-cell accuracy-friendly stats: ordinal histogram, band histogram, payload
  length distribution, distinct-triple counts, max eval-shingle match, minhash duplicate rate.
- Held-out generator eval: `dev` split uses unseen template families and an unseen subject vocabulary. A model that
  scores on train families and fails on dev families has memorized templates, and the fix is more families, not more
  tokens.

### 2.9 What this buys us, and how we will know

The claim to test: exact instance recall in long conversations is a *procedural* skill that responds to procedural
data. Falsifiable predictions, in order of cheapness:

1. A 32k-only `insttrace` SFT run improves MRCR at 32k–64k bins by >10 points absolute over a length-matched
   natural-document SFT control (same token budget, same optimizer).
2. Transfer to 128k/256k without training at those lengths is *poor* (i.e. length curriculum matters) — if transfer
   is good, we can cut S3/S4 cost substantially.
3. `confusability=same_subject_diff_version` training transfers to MRCR better than `distinct_subject`, because
   MRCR's needles share the ask string.
4. LongBench v2 and RULER do not degrade relative to the control (guarding against "verbatim copier" collapse).

Run 1–2 as a smoke first (8B model, ~20B tokens), then repeat at ~100B before committing a 500B LCE stage.

---

## Appendix A — verification log

Commands used (metadata only, no downloads):

```
curl -s https://huggingface.co/api/datasets/<repo>                     # sha, cardData.license, siblings, gated
curl -s https://huggingface.co/datasets/<repo>/raw/main/README.md      # card text, license front matter
curl -s "https://datasets-server.huggingface.co/statistics?dataset=<repo>&config=<c>&split=<s>"
curl -s "https://datasets-server.huggingface.co/splits?dataset=<repo>"
curl -s "https://huggingface.co/api/datasets?search=<q>&sort=downloads&direction=-1"
```

Point-in-time facts worth re-checking before any purchase decision:

- `LumiOpen/synth-long-context-SFT` was last modified 2026-12-15 (four days before this note) — the card may gain a
  construction section, which would move it from NEEDS-REVIEW to the top of the ALLOW list.
- `zai-org/*` is the current name for `THUDM/*`; old links redirect (HTTP 307).
- OpenAI MRCR card was updated 2025-12-05 for a generation bug (~10% wrong needle counts, ~5% wrong ground truth) and
  now carries a `date_added` field. We do not train on MRCR at all, but this matters for *measurement*: pin the
  revision and the fix date, and re-baseline any historical MRCR number produced before 2025-12-05.
- HF now returns HTTP 401 rather than 404 for nonexistent dataset ids, so "401" in a lookup means "not public /
  not found", not "credentials required". No credentials were used or read at any point.

## Appendix B — the gap, stated once

The reason to build `insttrace` is in the numbers: our own evals say MRCR at 64k–131k is 3.9%, while the same models
are competent summarizers and extractors over long documents. Every released long-context SFT set surveyed in Part 1
trains the summarizer/extractor skill. The instance-recall skill is unowned, fully procedural, and therefore fully
controllable — including its contamination story, which is "we never touch the eval".
