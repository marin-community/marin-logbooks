# Benchmark generator survey

Surveyed 2026-12-19 for the C component of the LCE mix; commits are as read live.

Commits are as resolved from `api.github.com/repos/<owner>/<repo>/commits/<default_branch>`; licences from the repo `LICENSE` at the same sha, and from the Hugging Face dataset card where data ships separately. Rule applied literally: **absent or ambiguous licence on the data means the data is banned**; only code with a clear permissive grant is reusable.

| Candidate | Commit read | Code licence | Data licence | Verdict |
|---|---|---|---|---|
| NVIDIA/RULER | `db43f92ff634bbce1c33d1fb15858aec4bba509a` | Apache-2.0 | no data shipped; third-party haystacks | REFERENCE-ONLY |
| booydar/babilong | `7a6efee29f5cac03c3c410e6799c80fd2ffe3610` | Apache-2.0 | no license on data | ADAPT-DESIGN |
| open-compass/opencompass (NeedleBench) | `d29f7fbbb1494466cb057b58c730d6acbc3ac5a1` | Apache-2.0 | MIT card, but haystack is third-party essays | ADAPT-DESIGN |
| princeton-pli/LongProc | `673ec4c230876e941d674116d66d28783c186b15` | Apache-2.0 | Apache-2.0 (in-repo JSON) | REFERENCE-ONLY |
| princeton-nlp/HELMET | `aeadacc6593e9a222a84b0660b186a4e23d2efda` | MIT | no license on data | REFERENCE-ONLY |

## 1. NVIDIA RULER

https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a

**Artifact.** `db43f92ff634bbce1c33d1fb15858aec4bba509a` (branch `main`, 2026-11-03). No dataset ships in the repo; haystacks come from `scripts/data/synthetic/json/download_qa_dataset.sh` (SQuAD `dev-v2.0.json`, HotpotQA `hotpot_dev_distractor_v1.json`) and `download_paulgraham_essay.py` (URLs in `PaulGrahamEssays_URLs.txt`).

**License.** Apache-2.0, `LICENSE` at repo root (11,356 bytes) plus Apache headers on every generator. The haystacks are not covered: SQuAD and HotpotQA are CC BY-SA and the Paul Graham essays carry no license at all. The *code* is reusable, the *text* is not.

**Task families it generates.** All under `scripts/data/synthetic/`, dispatched by `scripts/data/prepare.py` (`--task <name>` → subprocess into the family script, config in `scripts/synthetic.yaml`):

- `niah.py` — `generate_input_output`, `generate_samples`; variants `niah_single_1/2/3`, `niah_multikey_1/2/3`, `niah_multivalue`, `niah_multiquery`.
- `variable_tracking.py` — `generate_chains`, `shuffle_sublists_heap`, `generate_input_output`, `sys_vartrack_w_noise_random`; task `vt`.
- `common_words_extraction.py` — `get_example`, `sys_word_pair_random`; task `cwe`.
- `freq_words_extraction.py` — `generate_input_output`, `sys_kwext`; task `fwe` (Zipf sampler, `gen_text` at :85-91).
- `qa.py` — `read_squad`, `read_hotpotqa`, `generate_samples`; tasks `qa_1`, `qa_2`.

**How it scales to 128k-1M.** Context length is a CLI parameter (`--max_seq_length`), and haystack size is found by binary search over "number of haystack items" with 3x upper-bound slack (`niah.py:231-248`). Three haystack modes: `essay` (Paul Graham essays split on whitespace), `noise` (one fixed sentence repeated), `needle` (the needle line repeated). The essay path is contiguity-scalable only by *repetition*: `niah.py:148-155` slices `haystack[:num_haystack]` and, when short, repeats via `repeats = (num_haystack + len(haystack) - 1) // len(haystack)`; `qa.py` repeats the doc pool likewise. A 1M haystack is therefore achievable but duplicated — bad as training data, fine as an eval stress test. Hardcoded: `DEPTHS` is a fixed 40-point linspace (`niah.py:105`, `variable_tracking.py:91`), per-mode `incremental` steps of 500/25 (`niah.py:213-219`), and 30/120-token answers in `constants.py`. RULER's published sweep stops at 128K.

**Eval overlap.** RULER *is* one of our evals, so template overlap is exact and disqualifying: `niah`, `vt`, `cwe`, `fwe`, `qa` prompts are the eval prompts. HELMET re-types them verbatim (`data.py:480-499`, citing RULER's `constants.py`), so training on them moves HELMET's `ruler_*` scores too. Against `openai/mrcr` the templates differ but the design is identical (repeated haystack + positional insertion + count/recall answer); `niah_multiquery` is closest. `opencompass/NeedleBench` shares the Paul Graham essay corpus with RULER's essay mode (same corpus, different templates). `zai-org/LongBench-v2` and `ArtificialAnalysis/AA-LCR` are real-document benchmarks — no overlap.

**Reusable pieces.** `variable_tracking.py`: `generate_chains` (:93) plus `shuffle_sublists_heap` (:116) — chains interleaved so each assignment precedes its use yet stays scattered, then inserted at 40 depth buckets (:140). Also the Zipf word-frequency sampler in `freq_words_extraction.py` and the token-budget binary search (`niah.py:225-248`).

**Verdict.** REFERENCE-ONLY — the data is a direct copy of an eval we run; reimplement the chain interleaver and the binary-search length harness rather than vendoring the corpus.

## 2. BABILong

https://github.com/booydar/babilong/tree/7a6efee29f5cac03c3c410e6799c80fd2ffe3610

**Artifact.** `7a6efee29f5cac03c3c410e6799c80fd2ffe3610` (branch `main`, 2026-06-01). Ships `data/tasks_1-20_v1-2.zip` (bAbI en-10k). Prebuilt samples live outside the repo: `RMT-team/babilong-1k-samples` is the harness default (`scripts/run_model_on_babilong.py:196`), with `babilong` / `babilong-32k-samples` / … families on HF.

**License.** Apache-2.0 code (`LICENSE`, 11,357 bytes, full header set). Data: `api.huggingface.co/datasets/RMT-team/babilong` returns no `license` in `cardData` and no `license:` tags — **no license on data**. The bAbI zip does sit inside an Apache-2.0 repo, but per the in-doubt rule the sample datasets are unusable.

**Task families it generates.** `data/create_tasks.py` wraps the 20 bAbI task files (`qa1_single-supporting-fact` … `qa20_agents-motivations`). Generation machinery is `babilong/babilong_utils.py`: `TaskDataset`, `SentenceSampler`, `NoiseInjectionDataset`; prompts in `babilong/prompts.py`, scoring in `babilong/metrics.py`, harness CLI in `scripts/run_model_on_babilong.py` (`--tasks qa1 … --lengths 0k … 1M --use_instruction --use_examples --use_post_prompt --use_chat_template`).

**How it scales to 128k-1M.** Best of the five. `message_lengths` is an explicit ladder up to `1_000_000` (`create_tasks.py:27`), adjusted by −300 tokens for the prompt (`:32`), and `sample_size` is token-exact. The haystack is **PG19 test split** (`:48`), streamed sentence-by-sentence from a shuffled start offset with `text[:sample_size * 10]` truncation for speed. With ~28k books, 1M tokens is contiguity-scalable, but sampling is random-book, random-offset, so the haystack is explicitly non-contiguous. Caps: fact count is `message_length // 8` (`:51`), samples per length is `number_of_samples = 100` (`:17`), and the sampler's `min_sentence_len=10` drops short sentences.

**Eval overlap.** BABILong is not in our eval set, so its task templates are free. Risk sits on the two things it borrows: bAbI facts (temporal/relational reasoning; no overlap with RULER, mrcr, LongProc or HELMET) and PG19 as haystack (a corpus also used by other long-context mixes — corpus overlap, not template overlap). `LongReason`-style context expansion is the same design idea with different question sources. Nothing touches `openai/mrcr`, `LongBench-v2` or `AA-LCR`.

**Reusable pieces.** `babilong_utils.py` is the most valuable file in this survey: `SentenceSampler.get_sample` concatenates sentences to an *exact* token budget with a boundary-respecting cut, and `NoiseInjectionDataset.__getitem__` inserts a short task into that haystack at a sampled position, optionally restricted to a band (`task_start_pct`/`task_end_pct`, raising `IndexError` when the band cannot fit the facts). That is the primitive for turning any short task into a 1M-token sample.

**Verdict.** ADAPT-DESIGN — vendor the noise-injection/sentence-sampler logic (Apache-2.0), discard bAbI, and keep PG19 (Apache-2.0 per `api.huggingface.co/datasets/pg19`) as one haystack option.

## 3. NeedleBench / OpenCompass

https://github.com/open-compass/opencompass/tree/d29f7fbbb1494466cb057b58c730d6acbc3ac5a1

**Artifact.** `d29f7fbbb1494466cb057b58c730d6acbc3ac5a1` (branch `main`, 2026-12-18). Dataset id `opencompass/NeedleBench` (base path in every config, e.g. `needlebench_1000k/needlebench_single_1000k.py`). Generators: `opencompass/datasets/needlebench/{origin,multi,parallel,atc}.py` and `opencompass/datasets/needlebench_v2/*`.

**License.** OpenCompass is Apache-2.0. The dataset card declares MIT (`cardData.license: mit`). Caveat that matters: the English haystack is `PaulGrahamEssays.jsonl`, third-party text with no licence of its own — MIT covers the harness and the needles, not the essays, so the essays are banned and only the construction logic is reusable.

**Task families it generates.** Single-needle retrieval (`NeedleBenchOriginDataset.load` in `origin.py`), multi-needle retrieval (`NeedleBenchMultiDataset.load` in `multi.py`, with a `diff` spacing parameter), multi-needle reasoning (`parallel.py`), and the Ancestral Trace Challenge (`NeedleBenchATCDataset.load` in `atc.py` — random name graph plus eight relationship templates such as `"{A} is {B}'s {relationship}."`). Length variants are config directories: `needlebench_{4k,8k,32k,128k,200k,256k,1000k}`.

**How it scales to 128k-1M.** `length` is a dataset kwarg; `context_lengths` in the 1000k config runs `[20000, 160000, 300000, 440000, 580000, 720000, 860000, 1000000]` with `length_buffer=600` and `num_repeats_per_file=10`. The context is built by concatenating tokenized lines of one file until `target_length_per_record` (`origin.py:181-191`), then the needle is spliced at `int(len(tokens_context) * depth/100)` (`origin.py:56`). It is **corpus-capped, not repetition-capped**: `lines = lines_bak.copy()` never appends more records, so if `PaulGrahamEssays.jsonl` runs out the sample silently comes in under the requested length. `tokenizer_model: 'gpt-4'` is hardcoded per config.

**Eval overlap.** NeedleBench is a live eval family, and its single-needle task is the same design as RULER's `niah` — one needle spliced at a depth percentage — with different prompt wording, so training on either contaminates both benchmarks and HELMET's `ruler_niah_*`. The essay haystack is the same corpus as RULER's essay mode. `openai/mrcr` differs in template but is the same repeated-needle design, and ATC's name graph matches mrcr's "which instance" framing. `LongBench-v2`/`AA-LCR` are real documents — disjoint. HELMET does not ship NeedleBench tasks.

**Reusable pieces.** `multi.py`'s insertion-point arithmetic (`insertion_point = prev + len(prev_needle) + total_length * (diff/100)`, clamped to the running total) is the cleanest published way to place N needles at controlled separations; `atc.py`'s `generate_chain_family_story` is a compact relational-chain generator if we want aggregation chains over a 1M haystack rather than within one paragraph.

**Verdict.** ADAPT-DESIGN — reimplement the multi-needle spacing math and the ATC chain builder, never the essay text.

## 4. LongProc

https://github.com/princeton-pli/LongProc/tree/673ec4c230876e941d674116d66d28783c186b15

**Artifact.** `673ec4c230876e941d674116d66d28783c186b15` (branch `main`, 2026-02-26). Two corrections to the brief: `PrincetonPLI/LongProc` is a 404 — the org is `princeton-pli` — and arXiv 2501.05495 is not this paper; LongProc is **arXiv 2501.05414**.

**License.** Apache-2.0 (`LICENSE` present at the sha; API reports `spdx_id: Apache-2.0`). The task data (JSON + HTML pages) ships in that same repo under the same grant.

**Task families it generates.** None — the repo is data plus evaluators, and the README says so ("this repository mainly serves for managing data, we provide **minimal** code examples"). Six tasks: `countdown`, `html_to_tsv`, `path_traversal`, `pseudo_to_code`, `tom_tracking`, `travel_planning`, each at 0.5k/2k/8k output scale (`data/<task>/<task>_{0.5k,2k,8k}.json`). Entry point `longproc/longproc_data.py::load_longproc_data(dataset_name, path)` returns `(list[{input_prompt, reference_output, item}], eval_fn)`; evaluators live in `countdown_evaluator.py`, `spoc_evaluator.py`, `tom_tracking_evaluator.py`, `travel_planning_evaluator.py`, `html_to_tsv_evaluator.py`.

**How it scales to 128k-1M.** It does not, and that is the key finding. The difficulty axis is **output** length (500 / 2K / 8K), applied by post-hoc filtering on a precomputed field — `_load_travel_planning_data` keeps records with `output_range[0] <= estimated_output_tokens < output_range[1]`. Input context is whatever the generator emitted: `data/path_traversal/path_traversal_8k.json` is 24.5 MB of city-graph prose for a few hundred items. No length parameter, no haystack, no code to rebuild the graphs, so a 1M-token LongProc item is unreachable without writing our own generator.

**Eval overlap.** LongProc is one of our evals and its data is verbatim shipped, so reuse is direct leakage; HELMET carries a `longproc_addon/longproc_helmet_loader.py` for the same files, so contamination reaches HELMET too. No overlap with RULER, mrcr, LongBench-v2 or AA-LCR.

**Reusable pieces.** The graded-trace evaluators: `evaluate_countdown_search_procedure`, `evaluate_travel_plan_search_procedure`, `evaluate_tom_trace`, and the tag discipline they assume (`# Search Procedure` followed by a deterministic line format; `<Solution>`/`<Plan>`/`<Route>` extracted by `_extract_with_tag`). Partial credit is line-by-line against a canonical procedure, not substring match — the right shape for a long-output reward.

**Verdict.** REFERENCE-ONLY — the data is an eval, but the procedure-trace partial-credit graders are worth reimplementing for our own long-output data.

## 5. HELMET

https://github.com/princeton-nlp/HELMET/tree/aeadacc6593e9a222a84b0660b186a4e23d2efda

**Artifact.** `aeadacc6593e9a222a84b0660b186a4e23d2efda` (branch `main`, 2026-09-19). Data is out-of-repo: `scripts/download_data.sh` pulls a ~34 GB tarball from `princeton-nlp/HELMET` on HF.

**License.** MIT (`LICENSE`, 1,094 bytes). Data: `api.huggingface.co/datasets/princeton-nlp/HELMET` exposes no `license` in `cardData` or tags — **no license on data**, and it is a mixture of upstream corpora (NarrativeQA, Multi-LexSum, MS MARCO, ASQA/QAMPARI, RULER outputs) anyway.

**Task families it generates.** It generates nothing; it is a loader/eval harness (`data.py`): `load_qa` (popqa/nq/hotpotqa/triviaqa), `load_json_kv` (KV retrieval), `load_narrativeqa`, `load_multi_lexsum`, `load_msmarco_rerank`, `load_icl`, `load_ruler`, `load_alce`, `load_infbench`, plus the LongProc addon, dispatched by `load_data` (`data.py:670-705`).

**How it scales to 128k-1M.** By truncation only. `truncate_llama2` (`data.py:162-175`) takes the target length from the dataset name (`max_length = int(dataset.split("_")[-1])`), truncates the *context* with the Llama-2 tokenizer and appends `" ... [the rest of the text is omitted]"` so every model sees the same information. Loaders then filter for a minimum size — `> 131072` for NarrativeQA (`data.py:201`), `65536` for Multi-LexSum (`:241`) and InfBench (`:640`). No haystack synthesis, no filler; the README still lists "Support >128k input length" as unchecked.

**Eval overlap.** HELMET is an eval. Its `ruler_*` datasets are RULER templates verbatim, and its LongQA/ICL/Recall corpora are third-party. Training on anything HELMET scores — including RULER `vt`/`cwe`/`fwe` — moves HELMET.

**Reusable pieces.** Two patterns rather than code: (a) length-from-name plus uniform truncation with an explicit omission marker, and (b) the per-dataset `input_max_length` ladder in `configs/ruler.yaml` / `configs/ruler_short.yaml` (e.g. `input_max_length: 131072,…`) as the shape of an eval-time length ladder. Its `post_process(output, example) -> (metrics, info)` contract matches LongProc's, which is why the two compose.

**Verdict.** REFERENCE-ONLY — no generator, no data licence.

## Other permissively licensed generators in the same neighbourhood

- **THUDM/LongAlign** — https://github.com/thudm/LongAlign @ `450ecc8c9faeafd83a169610fad94d4b7fac1357`, Apache-2.0. Long-instruction self-instruct over long documents (`pre_tokenize.py`, `sort_and_group.py`) plus the `LongBench_Chat/` eval. Reusable: pretokenize → sort-and-group length bucketing, which keeps a long-sample batch token-uniform. Verdict: ADAPT-DESIGN (avoid `LongBench_Chat`, it is an eval).
- **THUDM/LongWriter** — https://github.com/THUDM/LongWriter @ `447539b356a8b09760b51eca876e19b6fc1f2dd7`, Apache-2.0. `agentwrite/` (`plan.py` then `write.py`) builds ultra-long outputs by planning an outline, then writing section by section — the closest published analogue to a long-output (C) synthesis loop, but LLM-API driven and not deterministic. Verdict: ADAPT-DESIGN.
- **zhiyuanhubj/LongRecipe** — no license declared (API `license: null`). A long-context data recipe (position/context synthesis) that looks relevant, but with no licence it is BAN under our rule. Listed so nobody assumes otherwise.
- **Haystack licences to pin** (they travel with any of the above): `deepmind/pg19` Apache-2.0; SQuAD and HotpotQA CC BY-SA (share-alike, keep out of the training mix); Paul Graham essays unlicensed (ban).

## Unresolved

- `PrincetonPLI/LongProc` (as given) is 404; resolved to `princeton-pli/LongProc`. The brief's arXiv id 2501.05495 is not this work; 2501.05414 is.
- `open-compass/NeedleBench` (the standalone repo) could not be resolved: GitHub API returned 403 (core rate limit exhausted, 60/60) and `commits.atom` returned 404. The maintained generator code is in OpenCompass, so this did not block the survey; that repo's licence is unverified.
- `RMT-team/babilong-*` and `princeton-nlp/HELMET` expose no licence field; I did not inspect their tarballs for a bundled LICENSE.
