# Synthetic instruction pipeline survey

Surveyed 2026-12-19 for the C component of the LCE mix; commits are as read live.

Scope: generator *code*, not released data. Two arXiv ids in the brief were wrong and are
corrected below (LongPO is 2502.13922, Michelangelo is 2409.12640); several repos have been
renamed, so URLs are the ones that resolve today.

## 1. NVIDIA Nemotron long-context SFT: transduction and PG19 translation

**Artifact.** Framework repo `https://github.com/NVIDIA-NeMo/Nemotron` @
`3342218a79430894f687601c25fabe2796feda78` (2026-12-18). There is **no transduction generator
code** in it. The SDG step catalog at that commit is
`src/nemotron/steps/sdg/{data_designer,persona_mcq}` only, plus
`use-case-examples/long-context-chat-sdg/` (a multi-turn tool-call simulation pipeline); none of
them emits the arithmetic / sorting / variable-expansion / CSV families. The dataset card
([`nvidia/Nemotron-SFT-Long-Context-Transduction-v1`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Long-Context-Transduction-v1))
says "Inputs and complete reference answers are generated programmatically according to explicit
rules; no language model generates the examples or answers" but links no code, and the Super 3.5
tech-report companion in the repo attributes the tasks to "Willette et al., 2026"
(`skills/nemotron-super35/paper/long-translation.md`), which I could not resolve to a public paper
or repo — **unresolved**. For translation there *is* a pipeline: a generic
`TranslationStage` wrapper at `src/nemotron/steps/translate/nemo_curator/step.py` over NeMo
Curator, documented in `docs/translation/`, and the PG19 card's NOTICE confirms the actual
production generator was DeepSeek V4 Flash translating chunk by chunk.

**License.** Repo Apache-2.0 (`LICENSE`). Data: transduction is `openmdw-1.1` (`LICENSE` in the
dataset repo); PG19 translation is `openmdw-1.1` **plus** Apache-2.0 for the upstream PG19 text
(`LICENSE.Apache-2.0`, `NOTICE`). OpenMDW-1.1 is a bespoke NVIDIA agreement, not an OSI license.

**Task families.** From the card, four: arithmetic evaluation, hexadecimal-token sorting,
variable expansion, CSV transformations, 2,500 each, with ordered/shuffled/unnumbered variants and
row/column permutations. There is no implementation file to point at.

**Scaling to 128k–1M.** Prompt budgets are an explicit list, `2048, 4096, 8192, 16384, 32768,
65536, 131072` estimated with `cl100k_base` ("generation targets, rather than measured prompt
lengths"). So the ladder is parameterized but **hard-capped at 131,072**; nothing exists at 256k
or 1M. Tokens are carried entirely by programmatic expansion (synthetic number lists, sortable
hex tokens, CSV rows), never by LLM prose or real documents.

**Eval overlap.** Semantically none with `openai/mrcr`, RULER, `zai-org/LongBench-v2`,
`ArtificialAnalysis/AA-LCR`, nor with LongProc/LongReason/MuSiQue/MultiHopRAG/DocMath. The real
risk is the reverse: these are close cousins of the structure-query family we plan to build, so if
we implement sorting/CSV/variable-tracking we must use our own presentation, delimiters and answer
formats.

**Verifiable without a judge?** Transduction: **yes**, fully mechanical. Translation: **no** — the
answer *is* an unverified LLM output; the only gate is an LLM FAITH score (`faith_eval.threshold:
2.5`, `max_tokens: 2048`, in `src/nemotron/steps/translate/nemo_curator/config/default.yaml`).

**Reusable pieces.** No code to vendor for C. Reimplement: the token-budget ladder as a first-class
parameter, and the per-record metadata shape (`uuid`, `dataset`, `task_type`, `target_tokens`,
`generation_ordinal`, `seed_namespace`) which matches the manifest the brief asks for.

**Verdict.** ADAPT-DESIGN — the transduction design is the closest public precedent for
LLM-free, mechanically verifiable long-context tasks, but only as a design template.

## 2. LongAlign

**Artifact.** `https://github.com/THUDM/LongAlign` @ `450ecc8c9faeafd83a169610fad94d4b7fac1357`
(2024-12-16). **No generator code.** The repo is training (`main.py`, `pre_tokenize.py`,
`sort_and_group.py`, `modeling_*.py`) plus two eval harnesses (`LongBench_Chat/`, `Needle_test/`);
`dataset.py` only loads pre-tokenized `inputs.npy`/`labels.npy`. Construction lives in the paper
([arXiv 2401.18058](https://arxiv.org/abs/2401.18058)): "we collect long sequences from nine
sources and use Self-Instruct to generate 10k instruction data of 8k-64k length."

**License.** Code Apache-2.0 (`LICENSE`). Data: `THUDM/LongAlign-10k` on HF carries **no license
field** — unresolved, treat as banned.

**Task families.** One: open-ended long instruction-following over nine corpora, self-instructed.

**Scaling.** Hardcoded: the paper states training data is truncated at 64k; there is no
length parameter in the repo. Not a 128k-1M generator.

**Eval overlap.** `LongBench_Chat/test_cases.json` is their own benchmark; the needle harness ships
`Needle_test/PaulGrahamEssays/` — the same Paul Graham essay haystack that RULER-style needle tests
use. **Do not reuse those texts** under our contamination rule.

**Verifiable?** No. Answers are LLM-written; LongBench-Chat is scored by GPT-4.

**Reusable pieces.** Nothing for data; `sort_and_group.py` is training-side packing only.

**Verdict.** REFERENCE-ONLY.

## 3. LongWriter / AgentWrite

**Artifact.** `https://github.com/THUDM/LongWriter` @ `447539b356a8b09760b51eca876e19b6fc1f2dd7`
(2025-06-24). Generator: `agentwrite/plan.py` (plan stage) and `agentwrite/write.py` (per-paragraph
writing with the growing prefix), prompts in `agentwrite/prompts/{plan,write}.txt`.

**License.** Code Apache-2.0 (`LICENSE.txt`); data `THUDM/LongWriter-6k` is Apache-2.0 on HF. This
is the cleanest licensing of the six.

**Task families.** One: ultra-long single-shot document generation (essay/report/guide) by plan
decomposition. `plan.py` asks GPT-4o for `Paragraph N - Main Point: … - Word Count: …` lines;
`write.py` fills them in sequence.

**Scaling.** The long axis is the **output**, not the input: hardcoded
`GPT_MODEL='gpt-4o-2024-05-13'`, `max_new_tokens=4096`, plan prompt constrains each paragraph to
200–1000 words, and `write.py` drops any plan with `len(steps) > 50`. Ceiling ≈ 50k words, i.e.
~65–70k tokens, with no parameter to raise it. Input context is a short instruction, so it cannot
produce 128k-input samples.

**Eval overlap.** None with our four evals. Note the name collision: `evaluation/longwrite_ruler.jsonl`
is an output-length probe, unrelated to RULER's synthetic input tasks. `evaluation/eval_quality.py`
+ `judge.txt` is a GPT-4 judge.

**Verifiable?** No — no reference answers exist.

**Reusable pieces.** Apache-2.0, vendorable: the per-item `(prompt, step)` JSONL cache and resume
loop in `write.py` is a good shape for expensive multi-call generation.

**Verdict.** REFERENCE-ONLY — wrong axis for us.

## 4. LongPO (arXiv 2502.13922, not 2502.04128)

**Artifact.** `https://github.com/DAMO-NLP-SG/LongPO` @
`ebc1611fd1d3bb453712d4baa825631ae1889396` (2025-02-27). Generator is real code:
`data_prepare/generate_qa.py`, `generate_longpo_pair.py`, `postprocess_{qa,longpo_pair}.py`,
`format_tokenize.py`, driven by `scripts/*.sh`.

**License.** **None.** No `LICENSE` file in the tree and the GitHub API reports no license; the
tokenized data repos (`DAMO-NLP-SG/*-LongPO-*-tokenized`) have no license field either.

**Task families.** One, single-hop-to-multi-hop open comprehension: chunk documents to
16k–30k tokens (`group_paragraphs_by_tokens`, `max_tokens=30000, min_tokens=16384`), prompt the
policy for 4–5 questions, tile chunks up to `process_length`, then re-sample answers on the long
context to form chosen/rejected pairs.

**Scaling.** Length is a CLI parameter (`--process_length`, default 131072; the release includes
128K/256K/512K variants). Tokens come from real corpora (`togethercomputer/Long-Data-Collections`,
Book/Code/Arxiv) with `max_model_len=process_length` truncation; nothing synthetic carries length.

**Eval overlap.** No eval derivation, but the haystacks are public books/arXiv/code that likely
intersect our pretraining caches. No MRCR/RULER/LongBench-v2/AA-LCR template reuse.

**Verifiable?** No. Questions and both answers are the model's own samples; correctness is never
checked.

**Reusable pieces.** Unlicensed, so nothing vendorable. The idea worth reimplementing is the
token-budget tiler (`group_paragraphs_by_tokens`, min/max chunk bounds, paragraph- or
`\section`-aware splits) — we need exactly this to build haystacks at 32k–1M.

**Verdict.** BAN — no license; reimplement the tiling only.

## 5. QwenLong-L1

**Artifact.** The repo was renamed: `https://github.com/Tongyi-Zhiwen/QwenLong-L1` now redirects to
`https://github.com/Tongyi-Zhiwen/Qwen-Doc` @ `4e5aee32280febb7b0844237ba087f837e3c8905`
(2026-05-25). Relevant subtree is `QwenLong-L1/` (plus `QwenLong-L1.5/`, `SPELL/`).

**License.** `QwenLong-L1/LICENSE` is Apache-2.0; the repo root has no `LICENSE`, and
`MPDocBench/tools/idp_tools/*` vendors third-party parsers under mixed licenses — scope any reuse
to `QwenLong-L1/`. Training data `Tongyi-Zhiwen/DocQA-RL-1.6K` is Apache-2.0 on HF.

**Generator code: none.** The subtree is `eval/` (seven dataset runners plus `*_verify.py`) and a
vendored verl fork. The 1.6K composition is documented only in the README: 600 DocMath problems
(75/25 train/eval split of its valid set), 600 multiple-choice logic questions **synthesized by
DeepSeek-R1** over a curated legal/finance/insurance/production document set, and 200 MultiHopRAG
+ 200 Musique items. The L1.5 README claims a "novel synthesis pipeline … deconstructing source
documents into atomic facts and programmatically composing complex, verifiable questions", but
`QwenLong-L1.5/` contains only `README.md`, `assets/`, `paper/QwenLong_1_5.pdf` and
`requirements.txt` — **generator code unreleased** (unresolved).

**Scaling.** Nothing in the repo builds long contexts; contexts are inherited from DocMath /
MultiHopRAG / Musique. Serving docs cover YaRN to 131,072 tokens; no 1M path.

**Eval overlap.** **Severe.** Training data is derived from DocMath, Musique and MultiHopRAG and
evaluated on the same, with adjacent eval `frames` too. Do not touch as a data source.

**Verifiable?** Mixed and mostly not: 600/1600 items are R1-written MCQs, and scoring is
`max(exact match, LLM-judge)` (`eval/docmath_verify.py`, `eval/musique_verify.py` use a
"are these two answers equivalent" judge). `verl/utils/reward_score/long.py` is the rule-based leg
(`</think>` split, `The correct answer is ([A-D])`), i.e. a hybrid rule+judge reward.

**Reusable pieces.** Apache-2.0 within `QwenLong-L1/`: the answer-extraction/format-validation
pattern in `verl/utils/reward_score/long.py`. Not needed if answers are mechanical.

**Verdict.** REFERENCE-ONLY.

## 6. LongMagpie (arXiv 2505.17134)

**Artifact.** `https://github.com/caskcsg/longcontext` @
`49ee3192bd2f9176515444370348aa55db5348ce` (2026-08-31), subtree `LongMagpie/`. Files:
`longmagpie/infer_demo.py`, `multidoc_format.py`, `build_sft_data.py`, `build_sft_data_p_mix.py`.

**License.** Code repo has **no `LICENSE`** and the API reports none. The HF dataset repos ship an
Apache-2.0 `LICENSE` file (`caskcsg/LongMagpie_64k_dataset/LICENSE`) while the cards carry no
license field — inconsistent. Per the "when in doubt, ban" rule: code unlicensed.

**Task families.** Single-document Q&A (document placed in the *system* slot, model autocompletes
the user query from the assistant header, regex-must-end-in-`?`, then answers), multi-document Q&A
(random 1–10 documents joined by `"\n\n===Document Separator===\n\n"`), and p-mix mixtures of long
and UltraChat short samples.

**Scaling.** **Hardcoded small.** `--max_model_len` default 32768, `max_len = max_model_len // 2`,
and truncation is middle-splice `input_ids[:max_len//2] + input_ids[-max_len//2:]`, i.e. ≤16k
tokens per document. Length only grows by concatenating up to 10 documents; the 512K claim belongs
to their finetuned generator, not to this script.

**Eval overlap.** They *report* HELMET, RULER and LongBench-v2 — our eval lineup overlaps their
reporting, not their data (FineWeb-Edu documents). Two fingerprints to avoid if we build similar
families: the `===Document Separator===` string and the "query harvested from chat-template header"
shape.

**Verifiable?** No — the query is invented by the generator model and the answer is unchecked.

**Reusable pieces.** Ideas only: the p-mix sequencing rule (start each sequence with a short
context-free instruction, then append long/short segments with probability `P_L` up to `L_max`),
which is a clean recipe for our own mix schedule.

**Verdict.** BAN on code (license); ADAPT the p-mix idea.

## 7. Michelangelo — Latent Structure Queries (arXiv 2409.12640, not 2502.18418)

**Artifact.** **No public code.** The paper ([arXiv 2409.12640v2](https://arxiv.org/html/2409.12640v2),
Google DeepMind) contains no repository link; GitHub repository search finds no implementation, and
`google-deepmind` has no matching repo — unresolved whether internal code exists. Paper text is
CC BY 4.0, which covers the *description* we would reimplement, not code.

**Task families (from §2–§3 of the paper).** Three, defined by the LSQ pattern "fix the latent
structure, fix the number of relevant updates, pad with provably irrelevant updates":
1. **Latent List** — a short Python list mutated by `append/insert/pop/remove/sort/reverse`; query a
   view (`print` a slice, `sum`, `min`, `max`, `len`). Filler: `print("Do nothing.")`, even numbers
   of `reverse`, locally cancelling blocks. Complexity 1/5/20 relevant ops; values in [-4000, 4000].
2. **MRCR** — long user/assistant conversation; reproduce the *N*-th `<format>` about `<topic>`,
   with confusingly similar neighbours; the paper's generator used PaLM 2 for the confounder
   responses.
3. **IDK** — unanswerable questions over plausible text, 4-way MCQ where one option is always
   "(D) I don't know".

**Scaling.** Fully parameterized by construction: difficulty = number of relevant updates, length =
amount of irrelevant filler, so instances extend to arbitrary context; they report runs from 8K to
1M. This is the only candidate here whose *length* is a free variable rather than an artifact of a
model's window.

**Eval overlap.** MRCR **is** our `openai/mrcr` eval (same task, same scoring family). Any training
family that reproduces "give me the 2nd poem about penguins" is contaminated by definition; MRCR
presentation strings are off-limits. Latent List has no counterpart in RULER/LongBench-v2/AA-LCR.
IDK is conceptually adjacent to AA-LCR's "insufficient information" items but not textually
overlapping.

**Verifiable?** **Yes, mechanically**: the paper prints the Latent List scoring function (exact match
for `print`, normalized absolute error for numeric views) and MRCR's scoring (strip prefix, then
`difflib.SequenceMatcher` ratio) — answers are derived from the generator's own state, never judged.

**Reusable pieces.** The framework itself, reimplemented: (i) define a latent structure, (ii) fix
the count of relevant updates as the difficulty dial, (iii) fill to a token budget with filler that
is *provably* answer-neutral, (iv) query slices of the structure. Plus their approximate numeric
metric. This is the design spine of component C.

**Verdict.** ADAPT-DESIGN — highest-value idea in the survey, and the one candidate whose answers
are both mechanical and length-parameterized.

## Cross-cutting: mechanical vs. LLM-in-the-loop

Mechanical (answer derived from a spec, no judge): Nemotron transduction, Michelangelo (all three
families). LLM-in-the-loop with no reference answer: Nemotron PG19 translation, LongAlign,
LongWriter/AgentWrite, LongPO, LongMagpie. QwenLong-L1 is mixed: DocMath/Musique/MultiHopRAG
answers come from dataset annotations, but a third of the set is R1-authored MCQ and scoring is
`max(EM, LLM judge)`.

None of the six overlaps LongProc or LongReason, and only QwenLong-L1 overlaps
MuSiQue/MultiHopRAG/DocMath (as a banned training source). No public pipeline gives us verifiable,
length-parameterized, 128k–1M synthetic instructions with a usable license: Nemotron transduction
has the right design but stops at 128k with no code, and Michelangelo has the right design but is an
eval we must stay away from. Both must be reimplemented, not vendored.
