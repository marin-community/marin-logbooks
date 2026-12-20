# Contamination policy for the synthetic long-context generators

Applies to component C of the LCE mix (`experiments/lce_synth/`). Written 2026-12-19.

The evals this data must not teach: **MRCR**, **RULER**, **LongBench v2**, **AA-LCR**. Adjacent
benchmarks that also constrain us: HELMET (re-types RULER), LongProc, LongReason. Two rules drive
everything below.

1. **Separation by construction is primary; decontamination is a backstop.** A synthetic
   needle-retrieval item is undetectable by n-gram matching against an eval by definition, so the
   defence has to be that we never use an eval's text, templates, or haystack corpora.
2. **When in doubt, ban.** A missing or ambiguous license on a corpus means the corpus is out,
   even when the generator around it is permissive.

## 1. Eval pins

| Eval | Pin | License | What we index |
| --- | --- | --- | --- |
| MRCR | `openai/mrcr@f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d` | MIT | full `prompt` + `answer` strings → 13-gram manifest |
| LongBench v2 | `zai-org/LongBench-v2@2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9` | Apache-2.0 | context, question, choices, answer |
| AA-LCR | `ArtificialAnalysis/AA-LCR@9a77ef56b717057ade24ceab4d273712a0b4f19e` | Apache-2.0 | questions and answers only — **the report documents are not in the dataset repo** |
| RULER | `NVIDIA/RULER@db43f92ff634bbce1c33d1fb15858aec4bba509a` | Apache-2.0 (code) | string literals from the generator sources; **no rendered task set is published** |

SR-1: MRCR's revision is pinned to the post-2025-12-05 card. Its own changelog says about 10% of
needle counts and 5% of ground truths were wrong before that fix, which matters for measurement,
not for decontamination.

## 2. Rules, all enforced in code

| Rule | Statement | Where it is enforced |
| --- | --- | --- |
| R1 | The generator never reads eval data. `experiments/lce_synth/` imports no loader from `eval_corpora.py`; only the manifest job does. | module boundaries; `eval_corpora.py` is imported solely by `__main__.run_decon` |
| R2 | Every template id is `marin.insttrace.<split>.<family>.<version>`; the reserved `marin.eval.*` namespace is rejected at load. | `artifacts.template_id`, `artifacts.assert_namespace` |
| R3 | No creative-writing registers. `poem`, `blog post`, `social media post`, `essay`, `story`, `song`, `haiku`, `letter`, `speech`, `screenplay`, `tweet`, `editorial` are banned from generator text; the gate runs on every sample's question, answer and needle spans. | `artifacts.BANNED_FORMAT_WORDS`, `artifacts.style_gate_violations`, called from `verify.verify_sample` |
| R4 | Splits are template-disjoint and vocabulary-disjoint: `dev`/`internal_test` use artifact kinds (`annotation_guideline_diff`, `lab_notebook_entry`) that never appear in `train`, and subject ids live in split-private index ranges with split-private salts. | `artifacts.SPLIT_ARTIFACT_KINDS`, `vocab.SPLIT_INDEX_BASE`, `vocab.SPLIT_SALT` |
| R5 | Frozen eval shingles: a sample whose 13-grams hit any eval manifest fails the build (not a warning). Hits inside a *natural haystack excerpt* are handled by dropping the excerpt when the pool is built. | `decon.DeconChecker`, `build.build_shard`, `haystack.load_natural_pool` |
| R6 | Vocabulary disjointness: subject/format vocabularies are admitted only if they share no 4-gram with the eval denylist and are not banned verbatim. | `vocab.EvalDenylist.admits`, `vocab.build_subject_pool` |
| R7 | Haystack exclusions: Paul Graham essays, SQuAD, HotpotQA, and `common_corpus/english` are never used, whatever their convenience. | `haystack.DEFAULT_HAYSTACK_SOURCES` (books, filings, CI logs, PDFs only) |

Held-out template families for our own evaluation: `dev` and `internal_test` render the *unseen*
artifact kinds and a disjoint subject vocabulary, so a model that scores on train families and
fails on dev families has memorized templates, and the fix is more families rather than more tokens.
This is our own probe; it is not an eval we report.

## 3. The n-gram check

- **Unit.** Token-level 13-grams of the Marin tokenizer, hashed to 64-bit values with a fixed
  multiplicative hash (`decon.hash_ngrams`).
- **Sampling.** Both sides keep only grams whose hash is divisible by 64 (1/64). This loses no true
  positives *between the two sampled sets*: a 13-gram present in both sides is present in both
  sampled sets or neither. A genuine leak is a run of matching grams, and the expected number of
  surviving hits for a leaked 1,000-token span is ~15.
- **Size.** MRCR is 2.4 GB of text; after sampling its manifest is a few million `uint64` values.
  Every manifest is capped at 6M grams by rank, and the metadata records the cap.
- **Failure policy.** Any surviving hit in generator-authored text fails the shard with an error
  naming the sample and the eval. A hit in natural haystack text drops that excerpt before the
  sample is built, and the count is recorded in the run report.

## 4. Coverage, stated honestly

| Eval | Covered | Not covered | Consequence |
| --- | --- | --- | --- |
| MRCR | all prompt and answer text | nothing material | the check we care about most; our register and question grammar are also disjoint by R2/R3 |
| LongBench v2 | contexts, questions, choices | — | — |
| AA-LCR | questions and answers | the report documents (separate archives) | document-level overlap is handled by construction: our haystacks are books, filings, CI logs, PDFs — not the report sources AA-LCR draws from |
| RULER | generator string literals | the rendered task set (not published); its haystacks (PGE/SQuAD/HotpotQA) | excluded by R7 rather than indexed; a template leak would still be caught by R5 because the literal survives tokenization |

Residual risk, written down so it is not forgotten:

- **Paraphrase.** n-gram matching is blind to a reworded template. That is why R2/R3 exist.
- **Distributional similarity.** Our instance-recall family is *supposed* to look like MRCR's task.
  The capability overlap is the point; the text, register, subjects, artifact types and question
  grammar must not overlap, and they do not.
- **Hash-prefix behaviour.** Our span answers prepend an 8-hex anti-hallucination prefix, as MRCR
  does. That is a behaviour we want (and can grade), not a fingerprint: the prefix is random per
  sample and never appears in the eval manifests, so R5 cannot and should not treat it as overlap.
- **Corpus overlap with pretraining.** Haystacks are our own licensed caches that the model has
  probably already seen. This is intentional for a retrieval task: the target is the *relation*, not
  new information. It is not eval contamination.
