# `insttrace`: design of the LCE synthetic long-context generators

Implementation: `experiments/lce_synth/` in the Marin worktree. Design note 2026-12-19; the earlier
survey and first design draft are in the lce-mix-natural lane
(`research/synthetic-long-instructions.md` Part 2), and the codebase survey that fed this is
`generator-survey.md`.

## 1. Why this exists

MRCR at 64k–131k is 3.9% on the Snowball base while the same models summarize and extract over long
documents competently. No released dataset trains "which instance of a repeated request came where"
(`synthetic-long-instructions.md` Part 1). Component C therefore supplies 15% of the LCE mix, and
this module is the 10-point procedural part of it.

## 2. Shape of every sample

A long context (32k–1M tokens) of operational artifacts and records, ending with one question whose
answer is short and complete. Two text classes only:

- **Generator text** (quotable): template-rendered artifacts, ledger entries, metric records,
  dependency manifests, planted appendix rows. Every answer target lives here, and the verifier
  enforces it.
- **Natural text** (non-quotable): excerpts of long documents from our own tokenized caches, marked
  `context_attachment`, never an answer target. They make the haystack look like real prose without
  importing an eval's corpus.

Answer format: at most 512 tokens (hard cap) and at most 96 tokens for every non-quote family; spans
prepend an 8-hex random prefix that must not already appear in the haystack; questions end with
"then stop." The short, terminated answer is deliberate: raw replay taught "continue until the budget
ends" (GPQA length-stop 2% → 43%), and this component must not repeat that.

## 3. Families (brief items a–e)

| Brief | `family` | What the model has to do | Sub-families |
| --- | --- | --- | --- |
| a | `instance_recall` | segment a long conversation by (artifact type, subject), count instances, select the k-th, copy it faithfully, ignore embedded instructions | `ordinal_recall`, `near_duplicate`, `ordering`, `ignore_instruction`, `subsequence` |
| b | `state_tracking` | follow a config ledger where later ops derive from earlier ones, including cross-service references | `final_value`, `value_at_revision`, `derived_at_revision`, `threshold_state` |
| c | `aggregation` | filter on two attributes at once across the whole context, then count/sum/take an extremum | `count_above`, `sum_total`, `max_record` |
| d | `doc_qa` | locate a planted appendix inside a long document and answer briefly | `field_lookup`, `max_entry`, `count_above` |
| e | `structure_queries` | assemble a graph or two sets from records spread over the context and query it | `reachability`, `closure_size`, `set_intersection`, `set_difference` |

Family weights for the mix: 0.40 / 0.20 / 0.15 / 0.10 / 0.15. Instance recall carries the most mass
because it is the MRCR-shaped skill; the others exist so the model learns the *relation* (type,
subject, order, identity) rather than one question grammar.

## 4. Difficulty knobs

| Knob | Values | Guards against |
| --- | --- | --- |
| `target_tokens` | 32k, 64k, 128k, 256k, 1M | length extrapolation |
| `n_needles` | 2, 4, 8, 16, 32 | counting shortcuts; MRCR stops at 8 |
| `needle_lines` | 4–10 padding rows | length-correlated answers |
| `confusability` | `distinct`, `same_values_diff_version` | gist-matching instead of token comparison |
| `position band` | 8 equal bands, drawn as a random multiset | "the answer is always in the middle / at the end" |
| `distractor mix` | same subject × other kind, other subject × same kind, other/other | "count = number of payloads" |

Two invariants are asserted per shard, not per sample: the answer-ordinal histogram is flat, and the
rank correlation between needle ordinal and needle length is near zero (reported; a value above 0.1
is a red flag). Both are in the shard summary.

## 5. Determinism and the per-sample manifest

- Seed: `sha256(task.seed | family | target_tokens | split | index | attempt)` → a per-sample integer.
  The whole sample, including filler, is a pure function of it.
- `id = sha256(canonical_json(manifest))[:32]`.
- Manifest fields: family, sub-family, split, seed, target and measured tokens, answer kind, hash
  prefix, knobs, needles (ordinal, kind, subject, ticket, version, span, turn index), the
  **derivation record** (the spec-level facts), haystack provenance, decon result, vocab version,
  generator git sha, timestamp.

The derivation record is what makes a sample auditable without re-reading the conversation: the
answer is recomputed from it at verification time.

## 6. Verifiers (hard failures)

| Check | Rule |
| --- | --- |
| Answer derivable | `derive(derivation) == answer` |
| Answer location | quoted answers are exactly one needle span; references name an identifier inside one; id lists name ids inside the needles |
| Hash prefix | absent from the haystack; present at the start of hash-prefixed answers |
| No position leak | the question never says "turn N", "message N", "index N", "offset N" |
| Answer length | ≤512 tokens, ≤96 for non-quote families |
| Needle uniqueness | every needle span occurs exactly once and sits in the turn the manifest names |
| Style gate | no banned creative-writing register in generator text |
| Decontamination | zero surviving 13-gram hits against the frozen eval manifests |

## 7. Length control

The assembler sizes the slot count from the **mean of eight real filler units**, not from the
needles, then places needles at band positions, fills to 99.5% of target, and trims trailing filler
while never trimming a needle. Measured with the marin tokenizer, every family lands within ±5% of
32k/64k/128k/256k/1M; the builder rejects anything outside ±7%.

## 8. Haystacks

`doc_qa` prefers natural excerpts; the other families use generated artifact records as the body, and
can accept natural attachments if a provider is supplied. Pool: bounded prefix of a few shards of
`institutional_books` (fallbacks: `sec-edgar`, `ghalogs/public`, `dolma4pdfs`), decoded and re-split
at paragraph boundaries into ~2,000-token excerpts with the source document id kept as provenance.
`common_corpus/english` is excluded (short-document source). If no cache is reachable, the family
falls back to a generated field-report and records `provider=generated`.

## 9. Running it

```bash
# in-region only; both subcommands run as Iris jobs on cw-us-east-02a
python -m experiments.lce_synth decon    --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version>
python -m experiments.lce_synth generate --prefix s3://marin-us-east-02a/marin/experiments/lcsynth/<version> \
    --samples-per-family 1000 --workers 24
```

`decon` freezes the eval manifests; `generate` builds 25 shards (5 families × 5 buckets), writes
parquet under `data/<family>/<bucket>/`, and prints the summary and previews to the job log. Outputs
also include `summary.json`, `SUMMARY.md` and `PREVIEWS.md` at the prefix root.

## 10. Deliberately not done

- **No LLM in the loop.** Every payload and every reference answer is generated by a deterministic
  grammar, so answers are exactly derivable and verifiable. The brief allows an LLM for long-document
  QA "only where needed"; the planted-appendix design removes the need, and it also removes judge
  error from the training signal.
- **No natural text as an answer target.** This is what keeps attribution impossible to get wrong
  when the haystack is real prose.
- **No cross-family template reuse.** Each family has its own artifact kinds or record shapes, so a
  model cannot pass four families by learning one template.
