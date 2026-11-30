---
title: "SFT replay: rebuild row-provenance release for Grug-67B-A2B-Datakit-SFT-262K-2026.10.05"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/101"
related_issues: []
research_branch: "codex/101-sft-replay"
marin_base_revision: "4443e62c5eff3909bb5f957efad25959c99754b4"
archive_template_revision: "39aeac0851d1db40b848853045dfe58190467b65"
status: active
---

# SFT replay for Grug-67B-A2B-Datakit-SFT-262K-2026.10.05

## Question and decision criteria

- Goal and why it matters: publish
  `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05-sft-replay`, a
  dataset listing the immutable Hugging Face rows each SFT example of that
  run came from, plus the sampler configuration — the SFT analogue of
  `open-athena/snowball-replay` (spec: `REFERENCE.md` @ `253c2775`). Never
  rehosts text or tokens. The Snowball mappers were never committed anywhere;
  this run rebuilds them from the specification and commits them.
- Baseline and alternatives: snowball-replay method (three pinned HF repos:
  index, upstream-ids sidecar, physical-row release) applied to the SFT
  conversation unit and one-epoch block sampler.
- Evidence needed to choose: per-source resolvability of allocation keys to
  pinned origins; join key availability per source class; sampler replay
  reconciling per-source token totals with `allocations_tokens`.
- Constraints: CPU Iris jobs in the store's region (`us-central2`),
  interactive priority; no cross-region GCS reads; private inventories and
  join intermediates deleted after release; no text/tokens/PII/private
  paths in public artifacts.

## Baseline

- Date: 2026-11-30
- Published source revision: target model
  `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05` @
  `ac60d9401820953943f5a56e06f36e13c86b12d6`; launcher commit
  `ce7c77abcb0ada792cd6d76ba3d80db74c33a859`; method spec
  `open-athena/snowball-replay` @ `253c277560d45cceadf6e9e03488e6ba47d3ac4a`.
- Configuration, command, and external inputs: 216-source mix (~253.9B
  tokens, 4,750 steps), stores manifest
  `gs://marin-us-central2/grug_sft/stores/full-ab-packed-2026.09.29.json`
  (968,596 packed sequences, max_length 262,144), tokenizer
  `gs://marin-us-central2/grug_sft/tokenizer/2026.09.18`.
- Environment and hardware when relevant: W&B run
  `grug-67b-sft-20260929-special-token-lr-full-ab-4750-grouped`
  (steps 157000→161749, one monotonic segment, no restarts).
- Result and evidence: see entries below.
- Limitations: raw download artifacts under `gs://marin-us-central2/raw/`
  were garbage-collected; stage-3 joins re-stream from HF at pinned
  revisions in-region.

## Entries

### 2026-11-30 — Stage 0: target pinned

Verified store/allocation correspondence (216 stores == 216 allocation
keys; every store allocation == packed_sequences × 262,144), tokenizer
provenance (marin-tokenizer-tools @ `3f6879ac`, MD5s recorded; differs from
the public snowball base tokenizer), seeds (`trainer.seed=0`,
`data_seed=None`), W&B lineage (single segment, `initialize_from`
skew8-c06695 step-157000, no mid-run restoration), the as-run 19-block ×
250-step sampler (183 `sft/source/*` + `sft/pooled` + 167 `pretrain/*`
keys per state, weights summing to 1.0), and the pretraining replay mix
(`replay_skew8.json` @ launcher commit → 64.86B positions, 20.35%).

### 2026-11-30 — Stage 1: source inventory and classification

Resolved all 216 allocation keys through the launcher-commit registry
(`marin/datakit/sft_sources.py` + `download/*.py`). Committed as
`experiments/datakit/replay/sft_replay_inventory.json` +
`sft_replay_sources.py` on the Marin research worktree branch
`benfeuer/sft-replay`.

Classification (source count / tokens):

- **direct 77 / 239.29B (94.3%)** — `nemotron_sft_v3/*` (64; upstream
  `uuid` passthrough) and `open_swe_traces/*` (13; upstream
  `trajectory_id` passthrough). Verified against upstream files: e.g.
  `nvidia/Nemotron-SFT-ARC-AGI-v1` `data/small_reasoning_and_tools/data.jsonl`
  has a `uuid` column; `nvidia/Open-SWE-Traces` parquet has
  `trajectory_id`.
- **owned_derivative 7 / 5.04B** — our published datasets with passthrough
  ids: agenttrove-glm53-compactions (`trace_id`),
  wildchat-glm53-format-completions (`pair_id`), identity-data (`seed_id`),
  openthoughts4-code-glm-5.2-n4 (`source_id`), science-tool-use-conversations
  (`idx`), synthetic-misconceptions-conversations (`id:opener_index`),
  ultrachat-persona-conversations (`prompt_id:persona_uuid`).
- **transform_mapper_needed 132 / 9.58B** — penfever-traces (130),
  agenttrove, glm-5.2-kernelgym-rollouts. Adapters emit no `source_id`;
  normalized-chat `source_id` falls back to the processed-chat document id
  = SHA-256 over `[Message.from_dict(m).to_dict() for m in messages]`
  serialized with `json.dumps(..., ensure_ascii=False, sort_keys=True,
  separators=(",", ":"))`. Verified by recomputing the digest for penfever
  `code-contests-noblock` row at index 5899 (stored id
  `c551007a27aaf3aff34580975a835da0d5ff87964a22f0324ae362ba9ccbc1a1`).
  The stage-3 join re-runs the pinned adapter over upstream revisions and
  matches document ids. Note `to_dict` drops null `channel`/`recipient`
  while the parquet round-trip keeps them — recompute through
  `Message.from_dict(...).to_dict()`, not raw parquet dicts.
- **private_origin 0, no_hf_origin 0.** All 172 distinct upstream repos are
  public and unauthenticated (HF API `dataset_info` sweep).

Join backbone established for stage 2/3: normalized-chat `id` (xxh3-128 of
messages + template kwargs) is co-partitioned with tokenize shards, tying
store rows to chat rows; `source_id` carries the upstream identifier when
the adapter passed one. Download artifact paths are recomputable from
StepSpec `hash_id` = sha256(name + attrs + sorted dep names)[:8] (verified
against `raw/agenttrove_47514338`), but the raw dirs themselves were GC'd,
so stage 3 re-streams from HF.

### 2026-11-30 — Stage 2 prep: exact sampler chain recovered

The run's sampler was reconstructed end-to-end from the launcher commit
(`special_token_lr.py`, `special_token_train.py`, Levanter at that commit):

1. **Seed chain:** `PRNGKey(0)` → split → `data_key`;
   `build_train_dataset` splits `data_key` → `(mix_key, shuffle_key)`.
   `data_seed=None` so no override.
2. **Component set (351 total):** 183 `sft/source/<name>` (non-pooled:
   packed_sequences ≥ 19) + `sft/pooled` (33 sources with
   packed_sequences < 19 blocks) + 166 `pretrain/<record>` concat
   components + `pretrain/pooled`. The smallest pretrain record (`c13q1`,
   share×block 1.237) plus the `tail` record (225 children) form
   `pretrain/pooled` (234 children). Verified against W&B: 20 logged
   mixture states (19 blocks + initial), 351 `mixture/weight/*` keys,
   183 `sft/source/*`, 167 `pretrain/*` (166 concat + pooled).
3. **Per-source shuffle:** `shuffle=True` in LmDataConfig wraps each of
   the 351 component datasets (each a `PackedTokenDataset` over its
   Levanter cache, or `ConcatDataset` of children) in
   `PermutationDataset` with Feistel permutation keys drawn from
   `key_iterator(shuffle_key)` in component-dict order. Component order:
   non-pooled SFT (sorted by allocation key), `sft/pooled`, pretrain
   concat records in `replay_skew8.json` order minus c13q1, then
   `pretrain/pooled`. The 183 non-pooled SFT components are single
   `PackedTokenDataset`s over each store; `sft/pooled` is a
   `ConcatDataset` of 33 children (in sorted-allocation-key order).
4. **Weight schedule:** `_one_epoch_weights` spreads each SFT source's
   packed examples evenly across the 19 complete blocks: per-source count
   per block = `((block+1)*length // num_blocks) - (block*length //
   num_blocks)`; replay draws fill the rest by largest-remainder over
   replay targets. Verified against W&B block 0: `sft/pooled` weight
   0.000265625, `sft/source/agenttrove` 0.0164375 — exact match.
5. **Mixture blocks:** `MixtureDataset` with `block_size=64000`,
   `randomize_blocks=True`; block permutation is
   `jax.random.permutation(fold_in(mix_key, block_id), unpermuted_ids)`
   where `unpermuted_ids` packs `(dataset_id << 16) + dataset_index`.
   `_index_into_dataset_for_id` adds per-stage base offsets; RESTART
   strategy wraps indices modulo dataset length.
6. **Packing:** stores hold one document (conversation) per row — the
   tokenize chunking at 16M tokens never triggers for these sources —
   and training-time `GreedyPrepackedDataset`/`pack_documents` forms
   packs over store rows on the fly (sequential greedy, no lookahead,
   slice-left; `max_segments=262,144`). Each packed sequence maps to a
   contiguous run of store rows. Recomputing the pack ranges from the
   stores' offsets reproduces the manifest's `packed_sequences` counts
   for all 216 stores exactly.
7. **Read order:** steps 157000..161749 read global sequence indices
   0..1,215,999 (one epoch, all 19 blocks exactly once) via
   `DataLoader.iter_from_step(data_step)` with fixed batch 256.

Implication for the selection index: `replay_order` can be computed
exactly on CPU without tokens — for each global sequence index, the
mixture block permutation gives (component, dataset_index); the Feistel
permutation for that component gives the cache row; the store's pack map
gives the document `id`s in that packed sequence. Multiplicity > 1 only
via RESTART wraparound, which for one-epoch full-store allocations
shouldn't trigger for SFT sources (allocations == store sizes) but can
for pretrain replay children.

### Stage 2 progress (2026-11-30)

The join backbone correction: the tokenize/normalized `id` is xxh3-128
of the rendered text (the normalize step re-derives it), and
`normalized.source_id` carries the normalized-chat document id — so the
chain is normalized-chat (`id`, `source_id`) → rendered → normalized
(`id`, `source_id`) → tokenize (`id`, `chunk_index`) → store (positional
rows, co-partitioned with tokenize shards). Verified on agenttrove: 11
tokenize shards, 525,521 rows per layer, row order identical through
store ledgers.

Replay verified end-to-end, token-free, from ledgers + offsets + id
columns:

- The 19-block weight schedule matches all 19 W&B `mixture/weight/*`
  states exactly (351 components × 19 states, zero mismatches at 1e-12).
- Greedy pack counts recomputed from per-shard offsets (sentinel
  zeroed, per-shard baselines) match the manifest's
  `packed_sequences` for all 216 stores.
- The full sampler replay (seed chain → subkeys → block permutations →
  per-component Feistel → pooled concat resolution) draws all 968,596
  packed sequences exactly once — multiplicity is provably 1 for every
  SFT row in this run.
- `allocations_tokens` are packed *positions* (packs × 262,144), 216/216
  exact; raw document tokens total 234.4B (7.7% of positions is padding).

`experiments/datakit/replay/selection_index.py` (branch
`benfeuer/sft-replay`, commit 6268a955) implements the replay with the
launcher-committed mix and replay tail pinned verbatim
(`full_ab_mix_ce7c77ab.json`, `replay_skew8_ce7c77ab.json`). Output
schema: `source_key, cache_row, normalized_id, replay_order,
token_count`, streamed as parquet parts. A CLI smoke run over the two
smallest sources passes. The full 216-store build runs as an in-region
Iris CPU job (job names sent to the coordinator for ACK after a local
Mac egress violation was killed — correctly — by the coordinator).
