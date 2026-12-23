---
title: "Predicting context gain from Mochiko extension runs"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/169"
related_issues: ["marin-community/marin#7181", "marin-community/marin#8701", "marin-community/marin#5401"]
research_branch: "codex/169-mochiko-context"
marin_base_revision: "89f85850977656e822aa7c4cc4d9d006f56ba62e"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Predicting context gain from Mochiko extension runs

## Question and decision criteria

How much does a fixed continuation benefit from evidence outside the original 4K window? For each target compute short minus long negative log likelihood in bits per UTF-8 byte (BPB). Measure each checkpoint's gain and the change from its parent. A better recipe must improve long-input loss and retain short-input quality. Pair by source document for uncertainty. Compare against a Qwen base model matched by active decoder size and report total size separately.

Fit the smaller rungs first. Freeze the predicted gains and uncertainty before scoring the d1536 extension checkpoints. Compare to carrying forward d1024's value. A useful forecast must also help allocate training compute. Test this separately by changing the extension budget at fixed width and comparing recipes at equal cost.

## Baseline

The [seed-0 recipe](https://github.com/marin-community/marin/blob/89f85850977656e822aa7c4cc4d9d006f56ba62e/experiments/grug/moe_hero_ep/mochiko.py) specifies four widths and four pre-SFT stages. The stages change both training data and positional settings. Their differences describe the full recipe. Use a fixed evaluation configuration as a control for position scaling.

## Entries

### 2026-12-23 05:25 UTC - Choose two baselines for retained history

The [67B MRCR study](https://github.com/marin-community/marin/issues/8701) found a change from −0.058 to +0.354 BPB at fixed QK scale on 299 examples. The baseline supplied the final query and worked examples. Keep that diagnostic, and use recent history as the main control to test how much additional information comes from far away. For natural text, code and agent traces, score the same bytes under every history length. Report retrieval separately because copying a distant answer can dominate the effect size.

## Final decision

Pending measurement and a prospective test.

### 2026-12-23 05:39 UTC - Freeze the measurement panel

[Corpus source](https://github.com/marin-community/marin-logbooks/commit/41ad9d457d3afc43876a0fba4bbbbdeaa9e3e2a7). Run `uv run python -m logbooks.169-mochiko-context.corpus --out panel16.jsonl.gz` from the research branch with the Marin base revision available to Git. The decompressed SHA-256 is `2ed8f9a04f6a055adeafe586a88df5c48ee513e25a4758282f0424a69138bb7e`.

| Source | Targets | Selection |
| --- | ---: | --- |
| PG19 test | 64 | One deterministic passage per eligible book |
| Marin Python | 64 | One continuation per package, files in path order |
| SWE-Gym OpenHands | 64 | One substantive assistant action per resolved instance with sufficient history |
| OpenAI MRCR | 66 | 22 per needle count, intact conversations, answer over 4K away |
| Random reference lookup | 64 | Twelve digits in book text, with a second prompt containing a conflicting value |

The natural aggregate weights the first three domains equally, pooling bytes within each. Their full prompt has about 15,360 Marin tokens and the recent prompt about 3,840. Windows refer to the same raw text for both tokenizers. Encode the prompt and continuation separately to keep the target unchanged. On MRCR, supply the two examples and nonce for the query-only comparison, and score the answer body. Random lookup reports exact greedy reproduction of the target tokens. Its large per-byte signal is separate from natural data. The evaluation samples are held out from intervention training. Exposure in earlier pre-training is unknown. Document resampling measures sensitivity to this panel, excluding training-seed variation.

[Measurement source](https://github.com/marin-community/marin-logbooks/commit/26a2899f32c4c7b06b217f4056f46cd443e7ed39). The first two single-H100 jobs are `cg169-e16-d512-16-a` and `cg169-e16-q08-a`. Both use `python -m logbooks.169-mochiko-context.measure --corpus PANEL --out SCORES` with `--size d512 --stage ctx16k` and `--size 0.8B --stage qwen` respectively. The Qwen worker adds fla-core and flash-linear-attention 0.6.2. Scores are pending. The primary Qwen comparison matches active decoder parameters, about 0.49B on each side. The 9B dense reference is closer to d1536's total size.

### 2026-12-23 05:39 UTC - Separate data construction from scaling experiments

[The LCE mix project](https://github.com/marin-community/marin-logbooks/issues/162) already builds long documents, synthetic instructions, cross-repository code and short replay. Leave that pipeline and its artifacts intact. Prioritize measurements across training stages and isolate the change in attention temperature. Use existing caches read-only for targeted tests if needed.

The [standard d512 pilot](https://github.com/marin-community/marin-logbooks/commit/7b7248c448244570de05bb706d5f9bd780fdff97), `cg169-tr512-base-a`, failed in coordinator secret initialization before training. Arguments were `--version 2026.12.23 --size d512 --updates 256 --at-update 32 --at-update 128 --run`. The original Harrier store has also moved. Do not interpret a successful dry run as evidence of readable training data.
