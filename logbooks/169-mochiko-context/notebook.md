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
