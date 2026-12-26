---
title: "Where do Mochi and Qwen use distant context?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/182"
related_issues: ["marin-community/marin-logbooks#169"]
research_branch: "codex/182-mochi-longppl"
marin_base_revision: "89f85850977656e822aa7c4cc4d9d006f56ba62e"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Where do Mochi and Qwen use distant context?

[Coordinating issue](https://github.com/marin-community/marin-logbooks/issues/182)

## 26 December 2026 — Comparison plan

Start from the [Mochiko study](https://github.com/marin-community/marin-logbooks/commit/c8c5552d724900696b82387df945fdf2492cb48b), which includes the saved-model loaders, score format, and data checks used below. No new training. Use the same 96 book excerpts and 63 code projects as the earlier 159-document panel. The projects include one overlap with the training audit. Treat uncertainty as conditional on training and report sensitivity to that project.

Use the pretrained Mochi 535B-A23B model at step 393491 and Qwen3.5-35B-A3B-Base at 0f0813072d2358973511097385626f21fcb6d422. For each, select tokens with full negative log probability below two nats and local minus full loss above two nats, following the [LongPPL scaling study](https://arxiv.org/pdf/2610.29352#page=4). Use the existing 4K suffix, then 64K, paired against the entire prompt through 262K. This adapts the local context protocol. Restrict comparisons to identical token spans in target bytes. Report the counts lost to segmentation. Selectors are fixed across all smaller models. Each selector's own performance on its own selections is descriptive.

Estimate agreement, reasons for disagreement and the log LongPPL change from the 65K parent to the final four-save average on each group. The main contrast is Qwen-only change minus Mochi-only change in full loss, so positive means less improvement on Qwen-only. Average book and code measurements equally. Resample documents within domain, paired across models and conditions. Report valid draws and support. Test the result separately on each source and inspect contribution per byte of the entire target. A common tokenizer or shared training data could favor Mochi.

For the scaling test, transfer the average parent-to-endpoint change at D768, D1024 and D1536 to the D2048 parent. Repeat from D2048 update 512 and 1024, interpolating donor levels in log steps at the same fraction of their budgets. Compare with holding, and at the last origin with a line fit to log steps at 256, 512 and 1024. Score absolute errors in nats at 1833, alongside all aligned tokens. D2048 aggregate scores were known before this test. The split by the two selectors was unseen. Compare using only the smaller-width results before computing D2048 endpoint statistics for that split.

### Inputs and execution

All corpus and score objects use the regional store for the original run. The Qwen scores and the D2048 time series already include per-token losses. The smaller widths need the exact same forward passes again with per-token output. Use `measure` at the parent and `temporal_mean` at the other updates, in `logbooks.169-mochiko-context`, with `--stage ctx262k --qk 1.48 --log-scale 16384 .20 1 --batch-tokens 16384 --token-losses --conditions 4k 64k full`. Run books and code separately. Check against the archived counts, hashes, checkpoint identity and losses. Each job uses one H100. Retain the original artifact names in the input record.

| Width | Direct 65K step | 262K updates at the end of each mean |
| --- | ---: | --- |
| D768 | 11676 | 16, 32, 64, 95 |
| D1024 | 31064 | 16, 32, 64, 128, 254 |
| D1536 | 92431 | 32, 64, 128, 256, 512, 754 |
| D2048 | 224884 | 64, 128, 256, 512, 1024, 1833 |

### 14:36 UTC — Run the two selectors

[Mochi's pre-SFT checkpoint selection](https://github.com/marin-community/marin-logbooks/issues/37#issuecomment-6751602983) identifies step 393491. Confirmed the permanent save and OCDBT manifest, including the FP32 embedding shape 128256 × 6144. Run `uv run --no-sync python -m logbooks.182-mochi-longppl.launch --attempt 1 --gpus 32 --submit` on the committed snapshot. This uses the native query and position scaling, CP4, eight four-GPU workers on the same GB200 fabric, and the existing Grug weight loader. Verify a single document at all three lengths before the full panels. A synthetic four-device CPU case compares sharded predictor losses against a dense causal reference. This leaves multi-host restore and GPU kernels to verify.

The smaller-width runs use [the initial archive](https://github.com/marin-community/marin-logbooks/commit/dcfff92718cff28bc640ab175eb221a6f136aa16). Each scores one source and checkpoint on the exact input paths in `launch.py`. For each short length use `paired --condition 4k --panel book BOOKS QWEN_B MOCHI_B --panel code CODE QWEN_C MOCHI_C --candidate parent BASE_B BASE_C --candidate final END_B END_C` and repeat for 64k. Four CPU tests cover exact matching, subset contributions and paired differences.

### 14:46 UTC — Freeze the transfer rule

The [32-device scorer](https://github.com/marin-community/marin-logbooks/commit/8ac7e1ad226c3b117d3ac141eb240dd927693d72) restored the checkpoint. The one-document check produced 0.7203, 0.7011 and 0.6888 bits per byte. Both corpora are still in progress. All 36 smaller evaluations queued behind full H100 occupancy. Try GB200 with the same code and one GPU per job. Check identity and loss agreement with previous runs.

Use `uv run --no-sync python -m logbooks.182-mochi-longppl.forecast --archive ARCHIVE --scores SCORES --books BOOKS.gz --code CODE.gz --attempt 1 --condition 4k` and repeat for 64k. ARCHIVE contains the original #169 Qwen and D2048 score objects. SCORES holds the smaller models and Mochi. The first pass omits D2048 update 1833. Save point forecasts, then add `--verify` to open the last checkpoint. Repeat with `--exclude-overlap` to drop the audited project. The log-line control fits a least-squares line to the last three pilot points. All reported intervals resample documents only.
