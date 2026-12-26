---
title: "Where do Mochi and Qwen use distant context?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/182"
related_issues: ["marin-community/marin-logbooks#169"]
research_branch: "codex/182-mochi-longppl"
marin_base_revision: "89f85850977656e822aa7c4cc4d9d006f56ba62e"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: complete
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

### 14:52 UTC — Two models on the same continuations

The [Mochi pass and paired analysis](https://github.com/marin-community/marin-logbooks/commit/8ac7e1ad226c3b117d3ac141eb240dd927693d72) finished for all 96 books and 63 projects. Run the paired command above with Qwen score filenames `cg169-{crossbooks,project}262-q35-tok.jsonl`, Mochi `lp182-mochi-1-{b,c}.jsonl`, and D2048 parent, update 1024 and Qwen3.5-2B-Base as candidates. The corresponding #169 suffixes are `d2048-65dir-a`, `d2048-262x16dirmean-u1024-a` and `q2b-tok`. Both models see the same text. Their token counts and effective local lengths may differ. We aligned 35,204 tokens covering 145,776 of 154,015 target bytes (94.6%). Each loss below pools tokens within source, then averages the two sources equally. Counts sum across sources.

| 4K selection | Tokens | Books / projects with picks | Qwen 4K → full (nats) | Mochi 4K → full (nats) |
| --- | ---: | ---: | ---: | ---: |
| Both | 247 | 26 / 8 | 5.53 → 0.27 | 4.44 → 0.22 |
| Qwen only | 422 | 61 / 22 | 4.38 → 0.42 | 0.95 → 0.37 |
| Mochi only | 102 | 31 / 6 | 3.66 → 1.97 | 3.94 → 0.53 |
| Neither | 34,433 | 96 / 63 | 1.25 → 1.20 | 0.77 → 0.74 |

At 4K, 131 of 800 Qwen and 104 of 453 Mochi picks lacked a matching token. Among matches the two selectors agree on 247 of 771 union tokens (32.0% pooled, 29.1% equally weighted by source, 95% document interval 18.4–36.9%). At 64K the counts are 112 both, 160 Qwen only and 67 Mochi only. Unmatched picks account for 61 of 333 and 53 of 232 respectively.

On Qwen-only picks, Mochi cleared the full-loss cutoff but fell short of the gain threshold on 389/422 tokens (258/287 books, 131/135 code). The same explanation applies to Qwen on just 42/102 Mochi-only picks. The difference is strongest in books. Qwen ends at 3.40 nats on those 89 book tokens versus Mochi's 0.76. Code has only 13 such tokens on six projects and ends at 0.55 versus 0.31. At 64K the analogous counts for missing just the gain threshold are 139/160 and 28/67.

Across all target bytes the 4K-to-full gain is 0.0507 BPB for Qwen and 0.0273 for Mochi. Full loss is 0.4308 versus 0.2730 BPB. The smaller Qwen 2B has the largest gain (0.0693) and highest full loss (0.5439) of the three. The matched Qwen-only part contributes 0.0127 BPB of the 0.0234 gain difference but only 0.00016 of the 0.15779 full-loss difference. Tokens selected by neither contribute 0.14955 BPB of that full-loss difference. These are descriptive differences on selected subsets, confounded by model size, data and local prediction. The next analysis adds paired intervals for these gaps.

The D768 parent GB200 pilot reproduced the original code inputs and checkpoint. Mean document BPB differed by at most 0.000131 across the three settings, with individual differences up to 0.00173. Moved the other still-queued jobs to GB200 batch priority. Cross-hardware rescoring adds numerical uncertainty.

### 14:55 UTC — Check dependence on the 4K baseline

In the [paired comparison](https://github.com/marin-community/marin-logbooks/commit/f5ef54aca69ab13dfa61e4ed1589e213ae52565f), the 95% document interval for Qwen minus Mochi full BPB is [0.133, 0.185]. For gain it is [0.0176, 0.0301] from 4K and [0.0040, 0.0091] from 64K. On Qwen-only selections, the difference in full loss is 0.051 nats [−0.030, 0.139] at 4K and 0.017 [−0.086, 0.132] at 64K. On Mochi-only selections it is 1.439 [1.081, 1.802] and 1.505 [1.144, 1.945].

The 4K BPB distribution has a near-zero tail. At <0.05 BPB, counts are 10/96 books and 31/63 projects for Mochi versus 0/96 and 15/63 for Qwen. This could reflect familiar text, repeated code or other predictability. The observations alone cannot establish training overlap. The following checks are exploratory. Run `sensitivity SOURCE QWEN MOCHI` separately for book and code. Exclude continuations with either 4K loss below 0.05, then separately compare only documents within 0.1 BPB at 4K. Conditioning on the local score changes the population and can induce regression to the mean.

### Exploratory local difficulty check

Using [the fixed filters](https://github.com/marin-community/marin-logbooks/commit/bdcc63d419e96b67e06fe497dbf159f2337a3c94) leaves a positive Qwen gain advantage on each source. Here gaps are Qwen minus Mochi BPB. Positive full gap favors Mochi, positive gain gap favors Qwen. Each interval resamples the retained documents.

| Source and 4K filter | Documents | Local gap | Full gap | Gain gap [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Books, all | 96 | 0.2780 | 0.2500 | 0.0280 [0.0215, 0.0363] |
| Both ≥0.05 BPB | 86 | 0.2256 | 0.1967 | 0.0289 [0.0216, 0.0383] |
| Within 0.1 BPB | 17 | 0.0850 | 0.0694 | 0.0156 [0.0071, 0.0250] |
| Code, all | 63 | 0.0844 | 0.0656 | 0.0188 [0.0098, 0.0298] |
| Both ≥0.05 BPB | 32 | 0.0996 | 0.0630 | 0.0366 [0.0193, 0.0569] |
| Within 0.1 BPB | 39 | 0.0272 | 0.0188 | 0.0083 [0.0030, 0.0146] |

Removing nearly predictable targets does not erase the pattern. Narrowing the starting difference roughly halves the gain gap. Even in that subset the starting losses differ. This does not identify an intrinsic retrieval advantage.

### Frozen predictions for D2048 update 1833

Use the [forecast source](https://github.com/marin-community/marin-logbooks/commit/c4a66d639da6fefd5baee87a58c3bb715888cd68) on the [analysis revision](https://github.com/marin-community/marin-logbooks/commit/9357f6e1d53994525e89cee99d434facbe90b892) without the verification flag. All three smaller endpoints were checked separately. Qwen-only minus Mochi-only full loss changes were +0.056, −0.086 and +0.028 nats. Each 95% paired interval included zero. Their average is near zero. The transfer rule predicts similar changes on the two groups from the D2048 parent. This forecasts the newly defined split only. The earlier study already examined the aggregate endpoint.

Each cell gives a predicted full loss in nats per matched token. The three transfers start at the parent, 512 and 1024. The last two columns hold the last value or extrapolate a line in log steps from 256 through 1024.

| Suffix | Selection | From parent | From 512 | From 1024 | Hold 1024 | Log line |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4K | both | 0.5005 | 0.5257 | 0.5571 | 0.5852 | 0.5846 |
| 4K | qwen only | 0.9563 | 0.9336 | 0.9464 | 0.9677 | 0.9600 |
| 4K | mochi only | 1.7332 | 1.7132 | 1.7340 | 1.7482 | 1.7355 |
| 4K | qwen selected | 0.7909 | 0.7799 | 0.7979 | 0.8215 | 0.8159 |
| 4K | mochi selected | 0.8766 | 0.8896 | 0.9179 | 0.9422 | 0.9384 |
| 4K | union | 0.9442 | 0.9303 | 0.9478 | 0.9704 | 0.9638 |
| 4K | aligned | 1.2764 | 1.2794 | 1.2798 | 1.2826 | 1.2811 |
| 64K | both | 0.6348 | 0.6660 | 0.7049 | 0.7492 | 0.7460 |
| 64K | qwen only | 1.2461 | 1.2128 | 1.2227 | 1.2573 | 1.2314 |
| 64K | mochi only | 2.0389 | 2.0376 | 2.0744 | 2.0848 | 2.0809 |
| 64K | qwen selected | 0.9900 | 0.9833 | 1.0050 | 1.0439 | 1.0274 |
| 64K | mochi selected | 1.1731 | 1.1871 | 1.2213 | 1.2526 | 1.2480 |
| 64K | union | 1.2104 | 1.2006 | 1.2220 | 1.2552 | 1.2405 |
| 64K | aligned | 1.2764 | 1.2794 | 1.2798 | 1.2826 | 1.2811 |

SHA256 of the complete pre-verification analyses including the gain forecasts and document intervals

- 4K `d0d75f670f8fe642bcdf9a12490c329c560215eef30332361e281cb04a725313`
- 64K `1fe36a1abac5f369be0cd46c5c9c5e7030327ad975b768be8f3225bdbfe21140`

### Results at D2048 update 1833

**Decision.** Keep both selectors for diagnosis. Report full loss, local loss and their difference together. There is no reliable evidence that the extension learns the Qwen-only subset more slowly. The late forecasts are useful on this panel. There is insufficient evidence to rank new recipes by transferring these curves.

We [recorded forecasts](https://github.com/marin-community/marin-logbooks/commit/f4a7e964188e29efd1c954d7a75026fa1cf07d93) before opening the D2048 endpoint by selector. Adding `--verify` reproduced all forecasts and interval endpoints to within 1e-10. The 4K results follow. LongPPL is exp(mean full loss in nats) on each fixed subset. Each domain has half the weight.

| Matched tokens | LongPPL parent → final | Full loss change, nats [95%] | Predicted from 1024 | Actual loss |
| --- | ---: | ---: | ---: | ---: |
| Both | 1.896 → 1.766 | −0.071 [−0.174, −0.017] | 0.5571 | 0.5690 |
| Qwen only | 2.827 → 2.600 | −0.083 [−0.133, −0.040] | 0.9464 | 0.9557 |
| Mochi only | 6.143 → 5.639 | −0.086 [−0.170, −0.018] | 1.7340 | 1.7297 |
| All Qwen picks | 2.432 → 2.243 | −0.081 [−0.124, −0.047] | 0.7979 | 0.8078 |
| All Mochi picks | 2.717 → 2.523 | −0.074 [−0.150, −0.028] | 0.9179 | 0.9256 |
| Either | 2.821 → 2.602 | −0.081 [−0.122, −0.049] | 0.9478 | 0.9562 |
| All aligned | 3.641 → 3.597 | −0.012 [−0.015, −0.009] | 1.2798 | 1.2802 |

Qwen-only minus Mochi-only change is +0.002 nats [−0.086, 0.096] with 3,991 of 4,000 valid draws. Books give −0.002 [−0.159, 0.148] and code +0.006 [−0.075, 0.118]. At 64K the estimate is −0.102 [−0.246, 0.040], with 3,980 valid draws. Actual losses there are 0.7145 both, 1.2292 Qwen only, 2.0628 Mochi only, 1.0125 Qwen selected, 1.2247 Mochi selected and 1.2267 either. Adding `--exclude-overlap` removes one project and leaves both contrast estimates unchanged. The 4K all-byte gain gap moves from 0.0234 to 0.0235. Shared pretraining exposure remains unknown.

The 771 tokens selected by either model at 4K comprise 2.2% of aligned tokens. They account for 0.000681 of the 0.004598 BPB decline across all bytes (15%). Full loss fell much faster on those tokens, but most of the aggregate improvement came from elsewhere.

#### How much did the forecasts help?

These are descriptive mean absolute errors in nats per token. Give equal weight to the three disjoint selected groups (both, Qwen only, Mochi only). The first number transfers changes from the smaller widths, the second holds the latest D2048 measurement. The line fits D2048 updates 256, 512 and 1024 against log steps.

| Target | Parent transfer / hold | 512 transfer / hold | 1024 transfer / hold | Log line |
| --- | ---: | ---: | ---: | ---: |
| 4K selection, full loss | 0.0242 / 0.0800 | 0.0273 / 0.0141 | 0.0085 / 0.0156 | 0.0086 |
| 64K selection, full loss | 0.0401 / 0.0895 | 0.0300 / 0.0270 | 0.0092 / 0.0283 | 0.0173 |
| 4K selection, gain | 0.0242 / 0.0777 | 0.0226 / 0.0322 | 0.0244 / 0.0225 | 0.0269 |
| 64K selection, gain | 0.0505 / 0.1013 | 0.0196 / 0.0362 | 0.0152 / 0.0352 | 0.0168 |

From the parent, the transfer misses Qwen-only and Mochi-only full loss at 4K by only 0.0006 and 0.0035. That precision is fragile. The three smaller models differ sharply and the same method misses the shared group by 0.0685. D1536 improves by 0.388 nats there versus 0.071 at D2048. At 512 the transfer loses to holding for full loss at both distances. At 1024 it beats holding for full loss on all six groups, but each paired 95% interval for the difference in absolute errors includes zero. On all aligned tokens at 1024 the absolute error for full loss is 0.0004 versus 0.0024 holding. The corresponding 4K gain errors are 0.0010 versus 0.0006. This is one width, recipe and training history. The bootstrap represents document sampling, with no estimate of run variance.

#### Execution and reproducibility

All 37 evaluations completed. The original 36 single-H100 requests were withdrawn while queued and replaced one for one with single-GB200 batch jobs using the same inputs. Mochi used 32 GB200s. Run the commands above from [this source snapshot](https://github.com/marin-community/marin-logbooks/tree/9357f6e1d53994525e89cee99d434facbe90b892/logbooks/182-mochi-longppl) in the Marin uv environment. For the comparison figure run `uv run --no-sync python -m logbooks.182-mochi-longppl.figure VERIFIED_4K.json mochi-qwen.png`.

The regional score prefix is `PREFIX/experiments/lp182/scores/` with PREFIX defined in `launch.py`. It contains `lp182-mochi-1-{b,c}.jsonl` and `lp182-d{width}-u{update}-{b,c}.jsonl`. The prior inputs use `PREFIX/experiments/cg169/` and the pinned corpus names in `launch.py`. They require authorized storage access. Checked 9,063 rows for token sums and matched archived corpus, checkpoint, prompt and target identities. Against #169, the largest absolute change in mean document BPB within any rescored source, checkpoint and condition was 0.000221. The largest individual change was 0.00554. No fresh training or GPU work remains.

### 26 December 2026 — Can the two fixed selectors predict which training recipe wins?

Continue the [selector study](https://github.com/marin-community/marin-logbooks/commit/bd71e5bb0881b576d8ea28d9642ba1f16319610a) with the five matched treatments defined in [progress_recipes.py](https://github.com/marin-community/marin-logbooks/blob/bd71e5bb0881b576d8ea28d9642ba1f16319610a/logbooks/169-mochiko-context/progress_recipes.py). Use the same Mochi and Qwen scores and byte alignment, without tuning the selector. The extension budget scales with width. Compare at approximately 7% of each budget (7, 18, 53 and 128 updates). This tests cross-width recipe choice at a common training fraction. It cannot identify the best recipe at 1833 updates.

Use ordinary 16× long sampling odds, 8×, 32×, and ordinary with 1.5× or 2× global attention learning rate. Start at the same direct 65K checkpoint within each width and measure a four-save average. Reuse the fifteen smaller runs and the ordinary D2048 control. Only the other four D2048 pilots need training. The smaller runs' aggregate losses were previously examined in #169. No alternative D2048 endpoint exists for this recipe grid. Use the published recipe and checkpoint IDs, keeping training separate from blinded evaluation.

**Primary prediction.** On the 4K union, compute each arm's full loss change in nats from ordinary within each width, then average the three effects. Weight books and code equally. Rank by lowest predicted loss, with ordinary included at zero and first in ties. Compare the ranking and regret to ordinary, copying D1536, selecting by full BPB, and selecting by context gain in BPB. Report the cost to aggregate local and full BPB. Also check 64K selection, intersections, one-sided groups, individual sources and dropping the audit overlap. Repeat the entire paired comparison on 4000 document bootstrap draws. Report point winner, sign agreement, uncertainty and regret even if results are indistinguishable. Freeze the prediction before analyzing the alternative D2048 scores. No adaptive retraining. One shuffle per arm limits claims about small effects.

**Commands.** From the archived Marin tree use `python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size d2048 --phase 262k --updates 128 --at-update 16 --at-update 32 --at-update 64 --long-weight 8 --wandb-mode offline --accelerator GB200 --from-direct-65k --attention inherit --run`. Repeat for 32, and twice at 16 with `--global-attention-lr-multiplier` 1.5 or 2. Use one 64 GB200 training group at a time, 536,870,912 tokens each. The 8× dry run reproduced the registered ID and parent, with saves at 224900, 224916, 224948 and 225012.

Use the same `temporal_mean` options above on each cohort, checkpointing at the four offsets in WINDOWS added to the direct 65K steps above. Score books and code separately on one GPU at batch priority. Save score files under `PREFIX/experiments/lp182/recipes/lp182-r-d{width}-{arm}-{b,c}.jsonl`. All training and scoring code is unchanged from [the previous snapshot](https://github.com/marin-community/marin-logbooks/tree/bd71e5bb0881b576d8ea28d9642ba1f16319610a/logbooks/169-mochiko-context).

### Correction before any selector effects were measured

The #169 cleanup inventory included the pre-deletion list. The deletion plan removed the first three saves of every smaller matched pilot. The original 30 smaller score jobs stopped before measurement with missing checkpoints. Verified metadata and OCDBT manifests for all 15 smaller final saves and the D2048 ordinary save against storage directly. Use the final single checkpoint consistently at all four widths for the primary analysis, with identical prediction and ranking rules. Replace `temporal_mean` by `measure`, omit `--steps`, use the last step in each window, and save files with `lp182-raw-` in place of `lp182-r-`. Keep the D2048 four-save means as a secondary check of whether the training choice is sensitive to averaging. No changes to training or the fixed selectors. The archived #169 score files allow a smaller-width comparison of raw versus mean aggregate loss. They do not contain the per-token outputs required by this experiment.

### Forecast and verification procedure

The training and evaluation jobs use [the registered source](https://github.com/marin-community/marin-logbooks/commit/432a2df1a9db2b977eadb997c35ed39598a07adb) with the [final-checkpoint correction](https://github.com/marin-community/marin-logbooks/commit/9e0a30e213188cbcc7a85da5279dc5effe012d41). Training uses the CPU Iris driver with the same XLA shard autotuning setting as the ordinary 128-update control. The output folder names retain the #169 pilot IDs to match the archived training code. The #182 job names end with the arm in progress_recipes.py. The four training drivers are sequential and the evaluations run at batch priority. No changes to the 65K parent.

Run `uv run --no-sync python -m logbooks.182-mochi-longppl.recipes --archive ARCHIVE --selectors SELECTORS --scores RECIPES --books BOOKS.gz --code CODE.gz --condition 4k` and repeat with 64k. Use the Qwen and Mochi files from the first experiment and the score filenames above. Omitting `--verify` opens only the smaller pilots and the ordinary D2048 final checkpoint. Compare against `--verify raw` on the full grid. Repeat with `--exclude-overlap` and separately with `--verify mean`, keeping the smaller inputs fixed. The latter estimates whether a decision made with single-save pilots also works after averaging the recipient. Project resampling is joint across widths and arms. Regret is the selected arm's loss minus the lowest observed loss. The best arm on this panel is chosen from noisy estimates. Bootstrap winner frequencies reflect document variation only.

### 15:55 UTC — Frozen D2048 recipe forecast

Ran the [blinded analysis](https://github.com/marin-community/marin-logbooks/commit/d83811ee7930342877ee0779914dcd1c880362c6) on the 30 smaller single-save panels and the two ordinary D2048 single-save panels. No alternative D2048 scores were loaded. All seven checks passed. Values below are changes in mean full loss (nats per token in the union) versus the ordinary 16× sampling rate and unmodified optimizer. Lower is better.

| Arm | D768 | D1024 | D1536 | Predicted D2048 [95%] | 4K forecast level | 64K forecast level |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 | 0 | 1.0018 | 1.3076 |
| 8× odds | −0.0080 | −0.0274 | +0.0384 | +0.00098 [−0.01555, 0.01821] | 1.0027 | 1.3217 |
| 32× odds | −0.0031 | −0.0012 | +0.0533 | +0.01632 [0.00265, 0.03182] | 1.0181 | 1.3261 |
| 1.5× global rate | +0.0005 | +0.0061 | −0.0022 | +0.00146 [−0.00136, 0.00585] | 1.0032 | 1.3075 |
| 2× global rate | −0.0014 | −0.0001 | −0.0006 | −0.00069 [−0.00417, 0.00434] | 1.0011 | 1.3065 |

**Choice before verification.** Choose 2× global rate under the registered rule. The 4K order is 2× rate, ordinary, 8× odds, 1.5× rate, 32× odds. The 64K selection also favors 2× rate. Transferred full BPB and both transferred gain BPBs choose the same optimizer change. Copying D1536 alone selects 1.5×. The predicted 4K advantage over ordinary is only 0.07% in LongPPL. The bootstrap selects 8× sampling in 41.3% of draws and 2× rate in 36.9%. This instability and disagreement between widths are material. The intervals here describe resampling the donor documents, without training or extrapolation uncertainty.

The 8× pilot had reached its last save by the freeze. The code held its scores out. The two blinded SHA256 digests are `a7838c0a2d262d5ecd1c78d84e619dd54488362c166ca65ee798b9a2c75fea55` (4K) and `17e4cf243685ed3770661374f6e5b26458486a437bd3313f9f68c425cc0d8c9a` (64K).

### 16:49 UTC — Both sampling pilots have finished

The [frozen ranking](https://github.com/marin-community/marin-logbooks/commit/c6bf0690940d88190556d9adc0e93bfa9a732db6) put 32× sampling last. On the same 4K union at D2048 the raw 32× checkpoint scores 0.00591 nats lower than ordinary [−0.02153, 0.00864]. The expected change was +0.01632. Book losses rise 0.00258 nats and code losses fall 0.01440. The 8× change was −0.00189 [−0.02184, 0.01783] against +0.00098 predicted. These are the paired results using `paired --candidate ordinary ... --candidate odds32 ...` and likewise for odds8. Both intervals include zero. D1536 reversed the smaller widths' sampling effects, and the sign flipped back at D2048. Keep the registered ranking and both learning-rate checks unchanged.

### Averaging and retention

After each recipe's training succeeds, evaluate the last checkpoint and the four-save average independently on both sources. Require valid matching score files in storage, matching checkpoint metadata digests, and terminal success of the four evaluations. Then remove the three intermediate checkpoints and verify the retained endpoint's object inventory. The four final saves remain available for follow-up. Reproducing the averages from weights will require retraining. Use their stored per-token scores for reanalysis.

Plot the primary verification with `uv run --no-sync python -m logbooks.182-mochi-longppl.recipe_figure RAW_4K.json recipe-comparison.png`. Each change is relative to the ordinary run at that width. The bootstrap covers document variation conditional on the runs.

### D2048 recipe verification

**Keep the 16× baseline.** The [frozen transfer rule](https://github.com/marin-community/marin-logbooks/commit/c6bf0690940d88190556d9adc0e93bfa9a732db6) forecast 2× global attention learning rate first and 32× long sampling odds last. The lowest observed loss came from 32× odds on both the 4K and 64K selections. None of the four changes was distinguishable from zero on the primary panel. The data do not justify switching recipes.

The primary result uses the 771 tokens selected by at least one model at 4K, matched exactly across tokenizers. Compare final checkpoints after 7, 18, 53 and 128 extension updates. Changes from ordinary are in nats per selected token. Lower is better. Intervals are paired 95% document bootstrap intervals. Both sources receive equal weight. Forecasts and intervals matched the blinded run to within 1e−10.

| Recipe | Forecast | Measured [95%] | Books | Code | Fraction ranked first across draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 | 0 | 1.9% |
| 8× odds | +0.00098 | −0.00189 [−0.02184, 0.01783] | −0.00348 | −0.00030 | 15.3% |
| 32× odds | +0.01632 | −0.00591 [−0.02153, 0.00864] | +0.00258 | −0.01440 | 42.7% |
| 1.5× rate | +0.00146 | −0.00481 [−0.01218, 0.00367] | −0.00481 | −0.00481 | 31.4% |
| 2× rate | −0.00069 | −0.00269 [−0.01067, 0.00733] | −0.01025 | +0.00487 | 8.7% |

The selected 2× rate came third. Its gap to 32× odds was 0.00322 nats [−0.01342, 0.02204]. Choosing by transferred full BPB or context gain also picked 2× rate. Copying D1536 would have picked 1.5× rate, 0.00110 nats behind the best observed loss. Keeping ordinary costs 0.00591 nats against that same estimate. Choosing the best observed arm after the fact biases these shortfalls upward.

| Mean absolute effect error across four alternatives | 4K selection | 64K selection |
| --- | ---: | ---: |
| Three-width average | 0.00834 | 0.01569 |
| D1536 alone | 0.02604 | 0.04602 |
| Predict no change | 0.00382 | 0.00789 |

The average got 1/4 directions right at 4K and 2/4 at 64K. D1536 alone got 2/4 and 1/4. At 4K, 32× odds improved selected-token loss by 0.0031 and 0.0012 at D768 and D1024. Its 0.0533 regression at D1536 dominated the forecast. The effect reversed again at D2048. Copying the nearest width made that error worse.

#### Robustness

| Recipe | Full BPB change | 4K BPB change | 4K gain change | Raw 64K union | Averaged 4K union | Averaged 64K union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8× odds | −0.000196 | −0.000335 | −0.000139 | −0.00504 | +0.00281 | +0.00837 |
| 32× odds | −0.000154 | +0.000071 | +0.000225 | −0.01772 | −0.00075 | +0.00338 |
| 1.5× rate | −0.000048 | −0.000113 | −0.000066 | −0.00493 | +0.00039 | +0.00902 |
| 2× rate | −0.000097 | −0.000082 | +0.000015 | −0.00386 | +0.00025 | +0.01248 |

The first three columns use all bytes at the last save. Positive gain means greater improvement from extra history. The last three columns use nats per selected token from the indicated suffix. The 32× point advantage shrank from 0.59% lower LongPPL to 0.075% when averaging the four D2048 saves. The ordinary average scored best at 64K. Removing the project flagged for overlap left the primary point estimates unchanged.

At 4K, 32× changes full loss by −0.01393 on shared selections, −0.00763 on Qwen-only and +0.01453 on Mochi-only. The 1.5× rate improved each group's point estimate slightly. One shuffle and few documents with Mochi-only tokens limit interpretation. On raw full BPB, 8× ranked first and every paired 95% interval crossed zero. Rescoring the raw D2048 control versus #169 moved full BPB by +0.000053 on books and −0.000012 on code. Differences on this scale call for repeated scoring and independent training seeds before selecting a winner. This pilot tests recipe effects early in extension. There is no measured full-budget speedup or reliable basis for extrapolating a winner to 1,833 updates.

#### Cost and cleanup

All four 64-GB200 training runs and 50 score jobs succeeded on the corrected grid. There were 30 failed reads of removed intermediate saves before the correction. For 8×, 32×, 1.5× and 2× respectively the training workers' Iris job durations were 1594, 1603, 1648 and 1614 seconds (roughly 115 GB200 hours combined, excluding evaluation). Each run used 536,870,912 tokens. The ordinary control was reused. Scores from all 50 files passed the row and token-sum checks. All 34 rescored reference files matched archived identities and target counts. The largest source-by-condition aggregate BPB change versus the prior archive was 0.000292.

After verifying the four evaluations for each new recipe against the stored score files and the original metadata digests, removed steps 224900, 224916 and 224948 of those four runs. Deleted 15,711 objects totaling 3,355,364,748,878 bytes. All objects in the four retained final checkpoints at step 225012 matched their original sizes and ETags, totaling 1,118,456,521,539 bytes. Shared parents, previous control runs and the score files were untouched. No GPU work remains.
