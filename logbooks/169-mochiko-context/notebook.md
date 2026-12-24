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

## Current decision

See [the first long d2048 decision](#2026-12-23-1722-utc---decision-after-the-first-long-d2048-run) and the later dated checks. At matched training budgets most of the d2048 improvement comes from extra inference. The longer-budget tests separately measure how much more training helps.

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

### 2026-12-23 05:44 UTC - Compare the first extension to the starting model

[Source 26a2899](https://github.com/marin-community/marin-logbooks/commit/26a2899f32c4c7b06b217f4056f46cd443e7ed39), one US-EAST-02A H100 per checkpoint. The d512 runs `cg169-e16-d512-4-a` and `cg169-e16-d512-16-a` used the same panel and command above with `--stage ctx4k` (step 3930) and `--stage ctx16k` (step 5083). Both succeeded with 1,096 distinct scores. Use `uv run python -m logbooks.169-mochiko-context.analysis AFTER --reference BEFORE --corpus panel16.jsonl.gz --conditions 4k` from [9836d10](https://github.com/marin-community/marin-logbooks/commit/9836d10a400d85d5de699025af286f92c39e0749). The check pairs every prompt hash, target hash and byte count. The 95% intervals use 4,000 bootstrap draws of documents, paired across all conditions and checkpoints.

| Gain in BPB | 4K checkpoint | 16K checkpoint | Change [95% interval] |
| --- | ---: | ---: | ---: |
| Natural | 0.00316 | 0.02579 | +0.02264 [0.01956, 0.02595] |
| Books | −0.00272 | 0.00898 | +0.01170 [0.00900, 0.01482] |
| Code | 0.00890 | 0.04372 | +0.03483 [0.02884, 0.04070] |
| Actions | 0.00330 | 0.02467 | +0.02138 [0.01521, 0.02940] |
| MRCR | 0.33322 | 0.57555 | +0.24233 [0.21454, 0.27398] |
| Lookup | 0.88926 | 2.19786 | +1.30860 [1.18553, 1.42179] |

Average natural short BPB improved from 0.75541 to 0.74218 and full BPB from 0.75225 to 0.71639. Greedy lookup rose from 9/64 to 37/64. At step 5083 the 4K-only and conflicting-value controls both scored 0/64. MRCR rewards copying after the model has seen some correct answer tokens. It cannot establish free generation accuracy.

The full recipe changes 1,153 updates of training and QK scale (1.30 to 1.48). Measure the original weights at 1.48 to separate their effects. The Qwen job `cg169-e16-q08-a` failed while creating the Triton cache. `cg169-e16-q08-b` sets a writable cache under /tmp. No scores from failed jobs enter comparisons.

A [separate d2048 branch](https://github.com/marin-community/marin/commit/f37fbcfec5) now has a 4K checkpoint at step 220788 and an ongoing 16K run. Hold out its extension outcomes as an additional prospective check. It uses a sample of the original store. Include that difference when interpreting transfer.

### 2026-12-23 05:56 UTC - Freeze two larger-rung predictions before measuring extension checkpoints

The 16K natural gain after 16K training was 0.02579, 0.02333 and 0.02558 BPB on d512, d768 and d1024. The unextended larger models lost 0.02907 BPB (d1536) and 0.07071 (d2048) when given long prompts. I expect that loss to be largely recoverable. **Primary forecast** fits post-extension gain to an intercept and log active non-embedding parameters and subtracts each measured starting gain to predict improvement. Compare its absolute error to carrying forward d1024's post-extension gain. **Alternative** extrapolates the raw change from 4K directly. We observed the large models' initial losses before choosing this comparison. We have neither scored nor inspected any d1536 or d2048 post-extension targets.

[Forecast source](https://github.com/marin-community/marin-logbooks/commit/e2aac222f6b3e6c9c9fd4d47c2550fa5e3527fd5). Run `uv run python -m logbooks.169-mochiko-context.forecast --target d1536 --corpus panel16.jsonl.gz --pair BASE512 POST512 --pair BASE768 POST768 --pair BASE1024 POST1024`, and repeat for d2048. Fit each stage separately. To audit, append the held-out pair and `--verify`. The intervals below resample documents, sharing draws across all widths. They omit training variation and extrapolation error. As a rough check, a two-width fit missed d1024's 16K natural gain by −0.00452 and MRCR by +0.00020 BPB. With only three training widths, a reliable model-error interval is unavailable.

| Target | Trained to | Natural gain [95% panel interval] | Implied improvement | Direct change fit | MRCR gain [95% panel interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| d1536 | 16K | 0.02462 [0.01856, 0.03133] | 0.05369 | 0.03090 | 0.41338 [0.37434, 0.45552] |
| d1536 | 65K | 0.02401 [0.01808, 0.03061] | 0.05308 | 0.03029 | 0.40158 [0.36342, 0.44325] |
| d1536 | 262K | 0.02294 [0.01697, 0.02937] | 0.05201 | 0.02922 | 0.40251 [0.36454, 0.44320] |
| d2048 | 16K | 0.02451 [0.01832, 0.03101] | 0.09522 | 0.03327 | 0.36746 [0.33272, 0.40332] |
| d2048 | 65K | 0.02259 [0.01664, 0.02896] | 0.09330 | 0.03135 | 0.34604 [0.31251, 0.38094] |
| d2048 | 262K | 0.02098 [0.01513, 0.02710] | 0.09169 | 0.02974 | 0.34679 [0.31374, 0.38101] |

Jobs use the prefix `cg169-e16-d{width}-{stage}-`, with stage in 4, 16, 65, 262 or 4q148 (the original weights evaluated at 1.48). The job suffix and snapshot were `a` on d512 and d768 ([26a2899](https://github.com/marin-community/marin-logbooks/commit/26a2899f32c4c7b06b217f4056f46cd443e7ed39)), `b` on d1024 ([7667dac](https://github.com/marin-community/marin-logbooks/commit/7667dac847cf1636596de2e5ce24c556af840a65)), and `a` on the d1536 and d2048 4K baselines ([2183daf](https://github.com/marin-community/marin-logbooks/commit/2183dafe2cf4f0eb1d94ef4ab5c73c40f182be9f)). All used one H100 with 16,384 batch tokens except d1024 and d1536 (32,768 batch tokens) and d2048 (four H100s). Each produced 1,096 verified scores. d1024's original one-row execution failed at KV head alignment. A two-row batch succeeded. [The singleton regression fix](https://github.com/marin-community/marin-logbooks/commit/b65aba1f2f71c0690ac25fce95920d12de207146) will cover longer sequences.

Qwen 0.8B (`cg169-e16-q08-c`) scored 0.03710 natural gain and 0.53600 full BPB. Qwen 2B (`cg169-e16-q2b-a`) scored 0.03415 and 0.47855. Both got 64/64 lookup targets, as did d1024 after the 16K phase, despite different natural-context gains. The earlier 0.8B attempt with an explicit cache also failed. [Separating the JAX imports](https://github.com/marin-community/marin-logbooks/commit/7667dac847cf1636596de2e5ce24c556af840a65) prevented jax-triton from clearing the runtime's Triton cache setting. Both references use that revision and one H100.

### 2026-12-23 06:02 UTC - Make a second forecast at a 65K evaluation window

Generate the 65K panel with the same source and `--length 65536 --count 48`. The decompressed SHA-256 is `0e41b287efcad16403609c7b61e8a3c7766617ca598dc330aaedf709d8aa31af`. Only one OpenHands instance qualifies, so pass `--sources book code lookup mrcr` to both measure and forecast. Each checkpoint contributes 967 scores covering 48 books, 31 Python packages, 48 lookups and 48 MRCR queries. This panel changes the documents and the targets. Use within-panel changes between the 4K, 8K, 16K, 32K and full prompts for comparisons by distance.

Use the log-active-parameter forecast above with the same three smaller models, changing only the evaluation panel. We still have no measurements of extended models larger than d1024. The table reports predicted 4K minus full BPB. The simple comparison carries each d1024 point forward. The two-rung backtest of the 16K-trained model on 65K code missed d1024 by +0.03169 BPB, making that particular extrapolation suspect.

| Target | Training | Books | Code | MRCR |
| --- | --- | ---: | ---: | ---: |
| d1536 | 16K | 0.00479 | 0.00139 | 0.47014 |
| d1536 | 65K | 0.01471 | 0.04231 | 0.49562 |
| d1536 | 262K | 0.01424 | 0.04252 | 0.49963 |
| d2048 | 16K | 0.00205 | −0.00377 | 0.45021 |
| d2048 | 65K | 0.01267 | 0.04390 | 0.45787 |
| d2048 | 262K | 0.01174 | 0.04302 | 0.45927 |
| Carry d1024 | 16K | 0.00905 | 0.00199 | 0.48389 |
| Carry d1024 | 65K | 0.01933 | 0.04079 | 0.54017 |
| Carry d1024 | 262K | 0.01907 | 0.04332 | 0.54212 |

The jobs `cg169-e65-d{width}-{stage}-a` use the e16 command with the source filter and 16,384 batch tokens. The d512 and d768 runs use [7667dac](https://github.com/marin-community/marin-logbooks/commit/7667dac847cf1636596de2e5ce24c556af840a65), d1024 uses [b65aba1](https://github.com/marin-community/marin-logbooks/commit/b65aba1f2f71c0690ac25fce95920d12de207146). All used one H100. `cg169-e65-q08-a` and `cg169-e65-q2b-a` failed the exact byte check for PG19 book 47068. Qwen's NFC normalization changes this book and the lookup derived from it. Disable that normalization to preserve the raw bytes. No 16K panel inputs differ under NFC.

### 2026-12-23 06:02 UTC - Predefine a finite-budget prediction and mixture test

[Training source](https://github.com/marin-community/marin-logbooks/commit/372bfb3bfdff6e2691120acafc43bdda9406b327). Run `python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size d512 --phase 16k --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --run` and repeat at weight 16. Jobs `cg169-tr512-16-x1-a` and `cg169-tr512-16-x16-a` use eight H100s each. Both restore step 3930 and its optimizer with the same schedule, shuffle the existing d2048 sample at handoff and run 1,073,741,824 tokens. The intended shares from documents over 65,536 tokens are about 22% and 66%. Tiny cells whose streams cannot support epoch slicing remain intact. No change to the shared caches or the pipeline in #162.

Fit gain after 8, 32 and 128 updates to an intercept plus the inverse square root of updates. Predict 256 updates. Compare absolute error to carrying 128 forward and extrapolating linearly in log updates. Score natural BPB as primary. Report MRCR separately and inspect short and full losses to detect spurious improvements. Experiment with other learning curves on small runs only before a second forecast at a larger width.

### 2026-12-23 06:10 UTC - Test d1536 and freeze the first budget forecast

[Measurement revision](https://github.com/marin-community/marin-logbooks/commit/128da3cdfa342f527e182532ddc2ab3027f60971). Use `cg169-e16-d1536-{16,65,262}-a` with the same panel, one H100 and 32,768 batch tokens. All three succeeded with 1,096 scores each. [Analysis revision](https://github.com/marin-community/marin-logbooks/commit/87c5b72cc4d2925560e2fb5d979f1daf518e0803) checks that each checkpoint uses the same targets, prompts and panel digest. Use the forecast verification command above. Error is prediction minus observation. Intervals on error use paired draws, which cancel much of the panel variation shared between widths.

| Training | Outcome on 16K panel | Measured BPB gain | Log-size error [95% paired interval] | Carry error |
| --- | --- | ---: | ---: | ---: |
| 16K | Natural | 0.02449 | +0.00014 [−0.00184, 0.00217] | +0.00110 |
| 65K | Natural | 0.02563 | −0.00163 [−0.00360, 0.00041] | +0.00101 |
| 262K | Natural | 0.02597 | −0.00302 [−0.00506, −0.00099] | +0.00035 |
| 16K | MRCR | 0.40301 | +0.01037 [0.00157, 0.01901] | +0.06659 |
| 65K | MRCR | 0.40728 | −0.00570 [−0.01411, 0.00297] | +0.06380 |
| 262K | MRCR | 0.40845 | −0.00594 [−0.01478, 0.00274] | +0.06223 |

**Decision.** Use the previous rung as a competitive natural-gain baseline. It won on two of the three stages. The log-size fit won on all three MRCR comparisons. The three stages share the same parent and evaluation documents, so they give one held-out width. Lookup saturated at 64/64. Its predicted BPB gain was too large by 0.34084 on the 16K stage.

The 16K extension raised gain by 0.05355 [0.04701, 0.06045], close to the prediction of 0.05369. The direct change forecast of 0.03090 substantially underestimated recovery. Natural short/full BPB fell from 0.50017/0.52924 to 0.49050/0.46601. Raising only the original QK multiplier to 1.48 gave 0.50332/0.50556. That accounted for roughly half the gain change while worsening short loss. Try a length-dependent multiplier that preserves the original scale for every short target token.

**Qwen comparison.** Relative to Qwen3.5 0.8B Base, d1536 had 0.01261 [0.00979, 0.01567] less natural gain at 16K. Its short and full loss were lower by 0.08260 and 0.06999 respectively. The primary gain deficit relative to this active-size match was largest for code (0.01658), followed by actions (0.01070) and books (0.01056). On MRCR, nearly the entire deficit (0.09656) came from Qwen's higher short loss (0.09359). The total-size reference Qwen3.5 9B Base (`cg169-e16-q9b-a`, same setup as Qwen 2B) had 0.03073 natural gain and 0.40109 full BPB.

**First budget extrapolation.** The d512 1× pilot succeeded with four permanent saves at 3938, 3962, 4058 and 4186. [Dose code](https://github.com/marin-community/marin-logbooks/commit/87c5b72cc4d2925560e2fb5d979f1daf518e0803). Score the first three with `--size d512 --stage ctx16k --checkpoint CHECKPOINT` using [b65aba1](https://github.com/marin-community/marin-logbooks/commit/b65aba1f2f71c0690ac25fce95920d12de207146) and the 16K panel. The job pattern is `cg169-p16-d512-16x1-u{8,32,128}-a`. The checkpoint root under the training prefix is `grug/cg169-d512-16k-x1-256-f6559370/2026.12.23/checkpoints`. Run `uv run python -m logbooks.169-mochiko-context.dose --corpus panel16.jsonl.gz --updates 8 32 128 --paths U8 U32 U128 --target 256`. To test later, add `--verification U256`.

| Outcome | 8 updates | 32 | 128 | Forecast at 256 [95% panel interval] | Log extrapolation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Natural | 0.02084 | 0.02426 | 0.02615 | 0.02661 [0.01887, 0.03552] | 0.02773 |
| MRCR | 0.52441 | 0.55849 | 0.57232 | 0.57796 [0.51858, 0.64701] | 0.58767 |

[Separate agent panel](https://github.com/marin-community/marin-logbooks/commit/b47625f805d50da88597082c4eedda45fae12f40). Run `uv run python -m logbooks.169-mochiko-context.long_agents --out agent65.jsonl.gz`. Its decompressed digest is `78e9d7bfcb1352f65120a99e3c2aee2579481965eed490a8198528af7cb5475a`. The targets are the last substantive tool actions for 64 distinct successful tasks in [A11 SWE-rebench v2.1](https://huggingface.co/datasets/pupno/swe-rebench-v2.1-deepseek-v4.1-flash-a11-agent-successful-traces). Retain the same raw suffix for both tokenizers. The longest prompts range from 53,812 to 64,015 Marin tokens and 65,023 to 65,024 Qwen tokens. This selects long solved tasks and excludes private reasoning fields. Underlying task overlap with training remains unknown. Report it separately from OpenHands.

### 2026-12-23 06:16 UTC - Check extrapolation beyond the trained window

[Measurements at 65K](https://github.com/marin-community/marin-logbooks/commit/128da3cdfa342f527e182532ddc2ab3027f60971). Jobs `cg169-e65-d1536-{16,65,262}-a`, `cg169-e65-q08-b` and `cg169-e65-q2b-b` used one H100 each, the same 65K panel and source filter, and produced 967 scores per job. The 4K baselines `cg169-e65-d1536-4-a` and `cg169-e65-d2048-4-a` used [b65aba1](https://github.com/marin-community/marin-logbooks/commit/b65aba1f2f71c0690ac25fce95920d12de207146) and one and four H100s respectively. Run the 65K forecast check above with d1536 as the held-out width.

| Training | Books, forecast / observed | Code, forecast / observed | MRCR, forecast / observed |
| --- | ---: | ---: | ---: |
| 16K | 0.00479 / −0.01754 | 0.00139 / −0.05638 | 0.47014 / 0.27031 |
| 65K | 0.01471 / 0.02036 | 0.04231 / 0.04339 | 0.49562 / 0.45801 |
| 262K | 0.01424 / 0.02148 | 0.04252 / 0.04391 | 0.49963 / 0.46239 |

**The log-size forecast fails far outside the trained window.** The held-out 16K model suffers more from excess history than the fit anticipates. The 65K stage recovers +0.03790 [0.03094, 0.04562] BPB on books and +0.09977 [0.07857, 0.12254] on code. The average short BPB changes were +0.00052 and −0.00010 respectively. The primary Qwen 0.8B reference gains 0.04127 and 0.06264 on those domains. d1536's 65K full losses are already 0.15065 and 0.02741 lower than Qwen's. Evaluate attention scaling above 16,384 visible keys as a control for the amount of training needed to recover extrapolation loss.

MRCR here uses the **perplexity proxy** on real examples with the fixed answer prefix and a teacher-forced body. The two worked examples are included in the query-only control. Compute token perplexity as two to the power of summed bits divided by total scored tokens. Within d1536 on the 16K panel, the 16K-stage model has query-only / recent / full perplexity 4.369 / 4.190 / 1.073. On the 65K panel its corresponding values are 4.587 / 4.558 / 1.966. After 65K training they are 4.601 / 4.570 / 1.099. Only BPB compares likelihoods across tokenizers. Repeat with explicit removal of the desired conversation turn, following [the prior oracle analysis](https://github.com/marin-community/marin/issues/8701).

### 2026-12-23 06:16 UTC - First paired mixture result and second budget prediction

Jobs `cg169-p16-d512-16x16-u{8,32,128}-a` used the same dose setup under `grug/cg169-d512-16k-x16-256-f49dfb37`. At 128 steps the higher long-document weight improved natural gain by **0.00120 [0.00063, 0.00179] BPB**, full loss by 0.00165 and short loss by 0.00045. Most of the full-loss benefit came from books. MRCR gain rose by 0.01234, but random lookup gain fell by 0.09480. Check the direction at other sizes and on fresh documents.

Before scoring its endpoint, the 16× pilot gains at 8, 32 and 128 updates were 0.02231, 0.02630 and 0.02735 for natural targets and 0.53232, 0.57916 and 0.58466 on MRCR. The inverse square root forecasts for 256 updates are **0.02813** and **0.59514**. Log extrapolation gives 0.02910 and 0.60464. Repeat this paired test at d768 and d1024. The [d2048 short-budget option](https://github.com/marin-community/marin-logbooks/commit/d07d0870c929af65be132caa9b8ce42b55d1e3e9) preserves the 4K model and optimizer and restarts the same cooldown streams on 64 H100s. Its endpoint will be a separate measurement from the full run at step 285537.

### 2026-12-23 06:22 UTC - d512 held-out budgets and the next two transfer checks

The `cg169-p16-d512-16x{1,16}-u256-a` runs used [the pilot scorer](https://github.com/marin-community/marin-logbooks/commit/b65aba1f2f71c0690ac25fce95920d12de207146) at step 4186. The inverse square root forecast overpredicted natural gain by 0.00063 and 0.00055. Carrying the last measured point forward was more accurate here. At the same 1.074B tokens, the 16× arm gained 0.02758 BPB against 0.02598 at 1×, **+0.00160 [0.00093, 0.00230]**. Average short/full losses improved by 0.00051/0.00211, driven by books. Short loss rose in both code and actions. MRCR gain improved by 0.03387 [0.02919, 0.03867], while random lookup gain fell 0.05989 [0.02235, 0.09760]. Neither the average gain nor retrieval alone is a sufficient decision criterion.

Repeat the [same training and scoring procedure](https://github.com/marin-community/marin-logbooks/commit/372bfb3bfdff6e2691120acafc43bdda9406b327) at d768 with 16 H100s per training arm and d1024 with 32. The starting steps are 11420 and 30552. Use the same job and checkpoint names with the width substituted. Score with 16,384 and 32,768 batch tokens respectively. The d768 128-step 16× contrast raised gain by 0.00107 [0.00056, 0.00158]. Full loss declined by just 0.00030 and short loss rose by 0.00077. Check fresh documents before recommending that recipe.

| d768, after 8 / 32 / 128 updates | Natural observations | Predicted 256 | MRCR observations | Predicted 256 |
| --- | --- | ---: | --- | ---: |
| 1× | 0.01372 / 0.01821 / 0.02064 | 0.02126 | 0.44575 / 0.49973 / 0.51734 | 0.52714 |
| 16× | 0.01525 / 0.01930 / 0.02171 | 0.02223 | 0.47271 / 0.51251 / 0.52173 | 0.52972 |

**Long-agent forecasts.** Use the same log-size model and [source](https://github.com/marin-community/marin-logbooks/commit/87c5b72cc4d2925560e2fb5d979f1daf518e0803) with `--sources agent` on the independent A11 panel. The jobs `cg169-ea65-d{width}-{stage}-a`, `cg169-ea65-q08-a` and `cg169-ea65-q2b-a` use [128da3c](https://github.com/marin-community/marin-logbooks/commit/128da3cdfa342f527e182532ddc2ab3027f60971). They use a single H100 and the full panel with 320 scores. The 0.8B and 2B Qwen references gain 0.23245 and 0.23041. The d512/d768 fit failed to anticipate the d1024 increase after 65K training by 0.04026. Expect appreciable estimation error.

| Trained to | d512 / d768 / d1024 measured gain | d1536 forecast [95% panel interval] | d2048 forecast [95% panel interval] |
| --- | --- | --- | --- |
| 16K | 0.08249 / 0.07999 / 0.09638 | 0.10025 [0.08195, 0.11932] | 0.10616 [0.08527, 0.12791] |
| 65K | 0.10864 / 0.10316 / 0.13837 | 0.14660 [0.12743, 0.16655] | 0.15924 [0.13734, 0.18149] |
| 262K | 0.11214 / 0.10217 / 0.13555 | 0.13998 [0.12139, 0.15929] | 0.14987 [0.12849, 0.17143] |

**First inference intervention.** Apply [log scaling](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d) only on global attention queries. The scale is 1 + α log(max(1, visible keys / 4608)). Even the longest scored short sequence has at most 4596 keys. The d512 16K checkpoint gained 0.02799, 0.02819 and 0.02430 at α 0.05, 0.10 and 0.20, versus 0.02579 at zero. d768 gave 0.02431 at 0.10 and 0.02096 at 0.20, versus 0.02333. Use **α = 0.10** as the prospective choice for a 16K-trained model. Measure smaller slopes if it fails. The stronger 0.20 scaling helped both unextended 4K models, suggesting the best temperature depends on training. Commands add `--log-scale 4608 0.1 1` or the corresponding slope. Job IDs are `cg169-l16-d{width}-{stage}f4608a{1000 times slope}-a` with stage 4 or 16. These test short-context preservation separately from the training intervention.

### 2026-12-23 06:26 UTC - Test a zero-update extension and freeze a transfer setting

For the d1536 16K checkpoint run [the length-dependent scorer](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d) with the existing 65K panel command plus `--log-scale 16384 ALPHA 1`. The jobs are `cg169-l65-d1536-16f16384a{50,100,150,200}-a`. The multiplier is 1 + α log(max(1, visible keys / 16384)) on global queries. Tokens through 16,384 retain their original scale. Each result covers the full 967 scores. These are exploratory settings chosen on the same books and packages.

| 16K weights, α | Books | Code | MRCR | Greedy lookup |
| --- | ---: | ---: | ---: | ---: |
| 0 | −0.01754 | −0.05638 | 0.27031 | 14/48 |
| 0.05 | −0.00493 | −0.01660 | 0.36236 | 38/48 |
| 0.10 | 0.00581 | 0.01242 | 0.41762 | 48/48 |
| 0.15 | 0.01115 | 0.02659 | 0.44390 | 48/48 |
| 0.20 | 0.01175 | 0.03216 | 0.45384 | 48/48 |
| 65K trained, original settings | 0.02036 | 0.04339 | 0.45801 | 48/48 |

The last sweep point recovers about **86%** of the equal-weight book/code gain change from the 65K training recipe, and 98% on MRCR. The natural full loss at α = 0.20 averaged 0.56612, compared with 0.62503 at zero and 0.55641 after 65K training. The short loss stayed at 0.58807 for every temperature intervention. The endpoint is still improving across the grid. **Freeze 0.20** for transfer to held-out books, A11, and a 16K pilot at larger width, regardless of subsequent tuning. Compare against the same weights with α = 0. Treat previously unused titles and agent tasks as the test of generalization.

Use [fresh panels](https://github.com/marin-community/marin-logbooks/commit/0a0ac189285dad73feca5e959c56572c451294c5) from `uv run python -m logbooks.169-mochiko-context.holdout --exclude panel16.jsonl.gz panel65.jsonl.gz panel262.jsonl.gz agent65.jsonl.gz --out holdout16.jsonl.gz` and repeat with `--length 65536` and a separate output path. The 262K exclusion panel was generated with `--length 262144 --count 24` (digest `d60cfd9c347e199404b357e88d8849894cbc3c7e08caf7a7758de45aa4334aad`). Evaluate both fresh lengths against the same calibration exclusions. PG19 validation has 50 titles, so the two fresh panels can overlap each other in books. Keep their conclusions separate. No unused code package is long enough for the 65K test.

### 2026-12-23 06:34 UTC - Transfer to long actions and recover the original MRCR contrast

The d1536 A11 forecasts for training to 16K / 65K / 262K were 0.10025 / 0.14660 / 0.13998. The measured gains were −0.00083 / 0.13217 / 0.13417. The 4K parent scored −0.17547. The 16K extrapolation failure recurs here. On 65K inputs d1536 after 65K training still trails Qwen 0.8B by 0.10028 [0.09007, 0.11196] BPB of gain, with 0.07876 lower short loss and 0.02152 higher full loss.

The [frozen α = 0.20](https://github.com/marin-community/marin-logbooks/commit/375fb4b92a39eb1d4ccd9b0de061faae3e5919c0) on d1536's 16K weights gave 0.11523 gain at the 65K cap, a **0.11607 [0.10540, 0.12721]** improvement over the same weights without scaling. It recovers 87% of the 0.13300 gain increase from the full 65K recipe. Both settings have identical short BPB of 0.84340. Full BPB fell from 0.84423 to 0.72816, still above the 65K-trained value of 0.71010. For the trained 16K model evaluated at 16K itself, α = 0.10 above 4608 keys failed to transfer from d512/d768. The gain changes were −0.00055 at d1024 and −0.00011 at d1536. Scale beyond the training window first.

Jobs `cg169-ea65-d1536-{4,16,65,262}-a` used [128da3c](https://github.com/marin-community/marin-logbooks/commit/128da3cdfa342f527e182532ddc2ab3027f60971). `cg169-la65-d1536-16f16384a200-a` used [d80ba2c](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d) with `--log-scale 16384 0.2 1` on the same 64 agent targets. Use `analysis CANDIDATE --reference BASELINE --corpus agent65.jsonl.gz --conditions 4k` as before.

[MRCR supplement](https://github.com/marin-community/marin-logbooks/commit/fe69ebd8ca80f3f8e3283ba5dab457b1ec11d515). Use `uv run python -m logbooks.169-mochiko-context.mrcr build --corpus panel65.jsonl.gz --out mrcr65.jsonl.gz`. The five-condition digests are `bdbfd7f8c38d7dc91a2d15207a93225543c2259db7baf634f67e4c03d1731682` at 16K, `530ffa48e5ebaf5d9563eb10df48ba0e3bd38c5ecd4bb93639b7b04330bda02e` at 65K and `2c9f33d52985843faa7e21074193ab43f4ba723f398844c9b79835fdc344115c` at 262K. Score all conditions using the same d80ba2c worker, then run `uv run python -m logbooks.169-mochiko-context.mrcr analyze --corpus mrcr65.jsonl.gz SCORES...`. Jobs are `cg169-o{16,65}-d1536-{stage}-a`, `cg169-o65-d1536-16l200-a` (scaled), and `cg169-o65-{q08,q2b}-a`. These tests use one H100 per checkpoint and 16,384 batch tokens, except native d1536 at 16K with 32,768.

Following [#8701](https://github.com/marin-community/marin/issues/8701), divide the loss reduction from adding the matching turns back to the distracted conversation by the reduction from adding the same turns to the query alone. Retain all 2, 4 or 8 repeated requests with their answers so ordinals remain meaningful. Score only the answer body. The 95% intervals use 10,000 paired document resamples within needle and distance groups. Close point estimates do not establish equivalence. All 65K comparisons use the same 48 queries.

| Model on 65K MRCR | Query PPL | Isolated PPL | Removed PPL | Full PPL | Recovery [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| d1536 4K | 4.720 | 1.101 | 5.718 | 5.277 | 0.055 [0.049, 0.062] |
| d1536 16K | 4.587 | 1.053 | 4.586 | 1.966 | 0.576 [0.475, 0.678] |
| d1536 16K with scaling | 4.587 | 1.053 | 4.502 | 1.111 | 0.951 [0.936, 0.963] |
| d1536 65K | 4.601 | 1.051 | 4.469 | 1.099 | 0.950 [0.938, 0.962] |
| d1536 262K | 4.623 | 1.053 | 4.476 | 1.092 | 0.954 [0.942, 0.965] |
| Qwen 0.8B | 6.450 | 1.048 | 6.088 | 1.076 | 0.954 [0.946, 0.961] |
| Qwen 2B | 4.957 | 1.040 | 4.767 | 1.061 | 0.962 [0.953, 0.970] |

On the 66-query 16K panel, recovery rose from 0.236 [0.166, 0.314] to 0.976 [0.965, 0.984] after the first d1536 extension. This is evidence of successful use of the repeated turns under teacher forcing. It does not measure the ability to generate the correct turn unprompted.

### 2026-12-23 06:34 UTC - Continue the dose test

At 256 steps d768 achieved 0.02145 (1×) and 0.02239 (16×). The inverse-root errors were −0.00019 and −0.00016. The carry-forward errors were −0.00081 and −0.00067. Relative to 1×, 16× improved natural gain by 0.00093 [0.00037, 0.00152], short BPB by 0.00064 and full BPB by 0.00158.

The 128-step natural contrast of 16× versus 1× declines across widths, from 0.00120 at d512 to 0.00107 at d768 to 0.00058 [0.00002, 0.00117] at d1024. For d1024 the observed 8 / 32 / 128 gains are 0.01477 / 0.01959 / 0.02211 (1×) and 0.01615 / 0.02065 / 0.02269 (16×). The **256 predictions are 0.02279 and 0.02339**, with MRCR predictions 0.47753 and 0.47805. Keep d1536 and d2048 pilot scores unseen for a separate dose-by-width forecast. The unmodified d1536 1× short training run has started.

A second test at d512 starts from step 5083. Use `--phase 65k --updates 128 --at-update 8 --at-update 32 --at-update 64` at each weight. The runs `cg169-tr512-65-x{1,16}-a` save under `cg169-d512-65k-x1-128-de778bdb` and `cg169-d512-65k-x16-128-0f9db6a4` respectively. Each has four permanent checkpoints. Evaluate the 65K panel as `cg169-p65-d512-65x{1,16}-u{updates}-a` using the original 65K source filter.

The [training intervention](https://github.com/marin-community/marin-logbooks/commit/6959018f849c207a1f74498c6dc6a5408fd4b092) adds `--attention growing` at weight 16 in both stages, with the same optimizer schedule, model checkpoint, token stream and budget. Jobs `cg169-tr512-{16,65}-x16-grow-a` retain the parent QK multiplier and increase global attention strength above the parent window. Evaluate these models with `--qk 1.3 --log-scale 4608 0.2 1` and `--qk 1.48 --log-scale 16384 0.2 1` respectively.

### 2026-12-23 06:44 UTC - Freeze transfer predictions before reading controlled large-model scores

At 256 updates the controlled d1024 results were 0.02292 (1×) and 0.02404 (16×), versus 0.02279 and 0.02339 forecast. The exposure contrast is +0.00112 [0.00060, 0.00167]. Full loss fell by 0.00073 while short loss rose by 0.00038. This trade is less favorable than at d512 and d768 where both losses fell. Across the six prospectively held 256-update endpoints, inverse-root extrapolation / carrying the update-128 value / log-update extrapolation have natural-gain MAE 0.000384 / 0.000674 / 0.001308. For MRCR the same MAEs are 0.00652 / 0.00415 / 0.01217. On this retrieval task simply carrying forward wins.

Before measuring either **controlled** large-width trajectory, freeze a cross-width law. The pre-existing d1536 production checkpoints are known and have a different recipe and budget. The fit uses only the d512, d768 and d1024 controlled runs at both exposures and updates 8, 32, 128 and 256. Use the measured parent at the pilot's attention setting as G₀. Fit G(t) = A + (G₀ − A) / √(1 + t/T), T = 9.514 (active nonembedding parameters / 162M)^0.75 updates. The 1× and 16× plateaus are 0.02583 and 0.02751. Each update uses 4,194,304 tokens. This ansatz risks overestimating the persistence of unusually poor unextended gain, especially at d2048.

| Width | Weight | 8 | 32 | 128 | 256 | 95% paired document interval at 256 | Log-size at 256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| d1536 | 1 | 0.00186 | 0.00803 | 0.01518 | 0.01801 | 0.01220 to 0.02369 | 0.02023 |
| d1536 | 16 | 0.00211 | 0.00865 | 0.01623 | 0.01923 | 0.01325 to 0.02501 | 0.02094 |
| d2048 | 1 | −0.03292 | −0.02245 | −0.00601 | 0.00178 | −0.00912 to 0.01147 | 0.01887 |
| d2048 | 16 | −0.03278 | −0.02203 | −0.00517 | 0.00283 | −0.00833 to 0.01279 | 0.01937 |

Compare absolute errors across all four updates with log-size fits and copying d1024 at each update (0.02292 / 0.02404 at 256). Separately, after reading only through step 32, predict 128 and 256 by anchoring the same curve there, G(t) = A + (G₃₂ − A) √((T + 32)/(T + t)). Compare against carrying G₃₂. Document intervals omit training seed and misspecification uncertainty. A **retrospective** adjacent-width test fitting d512 and d768 to predict d1024 gave MAE 0.00051 / 0.00060 for the uncalibrated curve, 0.00134 / 0.00122 for copying d768 and 0.00670 / 0.00696 for log size. Two widths give a fragile slope.

From [f9c6277](https://github.com/marin-community/marin-logbooks/commit/f9c62778b4ada90ed2743253607ae3cb592e80ef), run `uv run python -m logbooks.169-mochiko-context.scaling --root scratch/scores --corpus panel16.jsonl.gz --target d1536 --weight 1` for both widths and weights. Add `--calibrated` for the 32-step adaptation and `--verify` to include outcomes. Scores use their Iris job names as filenames with .jsonl.

Also freeze 65K d512 forecasts for 128 updates from 8/32/64 through the same inverse-root budget extrapolation. Book / code / MRCR predictions are 0.02457 / 0.03795 / 0.63887 at 1× and 0.02713 / 0.04103 / 0.66681 at 16×. These outcomes use a different panel and start from the 16K handoff.

### 2026-12-23 06:50 UTC - Check unseen 65K targets and the second training phase

On fresh titles and tasks, the 16K d1536 checkpoint benefits from the frozen α = 0.20 setting at 65K. The short losses were the same with either inference setting. The shares below divide the gain from rescaling by the gain from training to 65K, each relative to the unscaled 16K model.

| Fresh domain | Unscaled | Rescaled | 65K trained | Rescaled change [paired 95%] | Share | Qwen 0.8B | Qwen 2B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26 books | −0.01819 | 0.01108 | 0.02033 | 0.02928 [0.02221, 0.03773] | 76% | 0.03926 | 0.03780 |
| 32 A11 tasks | −0.01738 | 0.09490 | 0.11186 | 0.11227 [0.09787, 0.12824] | 87% | 0.20270 | 0.20473 |

The two-domain average full losses were 0.87756, 0.80679, 0.79461, 0.85724 and 0.76963 in the same order. This leaves room for training to help even after temperature adjustment. Use `cg169-h65-d1536-{16,16l200,65}-a` and `cg169-eH65-{q08,q2b}-a` with [d80ba2c](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d). Holdout SHA-256s from the build above are `11bd92f413ac9fc6f8c8db24b3ca1971d5c4fcd9ffaf6c979dd960064ccd0909` at 65K and `c9e353ecf6557bd25e39620e082fbbd6eb08a1cecacbdb6fe41036ade3a8fc6d` at 16K.

For d512 after 128 updates at 65K the original 1× / 16× forecasts vs observations are below. Each column of changes describes 16× minus 1×.

| Domain | 1× forecast → actual | 16× forecast → actual | Δ gain [paired 95%] | Δ short | Δ full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Books | 0.02457 → 0.02309 | 0.02713 → 0.02711 | 0.00402 [0.00297, 0.00512] | +0.00043 | −0.00359 |
| Code | 0.03795 → 0.03671 | 0.04103 → 0.04348 | 0.00677 [0.00513, 0.00844] | −0.00013 | −0.00690 |
| MRCR | 0.63887 → 0.62909 | 0.66681 → 0.66924 | 0.04015 [0.03274, 0.04841] | +0.00100 | −0.03915 |

The mean of book and code gains rose by 18%. Exact greedy lookup fell from 24/48 to 19/48 despite an increase in likelihood. A likelihood improvement need not change greedy decisions in the same direction.

The secondary 16K reference [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) scored 0.02889 natural gain with 0.40957 short and 0.38068 full BPB. It has 34.66B text parameters and 2.44B active decoder parameters excluding embeddings. The primary d2048 comparison remains 2B Base by active size. Run `cg169-e16-q35-a` used [dbc99f8](https://github.com/marin-community/marin-logbooks/commit/dbc99f8d2748b089843c7b9b9abcfd5602abcf4e), two H100s, 16,384 batch tokens, and accelerate 1.12.0 added to the Qwen environment.

The d1536 1× attempt `cg169-tr1536-16-x1-a` stalled before the first update. A native trace showed the GPU autotuner waiting on a distributed key-value read and telemetry showed zero device activity on all eight hosts. Cancelled this trial at 06:46 UTC. Retry `-b` at the [same revision](https://github.com/marin-community/marin-logbooks/commit/372bfb3bfdff6e2691120acafc43bdda9406b327) keeps the 64 H100 mesh and adds `-e XLA_FLAGS '--xla_gpu_shard_autotuning=false'` to the coordinator, as used on the original successful 16K run. Keep the flag for subsequent 64-H100 trials.

### 2026-12-23 06:50 UTC - Test targeted loss and length-dependent training

On the d512 16K 16× stream, try `--distant-factor 4` and `--distant-factor 16`. A training target is eligible if its exact five-token sequence ending there recurs in the same document and the nearest prior end is over 4096 tokens away. Normalize to preserve the loss mass in each packed row. This probes whether better use of the same distant evidence improves recall. Selecting targets on the gold token can bias learning toward copying. Check effects on both full and short text loss, and require confirmation on other domains and widths. Each pilot uses the same 256 updates with interior saves at 8, 32 and 128 as the original 16× control.

For d512 16K with growing attention, fit the same budget rule to 8, 32 and 128 updates. Freeze predicted 256-update gains of 0.02947 natural and 0.60874 MRCR. The 128-update result is 0.02938 natural versus 0.02735 for the 16× fixed attention control.

### 2026-12-23 06:53 UTC - Freeze the growing 65K endpoint and test a second extrapolation

Use `dose` with `--updates 8 32 64 --target 128 --sources book code lookup mrcr` and the three corresponding `cg169-p65-d512-65x16g-u{update}-a` scores. At 128 updates predict 0.02751 books, 0.04833 code and 0.71346 MRCR on 65K. Compare with the 16× plateau under fixed attention and with the untrained 16K parent under the same log scaling. The two growing pilots train the model weights under a **fixed**, length-dependent scale. The coefficient itself is held constant.

On the 262K MRCR oracle panel, compare the d1536 65K parent, the parent with the frozen 0.20 log slope above 65,536 keys, and the published 262K extension. Prediction before scoring is directional. A positive slope should help the parent recover the isolated needle effect, as it did at 65K. Check the full loss and ceiling separately.

The development panels match raw text, with nominal lengths measured in Marin tokens. A full continuation can take the Qwen tokenizer over the nominal cap. No score truncates the text. Use the held-out panels whose complete continuations fit both tokenizers as a stricter test for the Qwen comparisons. Preserve the matched-text development series for the already frozen forecasts.

### 2026-12-23 07:00 UTC - Factor training and inference, then try two new kinds of control

At equal budget on d512, match each log-scaled training run with its inference setting. Call this schedule G. It retains the parent QK multiplier and grows global attention with log length. S is the fixed phase-specific QK multiplier. At 16K use all three natural domains, at 65K the average of books and code. All rows below use 16× long-document weight. Train/eval labels give the two settings in order.

| Window | Train/eval | Short BPB | Full BPB | Gain | MRCR gain | Greedy lookup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K | S/S | 0.74755 | 0.71997 | 0.02758 | 0.60317 | 30/64 |
| 16K | S/G | 0.76110 | 0.73493 | 0.02617 | 0.64525 | 2/64 |
| 16K | G/S | 0.75746 | 0.73568 | 0.02178 | 0.55729 | 36/64 |
| 16K | G/G | 0.74810 | 0.71860 | 0.02950 | 0.61453 | 32/64 |
| 65K | S/S | 0.84995 | 0.81465 | 0.03530 | 0.66924 | 19/48 |
| 65K | S/G | 0.85861 | 0.82284 | 0.03577 | 0.73534 | 2/48 |
| 65K | G/S | 0.85821 | 0.83298 | 0.02523 | 0.60080 | 28/48 |
| 65K | G/G | 0.84845 | 0.81015 | 0.03830 | 0.71223 | 26/48 |

The 16K G/G prediction was 0.02947. The measured gain change vs S/S was 0.00192 [0.00095, 0.00285], including **0.00055 worse short loss**. At 65K the book/code predictions were 0.02751/0.04833 and the results 0.02753/0.04907. Relative to the original **1× S/S** at 65K, G/G 16× raises mean gain **28%** from 0.02990 to 0.03830, lowering short loss by 0.00135 and full loss by 0.00975. The gain changes are 0.00444 [0.00228, 0.00675] on books and 0.01235 [0.00817, 0.01659] on code. Compared to **no training with the G setting**, G/G 16× improves gain by 0.00342 on books and 0.00681 on code but loses 4/48 greedy lookups. Compare all three baselines. In particular, S/G gives an attractive MRCR gain with poor general text loss and greedy retrieval.

At [d80ba2c](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d), score the two checkpoints at their final step with each evaluation setting above. Jobs are `cg169-p{16,65}-d512-{16,65}x16{suffix}-u{256,128}-a` with no suffix for S/S, sg for S/G, gs for G/S and g for G/G. Training roots end in `256-growing-20bde503` and `128-growing-98f75f67` for 16K and 65K. The no-training control uses `cg169-l65-d512-16f16384a200-a`. Use `--distant-factor 4` or `16` at [d6f9d4d](https://github.com/marin-community/marin-logbooks/commit/d6f9d4d1ca1503e44b4d8c2c6886b7ce1879f3e2) for the separate 16K repetition runs `cg169-tr512-16-x16-dist{4,16}-a`.

**Next 65K test.** Repeat 1× S/S and 16× G/G on d768, d1024 and d1536. Freeze the simplest effect transfer before scoring any of them. Predict 16× G/G minus 1× S/S at 128 updates as +0.00444 books, +0.01235 code and +0.08314 MRCR. Test against zero change and use the original 8/32/64 inverse-root endpoint rule for each trajectory. Also try predicting the absolute G/G endpoint by adding the d512 G/G change from its inference-only baseline (+0.00342/+0.00681/+0.00917). For d768 this predicts 0.01341/0.04692/0.63396, for d1024 0.00922/0.03869/0.54834 and for d1536 0.01517/0.03897/0.46301. Test against simply copying d512 G/G.

**Mechanism.** [SWE-PreTrain's AgenticBPB](https://wenhaochai.com/exps/swe-pretrain.html) scores arguments of tool calls. Our development measurements use whole substantive assistant actions and compare two histories on the same bytes. They are inspired by that work and have different spans and populations. Exchange distant prefixes within each natural domain to separate the cost of irrelevant text from the benefit of supplying the correct prefix of the same length. For MRCR, most of the answer body is easy to continue after its distinctive first few tokens. Compare the requested answer with each of the competing responses at their first differing token. Take the binary cross-entropy in bits, then average within query before stratifying by needle count. This probes ordinal selection using teacher forcing.

### 2026-12-23 07:06 UTC - A second length jump and a failed execution layout

The frozen length rule also helped at 262K on 24 new real MRCR queries (eight per needle count). On d1536 the 65K weights recovered 56.12% [47.03, 64.38] of the isolated answer loss reduction. With `--log-scale 65536 0.20 1` this rose to **91.93% [90.78, 92.96]**. The trained 262K model recovered 93.02% [91.80, 93.99]. Full answer perplexities were 1.9362, 1.1288 and 1.1001 respectively. This is answer continuation, and the small test can only support a directional comparison. Jobs `cg169-o262-d1536-{65,65l200,262}-a` used [d80ba2c](https://github.com/marin-community/marin-logbooks/commit/d80ba2c012e554eb105ee35795b50d959b9a1d3d), one H100 each and the oracle panel specified above.

For the new controls at [dbd1d61](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6), run `uv run python -m logbooks.169-mochiko-context.mrcr_choice build --corpus panel16.jsonl.gz --out choice16.jsonl.gz` and repeat at 65K. The digests are `d7aee53cc98644be2479dbb43f9e3d7d5f8d7e21f3d89a0223214dc8dd35c0dd` for 66 queries and `3d35eccb8c7f0ae595f51f4024538e3aab213fd095f03a0f97fd9950b7dc17af` for 48. Substitute `mrcr_choice score` for `measure` to score both conditions, then `mrcr_choice analyze --corpus choice16.jsonl.gz SCORES...`. Jobs begin `cg169-c16-` and `cg169-c65-`. For natural exchanges run `prefix_swap build --corpus panel16.jsonl.gz --tokenizer marin --out swap16-marin.jsonl.gz` and repeat with qwen. Digests are `2d0c53083644ee39f1bba60e36f6c4b4a3e1c33c171ea47fd65a095ce491721f` and `81fdb28f4b6266fc154f43b2c931d227f0118a58abf942910e2f6c459682890a`. Score `--conditions swapped` only, then `prefix_swap analyze --corpus swap16-marin.jsonl.gz --pair ORIGINAL NEW`. Donor token cuts are specific to each tokenizer. The retained bridge beyond the recent suffix is 16–634 Marin tokens or 16–2591 Qwen tokens. Interpret these as within-model controls.

The second d1536 attempt `cg169-tr1536-16-x1-b` passed autotuning. It stalled in the first execution with no completed step or checkpoint and negligible tensor activity. Cancelled at 07:05 UTC. The previous [layout investigation](https://github.com/marin-community/marin/commit/46cd134213) reported stalls at four sequences per batch shard. Retry with `--mesh 4 1` on 32 H100s at d1536 and test `--mesh 8 2` on 64 H100s if memory requires it. Both have eight sequences per batch shard. The optimizer, batch of 256, schedule, data configuration and handoff checkpoint remain unchanged. Each layout writes to its own artifact. These are configuration checks pending real execution.

The 4× distant-token pilot improved MRCR more than natural text at 128 updates. Relative to plain 16× sampling, the changes are +0.03006 MRCR, +0.00076 natural gain, +0.00059 short loss and −0.00017 full loss. Freeze 256-update predictions of **0.02881** natural and **0.62644** MRCR before scoring that endpoint.

### 2026-12-23 07:13 UTC - Check discrimination and predict the intermediate data mixture

**MRCR caveat.** With the matching turns supplied, d1536 after 16K training recovers 97.55% [96.51, 98.39] on the oracle-normalized 16K answer-body measure. In the [first-token comparison](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6), the same weights prefer the requested continuation only 47.0% of the time. The prompt includes teacher-forced gold tokens through the prefix shared by both answers. Average comparisons within query, then average the 66 queries (22 each for 2, 4 and 8 matching requests). Full binary cross-entropy above one bit means assigning equal probabilities would have scored better. The correct answer was selected to be over 4K away. Competitors can be closer. Test this confound by reversing the ordinal and asking for the other response in the same conversation.

| Model on 16K | 4K binary CE | Full binary CE | Preference for correct continuation [paired bootstrap 95%] |
| --- | ---: | ---: | ---: |
| d1536 4K | 2.868 | 2.652 | 41.2% [31.8, 50.9] |
| d1536 16K | 2.892 | 1.923 | 47.0% [38.1, 56.1] |
| d1536 65K | 2.932 | 1.805 | 51.6% [42.9, 60.4] |
| d1536 262K | 2.759 | 1.687 | 50.4% [41.5, 59.4] |
| Qwen 0.8B | 3.206 | 2.277 | 42.8% [33.8, 52.4] |
| Qwen 2B | 4.357 | 2.903 | 38.7% [30.5, 47.5] |

Use the commands above and `cg169-c16-d1536-{4,16,65,262}-a` and `cg169-c16-{q08,q2b}-a`, one H100 each at 16,384 batch tokens. Binary CE and answer PPL measure different abilities. No free generation is involved.

**4× repetition loss is a false positive on natural gain.** At d512 16K and 256 updates it gives 0.02825 (forecast 0.02881) and MRCR 0.62807 (forecast 0.62644). Against 16× sampling with plain loss, natural gain rose 0.00067 [0.00023, 0.00112], while short and full BPB both **worsened**, by 0.00075 and 0.00009. MRCR full BPB fell by 0.02476. Do not advance this arm on the strength of its retrieval result. For the more aggressive `--distant-factor 16` forecast 0.02866 natural and 0.65373 MRCR at 256 from 8/32/128. Runs `cg169-p16-d512-16x16d{4,16}-u{updates}-a` use the [same scorer](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6) and original attention.

**d768 65K forecasts.** At [6959018](https://github.com/marin-community/marin-logbooks/commit/6959018f849c207a1f74498c6dc6a5408fd4b092) train 128 updates of d768 starting at 14,769 with the d512 65K command, only changing size. Jobs `cg169-tr768-65-x1-a` and `cg169-tr768-65-x16-grow-a` each use eight H100s. From 8/32/64 updates at weight 1 project book/code/MRCR gains of 0.01449/0.03669/0.59688 at 128. For 16× G/G the predictions are 0.01681/0.04299/0.62387. Check endpoints after locking these numbers.

**Data interpolation.** The [Harrier default](https://github.com/marin-community/marin/blob/89f85850977656e822aa7c4cc4d9d006f56ba62e/experiments/grug/moe_hero_ep/harrier_long_context_mix.py) is **4×**. The 1× baseline above is an unskewed control. Include 4× explicitly before recommending a recipe. Compute expected long-document token share by summing wL/(S+wL) weighted by the original cell proportions, using w = 1 on cells skipped by the minimum-sequence guard in `sampled_data`. Here S and L count short and long tokens per cell in the frozen sample's length statistics. At d512 16K, weights 1/4/16/64 give approximately 22.0/43.3/66.1/82.7% long tokens. The shares for 65K are within 0.2 percentage points.

Interpolate and extrapolate linearly in expected long share between the measured 1× and 16× S/S endpoints. Use slopes in units of the 16× minus 1× change of 0.48338 and 1.37569 at 16K, 0.48368 and 1.37320 at 65K. Freeze 4×/64× d512 16K forecasts of **0.02676/0.02819** natural and 0.58567/0.61589 MRCR. For 65K freeze **0.02504/0.02861** on books, **0.03999/0.04601** on code and 0.64851/0.68422 on MRCR. Compare to the closest observed endpoint in share. Reuse [6959018](https://github.com/marin-community/marin-logbooks/commit/6959018f849c207a1f74498c6dc6a5408fd4b092), changing `--long-weight` only.

### 2026-12-23 07:19 UTC - Most of the first gain is reduced distraction

Let S, F and X denote the same target's losses with a recent suffix, the true full prefix and an equally long prefix whose distant tokens come from another document in the domain. Then G = S − F = (X − F) − (X − S). The benefit of the correct history is B = X − F. The cost of the unrelated prefix is D = X − S. D includes the change of topic and longer positions as well as any distraction. A negative D can occur, for example if unrelated in-domain text helps.

| 16K development panel | Correct-history benefit B | Distractor cost D | Context gain G |
| --- | ---: | ---: | ---: |
| d1536 before extension | 0.02331 | 0.05237 | −0.02907 |
| d1536 16K | 0.02623 | 0.00174 | 0.02449 |
| d1536 65K | 0.02648 | 0.00084 | 0.02563 |
| Qwen 0.8B | 0.03676 | −0.00034 | 0.03710 |
| Qwen 2B | 0.03423 | 0.00008 | 0.03415 |

The d1536 extension changed G by +0.05355. About **95% of this change** is the 0.05063 drop in D on this exchange. B rose just 0.00292 [−0.00121, 0.00772]. The largest movement in B was code, +0.00712 [0.00005, 0.01427]. Intervals resample whole exchange pairs and are conditional on donor assignment. Each tokenizer has its own exchange boundaries. The remaining shortfall relative to Qwen largely concerns exploiting correct distant information. A useful forecast should separate rapid recovery of D from the smaller movement in B. Verify this at d2048 and at intermediate updates.

Use the [prefix exchange commands](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6) above with jobs `cg169-s16-d1536-{4,16,65}-a` and `cg169-s16-{q08,q2b}-a`. Pair them with the original 16K scores from the same models, in order, including the `-c` suffix on `cg169-e16-q08-c`.

**Transfer to d768.** At 65K and 128 updates, 16× G/G raised average book and code gain by **19%** over 1× S/S, from 0.02590 to 0.03090. Full loss fell by 0.00416 but short loss rose by 0.00084. Book/code/MRCR gains were 0.01428/0.03752/0.60066 (1× S/S) and 0.01802/0.04378/0.62294 (16× G/G). The largest natural domain forecast error from the three early saves was 0.00121 BPB. The d512 effect forecast overpredicted changes on books (0.00444 vs 0.00374), code (0.01235 vs 0.00626) and especially MRCR (0.08314 vs 0.02228). The absolute forecast from the rescaled parent missed by 0.00461 on books and −0.00314 on code (actual minus prediction). The two training runs saved under `cg169-d768-65k-x1-128-de778bdb` and `cg169-d768-65k-x16-128-growing-98f75f67`. Use `cg169-p65-d768-65x{1,16g}-u{updates}-a` for [scoring](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6). Repeat with d1024 on eight H100s per arm.

Increasing the distant loss factor to 16 at d512 16K gave 0.02802 natural and 0.65237 MRCR. Against the 16× plain loss control, natural short and full losses rose by 0.00338 and 0.00295. Stop this intervention. Compare against the Harrier 4× sampling default before assessing practical gains.

**Selection control.** Run [mrcr_swap](https://github.com/marin-community/marin-logbooks/commit/1835e4e7175870192c85e9b8e84f6b6287feac02) via `mrcr_swap build --corpus choice16.jsonl.gz --out reverse16.jsonl.gz` and the same for 65K. The digests are `620933b83c10e88ee90278c7c7034836dabf7ecc81e97b187276c5d6b7de43ac` (242 altered requests) and `6919b8e76163d4a0433a1b3cd099db2048ba703e24456cb357db8eadf8a25513` (176). These prompts alter only the final ordinal on real MRCR conversations. Keep them separate from official rows. Reuse `mrcr_choice score` with jobs named as before, replacing `c16` and `c65` by `r16` and `r65`. Analyze `mrcr_swap analyze --corpus choice16.jsonl.gz --swaps reverse16.jsonl.gz --pair ORIGINAL REVERSED`.

### 2026-12-23 07:31 UTC - Measure whether changing an ordinal changes the answer

For each real MRCR query and competing answer, condition on the common prefix, then take the difference in log₂ odds for the original versus competing first divergent token when asking for the original versus competing ordinal. Balance the two directions equally and average within each original query before averaging queries. "Both" requires the preferred token to flip correctly. Intervals resample original queries by needle count. All scores are teacher-forced. These edited controls supplement the answer-body perplexity on original rows.

| Window | Base checkpoint | Shift in bits [95%] | Balanced accuracy | Both |
|---|---|---:|---:|---:|
| 16K | d1536 16K | 0.049 [−0.059, 0.165] | 49.89% | 1.73% |
| 16K | d1536 65K | 0.117 [0.024, 0.218] | 51.05% | 4.04% |
| 16K | Qwen 2B | 0.120 [−0.005, 0.243] | 49.93% | 1.88% |
| 65K | d1536 16K with scaling | −0.005 [−0.084, 0.072] | 49.95% | 1.19% |
| 65K | d1536 65K | −0.038 [−0.123, 0.049] | 50.15% | 0.89% |
| 65K | Qwen 2B | 0.157 [0.019, 0.297] | 50.35% | 0.99% |

At 65K Qwen shows a small response to ordinal changes. The gain in that response from additional history is 0.220 [0.040, 0.401] bits. Even there the requested answer almost never beats its competitor in both directions. These are exploratory comparisons on 66 and 48 queries with multiple models. Do not use low answer perplexity as evidence that the model follows the ordinal.

**Training execution.** On [5df31e1](https://github.com/marin-community/marin-logbooks/commit/5df31e1dafc67e189d51e86486a09a2c7798a3eb), `cg169-tr1536-16-x1-c` used 32 H100s, `--mesh 4 1` and `--xla_gpu_shard_autotuning=false`. No checkpoint. Three NCCL snapshots 07:23–07:25 showed two EP8 groups each with one rank at 19 AllReduces and seven at 35. Zero missing ranks, zero tensor activity and no change in counters. Cancelled this run at 07:27. The `-d` retry also sets `--xla_gpu_enable_latency_hiding_scheduler=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES` to test ordering, at a possible throughput cost.

For the d2048 holdout use the [published physical layout](https://github.com/marin-community/marin/blob/f37fbcfec545/experiments/grug/moe_hero_ep/launch_h100_scaling_ladder.py) with 16 four-GPU GB200 tasks in US-EAST-08A. Keep the US-EAST-02A S3 prefix, EP8, CP1, eight replicas, 4,194,304 tokens per update, and the same optimizer and data seed. Run `train --version 2026.12.23 --size d2048 --phase 16k --accelerator GB200 --updates 256 --at-update 8 --at-update 32 --at-update 128 --long-weight 1 --wandb-mode offline --run`, initially with `--xla_gpu_shard_autotuning=false`. Only the placement changes for the scale prediction. Score 8 and 32 before calibrating or scoring the later saves.

### 2026-12-23 07:38 UTC - Test the default mixture and fix two rival predictions

**16× is near the useful end of the length sweep at d512.** The 4× and 64× jobs completed both phases. The 16K 64× child needed a second attempt. Its four permanent saves and final artifact are complete. Use `cg169-p16-d512-16x{1,4,16,64,16g}-u256-a` and `cg169-p65-d512-65x{1,4,16,64,16g}-u128-a` with [these scorers](https://github.com/marin-community/marin-logbooks/commit/dbd1d61d917243c1170c35d0382cca645bbdd9a6). Use `analysis.matched_draws` on identical targets. Pool bytes within each domain, then average domains (books, code and actions at 16K, books and code at 65K). The 4× and 64× training identifiers end in `951ae02a` / `9bdbc3d5` at 16K and `54fd1d59` / `98bff48f` at 65K.

| Mix | 16K short | 16K full | 16K gain | 65K short | 65K full | 65K gain |
|---|---:|---:|---:|---:|---:|---:|
| 1× standard | .74806 | .72208 | .02598 | .84980 | .81990 | .02990 |
| 4× standard | .74774 | .72106 | .02668 | .84931 | .81668 | .03263 |
| 16× standard | .74755 | .71997 | .02758 | .84995 | .81465 | .03530 |
| 64× standard | .74923 | .72148 | .02775 | .85083 | .81552 | .03531 |
| 16× growing | .74810 | .71860 | .02950 | .84845 | .81015 | .03830 |

The linear long-share forecast beat the nearest endpoint at 4×. The observed minus predicted errors are −0.00008 natural BPB at 16K, −0.00025 book / +0.00048 code at 65K. It overshot at 64×, with errors −0.00044, −0.00103 and −0.00297. Carrying 16× won all three extrapolations. MRCR actuals for 4×/64× are 0.59154/0.60105 at 16K and 0.66113/0.68335 at 65K. The extra length bias from 16× to 64× hurt absolute losses at both windows. Stop at 16×.

Compared with 4× standard, 16× growing buys +0.00282 [0.00176, 0.00391] at 16K and +0.00567 [0.00358, 0.00774] at 65K, **10.6% and 17.4%**. The corresponding full loss differences are −0.00246 [−0.00372, −0.00122] and −0.00654 [−0.00851, −0.00462]. Short loss changes +0.00036 [−0.00088, 0.00149] and −0.00087 [−0.00195, 0.00024] remain unresolved. Intervals reflect paired documents, with one training seed per condition.

**Matched inference control.** Nearly all the d512 growing advantage at 16K came from 8K→16K. Apply `--log-scale 8192 0.14 1` to the unmodified standard checkpoint. This reaches about the same global QK strength at 15,360 keys while preserving the standard local QK setting. For 4× and 16×, 4K and 8K losses were unchanged. Full loss fell by 0.00168 and 0.00161. At 16× the result was **0.02919 gain, 0.71836 full, 0.62610 MRCR**. These jobs insert `tail` just before `-u256`. Test this setting unchanged on d768 and d1024. Separately raise the d2048 parent slope from .30 to .40 above 4,608 tokens and check for a reversal, particularly on books.

**Locked next checks.** Before the d1024 65K endpoints, the 8/32/64 rule predicts book/code/MRCR at 128 of 0.01873/0.03708/0.54377 for 1× standard and 0.01941/0.04083/0.54642 for 16× growing. Start from 39,512. For the 4× controls at d768, d1024 and d1536 forecast the d512 differences from 1× of +0.00170 book, +0.00376 code and +0.03204 MRCR, testing against zero change. Repeat at the same budgets and preserve 1× for the original comparison.

For 16K we now have a challenger to the frozen width law. Measure B and D from the prefix exchange at each update. For r = (1 + t/T)⁻¹ᐟ² use B = B₀ + b(1−r) and D = A + (D₀−A)r. Fit one b and T for every small width and one A per mixture by joint least squares. At 256 updates the difference in B between 16× and 1× is 0.00037/0.00006/0.00031 for d512/d768/d1024. D changes by −0.00124/−0.00088/−0.00081. The preliminary fit gives T ≈ 2, b ≈ .00327 and A ≈ .00312/.00182. Before any large pilot scoring this predicts **d1536 .02180/.02298, d2048 .02972/.03090** at 256 for 1×/16×. The original d2048 width law predicts .00178/.00283. These predictions disagree far more than their resampling errors. Keep both and compare to the simple previous-rung baseline. For a second forecast re-anchor both components at 32 and apply the same remaining change.

**New experiments.** [Source 6263037](https://github.com/marin-community/marin-logbooks/commit/62630376c2eec7db15e4a82c028027b341fffcae) launched d2048 as `cg169-tr2048-16-x1-gb-a` with training identifier `cg169-d2048-16k-x1-256-gb200-4b5203ca`. The first permanent save is at 220,796. For the separate d512 16K agent test, add `--agent-weight 3 --code-weight 1.17` to 16× growing (`cg169-tr512-16-x16-agent-a`, `256-growing-54b8d883`). This raises the c13 transcript cluster to about 16.8% from 6.56% while keeping the three code clusters near 22.5%. Compare full and short loss against plain 16× growing. The motivation is the full action BPB deficit of d1536 vs Qwen 2B, of which about 0.019 of 0.024 BPB is already present at short context.

**262K books.** Generate 24 distinct titles with [long_books](https://github.com/marin-community/marin-logbooks/commit/34977cd7ade594e1bd3c6540da0fc789d3717ef7), `--count 24 --exclude` with all previous natural panels and `--out longbooks262-v1.jsonl.gz`. Digest `b66d08cb50418f47747d99d40fb5782b42547de449bae97a071df47aa71b25f9`. No unused PG19 test or validation titles met the length rule. These PG19 train books are new to this study and might have been seen in pretraining. Test the 65K and 262K d1536 models and the 65K model with log slope .20 above 65,536 tokens. Compare 4K and 64K histories to full, keeping prompt plus target within each limit under both tokenizers. Use `cg169-b262-d1536-{65,65l200,262}-a` and `cg169-eB262-q2b-a`.

### 2026-12-23 07:45 UTC - First d2048 measurements and locked recalibration

**The uncalibrated width law failed early.** At 8 and 32 updates in the 1× d2048 run it predicted −0.03292/−0.02245 and measured **0.01143/0.01667**. The corresponding d1024 carry predictions were 0.01477/0.01959. The [component fit](https://github.com/marin-community/marin-logbooks/commit/8daedeafa5c5f4987d629371699a6db0c7be2dd8) predicted 0.00294/0.01820. Its apparently good 32-update forecast hides cancellation. It forecast B = 0.03861 and D = 0.02041 but observed B = 0.02596 and D = 0.00929. The 4K parent under the extension QK setting had B = 0.03613, D = 0.07441. Very rapid recovery removed much more distraction than expected and **reduced** the true-prefix contrast. At 32 updates the short and full losses of 0.44371 and 0.42705 beat the active-size Qwen 2B reference, but gain trails by 0.01748 [0.01456, 0.02073].

| Use 32 updates to forecast d2048 1× | 128 | 256 |
|---|---:|---:|
| Carry 32 | .01667 | .01667 |
| Re-anchored width curve | .01979 | .02127 |
| Re-anchored B minus D | .02007 | .02110 |

These numbers precede scoring either later checkpoint. The [published protocol](https://github.com/marin-community/marin-logbooks/commit/5d45c6d047ede9348bebb0a6001e73ce8c539303) uses jobs `cg169-{p,s}16-d2048-16x1-u{8,32}-a` on four H100s per evaluation. The s jobs use the exchanged panel and `--conditions swapped`. Run `component_forecast forecast --root scratch/scores --corpus swap16-marin.jsonl.gz --target d2048 --weight 1 --calibrated` and `scaling --root scratch/scores --corpus panel16.jsonl.gz --target d2048 --weight 1 --calibrated`. Repeat with `report` in place of `forecast` and `--verify` for scaling after the remaining scores arrive.

**Transfer of inference interventions.** With fixed 16× standard training the same .14 slope beyond 8K improved gain by .00161 at d512, .00082 [.00032, .00134] at d768 and .00027 [−.00022, .00074] at d1024. The short losses are identical by construction. On the d2048 parent, `--log-scale 4608 .40 1` brought gain to −.01459, .00209 better than .30 but substantially behind even 8 updates. At d1536, the synchronous 32-H100 trial stalled with equal NCCL counts on each group, no tensor activity and no checkpoint. Cancelled at 07:42. Use GB200 for these larger training tests and keep the H100 evaluators unchanged.

**262K on 24 long books.** Full BPB was .87671 on the d1536 65K weights, .84862 with the frozen scaling adjustment, .83719 after 262K training and .91132 on Qwen 2B. With a 4K control the respective gains are −.01430, .01379, .02769 and .05468. With a 64K control they are −.03124, −.00315 [−.01320, .01096], .01103 [.00046, .02788] and .01865 [.00672, .03505]. Inference scaling recovers 66.5% of the 64K→262K gain change, but leaves no clear positive marginal value beyond 64K. The original MRCR gains overstated transfer to natural text. See the panel and exposure limitation above.

### 2026-12-23 07:51 UTC - Check 128 and forecast 256 on d2048

On 1× at 128 updates, natural 16K gain was **.02078** (short .44350, full .42272). [Prior predictions](https://github.com/marin-community/marin-logbooks/commit/3f1b398b4c3a88492e52f12587d09f83e724f232) from step 32 missed by .00099 using the width formula and .00071 using the components, compared with .00411 for carrying step 32. Carrying d1024 at this budget missed by .00133. B = .02652, D = .00574, within .00053 each of the recalibration. The 8/32/128 inverse-root fit projects **.02124** natural at step 256 (book .00815, code .04149, agent .01409) and .37118 MRCR. Freeze before scoring the completed 221,044 checkpoint. The matched 16× pilot is `cg169-tr2048-16-x16-gb-a` at [6263037](https://github.com/marin-community/marin-logbooks/commit/62630376c2eec7db15e4a82c028027b341fffcae) with identifier `cg169-d2048-16k-x16-256-gb200-e20d4b0d`.

**65K and width.** d1024 book/code/MRCR gains were .01904/.03753/.54118 at 1× standard and .01983/.04115/.54685 at 16× growing. Mean book/code gain improved .00220 [.00080, .00357] or 7.8%. Full loss changed −.00198 [−.00334, −.00060], short +.00022 [−.00054, .00100]. Across the six 65K 1× standard and 16× growing trajectories for d512/768/1024, the inverse-root 8/32/64 fit has .000633 mean absolute error on the book/code average at 128, versus **.000620** for holding 64 and .000687 for log steps. Holding 64 also wins on MRCR. The dose rule was better than carry at 16K and has no clear advantage here.

The gain advantage at fixed 128 updates shrinks from .00840 to .00500 to .00220. The paired difference between d1024 and d512 is −.00619 [−.00863, −.00379]. A new exploratory log-log regression of this advantage against active non-embedding millions N gives .06408 N⁻⁰·⁶⁵, or **+.00115 at d1536**. Compare with the previously recorded d512 transfer (+.00840), the d1024 effect and zero. There are only three widths. To distinguish fixed token budget from phase fraction, lengthen d768 to 384 and d1024 to 1024 updates with the original optimizer schedule. These correspond approximately to d512's 128 updates per active parameter. A constant phase-fraction effect predicts +.00840 in both cases. The fixed-update effect predicts +.00500 and +.00220 respectively.

**Secondary tests.** d1536's 16K production checkpoint gained .00022 [−.00017, .00060] from .14 beyond 8192. For the d512 16K c13-enriched arm the 128-step agent full loss fell by .00102 while book loss rose .00256. The inverse-root 256 predictions are .02938 natural and .62137 MRCR. Use suffix `16ga` in place of `16g` for the scores. Check the final checkpoint before making a decision.

### 2026-12-23 07:59 UTC - First large held-out budget, d2048 at 256

**Measured .02172 BPB** at 1×, with natural short .44293 and full .42121. The original width law missed by −.01994, B−D by +.00800, and the previous-width carry by +.00120. The [32-step forecasts](https://github.com/marin-community/marin-logbooks/commit/3f1b398b4c3a88492e52f12587d09f83e724f232) missed by −.00045 and −.00061. The [three-point inverse-root fit](https://github.com/marin-community/marin-logbooks/commit/aec08c3e9bd98a87d1f5d4a9d64c0808822afc93) missed by −.00047. Over both subsequent saves, mean absolute errors are .00072 for re-anchored width, .00066 for re-anchored B−D, .00127 for the previous width and .00458 for carrying 32. Only one independent large trajectory so far. At 256 the d2048 contrast is B = .02624 and D = .00452. The extra 128 updates lowered full BPB by .00151 and short by .00058. MRCR gain is .36815 and greedy lookup 64/64.

Compared to Qwen 2B, d2048 has better full BPB by .05734 and a **gain deficit .01243 [.00989, .01527]**. Compared to Qwen 35B-A3B, it has worse full BPB by .04053 and a gain deficit .00717 [.00535, .00893]. Compare both at identical target bytes again on the stricter evaluation panel after choosing a recipe. Test where the gap arises with the [per-token scorer](https://github.com/marin-community/marin-logbooks/commit/e1c1d74e8bf089e380a4373d7892fadad3c8ad26), `--token-losses --conditions 4k full --sources book code agent`. Use `cg169-t16-` in place of `cg169-p16-` on d512/d1024 16× and d2048 1×, plus `cg169-t16-q2b-a`.

**Additional forecasts.** For 4× at 65K freeze step 128 book/code/MRCR forecasts .01550/.03692/.61144 at d768 and .01956/.03933/.54519 at d1024 before scoring either endpoint. At [2ead764](https://github.com/marin-community/marin-logbooks/commit/2ead7642e8098ed1fa9eba625b3588d01e48367b) extend each d768 65K pilot with `--continue-after 128 --updates 384 --at-update 8 --at-update 32 --at-update 64 --at-update 256`. Repeat at d1024 with 1024 updates and also save at 512. These runs restore the original final state into a new artifact and retain the original data offset and learning-rate schedule. Extrapolating all of 8,32,64,128 with the inverse-root fit gives .02604/.03053 at d768 (1× standard / 16× growing) and .02916/.03101 at d1024. Log updates gives .02681/.03105 and .03244/.03319. Compare with holding 128 and the fixed fraction hypothesis above.

**Stop the c13 reweighting probe.** At d512, 256 updates yielded .02924 natural gain, .61651 MRCR. Against 16× growing, agent full BPB rose .00085 and overall full BPB rose .00064. Code improved .00299 but books worsened .00405. Greedy lookup improved from 32/64 to 40/64. These results do not support targeting the agent BPB gap by sampling more of that cluster.

### 2026-12-23 08:00 UTC - Repeat the d2048 calibration under higher exposure

The d2048 16× 16K run measured .01278 and .01791 gain at 8/32 updates. At 32, the .00124 [.00077, .00175] difference from 1× comes from .00075 lower long loss and .00049 higher short loss. B is .02616 (+.00020) and D .00825 (−.00104). On the same code and panels with `--weight 16`, freeze the 128/256 forecasts of **.02118/.02273** from the re-anchored width law and **.02144/.02251** for B−D. The latter predicts B .02655/.02666 and D .00511/.00416. Both should beat carrying .01791 forward. Compare with .02269/.02404 for the previous rung.

From the 4K handoff, the component model predicted .00365 and .01918 for these first two saves, and .03861/.01943 for B/D at 32. Its cancellation error recurred. The original fixed-width formula also failed at the two early saves. The 1× comparison and the 16× comparison share a parent, panel and shuffle seed.

### 2026-12-23 08:08 UTC - Blind 256-update predictions and shared byte spans

The 16× d2048 run measured .02152 natural gain at 128 updates. Exchanged prefixes give B .02637 and D .00485. B−D calibrated at 32 updates forecast .02144. The inverse-root fit through 8, 32 and 128 now predicts **.02206 natural and .37230 MRCR** at 256. Keep the prior 32-step forecasts for evaluation as well. For d768 the same three-point fit predicts **.02187/.53295** for the Harrier 4× standard recipe and **.02357/.53484** for 16× with growing queries. These numbers precede evaluating the three endpoints.

On d2048 1× at 256 vs Qwen 2B, the gap in natural gain is .01243 [.00989, .01527] BPB. Labeling aligned segments by 16-byte suffix at the last byte, .00253 [.00134, .00392] comes from matches confined to distant history and .00044 [.00014, .00075] from recent matches. The remaining .00946 [.00757, .01157] accounts for 76% of the gap. This grouping can miss phrase openings. Repeat the published `attribution` procedure with `--match span --ngrams 4 8 16 32 64` to also count anchors anywhere inside a repeated phrase. Both classifiers describe observed text after scoring. Neither is a predictor available at generation time.

### 2026-12-23 08:14 UTC - Second d2048 endpoint and first comparison with Harrier defaults

At 16×, d2048 at 256 updates gave **.02240 natural gain**. Short and full BPB were .44318 and .42077, B .02640, D .00400, MRCR gain .36783. The [two forecasts calibrated at 32](https://github.com/marin-community/marin-logbooks/commit/6f079590330b0811a9298f876c6d5d1097279c61) were .02273 and .02251. The [inverse root through 128](https://github.com/marin-community/marin-logbooks/commit/06e95b85c6be4f893565c251124bd823148ac913) predicted .02206. Carrying d1024 gave .02404 and uncalibrated B−D gave .03090. Over both 1× and 16× runs and both prospective horizons (128, 256), the mean absolute errors for the calibrated width model and calibrated B−D were approximately .00053 and .00038 respectively. Shared parent and panel, two recipes, one shuffle seed. These are empirical errors on a small set of related forecasts.

The 1×→16× gain change is +.00069 [.00017, .00123]. Short BPB rose .00025 [−.00027, .00077], full fell .00044 [−.00098, .00009]. D2048 trails Qwen 2B by .01174 [.00925, .01455] gain and leads by .05778 full BPB. The real MRCR gap is .06835 on gain, with a .06919 advantage on short loss and only a .00084 advantage on full loss. Evaluating a different target at each history would obscure this distinction.

| Panel at fixed budget | Harrier 4× gain | 16× growing gain | Difference [95%] | Change in short BPB | Change in full BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| d768 16K, 256 | .02216 | .02366 | +.00149 [.00063, .00238] | +.00027 | −.00122 |
| d768 65K, 128 | .02707 | .03090 | +.00383 [.00202, .00577] | +.00104 | −.00280 |
| d1024 65K, 128 | .02959 | .03049 | +.00090 [−.00060, .00228] | +.00039 | −.00051 |

The d768 65K short regression has a paired interval [.00002, .00205]. Check it after a longer budget. The 16K d768 MRCR gains were .51563 and .53125. At 65K the d768 4× (books, code, MRCR) endpoints were .01609, .03805, .60136, and d1024 4× gave .01972, .03946, .54234. The 65K summary averages books and code only.

**Attributing the gap.** [Including phrase openings](https://github.com/marin-community/marin-logbooks/commit/06e95b85c6be4f893565c251124bd823148ac913) changes the estimate. At 16 bytes, distant-only phrases contribute .00360, recent .00201 and other .00682 to the .01243 difference between d2048 1× and Qwen 2B. Corresponding first-byte values are .00339, .00207 and .00697. A copying intervention could in principle help a minority of the gap directly.

Test a normalized suffix cache on the 16K natural development panel. Run `suffix_cache --corpus panel16.jsonl.gz --scores JOB.jsonl` for `cg169-t16-d{512,1024}-16x16-u256-a`. Select order and interpolation weight to maximize mean gain change across the two widths with no 4K regression. Freeze before checking d2048 and Qwen. This is an inference-only diagnostic. Keep all comparisons of native models separate.

The [launch table](launches.md) records the first 341 scripted attempts with source commits, checkpoint paths, input hashes and flags. The d1536 1× and 16× trials use train7 with `--accelerator GB200 --mesh 4 1` after the H100 stalls. All evaluations still use H100s.

### 2026-12-23 08:16 UTC - Choose an inference diagnostic on smaller models

The [suffix cache](https://github.com/marin-community/marin-logbooks/commit/fc31ea39376121798f368353b5352388fb79812a) selected one-token histories and weight 1/256, improving natural gain by .001021 at d512 but worsening d1024 by .000094. Neither short loss changed. Check `--orders 1 --weights .00390625` with `cg169-t16-d2048-16x1-u256-a` and `cg169-t16-q2b-a`, keeping the guard at 4608 tokens. Stop if the effect fails to transfer.

On the d768 65K continuation at 256 updates, 4× standard and 16× growing gains were .02701 and .03084. The advantage .00383 [.00207, .00575] still includes a short-context loss regression of .00097 [.00011, .00185]. Continue to the locked 384-update endpoint.

### 2026-12-23 08:22 UTC - Increase the forecast horizon

**Corrections and limits.** Only the step-32 measurement anchors the two calibrated curves. Step 8 checks the blind predictions. The first 16K exposure comparison is encouraging but the active-parameter comparison to Qwen still leaves a clear gap. The [locked suffix cache](https://github.com/marin-community/marin-logbooks/commit/7fc2c970df858bd40fb8ae4225b0c20f1a7107af) changed gain by −.000446 [−.000539, −.000336] at d2048 1× and −.000417 [−.000524, −.000287] at Qwen 2B. Its effect on short BPB was zero at d2048 and +.000013 at Qwen. Stop it here.

**New 16K predictions.** At d1024 16× growing the 8/32/128 fit predicts .02430 gain and .47714 MRCR at 256. For d2048 at 256 the estimated 4× long-document share interpolates the 1× and 16× gains to .02205. Adding the mean of the d512 and d768 growing effects scaled inversely in width to the d2048 16× baseline predicts .02288 for 16× growing. Verify before choosing a recipe. Use train8 to run 4× through 2048 updates (8.59B tokens) with saves 8, 32, 128, 256, 512 and 1024 on GB200. The 4× job is `cg169-tr2048-16-x4-to2048-gb-a` and the artifact ends in `486cb765`. Two d1536 16K EP8 CP1 jobs stalled on GB200 after compilation. Both had no checkpoint and idle HBM on the sampled task, with no NCCL mismatch reported. Canceled both exact jobs. Change the layout for the next trial.

**Compare longer budgets.** Use `horizon --corpus panel65.jsonl.gz --updates 8 32 64 128 --target 384` for d768, with `--series ARM FILES` per arm in order 4, 1, 16g and each file `cg169-p65-d768-65xARM-uN-a.jsonl` in increasing update order. Transfer the effect with `--donor ARM FILE` on d512 at 128. At d1024 change the target to 1024. Verify with `--verify ARM FILE --resume CHILD_ID PARENT_ID` for the matching continuation. IDs include the hashes in the run index. Keep the prior 1× and 16× growing predictions, and evaluate each against holding 128. Repeat on d2048 at 16K with 8,32,128,256 as inputs for 512,1024 and 2048. Use no donor for this extrapolation. Report benefit in short and full losses as well as gain.

**Second stage.** To isolate 65K training at d2048 before the production 16K parent is available, use a common shorter parent at 222836 = 220788 + 2048. Use `--from-16k 4 2048` with `--from-16k-at-update` for each of the six intermediate saves above. Preserve the optimizer, schedule and absolute step. Use a fresh common 65K shuffle seed 65536 to avoid deterministically replaying the early stream. Documents can still recur. This is a different training history and learning-rate position from the full ladder.

**MRCR audit.** All 114 originals match the pinned OpenAI data. For these development probes the short budget limits the prompt, and the gold continuation can push total input past 4096. At 16K three Qwen examples cross 16384 tokens. The nonce boundary uses separate prompt and target tokenization. Use `mrcr_tree --corpus choice16.jsonl.gz --swaps reverse16.jsonl.gz --pair ORIGINAL REVERSED` for both `cg169-{c,r}16-d1536-16-a` and `cg169-{c,r}16-q2b-a` and repeat at 65K. An exploratory calculation on those development files found near-chance constrained ordinal selection. The script checks this retrospectively. This diagnostic uses edited ordinals as well as original ones. It never enters the original-answer perplexity estimate.

### 2026-12-23 08:24 UTC - Freeze the matched-budget comparison to Harrier 4×

These [horizon fits](https://github.com/marin-community/marin-logbooks/commit/ab30fa950621e3f289fdf027b3cb1d37ec65e54c) use only the first 128 updates. The 256 intermediate for d768 is already known, so only the final 384 test remains prospective. No d1024 scores after 128 yet. The 4× forecast and difference to growing at each final budget are:

| 65K, target | Hold 128 (4×, difference) | Inverse root | Log updates | Same fraction of training, d512 effect |
| --- | ---: | ---: | ---: | ---: |
| d768, 384 | .02707, +.00383 | .02699, +.00354 | .02799, +.00306 | +.00567 |
| d1024, 1024 | .02959, +.00090 | .03084, +.00017 | .03477, −.00158 | +.00567 |

The [all-ordinal companion](https://github.com/marin-community/marin-logbooks/commit/ab30fa950621e3f289fdf027b3cb1d37ec65e54c) reproduces the exploratory result. At 16K, d1536 and Qwen 2B select the right answer 29.17% and 29.17% of the time, with path cross-entropies of 3.16 and 4.14 bits per request. At 65K the corresponding results are 29.17%, 29.69%, 3.25 and 4.01 bits. Uniform answer choice averages 29.17% and 2 bits across the balanced needle strata. Greedy selection is restricted to the candidate tree, with ordinals equally weighted within each conversation. Even this restricted task is hard. Keep the body perplexity separate.

**Schedule note.** The first 65K update at the planned short handoff uses 4.89088% of peak. At the stock handoff it uses 1.55017%. Both use the same linear decay. Report this as a separate schedule. Check a rate-matched arm where possible. At d768, test 4× growing to separate the attention effect from the sampling effect.

### 2026-12-23 08:33 UTC - A longer d768 budget and a new inference test

At **384 updates** the d768 65K runs measure .02592 (1×), .02783 (4×), .03175 (16× growing). The [frozen comparison](https://github.com/marin-community/marin-logbooks/commit/f39fa728b12d215b9b5f8b07c431710d33565342) favors carrying the 128-update recipe effect forward. The 16× growing gain advantage over 4× was +.00392 [.00229, .00557], 14.1%. The absolute errors were .00008 holding the earlier advantage, .00038 for inverse root, .00086 for log updates and .00175 transferring the d512 effect at a comparable fraction of training. Short loss changed by +.00042 [−.00034, .00114] and full by −.00350 [−.00506, −.00205]. MRCR gains were .58381, .60084 and .62023. The intervals hold the training seed fixed. This evidence favors measuring the effect early on the target width over transferring it from d512.

At d1024 16K, 16× growing gained .02501 at 256 versus .02430 predicted. Against 16× standard the improvement .00098 [.00049, .00144] includes a .00062 [.00032, .00092] short regression and .00036 [−.00006, .00075] full improvement. For 4×, the three early saves now predict .02292 natural and .47905 MRCR at 256.

**Additional tests.** [Context-aware decoding](https://arxiv.org/abs/2305.14739) suggests checking the strength of the logit change associated with the extra history. For each prediction use z = z_recent + a (z_full − z_recent) and normalize over the entire vocabulary. The existing head is linear. Combine hidden states in FP32 before projecting at model precision. Both inputs see exactly the preceding target tokens. Scales zero and one are the original endpoints. Use `measure --conditions 4k full --sources book code agent --context-scales 0 .25 .5 .75 .875 1 1.125 1.25 1.5 2`, then `logit_scale SCORES --corpus panel16.jsonl.gz`. Select by mean full BPB on d512 and d1024 standard 16× training, then transfer to d2048. This inference diagnostic uses two passes and keeps short scoring unchanged.

[Qiao et al.](https://arxiv.org/pdf/2610.29352) fit long-context performance on reference-selected tokens. Our main endpoint remains paired loss on all bytes. Use the new `--lr-multiplier` to probe optimization speed separately from data exposure, retaining moments, step, relative rates and schedule. Try d512 at 2× on the standard 16× mixture first. A second d2048 65K rate control of .31648 matches mean rate over the first 128 updates of stock 65K.

**Execution.** The d1536 16K H100 EP2 CP4 test stalled before update 8 with six communicators reporting mismatches and identical progress snapshots 40 seconds apart. Canceled at 08:31. One further EP8 CP1 control uses explicit CUDA launch blocking on the coordinator to test whether overlap is responsible. No change to vLLM settings.

### 2026-12-23 08:39 UTC - Can two neighboring mixtures predict 7.52B more tokens?

Before reading any d2048 4× score, lock a prediction for the 2048-update endpoint. The 8- and 32-update evaluators have been submitted. The 128+ evaluations are still withheld. At each of t = 8, 32, 128, 256, estimate 4× by interpolation `x1 + .48338 * (x16 - x1)` with the original standard-query trials. Use `analysis.matched_draws` and `dose.extrapolate` on that series. The four inferred gains are .0120817, .0172682, .0211372 and .0220487. All values below use the same original 16K panel and no new targets.

| Forecast | G512 | G1024 | G2048 | Short BPB at 2048 | Full BPB at 2048 | MRCR gain at 2048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hold interpolated 256 | .022049 | .022049 | .022049 | .443047 | .420999 | .367993 |
| Inverse root | .022461 | .022905 | .023220 | .442867 | .419648 | .375276 |
| Log updates | .024712 | .026736 | .028761 | .441727 | .412967 | .394921 |
| Width law at interpolated 32 | .023220 | .024176 | .024882 | | | |

**Primary decision.** Does 2048 vs 256 buy at least .001 natural gain, with lower full BPB and at most +.0005 short BPB? These are proposed engineering tolerances for this study. Use the paired intervals to distinguish evidence from a borderline point estimate. The inverse-root model predicts yes (+.001171, −.001351 full, −.000180 short). Report the absolute error difference versus the hold forecast under paired resampling. Use 512 and 1024 as descriptive checks only.

**Calibration.** The width model interpolates the two plateaus, A = .02664533, T = 41.93306. Forecast by A + (G32 − A) √((T + 32)/(T + t)). Repeat with the actual 4× step-32 score. A simpler alternative sets T = 0 and A = .02406 (mean endpoint of the six small 16K pilots). This rival was suggested after seeing the other d2048 runs and needs the prospective check. For 16× growing use the same size time constant and the 16× standard plateau plus .00048, measuring the anchor under the growing settings. Also compare to directly fitting each measured trajectory through 256 without updating that fit at 512 or 1024. Keep the 16× growing recipe effect separate from the extra-update decision.

**Intermediate 65K check.** At d1024 step 256 the book/code gains were .02902 (1×), .03007 (4×), .03188 (16× growing). The latter advantage over 4× was .00181 [.00041, .00324], with short −.00009 and full −.00189. The previously locked 1024-step predictions remain unchanged.

### 2026-12-23 08:44 UTC - Test a fixed dose of synthetic repetition

Test a single training change on d512, 16K, 16× standard, with 256 updates and saves at 8, 32 and 128. Set `--replay-fraction 0.02`. In sufficiently long documents replace approximately 2% of tokens with nonoverlapping copies of 64-token spans ending at least 4608 tokens earlier in the same document. Mask the two splice predictions and redistribute their mass over the copied block's interior. Preserve document boundaries, masks and source text of the copies. This changes the context available downstream and reduces the number of distinct training tokens. Compare natural gain and both losses against the original step-matched run. Increase the budget only if full loss improves and the short penalty is small. No MRCR text enters the generator.

At d768 65K, fill in the 4× growing and 16× standard controls. The latter runs directly for 384 updates with the same schedule and saves 8, 32, 64, 128, 256. The d512 2× learning-rate and d2048 2048-update 4× standard trials are also live.

**Diagnostic and validation plan.** Adapt the [Qiao et al. selector](https://arxiv.org/pdf/2610.29352#page=4) using an independent checkpoint and the paired recent suffix. Run `reference_tokens --corpus panel16.jsonl.gz --selector cg169-t16-q35-a.jsonl --reference cg169-t16-d2048-16x1-u256-a.jsonl --candidate cg169-t16-q2b-a.jsonl`. Keep only exact token-aligned byte spans for the subgroups and include the remainder separately to preserve the total. Qwen 35B and 2B share tokenizer and model family, so any advantage on the selected subset requires caution.

On the untouched strict 16K panel, test the [blind budget prediction](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) by transferring only the predicted 256→2048 change (+.001171 gain, −.000180 short, −.001351 full), without adjusting the absolute level from development. Test against zero change with paired documents. For a positive predicted change c, this beats zero in absolute error exactly when the observation exceeds c/2. Record uncertainty on that comparison. Freeze recipes before scoring this panel.

### 2026-12-23 08:47 UTC - Anchor the default d2048 trajectory

The [blind interpolation](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) for 8 and 32 updates gave .012082 and .017268. Observed .012364 and .017374 (4K/full .443912/.426537 at 32). Plugging only that last gain into the two locked formulas gives:

| 4× natural gain | 128 | 256 | 512 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width-dependent recovery | .020530 | .022027 | .023258 | .024204 | .024902 |
| Single mean, inverse root | .020717 | .021696 | .022389 | .022878 | .023224 |

Use the five checkpoints to check curve shape. 2048 remains the main budget test. For d768 65K 4× growing, 8/32/64 → 128 predicts .01686 on books, .04261 on code (mean .02973) and .62449 on MRCR. The 16× standard run to 384 will complete the factorial comparison.

**D1024 16K.** At 256 the Harrier 4× model gave .02320 natural (.02292 forecast) and .47682 MRCR. Versus this baseline 16× growing improved gain .00182 [.00118, .00246], but +.00130 [.00058, .00206] was higher short loss. Full BPB changed −.00051 [−.00121, .00020]. The short cost exceeds the proposed tolerance. Keep both quantities visible in all comparisons.

**Logit scale.** The [two-pass grid](https://github.com/marin-community/marin-logbooks/commit/7de7deb3b58882e6193edbb8b53ee640437f7a3e) selects **.875** at d512 and d1024. Extra gain vs the native endpoint within the same job was .000095 [−.000318, .000475] and .000351 [.000080, .000628]. Increasing to 1.125 hurt by .000963 and .001165. Use `--context-scales 0 .875 1` at d2048 16× 256. The scale-one scores differ slightly (about .00002 at d1024) from the independent run with a different batch shape. Use the paired endpoint.

**Operational update.** Explicit `-e CUDA_LAUNCH_BLOCKING 1` allowed the 32 H100 EP8 CP1 d1536 16K pilot to reach its first intermediate saves. Use this setting for both arms. The extra save at 16 distinguishes the new artifact and stays outside the original forecast.

### 2026-12-23 08:53 UTC - Test calibration on the two widest models

d1536 1× at 16K now runs on 32 H100s with EP8, CP1 and synchronous CUDA launch. G rose from 0.00909 to 0.01644 in updates 8–32. The 32-step recovery model forecasts 0.02021 and 0.02170 at 128 and 256. The component fit gives 0.01958 and 0.02054. Compare with simply keeping 0.01644. At 32, the exchange control gives benefit 0.02520 less distraction 0.00876.

For d2048 4× at 16K, update 128 gave 0.021279 vs 0.020530 predicted from update 32. The three-point inverse root forecasts update 256 at 0.021730 (books 0.008968, code 0.041706, actions 0.014516, MRCR separately 0.372319). Keep both earlier forecasts intact.

With d768 at 65K, 4× with growing attention gave 0.03045 at update 128 vs 0.02973 forecast. Relative to plain 4×, gain changed +0.00339 [0.00183, 0.00504], short BPB −0.00001 [−0.00040, 0.00039] and full BPB −0.00340 [−0.00492, −0.00194]. Thus we can obtain most of the 16× growing improvement with the original mixture. Continue to 384 updates and test other widths. The 16× growing contrast had a larger short cost (+0.00104).

On the d2048 16× endpoint, the previously selected two-pass scale 0.875 raised G from 0.022348 to 0.022669, a gain of 0.000321 [0.000082, 0.000551]. This is a small calibration effect that requires both forward passes. Keep it separate from the one-pass scores.

### 2026-12-23 08:57 UTC - Add an independent cross-length code check

The [package sampler](https://github.com/marin-community/marin-logbooks/commit/064f5a3f115b3086a6fae31b00252e37a36bb818) took one 240-token continuation from each of 46 eligible public Python wheels in the pinned environment. Run `uv run --offline --no-sync python -m logbooks.169-mochiko-context.package_code --exclude panel16.jsonl.gz panel65.jsonl.gz holdout16.jsonl.gz --out-65k package65.jsonl.gz --out-16k package16.jsonl.gz --manifest package.json --download-tokenizers`. The 48,232 target bytes and 4K histories are identical at the two lengths. The 16K prompt also matches byte for byte. No exact target collisions with the original, action, additional book or strict panels. Distribution sources can overlap pretraining. Use only for transfer, including 16K→65K on the *same* targets.

| Corpus under the study's `corpus/` prefix | Decompressed SHA-256 |
| --- | --- |
| `package16k-0e319815.jsonl.gz` | `0e3198152504a1345abe4efc9ab1aaf361637ace80b244810d84dd638dadba0b` |
| `package65k-a0a5bc20.jsonl.gz` | `a0a5bc20e79281e3c035e0031176cd7118ad54a3acb6ccf17e8fafedae05541b` |

**Reference-selected tokens.** Of 43,650 selector tokens, 427 met the low-full-loss/high-gain rule. 409 from 79 documents aligned exactly in all three models. These account for .00165 [.00078, .00263] BPB or 13.3% of the natural gain difference (Qwen 2B minus d2048 1×). Other aligned tokens account for .01028 [.00850, .01212] and unaligned spans .00050 [.00012, .00097]. The selected group has a mean full loss of 1.39 nats in Mochiko and 1.49 in Qwen, against 4.93 and 5.65 with recent history. Bigger gain need not mean a better long-input model, even on these selected tokens.

**Next 65K predictions.** At d768 16× standard, the first 8/32/64 observations predict .01626 books, .03773 code and .61494 MRCR at 128 updates. At 4× growing the 8/32/64/128 inverse-root forecast for 384 is .03027 on books and code (+.00327 vs plain 4×), compared with .03045 (+.00339) by holding 128 and .03086 (+.00287) by log updates.

### 2026-12-23 08:59 UTC - Check the default at d2048 and lock its long forecast

At d2048 4×, the 16K natural gain at 256 is **.022134** (short .442925, full .420791). Error was −.000107 for the [32-update width model](https://github.com/marin-community/marin-logbooks/commit/fdf56ab6ed1bf7e8e1ecc536d01f4466ac99b513) and −.000404 for the [three-point fit](https://github.com/marin-community/marin-logbooks/commit/f9fa4b6379d621d9c5346b0368b2f70b1a6e2d29). At the same 256 updates, increasing long weight from 4× to 16× gave +.00027 [−.00020, .00076], short +.00025 and full −.00002. Little evidence to increase exposure alone. MRCR gains for 1× / 4× / 16× are .36815 / .36878 / .36783.

The [direct fit](horizon.py) to 8/32/128/256 predicts the following. The earlier [blind budget prediction](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) remains primary.

| Model | 512 | 1024 | 2048 | 2048 short | 2048 full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hold 256 | .022134 | .022134 | .022134 | .442925 | .420791 |
| Inverse root | .022538 | .022974 | .023283 | .442598 | .419315 |
| Log updates | .02476 | .02675 | .02874 | | |

The inverse-root forecast implies +.001149 from step 256 to 2048. Its [.01786, .02926] interval describes panel uncertainty in absolute level. Use *paired* errors when comparing forecasts, since panel noise is shared. Use `horizon --updates 8 32 128 256 --target 2048 --series 4 ...` with the four `cg169-p16-d2048-16x4-u*-a` scores.

At d1536 1× step 128, G = .02002 (short .49875, full .47873, B .02605, D .00604). Width prediction .02021 and component prediction .01958. Predict step 256 at .02111, MRCR .38589 using the three-point inverse root. At d512 16×, predict step 256 G = .02876 with twice the LR and .02887 with distant replay. Test d1024 65K growing attention alone at 4× up to 1024 updates with checkpoints at 8/32/64/128/256/512.

### 2026-12-23 09:06 UTC - Compare longer training and isolate two false leads

d2048 at 512, 16K 4×, measured .022718 natural gain vs .022461 from the other mixtures, .022538 from the direct inverse-root fit and .02476 from the direct log fit. From 256, gain rose .000585 [.000136, .001075], short BPB changed −.000069 [−.000599, .000443], full −.000654 [−.001190, −.000133]. The cross-mixture inverse root beat the cross-mixture hold by .000413 [.000041, .000645] absolute error. This is an intermediate check. The MRCR result favors holding steady (.36799 actual, .36799 hold, .37237 inverse root). At 512 d2048 still trails Qwen 2B by .01143 [.00898, .01423] in natural gain. Its full BPB is lower by .05842 on average and lower in all three domains.

At d512 16× 16K, doubling the learning rate raised gain .00040 but damaged both short (+.00516) and full (+.00476) BPB. With 2% same-document replay, short/full changes were +.00080/+.00052, gain +.00028 [−.00022, .00075]. Measured .02799 and .02787 vs .02876 and .02887 predicted. Replay *did* improve OpenAI MRCR gain .03960 [.03287, .04687] with full BPB −.03851. Yet random lookup gain fell .07497, and book and code losses worsened. Drop these two settings for natural text.

At d768 65K 128, the matched 16× standard pilot gave .02766 (forecast .02700) and .61303 on MRCR (.61494 forecast). Relative to 4× standard, short/full changed +.00114/+.00055. At either temperature increasing long weight alone made full loss worse at the point estimate. Compared to their respective fixed controls, growing attention gained .00339 at 4× and .00324 at 16×. Test the full factorial at d1024 too.

### 2026-12-23 09:07 UTC - Predict 65K treatment effects across widths

Use [width_effect](https://github.com/marin-community/marin-logbooks/commit/ea2fc56d012b40feb02c9e87e45d5adae884dae8) as in its example, for d1536 and d2048. Freeze candidate minus reference at 128 updates. Average the signed donor effects times √(donor active parameters / target active parameters), using d512, d768 and d1024. Equal weight to books and code. This is a hypothesis chosen after seeing donor scores. For the primary contrast the two forward backtests have MAE .00090 vs .00239 for carrying the last width. At d1024, zero would have beaten this projection. Test against both baselines on the next widths, plus carrying the target's own step-64 contrast. These document bootstrap intervals condition on the formula and training runs.

| Target | 16× growing vs 4× standard [95%] | Predicted short | Predicted full | 16× growing vs 1× | 4× vs 1× |
| --- | ---: | ---: | ---: | ---: | ---: |
| d1536 | +.001020 [.000566, .001497] | +.000138 | −.000882 | +.001599 | +.000579 |
| d2048 | +.000654 [.000363, .000960] | +.000089 | −.000566 | +.001025 | +.000371 |

The d2048 shortened parent is a distinct transfer test. Compare matched rates within each contrast. Keep 4× growing as an attention-only control. For attribution exchange only history **earlier than 16K** within source, retaining target and position, and use 16K as the recent anchor. Check the genuine-history benefit, cost of distractors, and both losses. Compare with the rescaled, untrained 16K parent. Use common attention settings as a cross-check for differences in trained weights.

At d768 try transferring loss weight within each long document to predictions near the end of 65K inputs. Hold 4× sampling and growing attention fixed. Keep weights through 16,384 visible keys unchanged, conserve each document's total, and give predictions above 49,152 keys three times the relative weight of those between the two thresholds. Check the first 128 rows before training. Advance on lower full loss, short cost under .0005 and no material damage to intermediate windows.

Build the [exchanges](https://github.com/marin-community/marin-logbooks/commit/ea2fc56d012b40feb02c9e87e45d5adae884dae8) with `prefix_swap build --corpus panel65.jsonl.gz --sources book code --tokenizer TOKENIZER --recent 16k --out swap.jsonl.gz`. Use `--conditions swapped` and analyze with `--recent 16k`. Decompressed SHA-256 for Marin is `1ca4df033f3f2fa7bf8c3cc2c89bb9dec07130dd680b310eab0cca17a9db5501`, and Qwen `63dfaa2c6c8a5285d0f31cb268285ca2242c4b4ee187300767829299a7f40938`. Each uses 48 books and 31 packages. Swaps keep 16–115 additional tokens in Marin and 16–3954 in Qwen beyond the retained suffix to keep the original position, token boundaries and whole donated prefixes. These controls are tokenizer-specific.

### 2026-12-23 09:13 UTC - Protect performance at intermediate windows

At d768 65K 4×, step 256, growing queries helped at 4K (−.00028 BPB), 32K (−.00079) and full (−.00383), yet at 16K loss rose .00135 [.00053, .00222] relative to the standard recipe. The primary gain advantage is +.00356 [.00202, .00520]. The larger apparent 16K→65K advantage of .00518 overstates it.

Check a single earlier, shallower ramp. Keep QK 1.48 and use `--log-scale 5632 .113 1`, first at inference only on d768 4× growing and standard weights. At 16,384 keys this sets global QK to 1.659, close to 1.66 in the fixed recipe. At 65,536 this gives 1.890, matching the growing recipe. Short inputs through 5632 tokens remain unchanged from growing attention. Keys earlier in the same sequence will still see a different scale. Compare 4K/8K/16K/32K/full losses on the natural 65K panel. Adopt only if it makes a material improvement near 16K and preserves most of the full-window benefit. For the standard control this test also changes local query scale. Validate transfer on d1024 before committing to a large training run.

**Data check.** CPU audit `cg169-audit-tail-d768-a` on [d1241db](https://github.com/marin-community/marin-logbooks/commit/d1241db8ea44f4483d2b20870c82ff5ba93ae58e) used `train --size d768 --phase 65k --version 2026.12.23 --long-weight 4 --attention growing --updates 128 --at-update 8 --at-update 32 --at-update 64 --tail-factor 3 --audit-tail-rows 128 --wandb-mode offline`. In 128 actual rows the late reweighting changed 46. Weight above 49,152 visible keys rose from 639,206 to 1,180,093 (7.62% to 14.07%). Weight through 16,384 remained 5,753,316. The first two batches establish the magnitude on this sample. Use the same flags with `--run` in place of the audit option for training.

At d1536 1× step 256 the 16K gain was .021188 vs .02170 predicted at 32 and .02111 predicted using 8/32/128. B and D were .02592 and .00473. At 32 they were .02520 and .00876. Most of this improvement is a reduction in distractor cost. The uncalibrated width law gave .01801, moving from d1024 without adjustment gave .02292 and log size .02023.

### 2026-12-23 09:17 UTC - Forecast the fourth large-width trajectory

At d1536 16K 16×, updates 8 and 32 measured .01176 and .01808. B/D at 32 were .02535/.00726. The frozen calibrated width law predicts .02187 and .02337 at 128/256 and the component model .02113 and .02206. The blind endpoints were .01923 (width), .02298 (components), .02094 (log size) and .02404 (d1024 carry).

At d1024 65K step 512, G averaged .03008/.03119/.03235 at 1×/4×/16× growing. The 16× growing effect vs 4× was +.00116 [−.00006, .00237]. Both short (−.00033) and long loss (−.00149 [−.00286, −.00023]) improved at the point estimate. Keep the original 1024 forecast.

**16K to 65K exchange.** For d768 at 128, standard 4× gave B=.01989, D=.00667, G=.01322. With growing queries B=.02142, D=.00336, G=.01805. This includes a true benefit increase of .00153 [.00059, .00254]. Reduced distractor cost accounts for the other .00331. Higher 16K loss contributes to that cost decline. For Qwen 2B the three quantities are .02801, .00083, .02719, using tokenizer-specific control text. The comparison on true prompts retains identical target text.

**Replication.** Use an independent shuffle with `--data-seed 169` for d768 65K 4× standard and growing. Keep the model, schedule, mixture and evaluation fixed. Run both directly to 384 with saves at 8,32,64,128,256. Freeze the 128-update effect from the original run (+.00339 gain, −.00340 full BPB). Compare with the 384-update effect and check for a short or intermediate penalty. This varies the data order from the same parent, leaving uncertainty about other starting checkpoints.

### 2026-12-23 09:21 UTC - Recover accuracy at 16K

The [earlier ramp](https://github.com/marin-community/marin-logbooks/commit/9b6382c7c8979128e9003814d38d28fb77df0cf9) corrected the intermediate loss at d768 4× step 256. Compared to fixed training and inference, the growing-trained checkpoint scored with QK 1.48 and `--log-scale 5632 .113 1` reduced 4K/8K/16K/32K/full BPB by .000277/.000228/.000297/.001163/.003903. The 16K and full changes had 95% intervals [−.000694, .000102] and [−.005422, −.002502]. Natural gain increased by .003627 [.002085, .005258]. This is a development comparison. Applying those same inference settings to fixed-trained weights made both short (+.009375) and full (+.009424) loss worse. Never infer safety from the gain alone.

At d768 step 384 the original growing recipe at 4× reached .03090 natural gain (+.00306 [.00161, .00454] vs standard 4×). Predicted .03027 (+.00327). The 16K cost remained +.00113 [.00028, .00204]. Test the earlier ramp at this endpoint, on a second training shuffle and on d1024. To test a simpler inference-only alternative keep QK 1.66 on standard training and increase the global query scale above 16384 at α=.05 or .10. This leaves the shorter windows unmodified.

The d1024 8/32/64 direct fits for update 128 give .03022 for 4× growing (.01863 books, .04181 code, .54553 MRCR) and .02960 for 16× standard (.01969, .03952, .54543). Compare the factorial as before. At d2048 evaluate 256 and 2048 16K checkpoints on 65K data with both unmodified attention and the frozen α=.20 from d1536.

On the d1536 production 16K model the marginal 16K→65K gain changed from −.05048 to +.00844 with inference scaling. In the exchange control B changed −.00197 [−.00992, .00742] and D fell .06088. After 65K training the model scored B=.02414, D=.00689, G=.01726. Here too most of the recovery reflects a lower cost of unrelated history.

### 2026-12-23 09:24 UTC - Check the fourfold increase in training budget

The 1,024-update d2048 4× checkpoint has G=.023365. The [cross-mixture](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) inverse-root prediction was .022905 and the direct one .022974. Their errors are .000460 and .000391, vs .003371 and .00338 for the two log fits. The direct inverse root beats holding 256 by .00084 [.00051, .00114]. The 32-step width prediction is now high by .000838. Relative to 256 the gain rose .001231 [.000711, .001774] and full loss fell .001093 [.000445, .001729]. Short loss rose .000138 [−.000505, .000752]. Point estimates cross the proposed threshold but the intervals still include smaller gain or a larger short penalty. The 2048 endpoint and strict panel remain the main tests. MRCR gain fell .00131 instead of tracking the natural gain.

At 128 updates, d1536 16× reached .02142. The two 32-step predictions were .02187 and .02113. With 8/32/128 and an inverse root the update-256 forecast is .022308 (.00908 books, .03937 code, .01847 actions, .40031 MRCR). Evaluate the [scorecard](https://github.com/marin-community/marin-logbooks/commit/206dee9ebeca644c6dbdb2a2e039a1c3d8d525bf) with `--root scratch/scores --corpus swap16-marin.jsonl.gz` once this pilot is complete. The comparison uses all four 1× and 16× trials and the same exchange-block draws for each method.

### 2026-12-23 09:27 UTC - Separate attention in training from the inference default

At d768 65K 4× update 256 the standard checkpoint needed no extra training to gain .002815 [.001914, .003841] at α=.05 and .002982 [.001519, .004510] at α=.10 by log-scaling global queries after 16,384 keys, keeping QK 1.66. Up to the 16K panel window, losses are identical. Freeze .10 as the training-free transfer check for the **65K-trained** checkpoints at d1024, d1536 and d2048 with the standard recipe. In contrast, the earlier .20 transfer used 16K-trained weights and their original QK 1.48.

At d768 update 384 the earlier inference ramp on growing-trained weights gives .030945 (+.003111 [.001679, .004575] vs plain 4×), with short −.000155, 16K −.000164, 32K −.000927 and full −.003266. This is smaller than the heavier 16× growing contrast of .003917, but avoids the short and 16K point regressions. Standard 16× improves over standard 4× by .00120 [.00063, .00175] here despite being inconclusive at 128. In the completed d768 factorial, neither inverse root nor log updates consistently beats holding the last measured recipe difference.

Try matching the earlier ramp at training time with `train --size d768 --phase 65k --version 2026.12.23 --wandb-mode offline --attention early --long-weight 4 --updates 128 --at-update 8 --at-update 32 --at-update 64 --run`. The scoring arguments are `--qk 1.48 --log-scale 5632 .113 1`. Use the same inference settings for the growing and early comparison. Check all intermediate lengths.

### 2026-12-23 09:30 UTC - Test the fixed ramp at d1024 and the 16K parent at d2048

At d1024 4× growing 128, G=.030067 (forecast .03022). Versus fixed 4×, the original ramp added only .000476 [−.000849, .001763] and hurt 16K BPB by .001599 [.000839, .002353]. The earlier ramp shrank that penalty to .000117 [−.000373, .000609], with short −.000186 and full −.000860 [−.002111, .000394]. The effect on G is +.000674 [−.000639, .001943]. The 16K correction transfers so far, but the evidence for greater full-context gain is weak.

At d2048, the *256-update* 16K 4× pilot at 65K with frozen α=.20 improves book/code G by .00881/.03316 and MRCR by .09129 [.05698, .13153] over inference without scaling. Short BPB unchanged. The code gain beyond 16K reaches .01210, while the book result is −.00096. Random lookup gain decreases .13207 despite 46/48 greedy matches. The main pre-65K comparison uses the 2048-update parent.

Predict the d768 tail-loss pilot at 128 from 8/32/64 with the inverse root. Book .01695, code .04278, mean .02987, MRCR .62394. The matched 4× growing control is .03045. Keep the first 128 and 384 checkpoints as the independent-shuffle comparisons at d768.

### 2026-12-23 09:35 UTC - Score the complete 16K forecast grid

At d1536 16× the final natural estimate is .022669 (forecast .022308). Book, code, agent and MRCR gain are .009464, .040236, .018306 and .401816. The final MRCR forecast missed by .001504 BPB. The full [scoring procedure](https://github.com/marin-community/marin-logbooks/commit/206dee9ebeca644c6dbdb2a2e039a1c3d8d525bf) uses d512–d1024 to learn the natural curve, then tests at d1536 and d2048, each with two mixtures. The MAE summary below is retrospective. The individual checks and dates above identify which forecasts were made before the measurements. The eight forecasts share four runs.

| Natural BPB forecast | MAE at 128 and 256 | MAE at 256 |
| --- | ---: | ---: |
| Extrapolate the recovery curve from the 4K parent | .013704 | .011531 |
| Copy d1024 at the same update | .001473 | .001483 |
| Hold the target's update 32 | .004189 | .004720 |
| Calibrate recovery at 32 | .000498 | .000499 |
| Calibrate benefit and distractor cost separately at 32 | .000437 | .000496 |
| Hold update 128 | — | .001062 |
| Fit a + b / √u at updates 8, 32, 128 | — | .000313 |

Use the calibrated recovery after 32 updates. Its mean absolute error falls by .003692 [.002439, .004813] versus holding 32 and by .000976 [−.000470, .002519] versus carrying d1024. Once update 128 is available, the direct inverse-root fit beats holding 128 by .000748 [.000489, .000866]. Its edge over the 32-update calibrated prediction is uncertain. Resample whole exchange blocks per domain and refit in each draw. The intervals describe these examples and training runs. Blind transfer across widths failed. A little training on the new width is valuable.

At d1024 65K update 128 the 16× standard arm reached .030087 vs forecast .02960. The .10 inference-only setting on 4× raised full loss by .001594 [.000255, .002913]. This reverses the d768 improvement. Check the two remaining widths as planned, and avoid prescribing one inference-only multiplier. For update 1024, using the four 8–128 measurements with the inverse root predicts G=.03084, .03091, .03113, .03101 for 4×, 4× growing, 16×, 16× growing. Log fits give .03477, .03316, .03496, .03319. Use the complete factorial to check treatment effects separately from absolute predictions.

To test the fits over a complete scheduled phase, finish d512 at 4× from its 256-step pilot. Use training snapshot train13, the same saves at 8/32/128 with `--continue-after 256 --updates 1153 --at-update 512 --at-update 1024`. Compare the direct forecast with holding 256 before scoring the later saves. Use the resulting parent for paired 184-update 65K pilots at 4×, standard and growing, with saves at 8/32/64/128 and the same data order.

### 2026-12-23 09:44 UTC - Lock the full d512 phase prediction and repeat the d1536 launch

For d512 4× use `horizon --updates 8 32 128 256 --target 1153` with only the 4× series. At the complete 16K extension the direct forecast is .027742 BPB of natural gain (.01050 books, .04653 code, .02619 agents), vs .02668 holding or .02959 on log updates. The MRCR prediction is .59836. The 65K pair will start at 5,083, using `--from-16k 4 1153 --from-16k-continue-after 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-at-update 512 --from-16k-at-update 1024`, and reach 5,267. The H100 handoff test resolves the read-only parent to the exact planned training path.

At d768 the 3× tail-weighted arm at 128 reached .03056 vs the predicted .02987. Relative to matched growing treatment, +.00010 [−.00025, .00047] gain, short −.00001, full −.00012. MRCR .61603 vs .61818. Deprioritize this intervention. At the same width using the earlier ramp for training and inference predicts .03027 (.01749 book, .04305 code) and .62405 MRCR at 128, from steps 8/32/64.

The Qwen3.5-35B-A3B-Base reference at 65K reached .03528/.05432 for book/code, .04480 mean and .38836 on MRCR. It achieved lower full loss (.46760) than 2B (.58291) despite the smaller gain. Qwen 2B remains the active-size comparison for d2048.

The first d1536 65K H100 run (4 nodes, CP4) produced no checkpoint in 13 minutes. Two native captures showed AllGather and AllToAll waits. The 40 NCCL communicator groups had unchanged collective counts at 09:43:09 and 09:44:02, without missing or mismatched ranks. Cancel the attempt, then repeat with the step counts and launch settings unchanged except `--mesh 4 1` (EP8 CP1). The dry plan uses step 117386 and saves 117394, 117418, 117450, 117514. Keep synchronous CUDA launches as in the completed 16K tests.

### 2026-12-23 09:50 UTC - Test the d768 effect on another training shuffle

All comparisons use 4×, 128 updates of 65K training from the same parent and the same evaluation documents. Columns are BPB differences from standard training at the same data seed. Positive gain and negative loss changes are better. The two shuffles estimate repeatability on these documents.

| Attention in training / inference | Shuffle | Δ4K loss | Δ16K loss | Δ32K loss | Δfull loss | Δgain [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Growing / growing | original | −.000010 | +.001440 | −.000565 | −.003396 | +.003386 [.001833, .005038] |
| Growing / growing | 169 | +.000108 | +.001670 | −.000305 | −.003349 | +.003457 [.001822, .005241] |
| Growing / early | original | −.000010 | −.000131 | −.000740 | −.003388 | +.003379 [.001849, .005010] |
| Growing / early | 169 | +.000108 | +.000053 | −.000724 | −.003436 | +.003544 [.001934, .005302] |
| Early / early | original | +.000195 | +.000046 | −.000837 | −.003622 | +.003817 [.002512, .005270] |

Early / early at d768 reaches .030886 vs .03027 predicted. Growing / early has a smaller short penalty at the point estimate. The additive gain difference from training with the earlier ramp is small. Check both on the previously scored long-action set and on the shuffled-prefix control, keeping the strict and package panels in reserve. At d1024 repeat the 128-step early / early recipe with `--size d1024`. Use the same reference and evaluate all windows. Check both versions on a larger width if the full-loss improvement transfers.

For the full schedule d512 65K arms, the planned training outputs are `cg169-d512-65k-x4-184-p1153-a5c2447e` and `cg169-d512-65k-x4-184-p1153-growing-ed0cdeae`. The horizon check now accepts a custom 16K pilot endpoint at any width, still requiring the exact absolute training step to match.

### 2026-12-23 09:51 UTC - Test a raw perplexity forecast and a later inference ramp

On the four completed trials, score the original OpenAI MRCR bodies with `mrcr_budget --corpus panel16.jsonl.gz --root scratch/scores --verify`. Report token perplexity after pooling bits and tokens within a checkpoint. Predict log perplexity by fitting short and full losses separately with the same inverse root, log and last models. Use the same paired draws across trajectories and methods. The log ratio and BPB advantage are two normalizations of the same reduction in bits, so count this as one signal. Check 4× d2048 separately via `--updates 8 32 128 256 --target 2048 --series FILES`. Verify after scoring the endpoint. This is a retrospective score summary for the first four runs and a forward test of the longer forecast.

The growing / early 4× effect on book/code gain at d1024 rose from .00067 at 128 to .00156 [.00041, .00280] at 256 (full −.00144 [−.00261, −.00033]). At 256, short/16K/32K estimates rose .00013/.00021/.00051. Check 16× growing / early at that point as well.

To isolate endpoint from intermediate query scaling on standard 65K weights, compare `--qk 1.66 --log-scale 32768 .2025 1` with the existing .10 slope above 16,384. They reach nearly the same scale at the natural targets. The new ramp leaves attention unchanged through 32K. Use the exact same two trials as before, d768 at 256 and d1024 at 128. If poor at d1024, retain the main tests and avoid a new training run unless a different mechanism warrants it.

### 2026-12-23 09:55 UTC - Measure raw MRCR forecasting and check long actions

On 66 original 16K examples (117,608 answer bytes, 24,114 Marin tokens), the [raw perplexity forecast](https://github.com/marin-community/marin-logbooks/commit/751c157ead1223d9c969d501e6aaaede02468158) has the following 256-update errors, averaging the two mixtures and two widths.

| Forecast | 4K PPL MAE | Full PPL MAE | Log PPL ratio MAE | BPB gain MAE |
| --- | ---: | ---: | ---: | ---: |
| Hold 128 | .00397 | .02071 | .01821 | .00539 |
| Inverse root | .00335 | .01436 | .01395 | .00413 |
| Log updates | .00606 | .05946 | .05455 | .01614 |

The change in full PPL MAE vs hold was −.00635 [−.01152, .00213]. For gain it was −.00126 [−.00263, .00095]. The d2048 1× and 16× recent/full perplexities were 3.628/1.045 and 3.625/1.045. For 4× at update 2048 the direct inverse-root forecast is 3.625/1.017 (gain .375921), the 256 hold 3.629/1.043 (.368781), and the log extrapolation 3.604/.947 (.395389). The latter is physically impossible. Keep the error as a warning against unbounded extrapolation. The direct fit already overpredicted natural budget returns in some trials. The d2048 16× growing test will use `train8` with `--accelerator GB200 --attention growing`, saving at the same steps as 4×. Compare its 256 result against the earlier .02288 prediction.

At d768 4× 128, the growing / early treatment improves *long action* gain .011145 [.008440, .013824], driven by full loss −.010869 [−.013299, −.008413]. On books and code with the 16K prefix swap control, the benefit of relevant history rose .00157 [.00058, .00259], while distractor cost fell .00169. Early / early raised action gain .01098 and benefit .00125 [.00055, .00203]. Check actions at d1024 256, including 16× growing / early. Qwen 2B reaches .23041 on the action set, so the d768 improvements cover only a fraction of the difference.

### 2026-12-23 09:59 UTC - Select the intermediate-window control for the next widths

On d1024 at 65K, 256 updates, 16× growing training with the early inference ramp raised book/code gain .001817 [.000405, .003265] above 4× standard. Full loss fell .001902 [.000643, .003249]. The 4K/16K/32K loss changes were −.000086/−.000416/−.000161. The 16× standard control also helped (+.001022 [.000244, .001815] gain). On 64 long actions, growing / early at 16× raised gain from .13270 to .14099 (+.008295 [.006131, .010376]) with short +.000017 and full −.008278. At 4× the action gain increase was .00664 [.00479, .00847] but short loss increased .00103 [.00036, .00167]. At 16× check the 512 and 1024 endpoints. Preserve the growing / growing arm for the original width prediction. Use growing / early as a separate practical candidate at d1536 and d2048. Compare the prefix exchange at 16K and the 64-action results.

Starting the alternative inference-only ramp at 32K kept the intermediate losses identical. Its benefit on d768 (+.00298) and cost at d1024 (−.00179 [−.00315, −.00042]) were very close to the ramp from 16K. Avoid training the later ramp. The endpoints matter here.

**Independent test.** For the 142-document strict 16K mixture use `transfer --sources book code agent --forecast -0.000180 -0.001351 --reference U256 --candidate U2048 --corpus holdout16.jsonl.gz` on d2048 4×. This tests the frozen [256→2048 change](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) directly, with paired confidence intervals on error relative to zero. Keep the d2048 16× growing trajectory fixed through 2048 before reading this panel. Do not tune on it. Compare both endpoints with Qwen 2B and 35B. Reserve the 65K strict documents and independent paired packages until the d2048 65K decisions are frozen.

### 2026-12-23 10:08 UTC - Verify the 8.59B-token d2048 prediction

Verified the 4× run `cg169-d2048-16k-x4-2048-gb200-486cb765` through absolute step 222836. With 4,194,304 tokens per update, the increment from update 256 to 2048 was 7.52B tokens. Here are the predictions for natural context gain on the fixed 16K development panel. These are forecasts for this early slice of the d2048 phase.

| Information at prediction | 512 | 1024 | 2048 | Absolute error at 2048 |
| --- | ---: | ---: | ---: | ---: |
| [Neighboring mixtures only, inverse root](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db) | .022461 | .022905 | .023220 | .000285 |
| Direct inverse root through 256 | .022538 | .022974 | .02328 | .00022 |
| Direct log through 256 | .02476 | .02674 | .02874 | .00524 |
| Carry 256 | .022134 | .022134 | .022134 | .001371 |
| **Measured** | **.022718** | **.023365** | **.023504** | — |

At 2048, using the 32-update anchor with the small-model mean asymptote and T=0 gave .023224. With the width-dependent time constant it gave .024902. The best method here used the actual mixture through 256. Its margin over holding the last value was .00115 [.00053, .00146]. Even the neighboring-mixture forecast beat holding its own estimate by .001171 [.000668, .001478]. The latter used no scores from 4× at any step. For the analysis, use `horizon` and the mixture interpolation above. Apply `transfer` to the original 4× panel at 256 and 2048 with the [frozen changes](https://github.com/marin-community/marin-logbooks/commit/5f728a5ee85e3d10e3709a669b4b79e9b3f6d1b6). These changes beat zero for gain and full BPB on this development sample. The independent panel remains sealed.

**Decision.** Compared to 256, G rose .001371 [.000819, .001954], full loss fell .002177 [.001236, .003256] and short loss changed −.000806 [−.001927, .000098]. This meets the .001 practical gain target at the point estimate. The interval still admits a smaller gain. From 1024 to 2048 there was only .000139 more G. At d512 from 256 to 512, the inverse root overestimated gain by .00072. Holding 256 missed by only .000075. Both losses fell by about .0028. Retain last-value checks.

| 16K, same target bytes | Recent BPB | Full BPB | Gain | MRCR gain |
| --- | ---: | ---: | ---: | ---: |
| d2048 4× 2048 | .44212 | .41861 | .02350 | .36846 |
| Qwen3.5-2B-Base | .51270 | .47855 | .03415 | .43617 |
| Qwen3.5-35B-A3B-Base | .40957 | .38068 | .02889 | .34400 |

The natural gain gap vs 2B is .010644 [.008240, .013396]. Mochiko has lower full BPB by .05994 [.05377, .06728] and lower recent BPB by .07058. Against the larger Qwen, Mochiko trails by .03793 full BPB and .00539 gain. At the domain level, book/action/code gains were .01133/.01568/.04351.

**OpenAI MRCR.** Recent/full PPL on the answer bodies changed from 3.6294/1.0433 at 256 to 3.6197/1.0416 at 2048. Gain changed −.00032 [−.00138, .00074]. The direct inverse root predicted .37592 (1.0171 full PPL), far worse than holding .36878. With the original oracle controls, d2048 4× recovery at 2048 is .9812 [.9747, .9870]. Qwen 2B gives .9813 [.9752, .9866]. On identical target bytes Mochiko's full loss is lower by .00189 [.00067, .00326] BPB. Qwen gains more because its short prompt loss is higher. Do not compare token perplexities directly between the two tokenizers.

**65K replication.** At d768 384 the independent shuffle advantage of growing / early vs standard 4× was .003222 [.001647, .004826], close to .003111 on the original shuffle. At d1024 512, 16× growing / early improved gain by .001235 [.000026, .002457], with short loss −.000335, 16K −.000611 and full −.001570. For the d1024 256 prefix exchange the 16× growing / early effect on benefit was .00049 [−.00057, .00160], with the remaining .00099 coming from lower distraction.

### 2026-12-23 10:10 UTC - Correct the d1536 execution record

**Correction to 08:53 and 09:44.** Both d1536 16K H100 trials completed. The statement attributing that success to synchronous CUDA launches was unsupported. The coordinator had `CUDA_LAUNCH_BLOCKING=1`, but Grug's [environment forwarding list](https://github.com/marin-community/marin/blob/89f85850977656e822aa7c4cc4d9d006f56ba62e/experiments/grug/dispatch.py#L26-L42) omitted that variable. The XLA autotuning override was forwarded. This affects interpretation of the operational intervention only. For clarity the 1024 direct log forecast at 10:08 was .02674954, rounding to .02675.

At 65K the four-node CP1 trial also stopped making progress. No checkpoint appeared and all 13 communicator counts were unchanged at 10:01:02, 10:02:05 and 10:03:14. Native stacks contained collective waits. The job was canceled. The archive now forwards this one explicit debug setting to training workers. The dispatcher request regression test failed before the change with a missing key and passes afterward. Try `--mesh 4 1` with the same flags and one additional save at 16 for a distinct output prefix. Verify the worker setting. Use 8/32/64 to predict 128 as before. This test can cost throughput. No serving changes.

### 2026-12-23 10:16 UTC - Forecast a different attention schedule at d2048

On 16× growing `cg169-d2048-16k-x16-2048-growing-gb200-990270aa`, natural gain at updates 8/32 was .016118/.019592. At 32 this was +.002218 [.001358, .003091] vs 4× (short −.000047, full −.002265) and +.001681 [.000922, .002467] vs 16× fixed. The latter isolates the attention schedule at equal sampling. Keep the [prior .02288 at 256](https://github.com/marin-community/marin-logbooks/commit/ab30fa950621e3f289fdf027b3cb1d37ec65e54c). Also test the step-32 predictions with the same two formulas. Use A=.0279948, T=41.93306 for the width law, A=.02406, T=0 for the simpler version.

| G forecast at update | 128 | 256 | 512 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width law | .022453 | .023809 | .024925 | .025782 | .026414 |
| Common asymptote | .021826 | .022480 | .022943 | .023270 | .023502 |

The two endpoint predictions imply very different treatment effects. Test the gain increment and absolute losses relative to 4× standard at each horizon. At update 256, generate fresh inverse-root and log forecasts through 2048.

**Mechanism.** In the exchange test on 4× at d2048 16K, benefit changed from .02659 to .02595 between 256 and 2048 (−.00064 [−.00124, −.00001]). The cost of unrelated history fell more, from .00445 to .00244. The gain improved because the model was less sensitive to unrelated history in this test. Qwen 2B on its tokenizer-specific exchange scores benefit .03423, cost .00008. The paired MRCR recovery difference d2048 minus Qwen is −.000085 [−.004428, .004297] on the same 66 original examples, conditioning on their observed distance and needle strata.

**65K before 65K training.** The same 4× d2048 2048-step checkpoint scored G=−.049254 at the default 16K attention scale, rising to .015475 with the frozen .20 log slope beyond 16K. Full loss fell .064730 [.055482, .074587], with 4K/8K/16K unchanged. Gain beyond 16K was only .001636. MRCR gain increased from .25587 to .41110. Compare these values to training on the same parent.

### 2026-12-23 10:22 UTC - Check the early predictions

d2048 growing measured .022419 at 128. Errors (forecast minus measured) were +.000033 for the width law and −.000593 for the common asymptote. The direct inverse root using 8, 32, 128 predicts .022708 for 256 (.009740 books, .042855 code, .015528 actions), and .370917 for MRCR. For d1024 4× early 65K, the same inverse root on 8/32/64 predicts .019482 books, .042547 code (mean .031015) and .544798 MRCR at 128.

The d512 4× 16K continuation gave G=.026956 at 1024. The change from 256 was +.000273 [−.000256, .000788], full BPB −.008135 and short −.007862. Holding 256 again beat inverse root (.02771). Full-text quality improved without a clear rise in context gain. The d1536 65K retry with verified worker blocking saved at updates 8 and 16.

On the longer action set before 65K training, applying the .20 slope to the d2048 4× 16K 2048 checkpoint increased 4K to full gain from −.020871 to .128441, a .149312 [.139267, .159506] drop in full loss. On books and code the prefix exchange shows why this helped. The cost of unrelated history fell .10250 → .02397 while the benefit of replacing it with real history also fell .03941 → .02561. Both remain far from the Qwen 2B combination (.00083 cost, .02801 benefit).

### 2026-12-23 10:26 UTC - Lock the d2048 65K comparisons

Take all arms from step 222836 of 4× at 16K. Use [train10](https://github.com/marin-community/marin-logbooks/commit/7de7deb3b58882e6193edbb8b53ee640437f7a3e) on GB200 with `--phase 65k --updates 512 --long-weight W --from-16k 4 2048`, intermediate 16K saves 8/32/128/256/512/1024, 65K saves 8/32/64/128/256 and the final 512. This is 2.15B new tokens per arm with a common shuffle (seed 65536) and the early handoff schedule. All arms preserve the optimizer, absolute step and linear decay. The first update has about 3.16× the rate of the stock handoff. Include the separate rate-matched check at 128 with `--lr-multiplier 0.31648`.

| Training | Output | Primary role |
| --- | --- | --- |
| Standard, 4× | `cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1` | Budget and recipe reference |
| Growing, 16× | `cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb` | Prediction of effect from smaller widths |
| Growing, 4× | `cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408` | Effect of attention at fixed sampling |

The width-only 128-step prediction stays +.000654 gain, +.000089 short and −.000566 full for 16× growing over 4× standard. Compare with zero change, carrying the neighboring width, and changes observed at update 64. The primary budget rule is the per-trajectory 8/32/64 inverse root for 128, then 8/32/64/128 for 256 and 512. Log and last are controls. Use equal-weight books and code for these forecasts. Evaluate 4K, 8K, 16K, 32K and full separately. Retain 16× growing with early inference as the prespecified practical candidate across widths, with long actions and 16K-prefix exchange as separate tests. Assess effects on new documents after locking choices on development scores. Do not mix active-parameter strata or transfer a scaled-per-token PPL between tokenizers.

### 2026-12-23 10:28 UTC - Distinguish gain from lower full loss on d2048 at 16K

16× growing reached G=.023474 at 256. Forecast errors were −.000594 blind from neighboring standard mixtures and the smaller-model adjustment, +.000335 for the width rule using 32, −.000993 for the common asymptote using 32, and −.000766 for inverse root through 128. The +.001340 [.000752, .001928] difference from standard 4× splits into −.000671 [−.001206, −.000148] full BPB and **+.000669** [.000172, .001178] short BPB. At 128 the changes were −.000429 full and +.000711 short. The short cost exceeds the .0005 adoption limit at both point estimates.

Freeze all four d2048 endpoints for the independent 16K comparison. Compare 4× at 256/2048 and 16× growing at 256/2048, plus Qwen 2B and 35B. The original 4× prediction on new documents is primary. For 16× growing, use `transfer --forecast 0.000084 -0.000514` within recipe (256 to 2048) and `--forecast 0.001080 0.000291` across recipe at 2048 (standard 4× to 16× growing). These are direct inverse-root predictions for changes from the development set. The cross-recipe prediction would fail the utility test even with a higher gain.

| Update | Last | Inverse root through 256 | Log through 256 | Inverse root effect vs 4× |
| --- | --- | --- | --- | --- |
| 512 | .023474 | .02352 | .02521 | +.00099 |
| 1024 | .023474 | .02384 | .02669 | +.00087 |
| 2048 | .023474 | .024071 | .02817 | +.000789 |

At 2048 the [step-32 forecasts](https://github.com/marin-community/marin-logbooks/commit/b48f046b8eb61cbc8345dab8e45653d1de9aefe9) differ by .002912. The width rule beats the common asymptote on absolute error for development G > .024958, with both predictions treated as fixed. Also recompute paired draws that vary the 32-step input. Keep this comparison separate from the prediction using observations through 256.

**MRCR PPL.** At 256, recent/full were 3.63049/1.04344 with G=.368824. Predict 3.62940/1.02607 and .373702 at 2048 via inverse root. Check against holding 256. Raw log extrapolation predicts 0.97674 full PPL, which violates the lower bound of one.

### 2026-12-23 10:32 UTC - Follow up the earlier ramp at d1024 and test simpler baselines

At d1024 65K 4× early / early, G=.030848 after 128 updates vs .031015 predicted. Compared with standard attention, G rose .001258 [.000182, .002274], full loss fell .001189 [.000240, .002142], short rose .000069 [−.000422, .000610] and 16K rose .000104 [−.000389, .000592]. The short and intermediate point estimates meet the threshold. Neither interval rules out a cost just above it. Continue from step 39640 with `--continue-after 128 --updates 1024` and intermediate saves at 256 and 512. The inverse root fit through 128 forecasts .03154 at 1024 (+.00070 vs 4×), compared with a flat .03085 and log .03330. Check the early ramp on the action data too.

At the final d512 16K 4× update 1153 the gain was .0274765 vs .02774 for inverse root and .026683 for hold. Full BPB fell .009001 since 256 and short .008207, a +.000793 [.000227, .001332] gain increment. The inverse root predicted MRCR G=.59836, while holding .59154 was closer to the observed .58973. Both 65K arms from this final d512 parent use 184 updates.

To separate the value of an early checkpoint from the value of modeling width, add two retrospective alternatives to `scorecard` using the same donor and target splits. For each draw, set A to the average 256 gain on all six d512–d1024 runs or restrict that mean to the three matching the target mixture. Use A + (G32 − A)√(32/t). Preserve the original methods.

### 2026-12-23 10:34 UTC - First 65K d1536 forecast and retrospective 16K controls

On d1536 4× standard at 65K the fit through 64 predicts G=.018774 for books and .040596 for code at 128 (mean .029685), plus .458562 for MRCR. The 16× growing arm uses the same EP8/CP1 mesh and worker settings as this standard arm.

Rerun the [augmented scorecard](https://github.com/marin-community/marin-logbooks/commit/ba565de9fbfe92aadb673780626242324453ce52) with `--json`. On the eight d1536/d2048 comparisons from four 16K trajectories, the common asymptote reduces MAE to .000401, and the matching-mixture alternative gives .000300. The width law gives .000498. Paired 95% intervals for changes from the common estimate are [−.000157, .000082] for mixture and [−.000887, .000503] for width. These retrospective comparisons support using a short calibration run. Evidence for a width-specific timescale is weak. They do not replace the earlier predictions.

**Additional data hypothesis.** All 200 sample cells have length statistics at 65,536, 131,072 and 262,144. A document just over 65,536 tokens can cross a training row boundary. To test whether full-length exposure helps, retain the 4× mixture weights and original short stream, replacing the source of long rows only where longer documents can supply the pilot without repetition. Measure availability, actual loss mass beyond 48K and 63K, and duplication before training. Use only the existing sample and leave [the broader mixture effort](https://github.com/marin-community/marin-logbooks/issues/162) separate.

### 2026-12-23 10:37 UTC - Isolate the effect of a longer source-document pool

Use `train --size d768 --phase 65k --long-weight 4 --attention growing --updates 128 --at-update 8 --at-update 32 --at-update 64 --long-pool-min 262144 --pool-report` and repeat at 131072. These read only Harrier length metadata. Compute integer per-stream draws for the full shuffle block covering this pilot. Replace a long stream only if its longer-document candidate has enough complete 65K rows **after** the simulated epoch slice. Otherwise keep that stream unchanged. The new threshold applies strictly to source documents longer than the requested token count. Sampling mass, short document eligibility, packing, attention and the inherited optimizer stay fixed. Different non-overlapping rows can still come from the same source document.

Use the higher threshold if it covers at least three quarters of long-stream slots. Otherwise check the lower threshold. Reject if neither reaches half. Check realized exposure and overlap before fitting. Local CPU tests cover the actual Levanter reader, shuffle allocation, fallback cells and a continuation from the same pilot.

### 2026-12-23 10:38 UTC - A gain curve can beat the last point yet miss the treatment effect

At d1024 65K update 1024 the 1×, 4× and 16× growing trajectories scored .03020/.03171/.03381 on books and code. Inverse root through 128 predicted .02916/.03084/.03101, closer than holding on all three. The **effect** of 16× growing over 4× reached +.00210, compared with +.00017 for the inverse root, +.00090 for hold and −.00158 for log. Inverse root lost to holding the effect by .00073 [.00013, .00129]. Log predicted the single growing trajectory well and the contrast poorly. Keep a separate benchmark for predicting recipe differences.

At d2048 16K step 512, 16× growing gave .024254 vs .02352 forecast. This is +.001536 [.000969, .002086] over 4×, with full −.000698 and short +.000837. MRCR full PPL was 1.04034, again closer to holding (1.04344) than inverse root (1.03347).

In the two full-schedule d512 trials, using observations through 64 to predict 128 at 65K, 4× standard forecasts .025082 books, .040362 code (.032722 mean), .670800 MRCR. Growing 4× forecasts .026181, .047182 (.036681 mean) and .713404 MRCR.

### 2026-12-23 10:41 UTC - Separate practical checks from the original forecasts

**d1024, 65K at 1024 updates.** 16× growing with the early inference ramp achieved .033858 gain vs .031713 for 4×. The paired change is +.002145 [.001015, .003272] or +6.8%. Full BPB fell .002361 [.001201, .003537]. The 4K, 8K, 16K and 32K estimates changed −.000216, −.000462, −.000196 and −.000534 BPB. The 4K and 16K upper bounds were +.000578 and +.000793. Both point estimates pass, with uncertainty about the noninferiority margin. The fixed growing ramp under the original prediction yielded .033812.

**Supply.** [The metadata test](https://github.com/marin-community/marin-logbooks/commit/b7faf2937dcc0976d02c328d58060f2d3909eace) found 3535 expected long rows among 8192 at d768. The higher and lower thresholds can redirect 2969 and 3206 of them (84% and 91%) while covering the full 49,152-row shuffle block. Select 262,144.

**d1536.** The 16× growing run with verified blocking at the worker stopped before the first checkpoint. NCCL RAS reported unchanged collective counts across all 13 groups at 10:38:32, 10:39:43 and 10:40:51. All four hosts showed collective waits. Worker blocking alone does not resolve this reliably. Cancel this attempt. Keep EP8/CP1, four nodes and the same schedule, use synchronous XLA collectives with overlap 1 instead of host CUDA blocking, add a save at 96 for a distinct output and retain all prior tests. The new runtime flags are `--xla_gpu_shard_autotuning=false --xla_gpu_disable_async_collectives=ALLCOLLECTIVES --xla_gpu_experimental_parallel_collective_overlap_limit=1`.

### 2026-12-23 10:43 UTC - 65K losses at two ends of the ladder

At d1536 4× standard at 128 updates, the forecast .029685 and observed .029699 agree closely because book and code errors (+.000297 and −.000270 measured minus forecast) cancel. MRCR was .455809 vs .458562 predicted.

At d512 128 with the full 16K parent, the standard/growing gains were .032867/.037213, compared to .032722/.036681 predicted. The observed improvement was +.004346 [.002204, .006571], with full −.005071 and 4K −.000725. The **16K** cost was +.001219 [.000344, .002126]. For the final step 184 the standard/growing predictions are .03297/.03705 (difference +.00408) via inverse root, .03341/.03740 via log. Check the earlier inference ramp as at d768 and d1024.

The d1024 improvement at 1024 updates with early inference transfers to the long action panel with a caveat. Gain rose .007054 [.005047, .009051]. Full loss fell .005891, but short rose .001162 [.000076, .002237]. On books and code the 16K to 65K gain increase .00217 [.00104, .00329] splits into +.00084 [−.00016, .00183] in real-prefix benefit and .00132 less cost from unrelated history. This supports better resistance to distraction. More information extracted from the real prefix remains uncertain.

### 2026-12-23 10:47 UTC - Audit the input intervention before spending GPU time

Run `pool_audit --size d768 --updates 128 --long-weight 4 --long-pool-min 262144 --corpus FILES` on CPU in the cache region. Use 16K and 65K development and held-out panels, the 65K action set, and both package panels. Compare all 8192 mixture slots at their actual absolute offsets. Report full rows, fraction of weight after 49,152 and 64,512 visible keys, repeated rows and repeated sampled 64-token spans. Scan for exact matches to 64-token continuations anchored at the target end, adding preceding text for shorter targets. Report only aggregate counts. This checks for incremental exact overlap, with limited sensitivity to alternate formatting, partial matches or preceding pretraining. The audit is separate from the training job.

Advance if the share of late predictions above 64,512 increases at least 10% relatively, with no extra matched targets, no increase above .01 in sampled repeat fraction and no increase above .01 in duplicate-row fraction. Fit d768 4× growing for 128 updates. Compare at the same inference scale and the practical earlier setting. Preserve the previous short-loss and gain checks.

### 2026-12-23 10:50 UTC - Complete the two d512 extension phases

Using the full 4× 16K pilot as a common parent, the 184-step 65K reference yielded G=.034041. Growing 4× reached .037523, a gain difference .003482 [.001405, .005584] vs predictions of .00408 inverse root and .00399 log. The observed level on both trajectories exceeded both forecasts. At 16K the growing schedule raised loss .001194 [.000326, .002103].

| d512, growing training with early inference vs standard 4× | 128 | 184 |
| --- | ---: | ---: |
| Change in 4K BPB | −.000725 | −.000818 |
| Change in 16K BPB | −.000184 | −.000038 |
| Change in full BPB | −.005109 | −.004320 |
| Change in gain | +.004384 | +.003502 |

At 184 the gain difference has 95% interval [.001387, .005633]. The point estimate improves by **10.3%**. Upper bounds for 4K and 16K loss changes are −.000276 and +.000403. The earlier ramp fixed the intermediate-window regression in this setting at essentially the same full loss. This is a full-length pilot at the smallest width on the published Harrier sample.

The [launch manifest](launches.md) now records 543 scripted attempts and 25 source snapshots. CPU input checks are listed separately. Status reflects the interval indicated there.

### 2026-12-23 10:53 UTC - Forecast increments using a smaller rung

The 65K dose curve differs across recipes. Test an empirical alternative with no fitted parameters. Starting from the day’s original 8/32/64/128 design, transfer the **change** in each loss between 128 and t from the matching d1024 trajectory to a larger model. In BPB this is

`L(d,t) = L(d,128) + L(1024,t) − L(1024,128)`.

Use it for short and long loss. Take differences for context gain and the 16× growing vs 4× effect. Also test a 50/50 average with the direct inverse-root prediction. Keep the original inverse root as the primary budget rule and hold/log as controls. Compare on d1536 and d2048 at 65K after 256 and 512 updates where available. The 512-update effect is the longer-horizon test. A usable model must predict full loss and short loss too. The donor change has no adjustment for d2048’s early handoff or faster learning rate. Tests on that handoff concern the actual pilot.

Reproduce with `horizon`, specifying the donor 128 and endpoint files as `--donor NAME PATH --donor-end NAME PATH` for each arm, and the exact `--resume CHILD_ID PARENT_ID` pairs from the launch records. No donor endpoint from the target width is used. The change of handoff is allowed only across widths. Retain matched schedules within the target contrast.

**Replication.** For d1024 repeat 4× and 16× growing with `--data-seed 169 --updates 1024` through one continuous run per arm using 8/32/64/128/256/512 saves. At equal horizons, test transferring the same-recipe changes from the original shuffle. Check the final effect against the original +.002099 gain and −.002315 full BPB, and the earlier inference setting against +.002145 and −.002361. Test long actions at the early setting. Two orders from one initialization test repeatability, leaving parent-seed uncertainty.

### 2026-12-23 10:56 UTC - Test whether inference can recover the 4K penalty

On d1024 16× growing at 16K, update 256, compare the following inference settings on identical weights. Use the original development sample. Evaluate all windows for each setting. The goal is lower full BPB without losing the short window. A gain increase driven by worse short loss fails. Test the best full loss among settings with short loss at most .0005 above 4× and with positive gain advantage, if any, at d2048 step 512. Keep the 16K holdout comparison fixed on the unmodified schedules.

| Label | Base QK | Floor | Slope |
| --- | ---: | ---: | ---: |
| Training setting g | 1.30 | 4608 | .20 |
| Fixed x | 1.48 | — | — |
| Midpoint m | 1.38 | 4608 | .14 |
| Early e | 1.30 | 1536 | .105 |
| Late f | 1.48 | 8192 | .14 |

At 15,360 visible keys g/m/e/f end near 1.61. The early setting modifies short controls as well and all variants can alter local or global scales. Compare absolute loss at each length. This is a screening experiment on settings for an existing trained checkpoint.

**d1536 dose transfer.** At 65K on 4× standard, applying [the donor rule](https://github.com/marin-community/marin-logbooks/commit/382b47dfa279ee645edc31050870f1341afb0bcd) yields G=.03018/.03130 at 256/512 vs .03022/.03059 for direct inverse root and .03020/.03094 for their equal average. Holding predicts .02970 and log gives .03152/.03290. The .10 inference slope on the update-128 weights had no clear benefit (−.000073 [−.000885, .000726]).

### 2026-12-23 10:58 UTC - The longer-document input passes the CPU checks

The [CPU check](https://github.com/marin-community/marin-logbooks/commit/f0ff6a1cc679e296dae814574cb81439830c70ef) changed 2982 of 8192 rows. The share of same-document prediction weight above 64,512 keys was .5024% before and .5906% after (+17.6% relative). The share above 49,152 keys went from 8.742% to 9.819%. Single-document rows rose from 2620 to 3090. No row repeated. The repeated fraction of sampled 64-token spans rose from .161% to .224%. Neither arm matched any of the 2256 fixed target anchors. This screen can miss shifted duplicates, near matches and prior exposure. The denominator for late loss excludes packed transitions. Training uses the unmodified original loss masks.

Advance `cg169-d768-65k-x4-128-growing-pool262144-16679cbc`, setting `--long-pool-min 262144` on the same 4× growing schedule. Compare against growing with the standard pool at matched inference. Changing the source pool also changes what the model reads. This test concerns the sampling strategy, with content and packing changing together.

**Agent measure.** The closest paper located to the request is [Before They Can Solve](https://arxiv.org/abs/2610.10478). Its decisive-action BPB scores an action whose cumulative patch first passes verification. Here action BPB uses the last qualifying substantive tool action in a resolved SWE-Gym trajectory. No per-action tests were replayed. The endpoint measures predictability of a recorded action under additional history. It has no direct conversion to success on a coding task.

### 2026-12-23 11:00 UTC - Correct the H100 placement before testing synchronous collectives

The first d1536 synchronous-collectives request was mistakenly sent to US-EAST-08A, which supplies four-GPU GB200 nodes. This request needed eight-GPU H100 nodes. The Iris task view confirmed all four tasks stayed gated through cancellation. They never allocated devices or trained. The rest of the training submission scripts matched their intended regions. Use US-EAST-02A for the H100 retry with an extra save at 80, yielding `cg169-d1536-65k-x16-128-growing-n4cp1-ceb2771f`. Keep the runtime flags and model settings unchanged.

At d2048 16K update 1024, growing 16× measured .02422 gain vs .02384 forecast. The advantage over 4× was .00086 vs .00087 predicted. Inverse root missed both absolute gains by about .00039. On OpenAI MRCR the growing arm had 3.62287 recent and 1.04050 full perplexity, slightly closer to holding the 256 estimate than to the extrapolation.

### 2026-12-23 11:12 UTC - Short context guardrails and tool arguments

**16K.** No inference setting at d1024 passed the 4K retention screen. The 4× reference at 256 updates had .565420 short and .542223 full BPB. The table gives changes against that reference.

| 16× training, growing attention | 4K | 16K |
| --- | ---: | ---: |
| Training setting | +.001302 | −.000514 |
| Fixed | +.007237 | +.009380 |
| Midpoint | +.002537 | +.001531 |
| Early | +.001165 | −.000490 |
| Late | +.007237 | +.007158 |

Skip transfer of these inference settings to d2048. Isolate the effect of growing attention in training by changing only this setting on d512 4× for 256 steps with 8/32/128 saves (`cg169-d512-16k-x4-256-growing-e47430a8`). Compare full and short loss to 4× at equal tokens. Only move up the ladder with lower full loss and at least .001 more gain at a short cost of at most .0005.

**65K.** Early attention in d1024 4× training raised gain .001511 [.000539, .002545] at 256 updates, reducing full BPB by .001572, 4K by .000061 and 16K by .000067. Check 512 and the prespecified 1024 endpoint.

The corrected d1536 16× growing pilot started on four H100 nodes. Three NCCL snapshots at 11:09:01, 11:10:08 and 11:10:50 UTC had identical rank counts with a disagreement within one communicator. Sampled Python processes were in the first train step under cuKernelSetAttribute in cuBLASLt. No save occurred by 11:11:34. Stopped this pilot. Try the same data, EP8 and CP1 on one node (`cg169-d1536-65k-x16-128-growing-n1cp1-b8405f53`). Varying sharding can change numerics and routing, so also check the standard arm on the matching mesh if this works.

**Agent metric correction.** [SWE-PreTrain's AgenticBPB](https://wenhaochai.com/exps/swe-pretrain.html) matches the earlier reference more closely than decisive-action BPB. Use the [public dev builder and scoring rules](https://github.com/wenhaochai/swe-pretrain/tree/56d3f1b7a168a9f55cf4dd4d633fe63f387365ea) on [NVIDIA Open-SWE-Traces v1.1](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/4fa4c2ae9afc6b397bc50391d43450c79993c138) with Flash trajectories only. The authors attribute tasks to Scale-SWE and SWE-rebench-V2, completions to DeepSeek-V4-Flash-0731 and code to the original repositories. See their [data notices](https://github.com/wenhaochai/swe-pretrain/blob/56d3f1b7a168a9f55cf4dd4d633fe63f387365ea/DATA_LICENSE.md). Run `data/convert.py --source flash --raw-dir RAW --out-dir NORMAL --workers 4` then `data/build_splits_fast.py --preset dev --work-dir NORMAL --out SPLITS --workers 4 --no-tokenize`. Use only dev for scoring. No training on these sessions.

Require 495 sessions, 66 repository groups, 65,555,631 rendered bytes and 6,968,299 argument bytes. Score complete rendered sessions with no added BOS, charging a token according to its last character. Evaluate the published half-window stride at 4096, 16384 and, for the second phase, 65536. Report total bits per argument byte at each cap and paired differences by repository. This is an adaptation to pretrained models, outside their from-scratch competition. It measures predictability of recorded tool arguments with the tool name provided. Keep our separate SWE-Gym whole-action metric.

### 2026-12-23 11:13 UTC - Independent test of the 16K budget forecast

On the 142-document holdout (book, package and agent, equal weight), d2048 4× went from .019431 to .020184 gain between 256 and 2048 updates. The [frozen change](https://github.com/marin-community/marin-logbooks/commit/9f90f4287e79df8be6a444165197a2a66cc0570f) of .001171 overshot the actual .000754 [.000172, .001332]. The point error of .000417 beat the .000754 error from holding, with a paired error difference of −.000336 [−.001171, .000828]. This is a second document sample for one training trajectory. It does not distinguish the rules with 95% confidence.

4K BPB changed by −.000484 [−.001269, .000321] vs −.000180 predicted. Full changed by −.001238 [−.002084, −.000341] vs −.001351 predicted. Qwen3.5-2B reached .030856 gain on this sample. Our gain gap was −.010671 [−.013522, −.008251], while our full BPB was lower by .063171 [.057313, .069474]. A model with less remaining short-context error has less room to improve. Keep both outcomes in the comparison.

**65K development forecast.** On d768 growing 4× using the longer-document pool, applying inverse root to 8/32/64 yields .016109 book and .042787 code gain at 128. Equal-weight forecast .029448.

### 2026-12-23 11:20 UTC - Lengthening the source pool did not help

In the 128-step d768 4× growing comparison, restricting the long-document pool gave G=.030229, vs .029448 predicted by inverse root and .030454 observed in the original pool. ΔG=−.000226 [−.000860, .000383]. The 4K/16K/65K BPB changes were +.000440/+.000735/+.000666. With earlier inference on both arms ΔG=−.000156 [−.000796, .000451] and the three loss changes were +.000440/+.000611/+.000596. Do not expand this intervention. The exposure measure moved in the intended direction, but no loss measure improved. This is a result about this pool and sampling algorithm on the public Harrier sample.

**Holdout comparison and citation correction.** The frozen 4× **change** in the 11:13 entry comes from the [cross-mixture forecast](https://github.com/marin-community/marin-logbooks/commit/3f59207b27c4ffd6629f7e29f2a715a24213f4db). The later link there concerns the growing 16× forecast. The strict panel used code from Marin packages. The separate public package panel remains sealed. Qwen3.5-35B-A3B, the total-size comparison, had .409322 short, .385046 full and .024276 gain. d2048 4× at 2048 had .034902 [.029310, .042840] higher full loss and .004092 [.002215, .006119] less gain.

**Order replication.** d1024 second-shuffle 65K forecasts through step 64 for the 128-step gain are .028635 on 4× and .030885 on growing 16×. Check first against each order's *own* 128-step outcome. Direct transfer of the first order tests the stability of levels as well as recipe differences.

**Reproduction of the public dev inputs.** Use `PYTHONPATH=PATH_TO_SWE_PRETRAIN uv run python -m logbooks.169-mochiko-context.agent_dev --sessions SPLITS/dev/sessions.jsonl.gz --out dev.parquet`. Group calls by session and repository, preserving the rendered thinking and tool returns as context. Use the official offset mask and original UTF-8 span lengths. The Qwen3.5 Base tokenizer files on the three pinned 0.8B, 2B and 35B revisions share SHA256 fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927. Use the byte-preserving version used for natural text. For a secondary analysis include only calls starting after at least 4096 or 16384 complete input tokens in **both** tokenizers.

### 2026-12-23 11:23 UTC - Revisit the cuBLASLt stall on the four-node mesh

The single H100 node needed a 118.40 GiB device allocation on the initial step. Stopped retries. Use the mesh of the successful 4× reference (`--mesh 4 1`) with `CUDA_LAUNCH_BLOCKING=1` again. To test the cuBLASLt frames above, set `XLA_FLAGS="--xla_gpu_shard_autotuning=false --xla_gpu_enable_cublaslt=false"` on the 16× growing arm. Use 8/16/32/64/112 saves before 128 (`cg169-d1536-65k-x16-128-growing-n4cp1-978f9c6b`). If successful, check whether the result replicates on 4× with the same flag. This changes GPU kernel choice and can change low-order arithmetic.

### 2026-12-23 11:29 UTC - Freeze AgenticBPB scoring and a second-shuffle endpoint

SWE-PreTrain public dev reproduced 495 resolved sessions from 66 repository groups, 65,555,631 rendered bytes and 6,968,299 argument bytes in 16,386 calls. SHA-256 of decompressed sessions 8cc9c41f2374952cdf3400812721118d5d64f0f88bac28558d96e22ca66deb84. Exact paired token file `agentic-ece785ef.parquet` SHA-256 ece785ef260dd601df336c9a7b20ea2eb19841eaa174d2565b3aade0900bf51d. It contains recoverable text, kept with the other research inputs under the original [SWE-PreTrain notices](https://github.com/wenhaochai/swe-pretrain/blob/56d3f1b7a168a9f55cf4dd4d633fe63f387365ea/DATA_LICENSE.md). The official mask selected 1,984,083 Mochiko tokens and 2,015,559 Qwen tokens. Calls starting after at least 4K, 16K and 65K complete tokens in both representations have 6,780,769, 4,965,040 and 849,557 argument bytes.

Use `agent_score --corpus FILE --size SIZE --stage STAGE --out RESULT --conditions 4k 16k 65k` with the matching checkpoint and attention settings, omitting 65k on first-phase tests. Score the fixed public set, changing only the cap within each checkpoint. Compare the original and improved 65K arms on d1024 and d2048, and include both Qwen references. Report on *all* calls, and on whole calls beginning beyond the short cap under both tokenizers. Use a paired bootstrap over repository groups. An inherited tool name and recorded reasoning condition the answer. There is no generation or execution check.

The scoring adaptation batches windows and projects argument tokens alone. Preserve the half-window stride and carry each token's original session offset. Check causality by changing four suffixes at full and half-plus-one lengths on the longest session. Require maximum absolute FP32 logit change ≤.001 at sampled predictor rows including the cuts, across all columns. This check samples fewer rows than the authors' exhaustive check. Native right padding and NumPy noise also differ. Exclude padding outputs.

**New order.** At d1024 65K update 128 the 4× and growing 16× gains on the new order were .029704 and .030709, compared with forecasts of .028635 and .030885. The difference .001005 [−.000459, .002491] compares with .000899 originally. Full loss improved .000985, 4K worsened .000020 and 16K worsened .001154. At 1024 the inverse root predicts .03035 vs .03161 (effect +.00126), compared with .03412 vs .03397 (effect −.00014) by log and +.00210 for the original shuffle effect. Also compare against carrying the original increments. The latter effect forecast is +.002205.

### 2026-12-23 11:34 UTC - Matched hardware for the intermediate prediction test

Disabling cuBLASLt changed the sampled stacks to NCCL group launches for all-gather, all-to-all and all-reduce. Collective counts again disagreed within a communicator and did not advance across three snapshots at 11:29:02, 11:30:16 and 11:31:12. Cancelled the affected trial. This rules out cuBLASLt as the only issue. The common trigger is unresolved. No loss observations came from this trial.

Use the same 16 GB200 devices (four four-device tasks, EP8, CP1) in each new d1536 run. Launch from [train15](https://github.com/marin-community/marin-logbooks/commit/8c1bc86c6cc225814fa8fcfcc21a16c56dac5bae) with `--phase 65k --updates 512 --mesh 2 1 --accelerator GB200` and 8/32/64/128/256 saves. Growing 16× `cg169-d1536-65k-x16-512-growing-n2cp1-gb200-708c8f23`, standard 4× `cg169-d1536-65k-x4-512-n2cp1-gb200-5638ba12`. Keep the +.001020 prediction for the effect at 128 and test the direct and d1024 increment rules at 256 and 512. Compare the standard 128 result to the earlier H100 estimate to check for discontinuity. Do not splice scores from the two devices.

### 2026-12-23 11:36 UTC - Score the public argument panel

Run `agent_report --caps 4k 16k SCORES...` and `agent_report --caps 16k 65k SCORES...` on complete files from [the frozen scorer](https://github.com/marin-community/marin-logbooks/commit/00bf5efa13b64db00ad2e25036c9da85e2ce2094). Use the 4× baseline first. Recompute ratios of sums in 4000 joint repository bootstrap draws, seed 169. Also compare 4K to 65K. Require frozen panel identity and exact pairing by session, repository, history and argument lengths.

**d512 16K 4× growing.** Two worker attempts encountered nonfinite loss at absolute steps 3965 and 4001. Automatic restarts from the last permanent save reached 4058. At 32 the gain advantage over standard attention was +.002094 [.000876, .003328] with 4K −.000184 and full −.002278. This schedule has a stability concern even if the later endpoint passes. Treat the 32 result as a screening result and require a fresh run before moving it up the ladder.

### 2026-12-23 11:39 UTC - Argument BPB and the effect of another doubling

The [public-dev adaptation](https://github.com/marin-community/marin-logbooks/commit/88db164d8c51433a326b3681b0fbc196fce0d3db) gives the following pooled BPB using the authors' argument masks. Each cap uses half-window stride.

| Model | 4K | 16K | 65K | 4K→16K gain | 16K→65K gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| d1024 4× after 1024 | .259236 | .207044 | .184036 | .052192 | .023008 |
| d1024 16× growing with early inference after 1024 | .259042 | .206777 | .183603 | .052265 | .023174 |
| d2048 4× after 2048 in the first phase | .181447 | .143387 | — | .038060 | — |

On d1024 the second-phase improvement in 4K→65K gain is +.000240 [.000173, .000323] or +.32%. Isolating 16K→65K gives +.000166 [.000103, .000260]. In the 4,965,040 bytes of calls beginning beyond 16K in both tokenizers (59 repositories), gain went from .031973 to .032206, difference +.000232 [.000145, .000357]. These improvements are considerably smaller than on books/code. The 4K and 16K controls improve too. Public dev, teacher forcing and the supplied tool name limit transfer to coding-task performance.

**First-phase dose check.** d512 4× growing at 128 reached .028765 vs .026673 standard. The change was +.002092 [.001059, .003121] with −.001720 full and +.000372 short BPB. The inverse-root forecast at 256 is .029063 using 8/32/128.

### 2026-12-23 11:40 UTC - Change long attention by layer with fixed weights

The 16K→65K exchange control suggests a deficit in using correct history. Sharpness can help copying and still hinder broader associations. Try changing the attention scale of earlier and later global layers in opposite directions while keeping the geometric mean fixed. No new training or kernel.

Apply the multiplier `exp((A + D z) clip(log(n/16384)/log(4), 0, 1))`. Here n is the number of causally visible keys in the document. Global layers have equally spaced z in [−1, 1] from first to last. Local layers stay unchanged. Under the current dropless inference code predictions through 16K should be identical. Verify this empirically. Positive D sharpens the final global layers and softens the first.

Use d768 growing 4× update 128 and d1024 growing 16× update 1024 at the earlier inference setting, `--qk 1.48 --log-scale 5632 .113 1`. Test `--depth-ramp` ±.08 and `--uniform-ramp` ±.08 separately against the unchanged scorer. Use the development book, code, lookup and MRCR panels. Only carry a direction forward if both sizes show better full BPB, the mean gain improvement is at least .0005 and short/16K losses are stable. If so, verify with prefix swaps, actions and a larger rung. Require at least .001 full BPB reduction and evidence of increased benefit on correct histories for a recommendation.

### 2026-12-23 11:46 UTC - Replicate the 4× attention effect in 16K training

d512 at update 256 gave G=.028836 vs .029063 predicted. Standard attention gave .026683. ΔG=+.002153 [.001199, .003089] (+8.1%), full −.001716 [−.002321, −.001098], 4K +.000437 [−.000082, .000965]. 8K cost .000438 [.000097, .000789]. This passes the point-estimate screen but carries a risk of short regression and was reached with two restarts. Repeat both arms with seed 169 for the shuffle, same initialization and same steps. If the new comparison loses gain or diverges, qualify it explicitly. Compare the average against the original short-cost and gain thresholds.

**d1536 follow-up.** The 16-device run did not advance to a checkpoint. All sampled processes had reached the blocking read of the optimizer step. Eleven communicators agreed within each group and had unchanged operation counts at 11:42:24, 11:43:28 and 11:44:30. Device utilization was 100% with 195–243 W power draw. Stopped this trial. Try one eight-device expert group across two GB200 hosts, removing the second group while retaining the global batch size. Use `--mesh 1 1` for both arms and leave the default memory settings. Preserve all forecasts and the same phase parent.

### 2026-12-23 11:53 UTC - Complete the d2048 16K holdout

After 2,048 updates, retain standard attention and 4× long-document weight as the common parent for 65K. Growing attention with 16× exposure increases measured gain by making the short window worse. Both schedules used the same first-phase token budget.

| d2048 16K recipe | Recent 4K BPB | Full BPB | Gain | Independent gain |
| --- | ---: | ---: | ---: | ---: |
| 4× | .442119 | .418614 | .023504 | .020184 |
| 16× growing | .443259 | .418650 | .024609 | .021241 |
| Difference | +.001140 | +.000036 | +.001104 | +.001057 |

On development the paired intervals for the first three differences are [.000443, .001893], [−.000693, .000738], [.000529, .001675]. On 142 independent documents (46 books, 48 code and 48 agent traces), 4K rose .000975 [.000241, .001730], full changed −.000082 [−.000888, .000702], gain rose .001057 [.000509, .001611]. Compared with Qwen3.5-2B, growing trails gain by .009615 [.007351, .012403] while achieving .06325 lower full BPB. The gap to Qwen3.5-35B-A3B is .003035 [.001115, .005086] with .03482 higher full loss.

**Prediction audit.** The [prediction locked through update 256](https://github.com/marin-community/marin-logbooks/commit/9f90f4287e79df8be6a444165197a2a66cc0570f) put growing at .024071, for absolute error .000538 vs .001135 holding 256 and .00356 extrapolating log-linearly. Growing gain at 8/32/128/256/512/1024/2048 was .016118/.019592/.022419/.023474/.024254/.024225/.024609. In paired resamples inverse root improves level error over hold by [.00029, .00089]. For the recipe contrast (+.000789 predicted) the error advantage is inconclusive [−.00070, .00072]. The forecast anticipated the short penalty (+.001080) and little full benefit (+.000291). On independent documents growth from 256 to 2048 was +.001509 [.000863, .002161], above the predicted development increment +.000598. The blind width extrapolation .026414 again missed high. A common mean .023502 was closer in point error by .000699, with the difference spanning zero in resamples.

**Real OpenAI MRCR.** On 66 examples with the two demonstrations and nonce supplied, gold body perplexity was 3.6161 recent, 3.7161 query only, 3.6535 with the answer removed, 1.0402 full and 1.0354 with oracle evidence. Recovery .9831 [.9768, .9887] is close to Qwen3.5-2B .9813 [.9752, .9866]. Body gain .368558 favors holding the 256 result (.368824) over inverse root (.373702). Log continuation would predict impossible perplexity .9767. Retrieval is near saturation on this slice. This is a teacher-forced diagnostic and does not establish free-generation accuracy.

**AgenticBPB public dev.** On all 66 repositories the 16× growing recipe improves both 4K (.181447 → .179983) and 16K (.143387 → .142065) tool argument BPB. Gain changes by −.000142 [−.000274, .000012]. Qwen3.5-2B gives .220108 → .159853 → .132900 at 4K → 16K → 65K, or .060255 and .026953 for the two increments. Its 4K→65K gain .087208 exceeds that of d1024 growing with earlier inference by .011768 [.008413, .014044]. Different starting losses matter throughout.

**Layer depth intervention.** Drop all four global query ramps. Each preserved loss through 16K exactly as intended. At 65K, full loss changes for depth +.08/−.08, uniform +.08/−.08 were respectively +.000771/+.002134/+.002316/+.000806 at d768 and +.000370/+.000714/+.001548/+.001226 at d1024. None met the carry-forward criterion.

### 2026-12-23 12:00 UTC - Lock three more forecasts and decompose the 65K effect

Using only updates 8/32/64 in d2048 65K 4×, inverse root predicts update 128 gain .020835 on books, .045354 on code, **.033094** equally weighted and .423987 on MRCR. The d512 16K shuffle replication using updates 8/32/128 predicts .027694 standard and .029305 growing at 256, difference +.001611. Freeze before scoring endpoints.

**D1024 at 65K, update 1024.** All four corners of the original factorial are now scored. Averaging equally over the two attention recipes or the two exposure settings gives these paired estimates. Interactions are the growing effect at 16× minus that at 4×. These intervals resample documents at fixed weights and training seeds.

| Change | Δ4K | Δ16K | Δ65K | Δgain [95%] |
| --- | ---: | ---: | ---: | ---: |
| 4× to 16× | −.000311 | −.000539 | −.001273 | +.000962 [.000338, .001592] |
| Standard to growing | +.000095 | +.000921 | −.001041 | +.001137 [.000193, .002092] |
| Interaction | −.000169 | −.000144 | +.000049 | −.000218 [−.000722, .000279] |

Both changes contributed. Using earlier inference on the growing checkpoints reduces the 16K penalty to +.000292 [−.000125, .000723]. With that correction the marginal gains are +.000942 exposure and +.001204 attention, interaction −.000260 [−.000774, .000252]. 16× standard alone improved full loss .001298 [.000407, .002210]. The combined corrected arm improved full .002361 [.001201, .003537] and gain .002145 [.001015, .003272].

The frozen through-128 inverse-root forecasts for 4×, 4× growing, 16× and 16× growing were .03084/.03091/.03113/.03101. Actuals were .03171/.03296/.03278/.03381. Extrapolating gain for 8× more updates missed low in all four cases. Holding 128 missed by more, but for the combined treatment difference holding (+.00090) beat inverse root (+.00017) with observed +.00210. This limits the simple law to short-range budget planning. Continue to test transfer of incremental gains from smaller completed rungs.

### 2026-12-23 12:01 UTC - Fit only the last global queries

A fixed scalar or a linear slope across global layers hurt both small models at 65K. Test whether adapting the direction of the query can help. Freeze the model through the penultimate block. Add a rank-eight residual to the query projection before RMS normalization, multiplied by clip(log4(visible keys / 16,384), 0, 1). Compare to a separately fitted per-head log scale with the same gate. Both start at zero effect and keep shorter predictions fixed by construction. Neither updates model weights. Test the initialization with the actual native scoring code.

Use the next-token loss from same-document predictors beyond 16K in 512 distinct intact 65K rows of Harrier. Sample from a new permutation (seed 170) of the d768 16× stream. Discard rows that hit a 64-token evaluation anchor using the existing overlap screen. This only screens for exact excerpts. It cannot establish novel pretraining data. The same frozen sequence of rows feeds all arms. For this pilot use one row per optimization step (65,536 tokens), 32/128/512 steps, Adam with global gradient clipping at 1, rank-eight rates .0005 and .002 and log-scale rate .01. This is a small add-on compute budget. Comparing with another 8 ordinary updates at 4.19M tokens each roughly matches tokens, with larger backprop cost and different training mix.

Screen on d768 4× growing at 128 with the earlier inference ramp. Use identical recent, 16K and full book/code suffixes, then MRCR and lookup. Require stable shorter losses, at least .0005 BPB lower full loss and a positive lower paired bound before transferring to d1024. If none clears, report the null and stop expanding this arm. If one clears, test the corresponding terminal run on d1024 on the same training stream, then verify correct-history dependence, action loss and fresh documents before recommending it.

### 2026-12-23 12:08 UTC - First d2048 point at 65K and predictions through 512

At 128, standard 4× measured .543188 / .527506 / .511242 BPB with 4K / 16K / full history on books and code. Gain .031946 (.020240 books and .043652 code) was .001148 below the [8/32/64 prediction](https://github.com/marin-community/marin-logbooks/commit/ccf0220d7c7aa630d157c07e95d3f0854ca021fc). MRCR gain .423235 was .000752 below forecast.

Freeze these G predictions before evaluating the later checkpoints. The hold, log and inverse-root models use the d2048 checkpoints at 8/32/64/128. The transfer rule adds the change from d1024 4× between 128 and the target update. Blend gives that increment and the inverse-root increment equal weight. Validate level predictions separately from the previously frozen between-arm effect.

| Update | Hold | Inverse root | Log | Transfer | Blend |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | .03195 | .03302 | .03400 | .03243 | .03272 |
| 512 | .03195 | .03335 | .03517 | .03355 | .03345 |

**AgenticBPB audit.** A separate CPU implementation compared all 495 dev sessions under both tokenizers and all three caps against the pinned upstream planner. All 2,970 plans matched, including packing and target positions for scored windows. A sentinel loss reproduced every call total to within 9.1e−13 bits. There are 1,984,083 Mochiko and 2,015,559 Qwen argument tokens. Under the authors' final-character rule, the two masks differ in byte coverage by one on 775 calls, while using the same denominator. Among calls after 16K in both tokenizers the first scored predictor sees a call-byte-weighted average 48,753 vs 45,120 history bytes at 16K, and 145,107 vs 139,488 at 65K. Use this shared subset as a secondary comparison. This audit tested accounting, independent of GPU numeric precision.

**d1536.** The two-host GB200 pilot had one communicator on which all eight ranks agreed. Counts were unchanged from 12:01:34 to 12:03:32 UTC (485 gathers, 241 reduce-scatters and 190 reductions per rank). The host processes were waiting at the first read of the step. Stopped the job. Try 32 H100 with two-way context parallelism, four-way expert parallelism, synchronous launches and no sharded autotuning, keeping the forecasts, optimizer and mixture intact.

**Adapter inputs.** The row preparation job read 1,076 rows, skipped 563 packed rows and one duplicate, and retained 512 intact rows. No retained row hit any of the 2,256 evaluation anchors. Training array archive SHA-256 `b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502`.

### 2026-12-23 12:18 UTC - A second d512 16K shuffle and the first 65K budget test

At d512 update 256, seed 169 produced .027449 G standard and .029302 growing, compared with forecasts .027694 and .029305. ΔG=+.001853 [.000906, .002822], 4K +.000246, 8K +.000513, full −.001607. **This is again an unstable run.** Attempts 0/1/2 hit nonfinite loss at absolute steps 4076/4075/4139. After restoring from 4058 the fourth attempt reached 4186. There is no basis for treating those retried trajectories as clean replications.

The paired average across the two shuffles gave ΔG +.002003 [.001097, .002928] (7.4%), full −.001662 [−.002276, −.001083], 4K +.000341 [−.000133, .000821], 8K +.000475 [.000169, .000788]. These intervals describe document sampling on the completed runs. The 4K point estimate passes the .0005 screen, and the positive 8K cost is a concern. Test the same 4× growing setting at d768 with the same 256-update budget. Stop expanding this setting if instability carries over or shorter quality continues to deteriorate. For a stability check run d512 at 75% learning rate for the same data order that incurred three restarts, seed 169. Require a clean run and evaluate both gains and losses against the original standard baseline.

**d2048 65K reference.** 256 updates gave G=.032869, 4K .543629, 16K .527894, full .510760. Short and full each accounted for roughly half the improvement since 128. Inverse root and blend each missed by .00015 compared with .00092 for hold and .00044 for transfer. The paired error advantage over holding is uncertain on these data. At 128 the separate actions panel gave .765774 → .655362 → .617106. On books and code, substituting another history above 16K cost .02486 BPB relative to the correct history, including .00859 of harm relative to truncation.

**d1536.** The H100 trial with two-way context parallelism reached the first main step, stalled on collective launches and showed identical counts on all 42 communicators at 12:11:02, 12:12:04 and 12:13:01. Stopped this pilot. A [separate diagnostic](https://github.com/marin-community/marin-logbooks/commit/f6d1127ef85f09d79f47192c0e455c844edff86d) now runs the loss and gradient calculation once on the handoff batch before the integrated update. Test with 16 GB200 again and watch mode diagnostic. Also isolate 16× exposure alone with standard H100 attention and the original successful 32-device layout.

**Query adapter check.** The one-device CPU test for matching stock BF16 scores at initialization found a maximum .0007601 nat difference in the tiny model. The split final layer of the unmodified network reproduces this difference. Measure zero-response adapters on GPU before interpreting changes and check the native unsplit path separately.

### 2026-12-23 12:39 UTC - The large 65K reference and three different notions of catching up

The d2048 4× standard reference completed 512 updates (2.147B tokens) on 64 GB200. It starts from the common 16K extension at step 222836, earlier in pretraining than the planned complete d2048 recipe. All intervals below use paired resampling of the task's units, conditional on the trained models.

| Book/code mean at 65K | 4K | 16K | Full | G from 4K | G from 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| d2048 4× standard | .542780 | .527387 | .509082 | .033698 | .018305 |
| Qwen3.5-2B | .632032 | .610099 | .582911 | .049121 | .027188 |
| Qwen3.5-35B-A3B | .512406 | .493816 | .467605 | .044802 | .026212 |

8K and 32K d2048 BPB were .537300 and .521489. Relative to d2048, Qwen2B gained .015423 more [.010814, .020158] while paying .073829 more [.066853, .081234] at full length. Qwen35B gained .011103 more [.007023, .015585] with .041477 lower full loss [.035506, .047688]. Their advantages for G from 16K were .008882 [.005333, .012613] and .007906 [.004698, .011559]. The active-size reference starts with much higher loss. Matching G by degrading the short side would move quality in the wrong direction. Swapping out the history beyond 16K at d2048 cost .02475 BPB vs correct history, almost unchanged since update 128 (.02486). The penalty vs truncation fell from .00859 to .00644. The increase in G from 16K mainly reflects reduced interference by this diagnostic.

On 48 real OpenAI MRCR prompts, gold answer body perplexities (recent, full, matching turn removed, oracle) were 3.9063, 1.0503, 3.8319, 1.0317 vs 4.9231, 1.0612, 4.7671, 1.0404 for Qwen2B. Oracle-normalized recovery was .97143 vs .96232. The paired difference +.00912 [.00259, .01589] resolves a small advantage on this subset even though marginal intervals overlap. This is teacher forcing with the requested prefix given. It does not measure generated MRCR accuracy.

The separate long actions panel gave .766557 → .653599 → .613126 at 4K, 16K and full. On public AgenticBPB dev, d2048 gave .181672 → .143123 → .127332, G=.054340 and G from 16K=.015791. At 128 updates they were .054165 and .015559. Qwen2B reached .087208 and .026953 with .132900 full BPB. Qwen35B reached .060508 and .018148 with .095644 full. On the same late calls in both tokenizers, G from 16K was .022009, .035793 and .024248 respectively. Retrieval and raw loss would both overstate progress toward the context-use target here.

**[Frozen budget forecast](https://github.com/marin-community/marin-logbooks/commit/9378b4bc3737ef4e1547cfdf7506d33fe5642199).** At 512, absolute errors for hold, inverse root, log, d1024 increment and blend were .00175, .00034, .00148, .00015 and .00025. The paired advantage in absolute error of inverse root over hold was positive [.00006, .00186]. Transfer beat inverse root on the point estimate, with a paired difference in error [−.00208, .00026]. Keep both as comparators.

**Adapter result.** [Preserving the native scan](https://github.com/marin-community/marin-logbooks/commit/fc5664e7dfd73ae6efa455beb6c9d78659c38466) at inference restored stock scores at initialization for both CPU scan layouts and within 2.23e−6 bits per row on H100 (967 rows). Re-evaluated all [adapter runs](https://github.com/marin-community/marin-logbooks/commit/8ea4421b30d706b1fe356015b0ce615fbc995e82). At 32, 128 and 512 updates the full BPB changes were −.000020, +.000078, +.000116 [−.000084, .000307] for rank eight at .0005, +.000033, +.000396, +.000276 [−.000028, .000592] at .002, and +.000073, +.000021, +.000189 [−.000036, .000416] for head scaling at .01. Discontinue these adapter settings.

**16K.** d512 growing at 75% LR also hit nonfinite loss, at steps 4019, 3978 and 3964 on the first three attempts. Do not promote this variant. At d768, freeze inverse-root G=.023082 for 256 updates using 8/32/128. Check both 4K and 8K costs.

**65K scheduling.** The d1536 diagnostic completed a separate forward and backward pass, then stalled in the integrated update with no count changes across 11 communicators between 12:20:33 and 12:22:44 UTC. Stopped it. [Test dense Gram products](https://github.com/marin-community/marin-logbooks/commit/f8fc4ff87cba018ccf34ee09ef6b4eed63dfc440) separately from the H100 exposure-only control. Do not combine optimizer variants in the estimate of a recipe effect.

### 2026-12-23 12:40 UTC - Early d2048 joint prediction

Using 8/32/64 updates of 16× with growing attention, predict G=.032304 at 128 (.020578 books, .044031 code). Compare to the earlier width-only prediction of a +.000654 change from standard, or .032600 using the measured .031946 reference. Use the original growing inference schedule for the scaling test, then apply the separate d1024-selected earlier ramp as an intervention.

At d1536, replacing the Gram kernel did not resolve the integrated update stall. Both hosts reached the step read and all 11 communicator counts were unchanged across 12:38:43 and 12:39:57 UTC. Stopped this pilot. Standard attention continues to run at d1536 using 16× sampling on 32 H100. Prioritize that contrast and the full d2048 factorial. The d2048 matched-rate control will use 4×, standard attention, and a .31648 multiplier for 128 updates. Test longer budgets by resuming from step 223348 and saving after 1024 and 2048 total updates.

### 2026-12-23 12:45 UTC - Short-context cost at 16K and a causal cache test at 65K

**d768.** At 256 updates of 16K extension, G=.023578 for 4× growing vs .022164 standard. The forecast missed by .000497. Paired ΔG=+.001415 [.000674, .002156], full −.000819 [−.001337, −.000293], 4K +.000596 [.000183, .001026] and 8K +.000332 [.000000, .000685]. The 4K cost exceeds .0005 on the point estimate. Stop this line at 16K.

**65K budget check.** [Retrospective scorecard](https://github.com/marin-community/marin-logbooks/commit/2ccac4b28a6527bd79379c9ff3d123ec0a51a37d). At this cutoff, for 14/9/5/4 trajectories at 128/256/512/1024 respectively, level MAEs ×10⁶ were 701/731/1753/2758 for holding and 566/419/708/1844 for inverse root. For 7/6/3/3 contrasts, errors were 395/526/205/848 for holding the early difference vs 278/665/561/1296 for inverse root. The 1024 endpoint covers one width only. Treat the last measured contrast as a serious decision baseline. Use the balanced scorecard when additional trajectories finish.

**Cache plan.** Evaluate [continuous cache interpolation](https://arxiv.org/abs/1612.04426) separately from training. Store the model's normalized last hidden states and their observed next tokens. At predictor i use keys j < i − guard. Try guard 0 or 16384, temperature multiplying cosine similarity in {8,16,32,64,128} and mixture weights {1/1024,1/256,1/64,1/16,1/4}. Return to the native distribution only when no eligible keys exist. Include the probability penalty even on misses. Use the same rule at 4K, 16K and full via `measure --continuous-cache --conditions 4k 16k full --sources book code`. Score with `cache_grid --scores FILE --corpus PANEL`. At d768 4× growing + early inference update 128, choose the setting with lowest full BPB among nonnegative ΔG and ΔG from 16K, with both shorter costs ≤.0005. Include no cache. Transfer the fixed choice to d1024, then d2048 if full BPB improves. Count storage and extra attention separately. No tuning on the independent panels.

### 2026-12-23 12:49 UTC - The first d2048 treatment prediction missed the sign

At 128 updates, d2048 16× growing reached G=.031269 vs .032304 from earlier checkpoints and .032600 from the smaller widths plus the d2048 standard reference. Relative to 4× standard the paired changes were G −.000677 [−.002193, .000758], full +.001185 [−.000213, .002679], 4K +.000508, 8K +.000483, 16K +.001444 and 32K +.001294. The width-only predicted change +.000654 missed by .001331, larger than the miss from predicting zero. The document interval covers both signs. At 512 the late .10 inference slope on the standard reference also hurt full loss +.000886 [−.000382, .002153].

Freeze the following 16× growing levels (effects vs predicted 4× in parentheses). Use 8/32/64/128 and the same d1024 donor endpoints as before.

| Updates | Hold | Inverse root | Log | Transfer | Blend |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | .03127 (−.00068) | .03228 (−.00074) | .03328 (−.00072) | .03266 (+.00023) | .03247 (−.00026) |
| 512 | .03127 (−.00068) | .03261 (−.00074) | .03446 (−.00071) | .03313 (−.00042) | .03287 (−.00058) |

At d1536, 16× standard completed without interruption. Its 8/32/64 predictions for 128 are .019608 books and .040783 code (.030196 equal-weight gain). Retain d2048 4× growing and add 16× standard (`cg169-d2048-65k-x16-512-p2048-gb200-13e81c70`) to isolate the components. All four arms use the same schedule and save grid.

**Cache precision.** The first GPU trial failed the probability range check. Independently reducing matched and total exponentials can round the denominator below the numerator. Form the denominator as matched + unmatched and retain the strict range check. Re-test.

### 2026-12-23 12:54 UTC - Normalize cache partitions on the host

The second GPU cache job also failed the probability check. The partition change alone did not fix it. Move the final ratio to float64 on CPU after transferring only the two per-target sums. Validate the partitions, layout, empty-memory mask and output probabilities. The four cache tests passed. Keep the same selection rule.

### 2026-12-23 12:58 UTC - Compare the forecasts and isolate intact sequence exposure

d1536 16× standard reached .030142 G at 128, .000054 below the forecast. Versus 4×, ΔG=+.000443 [−.000228, .001106], 4K +.000097, 16K +.000103, full −.000346. At d2048, using the practical earlier ramp at 128 on the 16× growing arm moved G to .031973, just .000027 higher than 4× [−.001378, .001441], with full loss +.000480. At 256 the original ramp yielded G=.033029, ΔG=+.000160 [−.001098, .001348], Δ4K −.000116, Δ16K +.000587 and Δfull −.000276. Log had the smallest level error (.00025). Transferring the d1024 increment predicted the difference within .00007. The sign changed since 128 as this model predicted, but differences in prediction error for the contrast remain inconclusive.

**Intact sequence experiment.** Use two existing [r3 caches](https://github.com/marin-community/marin/blob/ee20bbb0b5d1800dd3a5a9e4d944af995180487f/experiments/lce_mix_natural/mix.py) as read-only sources. This is a controlled substitution in Harrier for #169, separate from the mix design in [#162](https://github.com/marin-community/marin-logbooks/issues/162). Their same-region metadata gives 48.69B Longmino tokens and 24.24B cross-repository tokens before filtering. Sample 2048 screened 65,536-token windows with seed 171, half per source. Exclude internal EOS, duplicate rows and records matching any of the seven panels' 64-token evaluation anchors. The archive stays private under the experiment prefix.

Test d768 16× growing for 128 updates at unchanged budget. Compare unchanged Harrier (control), same-cell intact Harrier substitutions (H), and balanced Longmino and cross-repo substitutions at the same positions (N). Target only fragmented long-stream slots. Preserve all other examples, order, loss weights and optimizer. H changes both packing and sampled documents. N−H estimates the further change from content given the same replacement count. Compare at the original ramp for prediction and fixed early ramp for decisions. At 128 use a full-loss reduction of at least .0005, positive lower bound on ΔG, ≤.0005 costs at shorter windows and positive ΔG from 16K to choose a candidate for d1024. Check both domains and independent actions before scaling. This panel is for development.

### 2026-12-23 12:59 UTC - Freeze the d768 continuous cache choice

On [the corrected cache scorer](https://github.com/marin-community/marin-logbooks/commit/8c167cca24c215090a2c2172492ea1ed6c2d1c3b), the native total bits matched existing scores on every one of 237 rows. The d768 rule selected guard 0, cosine multiplier **32** and mixture weight **1/16**. Δ4K −.000526, Δ16K −.003554, Δ65K −.005942 [−.008372, −.003658], ΔG +.005416 [.003413, .007754], ΔG from 16K +.002388 [.000616, .004423]. Intervals here are exploratory after searching the grid.

There is a domain tradeoff. At 4K books paid .002290 and code saved .003341, whereas at full length both improved (.005733 books, .006150 code). Test the exact fixed choice on d1024 16× growing + early inference at 1024 updates and 4× standard as a control, then on d2048 if the full improvement survives. For a secondary control, retain the originally specified weight grid and set the mixture weight to 1/256 for a 4K cap, 1/64 for a 16K cap and 1/16 for a 65K cap. This checks whether short losses can also be reduced. Keep the fixed-weight treatment as primary. Separate inference costs from the effect of extension training. Test causality on GPU and use held-out data before drawing conclusions.

### 2026-12-23 13:03 UTC - The early training ramp and data preparation

At d1024 4× early training, 1024 updates gave .033114 G. Relative to 4× standard, ΔG=+.001401 [.000653, .002195], Δ4K +.000092, Δ16K +.000170 and Δfull −.001310 [−.001952, −.000677]. All shorter windows passed the point screen. The log forecast was close on the level (.03330) and backwards on the effect (−.00147). Holding the early effect (+.00126) was closer than inverse root (+.00070). The d1024 joint treatment remains ahead on both gain and absolute full loss.

The first natural-source worker stopped at a dtype check. Both published token stores use int64. Validate against vocabulary size before converting the matching candidates to int32, including the bytes used for deduplication. The local test now mixes 32- and 64-bit integer storage and checks bitwise replay.

### 2026-12-23 13:05 UTC - The d768 cache weight does not transfer to d1024

At update 1024 on d1024 16× growing + early inference, the frozen cache setting raised G by .002935 [.001564, .004481] while **hurting 4K by .003201** and full by .000266. On standard 4×, ΔG=+.003344 with +.003242 worse short and −.000101 full. Reject both fixed 1/16 and changing only the shorter weights. Separate native scores again match all 237 rows on each model exactly.

The lighter weight 1/64 (cosine multiplier 32, guard 0) reduces 4K, 16K and full by .000631/.000878/.001410 on 16× growing + early inference. The corresponding reductions are .000603/.000978/.001581 on standard 4×. Freeze **1/64** for d2048 standard and the practical treatment at 512. This is a fresh transfer test after the first setting failed. Require full improvement and no significant short harm. Continue to label cache evaluations separately.

At d2048 update 256 the practical 16× growing + early-inference treatment gave ΔG=+.000588 [−.000662, .001774], Δ4K −.000116, Δ16K +.000553, Δ32K +.000685 and Δfull −.000703. G from 16K improved by .001256 [.000143, .002346], with part of the change due to the 16K cost. Keep the 512 test and secondary evaluations fixed.

### 2026-12-23 13:13 UTC - Training transfers to long actions and stalls on book/code

At 512 updates of d2048, 16× growing gave G=.034055, ΔG=+.000357 [−.001117, .001774], full −.000078 and 4K +.000279. Relative to 4× standard the original contrast predictions all missed low. Transferring the increment was closest at −.00042 (absolute error .00077), compared with .00103 from holding. The level errors differed a lot more, .00040 log, .00093 transfer, .00119 blend, .00145 inverse root and .00279 hold. For each extrapolation the paired error difference vs hold excluded zero on the level but included zero on the effect. Width and budget extrapolation have yet to resolve a sub-millibit recipe choice.

| d2048, 512 updates | 4K | 16K | 32K | Full | G from 4K | G from 16K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Books/code, standard | .542780 | .527387 | .521489 | .509082 | .033698 | .018305 |
| Books/code, 16× growing + early inference | .543058 | .527710 | .522289 | .508768 | .034291 | .018942 |
| Actions, standard | .766557 | .653599 | .620151 | .613126 | .153432 | .040473 |
| Actions, 16× growing + early inference | .766110 | .652696 | .618526 | .607491 | .158619 | .045204 |

On books/code, the earlier inference schedule gives ΔG=+.000593 [−.000884, .002071]. The cost at 32K is .000800. No adoption at this horizon. The 16K exchange benefit changed from .02475 to .02556 and the interference penalty from .00644 to .00662. On actions, ΔG=+.005187 [.003060, .007222], ΔG from 16K=+.004731 [.002928, .006408], Δfull=−.005635 [−.007509, −.003660]. This motivates a separate tool-argument check. On real MRCR, recent → full PPL was 3.911 → 1.046, removed 3.818, oracle 1.032. Paired recovery Δ=−.00140 [−.00480, .00176] vs standard.

**Cache transfer fails again.** At d2048, 1/64 increased 4K/16K/full loss by .001040/.000915/.001048 on standard and .001034/.000935/.001096 on the joint arm. Both full costs have positive lower bounds. Even the best exploratory setting on the joint arm reduces full loss only .000125. No promotion. Native totals agreed exactly across both 237-row checks. The [GPU causal tests](https://github.com/marin-community/marin-logbooks/commit/e9e99000fdbbae12dd128a92fcb6bd057239e3d9) changed each suffix including its first token at four cuts on a full book and package per model. Native log probabilities and cache masses on preceding targets were invariant at d768 and d2048. Maximum absolute errors vs host FP64 were 2.93e−6 and 3.12e−6.

**New inputs.** The repaired same-region worker selected 1024 windows per source. Screening upstream cross-repo records against 2256 anchors rejected nine of 1033 checked records. All 1024 checked Longmino records passed. The private archive SHA-256 is `b75b3a286f41ff743b01eb3da84944a8ade431617c70041fa41fccb8761b9834`. This screen checks sampled exact matches. It cannot exclude prior model exposure or partial overlap.

### 2026-12-23 13:16 UTC - Conditional predictions for the two remaining d2048 recipes

The 4× standard and 16× growing endpoints are available. Before scoring either remaining arm at 128 and beyond, predict the missing cells from an exposure change under the same attention schedule at d1024 and the same update. For standard, add (16× − 4×) at d1024 to the d2048 4× endpoint. For growing, subtract (16× growing − 4× growing) at d1024 from the d2048 16× growing endpoint. This uses two measured d2048 endpoints, with no measurement from the target arm. It tests whether the effect of a data change transfers. Keep this test separate from forecasting a later checkpoint within a trajectory.

| Update | 16× standard | vs 4× standard | 4× growing | vs 4× standard |
| ---: | ---: | ---: | ---: | ---: |
| 128 | .03244315 | +.00049684 | .03084618 | −.00110013 |
| 256 | .03389094 | +.00102172 | .03263655 | −.00023268 |
| 512 | .03421734 | +.00051914 | .03370195 | +.00000375 |

Compare with zero exposure effect, carrying the whole treatment effect vs 4× from d1024 and holding the latest within-width effect. Split books and code to check cancellation. The small d768→d1024 and d1024→d1536 backtest suggested much better aggregate than individual-domain accuracy. Treat this as a new rule selected on small rungs.

**AgenticBPB.** d2048 16× growing + early inference at 512 yielded .181325/.142372/.126356 BPB at 4K/16K/full. G=.054969, +.000629 [.000433, .000747] vs 4× standard. Δfull −.000976, Δ4K −.000347. G from 16K rose .000226 [.000114, .000296] and .000313 [.000155, .000404] on the common late calls. Improvements are smaller than on the separate action panel. This recovers about 1.9% of the 4K→65K gain gap to Qwen2B.

**Intact windows.** The planner found 5450 long slots among 8192 d768 training rows, including 1533 fragmented slots. A deterministic sample of 1024 unique slots across 111 cells (12.5% of all rows) has 241/256/256/271 slots by quarter. The same-cell substitutions should increase the share of within-document prediction weight above 48K from .13200 to .15528 and above 63K from .00752 to .00944. The plan and the natural donor archive have matching anchor digests. Verify with the [training reader](https://github.com/marin-community/marin-logbooks/commit/fa882f95b1ccc43368166370c076bc5100c92a90).

### 2026-12-23 13:17 UTC - A packing control at fixed tokens

G from 16K is the difference between correct-history benefit and unrelated-history cost. Try reducing the latter by retaining earlier documents in a packed row during training. At d768, train 4× and 16× growing with `--history row`, preserving the token order, EOS markers, losses, attention scaling and optimizer. The input changes the cross-document mask. This can also change which kernels execute and whether position-dependent operations see a boundary. Compare to original d768 growing for both weights. Validate the actual Grug data stream in a fixture with internal EOS. Use the same 128-update horizon and 8/32/64 saves as the intact-window experiment. Freeze forecasts from those first three saves before testing. For the practical early ramp require a lower full loss (at least .0005), positive lower bound for G improvement, improved G from 16K, and costs of at most .0005 at each shorter cap. If competitive, compare prefix swaps and real MRCR.

### 2026-12-23 13:20 UTC - Freeze two longer d2048 bets

For d2048 4× growing at 128 use .031700 G from updates 8/32/64 (.018987 books and .044412 code). The separate conditional estimate from the other two arms is .030846.

**Late budget transfer.** For each of 4× standard and 16× growing, anchor at the measured 512 d2048 point. For each further doubling add one third of the corresponding d1024 gain change from 128 to 1024. This compares amounts of training at the same token budget per update (4,194,304). Before scoring either extended arm, freeze these G predictions. The standard output is `cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7` and growing `cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148`, both resuming at 223348 with the same optimizer and shuffle, saves at 223860 and 224884. Evaluate the original attention schedules for forecasting and keep the earlier inference ramp separate.

| Updates | Arm | Hold | Inverse root | Log | Transfer per doubling |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1024 | 4× standard | .03370 | .03366 | .03500 | .034406 |
| 1024 | 16× growing | .03405 | .03355 | .03529 | .035162 |
| 2048 | 4× standard | .03370 | .03383 | .03593 | .035113 |
| 2048 | 16× growing | .03405 | .03375 | .03641 | .036270 |

Here the two fitted curves use 8/32/64/128/256/512. They can predict a decline under a monotone fit if the most recent observation exceeds the fit. Include their arithmetic mean as a baseline. For 1024 also use the exact 512→1024 donor increment. The new rule's estimated changes vs standard are +.000756 and +.001156. This is a post-hoc candidate selected on earlier horizons. A slope from a donor with less than one doubling performed poorly, so test the rule only with enough donor history.

### 2026-12-23 13:27 UTC - Predict 4× growing beyond 128

Measured .031408 G on d2048, Δ−.000538 [−.001789, .000613] vs standard. The inverse root overpredicted by .000292. The other-arm exposure rule underpredicted by .000562. With the first four points in hand the following budget forecasts are fixed.

| Update | Quantity | Last | Inverse root | Log | d1024 increment | Blend |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | G | .03141 | .03207 | .03325 | .03283 | .03245 |
| 256 | Δ vs standard | −.00054 | −.00095 | −.00074 | +.00040 | −.00027 |
| 512 | G | .03141 | .03243 | .03457 | .03334 | .03288 |
| 512 | Δ vs standard | −.00054 | −.00092 | −.00060 | −.00021 | −.00057 |

**One additional baseline for later budgets.** Pool the two d1024 slopes from 128→1024 and hold the d2048 treatment difference at its 512 value. That adds .000907 per doubling to each arm. Predictions are .034605/.034962 at 1024 and .035512/.035869 at 2048 (standard/joint). Keep the independent slopes as the primary. The [paired transfer scorer](https://github.com/marin-community/marin-logbooks/commit/4bcb5bcd08416c95411be4017b01470aa6f19735) reproduces the earlier forecasts. The direct and same-attention exposure rules coincide for 16× standard. Only the two 4× growing points at d1024 distinguish these rules in the five-point exploratory backtest.

**Reader verification.** All 8192 training rows matched the d768 plan in both arms. The interventions raised intact windows from 3917 to 4941, 48K+ prediction weight from .13200 to .15528 and 63K+ from .00752 to .00944 at constant target masks. Repeated row count stayed at 21. No matches to the 2256 sampled anchors. Proceed to both 128-update pilots.

### 2026-12-23 13:31 UTC - Common learning rate of gain across recipes

With the unrounded donor slope .000907421, the shared-slope forecasts are .03460562/.03496219 at 1024 and .03551304/.03586961 at 2048. Run `python -m logbooks.169-mochiko-context.paired_transfer --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz --json` with the 65K panel and scores from the launch index. No verification flags. In the paired backtest over 10 levels the MAEs were .000631 shared vs .000611 independent from update 128 and .000343 vs .000344 rolling. Over five contrasts they were .000862 vs .000510 and .000674 vs .000567. Paired differences in MAE include zero throughout. For the two 4× growing corners in the exploratory backtest, MAE is .000075 from the exposure change vs .002527 from directly transferring its difference from standard. This is one pair of widths and two correlated checkpoints. See how it fares on d2048.

**Inference side experiment.** Test if distant document frequencies **in excess of model predictions** can correct language modeling errors. Freeze observed successor and expected probability counts on predictors ending before the last 16,384 prompt predictions. Add λ log((observed + .5)/(expected + .5)) to the vocabulary logits. Compare to a same-domain wrong document. Use 0, .125, .25, .5, 1 on d768 4× growing early inference at update 128. Only advance a positive strength if the derivative of full BPB is negative and the best setting reduces full BPB by .001 with a positive paired lower bound for ΔG, no book or code regression, 32K cost ≤.0005, exact 4K/16K parity and an advantage over swapped biases. Transfer unchanged to d1024 16× growing early inference at 1024, then d2048 if it holds. Report separately from training because expected counts require the vocabulary projection over the prefix.

### 2026-12-23 13:34 UTC - Forecast two complete 65K phases

**Whole-row attention.** Before 128-update scoring, freeze .030772 and .030774 from 8/32/64 on d768 at 4× and 16× growing, respectively. Compare with the existing document-boundary controls. Repeat both at the earlier inference ramp for the practical check.

**Schedule endpoints.** To measure whether extrapolation fails at the scheduled close, extend the four main arms on both d768 and d1024 from the last save to the exact endpoint. At these widths the 65K phase is 534 and 1429 updates from the published 16K checkpoints, ending at 15303 and 40941. Preserve existing absolute steps, optimizer and data order. These both extrapolate from about 72% of the phase. Score at matching attention, then at earlier inference on the two growing arms. Save d768 at 512 too for a matched d1024 and d2048 donor, with no retroactive changes to earlier tests.

| Width | 4× standard | 4× growing | 16× standard | 16× growing |
| --- | ---: | ---: | ---: | ---: |
| d768 hold | .02783 | .03090 | .02903 | .03175 |
| d768 inverse root | .02737 | .03061 | .02839 | .03105 |
| d768 log | .02803 | .03103 | .02920 | .03152 |
| d1024 hold | .03171 | .03296 | .03278 | .03381 |
| d1024 inverse root | .03134 | .03206 | .03205 | .03248 |
| d1024 log | .03296 | .03345 | .03385 | .03402 |

Use `horizon` with updates 8/32/64/128/256 and 384 for d768 or 512/1024 for d1024. Compare those three forecasts with a new anchored log baseline. Add log2(target/last) times the measured change per doubling between 128 and last. This avoids moving the curve away from the actual last point. Use the same metric (books/code 4K→65K), weight widths equally and arms equally within width. Also measure error of the three contrasts vs 4×. Compare the observed change in loss and in gain against changes in earlier budgets. For cross-width transfer, apply the d768 change from 384 to 534 directly to d1024 at 1024 to predict 1429. Use the joint and standard arms on a second d1024 data order to test the reproducibility of those endpoint differences.

### 2026-12-23 13:41 UTC - A positive gain from degrading both losses

**D768 row history.** At 128 updates, 4×/16× growing with no document block mask yielded .031533/.031767 vs forecasts .030772/.030774. On the practical earlier inference setting:

| Long weight | Δ4K | Δ16K | Δfull | ΔG | 95% paired interval | ΔG from 16K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4× | +.001768 | +.001176 | +.000753 | +.001015 | [.000357, .001701] | +.000423 |
| 16× | +.001350 | +.000386 | +.000375 | +.000975 | [.000428, .001500] | +.000011 |

All measured cap losses increased. Keeping the original ramp, 4K costs were identical and full costs +.000689 and +.000485. Reject this change even though both gain intervals exclude zero.

**D2048 4× growing.** At 256, measured G=.032728, Δ−.000141 [−.001229, .000951]. The conditional exposure prediction missed by .000091 and the d1024 budget increment by .00010 vs .00132 holding. The latter got the sign of the effect wrong. Blending it with inverse root missed Δ by .00013. With earlier inference, ΔG=+.000420 [−.000649, .001469], full −.000531, 4K −.000111, 32K +.000763.

**Full schedules.** [Repeated continuation](https://github.com/marin-community/marin-logbooks/commit/fa63989324d263332cfe64f73f3e34869ca03247) verified against all ten preceding checkpoint identities. Anchored-log predictions in 4× / 4× growing / 16× / 16× growing order are .02806384 / .03103203 / .02944584 / .03200633 at d768 and .03205289 / .03342200 / .03321653 / .03434402 at d1024.

### 2026-12-23 13:42 UTC - Freeze one vocabulary correction and intact window forecasts

**Frequency residual.** On d768 4× growing early inference at 128, [document frequency corrections](https://github.com/marin-community/marin-logbooks/commit/9ee5cbd86f503d13e133bc3b2e48b3b52ab30133) give changes in full loss of −.001820/−.003103/−.004165/−.000779 at strengths .125/.25/.5/1. Freeze **.5** for d1024 and any further primary tests. It improved book/code gain from .030447 to .034612 (+13.7%, paired Δ [.002860, .005545]). Full losses on books and code dropped by .006431/.001899. Matched wrong-document biases cost .003574 on average. 32K loss fell by .002244 and 4K/16K were unchanged. All 316 native bits totals reproduced exactly. Use `residual_report --corpus /tmp/m169-eval65-v1.jsonl.gz --scores scratch/scores/cg169-bias65-d768-65x4gr-u128-a.jsonl`. The interval is conditional on the selected setting, model, panel and donor permutation.

Keep the prespecified .001 full-loss threshold and no domain reversal. Separately, test whether one halving at a doubling of width helps transfer. That secondary diagnostic uses .25 at d2048, with .5 retained at d1024. Use the same development and unseen documents to evaluate model and topic dependence if the primary transfers. Test the same method on long actions and independently confirm that changing a scored suffix cannot affect the stored bias or earlier predictions.

**Intact pilots.** Predict G=.030271 for same-cell Harrier donors and .030667 for the mix of Longmino and cross-repo documents at the original inference schedule. These use 8,32,64 at d768 to forecast 128 before scoring it. For the practical check, compare each with 16× growing at the earlier inference ramp and compare the two treatments with each other.

### 2026-12-23 13:48 UTC - Frequency correction transfers once. Stop the intact pilot

At d1024 16× growing + early inference after 1024, strength .5 cut full loss by .001905 BPB, with 4K/16K unchanged and 32K −.000441. The gain rose from .033858 to .035763 (+5.6%), paired Δ [.000975, .002865] BPB. The improvement splits into .003508 books and .000301 code. No convincing code effect (interval [−.001001, .001608]). Permuting biases within domain costs .002957 BPB. All 316 native totals reproduced. This passes the gate for d2048. Evaluate both 4× standard and 16× growing early inference at update 512. Keep .5 primary and .25 secondary.

The same-cell and natural intact-window changes reached .031128/.031114 vs predictions .030271/.030667 at d768. Earlier inference yields:

| Replacement | Δ4K | Δfull | ΔG | 95% paired interval | ΔG from 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same Harrier cells | +.000784 | +.000558 | +.000226 | [−.000304, .000751] | −.000014 |
| Longmino and cross-repo | +.001216 | +.000950 | +.000266 | [−.000449, .000932] | −.000116 |
| Natural minus same-cell | +.000432 | +.000392 | +.000040 | [−.000625, .000720] | −.000102 |

Dropping both treatments. Exposure beyond 48K changed by 2.33 percentage points of training mass without a gain from 16K. This tests specific substitutions in 12.5% of rows for 128 updates. It does not evaluate the full natural mixture under development in #162.

### 2026-12-23 13:52 UTC - Attenuation with width in the frequency response

**The fixed correction fails at d2048.** With the d768-selected .5 on d2048 at 512 updates, mean gain changes on 4× standard and 16× growing with early inference were +.000536 [−.000075, .001170] and +.000319 [−.000264, .000931]. Both are under the target. Code gets worse by .000019 and .000124, and so does 32K loss on both domains. No adoption.

**Secondary test.** Halving strength as width doubles gave:

| d2048 with .25 | Δ4K and Δ16K | Δ32K | Δfull | ΔG, books | ΔG, code | Mean ΔG | Mean G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 0 | −.000452 | −.000828 | +.001353 | +.000302 | +.000828 [.000516, .001151] | .034526 |
| Joint, earlier inference | 0 | −.000428 | −.000714 | +.001178 | +.000249 | +.000714 [.000418, .001027] | .035004 |

This smaller effect is below .001. It is useful as a separate diagnostic. Corrected 65K loss for the joint arm is .508054 vs .509082 on standard without correction. Swapped biases at .25 increased full loss by .000424 and .000398. Native totals agreed exactly on both arms. Test .25 on the action panel. Keep the separate package test sealed for a recipe decision. The derivative of full loss at zero went from −.01680 at d768 to −.01023 at d1024 to −.00520 at d2048 on the selected inference runs. The latter two widths used different doses. There is less residual error of this kind for a bigger model to fix.

**Conditional residuals.** Test whether more relevant earlier predictions give better corrections. Keep the same 16K exclusion. For each target predictor normalize weights over old predictors by softmax of 16 times the cosine similarity of the final hidden states. Multiply by the inverse sum of squared normalized weights to recover an effective count. Use this weight in both observed and expected histograms and add .5 before taking the log ratio. Test .25 times the sum of global and conditional biases on d768. Compare with .125 times the sum and with .25 or .5 of the conditional bias alone. Use the global settings already reported and the native distribution as controls. Advance a setting only if ΔG vs native exceeds .001 with positive lower bound, both domains improve, no 4K/16K change, ≤.0005 cost at 32K, and at least .0005 lower full loss than .5 global. Recheck at d1024 before d2048. This is additional inference compute, outside the matched training frontier.

### 2026-12-23 13:55 UTC - Replication at d1024 and transfer to a smaller correction

The second data order (seed 169) reached G=.031397 on 4× standard and .033901 on 16× growing with the earlier inference ramp at 1024 updates. ΔG=+.002504 [.001489, .003531], full −.002624 [−.003654, −.001597]. At 4K/8K/16K/32K, changes were −.000120/−.000587/−.000576/−.000857. The original inference ramp yielded .033913, or +.002515. On the action panel earlier inference gave ΔG=+.005317 [.003334, .007294], Δfull=−.004834, Δ4K=+.000483. Exchanging the distant history indicates +.00154 in correct-history benefit and −.00051 interference on books/code. Report the two orders together with document-paired intervals and also keep each effect visible. No claim about training variance from two shuffles.

**D2048 4× growing.** At 512, G=.033542, Δ−.000157 [−.001344, .001022]. Transferring the d1024 increment missed by .00020 on level and .00005 on effect, vs .00213/.00038 for holding and .00111/.00077 for inverse root. The conditional effect rule missed by .00016. Earlier inference had ΔG −.000026 and Δ32K +.001128. No evidence of a benefit at this horizon.

**Residual audit.** [Independent GPU checks](https://github.com/marin-community/marin-logbooks/commit/4dd47a85a997e9d149c9918e50fd75922e699210) on a full-length book and code example at each of d768, d1024 and d2048 passed. All six biases were invariant to suffix and gold label changes. At each guard boundary the first excluded token had no effect and the last eligible successor changed the counts as expected. Maximum error in log biases was 2.02×10⁻⁶. Maximum sampled correction error was 8.00×10⁻⁶ bits. The causality check covers these examples.

### 2026-12-23 13:57 UTC - What reproduced across training shuffles

[Paired effect scorer](https://github.com/marin-community/marin-logbooks/commit/a027a65e05e76db6946e4ee0a1b5fd5e980dcd55). For d1024 at 1024 updates, run `paired_effect --sources book code --caps 4k 8k 16k 32k` with the 65K panel and two pairs of `p65` runs (4,16gr) and (4s,16gsr). Repeat for `pa65` with the action panel, `--sources agent` and no 8K cap. Average the paired changes per draw. Positive loss deltas are costs.

| Domain | Standard G | Joint G | ΔG | Δ4K | Δfull |
| --- | ---: | ---: | ---: | ---: | ---: |
| Books | .020910 | .021993 | +.001084 [−.000174, .002450] | −.000781 | −.001865 |
| Marin packages | .042201 | .045766 | +.003565 [.002144, .005032] | +.000445 | −.003121 |
| Mean | .031555 | .033880 | +.002325 [.001345, .003278] | −.000168 | −.002493 |
| Long actions | .135496 | .141681 | +.006185 [.004430, .007926] | +.000823 | −.005362 |

The 7.4% book/code gain increase also holds from 16K (+.002107) and 32K (+.001797). The difference between shuffle effects is .000359 [−.000568, .001211]. Larger actions gain is partly due to worse local loss and violates the .0005 point screen. From 16K, actions improve +.004411 with 16K loss −.000952. On AgenticBPB dev the new seed improved gain .000558 [.000402, .000665] but only .000130 came from better full loss. These results do not justify a blanket recommendation on tools.

**Document transfer.** Freeze the per-domain estimates in the table as forecasts for both shuffles averaged on the 26 additional books and 32 additional actions (holdout65). Their histories differ from development. Some books were used for a separate 16K check and a d1536 inference test used these domains. Compare forecasts to zero. Reserve the 46 unrelated code packages for the later frozen comparison across widths.

**Action correction at d2048.** Strength .25 reduced 65K full loss by .000969 [.000591, .001343] on standard and .000930 [.000577, .001290] on the joint arm. Permuted donors reduced it by .000197 and .000218, respectively. A small component of the effect may be shared style. Both native totals and suffix causality checks have passed on the main panel.

### 2026-12-23 14:02 UTC - Complete d768 at its prescribed 65K budget

Use `schedule_end --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz --verify d768`. At update 534, G in 4× / 4× growing / 16× / 16× growing order is .028239 / .031109 / .028842 / .031703. The level MAEs are .000290 anchored, .000214 hold, .000620 inverse root and .000206 log. Contrast MAEs are .000452/.000415/.000330/.000247 respectively. All four beat predicting zero on the point estimate. Close to the endpoint holding is competitive. The forecast for d1024 obtained by transferring the last 28% of the d768 phase yields .032118/.033169/.032592/.033764 G in the same order.

The matched growing-attention effect at the two exposure levels averaged +.002866 [.001479, .004259] while changing exposure averaged +.000598 [−.000079, .001284]. Interaction −.000008 [−.000550, .000572]. At matching inference the 16K cap cost of growing is +.001303. **With earlier inference**, the joint treatment increases G by .003460 [.001873, .005192] (+12.3%) and reduces full loss by .003464. Changes in 4K/8K/16K/32K loss are −.000004/−.000547/−.000300/−.000397. Growing alone ends only .000586 behind the joint effect and costs .000525 at 16K.

### 2026-12-23 14:03 UTC - Transfer the d1024 predictions to more documents

D1024 on holdout65 using the same pairs, two seeds and earlier inference. The effect forecasts were +.001084 for books and +.006185 for actions. Observed ΔG +.000826 [−.000480, .002217] and +.005163 [.002632, .007550], giving errors .000258 and .001022 vs .000826 and .005163 from predicting zero. Full loss fell .001601 and .005494. Point changes in 4K loss were −.000775 and −.000330. Action results differ across shuffles. The second shuffle's gain improvement is .003866 smaller [−.006443, −.001321] almost entirely because its 4K change differs by −.004088. The full-loss effects differ by just −.000222. Test the two components when predicting gains.

**Stock schedule control.** Resume d1536 4× and 16× standard from the successful launches on the published 16K model, with identical synchronous worker settings. Preserve the original save grids, add 256/512 and end at 1024 (`--mesh 4 1 --continue-after 128`). Parent step 117514. New checkpoints after 117642, 117898 and 118410 updates in the full model history. This tests real extrapolation on the published handoff and lower learning rate. Keep d2048 separate because its shorter parent changes the starting point. No new d1536 growing-attention trials.

| d1536 G | Hold | Inverse root | Log | d1024 increment | Blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4× at 256 | .02970 | .03022 | .03152 | .03018 | .03020 |
| 16× at 256 | .03014 | .03069 | .03196 | .03115 | .03092 |
| 4× at 512 | .02970 | .03059 | .03290 | .03130 | .03094 |
| 16× at 512 | .03014 | .03106 | .03332 | .03176 | .03141 |
| 4× at 1024 | .02970 | .03085 | .03429 | .03182 | .03134 |
| 16× at 1024 | .03014 | .03133 | .03469 | .03284 | .03208 |

Doses for `horizon` are 8/32/64/128 for both. Maintain inverse root as the original primary. For the 16× minus 4× change compare zero, hold +.00044, the paired inverse root +.00048/.00047/.00047, and transfer +.00097/.00047/.00102 through these three budgets.

**Conditional response.** At d768 [the primary method](https://github.com/marin-community/marin-logbooks/commit/7464b206a3f12056673207f5b476517051132777) increased gain by .005779 [.004245, .007421], with 32K loss −.003274. Full loss fell .001614 beyond the global .5 correction. Conditional alone at .5 increased gain by .005894 [.004092, .007788]. Both clear the gate including both domains. Carry both to d1024, keeping the original .25 times the sum as primary. If they transfer, evaluate the original strengths and their halves separately at d2048 as in the global-only experiment.

### 2026-12-23 14:05 UTC - Last 128-update forecast at d2048

At 16× standard the inverse root projects .021418 books and .045073 code. Freeze the mean .033245 before scoring. Conditional exposure transfer predicts .032443, compared with .031946 for copying the same-budget 4× level. The 4× and 16× runs have the same 16K parent, training stream seed, optimizer and 65K inference settings. The 4× growing and 16× growing runs share the same alternative attention schedule. Use `paired_transfer --verify-corners 128` to check both first conditional predictions. Estimate the exposure effect at fixed attention, attention effect at fixed exposure, and their interaction separately from the practical early inference variant.

### 2026-12-23 14:10 UTC - Do corrections help because they are confined to long contexts?

The d1024 primary conditional correction gives ΔG=+.002403 [.001394, .003452], Δ32K=−.000622 and exact 4K/16K parity under the 16K guard. Of the improvement, .004343 BPB is on books and .000464 on code (equal-weight average). The full advantage over global .5 is **.000499026** [.000192, .000794], just under .0005. Conditional alone at .5 raises code loss and costs .000531 at 32K. Neither clears all fixed thresholds. Do not recommend either configuration on this test.

A remaining question is whether a bias can lower loss across the whole range or if restricting updates to long histories artificially raises measured G. Charge the effect on short predictions by changing `--history-guard` from 16384 to 0 (all prompt successors) and 4096. Keep the bank frozen before all scored targets. Also halve or double the cosine multiplier (8 and 32) at the original guard. Concentrating weights reduces effective counts. Compare with the same native logits, temperature 16 and both global controls on d768 4× growing early at 128 and d1024 16× growing early at 1024. Report the primary sum, as well as its half-strength, and the equal-norm conditional-only alternatives. Select an exploratory candidate by the largest mean absolute full-loss reduction across the two widths with nonnegative gain change, domain improvements, cap costs ≤.0005 and at least .0005 reduction vs global .5 at both widths. Preserve the d2048 result as a larger-model diagnostic of the changed settings with temperature 16 and both global controls. Require improvement in actual long loss. Additional prefix projection compute must be reported.

### 2026-12-23 14:14 UTC - Complete d2048 forecasts under standard attention

Observed 16× G=.032170 at 128, books .020506 and code .043834. The .033245 forecast missed high by .001075. Exposure transfer at the same budget missed by .000273 vs .000224 for copying 4×. Measured ΔG +.000224 [−.000690, .001167], ΔG16 +.000488 [−.000223, .001168]. Full loss was .000129 higher. Neither result resolves the sign of the effect.

| d2048 16× standard | Hold | Inverse root | Log | d1024 increment | Blend | Same-budget exposure transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | .03217 | .03313 | .03392 | .03318 | .03315 | .03389094 |
| 512 | .03217 | .03341 | .03490 | .03379 | .03360 | .03421734 |

Paired exposure forecasts at 256 and 512 are respectively +.00011/+.00005 (inverse root), +.00075/+.00025 (increment) and +.00043/+.00015 (blend). The 4× outcomes were already visible. The 16× outcomes were withheld. Score the paired full and short losses to separate changes in the use of long context from short-window damage.

### 2026-12-23 14:18 UTC - Charge the short-window effect

[Correction code](https://github.com/marin-community/marin-logbooks/commit/22127d7bac36abd73b3b0878035a0dad76998f91). Run `conditional_bias` and `conditional_report` with the same change to `--history-guard` or `--similarity-scale`. At both widths the largest eligible reduction is with the original .25 global plus .25 conditional at cosine multiplier 16, using all prompt successors (`--history-guard 0`). Comparison is per domain for the direction of full loss and on mean BPB for cap costs and advantage over global .5. All rows use the same teacher-forced continuation. Native attention can still use earlier continuation tokens. Correction counts stay fixed once the prompt ends.

| Width | Exclusion | Cosine multiplier | Δ4K | Δ16K | Δ32K | Δfull | ΔG | Full vs global .5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 0 | 16 | −.002403 | −.004780 | −.006763 | −.008494 | +.006091 | −.002428 |
| 768 | 4096 | 16 | 0 | −.002754 | −.005161 | −.006983 | +.006983 | −.002090 |
| 768 | 16384 | 8 | 0 | 0 | −.002576 | −.005080 | +.005080 | −.000915 |
| 768 | 16384 | 32 | 0 | 0 | −.003336 | −.005587 | +.005587 | −.001423 |
| 1024 | 0 | 16 | +.000312 | −.000856 | −.002315 | −.003827 | +.004140 | −.000879 |
| 1024 | 4096 | 16 | 0 | +.000147 | −.001487 | −.002889 | +.002889 | −.000688 |
| 1024 | 16384 | 8 | 0 | 0 | −.000149 | −.002095 | +.002095 | −.000191 |
| 1024 | 16384 | 32 | 0 | 0 | −.000938 | −.002501 | +.002501 | −.000597 |

Conditional alone at .5 lowers d768 full loss by .009199 but raises d1024 short loss .002210. At half strength the blend helps on every cap with Δfull −.005373/−.002816 and ΔG +.003081/+.002008. The sum beats matched-strength global controls even at this lower strength by .001347 and .000593 on full BPB.

**d2048 transfer.** At 512 on standard and joint with earlier inference, test the same setting and the 16K exclusion control. Keep coefficient .25 as the fixed transfer and test .125 as the width adjustment, anticipating ΔG about .001 and Δfull about −.0014 if the last two effects halve. Require ≥.001 improvement in G with positive lower bound, ≥.001 full improvement with both domains improving and no cap costing more than .0005. Compare to equal-strength global with a target of .00025 advantage at half strength. Also test the two exposure and attention factors separately on long actions. Additional compute for this correction includes vocabulary projections at every prompt position, plus the query-by-history similarities and weighted sums. Keep this separate from training gains.

### 2026-12-23 14:24 UTC - Test a shorter first phase

At d2048, 16× standard reached .033461 at 256 updates. Inverse root missed by .00034, increment .00029, holding .00129. The paired advantage over 4× was .000592 [−.000139, .001357], with 4K +.000117 and full −.000475. From 16K it was .000816 [.000176, .001463]. Over the four conditional predictions through 256, transferring the exposure effect at the same attention schedule has MAE .000339 vs .000314 for no exposure effect. The paired difference remains unresolved.

D2048 spends less time at 16K and carries a higher learning rate into 65K. To separate these differences from model size as far as possible, start a 65K phase on d768 and d1024 after only 256 updates on the experimental 4× standard 16K stream. Restore optimizer, schedule and step at 11676 or 30808. The d1024 fraction of the 16K phase (2.86%) is close to d2048 (3.16%). At d768 it is 7.64%. These experiments also change the 16K training corpus relative to the published parent. The 65K stream uses the same new shuffle seed 65536 as d2048. Use within-parent contrasts.

Run `train --phase 65k --updates 512 --from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128` with saves 8, 32, 64, 128 and 256. Compare 4× standard and 16× growing. D768 stems end in 3971053a and 069beaa2, d1024 in 202ed4a0 and 319fb8f5. The primary hypothesis is that early handoff shrinks the advantage of 16× growing toward d2048, whose original ramp advantage is .000357 at 512. Before scoring 128 and later points, fit the original budget forecasts. Compare carrying the difference at the same width's stock handoff with predicting zero and transferring the d2048 difference. Measure 4K, 16K and 65K loss. Equal update comparisons across handoffs are conditional on different previous budgets. Follow with an equal total extension token control.

The independent `conditional_audit` uses perturbations after each of four prefix cuts and label-only changes, and measures the effect of changing successors on opposite sides of a frozen bank boundary. Compare numerical errors to a separate tiled reference with direct normalizers. Include warm timing at both widths.

### 2026-12-23 14:29 UTC - Check numerical precision before using corrections

The independent GPU check passed all criteria at d2048 on the selected all-prompt setting. On d768 all changed-suffix and guard boundary checks passed, but a sampled code prediction and the label-only recomputation failed the fixed 1e−4 bit numerical tolerance. Largest sampled errors at coefficient .5 were .000140 on original labels and .000267 on perturbed labels, both for the conditional term alone. Global terms agreed to within 4e−7. Change the expected conditional count product from HIGH to HIGHEST precision, retest at the same tolerance, and repeat the selected settings before relying on corrected scores.

At d2048 the preliminary .25+.25 setting raises short loss by .00181 and .00182 (standard and joint) and fails. The width-adjusted .125+.125 setting gave ΔG +.001355 [.000957, .001761] and +.001163 [.000771, .001559], full loss changes −.001270 and −.001076 and short costs .000085 and .000087. Against global .25 the joint setting's .000247 improvement falls just short of the .000250 target. No changes to the selection rule. For the d2048 audit's four-document batch at 65K and four H100s, preliminary warm times were 1.11s native and 1.28s for all six interventions combined. These exclude compilation, loading and tokenization.

A separate one-step gradient control will test whether direction alone is sufficient or the count normalization matters. It uses frozen hidden states with no cross-document adaptation.

### 2026-12-23 15:11 UTC - Test the direction of the correction and how to spend extension tokens

The all-prompt conditional audit passed on the separate book and code at d2048. The book took 1.11s for a native batch and 1.35s with six corrections at full precision on four H100s. Repeat the all-prompt comparison at all three widths. A 16× growing continuation at d2048 is under way for the forecasts frozen at 13:20 through 2048. The two d1024 early-handoff training arms are running. The earlier approval service delays occurred before dispatch and consumed no accelerator time.

**One prompt-only gradient step.** For each document, use the signed head gradient on all prompt predictors except the most recent 16,384. Compare a constant intercept shift computed using the same residuals. Reuse the native frozen features for the query and prompt, and apply the gradient only to the output logits. This differs from the previous conditional estimate which smooths token ratios and positively weights similar states. Run `head_step --history-guard 16384` on d768 4× growing, early inference, update 128, sources book and code and conditions 4k, 16k, 32k, full. Select with `head_report --select`. Fix the best rate with improved full BPB and gain and no short/16K cost for d1024 16× growing at 1024 and d2048 16× growing at 512, both at earlier inference. Require continued improvement with the selected rate, at least .001 pooled ΔG over native at d2048 and no 32K regression over .0005. Excluding the most recent predictors makes a nonzero short penalty an error. The intercept arm tests whether the hidden-state direction contributes.

**Training order.** Compare going directly to 65K with spending the first 256 updates at 16K, using the same total number of tokens. Use d768 first, the same 4× standard and 16× growing recipes as in the early-handoff test, and the same 65K shuffle from its beginning. Compare direct 384/512/768 against handoff 128/256/512. Evaluate the extra compute with measured throughput. A choice with better gain but worse full loss, or any shorter-window cost above .0005, does not pass. The default endpoint comparison still uses the published 16K parent.

### 2026-12-23 15:15 UTC - Complete the second shuffle at d1024 and compare forecast rules

On shuffle 169 the d1024 65K phase finished at step 40,941. The joint recipe is 16× growing, evaluated at 5632/.113. Against 4× standard, G increases .032230 → .033803, Δ+.001574 [.000528, .002649] or 4.9%. Full BPB falls .627591 → .626011, Δ−.001580 [−.002688, −.000497]. Changes in 4K/8K/16K/32K BPB are −.000006/−.000281/−.000219/−.000521. ΔG from 16K is +.001361 [.000329, .002386]. The unchanged 16384/.20 growing schedule gains .001510 but costs .000719 at 16K. Compare with `paired_effect --sources book code --caps 4k 8k 16k 32k` on p65 at update 1429, using (4s,16gsr) and (4s,16gs) separately. This is one data shuffle of the completed phase.

**Inference retest.** At d768 and d1024 the full-precision .25 global + .25 conditional correction on the entire prompt gives Δfull −.008494 and −.003827 BPB, respectively. At d1024 .125 + .125 improves every window, including short. Use the same coefficient pair per window. Keep these adjustments independent of the native training results.

**Recipe dependence of budget transfer.** The question is whether knowing precisely which treatment to use on the donor is helpful. Compare the matched arm's increment with the average across the four donor arms and the average excluding that arm. The pooled estimate keeps the between-arm contrast fixed. Use the same book/code resamples as before. This is a retrospective check on the 128 → 256 and 128 → 512 backtests. Score levels and effects separately. For 512 → 1024 transfer to d2048, also freeze the average increment of all four d1024 arms as an alternative to the already registered rules.

### 2026-12-23 15:18 UTC - Measure forecast errors with and without a matched recipe

Run [recipe_transfer](https://github.com/marin-community/marin-logbooks/commit/d92efaba334682e4afd77bb79d04eb893d4beee8) on the original 65K panel with the 128, 256 and 512 saves of 4× and 16× at both attention settings. Across 16 target levels (two horizons × four recipes × two sizes) MAE was .001550 for carrying forward, .000582 for the matched donor increment, .000605 for the mean increment across all four recipes and .000642 for the mean of the other three. The paired MAE advantage of the matched recipe over holding was .000968 [.000476, .001109], over the mean +.000023 [−.000211, .000098]. For 12 treatment contrasts, .000435 vs .000519 holding, difference unresolved.

At 128 → 512 alone the matched level MAE was .000547 vs .001902 holding. This is a useful signal about **how much training helps**. Even donors trained with different recipes gave most of the improvement. Predicting the exact gain difference between interventions is harder. The shared evidence comes from two pairs, d768 → d1024 and d1024 → d2048, on one panel. These intervals cover document sampling only.

From 512 → 1024, individual d1024 increments were .000523 / .000961 / .001075 / .001461 in order 4×, 4× growing, 16×, 16× growing. The mean of .001005 yields d2048 4× and 16× growing G predictions of .034703 and .035060. Matched instead gives .034221 and .035516. The 13:20 forecasts retain priority.

**Boundary checks.** D1024 shuffle 169 at step 40,941 gained .00136 from 16K. Relative to exchanged histories, benefit rose .00082 [.00009, .00160] and the unrelated-history penalty fell .00053. On long actions ΔG=+.005457 [.003689, .007264], full −.004053, 4K +.001403 [.000023, .002707]. This exceeds the short-loss tolerance. At d2048 the precise all-prompt .125 + .125 correction gives ΔG +.001355 and +.001163 on standard and joint, with short +.000085 and +.000087. It improves full over global .25 by .000310 and .000247, still short of the .00025 criterion for the joint arm.

**One head step.** At d768 only 204.8 cleared the development screen. The head gained .000269 [.000040, .000499] and the intercept lost .000244. The next larger step cost .005503 full BPB on the head. Freeze 204.8 for both larger widths.

**Direct 65K experiment.** Run `train --phase 65k --direct-from-4k --updates 768` with saves at 8, 32, 64, 128, 256, 384 and 512. On d768 use 4× standard and 16× growing. The 4K state is step 11,420. Compare to spending 256 steps on the same standard 4× 16K pilot as at 14:24. No schedule or learning rate override. These training variants spend 3.22B tokens each, with different attention costs.

### 2026-12-23 15:26 UTC - Separate three kinds of transfer at the d1024 endpoint

At update 1429 on shuffle 169, compare 4× with 16× growing at earlier inference. Run `mrcr analyze` with the five-condition 65K supplement and the two o65 scores. Use `mrcr._draws` once for both, pooling tokens inside each draw. On the 48 original OpenAI examples, score the reference response body given the worked examples and nonce.

| MRCR condition | Standard PPL | Joint PPL | Paired difference [95%] |
| --- | ---: | ---: | ---: |
| Recent 4K | 6.08181 | 6.11901 | +.03720 [.02056, .05466] |
| Full 65K | 1.12387 | 1.11272 | −.01115 [−.01451, −.00808] |
| Remove matching turn | 5.94594 | 5.96762 | +.02168 [.00446, .03862] |
| Matching turn only | 1.08380 | 1.08610 | +.00230 [.00089, .00378] |
| Query | 6.25396 | 6.28026 | +.02630 [.00619, .04495] |

Recovery increases .95047 → .95710, paired +.00663 [.00438, .00906]. This measures teacher-forced copy likelihood. On the 495 public AgenticBPB dev trajectories the 4K gain rises .075279 → .075438 (+.000160 [.000053, .000307]) while full loss falls .000114. For 16K → 65K the improvement is +.000112 [.000033, .000169]. Use `agent_report` with the agdev pair and the repository bootstrap. This transfer is much smaller than on the separate panel of long actions.

**One step on the head did not transfer.** The selected 204.8 rate changed G by +.000164 [−.000075, .000388] on d1024 and −.000058 [−.000239, .000116] on d2048. Stop. In particular, the conditional result cannot be reproduced by the tested step on unnormalized residual counts.

**Multiple histories.** A model might benefit by backing off to shorter history when extra context has been misleading on earlier tokens. Test a normalized probability mixture on 4K/8K/16K/32K/full views at all available caps. The initial mass for a view k steps shorter is proportional to r^k with r in {1/16, 1/8, 1/4, 1/2, 1}. At the start of each continuation reset to the prior. Test fixed probabilities, Bayesian updates and one-quarter learning rate with 15/16 retention. Evidence for target t stops at t−1. For each cap restrict to shorter or equal views. This uses up to five predictions per token. On d768 16× growing with earlier inference at 534 choose the lowest full BPB on books/code with improvement in both domains and 8K/16K/32K mean costs below .0005. If none qualify, stop. Otherwise test on d1024 shuffle 169 at 1429 and d2048 at 512. Require full improvement of at least .001 with no shorter cost above .0005 on d2048.

### 2026-12-23 15:29 UTC - Freeze the first short-handoff test and two transfer settings

On the d1024 standard 16K handoff after 256 updates, use the 8/32/64 65K saves for the next forecast. At 128 predict G=.02908 and .03000 for 4× and 16× growing, respectively, using inverse root. Hold .02811 and .02943, log .03042 and .03072. These are original training scales. The difference prediction is +.00093 before rounding.

**Five histories.** [Ensemble scorer](https://github.com/marin-community/marin-logbooks/commit/62066110e9799efea8f7ea85890d6e9721550d76). D768 at 534 selected ratio 1/2 with evidence rate 1/4 and retention 15/16. The initial weights for 4K, 8K, 16K, 32K and full are proportional to 1, 2, 4, 8, 16. From the second target on, only already observed outcomes can move these weights. Pooled changes in loss across lengths were 0/−.001383/−.001579/−.002597/−.003589. Full improvement [.002717, .004514] includes .001396 vs the fixed prior. Books improved .002515 and code .004662. Transfer this rule unchanged. The cost includes five passes with 4K unchanged by construction.

**Length transfer.** Score 24 real 262K MRCR prompts and 24 distinct long books. On standard 65K training test both no extrapolation adjustment and the previous successful QK schedule beyond 65,536, slope .20 power 1. On the 16× growing model test its actual training scale extending through 262K from 16,384. Use the same 65K checkpoints at 512 on d2048. For the d1024 pilot, use the 1,429 endpoint on shuffle 169. Keep the long books separate from the 65K forecast panel. Measure the 64K → 262K increment as well as 4K → 262K, so an adjustment that merely repairs an extrapolation failure does not count as learning to use the extra evidence.

**Prefix selection.** Earlier loss weighting based on repeated five-token sequences selected on the answer and hurt natural full loss. Select a predictor using only the preceding four tokens, ending at the predictor. The most recent identical prefix must be more than 16,384 tokens back in the same contiguous document. Both matching and conflicting outcomes count. The normalization over the entire row can depend on later selections. Use the published 16K parent at d768, 4× growing at 65K, 128 updates, saves at 8, 32 and 64. Compare with the exact control on ordinary book, code and MRCR examples. Audit the first 128 training rows with `--prefix-factor 4 --audit-tail-rows 128`. Start at 4× if the selected mass remains below 20% with both kinds of successor represented. Test the earlier inference schedule and require .0005 of full improvement without a shorter-window cost over .0005 to advance.

### 2026-12-23 15:35 UTC - Transfer on longer targets and prepare the lower-cost version

With the frozen 1/2 ratio, 1/4 evidence rate and 15/16 retention, average full loss falls at both larger widths. Use `history_ensemble --scores SCORE --corpus PANEL` on the 65K panel. The complete d1024 runs here are shuffle 169. The d2048 runs are at 512. Joint uses earlier inference. The final column compares with the same initial weights held fixed. Negative numbers are improvements.

| Model | Δ8K | Δ16K | Δ32K | Δfull [95%] | Δfull vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| d1024 standard | −.001203 | −.001530 | −.002319 | −.002946 [−.003986, −.001984] | −.001620 |
| d1024 joint | −.001241 | −.001760 | −.002502 | −.002993 [−.004009, −.002078] | −.001616 |
| d2048 standard | −.000360 | −.000550 | −.000983 | −.001793 [−.002500, −.001084] | −.001657 |
| d2048 joint | −.000421 | −.000901 | −.001852 | −.002213 [−.002935, −.001540] | −.001604 |

The d2048 joint change is −.002131 on books and −.002295 on code. The G change is +.002213 by construction because 4K uses one view. From 16K it is +.001312. This is a full-loss improvement on native scores, earned with additional inference. For the joint recipe including this inference change, G is about .03650, well below the single-pass Qwen2B .04912. Evaluate the same policy on both Qwens. Do not compare raw token perplexities across tokenizers.

**Pruning.** Freeze the exact settings. Use only one shorter window alongside full, selecting among 4K/8K/16K/32K on d768 at 534. The 4K control remains unchanged even if excluded from the ensemble. Check the most successful pair on the other two widths. Target 80% of the five-view gain at each width. Then test on the held-out book and package panels and assess runtime. Raw losses are already recorded on development. The procedure can consume earlier target tokens at prediction time, so it must also be checked on the initial portion of a continuation.

**New training attempt.** [Prefix-only match](https://github.com/marin-community/marin-logbooks/commit/d39409cdc94b0c593a49eb348e0481aa37285839). On the first 128 examples of the actual 65K stream, 69 changed. Of 8,388,480 scored tokens, 63,006 met the criterion (38,564 matching and 24,442 conflicting). Selected loss mass rose from .75% to 2.79%, with absolute row-sum drift under .008 in aggregate. Launch d768 with 4× prefix weighting. The scoring parser previously assumed a 16K handoff for direct 65K training. Fix it to subtract the published 4K step. No direct trajectory results were produced by the failed parser.

### 2026-12-23 15:37 UTC - Test length extrapolation and freeze the two-view method

From 8/32/64 on the d768 direct 4K → 65K runs, 128-update forecasts are .02631 standard and .02996 growing by inverse root. Hold .02473 and .02884, log .02867 and .03132. The declared difference under inverse root is .00365.

**Two views.** The [scorer](https://github.com/marin-community/marin-logbooks/commit/4b43ecef6b95e91a1abf5e49b01462bd8f7de45c) with `--caps SHORT full`, original 1/2, 1/4, 15/16 settings, gives ΔG +.004182/.003770/.003052/.001749 for SHORT 4K/8K/16K/32K on d768. Freeze **4K plus full**, prior 1:2. If D is the log-odds in bits of full vs short, D starts at 1. After receiving token t, set D to 1 + (15/16)(D−1) + (1/4)(bits_short(t)−bits_full(t)). Mix normalized probabilities with these weights for the next token. Include comparisons against static 1:2 and the five-pass policy. Test all available longer caps with just that cap and 4K. Use the same parameters on Qwen.

**Length transfer beyond training.** On the 24 long books at 262K, d1024 shuffle 169 at 1429 gave .972009 full BPB standard, .981685 with the added slope and .962246 for 16× growing. The added slope costs .009676 [.002513, .016567], even though full real MRCR PPL improves from 1.30075 to 1.13118 and recovery rises from .85302 to .93478. The 16× growing model improves both (.009764 full BPB improvement [.005558, .014601], 1.13341 full MRCR PPL, .93059 recovery). However the book gains from 64K to 262K are −.00030/−.00998/+.00638 and all intervals include zero. Qwen2B gains .01865 [.00672, .03505].

For d2048 update 512, predict the joint minus standard **change** in gain from 64K as +.00668 and the change in full BPB −.00976 from d1024. The improvement in MRCR recovery would be +.0776 on the same rule. A large difference in prior exposure, learning rate or baseline extrapolation can break this transfer. Compare to predicting no change, and keep standard with added slope as a separate treatment. The MRCR control uses intact prompts, so report whether any examples exceed either model's supported cap.

### 2026-12-23 15:45 UTC - Verify the eightfold d1536 budget prediction

D1536 4× standard reached **.03156 G** on the original 65K book/code panel at update 1024. Of the registered predictions, increment .03182 missed by .00026, blend .03134 by .00022, inverse root .03085 by .00070, log .03429 by .00273 and holding .02970 by .00186. Absolute error changes vs holding had paired 95% intervals [−.00231, −.00002] for the increment and [−.00197, −.00068] for the blend. Run `horizon` with the 8/32/64/128 saves and verification at 1024, d1024 donor at 128 and 1024. Include the `--resume` pairs ending 21875b89 → 4cd795a8 and 024c8e0d → 54fd1d59 in child → parent order. These are fixed-run intervals on shared documents. This is a prospective eightfold horizon on an intermediate width with the published parent.

**Direct training and short handoff.** At 128 after a 4K start on d768, G=.02490/.03023 standard/growing, Δ+.00533 [.00343, .00742], with Δ4K +.001184 and Δfull −.004145. After a 256-update 16K start on d1024, G=.02849/.03078, Δ+.00229 [.00069, .00391], with Δ4K +.001319 and Δfull −.000973. Both miss the short tolerance. Hold and inverse root err by .00017/.00141 and .00139/.00027 on the d768 levels. On d1024 the respective errors are .00038/.00059 and .00135/.00078. Predict the longer horizon with both curves through 128. Add the d1024 direct controls to compare the same absolute number of updates without changing model size.

| Path | Updates | Inverse root standard / growing | Log standard / growing |
| --- | ---: | ---: | ---: |
| d768 direct | 256 | .02672 / .03080 | .02919 / .03252 |
| d768 direct | 384 | .02720 / .03112 | .03081 / .03361 |
| d768 direct | 512 | .02749 / .03130 | .03197 / .03438 |
| d768 direct | 768 | .02783 / .03153 | .03359 / .03547 |
| d1024 after 256 | 256 | .02943 / .03079 | .03091 / .03187 |
| d1024 after 256 | 512 | .02989 / .03108 | .03256 / .03298 |

**D2048 books beyond training.** At 262K, standard .761516 BPB, extra slope .747607, 16× growing .741109. Against standard, actual Δfull −.020407 [−.033429, −.010345] and ΔG from 64K +.019733 [.010122, .033147] have the predicted signs. The lower-width predictions substantially underestimate magnitude. The useful comparison is against the extra slope, Δfull −.006498 [−.009473, −.003468] and ΔG from 64K +.005824 [.002487, .009543]. The treatment on its own gains .005518 [−.003643, .017024] beyond 64K. Its 4K cost .000509 barely exceeds .0005. This helps extrapolation but leaves an unresolved incremental benefit from the most distant tokens. Qwen2B has .170212 higher full loss and .013132 [.005934, .020533] more gain from 64K.

**Two views.** At d1024 (shuffle 169, 1429) the frozen two-view ΔG was +.003180 standard and +.003117 joint. At d2048 (512) +.001457 [.000760, .002146] and +.002007 [.001322, .002765]. These preserve 81% and 91% of the d2048 five-view improvement. Qwen2B benefits by .000802 and Qwen35B by .000779, with five-view changes .000763/.000818. The 395 native book/code totals exactly matched prior scores for each Qwen. Profile when the gains accrue, the cost of forgetting earlier evidence, and shorter caps. Combine this fixed method with .25 + .25 at d768 and d1024 and .125 + .125 at d2048. Charge the corrected short score. Report each component and both, including whether the joint change lowers full loss a further .0005 or more over two views alone.

### 2026-12-23 15:50 UTC - Lock the joint recipe for document transfer

[Two-view and correction report](https://github.com/marin-community/marin-logbooks/commit/547b117f9d2d7748a2cc8c9704d1bbc51bc719d4). Run `conditional_ensemble --history-guard 0 --similarity-scale 16` on the four conditional token-level runs with suffix tok. Use .25 per correction term on d768 and d1024, .125 on d2048. For each view, count actual and model-expected prompt successors globally and with cosine weights from the current predictor. Apply the smoothed log ratio correction to both views. Combine those probability distributions using the frozen recurrence. All losses below refer to the same panel of 48 books and 31 code packages with equal domain weights. The estimates compare the new procedure to the **same model** at native inference.

| Width and arm | G after | ΔG [95%] | Δ4K | Δ16K | Δ32K | Δfull | Additional full reduction vs two views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d768 joint 534 | .041677 | +.009978 [.008628, .011381] | −.002304 | −.006676 | −.009549 | −.012282 | .008099 |
| d1024 joint 1429 shuffle 169 | .041136 | +.007332 [.006126, .008576] | +.000214 | −.003449 | −.005282 | −.007118 | .004002 |
| d2048 standard 512 | .036498 | +.002800 [.002070, .003568] | +.000085 | −.000908 | −.001711 | −.002715 | .001258 |
| d2048 joint 512 | .037481 | +.003190 [.002434, .004036] | +.000087 | −.001116 | −.002325 | −.003103 | .001097 |

At d2048 relative to 4× native, the point estimate of G goes from .033698 to .037481, +11.2%. This closes 24.5% of the gap in gain to single-pass Qwen3.5-2B. On the same model the two-view improvement alone is .002007. Qwen2B with two views reaches .049923. The main incremental cost is an additional 4K forward pass, projecting the prompt states into the vocabulary at both lengths, and a query-by-history weighted reduction. Token counts alone omit this work. The .25 alternative incurs more than .0018 extra short loss at d2048. Keep the width adjustment fixed.

Run `history_profile` on each matching p65 file with per-token scores. On d2048 joint, two views give no improvement on the first 16 targets in aggregate, .000661 BPB at indices 16 through 63, and .001346 from 64 onward, all divided by total target bytes. Resetting evidence every 16 targets leaves .001849 of .002007. Fixed weights yield only .000382. The evaluation uses teacher forcing, and no generation result follows.

**Independent panels.** Freeze exactly the table above and evaluate each wrapper and every native baseline on 46 additional code packages. Transfer separately to 26 additional books and 32 actions. Standard is 4×, joint is 16× growing with earlier inference. Compare joint and standard with the same wrapper, then joint with both corrections against standard native. Do not use these results for selecting settings. Report each domain and a 50/50 book/code mean, including full and short costs, 16K gain and paired intervals. Predictions for ΔG against standard native on that mean are .01344, .00891 and .00378 from d768 to d2048. Test whether full improves and all short costs stay below .0005. Require evidence for actual gain at d2048 to recommend any replacement. The books/actions have served as secondary checks before. The code packages are newly opened at 65K.

**262K retrieval.** One Qwen input plus answer was 264,393 tokens. Restrict all comparisons to the 23 rows fitting 262,144 everywhere. Standard / added slope / growing d2048 give full PPL 1.21886 / 1.10560 / 1.05456 and normalized recovery .85754 / .93224 / .95908. Qwen2B recovery .89578 [.83163, .94672]. The native 24-row test remains the appropriate test of the d1024 → d2048 prediction. Replicate 65K likelihood on additional real examples, excluding all original evaluation targets.

### 2026-12-23 15:53 UTC - Freeze the loss-weight comparison and check the original 262K prompts

At d768 on the prefix-weighted trajectory 8/32/64, the formal prediction for update 128 is .02985 (hold .02998, log .03008). The unweighted 4× growing fit is .02973. The paired change forecast is +.00012 by inverse root, +.00015 by holding and +.00013 by log. These forecasts were made before measuring the weighted endpoint. The unweighted measurements are already known. Also score with the earlier inference ramp to test the practical criterion.

D768 direct 256 updates measured .02630 and .03151. Inverse root missed by .00042 and .00071, holding by .00140 and .00128. The paired treatment change +.005211 [.003339, .007147] is due to lower 65K loss (−.004006) and higher 4K loss (+.001205). The cost at 16K is .001923. Averaging the two arms and comparing to the full published 16K handoffs at the same number of 65K updates leaves .01041 higher full loss and .01039 higher short loss, essentially no change in G. This is a large difference in preceding token budgets. Do not infer quality parity from gain.

The original 24 MRCR examples give d2048 full PPL 1.21849, 1.10479, 1.05503 for standard, added slope and growing. Normalized recovery .85704, .93325, .95955. The d1024 forecast of +.0776 underestimates +.10251 by .02491. Removing the one row exceeding Qwen's cap changes the three Mochiko estimates by less than .0011.

### 2026-12-23 15:56 UTC - The first late d2048 forecast

**16× growing at step 223,860.** Original attention G = .035379. This is +.001324 [.000312, .002357] since update 512. Δ4K +.000412, Δ8K +.000478, Δ16K +.000140, Δ32K −.000522 and Δfull −.000912 [−.001891, .000045]. With earlier inference G = .035443 and Δfull −.000740. These are changes within one trajectory. They cannot identify the equal-budget treatment effect against an unmeasured standard model.

| Forecast | G at 1024 | Absolute error |
| --- | ---: | ---: |
| Transfer per doubling (primary) | .035162 | .000217 |
| Hold | .034055 | .001324 |
| Inverse root | .033551 | .001828 |
| Log | .035294 | .000085 |
| Mean of inverse root and log | .034423 | .000956 |
| Shared slope | .034962 | .000417 |
| Same-recipe increment | .035516 | .000137 |
| Mean of increment and inverse root | .034534 | .000845 |
| Four-recipe mean increment | .035060 | .000319 |

For the single arm use `paired_transfer._late` with 8, 32, 64, 128, 256, 512 at d2048 and the d1024 128, 512, 1024 saves. The held-out 1024 save comes from 6cf90148 resumed from 629d81bb. The paired error change of the primary prediction vs holding is −.001107 [−.001351, .000499]. The point estimate is useful, though the error comparison does not resolve the winner. For MRCR, apply `mrcr_budget.fit` to the same d2048 series with verification at 1024. Full answer PPL is 1.04436 [1.03780, 1.05291], gain .42351 BPB. Holding predicts 1.04683, inverse root 1.04509 and log 1.04040. These metrics favor different rules on this one point.

**Next verification.** Keep the 13:20 prediction .036270 for 2048. An additional forecast re-anchored at 1024 adds the frozen .0011075 per doubling, predicting .036486. Also compare to holding .035379, and to repeating the last change, .036703. For PPL add the 1024 hold to the earlier fixed predictions. On the two document panels, compute `policy_comparison --coefficient C --panel HOLD STANDARD JOINT --panel PACKAGES STANDARD JOINT`. All three interventions and their combinations use identical resamples within each source. Each treatment is also compared with the same inference changes applied to the standard training arm.

### 2026-12-23 15:59 UTC - Replication design for answer perplexity

Run `HF_HUB_OFFLINE=1 uv run --no-sync python -m logbooks.169-mochiko-context.mrcr_replication --exclude /tmp/m169-eval{16,65,262}-v1.jsonl.gz --per-stratum 21 --out /tmp/m169-repl65-v1.jsonl.gz` against the pinned OpenAI examples. Exclude UIDs, full prompts and answer bodies from all three earlier panels. Require both tokenizers to fit all five scoring conditions including the supplied nonce and worked examples. Request 63 per needle count with balanced distance where available. Report the actual support after screening.

Score the same five teacher-forced controls used on the original 48. Compare the 512-update standard and joint d2048 to Qwen3.5-2B-Base and then 1024 and 2048 updates of the joint run. Primary comparisons are paired changes in answer-body BPB at full length and in fractional oracle recovery. Report answer PPL within tokenizer. Check whether the earlier d2048 advantage in fractional recovery over Qwen survives on unseen rows. For a stable prospective benchmark use each model's original 48-example full answer PPL as the point estimate. Measure sensitivity to needle count and distance.

### 2026-12-23 16:03 UTC - Test the frozen inference policy on 72 other documents

[Paired estimator](https://github.com/marin-community/marin-logbooks/commit/77e67d29ca30e9c003db7801abe8d80f4a6527b6). Run `policy_comparison --coefficient C --panel HOLDOUT65 STANDARD_H JOINT_H --panel PACKAGE65 STANDARD_P JOINT_P`. H and P are the matching condh65 and condp65 token scores. Exact settings and development forecasts were locked [before the test](https://github.com/marin-community/marin-logbooks/commit/2bc2e335f7ef892af1d097d581f84ccb5f8f729c). The effect below is joint with both corrections relative to unmodified standard. Both conditions use the same windows, including the charge for correcting the short view. BPB estimates average the two domain ratios equally. The intervals condition on each trained pair.

| Model | G before → after | Predicted Δ | Measured Δ [95%] | Δ4K | Δ16K | Δ32K | Δfull [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d768 | .026015 → .035703 | .01344 | .009688 [.008065, .011359] | −.001344 | −.005396 | −.008239 | −.011032 [−.013495, −.008788] |
| d1024 | .028647 → .034977 | .00891 | .006330 [.005223, .007462] | −.000550 | −.003673 | −.005065 | −.006880 [−.008623, −.005231] |
| d2048 | .019390 → .023798 | .00378 | .004408 [.003076, .005757] | +.000237 | −.000345 | −.002352 | −.004171 [−.005798, −.002583] |

All widths beat their full-loss controls and pass the .0005 mean guard at the three measured shorter lengths. The transferred magnitude overstates the smaller two effects by about 40%. At d2048, gain from 16K rises by .003827. Joint native alone gives ΔG .000689 [−.000536, .001948] and Δfull −.000573 [−.001918, .000748]. With the wrapper on both models, ΔG .000984 [.000064, .001911] and Δfull −.000891 [−.002084, .000280]. Holding the joint model fixed gives ΔG .003720 [.002845, .004671]. Most of the 22.7% end-to-end improvement on this panel comes from additional inference. Training evidence alone remains weak here.

On the 26 books, 46 code packages and 32 secondary agent cases separately, d2048 end-to-end ΔG is +.006429, +.002388 and +.014542. All three paired intervals exclude zero. **Limits.** Code at 16K costs .000559 BPB and agents at 4K cost .000835. Agent targets here are continuations, separate from the public tool argument panel. The 8K view was omitted from this replication. Avoid a universal short-quality claim.

**Two training checks.** At d768 update 128, the four-token prefix weighting effect on G is +.00021 vs .00012 predicted. With early inference the effect is +.000180 [−.000172, .000559] and Δfull −.000046 [−.000335, .000241]. Reject the weighting under the .0005 rule. At d1024 with 256 prior updates, G at step 256 is .029273/.031527. The growing arm improves by .002253 [.001083, .003437] with Δ4K −.000167 and Δfull −.002420. Carrying forward the gap from 128 beats inverse root here. The d768 direct arm at 384 shows ΔG .003362 [.001395, .005446], Δ4K −.000188 and Δfull −.003550. It still costs .000844 at 16K.

### 2026-12-23 16:05 UTC - Compare the Qwen and Mochiko policies on identical bytes

Extend the previous command with one Qwen token score file at the end of each `--panel`. Use the preset d2048 coefficient .125. Repeat with Qwen3.5-2B-Base and Qwen3.5-35B-A3B-Base as a separate larger reference, at both native and two-view inference. Compare G, full and short BPB paired on each document and the change in absolute G distance from standard native to joint with both corrections. A signed gap may cross zero. Bootstrap distance intervals near zero are descriptive. The Qwen reference gets its own evidence sequence from its tokenizer. Only the two-view comparison has matched policy, since the extra prompt correction is implemented only on Mochiko.

### 2026-12-23 16:10 UTC - Qwen comparison on other books and packages

[Comparison implementation](https://github.com/marin-community/marin-logbooks/commit/df9e0a30e21b9d457d66852eadbcc90db13bcd1e). Each row is the mean of the two domain-specific bits per byte. The 72 documents and continuations are identical for all the policies. d2048 has 512 extension updates at 65K for this fixed-budget comparison.

| Model and policy | 4K | 16K | full | G from 4K | G from 16K |
| --- | ---: | ---: | ---: | ---: | ---: |
| d2048 standard | .516093 | .498911 | .496703 | .019390 | .002207 |
| d2048 joint + both | .516330 | .498566 | .492532 | .023798 | .006034 |
| Qwen3.5-2B native | .638224 | .608923 | .595241 | .042983 | .013682 |
| Qwen3.5-2B two views | .638224 | .609153 | .595257 | .042967 | .013896 |
| Qwen3.5-35B-A3B native | .474307 | .455375 | .447090 | .027218 | .008285 |
| Qwen3.5-35B-A3B two views | .474307 | .455226 | .446519 | .027788 | .008707 |

The d2048 treatment closes 18.7% of the original gain gap to the active-size reference. The remaining difference in G is −.019184 [−.025585, −.013481]. Full loss is .102709 lower. Repeating against the larger model, the remaining G gap −.003419 [−.008491, .002233] is unresolved and the full loss is .045442 higher. The metric alone does not rank models by full accuracy. Against Qwen2B with the same two-view inference, the improvement in absolute gap from the original native comparison is .004424 [.003145, .005720] when Mochiko also gets the prompt correction.

**Development as training continues.** With 1,024 updates, joint d2048 plus both gets G .038153, 4K .543481 and full .505329. This is .000701 worse at 4K than standard 512. Do not promote this unequal-budget comparison. On the original 48 MRCR prompts the early inference version gives 4K PPL 3.90054, full 1.04387 and recovery .970866. Versus 512 the change in full PPL is −.002165 [−.003380, −.001020]. Tool-argument BPB falls .000328 with negligible gain change +.000049 [−.000046, .000202].

**MRCR panel.** Built with [the pinned generator](https://github.com/marin-community/marin-logbooks/commit/e90fe056b6ecea27dfc60be14bce43d24858b171) and the command at 15:59 UTC. The first offline attempt lacked a tokenizer config. Enabled Hugging Face downloads at the pinned revisions. Raw JSONL digest 16998f778c3f64e0565c21bcf77c3e4e3f40d19e67de43c7d08902d9056fc198. All 189 requested, 63 each at 2, 4 and 8 needles, fit both tokenizers. Full widths 33,527–63,661 Marin and 34,150–64,770 Qwen. The three distance bins have 21/21/21, 22/23/18 and 16/27/20 examples. Exclusions included 48 UIDs, one further duplicate target and 13 Qwen overflows. There are 5,309 repeated assistant bodies across conversations. Different answer bodies therefore do not imply entirely independent background text. Run `mrcr analyze` on r65 scores.

**Forecast before d1024 direct 128.** Using 8/32/64, standard and growing targets are .02652 and .02743 by inverse root, .02441 and .02645 by holding and .03017 and .02920 by log. The three treatment predictions are +.00091, +.00204 and −.00097. At 256 of the staged arm, using the early inference ramp retains ΔG .002246 [.001080, .003433], with lower losses at all four shorter caps.

### 2026-12-23 16:13 UTC - Change where the optimizer spends a fixed training budget

The direct 4K to 65K experiment at d768 lost short quality by 256 updates. Test whether the high starting rate is displacing useful short predictions. On that exact run (16× growing, seed 65536), scale the routed expert bank alone, the ordinary Adam group alone, both, or all parameter groups to one quarter rate for 256 updates. Keep the 16× growing direct arm at normal rates as control. Save 8/32/64/128 and final. Expert bank covers routed matrices. Ordinary Adam covers embeddings, router weights, attention gates, RMS gains and short convolutions. AdamH on the output head follows main MuonH. The first three treatments preserve the attention matrix rate. Verify group effects by restoring nonzero optimizer state in a CPU test first.

Select by full loss relative to growing training, same inference, with no 4K/8K/16K/32K cost greater than .0005, positive G change and at least .0005 full improvement. Test the best eligible method unchanged at d1024. If no method passes, report the tradeoff. Compare the three selective changes to reducing all learning rates and jointly compare the two main effects and their interaction. Fit the 8/32/64/128 curves before reading the last checkpoint. Compare predictive errors to carrying forward update 128. Use the original growing ramp for the learning curves and the earlier inference ramp for the deployment check.

**Inference cost.** Measure 16 d2048 book/code continuations, four H100s. Use the same 512-update joint model for full alone, full + 4K with causal mixing and full + 4K plus conditional prompt correction. Run `conditional_timing --conditions 4k full --sources book code --per-source 8 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 3`. Separate warmup from three paired passes in rotating order. This measures the current research implementation, including computation of six candidate corrections. Do not infer generation latency from batched teacher forcing.

### 2026-12-23 16:20 UTC - Hold out longer direct runs and a new MRCR horizon

**Direct extension.** Run `horizon` with 8/32/64 to predict 128 on d1024. Measured G .026310 standard and .028561 growing. The respective inverse root predictions erred by +.00021 and −.00113. The difference +.002251 [.000694, .003861] is closer to holding than the other rules. At 16K the cost of growing is .001981. At d768 update 512, the actual direct effect is +.003846 [.001983, .005664] vs +.00381 predicted by inverse root. The two levels exceed predictions by .00118 and .00121. Δfull −.005686 and Δ4K −.001839. At earlier inference Δfull −.005632, ΔG .003793 and all four shorter windows improve.

Predict d1024 from the direct runs through 128. For the increment rule add the d768 change from 128 to each new target to the d1024 128 measurement. Freeze that rule for 768 too, before measuring d768 there. Holding predicts .02631/.02856 for all targets.

| Updates | Inverse root | Log | Matched d768 increment |
| --- | ---: | ---: | ---: |
| 256 | .02819 / .02890 | .03248 / .03130 | .02771 / .02984 |
| 384 | .02897 / .02931 | .03519 / .03275 | .02910 / .02938 |
| 512 | .02944 / .02956 | .03712 / .03378 | .03007 / .03084 |
| 768 | .02999 / .02985 | .03982 / .03523 | pending donor measurement |

**MRCR.** On 189 new examples, full answer PPL for d2048 at 512 is 1.04992 standard, 1.04231 joint. The joint change is −.007609 [−.009788, −.005715]. G improves .001870 [.001185, .002625] and fractional oracle recovery rises .001887 [.000162, .003785]. Differences condition on fixed models and resample conversations. Joint 4K PPL 3.90363, oracle 1.02960. The old sample predicted 1.05029 standard and 1.04604 joint. The 1,024-update joint checkpoint has PPL 1.04063, G .396245 and recovery .970658 vs Qwen2B G .475301 and recovery .964281. Full BPB favors that joint model by .003462 [.002407, .004530]. Raw G favors Qwen by .079055 [.074364, .083903]. These three comparisons answer different questions.

Freeze update 2,048 forecasts on **this panel**. Primary estimate is the latest full PPL 1.040632. Extrapolating the latest change in log PPL gives 1.03896. A third estimate assumes the remaining log PPL above the oracle declines as inverse square root, holding the oracle fixed. This gives 1.03743. For G, predict .396245, .396648 or a further drop in full loss following the same inverse root above the oracle with fixed short loss. Forecast recovery .970658 by holding and .971054 by last change. Replicate at more doses of joint d768 and d1024 to assess how much variance is left after conditioning on needle count and a model's own oracle. Use the previously fixed 65K panel for natural G. Assess the improvement from the combined inference policy as a function of training steps there, separately from the raw training curve.

**Time measurement.** [Implementation](https://github.com/marin-community/marin-logbooks/commit/577db64f9fcbc91ac5d83c1cb5bc79f0ebd87045). Job `cg169-cost-d2048-65x16gr-u512-a` used 16 documents, 1,032,192 full prompt tokens plus 61,440 short and 3,840 scored targets per view on four H100s, without padded rows. The native two-view and corrected warmups took 18.17 and 25.09 seconds including compilation. Medians of three warm passes in rotating order were 4.480 s full, 4.741 s with two views and 5.754 s with both corrections. Median paired costs are 1.059× and 1.287× full. Timings exclude setup, restore, tokenization and packing. Corrected scoring computes six candidate arms, applying the mixture to one. These are batched teacher-forcing measurements. No latency estimate for interactive decoding follows.

The [launch manifest](launches.md) now covers 941 attempts through this check, including failed starts. The replications have prefix r65-d2048-65x and the Qwen suffix q2b-repl. The earlier r65-q2b-a is a distinct reversed-choice control. Use `mrcr_effect --corpus PANEL --reference QWEN RUNS...` to reproduce paired differences by needle count and distance.

### 2026-12-23 16:29 UTC - Can extra inference offset less training?

Use `policy_curve --coefficient .125 --updates 128 256 512 1024 --target 2048 --resume CHILD PARENT` on d2048 joint conditional token scores from 128 through 1,024. The .125 prompt correction applies to both views. The 4K score includes it too.

| Updates | Native G | ΔG from two views | ΔG from correction | G from both | Full BPB from both |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | .031973 | .002871 | .001226 | .036052 | .507716 |
| 256 | .033457 | .002345 | .001197 | .036996 | .506577 |
| 512 | .034291 | .002007 | .001163 | .037481 | .505664 |
| 1,024 | .035443 | .001512 | .001172 | .038153 | .505329 |

Relative to 1,024 single-pass updates, 128 plus both has .000609 higher G, .000312 lower full loss and .000296 higher 4K loss. This uses 87.5% fewer **65K** update tokens in exchange for extra inference. Both share the same 16K parent. Test those three differences unchanged on the 72 other documents and separately on 32 secondary agent continuations. Report paired uncertainty. Compare with 512 and 2,048.

The log fit estimates per doubling +.001124 native and +.000679 with both. Predict .036601 native and .038868 with both at 2,048. Primary rule for this policy panel is log. Controls are .038153 held, .038394 inverse root and .039310 if the native log forecast receives the latest measured correction. The prompt correction is stable across budgets. The contribution from the second context shrinks. The earlier forecast for the original scale remains unchanged.

**MRCR.** At 128 and 256 the new 189-task panel gives PPL 1.18703 and 1.18936 for d768, 1.10289 and 1.10394 for d1024. Freeze the latest value for update 512 and for d1024 at 1,024. Compare to extrapolating the latest log PPL change (approximately +.00234 and +.00105 PPL per doubling) and reducing log loss above the 256 oracle by the inverse square root. The oracles at 256 are 1.10185 and 1.07667. The d2048 advantage at 1,024 vs Qwen concentrates at 8 needles (Δrecovery .014778 [.008740, .021034]) and 32K or longer distances (.012526 [.006775, .018500]). There is no clear advantage in the first distance bin. These are descriptive subgroup comparisons.

### 2026-12-23 16:32 UTC - Test three allocations of the same token budget

Use the existing 4× standard 16K source at 128 of 256 updates, starting at absolute steps 11,548 and 30,680. Run 16× growing 65K for 640 updates on d768 and d1024. Use `--from-16k 4 256 --from-16k-at-update 8 --from-16k-at-update 32 --from-16k-at-update 128 --from-16k-restore-update 128` and 65K saves at 8/32/64/128/256/384/512 and final. Gate restoration on explicitly retained snapshots in the named segment. This selects an earlier step of the same source. It does not rerun the parent.

Compare direct against 128 prior 16K steps at matched total updates 384, 512 and 768, also including 256 prior steps on d1024. Token budgets are equal, attention cost and training examples differ, and all 65K phases restart their shuffle at seed 65536. Measure full BPB, 4K through 32K, G and opportunity cost relative to the best full loss under the short-context limits. Use the original growing ramp first, earlier ramp second. For 128 prior vs direct, forecast the d1024 change using the matched d768 change at the same total budget. Compare to zero. Keep these endpoint comparisons separate from predicting progress versus 65K training alone. At the largest budget, every arm sees 3,221,225,472 tokens after the 4K handoff.

### 2026-12-23 16:40 UTC - Resolve the inference tradeoff and set the next two experiments

**Training versus inference.** In `policy_comparison`, use the later joint checkpoint in the reference slot and the earlier joint checkpoint in the candidate slot. Compare both inference changes on the earlier checkpoint to one view on the later. The same 16K state precedes all three.

| 65K budgets, candidate vs reference | Panel | Δ4K | Δ16K | Δ32K | Δfull [95%] | ΔG [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 vs 1,024 | development | +.000297 | −.000343 | −.000758 | −.000312 [−.001476, .000932] | +.000608 [−.000531, .001759] |
| 128 vs 1,024 | other 72 | +.001030 | +.000198 | −.001132 | −.001580 [−.002975, −.000184] | +.002610 [.001437, .003751] |
| 512 vs 1,024 | other 72 | −.000042 | −.001008 | −.002654 | −.003504 [−.004913, −.002106] | +.003461 [.002319, .004558] |

Despite the gain, reject 128 as a replacement. On new code the 4K cost is .002011 and full loss rises .000327. At 512 vs 1,024 with both wrapped, ΔG on the 72 is only .000092 [−.000647, .000778]. Test the 512 vs 2,048 comparison, with single-pass and wrapped reference, before deciding. Against the 1,024 single-pass model, the full-loss difference on the agent sample for 128 is −.006000 [−.009485, −.002529].

**D768 optimizer controls.** The inverse root forecasts at 256 are .03080 unchanged, .03058 expert quarter-rate, .03084 Adam quarter-rate, .03057 both, .02892 all. The corresponding held values are .03023, .03013, .03028, .02996 and .02823. At 128 the selective bank change pooled over both Adam rates gives ΔG −.000211 [−.000674, .000253]. Use the same guard as before at 256.

**Allocate extension tokens at d2048.** At 768 direct updates on d768, G reaches .028765/.032995. ΔG .004230 [.002439, .005974], Δ4K −.002968 and Δfull −.007198. The earlier inference setting gives ΔG .004246. D1024 at 256 direct updates gives .028004/.030598 and improves full loss .002629 with Δ4K −.000034. The matched d768 forecasts at that horizon miss by .00029 and .00076. For d1024 at 768 the now observed donor increments give .03018/.03133.

Run the 16× growing direct path from published d2048 4K step 220,788. Use [this revision](https://github.com/marin-community/marin-logbooks/commit/7fc6d0879e4a73bb8712b5467095d7f0bd5c9db7), `--phase 65k --accelerator GB200 --long-weight 16 --attention growing --direct-from-4k` to 2,048 and then 4,096, retaining intermediate saves. First 2,048 use the same shuffled 65K stream as in the corresponding staged run. This measures both an early high-rate transfer and the consequence of using longer rows instead of 2,048 16K steps. Compare equal total extension tokens at 2,176 / 2,304 / 2,560 / 3,072 / 4,096. The direct run spends more on attention. Include the original and earlier inference ramps. For the early curve use the d1024 direct increment above the measured d2048 128 value through 768. Compare holding, inverse root and log. For longer budgets use the d2048 staged increment from 128 as a second donor. Report full, short and G errors. At equal total 4,096 updates test the sign and magnitude of the d1024 256 + 256 vs 512 effect against a zero difference.

**Phase after 65K.** Use the published 65K parents to measure a new extension curve on the 24 books that fit both tokenizers. Compare 65K extrapolation, the stock 262K scale and the linear log slope .20 above 65,536, all with QK 1.66. Score G from 64K and from 4K. The new primary metric is 64K minus full, on common answer bytes. Look for a positive change in that gain without increasing 64K or 4K loss by more than .0005, then retest on a larger set of titles. Retain the caveat about possible pretraining exposure.

### 2026-12-23 16:45 UTC - Match analytical training work in addition to tokens

Grug's `_compute_flops` on the d2048 stage configs gives 4.80443975e16 and 7.35255795e16 training FLOPs per update at 16K and 65K. Multiply per-example cost by 4,194,304 divided by phase length. At equal 4,096 total updates the direct path costs 20.96% more analytically. For an additional test, compare staged 65K updates 128/256/512/1,024/2,048 with direct saves 1,466/1,594/1,850/2,362/3,386. Round down to the nearest entire direct step. This controls estimated operations. Variable packing, communication, input loading and checkpointing can still change elapsed time. The additional saves change the direct artifact IDs to b696bd7f and 8d8ebbf4 before launch.

**Natural 262K replication.** `uv run --no-sync python -m logbooks.169-mochiko-context.long_books --shards 6 --count 72 --history-grid --exclude /tmp/m169-{eval16,eval65,eval262,holdout16,holdout65,package16,package65,agent65,longbooks262}-v1.jsonl.gz --out /tmp/m169-repbooks262-v1.jsonl.gz`. Request 72 distinct titles, excluding prior IDs, targets, recognized works and recorded bylines from the earlier train subset. Use more pinned shards if 6 is insufficient. Keep the 4K, 16K, 32K, 64K, 128K and full views. Measure the change from 64K to full as the primary outcome. Like the first 24, these are possible pretraining matches and remain separate from MRCR.

### 2026-12-23 16:51 UTC - Test transfer to the 262K phase

Use the same 4× standard versus 16× growing intervention on the published 65K parents, with a 65,536-token boundary. Standard runs the published alpha .1 and power 2. Growing uses .20 and 1. Both use QK 1.66. D512/768/1024/1536 have 33/95/254/754 updates respectively. Use checkpoints at 4/8/16/32/64/128/256/512 where available. Predict the 32-step level from the first three points. Compare holding, inverse square root and log update count on 64K-to-full gain and on each loss. Starting with D768, add the previous rung's gain increment from the same budget if available. Check proportional progress through each phase as a separate explanatory variable. Repeat on more books after choosing the recipe on the first 24. Use the published end checkpoints as independent anchors for scale, without assuming identical training data.

At D768, none of the ¼-rate variants improved 65K gain after 256 direct updates. ΔG for bank, Adam, both and all were −.00016, −.00034, −.00044 and −.00253 respectively. Drop those branches. Inverse root forecast errors were −.00071 at the original rates and −.00077, −.00034, −.00051, −.00007 for the variants.

### 2026-12-23 16:56 UTC - Record the history boundary with each forecast

Use `horizon --condition 64k --sources book` at 262K with the 24-title corpus. Keep the analogous 4K analysis secondary. First launches from [fc1301bb](https://github.com/marin-community/marin-logbooks/commit/fc1301bb184c2c426c55b1effd993cb070cab43a) have cores `tr512-262-x{4,16-grow}-to33` and `tr768-262-x{4,16-grow}-to95`. Run `train --size d512 --phase 262k --version 2026.12.23 --updates 33 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --long-weight 4 --wandb-mode offline --run`, adding `--attention growing` with long weight 16, and adding `--at-update 64` at d768. The 262K scorer uses the same effective QK and log scales as training.

For the next inference test use the uncertainty of each expert *before* the target token, measured by predicted entropy in bits. On top of the two-view history odds and prompt correction, add β times the clipped entropy difference (short minus long, limited to ±2) to the log₂ odds favoring the long view. Test ±.5 and zero on d768, with no extra model pass. Require a further .0005 full BPB reduction, increasing G4 and G16, and at most .0005 cost in each shorter loss before testing for transfer to d1024 and then d2048. Freeze the setting after d768.

### 2026-12-23 17:04 UTC - Forecast the first long-book endpoint

The [condition-aware forecast](https://github.com/marin-community/marin-logbooks/commit/8c47bcbf004541f6a9f5abfbd8e5d5823335b536) command `horizon --condition 64k --sources book --updates 4 8 16 --target 32` gives d512 standard .01153 held, .01242 inverse root and .01333 log. Growing gives .01220 / .01216 / .01256 respectively. For full BPB the inverse-root predictions are 1.23282 / 1.23212. The respective 64K forecasts are 1.24524 / 1.24428. At 16 updates the growing model costs .001927 in 4K loss over the untrained parent. A higher G64 alone cannot establish a better model.

At 384 direct steps d1024 reaches .029028 and .031139, exceeding the inverse root forecasts by .00006 and .00182. The donor forecasts miss by +.00007 and −.00176. Relative to 256 prior 16K steps plus 128 at 65K, direct 16× has ΔG .000359 [−.000741, .001460], Δ4K −.000804 and Δfull −.001163 [−.002598, .000261]. For standard 4× training ΔG is .000539, but both short and full worsen by .001324 and .000784. The d1024 128-step handoff at 128 more steps has predictions .02878 held, .02933 inverse root and .03016 log. Corresponding d768 forecasts for 256 more steps are .03047 / .03061 / .03118.

Use `conditional_bias --sources book code --conditions 4k 16k 32k full --history-guard 0 --similarity-scale 16 --token-losses --entropy-coefficient .25` on the d768 joint checkpoint at 512 steps with the earlier inference setting. Run `entropy_gate --coefficient .25 --compact` with the saved scores and development corpus. If it clears the guard, d1024 at 512 follows without further tuning. D2048 uses .125 for both corrections.

### 2026-12-23 17:07 UTC - D2048 MRCR at 2,048 and a rereading control

On the [189 additional conversations](https://github.com/marin-community/marin-logbooks/issues/169#issuecomment-8000088428), `mrcr_effect` comparing r65-d2048-65x16gr-u2048-a with r65-q2b-repl gives the following teacher-forced results. The absolute perplexities depend on the tokenizer. Compare models on BPB and paired differences on the same answer bytes.

| Model | PPL 4K | PPL full [95%] | PPL oracle | Full BPB | G4 | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D2048, 512 | 3.90363 | 1.04231 [1.03951, 1.04541] | 1.02960 | .012422 | .395842 | .970262 |
| D2048, 1,024 | 3.90260 | 1.04063 [1.03783, 1.04370] | 1.02975 | .011939 | .396245 | .970658 |
| D2048, 2,048 | 3.90200 | 1.03891 [1.03638, 1.04167] | 1.02943 | .011442 | .396696 | .971646 |
| Qwen3.5-2B | 4.99515 | 1.05178 [1.04729, 1.05664] | 1.03205 | .015401 | .475301 | .964281 |

The D2048 minus Qwen differences at 2,048 are −.003959 [−.005018, −.002929] in full loss, −.078605 [−.083583, −.073810] in gain and +.007365 [.004479, .010266] in recovery. The follow-on log change forecast missed by .00005 PPL and −.000048 G. The primary held forecast missed by +.001724 PPL and −.000451 G. The forecast of inverse root on the residual missed PPL by −.00148. Success of a secondary rule for a single budget does not establish a general MRCR law.

**65K retrieval.** Before any targets, use the last 256 prompt tokens to BM25-rank 512-token blocks strictly before the frozen 4K context. Reread eight selected blocks in order with the same short history. Compare random and most recent blocks matched for token count. Put ⅛ prior on this third view, retaining 1:2 short to full prior odds within the remainder. Update via the same past-token rule. Use `retrieval_view --native-scores ... --sources book code` and `retrieval_ensemble` at d768 update 512, earlier inference. Require at least .0005 lower full BPB than the two uncorrected views alone and improvement over both alternative block selections to carry retrieval forward. Test the same third-view combination with the best fixed control if a control wins by .0005. This is a separate intervention from the corrected entropy gate.

**Other forecasts.** D768 at 384 total updates, direct minus 128 + 256, gives ΔG −.000450, Δ4K −.000521 and Δfull −.000071. These become d1024 forecasts. With 128 prior steps, d768 at 256 steps reached .03150, exceeding inverse root by .00089. For the d768 262K stage from 4/8/16 updates, the held, inverse root and log forecasts of 32-update G64 are .00914/.00950/.01106 standard and .00626/.00657/.00684 growing. Also add the corresponding d512 16→32 increment as planned.

### 2026-12-23 17:09 UTC - Where the d2048 extrapolation works

**Training.** The 2,048-update 65K staged run from the 512 save is complete at step 224,884. The original scaling gives book/code G4 .035406, 4K loss .541980 and full loss .506573. Since 512 the increase in G is .001352 [.000206, .002458]. From 512 the matched-slope forecast .036270 errs by +.000863 vs −.001352 held. The absolute error difference is −.000488 [−.002185, .001927]. The shared slope gives .035870, the inverse root .033746 and log .036409. The mean of inverse root and log gives .035077. Rolling the prediction forward to the 1,024 measurement changes the conclusion. Reanchoring the slope at .036486 overshoots by .001080. Holding .035379 misses by .000027. The extra training improves absolute prediction while leaving G almost flat.

**Inference.** With the earlier inference scaling, G4 .035360 is −.000084 [−.001193, .001000] vs 1,024. Δ4K is −.001491, Δfull −.001408 [−.002396, −.000407]. At 2,048 on the 79 original items the combined inference policy reaches .037974. Against this outcome, log from 128 through 1,024 overshoots by .000894 and holding overshoots by .000179. On the same four-point prefix the advantage of the policy fell by .000446 [.000315, .000593] per doubling. The fitted log policy versus log native with fixed correction comparison in `policy_curve` favors modeling this trend by .000444 [.000166, .000624] in absolute error. The fitted trend extrapolates poorly compared with holding the policy's own last value.

**Independent 72 documents.** `policy_comparison` with q2b references, same coefficients, native references and both input lengths charged.

| Candidate | 4K | 16K | 32K | Full | G4 | G16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard 512 | .516093 | .498911 | .496766 | .496704 | .019389 | .002207 |
| Joint 2,048 | .515023 | .498213 | .495260 | .494482 | .020541 | .003731 |
| Joint 2,048 plus both | .515227 | .497371 | .493259 | .491378 | .023849 | .005993 |
| Qwen3.5-2B | .638224 | .608924 | .600906 | .595242 | .042982 | .013682 |

At 2,048 vs standard 512, the combined policy adds .004459 [.003115, .005907] in gain and reduces full loss .005326 [.003508, .007266]. Against Qwen its full loss is lower by .103864 [.085811, .123630], but gain trails by .019134 [.013466, .025489]. The training comparison here includes **4× more 65K tokens**. At equal tokens 512 vs 512 the earlier +.00441 result remains the primary treatment comparison. The 512 combined policy vs 2,048 native improves full by .001950 [.000135, .003855], but the 4K loss rises .001307. Reject 512 as a complete replacement under the prespecified .0005 limit. The same logic already rejected 128.

**Next phase at d2048.** Evaluate the existing 65K checkpoint on the 24 long books before 262K training. Use inherited QK and log scale, standard 262K and growing 262K. Under the inherited arm, preserve QK 1.48, floor 16,384, alpha .20, power 1. Use `train --size d2048 --phase 262k --from-65k-16g --attention inherit --accelerator GB200 --long-weight 16 --version 2026.12.23 --wandb-mode offline --updates 32 --at-update 8 --at-update 16` for the first inherited segment. Restore the staged parent by artifact ID 6cf90148, reset the shuffle seed to 262144, preserve the optimizer count and use CP4/EP2 over 16 four-GPU tasks. The starting rate is about 4.79% of peak. This is an earlier parent than the full ladder and a higher rate. Keep 1,833 as a cap for this phase. Compare the two training recipes that run on lower rungs, and include a learning rate control if the earlier schedule costs short-context quality.

The entropy gate at d768 adds −.000119 [−.000236, .000002] to full loss for β=.5 and +.000381 [.000244, .000514] for β=−.5. Neither meets the .0005 target. Stop these trials. The d1024 handoff from 128 reaches .03038 at 128 more steps. Forecasts at 256 are .03038 held, .03031 inverse root, .03157 log and .03141 by adding the d768 change.

### 2026-12-23 17:16 UTC - Measure where later training helps

On 495 Agentic-BPB dev trajectories grouped into 66 repositories, earlier-ramp d2048 at 2,048 has short .180626, full .125137 and G4 .055489. Relative to the same policy at 512, ΔG4 is .000520 [.000406, .000727] and Δfull −.001219. Counting only arguments past 4K, ΔG4 is .000535 [.000418, .000746]. On the separate long assistant continuations, ΔG4 is .006068 [.003624, .008561], ΔG16 .004092 [.002090, .006100], Δ4K .000344 and Δfull −.005724 [−.007723, −.003763]. These are distinct samples and prediction targets. On real replicated MRCR at 2,048 vs 1,024, Δfull is −.000497 [−.000672, −.000334] BPB for all 189, −.000742 [−.001150, −.000391] for 8 needles. Recovery changes by +.000989 [−.000024, .001977]. On the original 48, full answer PPL at earlier inference fell from 1.04604 at 512 to 1.04292 at 2,048.

**Retrieval.** D768 BM25 lowers full loss .000540 [.000334, .000775] relative to the adaptive two-view control. Its advantages are .000458 [.000247, .000692] over random and .000270 [.000055, .000485] over contiguous. D1024 follows, recomputing native 4K and full losses as the original score file omits per-token predictions.

**262K.** The D512 32-update standard and growing G64 values are .01429 and .01379. At 33 their 4K costs are .005263 and .005557 relative to the parent. Both fail the short-loss screen. D768 32-update G64 came to .00969 / .00972 vs .01190 / .00784 predicted by d512 increments. The 64 and 95 forecasts of inverse root are .01071 / .00908 and .01119 / .00936. The log forecasts are .01245 / .01028 and .01379 / .01109. At 512 total steps in the 65K allocation experiment, d768 direct minus 128 + 384 gives ΔG4 .000759, Δ4K −.001506 and Δfull −.002265. Transfer to d1024 unchanged.

The 72 new long titles from the 16:45 command yielded decompressed SHA-256 `312582f6add594ae03b30fde4545f164001fa0381647de5f8fbfbc0db6c59e4c`. The compressed object `corpus/repbooks262-312582f6.jsonl.gz` has SHA-256 `8af10637cf7822c26fc0aca526873aa16c12d16181f28548cd832e93ba56f973`. The scores include 4K, 16K, 32K, 64K, 128K and full. Run Qwen 2B and score the inherited and standard 262K settings on the d2048 65K parent as a baseline for prospective training predictions. Select any training prescription on the first 24 only.

### 2026-12-23 17:18 UTC - First direct d2048 test

Predict direct 65K d2048 at 128 from 8, 32, 64, on the original training attention. The primary d1024 direct increment predicts G .02914, short .54415 and full .51501. Inverse root predicts .02988 / .54499 / .51511. Holding predicts .02702 / .54472 / .51770. Log predicts .03370 / .54474 / .51104. The mean of inverse root and transferred increment predicts .02951 / .54457 / .51506.

D1024 BM25 reduces full BPB at 512 by .000824 [.000488, .001209] relative to the two-view policy, .000667 [.000323, .001053] vs random blocks and .000490 [.000115, .000891] vs the preceding 4,096 tokens. Take the same settings to d2048 at 512. Keep the effect of this additional 8K pass separate from training.

At 262K, d768 standard and growing G64 reach .007525 and .009662 at 64, .009881 and .010662 at 95. D512 fails the short guard for both at 33. D768 standard at 95 passes on the first 24 books with Δ4K +.000347, Δ64K +.000095, Δfull −.006808 [−.009071, −.004386] and ΔG64 +.006903 [.004715, .009294] relative to the 65K parent with stock 262K settings. Check this choice and effect on the 72 other books. On d2048 before training, standard instead of inherited increases G64 .003177 but worsens full .002175, 64K .005353 and 4K .003449. Use inherited as the reference for this parent. The near-saturated d768 32→95 increment will serve as a control for d1024 up to 64. For the d1024 endpoint use the change over the last two-thirds of the phase at d768 (32→95) applied at d1024 64. Also test the common fraction 32→95 applied at d1024 128, acknowledging the different origin fraction.

### 2026-12-23 17:22 UTC - Decision after the first long d2048 run

**Recommendation so far.** Use early measurements on the target model, then transfer how much the next interval helped a smaller run at matched doses. Report holding as the competing prediction, especially near a plateau. Blind prediction from parameter count failed. Eight correlated 128→512 book/code forecasts give a useful calibration check (MAE .000547 vs .001902 holding). They do not establish a model-independent scaling law. The d1536 128→1,024 and d2048 512→2,048 forecasts provide additional prospective checks. At 2,048 the *rolling* forecast from 1,024 lost to holding. The training arms are correlated and document intervals condition on the fitted checkpoints.

The primary comparison on the disjoint 72-document sample uses the following ordered scores. Only the 46 packages were new to the policy test. The other 26 books had been used for earlier checks. Pool by byte within each source and give each source half the weight.

| Use in policy_comparison | Score suffix after cond{h,p}65- | Checkpoint suffix | Step | QK and log scaling |
| --- | --- | --- | ---: | --- |
| First, reference | d2048-65x4-u512-tok | 3a5e25c1 | 223348 | standard |
| Second, matched | d2048-65x16gr-u512-tok | 629d81bb | 223348 | 1.48, 5632/.113/1 |
| Second, longer follow-up | d2048-65x16gr-u2048-tok | 6cf90148 | 224884 | 1.48, 5632/.113/1 |

Reproduce with `policy_comparison --coefficient .125 --panel HOLDOUT FIRST_H SECOND_H --panel PACKAGE FIRST_P SECOND_P`. Add each corresponding eh65 or ep65 Qwen q2b token file last for the reference comparison. At matched budget the change in G4 is +.004408 [.003076, .005757], a **22.7%** increase. Full falls .004171. With just the training and attention changes, ΔG4 is .000689 [−.000536, .001948]. Most of the benefit comes from extra inference. Domain checks flag short-window costs on code at 16K and actions at 4K. Use the 2,048 comparison for training progress only.

**MRCR interpretation.** Use `mrcr` on the replication panel alongside `mrcr_effect` to obtain PPL on oracle, 4K and full. The oracle retains multiple candidate answers. Copy likelihood with the correct nonce and examples given does not establish ordinal selection or generation accuracy. Several distractors recur across conversations. Conversation resampling does not capture shared content or training seed uncertainty. Window labels describe nominal Marin histories. Cross-tokenizer comparisons keep bytes fixed. D2048 has about 1.17B active decoder parameters excluding embeddings and 27.7B total. Qwen3.5-2B-Base is an approximate active-size reference. The approximately .49B active comparison with Qwen0.8B uses d1536.

**Rereading.** At 512, the d2048 BM25 expert beats the native two-view rule by .000617 [.000316, .001009] BPB. It beats random by .000636 [.000285, .001077] and contiguous by .000421 [.000097, .000828]. Validate the fixed ⅛ weight on the disjoint books and code. For a separate conditional combination keep the third view native and correct only 4K and full. Choose the best of ⅛, ¼, ½ and ¾ third-view prior on d768 by full BPB, then lock for d1024 and d2048. Also report the fixed ⅛ prior. Charge one more 8K prefill for this treatment. Compare the same two controls and check the later checkpoint.

**262K.** At d1024 the 4/8/16 prefixes predict 32-update G64 .00004 / .00137 held, .00213 / .00261 inverse root, .00467 / .00448 log, and .00059 / .00483 transferred from d768. For the longer extrapolation, the 32→95 d768 change applied to d1024 64 and 128 is a secondary sensitivity check. Neither choice exactly matches the starting fraction. D1536 uses the same update grid and settings, measuring the matched d1024 increment at each available horizon.

The [launch manifest](launches.md) covers 1,090 attempts through the first 128-update d2048 direct scoring launch. The table includes unsuccessful attempts and distinguishes training from scoring and repeated evaluations.

### 2026-12-23 17:27 UTC - Follow up the strongest training comparisons

**Direct allocation.** The d1024 512 direct standard and growing outcomes are .029738 and .031951. The d768 increment predictions erred by +.00033 and −.00111. Holding the 128-step difference forecast +.00225 vs +.00221 realized. With earlier inference the direct 16× advantage over direct 4× is .002134 [.001052, .003245]. All shorter windows improve on point estimates, full by .002608 [.001255, .004031]. At matched 512 total steps, direct 16× minus 256 + 256 gives +.000425 G [−.000458, .001361], −.000876 short and −.001300 full [−.002527, −.000111]. Freeze those values as the 4,096-step d2048 **schedule difference** forecast. The corresponding standard difference is +.000464 G, −.000568 short and −.001032 full. At 384 total, direct 16× minus 128 + 256 measured +.000133 G, +.000342 short and +.000209 full, vs the earlier estimates −.000450, −.000521 and −.000071 from d768.

**More long books.** On the distinct 72-title panel the d768 pilot with standard 4× at 95 produced ΔG64 +.004649 [.003624, .005753] and Δfull −.005582 [−.006911, −.004276] from the parent. The first 24 predicted +.006903 and −.006808. The improvement in full loss replicates, but Δ4K +.000795 no longer clears the .0005 guard. The released 262K model gives +.004533 G64, −.004893 full and +.000615 at 4K. For a one-pass intervention try half and three-quarter parameter changes from the parent with the same 262K attention. Also test attention alone if available. Choose on the first 24, apply the same guard and retest on the 72. For d1024, G64 at update 32 reached .00178 standard and .00331 growing. At 64, the corresponding forecasts are .00391/.00456 inverse root, .00680/.00690 log, −.00038/.00326 matched donor and .00178/.00331 holding.

**Retrieval with correction.** Run `retrieval_policy --panel CONDITIONAL RETRIEVAL CORPUS --coefficient .25 --history-guard 0 --similarity-scale 16` at d768 with corrected 4K and full views and raw BM25, random or contiguous 8K experts. Use the 17:22 grid. For d2048 use .125 and repeat the panel option for the two disjoint domains. The 158 native 4K and full token-loss vectors per size agree exactly across the retrieval and correction files for each of d768, d1024 and d2048.

### 2026-12-23 17:28 UTC - Calibrate direct d2048 and make the one-arm result reproducible

At the first 128 direct updates, d2048 G4 reaches .02864, short .54404 and full .51540. Using the d1024 64→128 increment gives forecast errors +.00049, +.00011 and −.00039 respectively. Carrying 64 forward missed by −.00162, +.00068 and +.00230. The paired advantage on gain prediction spans zero. Freeze forecasts using 8, 32, 64 and 128 and the matched direct d1024 increments. Holding predicts .02864 / .54404 / .51540 throughout.

| Direct updates | G4 transfer | Short transfer | Full transfer | G4 inverse root | G4 log |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | .03068 | .54327 | .51259 | .03114 | .03544 |
| 384 | .03122 | .54259 | .51137 | .03196 | .03823 |
| 512 | .03203 | .54127 | .50923 | .03244 | .04021 |

For the 768 horizon add the d1024 direct increment once available. For later targets report holding, inverse root and log comparisons with both the 128 and 512 origins. Estimate the 128→1,024 and 128→2,048 gain increments from the already measured staged d2048 doses at the same inference setting. The staged arm starts later in the learning rate schedule. The 4,096-step schedule comparison uses the 17:27 prediction.

**Reproducibility.** Use `policy_comparison --identities` in place of `--coefficient .125` to inspect the order, attention and checkpoint of every model. For the 512→2,048 staged verification, run `paired_transfer --root scratch/scores --corpus PANEL --verify-late 2048 --verify-late-arm 16g --resume cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148 cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb --json`. Select the book_code result for verified_level_16g_2048. This reproduces the one-arm analysis with the same forecast function and no scores from standard beyond 512.

### 2026-12-23 17:30 UTC - Lock the retrieval weight and a 262K reference

The [retrieval report](https://github.com/marin-community/marin-logbooks/commit/7a6c86577737231a1a36485efa8012f912822623) at d768 on top of the two corrected views gives Δfull −.000120 [−.000356, .000082] at ⅛. The other prior masses ¼, ½ and ¾ yield +.000210, +.002071 and +.006002. Freeze ⅛. It coincides with the original setting. Preliminary gains are smaller after the correction. The [ordered identities and one-arm reproduction](https://github.com/marin-community/marin-logbooks/commit/271f53d3c05d2f49bcb7ae9eadb650206f766e01) recover 3a5e25c1/629d81bb and Qwen revision b1485b2f, and the 512→2048 error advantage .000488 with its interval spanning zero.

On the other 72 long books, d2048 extrapolated with its 65K settings has 4K .777463, 64K .751134, full .747412 and G64 .003722. Switching to stock 262K before training gains .003262 [.002333, .004218] in G64 by increasing both losses. It costs .003271 at 4K, .005582 at 64K and .002319 [.001175, .003474] at full. The 24-title prediction for that change in gain had been +.003177. Qwen3.5-2B-Base on these 72 has full .864158 and G64 .014375. Its raw gain advantage is .010653 [.007384, .014696]. An improvement that only makes the short prediction worse will not count.

D1024 at 64 reached .002480/.003006 G64. Using the curve through 64, the 128 forecasts are .00455/.00481 by inverse root and .00749/.00702 by log. At 254 they are .00547/.00549 and .01074/.00945. Transferring the d768 32→95 change onto d1024 64 predicts .00267/.00395 at the endpoint.

### 2026-12-23 17:34 UTC - Retrieval on other documents and the tool-use test

After prompt correction, the frozen ⅛ prior on the BM25 expert reduces full loss .000692 [.000381, .001043] on d1024 and .000575 [.000278, .000958] on d2048 in development. At d2048 on the other 72 it reduces full loss by only .000215 [.000044, .000377]. The actual G reaches .024014, up from .023798. Random 8K saves .000060 and contiguous 8K saves .000318. BM25 minus contiguous is +.000103 [−.000094, .000306]. On code BM25 beats random by .000279, but on books contiguous beats BM25 by .000343. Keep the less expensive two-view recipe for general use. These documents are repeated checks, with no correction for selection across multiple policies.

**Agentic-BPB transfer.** Evaluate the budget forecast beyond natural continuations with a tool-argument target. Use the same 495 dev trajectories, caps 4K/16K/65K and repository resampling. Keep the same 4× standard and 16× growing with earlier inference. Build trajectories at d768 and d1024 at 128, 256 and 512. Score at d2048 where available. Measure matched smaller-width 128→256 and 256→512 increments as well as holding, inverse root and log. For d1024→d2048 on the complete staged trajectories, several endpoint scores have already been seen. Treat these as retrospective. Reserve a prospective check for direct d2048 65K training by using that model at 128/256/512, predicting 1,024 with the staged 512→1,024 increment. Check holding, log and inverse root as before. On the direct path continue at the original growing training attention for this experiment. Report full argument BPB alongside the gain, including early calls and separately calls past the cap.

**Remaining controls.** The 14:31–15:05 interruption left some planned runs outstanding. Fill in the first d1024 shuffle at 1,429, the d768 256-step handoff, the d1536 larger-weight continuation, the two d2048 complementary action evaluations, the rate control and the 4× longer d2048 continuation. Use the original forecasts and retain the distinction between already inspected and unseen endpoints.

### 2026-12-23 17:42 UTC - Two more direct horizons and frozen comparisons

D2048 direct at 256 attained G4 .03073, short .54430 and full .51357. Transferring the 128→256 d1024 change missed gain by −.00005, vs −.00209 holding. The paired reduction in absolute error was between .00019 and .00246. Short and full errors (−.00104, −.00099) largely cancel. At 384 G4 reached .03209, short .54402 and full .51192. The same transfer missed gain by −.00087 and full by −.00055. Holding missed by −.00345 and +.00348. Inverse root did better on gain at this point (−.00014). Both forecasts used 128 as origin.

At d768, direct versus 128 + 640 at 768 total gives ΔG4 +.000289 [−.000676, .001297], Δ4K −.000203, Δfull −.000492. Use this as the unchanged d1024 prediction. Retain the preexisting 256 + 512 contrast as well.

For 262K use the 17:27 parent interpolation plan. Among 50% and 75% on all parameters and 100% on attention alone at d768 standard 95, minimize full BPB subject to positive ΔG64 and increases at 4K and 64K ≤ .0005 relative to the 65K parent at its own inference settings. Check that choice on 72 and transfer the same fraction and scope to d1024 standard 254. If all three miss, report the failures.

The two complementary d2048 action evaluations have now been submitted under their original job names. This brings the restored submissions to 13 of 17. Use `agent_budget` with the saved checkpoint identities for the 17:34 smaller-width argument forecasts.

### 2026-12-23 17:45 UTC - Recover the 14:46 analysis of all four d2048 recipes and the 4× budget forecast

At d1536 on the published parent the 256-update 4× value was .02999. Inverse root missed by .00023, hold by .00029, d1024 increment by .00019. No clear difference on a paired resample.

At d2048 the fourth arm reached .03369855 at 512, almost exactly the standard 4× level. Inverse root .0334058, hold .0321701, log .0348972, increment .0337922, blend .0335990. The absolute error reductions over hold were .001236 [.000327, .001663] for inverse root and .001429 [.000114, .001787] for blend. The increment missed by only .000094, but its error advantage over holding still includes zero. On the six held-out d2048 cells, transferring exposure at matching attention had MAE .000339 vs .000793 for transferring the treatment effect relative to 4×, .000295 for zero exposure effect and .000275 for zero change from 4×. No significant difference for this selection of cells.

| d2048 at 512 | 4× | 4× growing | 16× | 16× growing | Mean growing effect | Mean exposure effect | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K loss | .542780 | .542927 | .543057 | .543058 | +.000075 | +.000204 | −.000145 |
| 16K loss | .527387 | .527917 | .527648 | .527843 | +.000362 | +.000093 | −.000335 |
| 32K loss | .521489 | .522260 | .521722 | .522182 | +.000616 | +.000078 | −.000310 |
| Full loss | .509082 | .509386 | .509358 | .509004 | −.000025 | −.000053 | −.000658 |
| G | .033698 | .033542 | .033699 | .034055 | +.000100 | +.000257 | +.000513 |
| G from 16K | .018305 | .018531 | .018290 | .018839 | +.000388 | +.000146 | +.000323 |

Use `paired_effect` at the original ramp with pairs (4,4g),(16,16g) and (4,16),(4g,16g). Paired 95% intervals on ΔG are [−.001017, .001188] for growing, [−.000482, .000979] for exposure and [−.000134, .001168] for their interaction. The 32K cost for growing is .000616 [.000243, .000978]. No evidence of a reliable book/code improvement here.

**Balanced test.** Run `budget_scorecard --balanced-through 512` with the four d768 continuations from 384 and use only the three completed widths d768, d1024, d2048. Same four training arms on each width, initial calibration through 128 and scoring at 256 and 512. This retrospective test includes the d2048 prospective predictions.

| Quantity | Trials | Target | Hold | Inverse root | Log | Increment | Blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Level | 12 | 256 | .000864 | .000527 | .000501 | | |
| Level | 12 | 512 | .001602 | .000989 | .000773 | | |
| Level with donor | 8 | 256 | .001198 | .000607 | .000654 | .000618 | .000576 |
| Level with donor | 8 | 512 | .001902 | .000935 | .001011 | .000547 | .000729 |
| Contrast with donor | 6 | 256 | .000662 | .000874 | .001086 | .000422 | .000507 |
| Contrast with donor | 6 | 512 | .000375 | .000600 | .000974 | .000449 | .000488 |

The 512 MAE reduction of .001355 [.000645, .001580] supports transferring the nearest smaller rung's **change** over the same training interval, starting with the larger rung's own level. For between-recipe differences, the 512 error change from transfer vs holding was +.000074 [−.000262, .000520]. The level forecast has much stronger evidence than the ranking forecast. These intervals measure sensitivity to the shared documents. Twelve runs are correlated through parents, dose points and evaluation examples.

**Precision retest.** At d768 and d1024 the revised product matches the independent calculation on both 65K documents within .000006 bits, and changes to unseen tokens shift the correction by at most .00000051 bits at earlier predictors. On one H100 the median corrected batch on these examples took .321s vs .127s native at d768 and .460s vs .255s at d1024. No correction affects the native results in either table.

**Record recovery.** These tables were prepared at 14:46. A write interruption prevented their publication. The more recent 15:18 results also examine mismatched donors. The 4× d2048 rate control and longer continuation await release of the GB200 slice. Neither had launched at 14:46.

### 2026-12-23 17:45 UTC - Late forecast checks and d2048 long horizons

`schedule_end --verify d1024` now includes the 1,429-update scores from the first shuffle. At the end of training the d1024 gain levels were .032213, .032858, .032994, .033497 in the same order as before. The d768 increment gave MAE .000269 versus .000281 holding, .000448 anchored log, .000907 inverse root and .000680 log. In contrast to the large early effect, there is little evidence that transfer helps on this plateau. On contrasts, inverse root MAE was .000097 and holding .000569. Under the earlier inference ramp on the growing arm, the actual **two-shuffle** comparison (4× vs 16× growing) gave G4 .032221→.033690, +.001469 [.000480, .002428]. Full improved .001956 [.000980, .002914], short improved .000488, and the shuffle interaction on gain was .000210 [−.000637, .001063]. D1536 standard 4× reached .03078 at 512 vs .03059 inverse-root and .02970 held from 128. This is an intermediate check with the later 1,024 endpoint already observed.

For direct d2048 65K, the 128-origin estimates from the staged d2048 increment are .032752 and .032780 at 1,024 and 2,048 (short .543817/.542326, full .511065/.509546). Use `analysis.matched_draws` for book/code at 4K, averaging equally across sources, and add staged at target minus staged at 128 to direct at 128. The inverse-root predictions are .03337/.03402, log .04498/.04975, hold .02864. For tool arguments use `agent_budget --staged-donor` as a separate, deliberately cross-recipe comparison on the earlier ramp, with exact donor and target run IDs.

### 2026-12-23 17:47 UTC - Action factorial and 256-update handoff

Using the same d2048 512-update arms on long action continuations (the original 65K OpenHands panel), compare 4× standard, 4× growing with earlier inference, 16× standard, and 16× growing with earlier inference. G4 was .153432 / .157981 / .152389 / .158619 and full BPB .613126 / .607815 / .613999 / .607491. The 4× attention change alone improved G4 by .004549 [.002767, .006287], reduced full loss by .005311 [.003455, .007128] and reduced 4K by .000762. For the joint change the corresponding numbers are .005187 [.003060, .007222], .005635 [.003660, .007509], and .000447. The 16× sampling change alone increased 16K loss by .001496 and reduced G4 by .001043 [−.002672, .000639]. The attention recipe explains most of the action effect. These targets differ from the tool arguments used by `agent_budget`.

On the d768 parent after 256 updates of 16K, scores at 8/32/64 updates of 65K predict G4 at 128 of .02648/.03006 holding, .02635/.03026 inverse root, .02704/.03069 log (4× standard / 16× growing). At 256 and 512 use the curve through 128. The 256-update handoff ends later on the same decay than direct 65K. Compare their outcomes at equal total tokens.

### 2026-12-23 17:49 UTC - Select a 262K interpolation and predict d1536

[Interpolation](https://github.com/marin-community/marin-logbooks/commit/744a950cc21286b6c8466f59773f4cd5e6846489) on d768 standard 95 gives the following BPB changes from the published 65K parent at its own settings. Keep the pilot's standard 262K attention fixed for all blends. Use `interpolate --scope all --fraction .75` for the selected setting. Blend master parameters once in FP32 before BF16 inference. No extra forward pass is needed.

| Fraction and scope | Δ4K | Δ64K | Δfull | ΔG64 |
| --- | ---: | ---: | ---: | ---: |
| 50% all | −.001005 | −.000628 | −.005669 | +.005041 |
| 75% all | −.000474 | −.000781 | −.006621 | +.005841 |
| 100% attention only | +.000671 | +.000102 | −.002587 | +.002690 |
| Original, 100% all | +.000347 | +.000095 | −.006808 | +.006903 |

Freeze 75% for the other 72 titles and d1024 at 254. This choice costs .000187 full vs the original on the 24 while reducing 4K loss by .000821. For d1536 4×, 4/8/16 updates imply a 32-update G64 forecast of .00214 held, .00369 inverse root, .00494 log and .00388 d1024 increment.

### 2026-12-23 17:50 UTC - Correct the parent label and add a local saturation test

**Parent label.** In 17:42 and 17:49 the description “at its own settings” for d768 `65pub` was wrong. Both panels use the published **65K weights at the standard 262K attention** (QK 1.66 and log scaling 65536/.1/2), exactly as in the launch table. This holds inference fixed across the standard pilot, parent and blends. The gain numbers and selection remain unchanged. The actual 65K setting (`65`) yields −.000210 G64 on 24 titles, vs .002978 for `65pub` and .004968 for `65l200`. For 75% relative to the unadjusted parent, ΔG64 +.009029 and Δfull −.009810. The 4K and 64K differences are unchanged. At d2048 `inherit` really does keep the staged model's settings. Keep the 262K weight comparisons for d512 through d1536 relative to `65pub`.

**Forecast variant.** With a plateau, fitting all early checkpoints can bias the intercept. At origin b anchor at the actual gain there, and the observed gain at a, the earlier checkpoint nearest b/4 in log update count. Let U(t) be summed learning rate in this phase, normalized to peak. Predict at t as G(b) + (G(b) − G(a)) × (1 − sqrt(U(b)/U(t))) / (sqrt(U(b)/U(a)) − 1). Use the same calculation for both losses. Test against raw updates U(t)=t, all-prefix inverse root, and holding. Only the anchor effects are expected to be large on short runs. For direct d2048 use 128/384 and 128/512 for 1,024, 2,048 and 4,096. Using rounded values the first forecast sequence is .03392/.03476/.03535. For 262K use 8/32 as anchors for 64/128/256 and the endpoint if available on d1536 and d2048. Compare results at fixed origins first. At 65K staged d2048 from 128/512 the 2,048 level was already seen and helped motivate this rule. Treat that as calibration.

### 2026-12-23 17:52 UTC - Direct 512 verification at d2048 and the 1,024 and 2,048 forecasts

At d2048, 512 direct updates on 65K examples reached G4 .032493, short .543396 and full .510903. From 128, inverse root .03244 missed gain by −.00005 and the d1024 increment .03203 by −.00046. Both improve over holding .02864. Paired reductions in absolute error vs holding were .00380 [.00146, .00441] and .00339 [.00168, .00433]. The inverse-root short/full errors were +.00090/+.00095, the d1024 increment errors −.00213/−.00167. Retain both component losses.

| Direct endpoint | Hold | Inverse root | Log | Staged d2048 change | Short via staged | Full via staged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | .032493 | .03332 | .03795 | .033818 | .543808 | .509991 |
| 2,048 | .032493 | .03397 | .04141 | .033845 | .542317 | .508472 |

These start at 512 with all seven saves (8, 32, 64, 128, 256, 384, 512). The staged forecasts transfer the change from the same width starting 2,048 optimizer updates later. In addition to each raw error, compare jointly resampled absolute errors with holding, at fixed origin.

At d1024, direct 512 minus the 128 + 384 handoff measured +.000373 G [−.000487, .001235], −.000662 short and −.001036 full, vs the frozen .000759, −.001506 and −.002265. The difference in gain is still unresolved.

### 2026-12-23 17:57 UTC - A short-loss fix at one width and its failure to transfer

At d768 the 75% interpolation improved G64 over the fixed-attention parent by .004373 [.003478, .005321] on the other 72 titles. Full BPB fell .005706 [.004672, .006760], 64K fell .001333 and 4K fell .000324. This retains 94% of the original increase in G64 and clears the short-loss rule. At d1024 the original 254-update 4× endpoint improved full by .018308 and G64 by .017188 on 24 titles but cost .001890 at 4K. The same 75% interpolation still costs .001317 at 4K, with ΔG64 +.015238 [.012341, .018054] and Δfull −.016380. It fails at this width. Try 25% and 50% at d1024 as an explicit second round, using the same selection rule. Check the selection and the original 75% on the 72. Do not count this as another blind test of the transfer.

The 256-update d768 handoff yielded .02590/.03084 G4 on the next 128 updates at 65K. At 256 and 512, inverse root predicts .02640/.03078 and .02658/.03095, log .02705/.03144 and .02773/.03209. At d1536 and 262K, the 4× 32-update value .00523 exceeds the .00388 d1024 increment forecast and .00369 inverse root. From 32, the respective 64 and 128 forecasts are .00592/.01003 and .00590/.00682. Log predicts .00788/.01063. Compare `exposure` from this same 32-update origin and report the comparison with no further fitting. For d1536 16× against 4× at 65K forecast from the first 128 updates of the new 16× continuation before evaluating its later checkpoints.

The retry of the d1536 16× 65K continuation launched at 17:54 UTC. Of the 17 original interrupted submissions the remaining two are d2048 4× controls, scheduled after the current GB200 training segment.

### 2026-12-23 17:58 UTC - Keep balancing biases fixed during extension

One mechanism for short losses to increase is the change in routing when document length and sources change. Grug applies a separate update from router balancing quantiles even when the learning rate on the router and experts is reduced. In the direct d768 65K 16× growing trial, change just `--router-bias frozen`, using the built-in Grug mode. Keep the restored quantiles, train the other weights normally and still update the router weights. Use the original shuffle and rate schedule for 128 updates (8, 32, 64, 128). Compare with the existing direct run at its training attention. Monitor losses and any available capacity diagnostics. Check G4 and G16 and all shorter losses. Seek at least .0005 full BPB improvement with positive changes in both gains and no shorter-window increase over .0005. If successful, transfer unchanged to d1024. Otherwise consider it for retention only if short BPB falls by at least .001 with no full or gain cost above .0005.

On d1536 16× standard the 128-update G4 was .03014. At 1,024 the inverse-root forecast is .03133, log .03469, vs .03014 holding. The corresponding difference from 4× at the same dose is .00047/.00041/.00044 using only both models' first 128 updates. The 4× result .03156 at 1,024 is already known.

### 2026-12-23 18:01 UTC - Register forecasts in three domains

Run [exposure](https://github.com/marin-community/marin-logbooks/commit/e4b6c372666f21dc8b381e93bd5130885c95c670) on the predeclared origins. At 65K use all direct saves from 8 through the origin, at 262K all standard from 4. Numbers below use the same order as the target column.

| Series and origin | Targets | Hold G | Step anchors | Rate anchors | All-prefix inverse root |
| --- | --- | ---: | --- | --- | --- |
| d1536 262K at 32 | 64/128/256/754 | .005228 | .006783/.007882/.008660/.009443 | .006781/.007879/.008652/.009425 | .005902/.006817/.007464/.008116 |
| d2048 65K at 384 | 1,024/2,048/4,096 | .032094 | .033922/.034767/.035365 | .033920/.034763/.035356 | .033289/.033940/.034401 |
| d2048 65K at 512 | 1,024/2,048/4,096 | .032493 | .033621/.034419/.034983 | .033620/.034415/.034975 | .033321/.033974/.034435 |

The difference between rate and step is tiny. The meaningful comparison is anchoring on two recent saves vs fitting to the entire prefix. For d1536 262K the origin is 32 updates, with anchor at 8. Rate predictions for full are .840830/.839740/.838972/.838204. At d2048 65K from 512 the full predictions are .509587/.508659/.508006.

For `agent_budget` on d2048 direct growing, the 128/256/512 series predicts tool-argument BPB at 1,024 as follows. Use the `--staged-donor` option for the predeclared cross-policy increment. All 495 public dev trajectories are included.

| Predicted BPB | Hold | Inverse root | Log | Staged increment |
| --- | ---: | ---: | ---: | ---: |
| G4 | .053880 | .054112 | .054292 | .053929 |
| Full | .127403 | .126412 | .125805 | .127076 |
| 4K | .181283 | .180525 | .180096 | .181005 |

D1024 at 262K and 254 updates reached .00555/.00692 G64. Inverse root (.00631/.00630) improved on holding only for the first. The 16× growing pilot also exceeded the 4K guard, by .001321 beyond the .0005 limit. Both pilots improved full loss. D768 frozen biases launched with [train29](https://github.com/marin-community/marin-logbooks/commit/f3deac1856a401d6a80afd7c15ea7bfe01624dcc).

### 2026-12-23 18:03 UTC - Learn long-only corrections inside the attention blocks

A separate follow-up freezes the d768 direct 16× growing weights at 128 updates. Train a vector per global layer multiplying the projected, gated attention output. Add the correction with a factor of clip(log₄(visible keys / 16384), 0, 1). This gives zero change at ≤16K keys by construction. Use the earlier 512 intact, overlap-screened Harrier rows (SHA-256 b90923354d7b793bf12d8612bf41c593a73b369c7d996c7da2c5fe062dfd9502), one row per Adam update, next-token loss only after 16K. The full archive adds roughly eight ordinary updates' worth of tokens. Compare against the unchanged 128-update base. Use the ordinary 256 checkpoint as a longer-training comparison with a different token count.

Run `fit_global train --rate .003 --save 0 1 --smoke` for one H100 memory and parity check. Then test rates .003 and .01 with saves at 0, 32, 128, 512. Select by full BPB on book/code with 4K/16K preservation, positive G4 and G16 changes and ≤.0005 regression at 32K. Advance if full improves by ≥.0005, test on the 72 books and packages and transfer to d1024. Use QK 1.48 and 16384/.20/1 throughout. No per-document adaptation at inference.

### 2026-12-23 18:04 UTC - Lock the last width-matched direct forecast

At 768 d1024 direct training reached .031219/.03370, vs the earlier d768-based .03018/.03133. For d2048 the realized direct d1024 128→768 change predicts G4 .03379, short .54164 and full .50785. The inverse root predicts .03302/.54425/.51123, log .04300/.54321/.50021, holding .02864/.54404/.51540.

At d1024 262K, 25% and 50% interpolation had 4K costs −.000144 and +.000667. Only 25% passes the relative-loss rule. Its G64 change vs `65pub` is +.006471 but **absolute G64 remains negative** at −.005163 and full loss .979542 exceeds the unadjusted parent's .975617. Evaluate it on 72 as planned but keep searching for an operating point with positive absolute G64. Report both baselines. On 24 the parent in its original 65K setting beats the changed attention by .011203 full on d1024 but loses by .025736 at d1536. The response to attention scaling varies sharply across widths.

### 2026-12-23 18:16 UTC - Test whether the long view can learn when to defer

In the direct d768 65K 16× growing arm, add an auxiliary 4K view. Within each row use a reproducible draw from prefix tokens to choose an eligible late endpoint with >16K context in a single document. Predict the last 64 labels in this short view. At the same positions use the full model's original hidden states. Compare three modes, all with the original full-row loss and auxiliary short-view CE.

* `--distill ce` adds just the supervised short loss.
* `--distill constant` also adds KL(short || full) weighted by ⅓, detaching the teacher.
* `--distill adaptive` uses the prior short probability ⅓ and updates the weight using only the earlier scored labels. Evidence is log p(full) minus log p(short), discounted by .25 on entry and multiplied by 15/16 for each further prediction. The resulting gate and the short teacher are detached.

Use the same handoff, shuffle, optimizer, learning rate and 8/32/64/128 saves as the router test with router updates enabled. CP1. The coefficient on the auxiliary mean is .05 × sqrt(64/65536) = .0015625. This holds the gradient scale down on the sparse term. A row with no eligible target contributes zero. The auxiliary pass adds 6.25% model tokens plus projections and communication. Count its cost. Keep the original branch's routing statistics and quantile-bias update.

Start with adaptive to test the training path, then CE and constant. Compare against baseline and both controls. Advance on ≥.0005 lower full BPB with positive G4 and G16 changes, and costs at all 4K–32K windows ≤.0005. Use d1024 and an exchanged-prefix test on a successful arm. Evaluate on the same 79 documents at training attention. The separate global output experiment uses its own fixed sample from the same Harrier pool. No prompts from the evaluation set are added to training.

### 2026-12-23 18:26 UTC - Long-book replication, handoff and two targeted interventions

**262K.** The d1536 4× result at 64 is .008876 G64. All the forecasts from 32 were low, including hold .005228, all-prefix inverse root .005902, d1024 transfer .00592, rate anchor .006781 and log .00788. At 128 observed .008599 vs the respective .005228/.006817/.01003/.007879/.01063. The equal mix of inverse root and increment gives .00842, reducing absolute error by between .00014 and .00413 on paired title resamples. From `65pub`, full loss falls .012675 [.009710, .015983] while 4K and 64K increase .001663 and .001426.

The 72-title replication reverses the outcome of the d1024 24-title screen. Use the same `paired_effect` comparison, 4K and 64K caps, book only. The table reports BPB.

| d1024 on 72 | 4K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: |
| 65K parent, original inference | .943789 | .919498 | .921373 | −.001875 |
| 65K parent, 262K inference | .943789 | .919498 | .929028 | −.009530 |
| 254 updates, 4× | .945018 | .919941 | .914869 | .005072 |
| 75% interpolation | .944024 | .919543 | .916345 | .003198 |

At 75% the changes from fixed attention are +.012728 G64 [.011338, .014163], −.012683 full [−.014006, −.011404], +.000235 at 4K and +.000045 at 64K. Compared with the original parent the improvement in G64 is .005073 [.001425, .009097] and in full BPB .005028 [.001408, .009096]. At d768 on 72, switching to this same reference gives +.007503 [.003542, .012000] G64 and −.008836 full for its 75% model. The d1024 second-round winner at 25% has negative G64 (−.004307) and costs .001670 full relative to the original parent. Drop it. Carry the d768 choice of 75% unchanged to d1536 4× at 128, 256 and the endpoint. Check original and fixed-attention baselines and released 262K weights. Score the two panels separately. Report 4K and 64K costs, including any over .0005.

**65K.** At d2048 the direct arm gave .03309 G4 at 768 with .54356 short and .51047 full. The d1024 forecast from 128 errs by +.00070, −.00192 and −.00262 respectively. The reduction in absolute error on gain relative to holding was between .00100 and .00544. Inverse root predicted .03302. At d1536 the 16× standard continuation at 256 gave .03103 vs .03069 inverse root and .03014 held. The 16× minus 4× difference .00104 exceeds the prediction .00048, but its error difference from holding includes zero.

At d768 after 256 updates at 16K then 256/512 at 65K, standard 4× reached G4 .02710/.02863 and growing 16× .03185/.03256. The log predictions at 512 (.02773/.03209) were closer than inverse root (.02658/.03095). With matched total updates the growing direct advantage at 512/768 total is +.000661 [−.000461, .001797] / +.000438 [−.000461, .001372]. The 4K/full differences are −.002198/−.002859 and −.000164/−.000602. At d1024 and 768 total the same contrast gives +.001178 [.000375, .002000] G4 but +.000694 short and −.000485 [−.001770, .000823] full. The standard contrast gives +.000963 [−.000161, .002050] with short/full +.001021/+.000059. Both miss the short-loss rule.

**Interventions at d768.** The 18:03 attention corrections matched the unmodified model exactly on all 316 control rows at zero steps and all 158 protected rows at every save. At 32/128/512 the changes in full BPB are −.000053/−.000133/+.000041 at .003 and −.000139/−.000097/+.000055 at .01. No change clears .0005. Stop.

The 17:58 frozen balancing biases at 128 gave −.000713 full [−.001623, .000168] and −.000572/−.000420/−.000192/−.000952 at 4/8/16/32K. G4 changed by +.000141 [−.000608, .000919] and G16 by +.000521 [−.000279, .001295]. This meets the point-estimate screen. Test the same intervention at d1024 before drawing a conclusion. The sign of the G4 difference changed from 64 to 128. W&B was offline. The launch has no external live routing dashboard.

### 2026-12-23 18:32 UTC - Compare forecasts at 1,024 and freeze the rolling forecasts

Direct d2048 on 79 book/code documents measured G4 .034477, 4K .543723 and full .509246 at 1,024. With only the first 128 updates, .03337 by inverse root beats .02864 holding and .04498 log. The reductions in absolute error vs holding are between .00365 and .00556 for gain and .00369 and .00537 for full. Log is worse than holding on both. From 512:

| Forecast | G4 | 4K | Full |
| --- | ---: | ---: | ---: |
| Hold | .032493 | .543396 | .510903 |
| Staged increment | .033818 | .543808 | .509991 |
| Local rate anchor | .033620 | .543207 | .509587 |
| All-prefix inverse root | .033321 | .543892 | .510570 |

Staged transfer reduces gain error by .001324 [.000291, .002336]. The reduction in full error is .000912 [−.000045, .001867]. From 384 the rate forecast was .033920, close to the step forecast .033922. Compare the fixed earlier forecasts first at 2,048 and 4,096. At the new origin of 1,024 the rate rule anchors at 256. These are the prospective G4 forecasts using all checkpoints from 8 through 1,024 for the all-prefix fit.

| Target updates | Rate anchors | All-prefix inverse root | Rate forecast full |
| ---: | ---: | ---: | ---: |
| 1,466 | .035091 | .033919 | .508537 |
| 1,536 | .035163 | .033963 | .508453 |
| 1,594 | .035219 | .033997 | .508389 |
| 1,850 | .035434 | .034127 | .508141 |
| 2,048 | .035572 | .034210 | .507982 |
| 2,176 | .035650 | .034258 | .507891 |
| 2,304 | .035722 | .034302 | .507808 |
| 2,362 | .035753 | .034321 | .507772 |
| 2,560 | .035850 | .034379 | .507660 |
| 3,072 | .036055 | .034504 | .507423 |
| 3,386 | .036157 | .034566 | .507306 |
| 3,584 | .036214 | .034601 | .507240 |
| 4,096 | .036342 | .034679 | .507092 |

At d1024 and 768 total steps, direct growing beats 128 + 640 by .000818 G4 [.000055, .001586] vs the d768 prediction .000289. Δfull −.000074 [−.001235, .001036] and Δ4K +.000744 miss the retention criterion. The extra gain comes largely from worse short prediction.

On the 495 dev trajectories, d2048 direct at 1,024 achieved .054394 G4 and .126788 full. The changes from 512 are +.000514 [.000402, .000666] and −.000616 [−.000814, −.000505]. For gain, log is best of the 18:01 forecasts. Its absolute error reduction vs holding was .000412 [.000338, .000541]. The staged increment gave only .000049 [−.000046, .000202]. For full loss the staged change was best, reducing absolute error .000328 [.000234, .000463], while log increased error by .000368. Keep the component checks.

**Tracking.** The [first paired-view pilot](https://github.com/marin-community/marin-logbooks/commit/90a3d19514bf85a39eb32d6c8b4e52eac8f19d7a) emits the component scalars from the compiled step. The trainer's tracker filter omits them. The constant-weight control adds host-side logging of these aggregate diagnostics. The loss function and update are unchanged. Validate the added metrics on the control before comparing auxiliary losses.

### 2026-12-23 18:33 UTC - The smaller-width change is unreliable on tool arguments

On public dev use `agent_budget` for d768→1024 and d1024→2048 at 128→256 and 256→512 with 4× standard and 16× growing plus earlier inference. For each target take the prior target score and either hold it or add the change of the adjacent smaller width over the same interval. Use the eight absolute errors with equal weights. For uncertainty, run `agent_report.paired_repositories` on all 18 files with the same draws, recomputing the eight errors on each draw before averaging. These are correlated checkpoints on a shared evaluation set.

| Caps and cohort | Hold MAE | Increment MAE | 95% interval for extra MAE from transfer |
| --- | ---: | ---: | ---: |
| G4, all 16,386 calls in 66 repos | .000111 | .000220 | +.000067 to +.000172 |
| 65K loss, all | .000572 | .000934 | +.000333 to +.000413 |
| G4, 8,964 calls starting past 16K in 59 repos | .000140 | .000227 | +.000057 to +.000164 |
| 65K loss, past 16K | .000523 | .000745 | +.000166 to +.000266 |

At the four 512-update forecasts alone, the two local points permit fitting a slope. Log and inverse root give G4 MAE .000071 and .000088 vs .000128 held. Neither difference excludes zero. For full loss the 50/50 mix of inverse root and transfer does better (.000502 vs .000742, improvement .000130–.000312). Use holding as the primary comparator whenever transferring the book/code rule. The public dev horizon and short baseline differ from those of OpenHands actions.

The [launch ledger](launches.md) now maps all 1,205 attempts through the first two paired-view scores to 62 clean revisions and 21 input panels, including failed attempts and CPU checks. Running states are at the time of observation. No one trial is an independent training replicate by virtue of having multiple scoring jobs.

### 2026-12-23 18:37 UTC - Check forecast selection and a 262K adjustment

**Forecast selection.** Run `forecast_risk` on the archived 65K panel with `--design standard` (4×), then `factorial` (four arms omitting d1536), and `pair` (4× and 16× through the common available budget). Compare holding, increment from the next smaller available rung, inverse-root fit to all available prefix saves, an equal blend of increment and inverse root, and an equal blend of those two and holding. Choose among the five using only errors on smaller rungs for doublings ending at or before the current origin. Recompute the selector on the same document draws and when omitting an entire target width. Report gain, full and short risks for one and two doublings separately. This is a retrospective check on a small set of related trajectories.

**Long books.** After 256 d1536 4× updates, G64 is .009225, 64K loss .846501 and full .837276. At 32 the rate anchor predicted .008652/.847624/.838972. Holding missed the gain by .003997, all-prefix inverse root by .00176, and log by .00414. The 75% interpolation effect on 24 is as follows, always relative to the same parent weights at standard 262K attention.

| d1536 on 24 | G64 | ΔG64 | Δfull | Δ4K | Δ64K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 75% at 128 | .006064 | .011567 | −.011673 | +.000397 | −.000107 |
| 75% at 256 | .007478 | .012981 | −.012533 | +.000728 | +.000447 |
| 100% at 256 | .009225 | .014727 | −.013701 | +.001312 | +.001026 |
| Release | .011032 | .016534 | −.013792 | +.002458 | +.002742 |

Only the 128-step blend clears the short-loss screen among these four. The 72-title comparison is still pending. At 65K the first two d768 adaptive checks at 8 and 32 differed in full by +.000165 and +.000071 with both intervals spanning zero. The d1024 handoff comparison at 768 in the previous entry persists with earlier inference (ΔG4 +.000880, Δ4K +.000744, Δfull −.000136).

**One-pass attention test.** On 24 books using the 75% d768 4× 95-update model, keep QK 1.66 and compare log scaling with floor 65,536, alpha .10 and power 2 (current), power 1 with alpha .10, .15 or .20, and power 1 with an earlier floor 32,768 and alpha .10. This last option can affect 64K scores. Choose lowest full BPB among settings with positive G64, lower full than the parent and ≤.0005 regression at 4K and 64K. Include the current configuration in selection. Require .0005 improvement in full vs current before advancing a change. Check the same choice on the other 72 books at d768 and on d1024 at 254. Report failures. Use the public 65K parent at fixed standard 262K attention as the retention reference.

### 2026-12-23 18:45 UTC - Forecast risk when changing the donor

[Replay method](https://github.com/marin-community/marin-logbooks/commit/5826b5a4d14db86c70eee1af23b8d582788ac40f). Use all 79 original documents. `forecast_risk --root scratch/scores --corpus PANEL --design DESIGN --metric METRIC`. Pair uses `--through 256` here. One doubling covers 128→256 and 256→512 where available. Two covers 128→512. The blend is the average of the next smaller model's increment forecast and the all-prefix inverse root. The last column is the change in MAE vs holding for the blend on paired document draws.

| Design | Doublings | Hold | Increment | Inverse root | Blend | Shrink | Selected | Blend minus hold, 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4×, all widths | 1 | .000738 | .000307 | .000296 | .000223 | .000356 | .000243 | −.000629 to −.000130 |
| 4×, all widths | 2 | .001477 | .000615 | .000394 | .000442 | .000712 | .000560 | −.001381 to −.000406 |
| Four arms, skip d1536 | 1 | .000951 | .000481 | .000655 | .000460 | .000614 | .000460 | −.000567 to −.000233 |
| Four arms, skip d1536 | 2 | .001902 | .000547 | .000935 | .000729 | .001120 | .000729 | −.001391 to −.000758 |
| 4× and 16×, all widths to 256 | 1 | .000813 | .000388 | .000294 | .000289 | .000431 | .000289 | −.000707 to −.000128 |

On 4×, dropping each of d1024, d1536 and d2048 in turn and rebuilding the ladder gives one-doubling blend MAE .000139/.000210/.000218 vs .000708/.000838/.000669 held. The direction is stable on these few runs. Automatic choice by earlier errors did little for gain here. For full BPB the four-arm one-doubling selector missed by .001047 vs .000507 for increment and .001294 for hold. Avoid declaring the gain winner a universal predictor of the absolute losses. The designs overlap. The d2048 runs use a controlled 16K handoff with a different remaining optimizer schedule from the smaller models.

**262K, 72 titles.** At d1536 and 128, 75% of the parameter change gives G64 .000422 vs −.008514 for fixed-attention parent, +.008936 [.007521, .010395]. Full BPB falls by .009659 [.008188, .011221]. Against original attention the change in gain is +.024208 [.016496, .034330]. The apparent recovery mostly fixes a parent that extrapolates poorly. Absolute gain is still close to zero. Changes at 4/16/32/64/128K are +.000397/+.000021/−.000211/−.000723/−.002773. Unblended at 128 and the released model have higher gain and miss the 4K guard by .000550 and .000819, respectively. At d1024 the 75% blend meets the preregistered 4K and 64K rule here, but incurs +.000565 at 16K. At d768 all shorter cap changes are favorable.

**Two new checks.** Add Qwen3.5-35B-A3B-Base as a secondary MoE reference on 262K books. Use the same revision as at 65K. Begin with 24, then use the 72 with the same cap definitions as the 2B comparison. Measure the long vs 64K effect separately.

Test `prompt_newton` on the d768 16× growing 512-update checkpoint at earlier inference, 79 book/code targets, caps 4/16/32K and full. Split each of the two fixed logit corrections by sign. At each cap use the last 512 prompt predictions as labels and estimate the corrections from the earlier prompt. Start each coefficient at .25. Take a single regularized Newton step with ridge 64 or 256 and clip each coefficient to [0, .5]. Rebuild the features with the full available prompt and freeze the coefficients before scoring the continuation. Use the same causal mixture of two views, applying calibration independently at every cap. All arms reuse transformer states. Calibration adds vocabulary projections and reductions. Compare with the attached fixed controls and verify external parity. Select by lowest full BPB subject to improvement of ≥.0005, positive ΔG4 and ΔG16 and each shorter increase ≤.0005. On success retest the selected ridge at d1024 and d2048 with priors .25 and .125, respectively, and on the 72-document panel. Keep these comparisons separate from the cost of changing training.

### 2026-12-23 18:47 UTC - Select earlier attention on long books

On the 24 d768 books the 75% reference at 95 updates has full BPB 1.097039 and G64 .008819. At alpha .10/.15/.20 on power 1 with the 65,536 floor, full improved by .000642/.001418/.000498. Moving the floor to 32,768 with alpha .10 gives the largest point reduction .001469 [−.000073, .003029]. It also improves 64K loss by .001186 so the incremental gain is only .000283. Choose this earlier floor under the 18:37 criterion, without claiming superiority over the 65,536/.15 option. The 4K loss matches exactly here. Use `--qk 1.66 --log-scale 32768 .10 1` on d768 72, d1024 24 and 72. Secondary check on the same panels for 65536/.15/1, the best G64 estimate. Keep 32768/.10/1 as the nominated choice. Inspect every available cap for side effects.

At d768 the 128-update adaptive distillation arm gave Δfull −.000081 [−.000341, .000171], ΔG4 +.000101 [−.000233, .000435] and ΔG16 +.000127 [−.000228, .000466]. This misses the threshold. Its final tracker record at global step 11,547 gives combined loss 1.346347 and main loss 1.344957. The extra loss divided by .0015625 is .88959. There is no split by CE and KL for this launch. The host-side logging change passed 56 focused distillation and launcher tests.

For the next out-of-sample check, forecast d1536 standard 16× at 512 and 1,024 from its first 256 using d1024, and d2048 standard 4× at 1,024 from 512 using d1536. Use the blend specified at 18:37, the two separate predictors, and hold. These are later measurements of the same width families used to design the test. Predict each component loss independently with the same linear rules.

### 2026-12-23 18:49 UTC - Resolve the donor's earlier restart

For d1536 16× standard use d1024 as donor and 8/32/64/128/256 as the calibration sequence at the target. The d1536 512-update job was running when the method was specified. The target score was withheld from the fit. Evaluate it next.

| Target | Hold G4 | Transfer | Inverse root | Blend | Blend 4K | Blend full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | .031030 | .031647 | .031204 | .031426 | .587365 | .555940 |
| 1,024 | .031030 | .032722 | .031474 | .032098 | .587287 | .555189 |

For the d2048 4× prediction, the smaller model already continued from its 128 pilot before the start of the interval. Extend `horizon --donor NAME PARENT128 START512 --donor-end NAME END1024 --resume CHILD PARENT` to verify both segments and only use START512 and END1024 when estimating the donor change. Include the same 8/32/64/128/256/512 saves on the target as in the replay. Seventeen forecast and replay tests pass.

### 2026-12-23 18:52 UTC - Plateau at d1536 and the d2048 transfer

**D1536 16×.** At 512, G4 .031091 (4K .587675, full .556584) was only .000061 above update 256. The blend from 256 misses by +.000335 vs +.000113 for inverse root, +.000556 for increment and +.001607 for log. Compared with holding, the paired error difference interval is [−.000487, .000682] for blend. The earlier inverse root from 128 forecast .03106. Keep all origins. The 18:47 comparison was specified while the 512 score was being retrieved. It is a withheld-input check, weaker evidence than a forecast published before the training step. From 512 to 1,024, hold/transfer/inverse root/blend are .031091/.032166/.031436/.031801. Blend predicts .587626 short and .555825 full.

**D2048 standard 4×.** From 512 to 1,024, the corresponding G4 forecasts are .033698/.034479/.033660/.034070 with d1536 as donor. Blend predicts .542661 short and .508591 full. The earlier log and slope baselines remain in the analysis. Use [horizon](https://github.com/marin-community/marin-logbooks/commit/8c13e04e42e0adf0b4c581c443d6793ca909c98a) as above.

**GPU checks.** At 16K a batch of one exposed a JAX sharding mismatch in `prompt_newton`. Selecting one position replicated its index on a singleton batch. Explicitly reshard it onto the batch axes before computing calibration statistics. The new single-document test reproduced the error. With the fix, all 12 calibration tests pass on a single CPU device. Retry as attempt b. The Qwen 35B MoE at 262K encountered the 32-bit element limit in PyTorch depthwise convolution. Test an exact bounded-size calculation with the same weights before repeating it.

### 2026-12-23 19:00 UTC - Allocate the first 65K compute directly

At the estimated FLOPs of 2,048 steps of 16K then 128 steps of 65K, the direct d2048 growing 16× recipe at 1,466 steps gives G4 .034587 vs .031269. The gain difference is +.003318 [.002280, .004439]. Full BPB falls .003630 [.002378, .004900], 4K falls .000312 and 8/16/32K fall .001000/.000976/.001782. This is a comparison with a very short final stage. Check the later budgets before making a schedule recommendation. The rate predictor from 1,024 forecast .035091 gain and .508537 full vs .034587 and .508796 measured. Holding wins for gain and loses for full.

**Freeze ridge 64.** On d768 at 512, fitting both views reduces full loss by .001981 [.001490, .002514] relative to the fixed correction. It improves 4/16/32K by .000847/.000826/.001304. ΔG4 +.001134 [.000588, .001711], ΔG16 +.001155 [.000751, .001576]. Ridge 256 gives smaller improvements .000899 full and .000483 G4. Book and code separately favor 64. Mean full coefficients .318/.254/.380/.246, with the largest change for positive conditional evidence.

The [retry](https://github.com/marin-community/marin-logbooks/commit/a120be4d12b3ff907205c99ac15dfd102c640199) matches older native token losses exactly. The separate fixed-correction run **fails bitwise equality**. Aligned across all 316 rows, the largest difference is below 7.8e−7 bits per corrected token. For each of the six arms at each cap, the signed difference pooled by byte is within 2.1e−10. Compare to attached controls using the same probability tables. Keep the strict diagnostic unchanged.

Use `newton_report --scores FILE --corpus PANEL --coefficient C` on 79 at d1024 and d2048 update 512, then on the same 72 and separate agents as at 16:03 (d768 at 534, d1024 second shuffle at 1,429 and d2048 at 512). Use C=.25 below d2048 and .125 at d2048. Compare against each matched fixed policy using the same caps and their own calibrated short predictions.

### 2026-12-23 19:01 UTC - Test receiver capacity in extension training

At 128 on d768, auxiliary short CE gives Δfull +.000074 and constant KL +.000171 vs regular training. Adaptive vs constant gives Δfull −.000252 [−.000478, −.000027], ΔG4 +.000353 [.000084, .000629]. Against auxiliary CE alone, Δfull −.000155 [−.000389, .000078]. Keep the rejection against the regular-training threshold. Gated KL .1187 and short CE 1.1459 on the final constant batch used 75% of rows. The tracker value .001482 agrees with the .0015625 coefficient and that coverage.

Last-batch assignment drops for adaptive, constant and CE were 9.158%, 9.155%, 9.147%, mainly at the receiver. The frozen-bias runs' last values were 13.969% d768 and 13.552% d1024. These are single batches. At d768 direct 16× growing compare receiver capacity 1.15 (reference) with 1.35 at 128 updates. Keep sender capacity and the rest of the config fixed. On success test 1.50 and repeat at d1024. Check full reduction ≥.0005, G4 and G16 up and no shorter loss increase above .0005. Compare both tokens and padded compute. Record assignment drops and timing.

In the updated 4×/16× replay through 512 on all widths, gain MAE was .000247 blend vs .000711 holding for one doubling and .000424 vs .001422 for two. Paired error reductions [.000180, .000552] and [.000461, .001307]. For full, the respective comparisons are .000441 vs .001003 and .000811 vs .002006.

### 2026-12-23 19:02 UTC - Longer attention checks and MoE comparison

At d768 on 72, 32768/.10/1 improves full by .001540 [.000599, .002498], 64K by .001382 and G64 by .000158 [−.001262, .001606] vs the 75% blend at its original inference. Secondary 65536/.15/1 gives .001503 [.000579, .002445] on both full and G64 and costs .000382 at 128K. At d1024 on 72, the earlier setting improves full by .003595 [.002764, .004384] and G64 by .002266 [.000995, .003530]. The secondary improves both by .003371 [.002507, .004197]. Neither changes 4K or 16K. On the first 24 d1024 titles they improve full by .004954 and .004834 respectively without fixing the 4K cost. Test both at d1536 4× update 256 on 24 and 72. Its 75% model on 72 has G64 .002719, full .820385 and ΔG64 +.011233 [.009546, .012929] vs fixed-attention parent. Changes +.000278/−.000126/−.000196/−.000820/−.003363 at 4/16/32/64/128K. The unblended model gives G64 .004706 but costs .001138 at 4K.

To retry the 35B MoE reference, split long depthwise convolutions into bounded tiles with a three-token left overlap, and process bounded groups of routed tokens after routing. Keep full-sequence attention. Nine offline tests passed, including a tiny model comparison with the untiled network. Run all 24 on four H100s before attempting 72.

Extend the fixed 65K policy to the 262K panel. Pair each of 16/32/64/128K and full individually with the same 4K view wherever the panel includes those windows. Keep the registered priors (.125 on d2048, .25 elsewhere), history guard 0, similarity scale 16, and the causal short probability update unchanged. Use each policy's own 64K loss for G64. First score d1536 unblended standard 4× at 256 and the staged d2048 parent with inherited attention (QK 1.48, 16384/.20/1) on 24. Then check d2048 on the 72 and during 262K extension. Count the extra inference work separately.

### 2026-12-23 19:12 UTC - Second matched compute point, router replication and calibration

The d2048 direct run at 1,594 vs 2,048 + 256 gives .035059 vs .033029 G4, +.002030 [.000895, .003292]. Full drops .001850 [.000546, .003195]. 4/8/16/32K change by +.000180/+.000355/+.000050/−.000399, with all intervals spanning zero. From 1,024 the rate anchors forecast .035219 vs .034477 holding. At the intervening 1,536 check they gave .035163 vs .034591 realized, worse than holding. These are related observations.

At d1024, freezing balancing biases at 128 gives Δfull −.000593 [−.001474, .000257], Δ4/8/16/32K −.000350/−.000661/−.000518/−.000102, ΔG4 +.000243 [−.000553, .001047] and ΔG16 +.000075. Both sizes met the point estimate screen. Both intervals for Δfull span zero. Check the other 26 books, 46 packages and 32 agent examples using the original direct and frozen runs at 128, QK 1.48 and 16384/.20/1. Swap final router biases in both directions to separate the effect at inference from the change during training.

**Prompt calibration.** On the 79 at d1024 the frozen ridge reduces full loss by .000708 [.000440, .000988] vs the fixed correction. A .001077 short improvement makes ΔG4 negative at −.000369 [−.000754, .000008]. At d2048, Δfull −.000234 [−.000354, −.000113], Δ4K −.000198, ΔG4 +.000036 [−.000120, .000181]. On the separate d2048 books, packages and agents the reductions in full are .000123, .000006 and .000064 with all three intervals spanning zero. The d768 agents were an exception with a .003505 full reduction and +.003656 G4. All eight new score tables match their previous uncorrected tokens exactly. The largest pointwise difference between the recomputed fixed corrections is 1.11e−5 bits or less. Keep the comparisons paired within the new job. Use `policy_comparison --joint-newton 64` with the newtonh65 and newtonp65 scores in place of the prior joint inputs. Retain the fixed correction as primary.

**Long books.** At d1536 4× after 256 on the first 24, earlier attention on the 75% blend reduces full loss by .001700 [.000465, .002880] and improves G64 .000332 [−.001703, .002310]. The secondary adjustment raises G64 .000898 [−.000563, .002129]. On the unblended d1536, the two views without correction improve G64 .003723 and full .006749. Adding the .25 correction costs .002661 at 4K. On the d2048 staged 65K parent with inherited attention, the corresponding two-view changes are +.002801 [.001357, .004231] G64 and −.004586 full with exactly unchanged 4K. The .125 correction plus two views gives +.003465 [.002054, .004929] G64 and −.005834 full with Δ4K +.000608. Keep both comparisons. Test earlier 65K attention on the parent as another baseline.

The [launch manifest](launches.md) records 1,267 attempts from 67 snapshots across 21 panels, including failures and the first eight routing replication scores in progress.

### 2026-12-23 19:17 UTC - Separate the post-65K slope and the final routing bias

**Calibration check on 72 books and packages.** Using ridge 64, the paired Δfull / ΔG4 relative to the fixed correction are −.000956 / +.000202 at d768, −.000248 / −.000796 at d1024 and −.000064 / −.000094 at d2048. The d2048 fitted version has G4 .023705 vs Qwen .042983. Stick with the fixed settings.

**Routing.** The gain at 128 from frozen biases did not replicate on these documents. At d768 Δfull +.000435 [−.000430, .001317] and ΔG4 −.000730 [−.001590, .000133]. At d1024 Δfull +.000367 [−.000433, .001212] and ΔG4 +.000144 [−.000516, .000840]. Full on 32 agent tasks moved −.003180 and +.003845. This rules out a general recommendation. As a diagnostic use `bias_transplant` with the regular direct 16× checkpoint as recipient and frozen-bias checkpoint as donor, then reverse. Test a self transplant on the d768 recipient first. Require parity across the 79 original book and code documents. Hold all attention settings at training. Compare the effects of replacing the final bias and changing training.

**Long books.** The 35B MoE reference finished all 24. Full .682416, G64 .017986 vs staged d2048 parent .735509 and .008753. It uses substantially more active parameters than the 2B reference. Extending the old 65K early ramp on the parent gives .736508 and .007985. Keep the original inherited attention.

On d2048 keep the global query multiplier through 65,536 keys. Use `--tail-slope B` for more keys n, setting the multiplier to 1 + .20 ln(4) + B ln(n/65536). Inherited B=.20 is the reference. Try 0, .10 and .30 on the 24, checking exact 4K and 64K invariance, and transfer the lowest full BPB including the reference to the 72. Report 128K. These 72 have been used for previous comparisons. Check the same choice again after training the 262K extension. If the optimum is on the grid edge, test one extra step outward as a secondary check. Keep the primary prediction fixed.

### 2026-12-23 19:25 UTC - Check a third equal-work pair and freeze the independent panels

At d2048 the third equal-FLOP comparison of 1,850 vs 2,048 + 512 gives .035099 vs .034055 G4, Δ+.001044 [−.000137, .002231]. Full falls .000554 [−.000665, .001729] and 4/8/16/32K change +.000491/+.000905/+.000428/−.000094. This misses the strict rule on 8K. The 1,024 rate forecast gave .035434 vs .034477 held. At d1536 in the 262K phase, 512 gave G64 .009972. The 32-update rate forecast was .009196 and inverse root .007921 vs .005228 held. On the disjoint 72 at 256 for the d1536 75% model, earlier attention improves full by .002525 [.001774, .003272], 128K by .000615, 64K by .000406 and G64 by .002119 [.001078, .003112]. The secondary raises G64 .001853 [.001135, .002544].

On the d2048 parent and 72 long titles, two views alone improve G64 by .003480 [.002697, .004356] vs .003722 initially. Adding the .125 correction yields G64 .007853, full .740522, Δ4K +.000178, Δ16/32/64/128K −.001107/−.001910/−.002760/−.004392. The G64 change .004130 [.003289, .005043] closes about 39% of the difference to native Qwen2B .014375. Rerun Qwen with token losses for a two-view comparison. On 24 native Qwen2B is .018650 G64.

**Capacity.** At d768 update 128, 1.35 reduces full by .000555 [.000094, .001005] and 4K by .000512. G4 and G16 increase .000043 and .000207 with intervals spanning zero. The last batch dropped 5.17% of assignments, 4.89% at the receiver. This passes by point estimate. Test 1.50 and repeat 1.35 at d1024 as planned. The inference self-transplant matched all 94,800 target token scores exactly on the 79 documents.

**Independent panel.** Build 96 more distinct books using the 262K procedure, excluding all earlier panels. Use their 64K history as the 65K full view on identical targets. Keep 4/16/32K and reuse the same UTF-8 histories. The source split is PG19 train, with possible exposure during model training. Freeze as another generalization check. Use the JetBrains [Long Code Arena](https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/tree/1cdf62335c3c30b3b887498fdf2127e39e01b785) derived continuations for a second source. Match lengths and target bytes across models. Do not use these results to select a recipe. Recheck the 512-update d2048 comparison, late equal-work schedule choice and selected 262K comparison on these inputs.

`uv run --no-sync python -m logbooks.169-mochiko-context.long_books --shards 12 --count 96 --history-grid --exclude /tmp/m169-{eval16,eval65,eval262,holdout16,holdout65,package16,package65,agent65,longbooks262,repbooks262}-v1.jsonl.gz --also-65k /tmp/m169-crossbooks65-v1.jsonl.gz --out /tmp/m169-crossbooks262-v1.jsonl.gz`

Extend the same frozen file list to 16 or all 23 shards only if needed.

### 2026-12-23 19:30 UTC - Record the independent code sample and the 2,048 check

Use [LCA snapshots](https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion/tree/1cdf62335c3c30b3b887498fdf2127e39e01b785). Select one contiguous 240-token continuation per repository in a new Python file with 256–2048 prior tokens in that file, after the preceding commit's snapshot in path order. Exclude exact targets in the source history or earlier evaluations. Prefer a 262K eligible example, using its identical lower histories for the 65K panel. Repository/pretraining overlaps beyond the exclusions are unknown. Check the book and code outputs against each other. This derives a perplexity test, with no claim about the official line-completion metrics. Run `project_code` with `--limit 8` and separate outputs before the full pass. Tests use entirely synthetic inert code.

`uv run --no-sync python -m logbooks.169-mochiko-context.project_code --exclude /tmp/m169-{eval16,eval65,eval262,holdout16,holdout65,package16,package65,agent65,longbooks262,repbooks262}-v1.jsonl.gz --out-65k /tmp/m169-project65-v1.jsonl.gz --out-262k /tmp/m169-project262-v1.jsonl.gz --manifest /tmp/m169-project-v1.json`

**Other checks.** The d2048 parent full loss at post-65K slope 0 / .10 / .20 / .30 is .741965 / .736565 / .735509 / .738404. Keep the inherited .20. All 48 shorter per-document losses are exactly unchanged under all three interventions. The main effect of borrowing frozen final biases averaged over the two training paths is −.001116 full at d768 and −.000337 at d1024. G4 changes +.000060 and +.000144. Holding the final bias fixed, the effect of training frozen is +.000403 full at d768 and −.000257 at d1024. No consistent context advantage.

**Agentic BPB.** Before collecting scores on the completed direct d2048 step 2,048, `agent_budget` on direct 128/256/512/1,024 gives hold / inverse root / log G4 forecasts .054394 / .054476 / .054778. Full .126788 / .126106 / .125417. On real MRCR (189 conversations), request 128, 256 and 512 on the direct recipe at its training ramp, then forecast longer budgets in raw perplexity, log PPL ratio and gain using `mrcr_budget`. Keep the earlier ramp separate. Include the 24 real 262K conversations on the staged parent and at selected 262K checkpoints.

### 2026-12-23 19:35 UTC - The plateau ends and a rate-matched test

At d1536 standard 16× at 1,024 updates, G4 reached .032222, full .555363 and short .587586. The 512→1,024 transfer of the d1024 change predicted .032166, the blend .031801 vs .031091 held. The 256→1,024 blend gave .032098 with .555189 full. The longer-range 128-origin inverse-root forecast was .03133, better than .03014 held by .00118 [.00068, .00167]. For the 16× minus 4× contrast itself, holding predicted .00044, inverse root .00047 and actual .00066. Its error reduction vs holding [−.00035, .00042] remains unresolved.

**Learning-rate test.** The reduced rate d2048 4× training launch is the 16th of 17 previously interrupted submissions. The direct d2048 65K trainer completed and released its 64 GB200s first. Before seeing any evaluation of the reduced rate, approximate exposure by multiplying updates by .31648 and linearly interpolating the unchanged 4× losses against log updates, using adjacent saved steps (8/32 for 32 and 64, 32/64 for 128). Compare with predicting the regular trajectory at the same update. A rough integrated-step proxy ignores schedule decay.

| Updates | Equal count G4 | Rate matched G4 | Equal count full | Rate matched full |
| ---: | ---: | ---: | ---: | ---: |
| 32 | .031603 | .028144 | .512021 | .516206 |
| 64 | .032040 | .030228 | .511779 | .513685 |
| 128 | .031946 | .031752 | .511242 | .511939 |

On the other 72 book and code targets the d768 1.35 capacity treatment gives Δfull −.000396 [−.000864, .000071], Δ4/16/32K −.000058/−.000155/−.000092, ΔG4 +.000338 [−.000068, .000737]. On the 32 agent targets full increases .000680 [−.000460, .001858]. Wait for the d1024 test.

### 2026-12-23 19:43 UTC - Later d2048 measurements and a new capacity test

D2048 at 2,048 direct updates has G4 .035293, full .507275 and short .542568. Forecasts of the same endpoint made from 128 were .028642 held, .03402 inverse root, .04975 log and .032780 staged change. The inverse-root fit cut absolute error vs holding by .00538 [.00408, .00623]. The earlier rolling rate forecasts from 384/512/1,024 were .034763/.034415/.035572. At 512 the staged increment forecast .033845, cutting gain error by .001352 [.000206, .002458] and full error by .002430 [.001356, .003514]. Replacing the inference setting by the earlier ramp at 2,048 costs .000300 full [.000072, .000527] and reduces G16 .000884. Keep the training attention for direct.

At equal 65K steps, d2048 direct minus staged (which used 2,048 more 16K updates) is −.000113 [−.000821, .000619] on G4, with +.000702 full and +.000589 at 4K. Save conclusions on schedule until the equal-work test. On 495 Agentic BPB trajectories the direct 2,048 endpoint has G4 .054979, full .125699 and recent .180678. Since 1,024 the gain change was +.000585 [.000490, .000722]. Log was closest for gain and full. Its larger 4K error relative to inverse root illustrates that these component forecasts should be checked separately.

The previous d1024 1.35 capacity launch exhausted device memory with no permanent save. Repeat both 1.35 and the 1.15 reference using `--mesh 2 1`, preserving the global batch and the number of experts per shard. Compare only within layout. The d1536 262K 16× growing curve reached G64 .00550 at 16. Using 4/8/16 only and d1024, the 32 forecasts are .00550 held, .00687 inverse root, .00798 log, .00744 increment, .00716 blend. This is a withheld-score test after the training step, before scoring it.

**Unshare global keys and values.** At d1024 one global KV head is repeated where local attention uses two. Copy that head's projected K, V and key filter into the existing second slot and use both independently for future updates. Preserve masters, EMA and step. Split past first moments equally and second moments by the squared split factor. No change in physical Grug tensor shapes. It activates 787,968 more independent coefficients. A decoder storing only active KV heads would double that part of the global cache. This changes relative MuonH updates too.

Check the d1024 4K parent under growing inference with and without `--global-kv clone` on the same books and code. Require parity before training. Use `--expand-global-kv` in the 16× direct growing schedule at 8/32/64/128. Score with `--global-kv expanded`. Compare with the previous tied model and charge the 1.35 intervention separately. Seek .0005 better full loss, positive G4 and G16 changes, no shorter loss increase above .0005. Check any improvement on the separate 72 and with a second shuffle. At d2048 the analogous expansion from two to four would activate 6,297,600 extra coefficients.

Use `policy_comparison --stage ctx262k` on the separate six-window panels with coefficient .125 at d2048 and on each domain. Include Qwen with two views in addition to its native predictor. The comparison uses the same 4K reference within each policy when scoring each longer view.

**Direct d2048 rolling rate forecasts.** From 2,048 updates, predict G4 .035376/.035452/.035485/.035587/.035804/.035912/.035973/.036109 at 2176/2304/2362/2560/3072/3386/3584/4096. At 4,096 use .506219 full, .542327 short. Keep holding and the 18:32 forecasts. The all-prefix inverse root here gives .035130 gain and .508324 full.

### 2026-12-23 19:54 UTC - Replication at 262K and direct forecasts on real MRCR

The last launch delayed by the approval interruptions has now been submitted. The regular 4× d2048 continuation started after the reduced-rate run finished. The launch table covers the first 1,313 records, including d1024 KV training. Later submissions will appear in the next snapshot.

The d1536 16× growing run at 262K reached G64 .007137 at 32 updates. The forecast from 16 gave .00716 blended and .00687 inverse root vs .00550 held. One checkpoint on 24 books is weak evidence. From 32, the d1024 change predicts .00683 at 64, the blend .00743, inverse root .008034, log .00948 and rate .008182. At 128/256/512/754 expect .008920/.009440/.009806/.009960 from rate and .008743/.009244/.009598/.009749 from inverse root. At 754 the rate prediction is .836000 full and .845960 at 64K. No endpoint scores entered these fits.

On the 72 additional books, d2048 using the trained 65K parent at 262K with both inference interventions raises G64 from .003722 to .007853 (+.004130 [.003289, .005043]). The two-view Qwen3.5-2B reference moves from .014375 to .014608. Relative to that stronger reference the gain gap is −.006755 [−.010381, −.003818], even as Mochiko full loss is .122902 lower. Use the same .125 correction in the disjoint test.

**Training changes.** On the regular d2048 4× control, multiplying LR by .31648 gives .029979 G4 and .514281 full at 32, .030951 and .511745 at 128. At 128 it gives up .000995 [.000432, .001602] of G4, with +.000503 full and −.000492 at 4K. Simple rate interpolation reduces the point error in full loss at both steps but its advantage over equal-count prediction is unresolved. Lowering the rate is unpromising. At d768 increasing capacity to 1.5 at 128 gives −.000507 full [−.001046, .000031] and +.000088 G4 [−.000359, .000517] relative to 1.15. It adds little over 1.35. Under the new d1024 KV split the two pretraining probes agree exactly on all six rows including token losses, after excluding provenance. Proceed to the planned extension test.

**Real MRCR.** Freeze the direct 16× d2048 budget predictions from 128/256/512. The 189 conversations have 349,213 target bytes and 72,562 Marin target tokens. Hold G4 .395391 and full answer PPL 1.046505. For 1,024/2,048/4,096 the inverse-root forecast gives .397093/.398237/.399046 and 1.039622/1.035205/1.032094. Log gives .398370/.401120/.403869 and 1.034772/1.024278/1.013890. Use the original growing ramp for all of these.

### 2026-12-23 20:04 UTC - Independent title and project samples, forecast error ranges, attention experiment

At 64 the d1536 262K 16× growing curve reached G64 .00930. The change from 32 is .00216. The earlier excellent point fit did not persist. The blend predicted .00743, log .00948 and inverse root .00803. For the next withheld point at 128 the updated forecasts are .00930 held, .00942 inverse root, .01142 log, .01304 d1024 increment and .01123 blend. For the d2048 4× reduced rate at 64, measured G4 .030146, short .543342 and full .513196. The exposure interpolation cut G4 error by .001813 [.000669, .002459] there. The other points gave much weaker evidence. Qwen3.5-35B-A3B on 72 more books at 262K gives G64 .015405 and full .686081 BPB. Compared with the raw d2048 65K parent it has +.011683 G64 [.006894, .017491] and −.061331 full. This is the larger reference.

**Replication sample.** The previously specified builds finished. Files are under the same regional corpus directory as the earlier panels. Each pair shares the exact targets, the 4/16/32K prompts and the shorter panel's full prompt as its 64K prompt. Every prompt is a proper suffix of the next. The checks reject previously used identifiers and target strings across ten prior panels. Checkpoints at the two lengths on these nested rows must not count as independent evidence. Historical pretraining overlap is unknown. All four regional objects matched local bytes after upload.

| Panel | Units | Target bytes | SHA-256 of uncompressed JSONL |
| --- | ---: | ---: | --- |
| crossbooks65-fd4e86c8.jsonl.gz | 96 | 90066 | `fd4e86c88bd785837860b9f48c93040ba5678811936416348dd6514c793f9248` |
| crossbooks262-3158ebe1.jsonl.gz | 96 | 90066 | `3158ebe194af4ba16790dc09a3c496bd8083c817577f1e3131183657278eb6a3` |
| project65-e8f4b56a.jsonl.gz | 142 | 146010 | `e8f4b56a7cd94fbb42e7a6c117afdcce4b59efbde898eca828dbc1a923314c01` |
| project262-43940ef8.jsonl.gz | 63 | 63949 | `43940ef867d12111cdefff8bac6781171254e9968eef6b5b298a6e5aed375b25` |

The Python panel retains one target per repository from 566 input examples and has 63 nested pairs. It measures continuation perplexity derived from Long Code Arena. The source task uses a different scoring protocol.

Freeze the 65K comparison of d2048 4× at 512 vs 16× growing at 512 with the earlier ramp and both interventions (.125). The previous 72 suggest +.004408 G4, vs zero as the control forecast. Expect Qwen3.5-2B to retain higher gain and Mochiko to retain lower full BPB. Use equal domain weights and report domains individually. At 262K carry +.004130 G64 from the separate 72 books for both interventions on the d2048 65K parent vs unchanged inference. This second forecast is from books only. Use zero as the alternative for code. Do not use either panel to choose interventions.

**Forecast uncertainty.** Replay one and two doublings with `forecast_bands` under the pair and growing designs. Report the maximum previous absolute miss by metric and method over both arms, taking the latest eligible forecast per smaller width ending by the origin. Separate test on the larger width. This is an empirical stress range, without a nominal confidence level or independence assumption. Compare with resampling the evaluation documents, which only measures uncertainty about that panel.

**Two inference tests.** First replay `switching` on development token scores. Start with 2/3 on long, update after the observed token, mix 1/8 of that prior back into the posterior, and compare with the prior history rule, 7/8 discounted log odds, delayed evidence and the single view. Separate the first 16 tokens. Second, apply `--recent-beta` on the 65K d2048 direct model at 2,048 and the 262K d2048 parent. Mix each global attention output toward a second recent-only output using the same global layer and 4,096 recent keys. Weight the difference by beta times clipped log-base-four of visible keys over 16K or 64K. Compare +.125, −.125 and the existing zero. Charge the extra attention work. Look for ≥.0005 lower full loss, higher G16 or G64, and no shorter-window increase above .0005. If promising, check swapped history and real MRCR before recommending it.

The 16-H100 d1024 1.35 capacity trial stalled before update one. At 19:58 and 20:01 UTC both machines showed workers in the GPU autotuner waiting for the distributed key-value store, without a first checkpoint. Cancelled just this trial at 20:03 UTC. Retry with a distinct 96-update save and unsharded autotuning. Use identical settings at 1.15.

### 2026-12-23 20:20 UTC - The 65K effect replicates at half the expected magnitude

**Decision.** Keep 4× as the default while comparing later budgets. The inference changes transfer to unfamiliar documents. With the same inference rule there is no clear case here for different training at 512.

Use `policy_comparison --stage ctx65k --coefficient .125` at [c932ff3d](https://github.com/marin-community/marin-logbooks/commit/c932ff3d473ce789bce31151ab098e2e2cd14625). Give one `--panel` for each of crossbooks65 and project65 with the 4× 512, 16× growing early-ramp 512 and Qwen3.5-2B-Base files in that order. The 96 titles and 142 Python repositories are new. Pool by byte within each domain and weight domains equally. The two runs share a d2048 16K parent and 65K budget. Joint native includes a change in inference attention. “Both” adds causal two-view mixing and the .125 prompt correction. Two views incur extra inference cost.

| Predictor | 4K BPB | Full BPB | G4 | G16 |
| --- | ---: | ---: | ---: | ---: |
| Standard | .517015 | .479920 | .037096 | .023980 |
| Standard, both | .517057 | .477901 | .039156 | .025158 |
| Joint native | .517429 | .480785 | .036644 | .024117 |
| Joint, both | .517492 | .478215 | .039277 | .025555 |
| Qwen | .613536 | .557070 | .056466 | .035442 |
| Qwen, two views | .613536 | .556736 | .056800 | .035524 |

Joint with both changes gives +.002181 G4 [.001541, .002834] or +5.9%. This closes 11.3% of the gap to native Qwen. The +.004408 transfer forecast overpredicted by .002227, slightly worse than predicting zero by absolute error. Domain effects are +.002993 [.001924, .004126] on books and +.001370 [.000674, .002039] on code. Full improves .001704 [.001027, .002447]. The 4K cost is .000477 [−.000098, .001048], .000561 for code alone. The code result narrowly misses the .0005 criterion.

Both inference changes on the unchanged standard run give +.002060 G4 [.001668, .002458], −.002018 full [−.002452, −.001595], +.000042 at 4K and −.000840 at 16K. Relative to that, joint with both changes adds .000121 G4 [−.000329, .000598] and costs .000314 full [−.000230, .000822]. Comparing native rows yields −.000452 G4 and +.000866 full [.000214, .001478]. Do not attribute the headline improvement to training alone.

**Forecast stress ranges.** `forecast_bands --design pair replay` gave 5/6 one-doubling hits for G4 with the blend, counting a hit only if both arms fit inside the previous worst error. Mean radius .000497. Holding gives 6/6 with radius .001337. At two doublings blend gives 3/3 and .000805. Under growing attention the blend gives 3/4 then 0/2 with radii .000856 and .000521. The full-loss ranges miss both growing two-doubling cases too. None of these hit rates should be read as a coverage guarantee. Under `switching` with .125 on the 79 development examples at 512, switching vs frozen adds .000288 full [.000081, .000511] and removes .000288 G4. Reject it. On 24 titles at 262K the point improvement .000374 G64 includes a .000276 loss increase at 64K.

**Real MRCR.** At d2048 direct 1,024/2,048 on 189 conversations, answer PPL was 1.044032/1.041361 and G4 .395914/.396203. Holding from 512 is closer than inverse root or log for gain. At 2,048 the direct recipe at its native ramp costs .000707 BPB [.000569, .000848] relative to staged with earlier inference attention. It drops .000493 G4 as well. They have different prior training and attention. From 2,048 to 4,096 direct predict PPL 1.041361/1.037245/1.031983 and G4 .396203/.397454/.398708 by hold/inverse root/log. On the 495 Agentic BPB trajectories the corresponding gain predictions are .054979/.054883/.055353 and full .125699/.125512/.124566.

On the separate 24 real conversations at 262K the d2048 65K parent gives 3.724 recent, 1.047 full, 3.630 with the matching turn removed and 1.024 oracle PPL. `mrcr_effect` vs Qwen2B gives full .014166 vs .042478 BPB, Δ−.028313 [−.061889, −.007674]. It gets less raw G4 (.390219 vs .434909), but recovery of the oracle advantage is .959884 vs .896112, Δ+.063772 [.014788, .129730]. This small sample is a likelihood diagnostic for given answers.

**262K training.** On 24 titles the 4× d1536 run at 754 measured G64 .010207. Forecasts from 32 were .005228 held, .008116 inverse root, .009425 rate and .009443 matched step fit. Full .837866 vs .838204 by rate. Compared to the 65K parent with 262K attention, full improves .013112, but 4K/64K worsen .002304/.002598. Mixing 75% of the update into the parent and using the earlier .10 ramp gives .836797 full and .008319 G64, with +.000502 at 4K and −.000358 at 64K. The 16× growing run got .009679 at 128 vs .00942 inverse root and .01123 blend from 64. Updating the rate forecast from 128 gives G64 .010421/.010943/.011162 at 256/512/754. Inverse root gives .010086/.010487/.010657.

**Next independent transfer.** At 65K hold the new panel fixed. Forecast its 512→1,024 and 512→2,048 changes from the same-model development panel increments, separately for the 4× and joint arms and their own 4K and full losses. Compare with zero and hold the .125 policy fixed. Include direct vs staged at equal work later. Report 262K on the 159 common rows and keep it separate from the 65K sample. The launch table now includes 1,346 attempts with 25 panel digests.

### 2026-12-23 20:25 UTC - Locate missing gains by history distance

Add `window_profile` to the earlier 262K replication protocol. Compare adjacent history budgets on identical target bytes and the early (4K→64K) and late (64K→262K) totals on exactly the 96 titles and 63 repositories with all six views. Use one paired draw per document across all six losses. Report endpoint BPB and signed contributions relative to both Qwen baselines. Use the 65K panels only to verify the common input identities. No training or selection on the new panels.

The 512→1,024 and 512→2,048 development shifts at 16× with the earlier ramp are +.001152/+.001069 G4 native and +.000671/+.000493 with both inference changes. This predicts joint native G4 .037796/.037712 and .125 both .039948/.039769 at 1024/2048. Native full .480045/.478638 and both .477880/.476617. Hold .036644/.039277 and .480785/.478215.

D1024 activation of the second global KV group at 128 direct updates changes G4 by +.000418 [.000059, .000776], full by −.000317 [−.000616, −.000028] and 4K by +.000101. G16 changes −.000004. This misses the .0005 full target and shows no G16 benefit. As a secondary test of delayed learning, compare against the existing 512-step control with no change in the success criteria. The predeclared d2048 test with recent attention beta +.125 at 65K gives exactly unchanged 4/8/16K, −.000103 at 32K and +.000370 at full length. Keep the negative control.

For future comparisons of new 65K cases use fixed native attention and a fixed .125 correction. The first d2048 4× long extension checkpoint will be scored before any 4× matched-panel evaluations beyond 512. The development shifts remain the same control forecast for those panels.

### 2026-12-23 20:36 UTC - Doubling 65K training and decomposing the gain at 262K

At d2048 standard 4× and 1,024 the 79-item G4 is .034081. The blinded blend from 512 gave .034070 vs .033698 held, .034479 using the d1536 change, .033660 inverse root and .034211 two-anchor rate. The paired gain error advantage over holding for the blend is unresolved [−.000777, +.000547]. The blended 4K/full predictions were .542661/.508591 with measured .542974/.508893. Some gain accuracy comes from canceling two errors. At 2,048 compare the rate prediction of .034435 (.542782 recent and .508348 full) with .034081 held and .033946 inverse root. Adding the change in the existing 16× growing native run from 1,024 predicts .034108 as a secondary comparison.

**Budget transfer on the 238 fresh cases.** For each arm compare `policy_comparison` between its 512 and later scores with the native and combined policies held fixed. The columns show G4 changes using .125 for both inference interventions. The predicted increment is the same model's development increment. The 2,048 row uses the original 512 calibration.

| 16× with earlier ramp | Native forecast | Measured | With both forecast | Measured |
| --- | ---: | ---: | ---: | ---: |
| 512→1,024 | +.001152 | +.001070 [.000611, .001540] | +.000671 | +.000656 [.000306, .001020] |
| 512→2,048 | +.001069 | +.001419 [.000893, .001955] | +.000493 | +.000878 [.000482, .001276] |

All four point errors are smaller than predicting zero. The 1,024→2,048 change with both is +.000221 [−.000170, .000615], with a .000331 increase at 4K and .000110 at full. This panel offers no evidence for a useful further improvement in that interval. 4× from 512 on the 238 use ΔG4 +.000383 native and +.000341 both. Expect .037478/.039497 G4 and .479731/.477672 full, +.000194/+.000112 at 4K. Compare with no change.

**Six views.** On 96 books and the 63 long projects the d2048 65K parent improves G64 from .015305 to .017531, +.002225 [.001714, .002765], using the same two inference changes without training. Full drops .004463 and 4K increases .000030. Books improve .003037 [.002315, .003789] compared to the +.004130 forecast. Code improves .001413 [.000699, .002171]. The unchanged 2B reference gets .026635 and two-view Qwen .026508. This closes 19.6% of the gap to native Qwen. Under `window_profile --qwen-two` the ordered 4→16→32→64→128→262K signed differences in increments for combined Mochiko vs native Qwen are −.005694, −.003437, −.004794, −.003531, −.005573. The first three account for .013924 of the .023029 cumulative gap. The remaining .009105 is past 64K. Include 0.8B and the larger 35B-A3B as secondary references on these same nested inputs. Keep 2B primary.

**At 262K on the separate 72 titles**, d1536 after 754 4× updates gives .005452 G64, .818161 full, and +.001021 at 4K vs 65pub. The 75% update with the early .10 ramp gives .005385 G64, .817346 full, +.000250 at 4K, +.000201 at 16K and −.001195 at 64K. The G64 improvement vs 65pub is +.013899 [.011730, .016137]. On the first 24 the 16× growing run at 256 got .010798 vs .010421 forecast from 128 with rate, .010086 inverse root, .009679 held. The change vs 4× standard at 256 was +.001573 [−.000099, .003149] and −.001489 full. Compare the early .10 ramp also on the d1536 parent and unblended 754 endpoint for both sets, plus a fixed 16× growing-attention baseline on the 72. This separates training, blending and attention.

Both recent attention doses missed the criterion. At 262K on d2048 +.125 costs .000670 full and −.125 costs .006028 [.004066, .008082]. At 65K the negative costs .003236 [.002426, .004041]. Stop this technique. The suite through 20:17 passed 376 tests with one skip. The new window analysis and related tests passed another focused run.

**Global attention step size.** Test 0.5× and 2× via `--global-attention-lr-multiplier` at d768. Apply the multiplier only to global Q, K, V and output matrices in the norm-preserving MuonH step. Leave local matrices and optimizers, including the gate and short convolutions, on their existing schedules. Compare with the 8, 32, 64, 128 saves of the direct 16× growing 768-update control at `f72c2318`, using its same absolute schedule and data order. Seek ≥.0005 lower full, higher G4 and G16 and no increase in shorter loss over .0005. Test the more promising direction through 256 if it passes or shows a late trend, with a separate measurement at d1024.

**Capacity.** Both d1024 pilots completed with local autotuning on the two-node layout. At 128 the 1.35 minus 1.15 treatment changed full −.000545 [−.001066, −.000062], 4K −.000511, 8K −.000640, 16K −.000081 and 32K −.000307. G4 +.000035 [−.000426, .000501] is unresolved. G16 +.000464 [.000005, .000946]. The final-batch assignment drop fractions are 6.04% vs 9.72%. The transport multiplier stayed 1.15. The higher receiver capacity adds 17.39% padded receiver slots and 3.7990e14 routed training matmul FLOPs per update before rematerialization. Repeat evaluation on the 72 and separate agents. The d768 and d1024 results both mainly improve absolute loss at matched token count.

### 2026-12-23 20:57 UTC - Test allocation on new domains and separate 262K training from attention

The d2048 4× native forecast of +.000383 G4 from 512 to 1,024 on the 238 fresh documents gave −.000078 [−.000630, .000458]. With both inference changes, +.000341 forecast and −.000117 [−.000530, .000302] measured. Both forecasts lost to predicting zero.

For the 16× direct path the forecast did help. At 2,048 direct, G4 = .037638 native or .039946 with both, still short of .056466 for Qwen3.5-2B. Use `policy_comparison` with 16× growing attention as trained in each run and .125 for both inference changes. Compare direct 2,048 to direct 512 and staged 2,048 on crossbooks65 and project65 in turn.

| Base | Policy | Forecast ΔG4 | Measured ΔG4 | Forecast Δfull | Measured Δfull |
| --- | --- | ---: | ---: | ---: | ---: |
| Direct 512 | Native | +.002799 | +.002313 [.001766, .002867] | −.003627 | −.002639 |
| Direct 512 | Both | +.001480 | +.001377 [.000954, .001815] | −.002335 | −.001659 |
| Staged 2,048 | Native | −.000113 | −.000404 [−.000858, .000053] | +.000702 | +.001243 |
| Staged 2,048 | Both | −.000064 | −.000233 [−.000597, .000126] | +.000633 | +.001060 |

The forecasts in this table transfer the measured development changes. The staged comparison includes 2,048 more 16K updates. Direct 1,850 vs 2,048 + 512 is the first fresh comparison with training FLOPs matched. With the same two policies, forecast +.001044 and +.000434 G4, −.000554 and −.000059 full, +.000491 and +.000374 at 4K. Keep zero as a baseline. Repeat through 3,386 vs 2,048 + 2,048.

**D1536 262K at fixed attention.** Use 1.66 and the .10 linear log ramp from 32,768 on both the parent and 754-update endpoint. On 72 additional books the parent gives G64 .001158, full .822747. The full update gives .006067, .817156, with 4K/16K costs .001021/.001162. Retaining 75% gives .005385, .817346, costs .000250/.000201. This preserves 97% of the full-loss improvement. At 75% the change attributable to training is +.004227 G64 [.003096, .005417], well below +.013899 when attention changes as well. On the initial 24, +.006431 [.003779, .010422] and −.006132 full, with 4K cost .000502, just above threshold. Test 75% at d2048. At 256 updates on the 72, 16× growing vs 4× standard changed G64 by −.000050 [−.000795, .000691] and full +.000144. This misses the positive result on 24 titles.

**Model size.** On the common 159 at 262K, Qwen3.5-0.8B gives .676265 → .599742, G4 .076523 and G64 .029235. The 2B reference gives .613242 → .543894, .069348 and .026635. The d2048 65K parent with inherited scaling and both changes gives .516078 → .469759, .046319 and .017531. A larger gain can accompany a much higher loss at both ends.

**Further training checks.** At d1024 the added expert capacity failed to replicate on 72. Full +.000088 [−.000469, .000649], G4 −.000318 [−.000873, .000196], G16 +.000276 [−.000170, .000692]. On the separate actions, full +.000119 and G4 −.001112. At unchanged analytical FLOPs, median reported MFU fell from 23.02% to 22.09% on 16 H100s. Stop capacity trials. The d768 doubled global attention rate gave Δfull −.000364/−.000395 and ΔG4 +.000756/+.000415 at 32/64. With a half rate, 64 gave +.000240 and −.000080. Continue the doubled rate through 256 and to d1024.

### 2026-12-23 20:59 UTC - Fit the final shared projections using prompt labels

Try a single gradient step on both shared MLP down projections in the final block. Fit each document independently at each cap, using four nonoverlapping segments of 512 prompt tokens each and the last 256 labels of each segment. Exclude the scored continuation. Scale the combined FP32 gradient to .001, .004 or .016 times the norm of both weight matrices. Compare sampling the entire prompt (`--sampling spread`) vs sampling the last 2,048 tokens (`recent`). Both see the same prompt at scoring time. Check `--rate 0` against the existing frozen results before interpreting the measurements.

Use `prompt_mlp` on d768 16× growing, 512 updates with the earlier inference ramp, QK 1.48 and 5632/.113/1. Reuse all 79 development cases, history guard 0, scale 16 and caps 4K, 16K, 32K and full. Check both native and corrected two-view results using `policy_comparison` with coefficient .25. Advance the best spread rate if it cuts corrected full by ≥.0005 BPB, increases G4 and G16, costs ≤.0005 on shorter views and beats the corresponding recent-only control. Repeat at d1024 with .25 before testing d2048 with .125. Each cap adds 2,048 backbone tokens, 1,024 vocabulary projections and a backward pass through the last shared branch. Include fit time separately.

The CPU comparisons against an independent weight gradient, zero-step BF16 scoring, masked labels, row isolation and existing analysis passed on one and four logical devices.

### 2026-12-23 21:01 UTC - Extrapolate a global attention rate change

At d768 128, doubling only the global QKVO learning rates yielded Δfull −.000421 [−.000823, −.000017], Δ4K +.000001, Δ8K −.000066, Δ16K +.000117 and Δ32K −.000385. G4 improved .000422 [−.000032, .000889] and G16 .000538. The full improvement is just under the .0005 criterion. Halving those rates gave +.000283 full, −.000351 G4 and −.000257 G16. Use the same code, checkpoint handoff, schedule, shuffle and 128-update grid with `--global-attention-lr-multiplier 4`. Compare extrapolating the 1×→2× change again on a log scale (Δfull −.000842, ΔG4 +.000844, ΔG16 +.001076) against holding at 2×. Test 2× on the independent 72 and agents and compare the same forecast with zero at d1024. Use paired absolute BPB in each case. The d1024 extra KV branch at 256 gives −.000094 full and +.000077 G4, well below target.

### 2026-12-23 21:07 UTC - Test the gate on each attention head

**Allocation.** On the 238 cases at equal analytical FLOPs, direct 1,850 vs staged 2,048 + 512 gives ΔG4 +.001332 [.000777, .001927] native, +.000767 [.000320, .001244] with both. The forecasts erred by −.000288/−.000333, closer than zero. But Δ4K is +.000949 for both and full changes by −.000383 [−.001289, .000527] or +.000181 [−.000674, .001051]. The direct path misses the short-context criterion. At d768 doubling global attention rate also fails on 72. ΔG4 +.000529 [.000146, .000904] comes with +.000631 at 4K, +.000102 full. On the separate actions, full improves .001591 [.000751, .002447] with +.000171 at 4K.

**Prompt gradient.** At rate zero the H100 pilot matched all 75,840 token losses exactly. The largest difference over 455,040 conditional changes was .00000198 bits. A spread step of .001 at d768 changes native full by −.000153 and corrected two-view full by −.000058. For .004 and .016 the latter changes are +.000090 and +.005266. The .016 case appears to improve gain by .004360 while making 4K worse by .009626. Stop after the recent-only controls for .001 and .004. One warm 65K row at .004 spent .010 seconds fitting and .327 seconds scoring.

**Gate interaction.** The existing attention gate g = 2 sigmoid(xW) weights each head's output. Multiply each global head's query by 1 + c r (g − mean(g)), centering in FP32 over heads of the same token. The log ramp r runs from zero through 4,608 visible keys to one at 65,536. No parameters added. Use `--query-gate-scale 0.1` as primary, −0.1 as a sign control and omit for the original. Compare d768 direct 16× growing at 8, 32, 64, 128 on the 79. Score the 128 checkpoint with the gate disabled too and cross-score the unchanged 128 with either signed gate. Advance only with ≥.0005 lower full loss, positive G4 and G16 and no short or intermediate cost over .0005. Primary comparison uses native attention without test-time adaptation.

At zero the published training fingerprints are unchanged. The gradient test, BF16 packed causal checks, CLI, and continuation tests passed in a 32-test CPU selection. The separately compiled FP32 local-only reduction differed by at most 1.49e−8. The local outputs and gradients were bitwise equal in the eager operator comparison.

### 2026-12-23 21:10 UTC - Identify the source of the 65K gap on the fresh panel

For d2048 standard 512 the 4K to 65K gain trails Qwen2B by .019370 BPB on 238 documents. Test the 16K observation that more than half comes from Qwen benefiting more from genuine evidence. For a context with its distant prefix replaced, call its BPB X. Compare the differences in B = X − full and D = X − 4K. G = B − D. D includes topic change and position shifts. Repeat on the staged 16× earlier inference ramp at 2,048. Inspect books and code separately. Later gains attributable to falling D could support filtering distractors. A persistent deficit in B suggests focusing on cues in the genuine prefix.

Use `prefix_swap build --corpus PANEL --sources book --recent 4k --tokenizer marin --out FILE` at [ea2fc56d](https://github.com/marin-community/marin-logbooks/commit/ea2fc56d012b40feb02c9e87e45d5adae884dae8). Repeat with Qwen and with code. Then `measure --conditions swapped` and `prefix_swap analyze --corpus FILE --recent 4k --pair ORIGINAL SWAPPED`, using the uncorrected losses in each existing conditional file and Qwen's token file. The four verified payloads under the existing corpus root have the following decompressed SHA-256.

| Panel | Tokenizer | SHA-256 |
| --- | --- | --- |
| crossbooks65 | marin | `be2e75ddbaaa22382c3c88d66f0010f928e5a144cd17227807081aee26a9b6a3` |
| crossbooks65 | qwen | `b8843eadc688bc766d71f544efdbcfc3727077f8aab8c9605165ecf3e2e69dd5` |
| project65 | marin | `3781780b9e766d6fbcdb01497e8508ed0237a5383500224178118b484a5758e9` |
| project65 | qwen | `63e394eb8000e857eefa1970807bf2f3b0a8cfad40530fef7f993530ce05c55a` |

Original histories and targets are byte matched across models. Donors are assigned using the same seed and groupings. The cuts preserve exact token lengths separately in each tokenizer. The unchanged bridge above the 4K suffix contains 16–57 Qwen tokens for books and 16–94 for code. In Marin tokenization some pairs have quite different lengths. The bridge spans 16–7,978 and 16–9,589 tokens respectively. Keeping more real history under the exchange can reduce the estimated B and D together. Check sensitivity with smaller bridges before using this to compare architectures.

### 2026-12-23 21:18 UTC - Freeze a check for unequal bridge lengths

Use `exchange_gap` for the 65K prefix comparison with two `--panel` entries, one per domain. Include a sensitivity using only complete pairs where at most 4,096 additional UTF-8 bytes match at the suffix of the true and exchanged prompt for both members in both tokenizations. Accidental shared bytes also count. Use identical blocks for both models in all 4,000 resamples. Contrast Mochiko minus Qwen. Inspect each domain before the equally weighted mean. The original and exchanged corpus checks passed on synthetic cases.

The spread vs recent-only gradient step at .001 changed corrected full BPB by −.000007 [−.000078, .000058]. At .004 it changed full by −.000161 [−.000447, .000100]. Stop this intervention.

### 2026-12-23 21:23 UTC - Most of the Qwen gap concerns useful evidence

**The prefix exchange.** On the same 238 continuations Qwen2B gains .019371 BPB more than unmodified d2048 standard 512. Greater benefit from an intact prefix accounts for .017397 [.013692, .021390] of that difference, about 90%. Lower cost under a distractor accounts for .001974 [.000449, .003276]. On both domains Qwen benefits more when the true prefix replaces the unrelated prefix. Both Qwen losses are also higher on the original short and long inputs. The result compares reduction in uncertainty on these models. It does not imply Qwen has lower loss.

Use [exchange_gap at a2ca26b8](https://github.com/marin-community/marin-logbooks/commit/a2ca26b82d239870345ebc9d253dcb437a680135) with `--panel` twice. Pair each of crossbooks65 and project65 with the original `cond` token file for Mochiko and `q2b-tok` for Qwen, plus the respective `sp4` scores. Values below are uncorrected and weight book and code equally. The shorter-bridge sensitivity retains 54 books and 88 projects.

| Check | Mochiko B | Qwen B | Mochiko D | Qwen D | Gap in G4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard 512 | .042278 | .059674 | .005182 | .003208 | .019371 |
| Standard 512, shorter bridge | .043531 | .059119 | .006514 | .003126 | .018977 |
| Staged 16× early ramp 2,048 | .042843 | .059674 | .004780 | .003208 | .018404 |
| Staged 16× early ramp 2,048, shorter bridge | .044109 | .059119 | .006067 | .003126 | .017952 |

The estimated fraction due to benefit falls to 82% on the sensitivity for standard 512. The result motivates synthetic document-specific word associations. Compare against the same training loss allocation on the original words.

**Learning rate.** At 128 the d768 4× global attention rate changes full −.000547 [−.001189, .000080], 4K +.000302, 8K +.000089, 16K +.000108 and 32K −.000239. ΔG4 +.000849 [.000209, .001442] vs +.000844 predicted by extending the 1×→2× slope, ΔG16 +.000655. Holding the 2× full change was closer than extrapolating. Verify 4× on the 72 and the separate actions, carry the same change to d1024 at 128 and to d768 at 256 as a comparison with no effect. At d768 the 2× gain increase fell to .000113 [−.000356, .000553] at 256. At d1024 64 the 2× gain increase .000931 includes .000496 higher 4K loss.

**Can a forecast save training?** Replay a 128-update decision on matched 4× and 16× trajectories with `budget_decision --root SCORES --corpus PANEL --design pair replay`. Use the nearest smaller width through 512 and the target's own 8, 32, 64 and 128 updates. Pick the first of 128, 256, 512 predicted to be within .0005 BPB of 512 on 4K loss, full loss and G4 simultaneously. Charge only regressions. Compare blend and transferred increment with holding, fixed 256, fixed 512 and a retrospective oracle. D768 lacks a complete smaller donor. Repeat with .001 and .002 as sensitivity. Also run the growing arm separately. A saved fraction counts 65K updates on the target model, including calibration. Donor cost is separate. The same check using `choose d2048` should work with every target file after 128 unavailable. Nine budget, risk and interval tests passed locally.

### 2026-12-23 21:26 UTC - Stopping at 128 or 256

[Budget code](https://github.com/marin-community/marin-logbooks/commit/a58ab6c5a98992c0ee77d48af25e2fc0bac89505). The blend's only short run at tolerance .0005 is d2048 16× standard at 256. Stopping there gives +.000689 at 4K, +.000927 full, and −.000237 G4 relative to 512. This meets only the gain criterion. In the table each entry is the mean fraction of target training saved, followed by the number of runs that miss any bound out of six. Oracle is the cheapest valid choice with full knowledge of the trajectory. Holding always chooses 128 and missed all six at .0005. Completing 512 always satisfies the reference.

| Tolerance | Blend | Increment | Fixed 256 | Oracle |
| --- | ---: | ---: | ---: | ---: |
| .0005 | 8.3%, 1 | 8.3%, 1 | 50%, 5 | 8.3%, 0 |
| .001 | 41.7%, 2 | 16.7%, 1 | 50%, 3 | 25%, 0 |
| .002 | 70.8%, 4 | 62.5%, 3 | 50%, 0 | 58.3%, 0 |

For 16× growing on d1024 and d2048, both increment and blend select 512 at .0005 and agree with the oracle. In every case the separate d2048 selection using only its prefix matched the recommendation inside replay. These checks argue against using gain accuracy alone to stop a run. Test the simpler rolling policy of always measuring through 256 and using one doubling to forecast 512 before deciding. Apply the same tolerances. The retrospective trials share documents, donors, and checkpoints.

The Qwen3.5-35B-A3B reference on the same 159 cases at 262K gives 4K loss .481495, full .430777, G4 .050718 and G64 .020035. Relative to that model the d2048 65K parent with both inference changes trails by .002505 G64 and .004399 G4. Its full loss is .038982 higher. The smaller Qwen2B is the primary active-size comparison. The larger model's lower gain reinforces the need to report absolute losses.

### 2026-12-23 21:31 UTC - A matched synthetic intervention and two replication results

At d768 the 4× global attention rate failed on 72 books and packages. Full +.000389 [−.000153, .000958], 4K +.000884, G4 +.000495 [−.000068, .001034]. On separate agent actions full fell .002348 [.001139, .003527], G4 rose .002573 [.001332, .003807]. Test both 2× and 4× against the original attention rate on the public AgenticBPB arguments at 128 steps. Repeat on d1024. Use the same 495 sessions at 4K, 16K and 65K. Test transfer rather than tuning the rate on these data.

The 2× rate on d1024 at 128 gives Δfull −.000446, ΔG4 +.000669 [.000244, .001108] and ΔG16 −.000015 on development. On 72, full −.000357 [−.000709, −.000023], 4K +.000150 and G4 +.000507 [.000189, .000830]. The signal is small. At d768 256 it had nearly vanished. On the 79 the head gate did not help at 128. Full changed by +.000056 (+.1 gate) and +.000124 (−.1 gate). Turning off the gate in those checkpoints changed full vs original by −.000042 and +.000066. Applying the gates only at inference on the baseline cost .000236 and .000051. Stop this change.

**Synthetic associations.** Test the value of a document-specific word meaning by exchanging pairs of infrequent token IDs consistently within each training document fragment. Partition by prefix, letter case and equal count (2–8 occurrences). Use ASCII pieces with at least three letters. Both members need a gap above 4,096 tokens from a previous mention. Include only fully supervised pairs. Use at most 2% of supervised positions in that document. Remove supervision on each first mention and redistribute that mass across the distant repeats of the same ID. `--relabel weight` retains the original IDs at identical loss weights. `--relabel swap` changes the identities as well. Compare to each other and the original run.

Use d768 at 65K with the same growing direct recipe as the rate experiment, up to 128 with the 8, 32, 64 saves. First run the CPU check `--relabel swap --audit-tail-rows 128` without `--run`. Verify the aggregate intervention rate, mass conservation and the two weight arrays. No changes to the underlying Harrier mixture, cache or evaluation. Selection can use the entire training fragment. Some IDs are word fragments. Require lower full BPB by .0005 vs the unchanged control and an improvement vs the matched reweighting, both G4 and G16 higher, and no short cost above .0005. Include real MRCR perplexity separately for this intervention.

### 2026-12-23 21:37 UTC - Update the budget decision at 256

Compare stopping at 256 with training to 512 using `budget_decision --origin 256 replay`. Apply the same decision rule to one remaining doubling, with the update at 256 included in the cost. Test the same .0005, .001 and .002 tolerances on pair, .0005 on growing, and check the sealed d2048 choices. The initial decisions from 128 remain the comparison. This is retrospective. The rolling rule has only two options.

The synthetic association audit passed and the paired training runs are underway. Of 128 rows, 98 contained swaps. 81,784 tokens changed (0.975% of 8,388,480 supervised positions). The same loss weights in both arms redistribute 21,234 first-mention weights over 31,021 distant labels. Total weight is unchanged.

On the 24 titles at 262K d1536 16× growing at 512 measured .011581 G64 vs .009679 held, .010950 rate, .010943 on exposure and .010487 inverse root, all from 128. The rate forecast for full missed high by .001756. Compare at 754 and on the 72 before choosing between recipes.

### 2026-12-23 21:44 UTC - The extra observation does not rescue early stopping

Replay at [4e73a4b3](https://github.com/marin-community/marin-logbooks/commit/4e73a4b37459811524169b13c3bf8d53d659d596). A 256-step decision at .0005 gives exactly the same six standard choices as the 128-step decision. All methods except the oracle and the full run miss at least one target. The blend misses 3 of 6 at .001 saving 41.7% vs 2 of 6 previously. At .002, always stopping at 256 saves 50% and misses none. On growing, the rolling blend incorrectly stops both at 256 and pays .001139/.001480 extra full BPB on d1024/d2048. The pure donor increment correctly chooses 512 for both. Keep a paired check on short and full loss and treat cost-saving claims as unverified until a forecast passes that check.

**AgenticBPB.** All 16,386 argument calls across 495 sessions. At step 128 on d768 2×/4× global attention LR give ΔG4 +.000384/+.000875, Δ4K +.000099/+.000360, Δfull −.000285/−.000515 and ΔG16 +.000093/+.000205. On d1024 the doubled rate gives ΔG4 +.000256, Δ4K +.000309 and Δfull +.000054. Restricting to calls starting at or past 4,096 gives ΔG4 +.000263, Δfull +.000022 [−.000032, .000068]. At 512 the extra KV head at d1024 failed. On 79 the change in full was +.000054, G4 −.000256, G16 −.000228.

**Long books.** Correction to 21:37. The d1536 16× forecast of .010950 uses steps, .010943 uses the rate. The full loss miss of +.001756 uses steps and +.001764 uses rate. At 512 on 72 the comparison against the 65K parent with growing 262K attention gives ΔG64 +.010940 [.009109, .012898], full −.011514, 4K +.001699 and 16K +.001180. Test the 75% blend and earlier ramp at 754 as for 4×. The d2048 4× run reached 2,048. The direct 4,096 extension started at [7fc6d087](https://github.com/marin-community/marin-logbooks/commit/7fc6d087).

**Locate the gap at 65K.** Repeat `attribution --match span --condition 4k --ngrams 8 16 64` on crossbooks65 and project65 individually, with `--sources book` and `--sources code`. Reference is the native token column in d2048 4× 512 or 16× earlier ramp 2,048. Candidate is Qwen3.5-2B. Use the original conditional scores and q2b-tok files from the exchange experiment. Primary grouping uses 16 bytes and last byte at the common token boundary. Average contributions equally across domains. A category containing a repeat need not owe its gain to that match. Compare the first-byte convention and shorter strings.

### 2026-12-23 21:47 UTC - A second late gain at d2048

The 4× standard 65K trajectory at 2,048 on the 79 has 4K .542353, full .507143, G4 .035210. From 1,024, the rate forecast .034435 beat holding .034081, the 16× increment .034108 and inverse root .033946. It missed full by +.001205, 4K by +.000429 and G4 by −.000775. With the same number of updates, native 16× growing beats 4× in G4 by only .000196 [−.000997, .001349] and full by .000570 [−.000970, .002076]. At 32K, ΔG32 +.001075 [.000142, .002020] includes a .000505 increase in shorter loss.

**Freeze 512→2,048 transfer.** Using `policy_comparison` from the development 4× standard run, forecast native G4 +.001512, full −.001939, 4K −.000427. With both inference interventions forecast G4 +.001005, full −.001472 and 4K −.000467. Apply to the 238 for each fixed policy using .125 throughout. Compare with holding and measure separately on books and code. Repeat the native and combined attention recipe comparison at 2,048 on the 238 using 16× growing.

**Global attention rate.** At d768 256 the 4× rate gives ΔG4 +.000842 [.000272, .001416], ΔG16 +.000550, full −.000199 and 4K +.000643. At d1024 64, ΔG4 +.001368, full −.000403 and 4K +.000965. Neither passes the guard. The first synthetic word exchange at d768 32 worsens full by .002167 and 4K by .002098 vs control. Weighting alone changes full by +.000067. Compare at 128, also on real MRCR using gold bodies after the supplied nonce.

### 2026-12-23 21:48 UTC - Borrow common loss drift across smaller models

Test `pooled_budget --origin B --design D replay` for B=128/256, D=pair/growing on the 79 and check each result against `choose d2048`. Use tolerance .0005 BPB. Compare absolute error at 512 and the earlier one-sided decision rule. Keep all six standard and both growing cases. This is a retrospective analysis.

For each horizon T, decompose loss into M = (4K + full)/2 and G = 4K − full. For every smaller width with the appropriate complete trajectories, take the mean change in M from B to T across 4× and 16× with the same attention. Keep G changes specific to the corresponding recipe. Take medians over widths for each quantity. Give those estimates half the weight, the other half to (1 − √(B/T)) times the recipient's last change from B/4 to B. Reconstruct short and full as M ± G/2. This lets short and full move together without imposing the same gains on different mixtures. Hold, nearest increment and the previous blend remain fixed. Delete each entire width, rebuild the pool and compare the mean maximum absolute error among the three outputs. These tests cannot measure robustness to new model families.

### 2026-12-23 21:55 UTC - Late transfer fails and the 65K gap concentrates on repeated spans

**4× at 2,048 vs 512 on the 238.** Native ΔG4 +.000293 [−.000237, .000830] vs forecast +.001512, full −.000501 and short −.000208. With both inference changes ΔG4 +.000155 [−.000263, .000589] vs +.001005, full −.000356 and short −.000201. Holding wins for gain and full in both. On the same 238 at 2,048, 16× growing vs 4× gives ΔG4 +.000653 [−.000003, .001310] native and +.000868 [.000354, .001402] with both. Corresponding 4K changes are +.000651 and +.000696. Most of the gain comes from a higher short loss.

**Attribution.** After the offline attempt lacked a pinned tokenizer file, enabled downloads at the same revisions. In 16-byte span mode, .009799 of Qwen's .019371 G4 advantage over 4× at 512 comes from segments with distant-only matches. Shares are .008981/.022274 on books and .010618/.016468 on code. Recent matches contribute .002332, other .007240. At 8 bytes distant-only contributes .010784, at 64 bytes .004703. For 16× with earlier ramp at 2,048 the corresponding 16-byte contribution is .009473 of .018404 (first byte .009440). Matching spans are descriptive. A model can predict some of them before a repeated prefix has begun.

**Pooled changes.** [Implementation](https://github.com/marin-community/marin-logbooks/commit/1c9cadbeaac7f03f95a07b73eb32253fd38d7adc). On pair from 256 at 512, pooling gives MAEs .000321 short, .000445 full, .000306 gain, vs blend .000395/.000601/.000205. The mean largest error across those outputs changes by −.000065 [−.000246, +.000234] and reverses sign in two of four whole-width deletions. From 128 it rises by .000036. On growing from 256 the mean maximum error is .000652 pooled vs .000910 blend and .000560 for the nearest increment. From 128, pooling is worse than both. All pooled choices complete 512. No saved training.

**A prospective check.** Use the layout and launch settings of the running d1536 262K job (EP2, CP4, four H100 nodes, worker defaults) on `--phase 65k --updates 512 --at-update 8 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --long-weight 16 --mesh 4 4 --attention growing` with train38, step 117386. Previous 65K growing layouts stalled on CP1 and CP2. The 65K CP4 attempt used 4× standard and forced launch blocking. Stop this check if it also stalls. Compare the new active 16× growing run with the same 16K parent and 16× standard, including the two layout choices in its limitations. Forecast the 256 and 512 endpoints from 128 using d768 and d1024 4g and 16g donors for pooling. Use d1024 alone for the nearest increment and established blend. At 256 refresh for 512. Compare each method against holding. Keep d2048 completely outside these forecasts. This is a decision replay and the runs will complete for verification.

### 2026-12-23 21:58 UTC - Change how global attention learns from distant evidence

At d768 128 the swap arm costs +.002016 [.000851, .003145] full and +.002211 at 4K vs baseline, +.002218 [.001113, .003304] full vs the matched weights. Weights alone change full −.000202 [−.000432, .000030], G4 +.000241 and G16 +.000323 [.000057, .000597]. Do not scale up the swaps. Measure the three checkpoints on the 189 additional real MRCR tasks with five conditions. At d1024 the 4× rate raised G4 .001026 [.000430, .001653] but 4K/8K costs are .000683/.000574. On the additional 72 the 4K cost was .000326, full −.000377, ΔG4 +.000703. No increase in training budget for this arm.

**New training test.** For each global head beyond 4,608 visible tokens, let d = F − N be the difference between ordinary exclusive attention and the same head restricted to the last 4,096. Keep the scaled queries fixed. Add 2d(d·g)/(‖d‖² + .01(‖F‖² + ‖N‖²) + 1e−8) to its output gradient g. Rotate just this added vector by 90 degrees for the control. This matches its norm at fixed activations and incoming gradient in exact arithmetic. The resulting updates and training trajectories can differ in norm. The extra recent attention forward occurs only during the backward pass. Evaluation and model size remain unchanged.

At d768 direct 16× growing compare `--history-gradient aligned` and `--history-gradient rotated` against the native-gradient control at 8, 32, 64, 128 with identical data and schedules. Use the 79 development cases and G4/G16. Advance with full improvement ≥.0005, no shorter cost above .0005, both gains positive vs native and evidence for improvement vs rotation. Check the 72, AgenticBPB and d1024 for transfer. Keep the unmodified model if rotation is as helpful. A four-device BF16 CPU optimizer check and 30 other tests passed. Local gradients matched at fixed operation order, with up to 1.79e−7 difference under separate JIT compilation.

### 2026-12-23 22:01 UTC - Better MRCR perplexity despite worse natural likelihood

On 189 additional OpenAI MRCR examples, use `mrcr_effect` with repl65 and the three r65 d768 direct 16× growing endpoints at 128. Score the answer body by teacher forcing, supplying the nonce. Each task includes its two demonstrations. The ratios are with the answer in matched token units. The change in recovery is paired by task and stratified. Compare against the same unmodified protocol.

| Training | 4K PPL | Full PPL | Full BPB | G4 | Normalized recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 8.781 | 1.18966 | .052061 | .599210 | .930327 |
| Repeat weights | 8.783 | 1.18825 | .051706 | .599643 | .930501 |
| Swap + weights | 8.848 | 1.17005 | .047079 | .606486 | .938425 |

Swaps reduce full answer BPB by .004982 [.004059, .005981] and improve recovery by .008098 [.006461, .009902] compared with base. They also harm natural full BPB by .002016, so retain the natural guard. Test whether the attention component of the difference between swaps and matched weights carries retrieval while the remaining parameters account for the language cost. Use the unmodified data for all comparisons.

The d1024 4× global attention learning rate hurts AgenticBPB at both ends despite +.000489 gain. All calls show +.000693 at 4K, +.000204 [.000144, .000273] full, +.000195 G16. Stop this trial. The [launch manifest](launches.md) includes 1,492 attempts, including the two gradient trials. Both use [2075470c](https://github.com/marin-community/marin-logbooks/commit/2075470cc1b3f3a2282947603bd569095e0044d3).

### 2026-12-23 22:07 UTC - Locate the effect of synthetic associations

Use `interpolate --stage ctx65k --fraction 1 --scope attention` on the step-11548 repeat-weight and word-swap d768 peers. Give the first as `--parent-checkpoint`, the second as `--checkpoint`. That gives the second run's attention branch in the first run. Exchange both flags for the reverse direction. Include `--scope all --fraction .5` between these endpoints. The attention branch includes every attention layer, its norms, gates and short convolutions. The rest of each model, including the pending routing adjustment, stays at the first checkpoint. This is an in-memory comparison using the original attention settings, 1.48 and 16384/.20/1. The interpolation tests include a full replacement against an explicit model-tree reference. 13 focused tests passed.

Test 'sa' (swap attention), 'wa' (weight-only attention in swap) and 'half' on the 79 and 189. Compare each with repeat weighting, the unaltered run and swaps. A useful separation retains at least half the full answer improvement vs matched weights (≥.00231 BPB), costs no more than .0005 full or short on book/code vs base and improves native G4. If it works, test the same configuration on the separate 72. Keep this diagnostic separate from any claim of a practical, single-run recipe.

**Direct vs staged at equal tokens.** At d2048 2,176 direct vs 2,048 + 128, ΔG4 +.003414 [.002086, .004699], full −.004408 and 4K −.000994. The direct endpoint consumes more training FLOPs. The updated forecast from 2,048 was .035376 G4 vs .034683 observed. D1536 growing 65K reached the 8 and 32 saves on the new CP4 layout.

### 2026-12-23 22:13 UTC - Prospectively test context gain and both losses at the missing rung

The new d1536 growing run progressed beyond the 64-update checkpoint on CP4. Use `pooled_budget --root SCORES --corpus PANEL --design growing --origin 128 project 16g cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67`. Verify separately with `--through 256` then `--through 512` and refresh with `--origin 256`. The projection checks the supplied pilot ID and the inference settings. No d2048 scores or held future outcomes enter the fit. Rows include the predicted endpoint and a choice over available budgets, charging all target pilot updates. Compare to the matching controls listed at 21:55. The synthetic test with a deliberately unreadable larger width passed, including equality of frozen predictions after revealing 256.

At d2048 with 2,304 direct updates native G4 = .035095 vs .035452 predicted, 4K .542604 and full .507509. At the same token count the staged run (2,048 + 256) has 4K .543513, full .510484 and G4 .033029. The change in full is −.002975 [−.004450, −.001492] and gain rises .002066 [.000917, .003243]. The equal-FLOP comparisons remain the decision tests.

### 2026-12-23 22:15 UTC - Whole-model averaging protects language better than an attention swap

D768, step 11548. Relative to repeat-weighted training the swap attention branch accounts for .001426 [.001048, .001835] of the .004627 full BPB benefit on 189 real MRCR prompts. Swapping only the rest of the model gives .004678 [.003965, .005453]. Neither meets the joint criterion. The first preserves too little recall and costs .000444 full on books/code vs unmodified training. The second costs .001076 at 4K and .000620 full.

Averaging the entire pair at .5 in FP32 then casting once yields 1.17541 answer perplexity vs 1.18825 for weighting alone. It retains .003259 [.002699, .003860] or 70% of the answer benefit. Relative to the unmodified control the 79 show −.000219 [−.000887, .000405] full, +.000152 at 4K, +.000371 G4 and +.000157 G16. These are small point differences. The 72 and separate actions are the transfer test. Add a matched .5 interpolation of unchanged and repeat-weighted training on development and MRCR to check for generic benefits of averaging. Replicate weight, swap and their .5 average at d1024, without re-tuning. Same direct 16× growing setup and 8/32/64/128 saves as d768. Treat keeping the change in each natural loss below +.0005 and the real answer improvement ≥.001 BPB vs repeat weights as the portability criterion. Charge two training runs.

**Equal FLOPs, d2048.** At 2,362 direct vs staged 2,048 + 1,024, native G4 .035171 vs .035379 (difference −.000207 [−.001289, .000877]), 4K improves .001409 and full .001202. The .035485 rate projection for direct missed high by .000314, worse than holding .035293. For 238 cases predict ΔG4 −.000207 native and −.000301 with both. Predict Δ4K −.001409/−.001392 and Δfull −.001202/−.001091. Also compare with no change. Use the same matched panels as the 1,850 direct comparison.

### 2026-12-23 22:20 UTC - Is the transfer confined to agents?

The .5 weight–swap average at d768 fails the book/code confirmation. On the 72, cost at 4K .000827, at 16K .000343, full .000945 [.000347, .001548], ΔG4 −.000117. On the separate assistant actions it improves full by .006025 [.003920, .008085] and 4K by .002618. Gain rises .003408 [.001883, .004952] vs 4K but falls .001372 vs 16K. Test the three d768 predictors and the three d1024 predictors at 128 against the unchanged control on the 495 AgenticBPB sessions. Compare the native, repeat-weighted and swapped models, then the .5 weight–swap average. The main test is all 16,386 calls with repository resampling. Look also at the late subset as before. This is a distinct target from all actions.

**Layout and sampling.** The 65K CP4 configuration reached the 128-update save at d1536. Complete the 2×2 comparison on this layout to measure the data effect without the change in sharding. Use train38 at d1536 65K, 512 updates, 8/32/64/128/256 saves, `--mesh 4 4`, published 16K parent, ordinary worker settings. Alongside 16× growing run 4× growing (6c1067e3), 4× standard (3b448820) and 16× standard (7ad5d3af). Use the 79 for the primary comparison via `paired_effect`. Compare 4×→16× within attention at 128/256/512, then standard→growing for each exposure. Use matching CP1 checkpoints for an independent estimate of the layout difference on the standard recipe. Do not change the primary historical ladder. The earlier prospective 16× growing predictions remain sealed to information available on d768 and d1024.

At d768 64 aligned history gradients changed full by +.000022 and G4 by +.000541. The apparent gain comes from a .000564 cost at 4K. At 16K the change in gain was −.000432 [−.000812, −.000052]. Check once more at 128, then stop if the short and 16K results persist.

### 2026-12-23 22:26 UTC - Freeze d1536 16× growing predictions at 128

The first 128 CP4 updates yield .588356 at 4K, .557760 full and G4 .030596. Use [c2b6b842](https://github.com/marin-community/marin-logbooks/commit/c2b6b84268) and `pooled_budget --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz --origin 128 --design growing project 16g cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67`. Freeze before scoring 256 or 512. All three nonconstant forecasts budget 512 updates.

| Method | 256 short | 256 full | 256 G4 | 512 short | 512 full | 512 G4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Donor increment | .587766 | .555782 | .031984 | .587100 | .554643 | .032457 |
| Blend | .588116 | .556787 | .031329 | .587809 | .556092 | .031717 |
| Pooled | .588164 | .556947 | .031217 | .588036 | .556235 | .031801 |

**Replication at equal FLOPs.** On 238 cases, 2,362 direct vs staged 2,048 + 1,024 d2048 gives ΔG4 −.000056 [−.000573, .000507] native, −.000008 [−.000417, .000427] with both. Δ4K +.000335 and +.000383, Δfull +.000392 for each (both CI [−.000337, .001159]). Holding predicts each contrast more closely than transferring the d2048 development estimate. Absolute full-loss differences reverse sign. A small development panel can mislead on schedule selection.

**Gradient intervention.** Stop at 128 updates. Aligned history gradients on d768 raise 4K loss .000796 and full .000392. The improvement in G4 is .000405, with G16 +.000007. Rotating gives +.000179 at 4K, +.000007 full, +.000172 G4 and +.000131 G16.

### 2026-12-23 22:29 UTC - Can the longest distant match close the gap?

At 16 bytes the earlier attribution put about half the gap in spans repeated only at a distance. This includes tokens before the repeat is recognizable. Test the causal part on the original 79. Use `adaptive_copy --coefficient .125 --qwen-copy --caps 4k 16k 32k full --compact` with `--panel` for eval65-v1, cond65 d2048 65x4 u512 and e65 q2b, using the token outputs. Also run on the 72 (holdout and package) and 238 (crossbooks and project) without changing the rule. Reuse the same observations as in the attribution. This is a new test of an inference mechanism on known panels.

Compare all longest suffix matches in the visible history, up to 32 tokens. Copy in proportion to previous followers only when **all** equally long matches are more than 4,608 tokens back. Mix a prior mass of .75 on the native distribution with .25 divided evenly over minimum lengths 2/4/8/16 and mixture rates 1/64, .25 and .75. Update these weights from the bits paid for past targets within this document and cap. This bounds excess log loss by .415 bits per document. A miss is charged and no future token enters the context. Also apply on top of the existing corrected predictor. Charge the additional suffix matching and posterior state. Compare the original order-one cache, 4K-only evidence, unrestricted distances and a fixed prior.

Primary test is the change in G4 vs unmodified 4×, then the incremental effect on the corrected predictor. Target +.002 with a paired interval above zero and lower full loss on both replications. Compare both to Qwen as published and Qwen with the same copy algorithm using its own tokens. A universal extra benefit for both models would be useful for deployment but would leave the relative gap. This is an inference study, reported separately from any training improvement.

### 2026-12-23 22:30 UTC - Swapping words hurts tool argument quality

Against unmodified training at d768 and 128 updates, repeat weights make almost no difference to AgenticBPB. Across all 16,386 calls Δ4K = −.000003 and Δfull = +.000004. Swaps increase 4K BPB by .001842, full by .000879 [.000787, .001037] and G4 by .000963. On the 14,740 later calls, Δ4K +.001774 and Δfull +.000784. This is a counterexample to selecting on G4. The separate whole-action result for averaged weights warrants testing that average on the actual arguments.

Use `interpolate` from the present revision with the same peer paths and options as for p65 16gd4kpeerhalf at u128. Replace sources and token scores with `--tool-arguments --conditions 4k 16k 65k --batch-tokens 32768` and use agentic-ece785ef.parquet exactly as for agdev. The score files contain the interpolation identity and both endpoint digests. The numerical fixture pairs a 4K-token prediction with a longer-context prediction and checks rejection when the interpolation endpoint changes. All three scorer tests passed after correcting the test's first attempt to load one synthetic session as the entire panel.

### 2026-12-23 22:39 UTC - Two different budget decisions before the 512 test

At d1536 65K the 256-update 16× growing result is .588063 short, .556532 full, .031531 G4. The 128-origin blend misses by +.000053, +.000255, −.000202 respectively. The absolute G4 errors of holding, nearest increment and pooling are .000935, .000453 and .000314. All three extrapolations beat holding on gain and full. Versus 16× standard on CP1 the gains rise +.000501 from 4K and +.001097 from 16K. The latter includes a +.000950 cost in 16K loss.

**Updated 512 forecast, made before scoring.** Run the same growing project command with `--origin 256`. The blend would stop now, nearly halving training. The other two changing forecasts require all 512 updates. This is a test of the previously defined .0005 tolerance at all three outputs. Keep running to verify.

| Method | 4K | Full | G4 | Chosen updates |
| --- | ---: | ---: | ---: | ---: |
| Hold | .588063 | .556532 | .031531 | 256 |
| Nearest increment | .587397 | .555393 | .032004 | 512 |
| Blend | .587874 | .556206 | .031669 | 256 |
| Pooled | .587898 | .555672 | .032226 | 512 |

**AgenticBPB.** Averaging swaps and repeat weights at .5 on d768 reduces full loss by .000393 [.000325, .000439] over the unmodified control. 4K is unchanged to six decimals. At 16K the improvement is .000387, leaving ΔG16 +.000006 [−.000029, .000060]. Check whether averaging alone accounts for this. Repeat on unchanged plus reweighted checkpoints with the same fraction, using agdev and the previously tested peerwhalf paths.

**Learning rate probe at 262K.** Use the existing [d1024 training revision](https://github.com/marin-community/marin-logbooks/commit/fc1301bb184c2c426c55b1effd993cb070cab43a), long weight 16, growing attention, same published step 40,941, data order and optimizer state as the 254-update run. Set `--lr-multiplier 4 --updates 64 --at-update 4 --at-update 8 --at-update 16 --at-update 32` for fb20a7f7. Before scoring any fast updates, predict its absolute 4K, 64K, full, G64 at 4/8/16/32 by reading the regular trajectory at 16/32/64/128. Approximate 64 by 254. This is a deliberately simple matched-dose hypothesis. Compare to reading the same update, and test the practical .0005 joint threshold. Check early and late separately. The two runs differ by about 4× in tokens at matched dose.

### 2026-12-23 22:43 UTC - A clean 262K training effect and a test across learning rates

On the original 24 books the rate model calibrated through update 128 for 16× growing at d1536 predicted G64 .010943 at 512 and .011162 at 754. It measured .011581 and .011182. The raw-step inverse-root predictions .010950 and .011174 worked just as well. From the 128 value of .009679, both clocks beat holding. At 754 predicted 64K and full losses .846578 and .835416 vs .846676 and .835493. The smaller error at the longer horizon reflects the late decline in G64 on these books. On the 72 other books gain **rises** .000547 [−.000331, .001422] over those last 242 updates.

**Same attention, 72 books.** Use QK 1.66, linear log scale .10 above 32,768 keys throughout. The .75 models average each FP32 parameter with its published 65K parent, assigning 75% to the 754-update checkpoint. These are the `rb262` and `irb262` e100 rows. Measure by `paired_effect` at a fixed 4K/16K/32K/64K/128K reference over repbooks262. The table shows losses and gain in BPB.

| d1536 | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | .844884 | .833505 | .823905 | .822747 | .001158 |
| 4×, .75 | .845134 | .833706 | .822730 | .817346 | .005385 |
| 16× growing, .75 | .844637 | .832822 | .821808 | .816183 | .005626 |
| 16× growing, 1 | .845658 | .834070 | .822571 | .816211 | .006361 |

The 16× .75 treatment improves full by .006564 [.004916, .008344] and adds .004468 [.003275, .005759] G64 vs frozen. Relative to 4× .75 it improves full by .001163 [.000505, .001846] but changes G64 by only +.000241 [−.000358, .000831]. At the training attention of each recipe, comparing the two 754-update checkpoints directly gives −.001297 full and +.000838 G64, with the latter interval touching zero. The .75 treatment is promising on 72 but marginal on the initial 24, where Δ4K is +.000869, Δfull −.007687 and ΔG64 +.007333. Check at d2048. Do not mix the shared-attention estimate with one that includes retuning the parent.

**D2048 protocol.** Using [train28](https://github.com/marin-community/marin-logbooks/commit/d32f0c33220c3ccd126d27fca7bc723aa4d0b982) at fixed inherited attention, continue e06c562e to 128 (74b57db0) and compare against `--lr-multiplier .25` to 256 (b135d21a). Both start at step 224884. Save 8, 16, 32, 64, 128 and final. Use `matched_exposure project` after the first 32 updates in each run, **before evaluating later points**. Fit 4K, 64K and full loss, G4 and G64 on 24 books. Interpolate d1536 changes in log cumulative learning rate at 32/64/128/256/512/754. Compare matching raw updates, local inverse root, and holding. Verify 64 and 128 at default, 64/128/256 at the lower rate. Record the worst absolute error across outputs and paired differences with the proposed clock. Require ≤.0005 for reliable allocation. With `contrast` test 32 vs 128 and 64 vs 256. A reproducible contrast above .0005 falsifies practical equivalence across rates. Repeat the endpoint contrasts on other books and projects with 16K included. This tests rate plus token count, with equal schedule dose only approximately.

Also compare the original 4× and growing 16× at the default rate through 32 (cd10bd4f and 869f8c8e) using the same staged parent. Contrast separately at trained and fixed evaluation attention. At d1024 use `probe` for the already registered 4× rate test. Six synthetic exposure tests passed locally.

**Inference rejection.** [Adaptive copy](https://github.com/marin-community/marin-logbooks/commit/2c222524638f9559c0f2a1a82299807c73389609) failed at d2048 standard 512. ΔG4 is −.000115 on development, −.000094 on 72, −.000109 [−.000124, −.000092] on 238, where the corrected policy also loses .000083. Qwen loses .000102. The matched gain gap changes by +.000007 [−.000017, .000037]. Exact repeats are where the models differ. More probability for their followers is insufficient.

### 2026-12-23 22:45 UTC - Numerical targets for the d1024 rate probe

Before launching the fast scores, run [matched_exposure](https://github.com/marin-community/marin-logbooks/commit/e9442a713ca4ccd076578852c2d1694c890624ab) with the 24 long books, `probe --equal-steps FILE1 --equal-dose FILE2`, using the 262x16g files at t and min(4t,254). Each tuple below is 4K, 64K, full, G64 in BPB. G4 is the first minus third. Add `--verify` with fb20a7f7 at t. Report the worst absolute error over the five quantities. A small worst error matters for stopping.

| Fast step | Equal step | Equal dose |
| ---: | --- | --- |
| 4 | .993572, .976320, .982125, −.005805 | .993967, .976857, .975483, .001374 |
| 8 | .992815, .975186, .978841, −.003655 | .994129, .976762, .973449, .003313 |
| 16 | .993967, .976857, .975483, .001374 | .995961, .977276, .974269, .003006 |
| 32 | .994129, .976762, .973449, .003313 | .993583, .974564, .967817, .006747 |
| 64 | .995961, .977276, .974269, .003006 | .993633, .973941, .967022, .006919 |

### 2026-12-23 22:52 UTC - Direct replication, matched controls and the 4× growing forecast

**D1536 4× growing.** Use `horizon.fit` on the 79 at 8,32,64,128 with d1024 4g at 128 and the respective future checkpoint. G4 .030263 held, .031681 and .032194 by increment at 256/512, .031044 and .031453 by blend. The blended 4K/full predictions are .588529/.557485 and .588271/.556818. At 128 on the growing CP4 layout the 4×→16× change is −.000345 full [−.001043, .000339], +.000044 at 4K, +.000388 G4 [−.000183, .000944]. The 512 test of the 16× stopping decision remains separate.

**Synthetic training replication.** On the 189 real OpenAI MRCR prompts at d1024, the matched weight and swap runs give full answer perplexity 1.11825 and 1.11539. Averaging the two checkpoints gives 1.11510 (Δfull −.000845 BPB [−.001049, −.000656] vs weighting). The unmodified control gives 1.11827. On the original 79, raw swaps cost .001859 BPB full and .002809 at 4K. Averaging gives Δfull −.000304 and Δ4K +.000483. On 72 other documents the average costs .000778 [.000172, .001392] full and .000936 at 4K. On the separate actions full improves .002400. This misses both the .001 MRCR target and the .0005 natural-loss guard. Do not scale this recipe. At d768 on AgenticBPB the .5 average beats a .5 average of ordinary and reweighted training by .000398 full, with a .000382 increase in G4 and a .000059 increase in G16.

**New test on the frozen model.** Use `sparse_bonus train` on d768, direct growing 16×, 128 updates. Use the frozen 512 intact 65K rows from rows-s170-512-a, screened for evaluation overlap when built. Also exclude matches with 64-token anchors from crossbooks65 and project65. Sample 512 supervised positions beyond 16,896 in each remaining training row. Reserve the last eighth of rows as a diagnostic. Fit for six epochs, seed 169. No updates on evaluation panels.

Score the 79 with `sparse_bonus score --policy`. Take the union of eight nearest past states and eight matches by suffix length and state similarity. Require every historical follower to be at least 16,896 tokens old. Predict a bounded logit change for each distinct candidate. Charge the change in probability normalization on **every** label, including misses. Compare to a learned scalar on the same candidates and a network trained on rotated historical bindings. Rotation preserves keys but can change candidate support. Compare to the two-view policy (.25 here, .125 on d2048). Both 4K and 16K must stay identical. Look for at least .0005 lower full BPB with a paired interval below zero and a benefit vs both controls. Also test d2048 standard 512 directly if the diagnostic shows any benefit. Check 72 and 238 for transfer. This adds a retrieval bank and output layer at evaluation, priced separately. Five CPU tests passed including two-device tests. The full test run started before this change passed 427 tests with one skip.

**Fresh scaling test.** Span sizes and held horizons with a single direct 16× growing recipe. Use train38 for d1536 (0ac666d2), mesh 4 4, 65K directly after 4K at step 90,767. Keep the d768 and d1024 schedules of 768 updates with 8/32/64/128/256/384/512 saves. No d2048 outcome enters fitting. Measure the same p65 panel plus crossbooks65 (96) and project65 (142). On the two latter panels use 4K, 16K and full. These do have d2048 results already. They have no results for the three smaller widths.

Use d768 and d1024 as donors in that order, with the nearest smaller donor primary. First predict from 8/32/64/128 with 256/512/768 withheld. Use the earlier half blend of the inverse-root regression and the donor increment. Also test holding, log, inverse root and the increment alone. Compare the development and 238 panels at an equal domain weight, reporting G4, G16, recent losses and full. Primary horizon is 128→512. Report the realized maximum error of 4K, full and G4 against .0005. Freeze d1024 before scoring its later points. D1536 is the prospective width. Check whether using the same donor and recipient documents matters by comparing to transferring a donor change measured on the 79.

### 2026-12-23 23:10 UTC - One prospective early stop succeeds on the point estimates

For d1536 16× growing on CP4 the 256-origin blend picked 256. At 512 the 4K, full and G4 values are .588112, .556141 and .031971. The observed 256 penalties are −.000049 at 4K, +.000391 full and .000440 in lost G4. All fit under .0005. This is a measured 2× reduction in **65K updates** within one trajectory. There is no separate timestamp for 256. We ran through 512 to check the call. This does not bound differences across restarts or documents.

D1536 4× growing measured G4 .031020 at 256 against .031044 projected at 128. For 512 after seeing 256 the blend in `horizon.fit` gives .588191/.556941/.031250. Holding gives .588431/.557411/.031020. Transferring d1024 alone gives .587859/.556326/.031533.

**Fourth point from three.** On the 15 completed staged 65K curves the mean absolute G4 error of regressing on log updates at 64/128/256 and predicting 512 is .000351. Holding gives .000692. Using all five earlier points in that log fit gives .000656. The three-point fit is retrospective. For the next d1536 4× growing at 512 freeze .588519/.556548/.031971 from those three points. This predicts continuing to 512. Repeat at 4× and 16× standard on CP4, then on the direct series and the 238. Test the same form against holding and inverse root on each rolling triple. Also fit across widths separately.

**Direct extrapolation.** Use `direct_transfer` for the protocol at 22:52. Use only 8/32/64/128 from d1024 until the three forecasts on the new panel are saved. The code checks the checkpoint origins, pilot IDs, inference settings and the digest of each panel. Six tests passed.

### 2026-12-23 23:13 UTC - D1024 direct on the 238 documents, before seeing future scores

[Direct transfer](https://github.com/marin-community/marin-logbooks/commit/dcad8db9e2d076772e3bf9b44d98832af368ff57) to d1024 with d768 as donor. Equal book and code weight. This panel has no scored d1024 endpoints above 128 yet.

| Predicted at | 4K | Full | G4 | 16K | G16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | .644044 | .602374 | .041670 | .630788 | .028414 |
| 512 | .642887 | .600717 | .042170 | .629222 | .028505 |
| 768 | .641837 | .599222 | .042614 | .628009 | .028787 |

Other 512 G4 forecasts are .040857 held, .044370 log, .041589 inverse root, .042751 increment, .042363 with the development donor in the blend and .042496 transferring the development blend change. Test 256 next. Before 512 also make the three-point log forecast.

### 2026-12-23 23:15 UTC - Extrapolate budgets and widths separately

Run `triple_forecast` on p65, with d768/1024/1536/2048 and raw width as primary, active non-embedding parameter count as sensitivity. Fit the intercept and slope on only three measurements. Evaluate absolute G4, 4K and full errors and errors in the recipe difference vs 4× standard. For 512 also add the mean increment across the three smaller models to a d2048 measurement at 128 or 256. Use matched trajectories for those comparisons. This replays known endpoints. The d1536 CP4 4× growing forecast above remains prospective.

The four recipes form a controlled factorial comparison at each width. They do not choose a width-specific optimum. The d2048 16K parent uses a shorter extension, and growing attention at d1536 uses a different layout. Always distinguish a test using only smaller models from one that uses a short target-width run. For a budget decision allow losses up to .0005 higher and G4 up to .0005 lower. For accuracy report absolute errors.

### 2026-12-23 23:20 UTC - Timing, model size, and a direct three-save test

The d1024 direct blend at 256 on 238 met the 4K and full tolerances but missed G4 by −.000665. At 512, from only 64/128/256, freeze these forecasts before scoring. Regress loss on log update or inverse square root of update with an intercept. Use paired bytes as in `direct_transfer`. The original 128-origin forecast remains primary.

| 238 documents | 4K | Full | G4 | 16K | G16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry 256 | .644375 | .602040 | .042335 | .630826 | .028787 |
| Inverse root | .644444 | .601459 | .042985 | .630514 | .029055 |
| Log | .644435 | .600778 | .043657 | .630159 | .029381 |

The [three-save replay](https://github.com/marin-community/marin-logbooks/commit/01c12cd7688a16b2d1875a4c9e7fcc159fbddd4c) across 55 targets found inverse-root G4 MAE .000521 vs .000772 held. The paired improvement is .000252 [.000126, .000310]. Log wins on the 15 forecasts at 512 but its reduction there spans zero. Across 40 recipe differences the inverse-root reduction is .000028 [−.000094, .000090]. Width-only log MAE .001797 across 23 trials. Anchor at d2048/256 and add the mean 256→512 change from three smaller widths instead. On the three complete arms G4/full/4K MAE becomes .000283/.000380/.000295. Only two arms meet .0005 for all errors. From 128 none do. The 4× growing arm at d1536 is pending at this cutoff.

**What scales.** Use `ladder_schedule` and `lce_continuation` as in `exposure._clock` with the actual optimizer count. 4K budgets scale with active parameters and peak rates follow the Mochiko heuristic. Nominal 65K budgets are 534/1429/4245/10326 for d768 through d2048. The common 512 updates represent 96/36/12/5% respectively. The actual 16K parents received 3349/8960/26619/2048 updates, the last vs 64749 nominal. Thus d2048 starts at 4.891% peak instead of 1.550%. The .31648 control at 128 above underperforms. Compare equal update budget and equal fractional progress on the direct path, starting at 5% peak at all widths.

**Checkpoint timing.** The durable metadata marker in each checkpoint plus Iris task start allows measuring time to a save. From outer task start to save, d1536 CP4 16× growing reached 256 after 1998 s and 512 after 3688 s. The 2× update opportunity corresponds to 1.846× elapsed time. Training proceeded to 512 to check the prediction.

**D2048 direct.** In a retrospective scan of direct updates 2048/2176/2304/2362/2560/3072 against 16× growing staged 2048 + 2048, 2362 is the first to meet all three point limits on p65. Δ4K/65K/G4 = +.000082/+.000317/−.000235. On 238 already scored, +.000063/+.000421/−.000358. The latter full-loss interval [−.000282, .001167] crosses the tolerance. Estimated 1.434× by training FLOPs, 1.734× by tokens. Measured 15341.224 / 10485.985 = 1.463× to the saves including startup. Count full elapsed time of any preceding segments. GPU task time through the saves is 260.238 / 183.426 = 1.419× on GB200. The shorter staged 2048 + 512 finishes in 8604.28 s and is faster still. Check whether the larger margin at 3072 repeats on 238. Keep the earlier fixed equal-FLOP and equal-token tests separate.

### 2026-12-23 23:25 UTC - A direct, matched-schedule forecast

All widths begin 65K at the 4K endpoint with 16× growing. Use `normalized_transfer --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz --recipient d1536 --origin 128`. The primary normalized prediction adds the mean change between matched fractions of the 4K schedule on d768 and d1024. Use linear interpolation in log updates within observed saves. Compare equal raw steps, nearest smaller donor, an integrated LR clock, the three most recent local observations (inverse root and log) and holding. The two normalized clocks differ by less than .031 donor updates on the pilot grid, so agreement does not discriminate the mechanisms. Repeat with origin 256. Predict 512 as primary, plus 256/768 as available. Score each held target only after saving the forecast. Also replay earlier d1024 and d2048 outcomes, using no d1536 data initially. Where absolute budgets lack support, report which donors and checkpoints were used. Four synthetic tests passed.

**Timing interpretation.** The earlier 2,048-origin rate forecasts predict the first direct pass of the longer staged target at 3,072 on the tested grid. At 2,362 they predict +.000532 short, +.000453 full and +.000079 G4. At 2,560 the short penalty forecast is still just above .0005. This replays a decision on frozen forecasts. Against the shorter staged 2,048 + 1,024, direct 2,362 costs approximately the same FLOPs, 1.048× less elapsed time and 0.997× the speed by GPU-hours. The 3,072 p65 observation passes vs the longer staged target at 1.138× measured elapsed speed.

### 2026-12-23 23:27 UTC - Avoid a cancellation and test long vs recent confidence

On the 238 additional samples d1024 direct at 512 measured .642366/.599470/.042896 (4K/full/G4). The prospective local inverse-root forecast errors are +.002078/+.001989/+.000088. The log errors are +.002068/+.001308/+.000760. The 128-origin blend missed all three absolute targets. G4 can look well predicted through cancellation. For 768 the log model using only 128/256/512 now gives .642046/.598400/.043646 vs .642425/.599039/.043386 inverse root.

D1536 16× standard on CP4 from 128, predict 256 and 512 with the same d1024 blend (.587623/.556884/.030738 then .587207/.555988/.031219). These entered as a check on previous CP1 measurements with a different layout.

D768 learned retrieval gives ΔG4 +.001226 [.000330, .002218] on 72 and +.002759 [.002017, .003542] on 238. At d2048 on the 79 it gives +.000169 [−.000031, .000385], with only +.000138 on top of the two-view policy. To test whether the large model already uses this information, use `calibrated_bonus` on the same screened 512 training rows at d2048 standard 4× 512, then d768 direct 16× growing 128. Use the final 512 positions together per row. Include probability changes between the 4K and long view of each candidate in the proposed head and mask those features in the control. Train on the first 6/8, reserve 1/8 for fitting the interpolation weight with native probabilities in two repetition bins, then diagnose on the last 1/8. Compare calibrated vs native first, contrast vs control, and calibrated vs calibrated_control. Require a .0005 reduction in full loss with no regression on code and no change through 16K. Include the extra recent replay in the cost. Five focused tests passed on two logical devices. This is a separate inference intervention.

**Normalized transfer.** At [524d9af](https://github.com/marin-community/marin-logbooks/commit/524d9af39a2f3a6b8f658c11ed57171c534994ad), add --recipient d1024 or d2048 and --verify with supported targets through 768 or 3072. Matching fractions instead of raw steps reduces the maximum 512 error at d1024 from .003841 to .001995 starting from 128 and from .002699 to .001162 starting from 256. At d2048 the 256-origin log fit predicts G4 .032508 vs .032493, with a maximum error .000542. The fractional change predicts G4 .037183 at 3072, overshooting by .001840. The 4096 forecasts from 128/256 are .039180 and .037931 vs the later calibrated .036109 from 2048. These 4096 values were fixed before scoring that point.

### 2026-12-23 23:43 UTC - Completing the fourth-point test and pricing an early stop

The held d1536 CP4 4× growing result is .588357/.556777/.031581. The log forecast using only three points errs by +.000162/−.000229/+.000390. Continuing beyond 256 was correct, since ΔG4 +.000561 and Δfull −.000634 both exceed .0005. On the two CP4 standards, hold and blend from 128 forecast G4 .029826 and .030209/.030956 at 4×, .029996 and .030738/.031219 at 16×. Use the verified d1024 parent links for the 4× series.

Across the complete staged 65K grid, 512 G4 MAE is .000353 log vs .000409 inverse root and .000684 held. Using D768, D1024 and D1536 to predict D2048 directly at 512, log width gives .001560. Taking 256 D2048 updates and adding the three smaller changes gives .000294/.000490/.000344 (G4/full/4K). Across all 56 rolling tests inverse root gives .000512 vs .000768 held. Run `recipe_savings` on the same paired curves to replay a 128-origin blend and a 256-origin local log fit with tolerance .00025/.0005/.001. Report both the recipe’s own endpoint and the same-width standard 4× result at 512. A pass on any single metric cannot stop the run.

On the 238 at d1024 direct 768 the updated log forecast at 512 passes (4K/full/G4 absolute errors .000280/.000439/.000158). The earlier 128-origin blend misses every horizon by the joint rule with maxima .000665/.001247/.001261 at 256/512/768. D2048 direct at 3386 actually got .035949 vs .035912 from 2048, but the forecasts of both losses missed by almost .001. At estimated equal FLOPs vs staged 2048 + 2048 the differences are −.000547 short, −.001090 full [−.002208, .000001], +.000543 G4 [−.000534, .001696]. Check transfer on 238.

**Scaled terminal treatment.** Compare the direct run with an FP32 midpoint of two saves from the same training job. First test 128/256 and 512/768 on d768 and d1024, 512/768 on d1536, and 1850/2048 and 1536/2048 on d2048. Keep QK 1.48, log scaling .20 from 16384, 16× exposure and all ordinary heads. This changes the final weights at zero extra training steps. It uses extra checkpoint I/O. Compare 4K, 16K, 65K loss and gains at fixed final budget on the 79, and verify useful treatments on 72 or 238. Test the average of two independent shuffles separately at d1024, 4× and 16× growing at 128/256/512. Charge both shuffles in those tests. Compare with twice as many updates on the first shuffle.

Ten interpolation tests (including the temporal path and the cross-variant step check) and four synthetic savings tests passed locally.

### 2026-12-23 23:51 UTC - Scaling the terminal schedule and a direct test at d1536

Freeze the following forecasts in BPB from the d1536 direct prefix through 128. Each triplet lists 4K loss, 65K loss and their difference G4. The development panel uses 79 books and projects. The other 238 consist of 96 different books and 142 different projects. Weight book and code equally after pooling bytes within each. All runs use 16× growing attention with a direct 4K handoff.

| Panel and method | 256 | 512 | 768 |
| --- | --- | --- | --- |
| 79, raw change from d768 and d1024 | .597811/.569084/.028727 | .594461/.564558/.029903 | .593721/.562699/.031022 |
| 79, same fraction of 4K steps | .598376/.568981/.029395 | .596788/.565819/.030969 | .596731/.564768/.031963 |
| 79, d1024 blend | .598753/.569990/.028763 | .597683/.567645/.030038 | .597839/.566660/.031180 |
| 238, d1024 blend | .572418/.537125/.035293 | .571346/.535357/.035989 | .571015/.534389/.036626 |

For 32/64/128 → 256 the local log fit predicts .598224/.567806/.030418 on 79 and .571462/.535573/.035889 on 238. Inverse root gives .598531/.569651/.028880 and .571847/.536908/.034940. Run `normalized_transfer` and `direct_transfer` before verification. Also keep the d768 blend as a sensitivity test. Compare against holding the d1536 observation. Score both the errors for G4 and the largest absolute error across all three. Examine 16K loss separately.

For the staged d1536 CP4 standard controls, the blends from 128 predicted .588128/.557919/.030209 at 4× and .587623/.556884/.030738 at 16× for 256. Measured .588259/.557973/.030286 and .587588/.556852/.030736 respectively. Predict 512 from 256 as follows.

| Exposure | Log | Inverse root | Blend |
| --- | --- | --- | --- |
| 4× | .588316/.557076/.031240 | .588298/.557429/.030869 | .587968/.556986/.030983 |
| 16× | .587350/.555739/.031611 | .587526/.556315/.031211 | .587283/.556142/.031141 |

**Terminal decay experiment.** Let the direct budget at d1536 and d2048 be 20% of the nominal 65K-only allocation rounded to 256 updates, giving 768 and 2048. For the smaller widths use the existing 768 endpoint as a duration control. Use 10% of the pilot budget rounded to 64 steps as a linear cooldown ending at 1.55% of each parameter group’s peak. Hold the model, data order, attention, exposure, main schedule before the tail and number of trained tokens fixed. Retain all optimizer moments. At d768/1024/1536 use `--cooldown 512 64 .0155` and at d2048 use `--cooldown 1850 192 .0155` on the original unsplit direct run. Count replay and restart cost separately from the final model’s training cost.

The d2048 working projection vs direct 2048 is −.000290/−.000225/−.000065, hence +.000299/+.000477/−.000178 vs staged 2048 + 2048. The full-loss projection lies only .000023 inside the point tolerance. Compare with the FP32 average and the standard direct endpoint. Check the predicted 1.15× token savings vs direct 2362 on the 238 as well as development, including uncertainty. Tests cover restart with an actual optimizer state, final parameter updates, four plan identities and pointwise schedules.

### 2026-12-23 23:56 UTC - Forecast from the parent without a 65K pilot

Test whether normalizing by each parent’s language quality improves the three-width result. This is a replay of already measured endpoints. Define a native parent vector of 4K BPB, 16K BPB and the difference. Add the mean change to the 512-update 65K endpoint observed on the smaller donors, using the same 79 documents and the same recipe at each width. Compare with the nearest donor change, log width, nearest endpoint, the unmodified parent and replacing the parent with a matched 65K pilot at 8/32/64/128/256. D2048 has a shorter 16K parent, so also test d768/d1024 → d1536. Use `parent_transfer` with `--last-anchor 256`, then `--verify`. Rank by average of each recipe’s largest absolute error across 4K, full and G4. Paired intervals account for document sampling only. Three synthetic tests passed.

**Temporal averages.** On 79, averaging d768 direct 512 and 768 reduces 4K and full losses by .001843 and .001316 vs 768, lowering G4 by .000527. D1024 reduces losses by .001936 and .001052, lowering G4 by .000884 [−.001464, −.000302]. D2048 at 1850 and 2048 reduces losses by .000296 and .000012, lowering G4 by .000284 [−.000933, .000339]. Verify with a wider interval and compare the cooldown independently.

**Allocation replay.** With .0005 tolerance against 4× 512, the 128-origin blend forecasts five early matches. Three pass, two fail, one is missed. The 256-origin log fit covers 16 combinations instead of 12. It predicts eight early matches while five were available. The same fit against each recipe’s own 512 endpoint calls two early stops, both false, and misses three actual opportunities. These counts assess the utility of forecasts for scheduling. A low average G4 error alone cannot establish reliable savings. See `recipe_savings` for tolerances, paired pass rates and costs including pilot steps.

The [launch manifest](launches.md) is current through 23:52 UTC (1,632 attempts).

### 2026-12-24 00:07 UTC - First prospective transfer using a scaled budget

Direct d1536 256 measured .598482/.569154/.029328 (4K/full/G4). The [128-origin forecasts](https://github.com/marin-community/marin-logbooks/commit/4282fb5dfe3debefd9dc179a866d6be6b8431fdb) using a common fraction of 4K training got .598376/.568981/.029395, with maximum error .000173. At equal raw steps the maximum error was .000671. Local inverse root, log and holding gave .000497, .001348 and .002936 respectively. The fraction scales the location on the curve at which the two donor changes are measured. The training treatment is a separate test.

The d1024 blend on 238 predicted .572418/.537125/.035293, measured .572245/.536703/.035542. Maximum error .000422. The raw three-save log and inverse-root fits miss the .0005 guard. Score the same two-donor, scale-normalized predictions on the 238 using donor scores at 8, 32, 64, 128, 256, 384, 512 and 768 after completing that ladder. The 256 measurement is known for this replication. Keep the 512 and 768 targets blind.

Update the forecasts from 256, retaining the original forecasts as primary.

| 512 forecast | Development | Other 238 |
| --- | --- | --- |
| Local inverse root | .598382/.567612/.030771 | .571980/.535393/.036587 |
| Local log | .598160/.566170/.031990 | .571823/.534384/.037440 |
| Donor fraction | .596893/.565992/.030902 | pending |
| Donor raw | .595132/.564628/.030505 | pending |

From 256 to 768 the fraction transfer gives .596837/.564941/.031896 on development.

**Parent normalization replay.** With no 65K pilot, parent-relative transfer improves d2048 gain MAE at 512 from .001560 (log width) to .001195. D1536 improves from .002976 to .001314 with only two donors. At neither size does a recipe match .0005 for all metrics. D2048 full MAE improves sharply from .021847 to .000614 since we already know its 16K quality. The following errors are means across the four recipes. Joint is the mean of the largest absolute error per recipe.

| D2048 observation | 4K | Full | G4 | Joint | Within .0005 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16K parent | .001182 | .000614 | .001195 | .001496 | 0/4 |
| 8 | .000536 | .001556 | .001680 | .001886 | 0/4 |
| 32 | .000311 | .001063 | .000947 | .001160 | 0/4 |
| 64 | .000176 | .000650 | .000627 | .000727 | 2/4 |
| 128 | .000230 | .000770 | .000738 | .000869 | 0/4 |
| 256 | .000344 | .000490 | .000294 | .000564 | 2/4 |

Use [parent_transfer](https://github.com/marin-community/marin-logbooks/commit/4982a63f078a28965e4a90f67ebb089bf40265c6) with the registered parent mapping. A longer pilot improves the average, but 128 is locally worse than 64. The shared-document results measure prediction on this distribution conditional on the recorded runs.

### 2026-12-24 00:14 UTC - Matched layouts at d1536 and scaled endpoints at smaller widths

At CP4 the staged 4× standard 512 result is .587970/.557409/.030561 and 16× standard is .587897/.556937/.030960. The frozen blend’s largest absolute errors are .000423 and .000795. The 4× inverse-root fit passed too. The 16× inverse-root and both log forecasts failed.

Holding the layout fixed, growing attention adds .001020 G4 [.000254, .001767] at 4× and .001011 [.000281, .001730] at 16×, with 4K costs of .000388 and .000215. Full changes are −.000632 [−.001260, .000002] and −.000796 [−.001467, −.000160]. Changing CP1 to CP4 in the standard controls alone increases full by .000388 at 4× and .000352 at 16×, enough to matter relative to our .0005 tolerance. Keep CP1 standards in the original replay and repeat the endpoint and speedup comparisons at CP4.

**Scaled training comparison.** At d768 use 128 updates, 24% of the nominal 65K phase. At d1024 use 256 (18%), at d1536 use 768 (18%) and at d2048 use 2048 (20%). On each, compare an ordinary endpoint and a linear cooldown over the final 16/32/64/192 updates to 1.55% of each peak. The smaller two use the original 768-update parent command plus `--cooldown 64 16 .0155 --cool-to-update 128` (1f69d044) and `--cooldown 128 32 .0155 --cool-to-update 256` (fb8f3edf). The comparison is paired at the same token count. The 768-update cooldown tests at the two smaller widths remain duration controls. Twelve focused training tests passed.

On the separate 238-document direct test, run `fresh_transfer` with both origins 128 and 256. Use the same fractional clock and compare the raw clock and local three-save fits. For d2048 use the exact 4K and full views across the two available score formats. Freeze d1536 at 512 and 768 before reading those scores. The d2048 analysis is a replay. Five synthetic tests passed.

The d2048 direct 3386 comparison (estimated equal FLOPs) on 238 changes 4K/full/G4 by +.000069/−.000333/+.000402 vs staged 2048 + 2048. The interval on full is [−.001028, .000421], G4 [−.000223, .001032]. At direct 3072, full is +.000197 [−.000442, .000880], G4 +.000157 [−.000360, .000702]. The comparison uses native scores without conditional rescaling.

### 2026-12-24 00:19 UTC - A successful direct doubling at d2048, conflicting clock evidence at d1536

The [pre-scoring evidence](https://github.com/marin-community/marin-logbooks/commit/3a6c325e195d0e3ce1789d88b4f5049e48c874d6) on the fresh panel now has the small-model donor saves. Use these predictions for d1536, before evaluating 512 or 768. Triples are 4K/full/G4.

| Origin | Clock | 512 | 768 |
| --- | --- | --- | --- |
| 128 | Fraction | .571512/.534233/.037279 | .571358/.533182/.038175 |
| 128 | Raw | .569961/.533974/.035987 | .568636/.531847/.036789 |
| 256 | Fraction | .571765/.534850/.036915 | .571610/.533799/.037811 |
| 256 | Raw | .570143/.534038/.036105 | .568818/.531912/.036907 |

At 256 the fraction comparison on 238 is retrospective. It missed full by −.000617 vs −.000064 for raw. Raw benefits from cancellation, with −.001385 on books and +.001257 on code. Fraction misses by −.001223 on books and −.000010 on code. Largest absolute error difference, raw minus fraction, was −.000434 [−.000832, .000554] on 238 and +.000498 [−.000818, .001316] on 79. The choice of clock is still open.

**D2048.** At direct 4096 the 2048-origin rate projection was .542327/.506219/.036109. Measured .542343/.506178/.036166. Error at most .000057 vs .001098 holding. The update-based inverse-root fit (.542326/.506213/.036113) also works. Check all intermediate targets. Compared with staged 2048 + 2048 at equal token count, Δ4K/full/G4 +.000364/−.000396/+.000759 on 79. On 238 the differences are +.000118/−.000468/+.000586 with G4 interval [−.000016, .001171]. D2048 direct G4 .038627 vs Qwen3.5-2B-Base .056466, with full BPB .478949 vs .557070. Direct G4 rises to .040646 after the existing conditional correction. The 189 real OpenAI MRCR answer bodies show a tradeoff. Direct raises full perplexity to 1.040952 vs 1.038908 for staged. The paired change in full BPB is +.000589 [.000400, .000786].

**Alternative treatments.** Averaging two independent d1024 16× growing shuffles at 256 loses to one at 512 by +.001090 full and −.000890 G4, charging both shuffles. The 4× standard also loses by +.000738 full and −.000844 G4. On d2048 direct, the temporal average at 1536/2048 changes full −.000118 and 4K −.000586, reducing gain by .000468.

The calibrated lexical head improves full on 79 at d768 by .004489 [.003216, .005910], at d2048 by .000583 [.000270, .000888], with short and 16K unchanged. At d2048 the fixed-candidate control isolates .000446 [.000160, .000731] from recent-context features. Adding this head on top of the existing conditional correction changes full +.000048 [−.000151, .000266]. Verify on 238 before further scaling. Do not add the two gains.

### 2026-12-24 00:25 UTC - Direct speed at equal tokens and a learned cache control

**Measured time.** The two segments of d2048 direct through 4096 took 17,836.985 seconds to the durable save, versus 15,341.224 for the equal-token staged run. Ratios (reference/candidate) are .827× estimated training FLOPs, .860× elapsed, .828× GPU task-hours. The more expensive long sequences explain why matching token count cannot be read as matching compute.

**AgenticBPB.** Over the same 16,386 calls, direct minus staged at equal tokens is +.000444 recent, +.000397 [.000262, .000521] full and +.000047 [−.000092, .000277] G4. The 16K loss increases by .000780. As with real MRCR, retain the staged reference. For direct at 4096 the frozen inverse-root forecast was .054883 gain, .125512 full and .180395 recent. Actual .055536/.125534/.181070. G4 on the real MRCR answer bodies was .396891, vs inverse-root .397454 and .396203 held. Holding answer perplexity at 1.041361 beats the inverse-root forecast 1.037245. Measured 1.040952.

**Matched layout.** Repeat `triple_forecast` and `recipe_savings` with `--matched-cp4`. Only d1536 standard changes. Use all six saves at CP4 and keep the original donor-selection rule. Compare 512 and the matched 256 stopping opportunity against the primary replay. Nine focused synthetic tests passed.

**Learned retrieval.** At d768 the calibrated lexical head also improves full on the other 238 documents by .003572 [.002896, .004289], but only .000864 beyond the matched control. On the earlier book and package holdout the changes are .002035 and .000568. The uncalibrated continuous cache was harmful in earlier transfers. Test whether a gate can select useful semantic and lexical probabilities. Use `joint_cache` on d768 direct 128 and d2048 standard 512. For each model fit on the screened 512-row archive, excluding 64-token matches to the fresh panels. Sample 512 predictor positions per row. Retain the last eighth as a training diagnostic. At each query, use only historical followers at least 16,896 positions old. The semantic distribution uses 64 nearest final hidden states. The lexical distribution pools all ties at the longest matching suffix (2 to 16 tokens). The learned mixture retains at least half the native probability. Controls are a constant mixture, each expert alone, and rotated historical followers. Normalize the whole distribution, including misses.

Compare on 79 against native with unchanged 4K and 16K. Treat ±.0005 full BPB as material. If useful, verify on 238 and test complementarity with the fixed conditional correction, which shares a repetition signal. Three CPU tests pass, including normalization over the entire vocabulary, future-token perturbations, and split independence. A synthetic two-device 65K forward also passed. The initial zero-mass gradient failure was fixed before launching.

### 2026-12-24 00:36 UTC - A second prospectively tested doubling and a test at 262K

**Transfer.** On 238 documents from d1536 256 to 512, the scaled budget predicted .571765/.534850/.036915. Actual .572022/.534745/.037278. Largest error .000363, compared with .001880 transferring equal steps. Difference −.001517 [−.002170, −.000452]. Local three-point log gets .000361 and inverse root .000691. On 79 documents those four errors are .000829/.002371/.001308/.000879. The scaled estimate of G4 is within .0005 on both sets, but the development losses miss. From 128 on 238, the scaled G4 forecast .037279 missed by just .000001, with both 4K and full errors slightly above .0005. On 79 it predicted .030969 vs .030683. At d2048, from 256 to 4096, the scaled transfer from d768 and d1024 misses full by −.003987 on 79 and −.002064 on 238. One-step performance is an unreliable guide to very long extrapolations.

Freeze local d1536 forecasts from 128/256/512 to 768. On 79 the three-point log prediction is .597070/.565179/.031891, inverse root .597319/.565915/.031404. On 238 log gives .571921/.533726/.038195, inverse root .571978/.534260/.037718. Keep the previous two origins.

**Parallel layout.** With CP4 throughout d1536 the log fit using the previous three observations predicts 512 G4 with MAE .000374 vs .000662 held. Log width predicts d2048 with MAE .001675, and mean smaller-model change from 256 gets .000280. The qualitative forecast result survives. Absolute speedup opportunities depend on the controls. At d1536 vs 4× CP4 standard, 16× growing reaches all three point thresholds at 128 (4× by updates), 16× standard and 4× growing at 256 (2×). Using the 16× growing run’s own endpoint gives 2×, as before. D2048 still offers no 2× opportunity against its standard 512 run.

**D2048 at 262K.** At 32 on the first 24 books the inherited 16× model improves G64 over its parent .001545 [−.000740, .004334], with 64K and full penalties .002533 and .000988. Check 75% interpolation, other documents and the quarter-rate run. Lock the `matched_exposure` estimates from 8/16/32 before starting the continuation.

| 262K updates | Method | 4K | 64K | Full | G4 | G64 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Measured | .769038 | .746794 | .736497 | .032541 | .010298 |
| 64 | Exposure | .769093 | .746494 | .735114 | .033978 | .011379 |
| 64 | Steps | .770639 | .747761 | .735304 | .035335 | .012457 |
| 64 | Local rate | .769204 | .746027 | .735640 | .033564 | .010386 |
| 128 | Exposure | .768856 | .745933 | .734015 | .034841 | .011918 |
| 128 | Steps | .769419 | .746520 | .733680 | .035739 | .012840 |
| 128 | Local rate | .769322 | .745484 | .735035 | .034287 | .010449 |

**Longer direct extension.** Test whether the d2048 benefit over matched training survives beyond the current domain of the smaller models. Use the same direct 16× recipe from [train47](https://github.com/marin-community/marin-logbooks/commit/d20af9f26608c2dd13714f94c7e94782b13f4e32) and retain optimizer state. At d1024 continue 768 to 896/1024 (9b88341f), at d1536 continue 768 to 1024/1280/1536/1664/1792/2048/2304/2560 (28e69004). Subject to the cost of the 262K experiment, at d2048 continue 4096 in 256-step intervals through 6144 (d3b77102). Match approximately 2.8% of 4K pretraining at the top two widths, while ensuring all smaller donors support both endpoints. This equals roughly 60% of nominal 65K-only training. The direct schedule begins at 5% of peak and uses the combined 16K and 65K decay length.

The primary forecast averages two estimates equally. One adds the mean remaining change in the smaller donors interpolated at equal shares of pretraining. The other fits inverse square root on the recipient’s last three designated checkpoints. Compare against holding, direct log, inverse root alone, the two-point rate method and donor-only transfer. Freeze at 768 for d1536 and 4096 for d2048. Measure absolute errors for 4K, full and G4 separately and require all within .0005. No updates of these forecasts using later results. Also check how the score changes at nominally matched training work.

The [manifest](launches.md) covers 1,709 attempts through 00:31 UTC.

### 2026-12-24 00:44 UTC - What transfers with scale

**Scale the budget separately from the recipe.** The latest direct runs use a common stream construction, 16× weight and a single global attention rule. The peak learning rates and duration follow the Mochiko ladder. The scale-aware stopping and cooldown experiments vary duration with model size. None of those measures whether the best long-data odds or attention parameters change with width. For the longer budget test use `long_transfer` with the frozen blend above. Five focused synthetic tests passed. The equal-step staged ladder also changes the amount of earlier training relative to model size, so avoid interpreting its width effect as intrinsic.

**Inference intervention.** The learned retrieval gate with 64 neighbors and longest matching suffix improves full BPB on the 238 by .004445 [.003179, .005894] at d768 direct 128. It beats the constant gate by .002367, semantic retrieval alone by .000323, lexical alone by .003709 and a rotated-follower control by .004446. With the existing correction on both sides the improvement is .003056. At d2048 standard 4× 512 the development improvement is only .000387 [.000117, .000686], or .000306 with correction. Check d2048 on the 238. The endpoint, training treatment and relative budget also differ between these models.

**262K.** At d2048, inherited 16× after 32 steps on 96 other books vs the 65K parent increases G64 by .001392 [.000355, .002496]. The 64K loss goes up .002228, full goes up .000836 [−.000358, .002028]. On 72 other books G64 increases .001429 and full goes up .000005. On 63 projects G64 increases .000033 and full goes up .000553. The gain estimate on books still needs the shorter-loss guard.

### 2026-12-24 00:52 UTC - Does the best mixture change with size?

**Cooldown.** D2048 direct at 2048 with 192 final steps of linear decay yielded .542285/.507063/.035221 on 79. Relative to the unmodified run, the forecast change was −.000290/−.000225/−.000065 and measurement was −.000283/−.000212/−.000071. The .000490 full-loss cost vs staged 2048 + 2048 passes the .0005 point limit by .000010. On the other 238, the change vs unmodified direct was −.000542/−.000643/+.000101, with gain interval [−.000165, .000378]. The cost vs staged was +.000298/+.000600/−.000302. This fails on full loss. Compared with direct 2362 it differs by +.000235/+.000179/+.000056 on 238. The cooldown is a plausible cheaper way to reach the 2362 model but the intervals extend outside tolerance. At the scaled d768 and d1024 stops on 238, full improved .000406 and .000464 while gain fell .000125 and .000160.

**Training intervention.** Run the direct 4K to 65K path from [train47](https://github.com/marin-community/marin-logbooks/commit/d20af9f26608c2dd13714f94c7e94782b13f4e32). Vary length odds within each Harrier cell only. Use the same growing attention, 4,194,304 tokens per update, original optimizer state, size-dependent schedules, CP4 at d1536, and GB200 at d2048. The earlier d512 sweep saw saturation beyond 16×. Test whether shorter samples protect the smaller models from forgetting, and whether the best odds shift with size. This changes no shared datasets.

| Width | Save updates in the new pilots | 4× | 8× |
| --- | --- | --- | --- |
| d768 | 8, 32, 64, 128, 256 | 51b941fa | d08783fd |
| d1024 | 8, 32, 64, 128, 256, 384 | 593fc808 | 0b945e4e |
| d1536 | 128, 256, 512, 768, 1024 | 286a4a74 | 6b7ba32f |
| d2048 | 512, 1024, 1850, 2048 | a8f693b2 | 8008b133 |

Predict each treatment change from direct 16× at the same update. Average smaller models' paired changes interpolated in log steps at equal shares of 4K training. Compare nearest donor, zero change and raw update counts when covered. Freeze before scoring d1536 at 128/256/512/768 and d2048 at 512/1024/1850/2048. Use only earlier widths for the decision. Minimize full loss with at most .0005 cost in either short BPB or G4 vs fixed 16×. Break ties toward the higher weight. Compare with always 16×, always 8× and the best observed feasible weight. Report paired uncertainty, actual constraint failures and single-arm coverage if computing only one new d2048 intervention. The primary selection uses the 79 documents, with the 238 as an independent check of that decision.

### 2026-12-24 00:59 UTC - Train the model to choose among old tokens

**A later extrapolation.** For direct d1536 at 768, the measured 238-panel triple was .571084/.533253/.037832. From 256, fractional transfer gave .571610/.533799/.037811. The gain error is .000021 and the loss errors are .000526 and .000546. The maximum raw-step error was .002266. From 128 the fractional forecast's maximum error was .000344 vs .002448 raw.

**Beyond 65K.** On 24 books at d2048 262K update 64, G64 was .009869, below the .011379 exposure and .012457 step forecasts. Holding .010298 was better. Full loss .736023 vs .735509 in the parent, 64K .745892 vs .744261. The gain over the parent is compatible with zero.

**Choice objective.** The joint retrieval gate at d2048 on the 238 lowers full loss by .000183 [.000055, .000329]. Semantic retrieval alone accounts for all but .000009. To test whether the model can learn to distinguish plausible old tokens without inference changes, take labels whose most recent occurrence is in the same segment at least 16,384 tokens before the predictor. Use up to 128 per row, weighting for subsampling. Add 0.25 times cross-entropy with a detached output head and a fixed token denominator. Compare normalization over all equally eligible token IDs in that prefix with the full vocabulary on the same positions. Keep original language modeling loss, optimizer, data and inference fixed.

Run `--distant-choice restricted` or `unrestricted` on the 16× direct growing prescription. First d768 through 128 (0780f186, e2edaee2), then d1024 through 256 (e6a1080e, 01e80a2e) if informative. Save 8/32/64/128 when interior. Require a full-loss improvement with at most .0005 short cost and improved G4 before promoting. Compare at equal tokens and report any overhead. The six synthetic tests include CP4 normalization and gradients against enumeration, subsampling across layouts and a BF16 optimizer step. Six trainer checks passed. The previous full suite passed 482 tests with one skip. Seven synthetic checks of the separate `odds_transfer` forecasts passed.

### 2026-12-24 01:02 UTC - Register longer direct d1536 predictions

On 79 documents at 768, actual was .597337/.565713/.031624. From 256 the [fraction and raw projections](https://github.com/marin-community/marin-logbooks/blob/3bbe6537fd712d2b48f948745c27f6483608f43e/logbooks/169-mochiko-context/notebook.md) gave maximum errors .000772 and .002945. Raw got G4 nearly exactly because the errors on both losses were almost identical. The analogous 238-panel test favored fractional transfer on all three metrics. The later 128/256/512 log fit misses G4 by .000267 on development and .000363 on 238. Inverse root misses by .000220 and .000114, but misses both 238-panel losses by more than .0008. A good gain fit alone is insufficient for choosing when to stop.

Use [long_transfer](https://github.com/marin-community/marin-logbooks/blob/f8176c10fa740d554eef6d9c26c22bc2b2e32c1c/logbooks/169-mochiko-context/long_transfer.py) with `--recipient d1536` from 768. The SHA-256 of the output before reading any of these scores is `aaa0b3919fa941b082e617da0579d0580da18b8a3bf3c28f971b97420e763fb2`. Compare the frozen blend to simple extrapolations and fixed-fraction transfer. Each triple is 4K/full/G4.

| Update | Development | 238 documents |
| ---: | --- | --- |
| 1024 | .596971/.564943/.032028 | .570504/.532118/.038386 |
| 1280 | .596493/.564105/.032388 | .570203/.531499/.038704 |
| 1536 | .596063/.563355/.032708 | .570103/.531172/.038931 |
| 1664 | .595981/.563107/.032874 | .570018/.530951/.039067 |
| 1792 | .595908/.562882/.033026 | .569940/.530750/.039190 |
| 2048 | .595774/.562482/.033292 | .569800/.530394/.039406 |

### 2026-12-24 01:20 UTC - Predict a stop and distinguish the experiment cost

**Stop at a fixed forecast.** From the [768-origin estimates](https://github.com/marin-community/marin-logbooks/blob/a20f451e895d943a8766a40266436d442fb3ab7e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0102-utc---register-longer-direct-d1536-predictions), match d1536 direct 2048 by stopping at 1792. The predicted Δ4K/full/G4 is +.000134/+.000400/−.000266 on 79. On 238 it is +.000140/+.000356/−.000216. At 1664 the full penalty would be .000625 on 79 and .000557 on 238. Ratio 1.143× by tokens or analytic FLOPs. Using 5,319 seconds through 768 and 6.6 seconds per subsequent step with 180 seconds for restart gives a projected 1.138× elapsed. Expect no saving vs a 1536 endpoint. Run `long_stop` for these endpoints, plus 2560 and the later d2048 6144. Use the earliest feasible stop predicted on development for both panels and exclude later saves in verification. Three synthetic tests passed.

**Charge the retry.** D2048 cooled 2048 vs direct 2362 has a 1.153× token ratio on the resulting model path. Training through the intermediate save at 1850 and then running the fork took 9,091 s (159.8 GB200 hours). The full experiment also completed the unused parent suffix, costing 9,985 s (175.1 GB200 hours). Against the 2362 reference, 10,486 s and 183.4 GB200 hours, the measured ratio is 1.050× by time or 1.047× by GPU hours. Against staged the actual time ratio is 1.536× but that comparison missed the .0005 full-loss target on 238. D1024 short cooldown incurred an extra .846 H100 hours in its failed first attempt. The d1536 fork ran concurrently with the parent for 1,376 s, so actual combined GPU time and elapsed time differ materially.

**262K.** At d2048 128 the inherited model reached G64 .012510 vs exposure .011918 and local .010449. Relative to its parent the 24-book G64 improvement was .003758 [.000901, .007096]. Full improved .001609, but 4K and 64K cost .001407 and .002149. The 64K cost is more than half of the apparent gain. Check the other books, projects and slower rate before drawing conclusions.

### 2026-12-24 01:25 UTC - Quarter-rate predictions and a smoothing probe

At the ordinary rate on the other 72 books, d2048 update 128 increases G64 by .003297 [.001949, .004840]. Full improves .001682 [.000178, .003258]. 4K, 16K and 64K losses increase .001986, .002754 and .001616. On 24, forecast the quarter-rate arm from its own 8/16/32 observations using `matched_exposure`. Values are 4K/full/G4/64K/G64.

| Steps | Transfer by cumulative rate | Transfer by updates | Extrapolate local rate |
| ---: | --- | --- | --- |
| 64 | .769582/.736609/.032972/.748475/.011865 | .769953/.736670/.033283/.748766/.012096 | .768493/.737765/.030728/.747853/.010088 |
| 128 | .768551/.735025/.033526/.747378/.012353 | .768733/.735046/.033687/.747525/.012479 | .768592/.737695/.030897/.747891/.010196 |
| 256 | .768607/.733645/.034963/.747079/.013434 | .768925/.733774/.035151/.747371/.013598 | .768663/.737646/.031017/.747918/.010272 |

**Early choices.** Direct d768 at 128 with restricted vocabulary gave ΔG4 +.000170 and Δfull −.000194 on 79. On 238 these reversed to −.000195 and +.000052, with G4 interval [−.000398, .000008]. Against unrestricted on the same labels, G4 fell .000207 on 238 and full changed by −.000002. Stop the choice intervention. On the length odds check from d768 to d1024, the 79 selected 8× at 32 and 64, while 16× won both measurements. At d1024 128 the smaller-width prediction on both panels is 16×.

**Four saves.** Test temporal averaging on the direct pilot using the same 1.48 QK and .2 global ramp after 16K. [Qiao et al.](https://arxiv.org/abs/2610.29352) average under a constant learning rate. Our training uses decaying rates. Start at d768 and d1024 with 256/384/512/768, then d1536 with those saves and d2048 with 3072/3386/3584/4096. Compare an FP32 mean with the final save, decay fork and the midpoint where available. Report the cost of restoring all four checkpoints separately. Four CPU checks passed, including expert placement and delayed router corrections.

### 2026-12-24 01:27 UTC - Select long-document odds for d1536 at 128

Use [odds_transfer](https://github.com/marin-community/marin-logbooks/blob/f8176c10fa740d554eef6d9c26c22bc2b2e32c1c/logbooks/169-mochiko-context/odds_transfer.py) with `--recipient d1536 --targets 128`. SHA-256 before scoring `3407b1380a7857dc38e99ff9753e2251756af39755c01987367d158bd81b244e`. Apply the development choice **8×** to both panels. It wins 66.7% of paired document resamples on the forecast, conditional on the donors. If selected on the 238 it would win only 27.3% and the point choice would be 16×. Test that disagreement.

| Panel | Δ4K/full/G4 for 4× minus 16× | Δ4K/full/G4 for 8× minus 16× |
| --- | --- | --- |
| 79 | −.001057/−.000139/−.000918 | −.000594/−.000235/−.000358 |
| 238 | −.000523/+.000318/−.000841 | −.000248/+.000088/−.000336 |

At d1024 update 128, 16× won as predicted. The observed 8× differences were +.000230/+.000388/−.000158 and −.000414/+.000035/−.000449. At 32 and 64 the choice from the d768 development curve would have been wrong. The same 16× optimum at these three saves makes a useful control for adaptive selection.

**Other hypothesis.** At 262K update 128 with 75% of the change in weights from the parent, the 24-book G64 improvement is .002266 [.000255, .004686]. Full improves .002202 [−.000049, .004650]. 4K improves .001336 and 64K worsens .000064. Repeat on the other 72 and check whether the 16K window stays stable.

### 2026-12-24 01:33 UTC - Two longer predictions and a test at 1,024

**At d1536 1,024.** On 79 the measured 4K/full/G4 was .597000/.564501/.032499. The frozen blend had maximum absolute error .000470 vs .001212 for holding and .000404 for log. On 238 it was .571387/.532757/.038631. Blend error .000883 exceeded holding .000799, log .000739 and the integrated-rate model .000514. The short view accounts for the largest miss. Limit claims about transfer to specific budgets.

**Extend the table.** Run `long_transfer --recipient d1536 --extended-d1024` with the two later d1024 observations. The first six targets are byte-identical to the original. Digest `b4bcaed4ae8b9c41e9e4580014ee69f792b23ce414785d600e3f48f58bc662ba`. For 2304 the predictions are .595571/.562146/.033424 and .569608/.530056/.039553. For 2560 they are .595293/.561898/.033395 and .569393/.529724/.039670. Stop at 2304 for a predicted 1.111× by tokens, about 1.108× by elapsed including the restart. The inverse-root comparator would stop at 2048.

**Weight transfer.** At d1024 256 select 8× on development (forecast Δ4K/full/G4 −.000478/−.000081/−.000396). The 238 forecast would choose 16× (+.000259/+.000631/−.000373 for 8×). Use `odds_transfer --recipient d1024 --targets 8 32 64 128 256 --verify 8 32 64 128`. SHA-256 `6fee1b73b801c31e3a6dcbeb2d86b4abbffe07a8045fd45b57120fa13647681e`. At update 8 only raw transfer has support.

**262K.** At the default rate, 128 inherited updates improve full .001780 on 96 new books and .000976 on 63 new projects, while worsening 64K .001671 and .000399 respectively. At quarter rate on 24 books the 64-update gain over the 64K view was .010503, below both transfers. Maximum error exceeded .0028 for all methods.

**Other controls.** Averaging four saves at d768 changes G4 by −.001172 [−.001866, −.000527] relative to the final and changes full by +.000050. The midpoint of 512 and 768 beats four-way averaging on full by .001366 [.000741, .002060]. The CPU suite through f8176c10fa passed 500 tests with one skip.

### 2026-12-24 01:43 UTC - Is shuffle noise bigger than the scaling improvement?

**New experiment.** Existing bands resample paired documents. The same models and training shuffle recur in every draw. A .0003 BPB win on these models may vanish when the order of the training data changes. Keep the 4K model, optimizer, length distribution rule, attention, budgets and evaluator fixed. Vary the shuffled training data only. Pair the 8× and 16× arms at each of three seeds. The previous pilots used 65536. The additional seeds are 65537 and 65538. They are new training draws, with shared data and an identical base across seeds. They do not measure variability in pretraining.

Use [train](https://github.com/marin-community/marin-logbooks/blob/d5daec8bfc55831af8d29ee79ff8603c83fa8434/logbooks/169-mochiko-context/train.py) with `--direct-from-4k --phase 65k --attention growing --data-seed SEED --long-weight W --wandb-mode offline --version 2026.12.23`. Set the last save as `--updates` and preceding saves as `--at-update`. The final step is identical across new arms at each width. Pilot suffixes below are in order 8× seed 65537, 8× seed 65538, 16× seed 65537, 16× seed 65538.

| Width | Saves | Pilot ID suffixes |
| --- | --- | --- |
| 768 | 8, 32, 64, 128, 256 | a67c0350 56414960 5c9011ed 7bdfe500 |
| 1024 | 8, 32, 64, 128, 256, 384 | e143041f aa13be90 566a3a62 283eb797 |
| 1536 with mesh 4 4 | 128, 256, 512, 768 | 8bb8a118 611292e3 e92ea023 06371922 |

Score natural 4K/full/G4 on 79 and 238. Compare sample SD among the three paired treatment effects to the conditional document intervals. Report each sign and selection on its own. Two width transfers are possible. Use fractional progress to interpolate the signed paired effects on each smaller width, average over seeds and widths, and apply the existing full-loss choice with short cost and G4 deficit each ≤.0005. Diagnose sensitivity to replacing the single donor stream. Judge the two additional shuffles separately from the original. Since 4× is omitted, this is specifically a test of moving from 16× to 8×. Include the cost of exploratory seeds in the research cost, outside the single-path speed estimates.

**Replication at 262K.** At 75% interpolation on 72 books the full drop is .002523 [.001257, .003854], with 4K/16K/64K costs +.000115/+.001163/+.000240. G64 increases .002763 [.001506,.004121]. On 96 books and 63 projects, weight domains equally. Full improves .001931 versus .001378 at 100% and G64 increases .001797 versus .002413. The 4K/16K/64K changes are +.000716/+.000572/−.000133. The default at 100% costs +.001525/+.001828/+.001035. Fit a quadratic through 0, .75 and 1 on the 159. At .62 the estimated changes for 4K and 16K are about +.00041 and +.00013. Test .62 on those documents and report as reuse of development data. Separately, 24-book quarter-rate 128 vs full-rate 32 yields G64 +.001441 [−.000450, .003451]. At 128 the exposure maximum error .001015 beats steps .001163 and local .003112.

**Four saves.** At d1024 and d1536 four-way averaging reduces G4 by .001561 and .000978 at 768. Both intervals exclude zero. Full changes −.000498 and −.000191, with both intervals crossing zero. Early saves improve 4K by more than they help full.

### 2026-12-24 01:49 UTC - Predictions and actual retrieval

At d1024 256, 8× vs 16× costs .000902 full on 79. On 238 it helps full by .000613 but loses .000561 G4, outside the tolerance of .0005. The reference 16× won at 32, 64, 128 and 256. Run `odds_transfer --recipient d1536 --targets 128 256 512`, digest `9898a1aaedcb5232fe36f88a62274e26b11fe26b1a15afe54d3d95f470e42f71`. Select 8× at 256 (Δ4K/full/G4 −.000299/−.000044/−.000255 on 79, −.000102/+.000270/−.000371 on 238) and 16× at 512 (8× would give +.000265/+.000453/−.000188 on 79 and −.000116/+.000122/−.000238 on 238). Seven focused tests passed for `shuffle_variation`.

On 24 OpenAI MRCR conversations at 262K, score the answer body by teacher forcing with nonce and demonstrations given. With `mrcr_effect` on oracle262, full PPL improves from 1.04713 on the d2048 65K parent to 1.03878 after 128 steps at the ordinary rate and inherited attention. Full BPB falls .014166 → .011703, Δ−.002462 [−.003704, −.001511]. Recovery rises .95988 → .96484. Qwen3.5-2B-Base has .042478 BPB and .89611 recovery. Its G4 is larger, .434909 vs .395594. Use BPB across tokenizers and replicate on more tasks.

### 2026-12-24 01:52 UTC - Test higher odds and additional MRCR examples

The lower direct odds missed the target at d1024. Extend the grid upward. Compare 32× vs 16× using `odds_transfer --above` and keep the earlier 4×/8×/16× test separate. D768, d1024 and d1536 match the 8× update sets (pilot suffixes fc77569f, c91d6455, 30edcb34). Try d2048 at 512 and 1024 (9eb30c4e) if supported by the earlier tests. Ties go to the control. The 16 joint shuffle and odds tests passed.

Run `HF_HUB_OFFLINE=1 uv run --no-sync python -m logbooks.169-mochiko-context.mrcr_replication --length 262144 --per-stratum 12 --exclude /tmp/m169-eval{16,65,262}-v1.jsonl.gz /tmp/m169-repl65-v1.jsonl.gz --out /tmp/m169-repl262-v1.jsonl.gz` on the existing pinned corpus. Require a Marin prompt at least 131,072 tokens, and each tokenizer to fit the full task with answer in 262,144. Target 12 prompts per needle count and distance cell. The 11 focused MRCR checks passed. Compare the unchanged 65K parent, 262K inherited and Qwen at fixed examples. Report separately from natural text.

At d2048, averaging 3072, 3386, 3584 and 4096 improves 4K and full by .001705 and .001388 [.000657, .002118] vs 4096, while G4 changes by −.000317 [−.001002, .000346]. Check the same four on the 238.
