---
title: "Can pruned Mochi 535B serve on one 8x H100 node?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/211"
related_issues:
  - "https://github.com/marin-community/marin/issues/13975"
  - "https://github.com/marin-community/marin-logbooks/issues/160"
research_branch: "codex/211-mochi-reap-h100"
marin_base_revision: "efaca3674a25ad8a00ce66ad90d8192cfc2731ea"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# Can pruned Mochi 535B serve on one 8x H100 node?

## Question and decision criteria

- Goal and why it matters: Mochi has 48 layers with 384 routed experts each. Those experts hold 97.5% of its
  parameters. With 8-bit experts (MXFP8) it needs two 8x H100 nodes. Removing experts could halve that.
- Baseline and alternatives: the baseline is unpruned Mochi with the same MXFP8 experts. The alternatives keep
  288 of 384 experts per layer (25% removed) or 192 (50% removed), chosen by one of two rankings.
- Names: REAP 25% keeps 288 experts per layer and REAP 50% keeps 192. "Average contribution" is the original REAP score
  and "total contribution" is that average times how often the expert is used. Entries before 2026-12-30 17:30 UTC use
  the expert counts, "REAP" for the average and "total" for the total.
- Evidence needed to choose: memory and context space on H100, held-out loss, usable tool calls, and matched chat
  and agentic evaluations of all three models.
- Constraints: a smaller model is not a valid stand-in for Mochi's quality. Raw model replies and training text
  were not read or published; only scores and counts are recorded here.

This notebook was written on 2026-12-29, after the runs. The source was committed locally before each run and was
published here as one commit, `0ac8aca2c702e4be5aabf089c580d552bb23ab7e`, with one change: a storage path in
`experiments/reap/calibration.py` became the `--catalog` argument. Checkpoints, captured records and the
calibration text are in temporary internal storage and are not published. The rankings and per-item scores are in
[`evidence/`](evidence/).

## Baseline

- Date: 2026-12-28.
- Published source revision: `0ac8aca2c702e4be5aabf089c580d552bb23ab7e`, which also contains the MXFP8 export and serving change from
  [marin#13960](https://github.com/marin-community/marin/pull/13960).
- Model: Mochi SFT step 400407, exported with MXFP8 routed experts and BF16 everywhere else.
- Command: `python -m experiments.reap.unpruned_fit` on two 8x H100 nodes, with random weights in Mochi's shapes.
- Result: 57.0 GiB of weights and 101,163 tokens of KV space per GPU at 0.90 memory use. The server did not start
  with a 131,072-token context. It started with 98,304 tokens and gave 261 output tokens/s for 8 requests and 1,302
  for 64 (1,024 tokens in, 256 out).
- Limitations: one short run. Speeds include prompt time, and random weights may route differently from real ones.

## Entries

### 2026-12-28 20:19 UTC - A 192-expert Mochi fits on one H100 node

- Question: do MXFP8 experts run correctly on H100, and does the 50% size fit on one node?
- Command: `python -m experiments.reap.h100_smoke` on one 8x H100 node, random weights.
- Result: vLLM used its Marlin kernel with CUDA graphs on. On a small 4-layer model, MXFP8 differed from the same
  weights in BF16 by 0.010 in mean absolute log-probability (largest 0.18, 3,612 tokens). The 48-layer, 192-expert
  shape used 56.8 GiB of weights per GPU and left 139,520 tokens of KV space per GPU, so one full 131,072-token
  request fits on each GPU. It gave 341 output tokens/s for 8 requests and 1,038 for 64.
- Interpretation: the 50% size is feasible. By the same arithmetic, 288 experts needs about 72 GiB per GPU, which
  leaves almost no context space. That estimate was not tested.
- Decision: test quality before serving real pruned weights.

### 2026-12-28 21:48 UTC - Calibration text

- Question: which text should decide which experts matter?
- Command: `python -m experiments.reap.calibration --catalog CATALOG --blocked HASHES --output OUT`
- Inputs: the V10.1 SFT mix ([#89](https://github.com/marin-community/marin-logbooks/issues/89)), and hashes of
  13-word runs from evaluation prompts. A conversation sharing any such run was dropped.
- Result: 8,192 conversations. By count: agentic coding 30%, tool use 15%, math 15%, chat and safety 12%, code 12%,
  instruction following 8%, science and multilingual 4%, plain text 4%. Another 255 conversations were held out.
- Interpretation: unlike the first Kimi attempt in [#160](https://github.com/marin-community/marin-logbooks/issues/160),
  the text includes assistant replies and tool calls. The mix leans toward agentic work, which matters below.

### 2026-12-28 23:25 UTC - Capture and scoring

- Method: a vLLM plugin records each token's chosen experts and their routing weights. For up to 128 positions per
  conversation it also keeps the experts' input. Scoring then runs the BF16 experts on those inputs, offline.
- Commands: `python -m experiments.reap.capture --calibration PARQUET --output RECORDS` on 16 GB200 GPUs, then
  `python -m experiments.reap.score --records RECORDS --calibration PARQUET --output SCORES` on 4, then
  `python -m experiments.reap.stability`.
- Result: a 64-conversation trial came first; rebuilt layer outputs differed from the server's by at most 0.59% at
  the 99th percentile on 8 layers. The full capture covered 59.5M tokens in 17 minutes. 99.8% of expert and layer
  pairs have at least 256 samples. Rankings from two random halves of the data agree on 98.1% of kept experts at 288
  and 96.8% at 192 for the REAP score, and on 98.1% and 98.0% for the total score.
- Earlier attempts failed on host memory during kernel compilation, storage settings, and one server crash caused by
  a stray network request at startup. None changed the results.

### 2026-12-29 00:17 UTC - Ranking by total contribution beats the REAP score

- Question: Mochi uses some experts about 200 times as often as others. The REAP score averages an expert's
  contribution over its uses, so it can drop busy experts. Does the sum work better than the average?
- Commands: `python -m experiments.reap.prune --source MXFP8 --scores SCORES --keep 192 --criterion total
  --destination PRUNED`, and `python -m experiments.reap.held_out run --model PRUNED --held-out PARQUET --output JSON`
  on 8 GB200 GPUs.
- Result: next-token loss on the 255 held-out conversations. Full Mochi scores 0.4953.

| Experts kept | Ranking | Loss above full (95% interval) | Expert choices kept |
| --- | --- | --- | ---: |
| 288 | REAP | +0.030 (0.022 to 0.041) | 74.7% |
| 288 | total | +0.022 (0.013 to 0.031) | 93.3% |
| 192 | REAP | +0.133 (0.107 to 0.164) | 51.9% |
| 192 | total | +0.106 (0.076 to 0.140) | 79.8% |

- The total score is better by 0.009 (0.002 to 0.015) at 288 and 0.027 (0.006 to 0.048) at 192.
- At 192 the loss rises mainly on plain text (+1.07, only 10 conversations), chat and safety (+0.27) and instruction
  following (+0.15). It rises little on agentic coding (+0.01).
- Decision: use the total ranking. Drop the REAP models.

### 2026-12-29 00:31 UTC - Layers 0-2 barely use their routed experts

- Question: an earlier test on Mochi base found that the routed experts in layers 0-2 could be removed at no loss.
  Does that hold for the SFT model, and does it add to expert pruning?
- Command: `python -m experiments.reap.held_out run ... --silence-layers 0 1 2`
- Result: without layers 0-2 the loss changed by 0.0000 (-0.003 to +0.002). As a control, removing layers 0-11 raised
  it by 0.034 (0.027 to 0.043).
- Combined with pruning, at slightly fewer experts in total than the plain versions:

| Model | Loss above full |
| --- | ---: |
| 288 in every layer | +0.022 |
| none in layers 0-2, 304 elsewhere | +0.015 |
| 192 in every layer | +0.106 |
| none in layers 0-2, 200 elsewhere | +0.094 |

- The improvements are 0.006 (0.004 to 0.010) and 0.012 (0.009 to 0.017).
- Limitations: the layers were switched off at run time. Saving their memory needs a vLLM change, because the model
  code assumes the same number of experts in every layer.
- Decision: do not change vLLM for this gain before the evaluations are in.

### 2026-12-29 00:48 UTC - Tool-call form holds up

- Command: `python -m experiments.reap.tool_calls --model MODEL --held-out PARQUET --output JSON`
- Method: 256 held-out prompts, cut just before a turn that calls a tool. A reply is usable when its first call is
  closed, is valid JSON, names an offered tool and gives every required argument. This checks form, not whether the
  call was the right one. The check accepts 850 of 852 reference calls.

| Outcome | Full | 288 | 192 |
| --- | ---: | ---: | ---: |
| Usable | 228 | 235 | 230 |
| No call | 26 | 21 | 20 |
| Broken call | 2 | 0 | 6 |

- Interpretation: the differences are small. No sign of the drop seen in the first pruned Kimi model
  (186 of 256, against 256 for full Kimi, in #160).

### 2026-12-29 00:44 UTC - Matched evaluations: 50% pruning costs too much chat quality

- Command: `python -m experiments.evaluation.cli launch --evaluation-config
  experiments/evaluation/configs/mini_2026_11_30/chat.yaml --model-config MODEL.yaml`, and the same with `agent.yaml`.
  Every model used 8 GB200 GPUs and the same settings.
- Result: all 23 benchmarks finished for all three models, with every trial scored.

| Measure | Full | 288 | 192 |
| --- | ---: | ---: | ---: |
| Chat average, 17 benchmarks | 36.6% | 33.5% | 23.0% |
| Chat change from full, points (95% interval) | - | -3.1 (-6.7 to +0.6) | -13.6 (-17.5 to -9.7) |
| Chat replies stopped at the token limit | 228/740 | 253/740 | 356/740 |
| Agentic average, 6 benchmarks | 22.1% | 22.7% | 26.0% |
| Agentic change from full, points (95% interval) | - | +0.6 (-8.4 to +10.1) | +3.8 (-3.7 to +11.8) |
| Agentic trials stopped at the time limit | 35/98 | 39/98 | 46/98 |

| Largest chat drops | Trials | Full | 288 | 192 |
| --- | ---: | ---: | ---: | ---: |
| SimpleQA Verified | 30 | 33.3% | 3.3% | 0.0% |
| GPQA Diamond | 30 | 76.7% | 73.3% | 20.0% |
| SuperGPQA | 30 | 53.3% | 46.7% | 26.7% |
| GenomeQA | 100 | 27.8% | 12.0% | 8.3% |

- Evidence: [`mini_scores.csv`](evidence/mini_scores.csv) has every benchmark and
  [`mini_items.csv`](evidence/mini_items.csv) has every item. Averages weight each benchmark equally and use item
  means.
- Interpretation: at 192, chat is clearly worse and more replies run to the token limit. At 288 the average drop could
  be noise, but on SimpleQA nine questions got worse and none got better.
- Limitations: most benchmarks have 6 to 100 trials. The agentic result rests on 98 trials, many cut off by time, so
  it cannot rule out a loss. The mini leaves out items that every model or no model solved, so its scores are not
  comparable with full-suite scores.
- Decision: do not adopt the 192-expert model as a general replacement. Do not serve its real weights on H100 or run
  the full evaluation suite on it.

### 2026-12-29 22:12 UTC - vLLM can leave layers 0-2 empty, which saves 2.18 GiB per GPU

- Question: how much memory does emptying layers 0-2 save in practice?
- Method: [vllm#158](https://github.com/marin-community/vllm/pull/158) adds a per-layer expert count. A layer with zero
  experts loads no router and no routed experts. The 48-layer, 192-expert shape ran with random weights on one 8x H100
  node, with and without experts in layers 0-2, at an 8,192-token context setting.
- Result: weights fell from 56.79 to 54.61 GiB per GPU. KV cache memory rose from 10.95 to 13.14 GiB, and its size from
  48,639 to 58,363 tokens (20%).
- Limitations: these token counts are not comparable with the 139,520 above, which used a 131,072-token setting. The
  change is not merged and also needs [vllm#156](https://github.com/marin-community/vllm/pull/156). No real checkpoint
  has been served with it.

### 2026-12-30 00:15 UTC - Larger rerun: the factual loss at 288 is real

- Question: the mini suite had only 30 SimpleQA and 100 GenomeQA questions. Do the drops at 288 hold on more?
- Method: Full and 288 answered all 1,000 SimpleQA Verified questions, 300 GenomeQA questions outside the mini suite,
  and the mini's 100 GenomeQA questions again. Settings matched the mini suite. Each model ran once.
- Result: scores are official scores; GenomeQA's weights its question types equally.

| Test | Full | 288 | Change, points (95% interval) |
| --- | ---: | ---: | ---: |
| SimpleQA Verified, 1,000 questions | 22.6% | 4.9% | -17.7 (-20.3 to -15.0) |
| GenomeQA, 300 new questions | 26.2% | 19.3% | -6.8 (-13.3 to -0.3) |
| GenomeQA, the mini's 100 again | 23.1% | 17.6% | -5.6 (-15.4 to +4.5) |

![Outcomes of the larger SimpleQA and GenomeQA runs](figures/4-factual-recall.png)

- SimpleQA: 288 lost 196 of the 226 answers that Full got right and gained 19. Of the 196, 167 became wrong answers, 25
  were declined and 4 were cut off. 288 also declines more often (21.2% against 6.5%), mostly on questions that Full
  already got wrong.
- GenomeQA: 288 lost 49 answers and gained 26. Of the 49, 46 were cut off at 65,536 tokens. Full itself is cut off on 63%
  of these questions, so this test mostly measures whether a model finishes.
- Evidence: [`factual_recall_items.csv`](evidence/factual_recall_items.csv) has the outcome of every question.
- Decision: 288 is not a safe replacement where factual recall matters.
- Not tested: thinking on SimpleQA, a longer GenomeQA limit, or a different set of 288 experts.

### 2026-12-30 17:00 UTC - Summary figures

- Command: `python scripts/plot_figures.py`, which draws every figure from `evidence/`.
- Correction: the chat change at 288 is -3.046 points. The earlier table gave -3.1 because it was rounded twice; the
  figures show -3.0.

### 2026-12-30 17:30 UTC - Unquantized Mochi added, and models renamed by REAP percentage

- Question: how much do 8-bit experts themselves cost, next to pruning?
- Method: two existing runs of the unquantized (BF16) checkpoint on the same mini suite, from 2026-12-15 and 2026-12-16.
  Their chat configurations, judges and sampling match the runs above, and every chat prompt has the same token count.
  They used 16 GB200 GPUs instead of 8. Their agentic runs used an older agent version and are not used here.
- Result: chat average 39.3% and 37.9%, mean 38.6%, against 36.6% for MXFP8. The mean is higher by 2.0 points (95%
  interval -0.9 to +5.0), and the two unquantized runs differ from each other by 1.5.
- Interpretation: no clear loss from 8-bit experts on chat, but a small one is not excluded.
  [marin#13960](https://github.com/marin-community/marin/pull/13960) compared per-token log-probabilities on 12 prompts
  and found a mean difference of 0.048 to 0.055, close to the 0.042 between two unquantized server layouts.
- Running: unquantized Mochi on the agentic benchmarks and the larger SimpleQA and GenomeQA sets, and both REAP sizes by
  average contribution on the mini suite. The figures mark these as running.
- New evidence: [`expert_usage.csv`](evidence/expert_usage.csv) has each expert's measured use and average
  contribution. The evidence files now use the names in the figures.

![Average scores and cut-off replies](figures/1-benchmark-overview.png)

![Change from full MXFP8 on each benchmark](figures/2-benchmark-changes.png)

![Which experts average and total contribution keep](figures/3-average-or-total.png)

![Held-out loss by ranking](figures/4-held-out-loss.png)

![Outcomes on SimpleQA and GenomeQA](figures/5-factual-recall.png)

![Memory per H100](figures/6-h100-memory.png)

![Change from unquantized to MXFP8 on each benchmark](figures/7-unquantized-or-mxfp8.png)

### 2026-12-30 19:10 UTC - Held-out loss against model size

- Question: how does the loss change as quantization and then pruning shrink the model?
- Method: the unquantized checkpoint, on 16 GB200 GPUs, and four more REAP levels by total contribution, on 8, scored on
  the same 255 held-out conversations as before. Size is the total of the weights in each checkpoint
  ([`model_sizes.csv`](evidence/model_sizes.csv)).

| Model | Weights, GB | Loss | Minus full MXFP8 (95% interval) |
| --- | ---: | ---: | ---: |
| Full, unquantized | 1,071 | 0.4937 | -0.0016 (-0.0038 to -0.0003) |
| Full, MXFP8 | 565 | 0.4953 | |
| REAP 12.5% | 498 | 0.5004 | +0.005 (+0.002 to +0.009) |
| REAP 25% | 431 | 0.5169 | +0.022 (+0.013 to +0.031) |
| REAP 37.5% | 364 | 0.5480 | +0.053 (+0.036 to +0.072) |
| REAP 50% | 296 | 0.6015 | +0.106 (+0.076 to +0.140) |
| REAP 62.5% | 229 | 0.6957 | +0.201 (+0.152 to +0.254) |
| REAP 75% | 162 | 0.8743 | +0.379 (+0.306 to +0.460) |

- Interpretation: quantization removes 506 GB for a rise of 0.0016. Every pruning step costs more than the one before.
- Limit: a small rise in this loss does not mean a small change in quality. REAP 25% adds 0.022, but its SimpleQA score
  falls from 22.6% to 4.9%. The four new levels were not run on benchmarks.

![Held-out loss against model size](figures/8-loss-by-model-size.png)

### 2026-12-30 19:15 UTC - Real MXFP8 weights on two H100 nodes

- Correction: the earlier H100 runs used random weights, and 131,072 tokens of context did not start at 0.90 memory use.
  The real weights start at 131,072 with 0.93 memory use, on two 8x H100 nodes with CUDA graphs on.

| Per GPU | All experts | Layers 0-2 emptied |
| --- | ---: | ---: |
| Weights | 57.01 GiB | 54.81 GiB |
| KV cache | 10.66 GiB | 12.88 GiB |
| KV cache, tokens | 135,463 | 164,011 |

- 16 of 16 prompts of 130,000 tokens completed in both. With layers 0-2 emptied, a context of 160,000 also started and
  16 of 16 prompts of 158,928 tokens completed. With 64 requests, output was 1,377 and 1,416 tokens/s (means of three;
  the ranges overlap).
- Running: benchmarks for all experts on H100, and for layers 0-2 emptied on GB200.

### 2026-12-30 21:45 UTC - Remaining benchmark comparisons

- Question: do the unquantized model, the other REAP ranking, and full MXFP8 with layers 0-2 emptied change the picture?
- Method: the same questions as before, paired by question, on GB200. One run each, except unquantized chat, which is the
  mean of two. Every change below is from full MXFP8, with a 95% interval.

| Model | Chat, 17 benchmarks | Agentic, 6 benchmarks, 98 trials | SimpleQA, 1,000 questions |
| --- | --- | --- | --- |
| Full, unquantized | 38.6%, +2.0 (-0.9 to +5.0) | 15.3%, -6.9 (-14.2 to -0.1) | 22.8%, +0.2 (-1.1 to +1.5) |
| Full, MXFP8 | 36.6% | 22.1% | 22.6% |
| Full, MXFP8, layers 0-2 emptied | 39.9%, +3.3 (-0.2 to +6.9) | 27.0%, +4.9 (-4.5 to +14.0) | 23.7%, +1.1 (-0.3 to +2.6) |
| REAP 25%, total contribution | 33.5%, -3.0 (-6.7 to +0.6) | 22.7%, +0.6 (-8.4 to +10.1) | 4.9%, -17.7 (-20.3 to -15.0) |
| REAP 25%, average contribution | 32.8%, -3.8 (-7.7 to +0.1) | 22.5%, +0.3 (-8.0 to +8.8) | 8.7%, -13.9 (-16.4 to -11.4) |
| REAP 50%, total contribution | 23.0%, -13.6 (-17.5 to -9.7) | 26.0%, +3.8 (-3.7 to +11.8) | not run |
| REAP 50%, average contribution | 25.9%, -10.7 (-14.6 to -6.8) | 14.4%, -7.8 (-15.1 to -1.2) | not run |

- Layers 0-2: no measurable loss on any set. The intervals include zero, so this is not a gain either.
- Ranking: the lower held-out loss of total contribution did not carry over to every benchmark. Average contribution kept
  3.8 points more SimpleQA at REAP 25% (+2.0 to +5.7). Total contribution was 11.6 points better on the agentic average
  at REAP 50% (+3.8 to +20.1). Chat shows no clear difference at either size.
- Odd result: unquantized scored lower than MXFP8 on the agentic average. Each model ran once, the interval only just
  excludes zero, and five of the six sets have 18 or fewer trials. 40 of 98 unquantized trials timed out, against 35. We
  have not checked whether that explains the gap, and do not read it as quantization helping.
- Decision: unchanged. Use full MXFP8, not a REAP model.
- Running: 17 chat benchmarks and SimpleQA with the real MXFP8 weights on H100.

![Average scores for each model](figures/1-benchmark-overview.png)

### 2026-12-30 23:13 UTC - Full MXFP8 benchmarks on H100

- Question: does full MXFP8 keep its quality on H100, where vLLM uses the Marlin kernel instead of DeepGEMM?
- Method: the real weights on two 8x H100 nodes, 131,072 tokens of context, one run. The same questions as the GB200 run.
  Agentic benchmarks and the larger GenomeQA set were not run on H100.

| Test | GB200 | H100 | Change, 95% interval |
| --- | ---: | ---: | --- |
| Chat, 17 benchmarks | 36.6% | 33.2% | -3.3 (-6.6 to -0.1) |
| SimpleQA, 1,000 questions | 22.6% | 23.2% | +0.6 (-0.7 to +2.0) |

- Factual recall is unchanged. The chat drop is borderline: with each benchmark's official scoring weights it is -3.2
  (-6.6 to +0.1), which includes zero.
- More replies hit the token limit on H100: 85 of 740 only on H100 against 55 only on GB200 (p = 0.014, sign test).
  GenomeQA (29 against 14) and LongBench v2 (13 against 5) account for most of it. We looked at this after seeing the
  scores, so it is a lead, not a tested result.
- Unknown: one run on each GPU type cannot separate a kernel or hardware effect from run-to-run chance.
- On the chat average alone, full MXFP8 on H100 (33.2%) is level with REAP 25% on GB200 (33.5% and 32.8%). REAP was not
  scored on H100. SimpleQA is what separates them: 23.2% against 4.9% and 8.7%.
- Decision: unchanged. Use full MXFP8, not a REAP model.

### 2026-12-30 23:13 UTC - Timeouts and the unquantized agentic gap

- Question: do timeouts explain why unquantized scored 6.9 points below MXFP8 on the agentic average?
- Method: split the 98 paired trials by which model timed out, and add up each group's share of the gap.

| Trials | Count | Share of the -6.9 gap |
| --- | ---: | ---: |
| Both finished | 53 | -4.8 |
| Only unquantized timed out | 10 | -3.4 |
| Only MXFP8 timed out | 5 | +0.4 |
| Both timed out | 30 | +0.9 |

- Result: trials where only one model timed out add up to -3.0, less than half of the gap.
- Noise may be large enough to explain the rest. The same unquantized model scored 24.2% on these six sets on
  2026-12-16, with an older agent version, against 15.3% now.
- Unknown: a slower unquantized server cannot be ruled out, because these runs did not record timings.
- Running: one more agentic run of each full model.

### 2026-12-30 23:49 UTC - Agentic repeats of the two full models

- Question: is the 6.9-point agentic gap between unquantized and MXFP8 real, or run-to-run noise?
- Method: one more run of each full model on the same 98 trials, with the same settings.

| Model | Run 1 | Run 2 | Mean | Timeouts, run 1 and run 2 |
| --- | ---: | ---: | ---: | ---: |
| Full, unquantized | 15.3% | 27.0% | 21.1% | 40, 34 |
| Full, MXFP8 | 22.1% | 25.8% | 24.0% | 35, 38 |

- Result: the gap did not repeat. In run 2 unquantized scored 1.2 points higher. Over both runs it is 2.8 points lower
  (-9.9 to +3.7), so there is no measurable difference. The first gap was mostly noise.
- Two runs of the same model differ by up to 11.7 points. A single agentic run can therefore mislead by about that much.
- Correction: the figures now measure agentic changes from the mean of both MXFP8 runs. Earlier entries used run 1.

| Model, one run | Agentic average | Change from full MXFP8, 95% interval |
| --- | ---: | --- |
| Full, MXFP8, layers 0-2 emptied | 27.0% | +3.0 (-5.8 to +11.2) |
| REAP 25%, total contribution | 22.7% | -1.2 (-10.8 to +8.8) |
| REAP 25%, average contribution | 22.5% | -1.5 (-10.3 to +7.3) |
| REAP 50%, total contribution | 26.0% | +2.0 (-5.1 to +9.4) |
| REAP 50%, average contribution | 14.4% | -9.6 (-17.5 to -2.3) |

- REAP 50% by average contribution is the only one with an interval below zero. It ran once, so its size is uncertain,
  and so is the 11.6-point lead of total over average contribution at REAP 50%.
- Decision: unchanged. All benchmark runs are finished.

![MXFP8 against unquantized on each benchmark](figures/7-unquantized-or-mxfp8.png)

## Final decision

- Selected approach and evidence: do not use either pruned model as a general replacement for Mochi. REAP 50% fits on one
  node but loses 11 to 14 points on chat. REAP 25% loses most closed-book factual recall and is not expected to fit on one
  node. To serve Mochi on H100 without that loss, use the unpruned MXFP8 model on two 8x H100 nodes. That layout runs
  the real weights with a context of 131,072 tokens.
  Its SimpleQA score on H100 matches GB200. Its chat average was 3.3 points lower in one run, at the edge of noise.
- What worked: emptying layers 0-2. It costs nothing measurable on held-out loss or on any benchmark set, and gives 21%
  more KV cache per GPU on two H100 nodes.
- Mixed result: ranking by total contribution had lower held-out loss than average contribution at both sizes, but was
  better on some benchmarks and worse on others. Neither ranking makes REAP usable as a general replacement.
- Marin contribution PRs: [vllm#158](https://github.com/marin-community/vllm/pull/158) for empty layers, open. The work
  also uses [marin#13960](https://github.com/marin-community/marin/pull/13960).
- Reproduction instructions: run `python scripts/summarize.py` in this folder to recompute the quality tables from
  `evidence/`. `evidence/expert_rankings.json` lists each layer's experts from most to least useful for both rankings;
  keeping the first 192 or 288 gives the models tested here. The commands above rebuild the rest with your own storage
  paths and access to the V10.1 mix and the Mochi checkpoint.
- Remaining uncertainty: the calibration mix was 45% agentic and tool use. That may have caused the chat and factual
  losses, or REAP 50% may remove too many experts for any mix. The saved scores are split by category, so rankings with more
  weight on chat and factual text can be tested without a new capture. That test has not been approved or run.
