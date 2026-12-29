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

## Final decision

- Selected approach and evidence: none yet. Neither pruned model meets the goal: 192 fits on one node but loses too
  much chat quality, and 288 is not expected to fit with useful context.
- Rejected alternatives and why: the REAP average as the ranking (higher held-out loss at both sizes).
- Marin contribution PRs: none from this work. It uses
  [marin#13960](https://github.com/marin-community/marin/pull/13960).
- Reproduction instructions: run `python scripts/summarize.py` in this folder to recompute the quality tables from
  `evidence/`. `evidence/expert_rankings.json` lists each layer's experts from most to least useful for both rankings;
  keeping the first 192 or 288 gives the models tested here. The commands above rebuild the rest with your own storage
  paths and access to the V10.1 mix and the Mochi checkpoint.
- Remaining uncertainty: the calibration mix was 45% agentic and tool use. That may have caused the chat and factual
  losses, or 192 experts may be too few for any mix. The saved scores are split by category, so rankings with more
  weight on chat and factual text can be tested without a new capture. That test has not been approved or run.
