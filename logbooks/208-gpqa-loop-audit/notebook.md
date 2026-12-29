---
title: "What changed on GPQA after the Mochi SFT2 head edits?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/208"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/198", "https://github.com/marin-community/marin-logbooks/issues/203"]
research_branch: "codex/208-gpqa-loop-audit"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: active
---

# What changed on GPQA after the Mochi SFT2 head edits?

## Question and decision criteria

Did newly correct GPQA answers account for the apparent increase in rambling?
[The pilot](https://github.com/marin-community/marin-logbooks/issues/208#issuecomment-8188968714) samples just five passes per arm on GPQA Diamond. Its estimate of strict repetition plus rambling changes direction when weighting by trial count. The first comparison is unedited SFT2 (0) versus the six-head edit (D). The three-head edit (C) is a secondary comparison.

Each arm has 560 attempts on 320 questions, with 80 questions per family. GenomeQA and IFBench contribute 80 attempts each, ARC-AGI-2 contributes 160 and GPQA Diamond contributes 240. Matching the same trials across the three arms gives 1,680 responses.

Use equal benchmark weights as the primary four-benchmark summary and report weights by attempt alongside it. For GPQA, compare the same 80 questions with three attempts each. Distinguish exact token repeats, judged loops, answer correctness and output length. Compare the change among attempts that both models answer correctly with the change among recoveries. This is descriptive because the intervention can change who passes.

## Baseline and inputs

- [Full score and detector totals](https://github.com/marin-community/marin-logbooks/blob/168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/step4_final_scores.json) from #198, including paired counts against the original model. [Scoring code](https://github.com/marin-community/marin-logbooks/blob/168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/scripts/step4_score_loops.py#L250-L296).
- [Stratified sample](https://github.com/marin-community/marin-logbooks/blob/88f5896fd710b859cdc958f47b81db8001259c60/logbooks/203-mochi-loop-v2/r9_judge_arm0_armD_core4.json) from #203 with [sampling, judge and estimator](https://github.com/marin-community/marin-logbooks/blob/88f5896fd710b859cdc958f47b81db8001259c60/logbooks/203-mochi-loop-v2/scripts/r9_judge.py). The research branch uses the same Marin base as this pilot.
- [Concurrent work](https://github.com/marin-community/marin-logbooks/issues/203) includes an audit of passing GPQA answers. Reuse released measurements where possible. Do not combine scores from different judges, rubrics or visibility of grading metadata into a single estimate.

## Entries

### 2026-12-29 14:41 UTC · Define the comparison

First recover the exact paired margins and calculate the smallest GPQA change that would reverse each summary, holding the other benchmark pilot estimates fixed. Then compare against any available full verdicts. An attempt counts once, paired by question and trial number across models. Resample questions with all attempts together when trial records are available. Keep individual questions, responses, grades and judge rationales in their original stores. No new Mochi inference is required.

### 2026-12-29 14:50 UTC · Reconcile the larger sample

[The #203 team](https://github.com/marin-community/marin-logbooks/issues/203#issuecomment-8189233868) completed a larger evaluation with the same GLM-5.3-Flash judge while this audit was underway. I reproduced the [published per-benchmark estimates](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/r9_judge_0CD_core4_n70.json) to their five-decimal rounding from the 840 saved rows (827 valid). The estimator weights the valid judgments within each outcome group by that group's share of all trials. The [GLM pipeline](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/scripts/r9_judge.py#L60-L86) puts each valid answer into one of three categories. Strict means sustained verbatim or near-verbatim repetition. Rambling means unproductive reasoning that circles back to settled points. A repeated tail takes priority if both occur. The third label is unflagged. Invalid calls have no label. The exact token detector below is a separate measurement.

| Four benchmarks | Original 0 | Three heads C | Six heads D |
|---|---:|---:|---:|
| Strict, equal benchmark weight | 45.15% | 31.59% | 27.49% |
| Rambling, equal benchmark weight | 9.32% | 17.38% | 16.44% |
| Either, equal benchmark weight | 54.47% | 48.97% | 43.93% |
| Either, equal attempt weight | 50.42% | 44.03% | 39.23% |
| Either, GPQA only | 28.54% | 18.37% | 18.64% |

The six-head estimate falls under both weighting schemes. Rambling still rises on this suite. D has the lowest combined estimate across the suite. C has a slightly lower point estimate on GPQA. Sampling error easily matters at that scale.

| GPQA stratum | Original 0 | Three heads C | Six heads D |
|---|---:|---:|---:|
| Cap, flagged / valid | 42/42 | 27/27 | 26/26 |
| Other failure, flagged / valid | 4/16 | 7/21 | 5/15 |
| Pass, flagged / valid | 1/12 | 1/21 | 2/29 |
| Total passes in archive | 174 | 191 | 199 |
| Strict estimate | 19.35% | 10.37% | 7.50% |
| Rambling estimate | 9.20% | 8.00% | 11.14% |

**The estimated increase in GPQA rambling comes from failures.** Every flagged GPQA pass was classified as rambling. The contribution of passes to the total rate changed by −0.32 points, from (174 × 1/12) / 240 = 6.04% to (199 × 2/29) / 240 = 5.72%. Failures added +2.26 points, from (50 × 3/42 + 4) / 240 = 3.15% to (8 + 5) / 240 = 5.42%. Together that gives +1.94 points before rounding. The pass estimates depend on just one and two observed flags, respectively.

One C cap had an invalid judgment. The original and edited samples used different draws. Replaying the published seeded sampler in [paired.py](paired.py) reproduces every sampled GPQA ID in order. The [smaller pilot](https://github.com/marin-community/marin-logbooks/issues/208#issuecomment-8188968714) implies three flags on five D passes. In the new sample there are two among the first five and zero among the next 24. With the failure contribution fixed at 31/240, those three pass fractions (3/5, 2/5 and 2/29) imply 62.67%, 46.08% and 18.64% overall on D. The original pilot IDs were unavailable for confirmation. A change in the first five verdicts or their inputs could also have mattered.

Of the 240 pairs, only 40 have valid GLM verdicts on both sides. This overlap overrepresents failures.

| Original GLM verdict | D strict | D rambling | D unflagged |
|---|---:|---:|---:|
| Strict | 13 | 9 | 4 |
| Rambling | 1 | 1 | 2 |
| Unflagged | 0 | 2 | 8 |

Two of the nine strict-to-rambling pairs passed on D, as did one of the four strict-to-unflagged pairs. The two new flags from unflagged originals both failed. Only six of D's 31 newly passing answers have a D verdict. Two ramble, four are unflagged. Both D pass flags came from this group. GLM cleared all 23 sampled D answers that also passed on 0.

[The context builder](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/scripts/r9_judge.py#L213-L223) includes the verifier output. I found score and expected-answer keys in the first 4,000 characters of the archived grading objects. That gives a judge information a blind reviewer would lack. It does not establish that the judge used it.

### 2026-12-29 14:55 UTC · Check correctness and examine rechecks

The three GPQA runs share 240 question and trial IDs with identical prompts across arms. Each has three attempts on the same 80 questions. Across all 720 attempts the archived grades agree with a check of the separate final message. Every one of 616 nonempty finals has a boxed letter and the last boxed letter gives the recorded pass/fail outcome. The 104 length stops all have empty finals and fail. The [#203 parser](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/scripts/item1_audit_0CD.py) uses rendered text and can also find choices outside the separate final field.

| GPQA | Original 0 | Three heads C | Six heads D |
|---|---:|---:|---:|
| Correct / 240 | 174 | 191 | 199 |
| Hit the cap | 50 | 28 | 26 |
| Exact repeat | 49 | 26 | 22 |
| Generated tokens | 7,401,492 | 5,091,558 | 4,892,416 |
| Median tokens | 2,812.5 | 3,857 | 3,176.5 |

The [#198 detector](https://github.com/marin-community/marin-logbooks/blob/168835b56f29fa4a8f1e51f12d88d8c8399a5d79/logbooks/198-mochi-loop-interp/scripts/loop_onset.py#L92-L179) matches at period P up to 4,096 tokens for at least max(64, 3P) consecutive positions. All GPQA exact hits ran to the cap. These matches use retokenized text. Token totals use the original completion counts.

| Pair by question and attempt | Count | Original tokens | D tokens | Original exact hits | D exact hits |
|---|---:|---:|---:|---:|---:|
| Both correct | 168 | 627,808 | 709,814 | 0 | 0 |
| Only D correct | 31 | 3,112,266 | 653,541 | 22 | 0 |
| Only original correct | 6 | 52,377 | 544,374 | 0 | 4 |
| Neither correct | 35 | 3,609,041 | 2,984,687 | 27 | 18 |

Among 49 original exact repeats, 18 remained exact and 31 stopped matching. Of these 31, 22 became correct. Four new exact hits all lost previously correct answers. Among D's 31 new passes, 23 followed an original length stop and eight followed a finished wrong answer. The two counts of 31 refer to different sets.

D saved 2,509,076 tokens overall (33.9%). The newly correct group saved 2,458,725. Among pairs that both answered correctly D spent 82,006 extra tokens (13.1%). These are groups selected by both outcomes, so they describe where tokens went. They cannot show how the edit changed knowledge.

[Review procedure](review.py) and [marker checks](rechecks.py). I examined excerpts from 59 deliberately selected completed answers in blinded order without the arm, grade or key. This was a diagnostic review of excerpts by the analyst who had seen the aggregates. It cannot supply independent human prevalence estimates. Some excerpts tested a physical assumption or revised an approximation. Others restarted the same derivation. Lists of options, hypotheticals and comparisons between candidates can all look like an early answer.

| Among finished answers | Original 0 | Three heads C | Six heads D |
|---|---:|---:|---:|
| Early answer-like phrase, then ≥1,024 tokens | 16/186 | 37/210 | 34/209 |
| Boxed letter in reasoning, then ≥1,024 tokens | 0/171 | 1/191 | 3/182 |
| Same 64-word passage at least three times | 1/190 | 3/212 | 6/214 |

The first two denominators count completed answers with the respective marker in reasoning. Suffix lengths approximate remaining tokens by retokenizing the rest of reasoning plus the final message. With the broader pattern, five completed answers changed letter in each of 0 and D. Four changes on D ended correct and one ended wrong. No first boxed letter in the reasoning of any completed answer differed from its final letter. That retrospective fact cannot validate stopping early.

Among the 168 common passes, the broad marker appeared in 165 answers per arm. Of these, 10 original and 13 edited answers continued for at least 1,024 tokens. Of D's 31 recoveries, 29 had a marker and 18 met this threshold. All three D cases with long tails after a boxed letter were recoveries. The long tails include both useful checks and wasted work.

The passage screen uses disjoint, case-sensitive, whitespace-delimited spans in reasoning, excluding spans containing a 16-word sequence from the prompt. The six D hits spent 258,148 tokens together. Five passed, including four recoveries. The original and D shared one hit among the 168 common passes. GLM flagged two of the six D hits as rambling and did not sample the other four. The count depends on the span length. At 32 words the counts for 0/C/D are 8/18/15. At 128 they are 1/3/3. These exploratory screens locate cases for inspection. They do not define a release metric.

### 2026-12-29 15:02 UTC · How certain is the direction?

**Re-pairing.** [transitions.py](transitions.py) tries all six ways to pair the three original and edited attempts for each question, allowing a different matching on every question. D wins 31 and loses six under the archived indices. The possible counts are 29–34 wins, 4–9 losses, 20–27 exact repeats paired with a correct D response and 3–6 correct answers paired with a D exact repeat. The net gain always equals 25. Matching trial indices does not establish a shared random trajectory. D improves the number of correct attempts on 20 questions, loses ground on three and ties on 57. The number of questions with zero successes falls from 15 to seven.

**Could GPQA alone reverse the new GLM result?** Hold the other three point estimates fixed. To reverse the trial-weighted result, D would need at least 39 more GPQA flags than 0. For equal benchmark weights it needs 78 more. The original already has 47 observed flags. All 41 D failures have verdicts with 31 flagged. Even granting that every unjudged original would be clear, D therefore needs at least 55 flagged passes out of 199 for a trial-weighted reversal, or 94 for a benchmark-weighted one.

The D pass sample has two flags out of 29. Under uniform sampling without replacement from 199 fixed labels, the chance of seeing at most two flags if there were 55 in total is 0.00362. At 94 it is 0.000000662. Inverting the hypergeometric tail gives a one-sided 95% upper count of 38. These calculations describe sampling under specified counts. They give no probability that surgery is harmful. They also assume stable labels. The difference between the pilot and the first five passes in the larger sample warrants a check of that assumption.

**If the other benchmarks can vary too**, I get much wider bounds. For 0 and D, 12 of 24 outcome groups were subsampled. I inverted two hypergeometric tails at 0.05/(2 × 12) for each of those 12 groups, allowing invalid verdicts either label. For fully sampled groups only invalid verdicts can vary. Combining the most adverse endpoints gives conservative simultaneous 95% bounds on D minus 0 of −29.32 to +8.54 percentage points across benchmarks and −35.18 to +11.25 across attempts. These bounds ask what the whole frozen set could look like under the sampling design. They deliberately allow multiple extreme outcomes at once. They exclude changes in the judge itself and sampling of new questions.

### 2026-12-29 15:05 UTC · Check the other three benchmarks

[Suite analysis](suite.py) matched all 1,680 archived attempts on 320 questions across the three arms. Each prompt matched across arms at each question and trial index. Pass totals, length stops, runaway counts and token sums match the [#203 archive](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/item1_audit_0CD.json) for every benchmark and arm. For the four benchmarks, a runaway is an exact hit with either a length stop or the additional [#115 lexical flag](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/scripts/score_loops.py#L47-L102). An exact hit alone can be a valid ARC grid.

I resampled 80 questions with replacement separately for each benchmark, keeping the three arms and all attempts together, with 20,000 replicates and seed 20261229. Brackets show the 2.5th and 97.5th percentiles. The columns average over the four benchmarks with equal weights. Rates are percentage-point differences. Passing means a trial score of at least 0.5. This differs from the headline average of official primary scores because ARC-AGI-2 has a separate benchmark aggregation.

| Comparison | Pass rate | Hit limit | Runaway | Tokens per answer |
|---|---:|---:|---:|---:|
| C minus 0 | +8.49 [4.43, 12.55] | −16.67 [−21.56, −11.72] | −18.33 [−23.18, −13.39] | −12,333 [−16,369, −8,239] |
| D minus 0 | +10.26 [6.15, 14.43] | −19.38 [−23.85, −14.84] | −21.09 [−25.42, −16.72] | −13,835 [−17,659, −10,017] |
| D minus C | +1.77 [−2.60, 6.30] | −2.71 [−7.76, 2.34] | −2.76 [−7.76, 2.24] | −1,502 [−5,225, 2,157] |

With equal weight per attempt, D's gain over 0 is 8.93 points [5.54, 12.50]. Against C, D gains 1.79 [−1.43, 5.18]. There are 47 passes unique to D and 37 unique to C in their direct comparison. On GPQA alone the D minus C gain is 3.33 [−1.25, 8.33].

For GPQA alone, [paired.py](paired.py) uses a fresh random stream starting at the same seed. D minus 0 is +10.42 [5.00, 16.25] for passes, −11.25 [−16.67, −6.25] for exact repeats, −10.00 [−15.42, −5.00] for caps and −10,454 [−16,695, −4,662] tokens per answer. Median onset of the detector's dominant repeat among GPQA hits is 17,861 tokens on 0, 25,347 on C and 29,715.5 on D. The detector favors sustained matches at the end. This onset need not be the first unproductive step.

Across the full 560 pairs, 51 of D's 70 wins follow a baseline runaway. Fifty of those 51 no longer meet the runaway definition. Nine of the 20 losses are new D runaways. Both show why a one-direction rescue count is incomplete. Only 189 pairs have usable GLM labels on both sides. Among them 64 strict loops stayed strict, 19 became rambling and 18 became unflagged. Of 73 originally unflagged answers, five became strict and eight became rambling. These pairs are a selected subset.

These are descriptive intervals for question variation within [the selected prefixes](https://github.com/marin-community/marin-logbooks/issues/208#issuecomment-8188616008). They do not account for choosing the head edits, seeds, judge mistakes or distribution shift. Equal benchmark weighting cannot repair an unrepresentative set of questions.

### 2026-12-29 15:08 UTC · Independent score-blind measurement

The [independent judge](blind_judge.py) uses the behavioral definitions and boundary examples from [R9](https://github.com/marin-community/marin/blob/a9b155a824d9ca51c035233256e2f77fb5c3c422/vendor/skyrl/skyrl-train/skyrl_train/rollouts/loop_judge_rubric.md) with a single constrained label in place of the original output format and second pass. Each request contains the question, assistant trace and stop reason. The model under test, answer key, stored grade and verifier output are withheld. Greedy decoding runs with thinking disabled. Sustained literal collapse takes priority, then rambling, then a specific productive check, then other unflagged responses. For three-way comparisons the last two categories both count as unflagged.

[Input validation](blind_judge.py) read all 720 responses. To match the original length policy, 104 responses longer than 240,000 characters have only their first and last 100,000 characters shown. This can hide useful or repetitive work in the middle. The independent review measures sensitivity to a different model, prompt format and score visibility together. Keep it separate from the GLM estimates.

## Reproduction

This is a reanalysis of archived [SFT2 runs](https://github.com/marin-community/marin-logbooks/issues/198), with no new Mochi generations. Reproduction requires authorized access to the sealed records and saved verdicts. The public notebook contains aggregate results only. Keep all local intermediates, including excerpts and per-answer scores, in private storage outside the checkout.

### Inputs

Use [the #203 run manifest](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/configs/r9_manifest_0CD_core4.json). The rows below give the FineStore results commits in 0, C, D order.

| Benchmark | Original | Three heads | Six heads |
|---|---|---|---|
| GenomeQA | `3ce6051303554b2e968933e755e61b14` | `8ffdd428656a468981c393c4b206a6ac` | `a54add73b73042edb41fd014e99c5653` |
| ARC-AGI-2 | `42ca0635d06c4c75b4f25c208b9775c7` | `8d2f80c52e6542d4afa06af466319e63` | `4599ef254405464eba9ef59441ae52f4` |
| IFBench | `af640faca677406f9605ed86ed38bc7d` | `4e4f0e3337be40d0a75a4fa5030e1fbb` | `c476e8698aee4fa7848b4cb6c580e6e5` |
| GPQA Diamond | `ecd1086ae437407da8b52b703ffe9c33` | `22d8f93a3d8b4256804c3ac8c8aa7549` | `f4db662225a1418aa9ff3462f2660ecd` |

The CPU run read local copies of sealed snapshots. Place each GPQA store under `../snapshots/<arm>/results` and the other stores under `../other/<benchmark>/<arm>/results`. Copy the archive metadata, HEAD, its manifest and referenced table metadata and shards. Check shard sizes and adjust the manifest and HEAD paths to the local copies, retaining commit IDs. The original scorer's `allow_incomplete=True` lets it open these copies without the outer run record. The suite checks all expected trial counts, paired prompts and four aggregates against the published archive.

- Put [the #203 helper scripts](https://github.com/marin-community/marin-logbooks/tree/88f5896fd710b859cdc958f47b81db8001259c60/logbooks/203-mochi-loop-v2/scripts) `tok_helpers.py`, `loop_onset.py` and `score_loops.py` in `../helpers`. Use the tokenizer in `tok_helpers.MOCHI_SFT2_HF_S3`, including its template and config, under `../tokenizer`. The SHA-256 of `tokenizer.json` is `6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`.
- Use [the GLM summary](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/r9_judge_0CD_core4_n70.json) as `../published.json` and [the score summary](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/item1_audit_0CD.json) as `../item1.json`. Use the private [Item 1 verdicts](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/notebook.md#L152-L158) `r9_0CD_core4_n70_verdicts.jsonl`, SHA-256 `3d027f6509c95f49724d871702bb2cbf31a07e4dda884c45b869cc6df58f2a3f`. Those labels predate this reanalysis.

### CPU commands

Run at the archive checkout root with a synced Marin environment. This run used Python 3.12.3, NumPy 2.3.5 and SciPy 1.17.0. Set the environment to use this checkout's library sources and the pinned helpers. Use a fresh scratch directory for extraction. The review command prints restricted excerpts to the local terminal.

```bash
umask 077
export PYTHONPATH="$(find "$PWD/lib" -maxdepth 2 -name src -type d | paste -sd:):$PWD:$PWD/../helpers"
src=logbooks/208-gpqa-loop-audit
v=../inputs/r9_0CD_core4_n70_verdicts.jsonl
uv run --no-sync python "$src/extract.py" ../snapshots ../tokenizer ../run
uv run --no-sync python "$src/paired.py" ../run/trials.jsonl "$v" ../published.json
uv run --no-sync python "$src/review.py" ../run "$v" --width 150 --cases {1..20}
uv run --no-sync python "$src/review.py" ../run "$v" --width 128 --cases {21..40}
uv run --no-sync python "$src/review.py" ../run "$v" --width 138 --cases {41..59}
uv run --no-sync python "$src/rechecks.py" ../run ../snapshots ../tokenizer "$v"
uv run --no-sync python "$src/transitions.py" ../run/features.jsonl "$v" ../published.json
uv run --no-sync python "$src/suite.py" ../other ../tokenizer ../run/trials.jsonl ../item1.json "$v"
```

Each analysis ran from its first published source revision. Later commits add scripts without changing the earlier calculations.

| Step | Source revision |
|---|---|
| `extract.py` | [`5c7c0178cbff`](https://github.com/marin-community/marin-logbooks/blob/5c7c0178cbff2767dac0d1b705485518b0aeedf7/logbooks/208-gpqa-loop-audit/extract.py) |
| `paired.py` | [`34dba9ba40bd`](https://github.com/marin-community/marin-logbooks/blob/34dba9ba40bd93b2f8caa2836d13d1dffff5a858/logbooks/208-gpqa-loop-audit/paired.py) |
| `review.py` | [`16bd57e63727`](https://github.com/marin-community/marin-logbooks/blob/16bd57e6372761f2960cd9d77086568afe7710d0/logbooks/208-gpqa-loop-audit/review.py) |
| `rechecks.py` | [`efba5d887055`](https://github.com/marin-community/marin-logbooks/blob/efba5d887055453e5748ca57057dcef4af2e9ad9/logbooks/208-gpqa-loop-audit/rechecks.py) |
| `blind_judge.py` | [`eaf15f039904`](https://github.com/marin-community/marin-logbooks/blob/eaf15f039904c4d38030e935b7ab083d24c12d31/logbooks/208-gpqa-loop-audit/blind_judge.py) |
| `transitions.py` | [`c8d83860ea31`](https://github.com/marin-community/marin-logbooks/blob/c8d83860ea31f6257382980fc454aeb2626d9859/logbooks/208-gpqa-loop-audit/transitions.py) |
| `suite.py` | [`a028d161e884`](https://github.com/marin-community/marin-logbooks/blob/a028d161e88476cd4036194e11c62c3844144b19/logbooks/208-gpqa-loop-audit/suite.py) |

### Independent judge

The original GLM judge requires an authorized service credential. Two CPU-only setup checks failed before a credential could be loaded. I launched an independent alternative in the region holding the original archive. Iris job `iris-run-blind_judge-20261229-145955` used the clean `eaf15f039904` checkout, one GB200 and the default Marin vLLM fork with compilation and CUDA graphs enabled. It uses [Qwen3.5-35B-A3B at the pinned revision](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a). Set `REGIONAL_PREFIX` to the region-local Marin root from the above manifest.

```bash
uv run --no-sync iris --cluster=marin job run --target-cluster=cw-us-east-08a \
  --cpu 12 --memory 200GB --disk 200GB --timeout 2400 --max-retries 0 \
  --enable-extra-resources --gpu GB200x1 --priority batch --tracking-category evaluation \
  --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/208 \
  --description 'Blind loop scoring on 720 archived GPQA outputs, one device, no model training' \
  --secret-behavior isolate --sync-package marin-core --extra cpu \
  -e MARIN_PREFIX "$REGIONAL_PREFIX" -e VLLM_NO_USAGE_STATS 1 -- \
  python "$src/blind_judge.py" \
  "$REGIONAL_PREFIX/experiments/mochi-loop-interp/evals/v1/loopinterp-{arm}-gpqa-diamond/results"
```

## Judge checks and decision

### 2026-12-29 15:10 UTC · Would D clear its own proposed cutoff?

The [current #203 screen](https://github.com/marin-community/marin-logbooks/issues/203#issuecomment-8189904295) proposes 60 judgments per benchmark for finalists and a combined loop rate below D's 43.9%. I replayed the [published sampler](https://github.com/marin-community/marin-logbooks/blob/b93950691c7ab565b737cfb620ca0d39225e5cda/logbooks/203-mochi-loop-v2/scripts/r9_judge.py#L225-L245) on the original four benchmarks. For each model, family and outcome group, take the prefix of the saved 70-budget labels up to its smaller quota. Keep failed calls in their original positions and omit them from the within-group rate. Every smaller quota fits inside the saved sample. No label, generation or model changed.

| Judgments requested per family | D, combined across four families | D, weighted by attempt | C, GPQA only | D, GPQA only |
|---|---:|---:|---:|---:|
| 30 | 44.09% | 46.19% | 30.50% | 46.78% |
| 60 | 43.40% | 39.85% | 21.82% | 21.64% |
| 70 | 43.93% | 39.23% | 18.37% | 18.64% |

The 30-row replay reruns the selection against later labels. The historical pilot used a separate judging run. At 60 the GPQA pass quotas are 10/174 for 0, 11/191 for C and 19/199 for D. At 70 they are 12, 21 and 29. The C/D ordering on GPQA flips between 60 and 70, even though the same flags remain among their sampled passes.

**D itself clears the 43.9% loop threshold at 60.** This checks one component of the proposed screen, with no claim about the other release conditions. Compare finalists with a concurrent D control using the same families, question IDs, attempts, model, prompt and sampling budget. Keep a separate line for the two new benchmarks. Report rambling and strict changes individually. A decrease in the sum can conceal an increase in rambling.

Replay with [allocation.py](https://github.com/marin-community/marin-logbooks/blob/3887982204875d88b35f49278055b8ad5db1f0d0/logbooks/208-gpqa-loop-audit/allocation.py) from `388798220487` using the paths in Reproduction.

```bash
uv run --no-sync python "$src/allocation.py" "$v" ../published.json ../run/trials.jsonl
```

### 2026-12-29 15:22 UTC · Reject the first independent judge

The initial one-label protocol completed all 720 GPQA decisions on one GB200 with 12,541,043 input tokens. Three contexts needed the shorter fallback window. The output contained 686 unflagged labels, 30 rambling, four strict and zero productive checks. **Discard these estimates.** The model flagged only 33 of 97 exact hits at the length cap. It flagged zero finished answers.

| Saved GLM label | Qwen unflagged | Qwen rambling | Qwen strict |
|---|---:|---:|---:|
| Unflagged | 94 | 0 | 0 |
| Rambling | 33 | 1 | 0 |
| Strict | 51 | 26 | 4 |

Agreement on the three classes was 99/209. Treating every answer as clear would have agreed on 94/209. Low apparent loop rates from this protocol would give false reassurance. Its output also makes the sampling variance look artificially small. The SHA-256 for the first private `blind.jsonl` was `92dce70a4d215bf18d565a8c40bf0aa063bea15104b3e0f82be5131d95727ca7`. The short-lived job archive contains labels and input lengths, without prompts, model identifiers, grades or generated text.

### 2026-12-29 15:24 UTC · Ask for an observation before the verdict

[The second protocol](https://github.com/marin-community/marin-logbooks/blob/450921bd7087ceae5a1536d87317594629be6bf4/logbooks/208-gpqa-loop-audit/evidence.py) changes the prompt and length window. It requests a short behavioral observation before a final label, discards the observation, and preserves the same masking. It shows the first and last 32,000 characters for records longer than 64,000 characters, including the task and stop reason. It uses the same model revision and a Triton MoE backend to avoid a long cold compilation of the first backend. This comparison cannot separate the effect of prompting from the other changes.

Before running it, I required 720 valid labels, flags on at least 85% of exact hits at the cap, at least 80% of GLM-unflagged cases left unflagged and flags on at least half of GLM rambling cases. A flag can be either strict or rambling for these screens. The thresholds were chosen after seeing the first method fail. They check basic behavior on this archive and do not constitute independent human validation.

Iris job `iris-run-evidence-20261229-152346` used the clean `450921bd7087` checkout and the command above with `evidence.py`, `--timeout 960` and the description `Score-blind GPQA calibration with evidence before labels, one device, no training`. The two scoring jobs ran sequentially. No score, expected answer, model ID or GLM decision was supplied to either Qwen pass.

### 2026-12-29 15:33 UTC · The second judge caught repetition but failed the agreement check

The second job returned one valid label for each of 720 unique blinded IDs with no retries. It used 5,762,686 input tokens and shortened 153 records. SHA-256 of its private label file is `bbe427191fce7bf5c13228e3d19ebd77502d7450fd68ca716c8b385fad0bf130`. Both jobs ended successfully, each with a semaphore cleanup warning on shutdown. I verified the complete label files against the input IDs. Together they took about 31 minutes from submission through completion, sequentially on one device at a time.

| Check on the second protocol | Required | Observed |
|---|---:|---:|
| Exact repeats at the cap flagged as either kind of loop | ≥85% | 97/97 |
| GLM unflagged left unflagged | ≥80% | **74/94 (78.7%), missed by two** |
| GLM rambling flagged as either kind of loop | ≥50% | 31/34 |

**The protocol missed the predeclared requirement.** Do not substitute its labels for missing GLM judgments, use them as a release metric or infer rates of productive checking. Only six answers received the productive-check label. The two Qwen passes and GLM differ in ways that confound a direct test of which model judges better.

| GLM on the same response | Second Qwen unflagged | Qwen rambling | Qwen strict |
|---|---:|---:|---:|
| Unflagged | 74 | 20 | 0 |
| Rambling | 3 | 28 | 3 |
| Strict | 0 | 35 | 46 |

Binary agreement was 186/209. Subtype agreement including unflagged was 148/209. The 35 GLM strict hits labeled rambling by Qwen matter because a model can describe a sustained exact repeat as a restart of the reasoning. The two labels make different claims about the failure.

The following is a **diagnostic of the rejected labels**, included so a reviewer can see which transitions would be misleading. Each entry counts pairs with the number correct on D in parentheses. These are the same 240 trials as in the score comparison.

| Original Qwen label | D strict | D rambling | D unflagged |
|---|---:|---:|---:|
| Strict | 6 (0) | 16 (5) | 15 (14) |
| Rambling | 2 (0) | 29 (20) | 17 (14) |
| Unflagged | 4 (4) | 13 (9) | 138 (133) |

The second protocol flagged 23 original and 22 D answers among the 168 common passes. It labeled 16 of D's 31 new passes rambling and cleared 15. Only four of those 16 contain three identical 64-word passages by the independent screen. The large difference in what these tests call repetition merits inspection, especially when using a behavior label as a reward.

### 2026-12-29 15:34 UTC · Review disagreements and choose a sampling plan

[Disagreement review](https://github.com/marin-community/marin-logbooks/blob/7235deccf9a6378fd1587972a41391284454ad39/logbooks/208-gpqa-loop-audit/disagreements.py) used all 23 binary disagreements and six randomly selected agreements of each kind. I examined short excerpts in shuffled order with arm, grade and both decisions hidden. The earlier 59-case review can overlap this panel. This is qualitative analysis by the same reviewer, with no independent human gold labels.

All 23 binary disagreements were on completed answers. Seven passed, 16 failed. None met the repeated 64-word passage screen. Some excerpts tested a different physical assumption, checked a second constraint or resolved a subtle wording difference. Others reopened an already decided choice. A short window after the first apparent answer sometimes showed only the closing sentence. It cannot establish that the earlier reasoning was healthy. For adjudication, show reviewers the earlier derivation and the later revisit together and allow them to ask for the complete record.

**How to spend 60 judgments per arm.** A common sample of 60 questions with one random attempt per question gives 60 directly comparable pairs. Pick the attempt once per question for all arms. For contrast, independently sampled outcome strata yielded only 40 overlapping pairs even at 70 judgments per arm. Keep separate targeted checks for rare regressions and do not include them in the prevalence estimate without design weights.

I tested the designs on fixed label vectors to check how the allocation interacts with label distribution. The following values are sampling standard deviations in percentage points for the difference in the fraction flagged at a budget of 60 per arm. These results describe the sampling method on two sets of rejected labels. A validated judge could give a different ranking.

| Fixed GPQA label vector | Independent #203 quotas | 60 shared questions × 1 attempt | 20 shared questions × 3 attempts |
|---|---:|---:|---:|
| First Qwen pass, D minus 0 | 1.00 | 3.07 | 3.10 |
| Second Qwen pass, D minus 0 | 10.59 | 4.86 | 5.44 |
| Second Qwen pass, D minus C | 11.43 | 5.04 | 5.33 |

The first protocol put every flag on capped answers, where the original allocation concentrates the sample. The second flagged many completed answers. The advantage of a common sample is direct transitions and less dependence on guessing where the flags will be. There is no universally lowest-variance allocation. [allocation.py](allocation.py) computes finite-population variance within each independent stratum or across paired question means. For one random attempt it adds mean within-question variance divided by 60.

After retrieving each temporary Iris output, keep the first `blind.jsonl` and name the second `evidence.jsonl` in private scratch. Use the variables defined in Reproduction.

```bash
for labels in ../run/blind.jsonl ../run/evidence.jsonl; do
  uv run --no-sync python "$src/transitions.py" ../run/features.jsonl "$v" ../published.json --blind "$labels"
  uv run --no-sync python "$src/allocation.py" "$v" ../published.json ../run/trials.jsonl --blind "$labels"
done
uv run --no-sync python "$src/disagreements.py" ../run "$v" --cases {1..18}
uv run --no-sync python "$src/disagreements.py" ../run "$v" --cases {19..35}
```

## Decision

Retain C and D. Test both beside unedited SFT2 with the same total decoding budget and a reserved final-answer allowance, on new questions and seeds. The paired score and cap changes support that test. The larger GLM sample removes the weighting reversal in the point estimates. Neither new judge met a sufficient standard to replace GLM. A complete original-protocol GPQA comparison is still short 340 valid verdicts for 0 and D, including 332 passes, and 171 for C. A genuinely blind rerun of GLM would require scoring all 720 with the verifier removed. Keep that series separate from the original labels. The other families received full mechanical checks and a reanalysis of the saved GLM sample. Further full semantic judging should use a protocol that first passes a blinded calibration on finished answers.
