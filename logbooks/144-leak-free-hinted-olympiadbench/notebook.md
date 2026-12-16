---
title: "Do hint-compute laws forecast larger models on leak-free hinted OlympiadBench?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/144"
related_issues:
  - "https://github.com/marin-community/marin-logbooks/issues/67"
  - "https://github.com/marin-community/marin/pull/12569"
research_branch: "codex/144-leak-free-hinted-olympiadbench"
marin_base_revision: "207e14f1af680306752f517ad9f6b9f12631cfe4"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: active
---

# Do hint-compute laws forecast larger models on leak-free hinted OlympiadBench?

## Question and decision criteria

- Goal and why it matters: [hinted scaling laws](https://arxiv.org/abs/2611.02270) fit accuracy as a joint function of hint strength H and training compute C on small models, then read the H = 0 slice as a forecast for larger ones. We want to know whether such a law, fitted per recipe family, forecasts that family's larger models on OlympiadBench. The first runs ([#67](https://github.com/marin-community/marin-logbooks/issues/67)) used hints that often showed the final answer, so their hint curves partly measure copying.
- Baseline and alternatives: the baseline is the leaked construction scored in #67. The alternative is the construction in [marin#12569](https://github.com/marin-community/marin/pull/12569) at `1f29c58668`, which masks the answer in each reference before either hint method degrades it.
- Evidence needed to choose: per-cell accuracy under both constructions on the same models, and forecast against observation for each family's largest model at every hint level.
- Constraints and unresolved questions: each rung has one seed. Mochi base has only an unhinted score. Six masking problems still exceed the 4K context at low H.

## Baseline

- Date: 2026-12-07 (Delphi) and 2026-12-01 (Mix25, Snowflake, Snowball base).
- Published source revision: [#67 notebook at `a49becadd3`](https://github.com/marin-community/marin-logbooks/blob/a49becadd3ade09fb005fe830f83f02779a0157b/logbooks/67-hinted-scaling-laws/notebook.md), entry "2026-12-12 18:00 UTC".
- Configuration, command, and external inputs: 658 OlympiadBench problems × 21 hint cells, 32 rollouts at H = 0 and 16 at H > 0, temperature 0.4, 1,024 output tokens, 4K context. Requests: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/mix25-olympiadbench/inputs/requests.json.gz`.
- Environment and hardware when relevant: H100s on cw-rno2a.
- Result and evidence: on the leaked construction, Delphi 1e23 scored 0.016 unhinted, 0.275 at truncation H = 1 and 0.647 at masking H = 1. A masking law fitted on 3e18–1e22 forecast 0.588 at H = 1. Fitted on all rungs, masking forecast Mochi base at 0.334 (observed 0.378) and Snowball base at 0.117 (observed 0.362).
- Limitations: the answer was visible in 263 of 421 masking hints and 71 of 421 truncation hints at H = 1 (problems whose answer has at least three characters).

## Entries

### 2026-12-15 23:15 UTC - Rescoring three recipe families on the leak-free construction

We are rescoring Delphi, Mix25, Snowflake and Snowball base on hinted OlympiadBench after fixing answer leakage in the hints. No scores are in yet. This entry records what changed in the eval, how the rerun reuses existing rollouts, and one sampler failure that changed the run configuration.

#### Background

A hinted prompt shows a degraded copy of the reference solution. Truncation keeps the first fraction H of its words. Masking keeps a random fraction H and replaces the rest with `<mask>`. The hint is supposed to help with the route to the answer without stating the answer.

On OlympiadBench that failed. Solutions have no boxed answer to cut before, and many state the answer in their first sentence. The first construction used the whole solution as the reference. Masking never redacted the answer. Truncation redacted it only where the text matched the answer's exact spelling, which misses spaced LaTeX such as `$2 n-2$` for `2n-2`.

#### Approach

**Leakage audit.** [`leak_audit.py`](scripts/leak_audit.py) builds every hint with the eval's own row builder and counts hints whose text still contains the answer, ignoring whitespace and `$`. It considers the 421 problems whose answer has at least three characters, since shorter answers match by chance.

**Fix.** marin#12569 masks the answer in each OlympiadBench reference before either method degrades it, and matches the answer with any whitespace or `$` between its characters. GSM8K keeps the paper's redaction.

**Reuse.** [`build_requests.py`](../../scratch_olymp/build_requests.py) writes the sampler's request file from the fixed builder. Comparing it with the old file by (method, H, problem) shows which prompts the fix changed. A prompt that is byte-identical, on the same model with the same sampling, keeps its existing rollouts. Only changed prompts are resampled.

**Models.** The 12 original-seed Delphi rungs, Mix25 d512–d1536, Snowflake d512–d1024 (262K base) and Snowball base. Mochi base was scored only at H = 0 and needs no rerun.

#### Results

**Leakage, before and after the fix** (421 problems, hints that show the answer):

| Method | H = 0.1 | H = 0.5 | H = 1.0 |
|---|---|---|---|
| Truncation, before | 1 | 3 | 71 |
| Truncation, after | 0 | 0 | 1 |
| Masking, before | 39 | 129 | 263 |
| Masking, after | 0 | 0 | 1 |

![Hints that show the answer, before and after the fix](figures/answer_leakage_before_after.png)

*Figure 1. Hints whose text still contains the final answer, of 421 problems, at three hint levels ([`plot_leakage.py`](scripts/plot_leakage.py)).*

The remaining hint per method is problem 3077, where the answer `102018` survives only as the prefix of the decimal `102018.096`. The redaction never masks part of a longer number.

**Prompts changed by the fix** (13,818 prompts):

| Method | Unchanged | Changed |
|---|---|---|
| Unhinted | 658 | 0 |
| Truncation | 5,382 | 1,198 |
| Masking | 2,301 | 4,279 |

Each model therefore resamples 5,477 prompts, 40% of the original work.

**Prompt lengths** ([`prompt_lengths.py`](scripts/prompt_lengths.py), Marin tokenizer). Unhinted prompts reach 1,867 tokens and truncation prompts 2,987. Masking prompts reach 3,786: 21 of 6,580, from six problems at H ≤ 0.7, exceed the 3,072 tokens a 4K context leaves beside the output budget. The sampler shortens the output budget for those in 128-token steps. The fix did not change these lengths.

**Sampler failure.** The first sampler job (`/dml/olv2-delphi-3e18-sample`) was OOM-killed at 24 GB after 1,920 of 5,477 prompts. The same sampler and limit completed all 13,818 prompts per rung on 2026-12-07. The cause is not identified. Samplers now request 64 GB, and each driver runs resume passes until every prompt has a row ([`rung.sh`](scripts/rung.sh); the first version is kept as [`rung_v1_24gb.sh`](scripts/rung_v1_24gb.sh)).

#### Limitations

- No model scores yet. This entry is the record of the eval change and the run design.
- Reused rollouts come from sampler runs on 2026-12-01 and 2026-12-07. New rollouts come from servers launched 2026-12-15 from a newer Marin revision, and we have not checked that the vLLM build is the same. A cell mixes the two only across problems, never within a problem, but a serving-side shift between the dates would bias changed prompts against unchanged ones.
- The leakage audit ignores whitespace and `$` only. An answer rewritten in another form, such as a fraction as a decimal, is not detected.

#### Reproduction

- Source: this branch. Marin `207e14f1af` merged with marin#12569 at `1f29c58668`, plus `scratch_olymp/`.
- Requests: `python -m scratch_olymp.build_requests requests.json.gz`. Published inputs: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/inputs/{requests,requests_changed}.json.gz`.
- Launch: `bash logbooks/144-leak-free-hinted-olympiadbench/scripts/all.sh` starts one idempotent [`rung.sh`](scripts/rung.sh) driver per model on cw-rno2a at production priority. Jobs receive hub-minted storage keys and no secrets. Local reads use [`cwcreds.sh`](scripts/cwcreds.sh).
- Serving: Delphi rungs use two single-H100 replicas each (four for 1e22; four TP2 replicas for 1e23). Mix25 and Snowflake rungs use four single-H100 replicas on the Marin vLLM fork. Snowball base uses three 8×H100 engines with data parallel 8 and expert parallelism.
- Outputs: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/{delphi,mix25,snowflake}/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Folympiadbench-v2%2F)).
- Audit: `python logbooks/144-leak-free-hinted-olympiadbench/scripts/leak_audit.py after`.

### 2026-12-16 00:45 UTC - Leak-free scores: most of the masking hint curve was the leaked answer

With the answer masked out of the hints, hinted OlympiadBench accuracy falls sharply on every model we rescored, and most on masking hints. Delphi 1e23 at a full masking hint drops from 0.647 to 0.214, and Mix25 d1536 from 0.605 to 0.225. On small rungs little is left: every Delphi rung through 1e21 now scores at most 0.038 at any hint level. Laws fitted to the leak-free scores still underforecast each family's largest model with hints, and their unhinted forecasts for the big models are no more trustworthy than before.

#### Background

The [previous entry](#2026-12-15-2315-utc---rescoring-three-recipe-families-on-the-leak-free-construction) found the final answer visible in 263 of 421 full masking hints. A model that copies a visible answer scores without solving the problem, so the leaked curves overstated what a hint contributes. This entry measures by how much, and refits the law acc = f(H, C) per recipe family on scores that no longer include copying.

#### Approach

**Scores.** [`merge_v2.py`](scripts/merge_v2.py) takes new rollouts for the 5,477 prompts the fix changed and existing rollouts for the other 8,341. Each of the 20 models has all 13,818 rows and exactly the changed prompts replaced. Analyses use 655 problems; 2255, 2276 and 2341 are excluded for a grader timeout.

**Fits.** [`fit_v2.py`](scripts/fit_v2.py) fits the paper's joint law, acc = max(F, L + (A − L)·sigmoid(b1·(C − 20) + b2·H + b0)) with C = log10 training FLOPs, separately per family and hint method. Each fit uses every rung below its target: Delphi 3e18–1e22 forecasting 1e23, Mix25 d512–d1536 forecasting Mochi base, and Snowflake d512–d1024 forecasting Snowball base. Intervals are 90% bootstraps over problems.

#### Results

**The leak carried most of the masking signal.** Accuracy at H = 1, leaked → leak-free:

| Delphi | Unhinted | Truncation H = 1 | Masking H = 1 |
|---|---|---|---|
| 3e18 | 0.004 | 0.017 → 0.014 | 0.076 → 0.014 |
| 3e19 | 0.008 | 0.036 → 0.021 | 0.181 → 0.023 |
| 3e20 | 0.010 | 0.061 → 0.037 | 0.244 → 0.034 |
| 1e21 | 0.010 | 0.065 → 0.038 | 0.302 → 0.037 |
| 1e22 | 0.011 | 0.122 → 0.074 | 0.485 → 0.077 |
| 1e23 | 0.016 | 0.275 → 0.214 | 0.647 → 0.214 |

| Mix25 | Unhinted | Truncation H = 1 | Masking H = 1 |
|---|---|---|---|
| d512 | 0.006 | 0.036 → 0.023 | 0.168 → 0.023 |
| d768 | 0.012 | 0.083 → 0.065 | 0.311 → 0.064 |
| d1024 | 0.017 | 0.114 → 0.114 | 0.391 → 0.114 |
| d1536 | 0.035 | 0.307 → 0.228 | 0.605 → 0.225 |

| Snowflake | Unhinted | Truncation H = 1 | Masking H = 1 |
|---|---|---|---|
| d512 | 0.008 | 0.054 → 0.034 | 0.167 → 0.034 |
| d768 | 0.015 | 0.083 → 0.076 | 0.283 → 0.073 |
| d1024 | 0.026 | 0.103 → 0.084 | 0.350 → 0.087 |
| Snowball base | 0.362 | 0.560 → 0.546 | 0.597 → 0.548 |

Unhinted prompts did not change. At H = 1 the two methods now agree, as they should: both show the whole solution with the answer masked. Snowball base loses the least at H = 1, though its masking curve drops by 0.08 at H = 0.5 (0.524 → 0.443).

![Delphi leak-free hint curves and their change](figures/v2_curves_delphi.png)

*Figure 2. Delphi. Top: leak-free accuracy by hint level, one line per rung. Bottom: leak-free minus leaked, paired by problem, with 95% intervals.*

![Mix25 leak-free hint curves and their change](figures/v2_curves_mix25.png)

*Figure 3. Mix25, same layout.*

![Snowflake leak-free hint curves and their change](figures/v2_curves_snowflake.png)

*Figure 4. Snowflake rungs and Snowball base (dashed), same layout.*

**Small rungs carry little signal.** Delphi's ten rungs from 3e18 to 1e21 span 2.5 decades of compute and stay within 0.014–0.038 at H = 1. Only 1e22 and 1e23 separate from them. Mix25 spreads more evenly, from 0.023 at d512 to 0.228 at d1536.

**Forecasts for each family's largest model:**

| Delphi 1e23 | Observed | Masking law | Truncation law | Sigmoid |
|---|---|---|---|---|
| Unhinted | 0.016 | 0.020 [0.015, 0.025] | 0.007 [0.006, 0.009] | 0.015 |
| H = 1 | 0.214 | 0.167 | 0.138 | — |
| Mean absolute error, 21 cells | — | 0.039 | 0.034 | — |

| Mochi base (Mix25) | Observed | Masking law | Truncation law | Sigmoid |
|---|---|---|---|---|
| Unhinted | 0.378 | 0.327 [0.297, 0.368] | 0.516 [0.352, 0.608] | 0.321 |

| Snowball base (Snowflake) | Observed | Masking law | Truncation law | Sigmoid |
|---|---|---|---|---|
| Unhinted | 0.362 | 0.211 [0.105, 0.359] | 0.099 [0.087, 0.109] | 0.359 |
| H = 1 | 0.548 | 0.730 | 0.099 | — |
| Mean absolute error, 21 cells | — | 0.054 | 0.297 | — |

Per-cell forecasts and fitted parameters are in [`results/`](results/).

![Delphi fit on 3e18–1e22 and the 1e23 forecast](figures/v2_fit_delphi.png)

*Figure 5. Delphi. Solid lines fit the eleven smaller rungs; the dashed line forecasts 1e23 with a 90% band; hollow circles are 1e23's scores.*

![Mix25 fit and the Mochi base forecast](figures/v2_fit_mix25.png)

*Figure 6. Mix25 fitted on all four rungs, with the Mochi base forecast and its unhinted score.*

![Snowflake fit and the Snowball base forecast](figures/v2_fit_snowflake.png)

*Figure 7. Snowflake fitted on all three rungs, with the Snowball base forecast and its scores.*

- **Delphi.** The masking law's unhinted forecast for 1e23 now brackets the observation (0.020 against 0.016); on the leaked scores it forecast 0.052. With hints it still underforecasts: 0.167 against 0.214 at H = 1, and 1e23's points lie above the 90% band from H = 0.3 up.
- **Mix25.** The masking fit is degenerate. Its ceiling A fits to 0.335, so the Mochi forecast is nearly flat in H (0.327 to 0.335) and lands near 0.378 because of where the ceiling fell. Truncation leaves its ceiling free and forecasts 0.516 with a wide interval.
- **Snowflake.** The masking law's unhinted forecast for Snowball rises from 0.117 on the leaked scores to 0.211, with an interval that reaches 0.359. Its error over the whole curve falls from 0.122 to 0.054. Truncation's ceiling pins at 0.099 and it forecasts a flat line.

![Leak-free hinted OlympiadBench by compute, one row per family](figures/v2_by_family.png)

*Figure 8. Leak-free accuracy at H = 0, truncation H = 1 and masking H = 1 against training compute, one row per recipe family. Stars mark Mochi base and Snowball base.*

#### Limitations

- Reused and new rollouts come from servers launched on different dates and Marin revisions. A serving-side shift would bias changed prompts against unchanged ones. Unhinted prompts were not resampled, so this run cannot measure such a shift.
- Each rung has one seed. Near the floor, differences of 0.005 between small rungs are within problem-sampling noise.
- Mochi base has no hinted scores, so only its unhinted forecast can be checked.
- The top models' masking curves dip from H = 0.9 to H = 1.0 (Delphi 1e23 0.241 → 0.214, Mix25 d1536 0.261 → 0.225). We have not explained this.
- Three reused rollouts carry grader errors (two on Snowflake d768, one on Snowball base) and count as failures.
- The redaction matches the answer across whitespace and `$` only. An answer restated in another form can still appear in a hint.

#### Reproduction

- Rollouts: `s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/olympiadbench-v2/{delphi,mix25,snowflake}/`; merged per-model scores under `olympiadbench-v2/merged/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fhinted-scaling-laws%2Folympiadbench-v2%2Fmerged%2F)).
- Runs: 20 models on cw-rno2a from 22:28 UTC on 2026-12-15 to 00:18 UTC on 2026-12-16, launched by [`all.sh`](scripts/all.sh). Every model reached 5,477 new rows.
- Merge: `python scripts/merge_v2.py <old delphi> <old mix25> <old snowflake> <v2 csvs> results/changed_keys.json <out>`.
- Fits and Figures 5–7: `python scripts/fit_v2.py scripts <staged dir> <out>`, where the staged dir holds `res/` (Delphi) and `cmp/{mix25,snowflake}-olympiadbench/` from the merge. [`fit_families.py`](scripts/fit_families.py) holds the shared loading, fitting and plotting code.
- Figures 2–4: `python scripts/plot_v2_curves.py scripts <leaked dir> <staged dir> <out>`. Figure 8: `python scripts/plot_by_family.py <staged dir> <png>`.

### 2026-12-16 03:15 UTC - Framing correction: the paper's masking keeps the answer

The two entries above call the first masking hints "leaked". That is the wrong frame. The paper's own GSM8K masking leaves the reference solution intact, and the final answer is visible in most of its hints. This logbook therefore measures a variant, masking with the answer redacted, against the paper's protocol. It does not replace the scores in [#67](https://github.com/marin-community/marin-logbooks/issues/67), which follow the paper.

#### Background

[Hinted Scaling Laws](https://arxiv.org/abs/2611.02270) treats its benchmarks differently. For GSM8K, the reference is the benchmark's solution with the final answer line removed, and only truncation replaces remaining occurrences of the answer with `<mask>` (Appendix A). For AIME and HLE, a model rewrites each solution to stop before the answer, because under masking "the hint level H would otherwise just be the probability of revealing the answer" (Appendix B).

#### Approach

[`gsm8k_answer_audit.py`](scripts/gsm8k_answer_audit.py) builds the paper-protocol GSM8K hints for the first 256 test problems with our replication of the paper's code and counts hints that contain the final answer as a standalone number.

#### Results

| GSM8K, paper protocol | H = 0.1 | H = 0.5 | H = 1.0 |
|---|---|---|---|
| Masking hints that show the answer | 43 of 256 | 143 of 256 | 248 of 256 |
| Truncation hints that show the answer | 0 of 256 | 0 of 256 | 0 of 256 |

A GSM8K solution's last step computes the answer, so removing the final answer line leaves it in the reference. Our first OlympiadBench masking hints behaved the same way (263 of 421 at H = 1) and so matched the paper's Delphi setup. The redacted variant in this logbook matches the paper's stated principle for AIME and HLE.

What the earlier entries measured still stands, restated: with the answer redacted, masking accuracy at a full hint falls from 0.647 to 0.214 on Delphi 1e23 and from 0.605 to 0.225 on Mix25 d1536. Much of the masking curve depends on the answer being visible.

#### Limitations

- The redacted truncation scores from this logbook are used in #67's forecasts, since the paper redacts the answer under truncation. The redacted masking scores are not.
- We have not tested the paper's AIME and HLE approach of rewriting solutions to stop before the answer.

#### Reproduction

- `python logbooks/144-leak-free-hinted-olympiadbench/scripts/gsm8k_answer_audit.py`

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs: [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (open)
- Reproduction instructions:
- Remaining uncertainty:
