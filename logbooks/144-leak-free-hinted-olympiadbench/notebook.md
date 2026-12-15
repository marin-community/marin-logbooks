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

## Final decision

- Selected approach and evidence:
- Rejected alternatives and why:
- Marin contribution PRs: [marin-community/marin#12569](https://github.com/marin-community/marin/pull/12569) (open)
- Reproduction instructions:
- Remaining uncertainty:
