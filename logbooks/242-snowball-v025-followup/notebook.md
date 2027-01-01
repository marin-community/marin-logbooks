---
title: "Measure and reduce Snowball v0.25 loops"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/242"
related_issues: [115, 188, 191, 195, 198, 203, 208, 222, 223, 241]
research_branch: "research/242-snowball-v025-followup"
marin_base_revision: "b55979817a17915e244580cf4437411f8d6d6159"
archive_template_revision: "2f38b335b7c38638b3619e5cf63c24f3124be2e2"
status: active
---

# Measure and reduce Snowball v0.25 loops

## Question and decision criteria

How often does v0.25 loop, and how much of Snappy's effect can transfer to a
weights-only Snowball checkpoint? Measure the unmodified checkpoint, static
brake-head scaling, the full position-gated hook in vLLM, and short
self-distillation from that hook. Use the same loop protocol, matching
decoding settings and paired regression probes. Among the two weights-only
variants, select the one that recovers the most of the full hook's loop
reduction while passing the probes. Report the three variants before selection.

## Baseline

The [M1-d merge](https://github.com/marin-community/marin-logbooks/issues/191)
already has 23 sealed December benchmark records. The [comparison in #222](https://github.com/marin-community/marin-logbooks/issues/222#issuecomment-8213830868)
lists the v0.1, v0.2 and v0.25 scores. The v0.2 loop audit found 35.2% any-loop,
11.7% strict and 23.5% paraphrased rambling at equal benchmark weight. Length
stops were 9.3% macro and 16.6% micro. These rates use the 23-family census and
stratified judge panel in the [published #115 audit](https://github.com/marin-community/marin-logbooks/issues/115#issuecomment-8164456973).

## January 1, 2027 — Freeze the v0.25 audit inputs

The [sealed merge manifest](https://github.com/marin-community/marin-logbooks/blob/9216c97829a41566a3747080ed131222ddb6f43d/logbooks/191-snowball-v02-weight-merging/december-m1d-runs.json)
pins all 23 Reno run IDs. The local manifest matches the published file.
The adapter reuses the #115 census, 16/9/5 stratified judge sample per
benchmark, frozen two-pass judge, and original reducer. The parallel exact
repeat measurement reuses the [Snappy strict-loop scorer](https://github.com/marin-community/marin-logbooks/blob/f15e194ad98/logbooks/203-loop-regress/scripts/audit_strict198_stage.py),
including its runaway filter. Retokenization uses the Snowball checkpoint's
own tokenizer. Both passes read the same sealed archives.

Run `audit.py census --output OUTPUT` on regional CPU in Reno, then
`audit.py judge --output OUTPUT` against that receipt with the approved judge
credential reference. The adapter verifies the upstream source checksums before
executing the archived code. The exact-repeat and judge-defined strict-loop
rates answer different questions and are reported separately.

## January 1, 2027 — Snowball v0.25 loop results

Both deterministic passes scored the same 17,698 trials in all 23 benchmarks.
The authorized frozen two-pass judge returned 671 valid judgments from 690
sampled trials. First-pass parsing failed on 19 trials and second-pass
parsing failed on zero. The earlier attempt failed to connect to the judge.
The measured attempt used the same panel and a separate output version with
job-scoped HTTPS access to the judge endpoint.

| December audit metric | v0.2 | v0.25 |
| --- | ---: | ---: |
| Any loop, macro | 35.2% | 28.22% [24.90, 31.54] |
| Judge-classified strict loop, macro | 11.7% | 7.70% [6.17, 9.23] |
| Paraphrased rambling, macro | 23.5% | 20.52% [17.32, 23.72] |
| Length stops, macro | 9.3% | 9.22% |
| Length stops, micro | 16.6% | 15.39% |

Intervals are 95% intervals from the frozen stratified reducer. Any-loop
macro fell by 7.0 percentage points and paraphrased rambling fell by
3.0 points. The comparisons use the published [v0.2 #115 audit](https://github.com/marin-community/marin-logbooks/issues/115#issuecomment-8164456973).

The separate Snappy scorer flagged 1,788 exact periodic repeats, or 4.86%
macro and 10.10% micro. Its runaway filter retained 1,621 trials, or 3.65%
macro and 9.16% micro.

The prior-work search found no comparable suite-wide v0.1 loop or rambling
rate. It found the [MRCR-only census](https://github.com/marin-community/marin-logbooks/blob/48fc7ad13f83709519036ae43b6e787713f9e217/logbooks/195-lc-ordinality/notebook.md).
MRCR length stops were 4/1,196 for v0.1, 38/1,196 for v0.2, and 29/1,196 for
v0.25.

## January 1, 2027 — Adapt the mechanism replay to Snowball

The released Snowball checkpoint is Grug MoE with 26 decoder layers, width
2,560, 20 query heads and five KV heads. Reuse the matched trace builder and
teacher-forced recorder on Snowball's own traces. Record residuals at all
26 layers and rank signed OV contributions across the full model. Select
brake heads only for the static variant.

Fit the conditional intervention on the mechanism training split and freeze it
before the held-out probes. Record any fit-item overlap with the December
policy separately. Train the distillation variant from v0.25 on independently
qualified prompts with verified, complete responses from the hooked teacher.
Reuse paired evaluation inputs and regression probes across the three edited
variants. Run the full hook with CUDA graphs enabled in eval serving.

## January 1, 2027 — Qualify the mixed RL sources

Build thirds for instruction following, ordinal binding, and Taskforge plus
SWE-rebench. Use equal RealIF and Cascade IF shares within the instruction-
following third. Pin the qualified RealIF release, the admitted Cascade IF
materialization, the training split of the 8,000-row ordinal-binding release,
the acceptance snapshot from #188, and the latest qualified SWE-rebench
source. The initial #188 snapshot had 635 unique accepted versions. The
executable handoff superseded it with 650 versions, comprising 100 agentic
and 550 chat tasks. Keep its MRCR and IFBench rows in the Taskforge third
and remove cross-third duplicates from the other sources. The executable
export carries both task and accepted-submission digests.

Atlas load `0a334de16e2320706bf0744166edfb79d7b868fb3c6831556bd3da319cbcb9c0`
and East 02A parquet footers agree on 5,585 admitted ordinal-binding training
rows and 7,207 SWE-rebench tasks. The exact Cascade-2 IF-RL source is being
requalified. Use that repaired source if admitted. If the repair fails,
inspect the qualified Cascade mixed releases for an existing executable IF
slice, then use the admitted Nemotron IF alternatives if that slice is empty.

Report effective family shares after deduplication and validation sampling.
Use a uniformly seeded 200-prompt holdout from the assembled cohort. Apply the
same 1,800-second trial deadline across task families. Retain validation-best
and final HF checkpoints and measure both on the complete December policy
after the production-spec smoke and 50-step run.
