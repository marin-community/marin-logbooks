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

The first census processed 17,698 scored trials across all 23 benchmarks
with no archive or processing errors. Length stops were 9.216% macro and
15.386% micro. The deterministic #115 lexical screen flagged 5.828% macro.
The 690-trial judge panel completed sampling. The standard evaluation
credential bundle started the frozen two-pass judge after the dedicated
credential reference failed during worker initialization.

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
source. The digest-pinned #188 snapshot has 635 unique accepted versions:
100 agentic and 535 chat. Keep its 50 MRCR and 12 IFBench rows in the
Taskforge third and remove cross-third duplicates from the other sources.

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
