---
title: "Can Snowball keep reasoning boundaries intact under compression?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/172"
related_issues: []
research_branch: "codex/172-snowball-integrity"
marin_base_revision: "deb02da31f1625165bf160892848fe69402c4fdb"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: complete
---

# Can Snowball keep reasoning boundaries intact under compression?

## 2026-12-31 — Separate boundary errors from generation cost

This investigation branches from the [compression study at 5c90a5d](https://github.com/marin-community/marin-logbooks/blob/5c90a5d2b7aaab251af2b2277c196498878aded9/logbooks/172-snowball-capabilities/release.md). On the frozen 256 questions, boxperiod got 243 correct in 47,024 generated tokens. Seventeen replies invalidate the reasoning total. Can a decoder that knows the current mode prevent those errors without sacrificing correct answers or spending more tokens?

1. Reconcile the private release, boxperiod, boxpeak, maskmarkers, maskclose and barebox captures. Check returned prompt IDs, generation IDs, request identities, native counters and the original grades. Separately bound the contribution of ambiguous replies. Inspect the actual supervised transitions.
2. Compare constrained and unconstrained boxperiod on the same ordered questions, modes and per-question seeds. Keep serving diagnostics separate from checkpoint results. Never train on these records.
3. Require a complete answer for every request, one nonempty reasoning span on each of 128 algebra turns, none on direct GSM8K, no broken markers, at least 243 correct and at most 47,024 generated tokens. The stretch screen requires 244 correct within 40,700 generated and 30,704 reasoning tokens. Only an unchanged-interface checkpoint can advance to the coordinated 23-task, 13-peer release comparison at uncontrolled mean rank ≤8.126357.

Only aggregate results and reproducible procedures are public. The primary study retains the directspace arm and release evaluation.

## 2026-12-31 — The first illegal token comes too late to close the gap

[Audit source c81524b](https://github.com/marin-community/marin-logbooks/commit/c81524b4bf08c9afe3b416781e3caac40a28c0de) ran locally on CPU with the six verified private first-completion captures, the original training files and the release tokenizer. To reproduce with access, set `RECORDS` to the private study root and `TOKENIZER` to the local tokenizer directory.

```bash
module=experiments.post_training.capabilities172
uv run python -m "$module.integrity" "$RECORDS/practice" "$TOKENIZER/tokenizer.json"
uv run python -m "$module.training_boundaries" "$RECORDS" "$TOKENIZER"
```

[The audit](../../experiments/post_training/capabilities172/integrity.py) matched all 1,536 usage records against the original meter using distances between marker positions. The original grader checks claims, identities, response usage and both counter windows per arm. Returned prompt IDs matched boxperiod exactly and contained no thinking markers. The server meter sees unparsed generation IDs. Its counters agree with the returned IDs, ruling out an answer parser introducing these defects. Algebra and GSM8K are confounded with mode here.

| Checkpoint | Correct | Generated | Nested | Orphan | Unclosed | Strict algebra / direct | Reasoning range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Release | 244 | 122,102 | 0 | 0 | 0 | 128 / 128 | 92,114 |
| boxperiod | 243 | 47,024 | 8 | 9 | 0 | 120 / 119 | 31,912–34,509 |
| boxpeak | 232 | 36,182 | 0 | 11 | 1 | 127 / 117 | 22,400–24,061 |
| maskmarkers | 239 | 46,013 | 0 | 66 | 2 | 22 / 127 | 7,593–27,580 |
| maskclose | 236 | 52,493 | 4 | 3 | 7 | 117 / 125 | 37,435–38,816 |
| barebox | 172 | 42,096 | 1 | 1 | 0 | 127 / 126 | 37,298–37,908 |

Strict algebra requires a leading opening, nonempty interior and exactly one pair. Direct requires zero markers. Completeness is checked separately. Every unclosed turn was empty under the grader and ended without a length cutoff. All compact arms have **undefined official reasoning totals**. Each range uses the original cost for every unambiguous reply, charging unfinished spans through termination. Each malformed reply contributes an interval from zero to its full nonmarker length. This bounds token allocation under the marker protocol, with no estimate of unmarked cognitive work. Missing openings make maskmarkers particularly misleading.

On boxperiod the eight nested algebra replies got 8/8 in 1,535 tokens, versus 117/120 in 33,041 for the rest. All eight reopened after a newline and an earlier box. Nine direct orphans got 8/9 in 1,095 tokens, versus 110/119 in 11,353. All nine immediately preceded a box and six had an earlier box. The two malformed groups consumed 2,630 tokens. The other replies alone cost 44,394 generated and 31,912 reasoning. Only 294 algebra and 88 direct tokens remain from the first illegal ID inclusive. With fixed prefixes, even deleting those suffixes leaves 46,642 tokens, 5,942 over budget. This bounds local savings for fixed prefixes. Decoding may also change earlier choices.

[Training replay](../../experiments/post_training/capabilities172/training_boundaries.py) matched the rendered tokens and loss spans for 544 examples in each of three arms. All 272 thinking targets repeat the final box inside reasoning with a period, then close and emit the same box. All 272 direct targets go from work through a newline to a box. Boxperiod supervises 53,381 tokens. Masking only closings removes 272 and masking both removes 544. The latter leaves only 24 algebra openings and 65 algebra orphans. Across all six arms every nested opening (13) followed a newline after a box and every orphan (90) immediately preceded a box. The evidence favors competing learned continuations around answer formatting and loss of mode control. It does not establish a unique causal feature or rule out numerical sampling variation.

## 2026-12-31 — Matched serving experiment

Use the [pinned practice runtime](../172-snowball-capabilities/release.md) at Marin 75a5690b0ff2e1510d73e576649e3e059f06da9a with its [seven file checksums](runtime.sha256), the same release generation configuration, and the boxperiod manifest pinned in [launch.py](launch.py). Copy release_meter, release_practice, release_parity and marker_policy from the capabilities172 module alongside [processor.py](processor.py) in the campaign's ih172 package. Retain the original top-level ih172_release_meter observer. Use the study checkout's Iris and Rigging packages first on PYTHONPATH and the pinned campaign checkout as the working directory. Supply the original metered release snapshot and an isolated regional output prefix via MARIN_PREFIX.

```bash
for arm in control guard
do
  uv run --no-sync python "$BOOK/launch.py" "$RECORDS" "$SNAPSHOT" "$arm" v1 --submit
done
```

Both servers use synchronous scheduling so the processor sees completed output IDs. Keep compilation and CUDA graphs enabled. Each coordinator and its eight-H100 Reno worker use interactive priority. Both use [the original practice requests](../../experiments/post_training/capabilities172/release_practice.py), 16 concurrent, temperature and top-p 1, seeds 172000–172255 and the 32,768 cap. Only guard installs the [constraint](../../experiments/post_training/capabilities172/marker_policy.py). Require an opening first in thinking mode, block restarts and empty spans, block both stop IDs until a token follows the close, and prohibit both markers in direct mode. Report any cutoff or empty reply. Compare to the synchronous control first and the archived standard run separately. These arms test serving only.

Both v1 coordinators launched from [7c50605](https://github.com/marin-community/marin-logbooks/commit/7c50605030d1b97fcde60b4f19c34c2a272fa08c). The controller confirmed interactive priority for both parents and both children. The worker startup configurations confirmed synchronous scheduling in both arms and the extra processor only in guard.

| Coordinator | Worker |
|---|---|
| ih172-integrity-control-v1 | inference-db7eddaa904f48d584dc3ee7c2830380 |
| ih172-integrity-guard-v1 | inference-49850fe48b6c446ea6b424bbba1487a5 |

After both coordinators succeed, use [capture.py](capture.py) on each private launch receipt and pass both complete directories to the audit. Compare token identity and locate the first disagreement relative to the first illegal marker. Same seeds need not give identical generation under dynamic batching.

```bash
umask 077
for arm in control guard
do
  uv run python "$BOOK/capture.py" "scratch/ih172-integrity-$arm-v1.lock"
done
uv run python -m experiments.post_training.capabilities172.integrity \
  "$RECORDS/practice" "$TOKENIZER/tokenizer.json" \
  scratch/ih172-integrity-control-v1 scratch/ih172-integrity-guard-v1
```

## 2026-12-31 — Correcting the runner mismatch

Both coordinators succeeded without failure or preemption. [Analysis 1d48790](https://github.com/marin-community/marin-logbooks/commit/1d4879078a522e77c6d645ebd63444ee599552da) verified all 515 objects per arm and both native windows. The synchronous control scored 239 in 48,239 generated tokens with 14 malformed replies, including one unclosed reply. Guard scored 236 in 54,977 generated and 38,868 reasoning tokens with 128 valid thinking and 128 valid direct replies, zero malformed, unclosed, empty or cut off. Only one pair had identical output IDs. No pair first diverged at the control's illegal marker.

**The first comparison mixes a runner change with the constraint.** Startup logs show that the [pinned vLLM build](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/config/vllm.py#L2745-L2755) falls back to Model Runner V1 for custom processors. Disregard the first delta as an estimate of the decoder effect. Launch `pass v1 --submit` with the same configuration and the same three-argument adapter returning unchanged logits. Compare this V1 control to the original guard. Retain the unmodified synchronous control as a separate reference.

The first balanced box is also too late to explain the generation gap. On archived boxperiod, only 1,785 tokens follow that box across 256 replies, including stops and final answers. The shortest original ID prefix containing the balanced expression already accounts for 45,239 tokens. Among the 120 clean algebra replies, only 296 reasoning tokens follow it. Release spends 22,287 reasoning tokens after the first box. An inner box occurs on all 128 release replies and 115 of 120 clean boxperiod algebra replies. Every unclosed reply across the original six arms had a complete box, but its span never closed. The grader correctly treats the final answer as empty.

## 2026-12-31 — Preserve the native sampler

To separate the guard from the runner, also test on V2. Use [a worker subclass](worker.py) at the wheel pin above to pass the same constraint the committed token history just before V2 sampling. Retain its original per-request random number generator, compiled forward pass and CUDA graphs. Reading committed history back to the host costs latency. This implementation is a diagnostic, and only covers single-turn frozen headers without speculation.

Launch `nativeguard v1 --submit` for a V2 comparison against control with synchronous scheduling, then `asyncguard v1 --submit` with the archived default scheduling against standard boxperiod. Treat each arm as an independent serving result. Neither changes model weights. Keep the same panel, request hashes and budgets. Require complete counters and zero boundary failures even if seed agreement improves.

## 2026-12-31 — Matched execution record

The extra jobs used interactive priority on both levels, verified in the controller. The peak request across this investigation was three concurrent eight-H100 workers. No new training data or checkpoints were produced.

| Coordinator | Worker | Source |
|---|---|---|
| ih172-integrity-pass-v1 | inference-cd140e7ef1ea4bd1a42c063dde110fec | [f8464f8](https://github.com/marin-community/marin-logbooks/commit/f8464f8552d71d7ba205ef5fb3dcd7e1ecde2f76) |
| ih172-integrity-nativeguard-v1 | inference-901e055dd199438d821125c6f49bad0a | [12a00c1](https://github.com/marin-community/marin-logbooks/commit/12a00c13513790e28f5bdf03566a8c17645caeb0) |
| ih172-integrity-asyncguard-v1 | inference-b30111c36ee1425296e325e0ed1b33bb | [12a00c1](https://github.com/marin-community/marin-logbooks/commit/12a00c13513790e28f5bdf03566a8c17645caeb0) |

For the final launcher, stage both processor.py and worker.py. Set BOOK to this notebook directory and SNAPSHOT to the verified release launch JSON. The launcher checks each configuration file digest and the bundled source files. Use local [short-lived storage access](../../docs/ops/coreweave-user-migration.md#3-local-coreweave-s3-access-fsutil-and-scripts) for capture. Run the commands from the study root after returning from the campaign workspace.

```bash
umask 077
for arm in pass nativeguard asyncguard
do
  uv run python "$BOOK/capture.py" "scratch/ih172-integrity-$arm-v1.lock"
done
audit=experiments.post_training.capabilities172.integrity
uv run python -m "$audit" "$RECORDS/practice" "$TOKENIZER/tokenizer.json" \
  scratch/ih172-integrity-{pass,guard,control,nativeguard,asyncguard}-v1
```

The three follow-up coordinators were running while their workers awaited Kueue admission in Reno. The pass worker's initial pod was deleted before serving. Iris automatically created attempt 1. No practice claims existed for any of the three jobs at the queue check. A running coordinator alone does not establish GPU allocation.

## 2026-12-31 — Include balanced mode failures

[Audit 5436557](https://github.com/marin-community/marin-logbooks/commit/5436557c2778acc56b89b2278834eac2f1877f34) adds overlapping reply flags alongside transition counts. The 1,536 archived replies and 512 initial serving replies contained no sequences with two or more complete pairs. A complete pair here is an opening immediately followed by a closing in the marker subsequence. Empty pairs still fail the strict thinking check.

Maskmarkers skipped 104 algebra openings. Of those replies 65 had orphan closings and 39 had no markers. Two of the 24 replies that opened never closed. Barebox also produced one balanced reasoning span of 168 tokens in direct mode. Neither the 39 missing pairs nor that direct span triggered the official malformed counter. Require per-mode checks in addition to zero malformed, unclosed, empty and truncated replies. This preserves the official accounting and filters out failed modes even when every marker balances.

The following 24 tests passed on CPU, including exhaustive meter parity for token sequences of length one through six over the three token classes and both finish reasons.

```bash
tests=experiments/post_training/capabilities172
uv run --no-sync --with pytest-xdist --with pytest-asyncio python -m pytest -n 0 -q \
  "$tests"/test_{marker_policy,integrity,release_practice,release_meter}.py
```

## 2026-12-31 — V1 guard clears errors at equal accuracy and higher cost

The pass coordinator succeeded after the worker admission retry. Startup logs confirm V1, synchronous scheduling and the pass-through adapter. [Analysis d3f96d9](https://github.com/marin-community/marin-logbooks/commit/d3f96d96149bc5b769e9767c9ace9adcb316bdd7) checked both private receipts, request and prompt identities, grades, original IDs and all counter deltas. Use the audit command above with pass and guard in that order.

| Group | Pass correct | Guard correct | Pass generated | Guard generated |
|---|---:|---:|---:|---:|
| Nine algebra questions above 512 tokens in archived boxperiod | 8 | 9 | 12,035 | 14,489 |
| Other 119 algebra | 117 | 117 | 22,133 | 25,555 |
| Direct GSM8K | 111 | 110 | 15,268 | 14,933 |
| All | 236 | 236 | 49,436 | 54,977 |

Pass had eight nested openings in seven algebra replies plus 15 direct orphans. No empty, unclosed or truncated replies occurred. Its official reasoning total is unknown, with diagnostic range 27,524–37,430. Guard produced all 128 valid thinking spans and 128 direct replies, no boundary or completion failures and 38,868 reasoning tokens. That exceeds even the pass upper bound by 1,438. Three answers improved and three regressed.

On the 22 affected questions both arms got the same 20 correct. Guard generated 912 fewer tokens there and 6,453 more on the other 234. Exactly 128 pairs had identical IDs. For 11 of the 22 failures (four algebra and seven direct), IDs matched until the illegal token and first diverged there. Those 11 saved 330 tokens. These are descriptive subsets selected by the control. Equal seeds do not isolate the effect at every position. The observed total change was +5,541. Keep the guard as a diagnostic. It fails the panel accuracy and cost gates.

## 2026-12-31 — Default-scheduling V2 guard exceeds both token budgets

Asyncguard succeeded with no failed or preempted coordinator attempts. Logs confirmed the V2 worker, no synchronous override and all 16 request groups. The [paired audit](https://github.com/marin-community/marin-logbooks/commit/d3f96d96149bc5b769e9767c9ace9adcb316bdd7) verified all 515 objects and both counter windows. Pass only the asyncguard directory after the tokenizer to compare with the archived standard boxperiod replies.

| Group | Standard correct | Guard correct | Standard generated | Guard generated |
|---|---:|---:|---:|---:|
| Fixed long nine | 9 | 9 | 13,945 | 16,830 |
| Other 119 algebra | 116 | 118 | 20,631 | 25,640 |
| Direct GSM8K | 118 | 118 | 12,448 | 13,907 |
| All | 243 | 245 | 47,024 | 56,377 |

Four answers improved and two regressed. All 17 originally malformed replies retained their grades (16 correct) and together saved 319 tokens. Twelve first diverged exactly at the illegal ID and saved 100 tokens. Only 118 of 256 replies were identical. The 239 other replies added 9,672 tokens. Masking changes execution and batching, and the control is historical. The net gain of two answers is too small to establish an accuracy benefit.

All 128 algebra replies had one leading nonempty reasoning pair and all 128 direct replies were marker-free. No malformed, unclosed, truncated or empty replies occurred. The 41,289 reasoning tokens exceed the target by 10,585 and even exceed the original conservative upper bound by 6,780. Generation exceeds the target by 15,677. This is a serving result. Do not nominate the checkpoint.

## 2026-12-31 — Synchronous V2 guard clears boundaries with 664 more tokens

The nativeguard coordinator succeeded and the logs confirm synchronous V2 execution. [Paired analysis d3f96d9](https://github.com/marin-community/marin-logbooks/commit/d3f96d96149bc5b769e9767c9ace9adcb316bdd7) matched the control and nativeguard receipts, IDs and both counter windows. The control had seven nested openings across six replies, one of them also unclosed, plus eight direct orphans. Its reasoning interval is 32,307–34,973. The guarded 34,922 lies inside this interval. No direction of reasoning change is established.

| Group | Control correct | Guard correct | Control generated | Guard generated |
|---|---:|---:|---:|---:|
| Fixed long nine | 8 | 9 | 11,307 | 14,940 |
| Other 119 algebra | 117 | 117 | 23,711 | 21,169 |
| Direct GSM8K | 114 | 119 | 13,221 | 12,794 |
| All | 239 | 245 | 48,239 | 48,903 |

Seven answers improved and one regressed. With only eight discordant pairs, the exact two-sided sign test gives 18/256 (0.0703) before accounting for repeated comparisons. On the 14 malformed control cases, guard gained two answers, lost none and saved 487 tokens. Eight of those pairs first diverged at the illegal token and saved 433 tokens. The remaining 242 questions added 1,151 tokens. Only 122 response pairs had identical output IDs. Variability across scheduled batches limits causal interpretation beyond the structural guarantee of the mask.

## Decision for #172

**Keep both marker labels and add strict per-mode checks to the practice screen. Use the guard only for diagnosis.** None of the guarded runs met the first milestone. All three had zero malformed, unclosed, empty or truncated replies, exactly one nonempty leading pair on each algebra turn and no markers on any direct turn. This covers 768 completions on the same 256 questions. The implementation is specific to these headers and cannot guarantee an answer before the length cap.

| Comparison | Correct | Generated | Reasoning | Malformed replies |
|---|---:|---:|---:|---:|
| V1 pass → guard | 236 → 236 | 49,436 → 54,977 | Unknown → 38,868 | 22 → 0 |
| V2 synchronous control → guard | 239 → 245 | 48,239 → 48,903 | Unknown → 34,922 | 14 → 0 |
| V2 standard archive → default-scheduling guard | 243 → 245 | 47,024 → 56,377 | Unknown → 41,289 | 17 → 0 |

The shortest guarded run still spent 1,879 more tokens than standard boxperiod. It reached 2.64× reasoning and 2.50× total compression relative to release. It needs another 4,218 reasoning and 8,203 total tokens saved to meet the practice budgets. No unchanged-interface checkpoint qualifies for the Figure 2 comparison. No full-suite run or Marin contribution PR follows from this result.

For the next checkpoint-only test, keep the existing training examples and supervised boundaries. Upweight the direct transition into the final box and the thinking transition out of the inner box, keeping other token weights and the optimizer fixed. These are the decisions at which direct turns can borrow a closing marker or a thinking turn can restart. Predict fewer orphans and nested openings without losing initiation. Reject the change if unclosed replies rise or direct accuracy falls. Test shorter pre-box derivations independently, with the long nine and other 119 reported separately. The guard alone provided no consistent generation savings.

All five coordinators succeeded. Iris recorded normal worker teardown after each collection. The five new captures contain 1,280 first replies in 2,575 private objects, under 4 MB of payload in total. The two original named markers, official grading and release metering are unchanged. No panel response entered training.

The final CPU run added test_release_distill.py to the four suites above. All 47 tests passed, and the repository lint entry point passed on every file in this study.
