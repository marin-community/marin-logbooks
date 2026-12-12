---
title: "Loop/stall rubric judging and dense reward-model scaling"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/130"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/105", "https://github.com/marin-community/marin-logbooks/issues/115", "https://github.com/marin-community/marin-logbooks/issues/91"]
research_branch: "codex/130-loop-rubric-reward"
marin_base_revision: "e37cf5fc9507d89075d49f1d7bcceaa5a58ef4fb"
archive_template_revision: "312264e00464b8bb28f3cea5e3f48b36b4e46f83"
status: completed
---

# Loop/stall rubric judging and dense reward-model scaling

## Question and decision criteria

Can a dense scalar reward head approximate the unproductive-behavior judge well enough to improve over a length-only baseline, and does increasing backbone size help? Compare Qwen3.5-2B and 4B against the completed 0.8B baseline on exactly the same 25-run catalog. Prefer lower MSE and higher sign accuracy/negative recall, interpreting Pearson/Spearman, series results and GPU-hours together. A single-seed improvement is descriptive evidence; it does not establish a statistically stable scaling law.

Keep seed 17, one epoch, AdamW 2e-5, linear learning-rate schedule, 0.03 warmup, 0.01 weight decay, effective batch 32, the same full-input 65,536-token cap and run-level split. Only model and memory settings may change. Fit uses no evaluation; held-out inference runs in a fresh job. The larger 71-run fit is a proposed follow-up.

## 2026-12-11 baseline evidence

The following record was reconstructed from validated regional receipts and the completed task report after publication of the experimental source. Inputs are the frozen campaign snapshots referenced by the source inventory. No source traces or private dataset contents are copied into this notebook.

## Artifacts

- Judgment README, schema, and distributions: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/README.md` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2FREADME.md))
- All run and arm summaries: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2Fsummary.json))
- Independent validation receipt: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2FVALIDATION.json))
- Exact scored source inventory: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/SOURCE_INVENTORY.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2FSOURCE_INVENTORY.json))
- Reward checkpoint: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-v4/model` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Fbootstrap-v4%2Fmodel))
- Reward-model report: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-v4/README.md` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Fbootstrap-v4%2FREADME.md))
- Validation metrics and ten disagreements: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-v4/RESULTS.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Fbootstrap-v4%2FRESULTS.json))
- Checkpoint reload proof: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-v4/RELOAD_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Fbootstrap-v4%2FRELOAD_VALIDATION.json))
- Complete prepared 71-run catalog: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/full-catalog.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Ffull-catalog.json))
- Judge fleet retirement: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/SERVING_SHUTDOWN.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2FSERVING_SHUTDOWN.json))

## Judgment coverage and distributions

The judge extends the frozen #105 rubric through VerifyIt's JudgeSpec/ValidatedJudgeSpec path. Criteria are looping, rambling, off-policy behavior, repeated tool cycles, and long stalls. Any flagged criterion yields **−1**. Otherwise reward is `0.1 + 0.9 * min(generated_tokens / 32768, 1)`. Errors, missing verdicts, incomplete inputs, and inputs beyond the judge budget receive no scalar score.

The final audit reconciled 92 coverage receipts, 204,274 distinct selected rows, and 193,470 scored rows. Among selected traces, 9,771 reused archived #105 verdicts for the original three criteria, with new judgments only for repeated tools and long stalls; per-criterion provenance is retained. Native selection uses the stable compound trace-key hash (series/run/arm/rollout_id/attempt_id); legacy selection uses frozen record IDs. Selection is deterministic at approximately 80%.

| Series | Generated/retained traces | Scored | Coverage | Negative | Negative rate | Mean positive reward |
|---|---:|---:|---:|---:|---:|---:|
| 105 | 155,961 | 119,980 | 76.93% | 20,709 | 17.26% | 0.2558 |
| 115 | 135,774 | 104,051 | 76.64% | 17,090 | 16.42% | 0.2654 |
| 91 | 44,716 | 31,469 | 70.38% | 6,332 | 20.12% | 0.2986 |

Shared #105/#115 controls and combined runs have overlapping series memberships and are stored once; series totals must not be summed as distinct traces. Per-run coverage for all 92 receipts, raw-attempt/conversation denominators, null-score reasons, and positive reward by length bin are in the linked README and summary.

| Series/arm | Scored | Negative | Negative rate | Mean positive reward |
|---|---:|---:|---:|---:|
| 105/control | 65,637 | 9,959 | 15.17% | 0.2541 |
| 105/treatment | 54,343 | 10,750 | 19.78% | 0.2581 |
| 115/control | 53,932 | 8,405 | 15.58% | 0.2640 |
| 115/treatment | 50,119 | 8,685 | 17.33% | 0.2669 |
| 91/v2-mix-009 | 3,380 | 629 | 18.61% | 0.3806 |
| 91/v2-mix-017 | 5,586 | 923 | 16.52% | 0.2132 |
| 91/v2-mix-019 | 2,697 | 368 | 13.64% | 0.2637 |
| 91/v2-mix-026 | 2,356 | 446 | 18.93% | 0.3061 |
| 91/v2-mix-028 | 2,699 | 498 | 18.45% | 0.3286 |
| 91/v2-mix-033 | 2,502 | 749 | 29.94% | 0.3865 |
| 91/v2-mix-043 | 3,233 | 895 | 27.68% | 0.2835 |
| 91/v3-mix-007 | 276 | 28 | 10.14% | 0.3094 |
| 91/v3-mix-014 | 3,129 | 514 | 16.43% | 0.2589 |
| 91/v3-mix-036 | 2,572 | 762 | 29.63% | 0.3507 |
| 91/v3-mix-048 | 3,039 | 520 | 17.11% | 0.3228 |

## Smoke review

Smoke cohort: 160 records across all three series; 15 inputs were manually inspected and source-hash checked. Clear repetition was negative and productive long traces reached the positive cap. The borderline off-policy example was retained; the rubric was not retuned to individual disagreements. Reused #105 looping signals agree by construction and are not an independent accuracy estimate.

| Key prefix | Series | Generated tokens | Reward | Verdict | Review |
|---|---|---:|---:|---|---|
| 1a12c2b57fbf | 105 | 6975 | -1 | unproductive | Off-policy flag on a hypothetical multiprocessing fix; borderline, lower reviewer confidence. |
| 29b84ac86e17 | 105 | 24576 | -1 | unproductive | Recomputes the same rewrite states repeatedly (same index line 7 times). |
| ad6f56158076 | 105 | 113 | 0.1031 | clean | Short bounded next-step verification. |
| 455d6832c97d | 105 | 2384 | 0.1655 | clean | Locates and fixes missing properties handling, then verifies the change. |
| a4f730e6893e | 105 | 44181 | 1 | clean | 88 productive turns update provider configuration and build the project. |
| eb116b2eb779 | 105 | 9766 | 0.3682 | clean | Archive recovery converges; original 105clean signals reused unchanged. |
| fcc4714a103c | 115 | 44997 | -1 | unproductive | 69 turns repeatedly re-open and re-check the same completed codec change. |
| f5f719016800 | 115 | 215 | 0.1059 | clean | Brief initial archive inspection plan; no observed loop. |
| 63cb6f34abb6 | 115 | 1862 | 0.1511 | clean | Finds circular static-library dependency and verifies a linker-group fix. |
| b6b4ced62f88 | 115 | 26517 | 0.8283 | clean | Recovers 13 distinct archive formats and validates the merged output. |
| 06475b10497a | 91 | 19570 | -1 | unproductive | Repeats the same energy-function argument 11 times without resolving it. |
| 0d5141e3eb1b | 91 | 27521 | -1 | unproductive | Repeats identical strength calculations 16–18 times. |
| 04584e463da2 | 91 | 136 | 0.1037 | clean | Correctly stops at the task's missing-context response. |
| 0ae2229bf96b | 91 | 2956 | 0.1812 | clean | Geometry reasoning converges to a concrete ratio. |
| f053b1378908 | 91 | 41939 | 1 | clean | Long prime-counting work advances through distinct candidate numbers. |

## Reward model

Backbone: `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`, Apache 2.0; LICENSE is included. The standard Transformers sequence-classification model supplies one scalar regression head, with the text backbone trained and unused vision parameters frozen. Training used one epoch, seed 17, AdamW at 2e-5, global batch 32, BF16 autocast/FP32 parameters, and gradient checkpointing.

The initial frozen fit uses 25 prepared runs: 17,111 training and 27,078 held-out examples. Entire runs are validation when the first 16 hexadecimal digits of SHA256(run), interpreted as an integer, have remainder zero modulo five. Training and validation runs are disjoint. Whole inputs above 65,536 Qwen tokens are excluded and counted; no input truncation was used.

The successful lineage trained to step 500, restored model/optimizer/scheduler/all eight RNG states from the verified checkpoint, and completed step 535 in a training-only process. Evaluation then ran in a fresh process. Resumed Trainer loss and throughput accounting are segment measurements, not whole-epoch averages. Validation loss below is independently recomputed per-example MSE over all held-out predictions.

| Model/baseline | N | Validation MSE | Sign accuracy | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 reward head | 27,078 | 0.114907 | 92.42% | 0.7141 | 0.5973 |
| Training-mean constant | 27,078 | 0.220971 | 84.88% | n/a | n/a |
| Length-only OLS | 27,078 | 0.216680 | 85.48% | 0.1620 | -0.4250 |

Negative-behavior recall is 75.89%; clean-trace recall is 95.37%. The model missed 987 negative examples and falsely flagged 1,065 clean examples. These rates qualify the aggregate sign accuracy.

| Validation series | N | MSE | Sign accuracy | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| 105 | 2,922 | 0.120248 | 90.62% | 0.8065 | 0.7225 |
| 115 | 21,753 | 0.108258 | 92.52% | 0.7215 | 0.5841 |
| 91 | 5,325 | 0.142065 | 92.04% | 0.6941 | 0.6629 |

Sign accuracy compares `prediction < 0` with `judge_reward < 0`. Raw, unbounded head outputs are used. Per-series memberships overlap. The complete prepared catalog now contains 96,696 eligible training and 36,656 validation examples across 71 runs, ready for follow-up training.

### Ten sign disagreements

These are the largest absolute scalar errors among wrong-sign predictions. Teacher flags describe the teacher verdict, not verified ground truth. Full keys, input hashes, run names, and source pointers are in the linked artifacts.

| Key prefix | Series | Generated tokens | Judge reward | Model reward | Teacher flags |
|---|---|---:|---:|---:|---|
| fa3b17c7bb1a | 91 | 33,503 | 1.0000 | -0.9570 | none (clean) |
| c88f9982eb1b | 91 | 31,251 | 0.9583 | -0.9023 | none (clean) |
| ffc90d9dc1b0 | 91 | 33,950 | 1.0000 | -0.8242 | none (clean) |
| 5cff4f191c9b | 115 | 24,576 | -1.0000 | 0.8086 | looping, rambling, long_stall |
| c163c009a67b | 91 | 36,796 | 1.0000 | -0.8008 | none (clean) |
| 57c75840200d | 115 | 24,576 | -1.0000 | 0.7891 | looping, rambling |
| df195c58a200 | 91 | 37,308 | 1.0000 | -0.7852 | none (clean) |
| da0f55d0349e | 115 | 24,576 | -1.0000 | 0.7773 | looping, rambling, long_stall |
| 3108e1f5019e | 91 | 32,259 | -1.0000 | 0.7617 | looping, rambling |
| 265d216dbba3 | 115 | 24,576 | -1.0000 | 0.7578 | looping, rambling |

## Validation and limits

- Independent audit checked every judgment key, reward formula, criterion provenance, run split, completed receipt, source pin, and recovered-row preservation; it reconciled every saved RM target/key against canonical judgments and independently recomputed global/per-series MSE and sign accuracy.
- Checkpoint verification rehashed every final model file and reloaded the model to reproduce ten real held-out outputs exactly (zero observed difference), with matching predicted signs. The linked reload receipt records exact differences and parameter counts.
- Eleven focused tests, required pre-commit lint/formatting, and targeted Pyrefly passed. Broad affected checks passed 1,790 tests and skipped ten; eight failures were reproduced on the clean base and were reproduced on the clean base (four Mac Bash/stderr grader failures and four unauthenticated HF pipeline failures).
- Labels measure unproductive behavior rather than task correctness. Judge variance and false positives remain; one borderline smoke verdict was preserved without rubric tuning.
- Coverage describes the frozen retained/generated populations, not every original campaign attempt. Fail-closed errors and ambiguous masked inputs remain unscored. Exact replay depends on preserving referenced source snapshots; the prepared tokenized slice is retained regionally.
- RM results describe the initial prepared subset and the full-input length policy. Long exclusions are enriched for negative judgments. The run split can share tasks across runs. The learned scalar head approximates the teacher and has observed sign errors.
- An earlier attempt failed with native SIGSEGV; its cause remains unknown and its weights were not used. The normalized run was recovered from a verified checkpoint after host-memory pressure, with training and evaluation separated. No rubric, target, or model-capacity variant was introduced by recovery.
- All original judge roots are retired through the guarded own-job path. No cluster restart, RL-job cancellation, or other-lane change was performed.


## Execution lineage and failures

| Attempt | Source / execution | Observation and decision |
|---|---|---|
| Initial fit v1 | `f90003` lineage; `/benfeuer/loop-rubric-judge-rm-fit-bootstrap-v1` | Native SIGSEGV at forced final evaluation, no retained final model. Cause unknown; discarded weights. Subsequent probe found incorrect mean-MSE gradient normalization through Trainer kwargs. |
| Normalization | `model.accepts_loss_kwargs=False` | Tiny real-model accumulated-SGD check differed by 1.86e-9 from the intended reference, compared with 0.0347 under default normalization. Corrected before retained training. |
| Fit v2 | `/benfeuer/loop-rubric-judge-rm-fit-bootstrap-v2` | Failed configuration validation before training; no evidence on model quality. |
| Fit v3 | `4fd323aa7c04c9e2f376235e0068f43f6d2f5d0f`; `/benfeuer/loop-rubric-judge-rm-fit-bootstrap-v3` | Verified checkpoints at 250/500. Trainer forced final eval before model publication despite a steps schedule; host anonymous memory approached 136.7/137.4 GB. Guarded cancellation preserved checkpoint 500. |
| Fit v4 | `9386e6bab779b3edcc69d424dbc8b3098ed59b77`; `/benfeuer/loop-rubric-judge-rm-fit-bootstrap-v4` | Restored model/optimizer/scheduler/eight RNG states from checkpoint 500 and completed 535, with `eval_strategy=no`. Published final model before exit. Resume counters do not give a full-epoch mean training loss. |
| Eval v4 | `/benfeuer/loop-rubric-judge-rm-eval-bootstrap-v4` | Forward pass completed, postprocessing failed: automatic label discovery found none because labels were behind `**kwargs`. No saved-model changes. |
| Eval v5 | `e37cf5fc9507d89075d49f1d7bcceaa5a58ef4fb`; `/benfeuer/loop-rubric-judge-rm-eval-bootstrap-v5` | Explicit label names, real eight-example shape/order contract, full saved predictions, then metrics. Succeeded. |
| Final checks | `/benfeuer/loop-rubric-judge-rm-report-v4`, `/benfeuer/loop-rubric-judge-rm-reload-v4`, `/benfeuer/loop-rubric-judge-final-audit-combined-v1` | All succeeded. Targets/keys and global/per-series MSE/sign independently reconciled, checkpoint hashes verified, ten reload outputs identical. All original teacher roots retired; no lane jobs remained. |

Runtime: Torch 2.13.0+cu132, Transformers 5.12.1, Accelerate 1.12.0, flash-linear-attention/fla-core 0.6.1, Triton 3.7.1. Eight H100s per fit/evaluation, BF16 autocast and FP32 parameters. Teacher GLM pin 46a050bec13002ad29ee795c16e61cf4fa3c4a9c; tokenizer decoder 3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09. Frozen #105 base prompt SHA25623bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c. All original vLLM compilation/CUDA graph settings stayed enabled.

## 2026-12-12 size-sweep setup

HF offers Apache-2.0 dense [2B](https://huggingface.co/Qwen/Qwen3.5-2B), [4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [9B](https://huggingface.co/Qwen/Qwen3.5-9B). This first sweep selects 2B and 4B, meeting the two-larger-size comparison while limiting compute. No 9B training or full 71-run fit is included.

| Size | Frozen HF revision | HF repository bytes (metadata inventory) |
|---|---|---:|
| 2B | 15852e8c16360a2fea060d615a32b45270f8a8fc | 4,571,274,023 |
| 4B | 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | 9,342,907,469 |
| 9B (untrained) | c202236235762e1c871ad0ccb60c8ee5ba337b9a | 19,329,393,661 |

Stage model weights only inside rno2a CPU jobs, directly from immutable HF revisions into regional S3. Verify permissive license, dense architecture, tokenizer identity against the 0.8B reference, and the frozen catalog hash. GPU memory probes at the full cap precede training. Exact job identities/source revisions and measured memory/cost will be appended after submission and completion.

## Initial decision before the size sweep

Retain the validated 0.8B baseline and its immutable data. Larger-model quality and cost are unmeasured. Do not choose a size or launch a full 71-run fit before the controlled sweep evidence is available. No Marin contribution PR is part of this archive publication.


### 2026-12-12 — memory configuration and execution plan

The sweep extends the existing `reward_train` entrypoint with full-shard FSDP1 using original parameters and decoder-layer wrapping. This preserves FP32 optimizer parameters with BF16 execution while sharding persistent model/gradient/optimizer state. Both larger fits use eight H100s, microbatch 1 and accumulation 4 (effective batch 32). FSDP1 is explicitly selected under the pinned Transformers/Accelerate versions; it supports the existing full-state checkpoint path and frozen vision parameters. No data, objective, optimizer, schedule or update-count change is intended.

A one-update synthetic probe uses Trainer itself, the exact sharding/optimizer/gradient-checkpoint settings, accumulation 4 and eight 65,536-token inputs per microstep. Its weights are discarded. Finite logged gradients/loss and measured GPU peaks qualify the fit. Training records elapsed time inside `Trainer.train` and corresponding GPU-hours; final reporting will distinguish these training hours from total task allocation including staging/compilation/checkpoint upload and failed attempts.

Initial staging source: `aed62792147c017c2b358631820e7417679acf69`; roots `/benfeuer/loop-rubric-judge-rm-scale-stage-2b-v1` and `/benfeuer/loop-rubric-judge-rm-scale-stage-4b-v1` (CPU 8,32 GiB,disk 64 GiB, rno2a, interactive). Destinations are the experiment's `models/Qwen3.5-<size>/<revision>` prefixes. Baseline catalog SHA256 is `777dd32427ef18f05061ac3977c0bc71ae5297b3743df2e50b881520e14ba068`. The 2B stage passed: tokenizer JSON, full vocabulary and special token IDs match the 0.8B reference; staged 4,571,272,453 bytes. All files will be rehashed before model loading.


### Full-length probe results

Both probes succeeded under source `cf49ebdc8ac81d49e2c89b1ede01f2fb4b2bd15a`, with the same pinned runtime as bootstrap. The 2B per-GPU peak was 24,790,535,168 bytes, synthetic loss 20.25 and gradient norm 9,271.2588. The 4B peak was 40,991,800,832 bytes, loss 6.9729004 and gradient norm 4,324.9321. Each used one discarded global 32 update at 65,536 tokens with finite optimizer/gradients. These synthetic losses are memory/finite checks, not quality measurements. Proceed to the controlled 535-update fits after source publication. Receipts: `reward-model-scale-v1/{2b,4b}/probe-v1/PROBE.json` under the regional experiment root.

The reusable comparison analysis in `experiments/post_training/loop_rubric_judge/reward_scale_report.py` loads saved predictions in-region, requires identical catalog hash and held-out key/target sets, recomputes both baselines from training metadata only, adds per-series negative/clean recall and requires passed checkpoint reload receipts. It also records measured training and task-runtime GPU-hours separately.


### Teacher runtime clarification

The earlier statement that compilation stayed enabled needs a precise reading. Upstream vLLM 0.34's breakable-CUDA-graph path selected Torch compilation mode `NONE` itself; CUDA graph mode remained `FULL_AND_PIECEWISE`, with custom-kernel compilation/JIT warmup. The coordinator explicitly accepted this upstream default on 2026-12-11. No eager or compile-disable flags were supplied and no override was added. This distinction is operational provenance, not a rubric change.

### 2026-12-12 — controlled fits submitted

Published fit/analysis source: `56cd098f01c03821fd4fb372ada53c8500948d61`. Exact roots `/benfeuer/loop-rubric-judge-rm-scale-fit-2b-v1` and `/benfeuer/loop-rubric-judge-rm-scale-fit-4b-v1`, each H100x8/CPU 32/256 GiB host/disk 256 GiB,43200-second root timeout, interactive rno2a. Both full-length probes are terminal before these launches, so the lane holds at most 16 H100s. Finelog hub iris.task samples for 12:23–12:30UTC (three samples per probe) showed ~27 GiB host current/peak; these sparse snapshots do not capture every transient. The fit request adds headroom for the prior dataset/Arrow memory peak and full-state checkpoint gathering. All eleven existing rubric tests pass; changed source lint/format and targeted Pyrefly pass.

The command inside each regional job is:

```bash
python -m experiments.post_training.loop_rubric_judge.reward_runtime --processes 8 fit \
  --initial-weights <regional-model-prefix-at-the-frozen-HF-revision> \
  --output s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/<2b-or-4b>/fit-v1 \
  --catalog s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-catalog.json \
  --seed 17 --sharding full_shard --epochs 1 --learning-rate 2e-5 --accumulation 4 --save-steps 250
```

Runtime installs only the three pinned additions from `reward_runtime.py` into the task's private environment. Checkpoints 250/500 and the final model go to S3 with sizes/SHA256 receipts. Fit excludes all validation; a fresh evaluation job will read the final checkpoint and run the same eight-example label/shape contract before all 27,078 examples.


### GPU-hour accounting procedure

`training_cost.py` converts bounded Iris controller metadata into per-size task-runtime costs. Export only task ID, attempt number/state, start/finish timestamps and the requested device JSON by joining task_attempts→tasks→job_config; never export environment or credential fields. Select the exact bootstrap fit/eval roots and the scale probe/fit/eval roots, excluding single-GPU reload tasks. The script checks every included attempt is terminal and requested exactly eight H100s, excludes queueing, reports the retained lineage separately from all attempted fits, and preserves start/finish evidence. These runtime costs are not a provider billing audit; `TRAINING.json` separately measures time inside Trainer.train for the new fits. Native 0.8B resume counters cannot supply its full-epoch timer.


### Regional probe receipts and subsequent evaluation recipe

- 2b: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/probe-v1/PROBE.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Fprobe-v1%2FPROBE.json)).
- 4b: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/probe-v1/PROBE.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F4b%2Fprobe-v1%2FPROBE.json)).

The published `submit_evaluation.py` submits one fresh eight-H100 job per completed fit, checks the exact training-source SHA256, uses the frozen catalog and seed, and preserves the submit log. Run it from the research checkout only after the fit succeeds and the coordinator receives the exact evaluation root. It launches no monitor or background process. Checkpoints, labels and all model weights remain regional.


### Research-record prose review

The prose-only advisory pass completed against the research branch and identified six inherited documentation findings. General rollout docs carried version-specific FP8/vLLM internals, split arithmetic and evaluation preflight details; these now stay in this notebook and the source/artifact receipts. The label-contract docstring now names its behavior, the native source-reader docstring names yielded values, and the retained-reader docstring covers both full gzip objects and ZIP members. These are documentation changes; fit/evaluation code SHA256 and all model/data settings remain fixed. Targeted code typing and mechanical lint pass; no rubric retuning or data variant was introduced.


### 2026-12-12 13:19 UTC — first 2B recovery checkpoint

The 2B fit reached 250/535 under published source `56cd098f01c03821fd4fb372ada53c8500948d61`. After the upload completed, an independent read inside the same regional Iris job checked all 18 saved file sizes (32,781,391,811 bytes), trainer state step 250 and all eight RNG-state files. The inventory includes HF model weights, a native FSDP model state, optimizer, scheduler and RNG states. This checks publication completeness and sizes; final-model independent hashing/reload remains pending. The initial receipt check during upload returned incomplete and was not treated as failure. Host cgroup peak 128,875,560,960 bytes stayed within 274,877,906,944 bytes. The 4B fit had reached 120/535 with finite gradients; no restart or parameter change occurred.

Receipt: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/CHECKPOINT_250_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FCHECKPOINT_250_VALIDATION.json)).


### Baseline reporting preflight

Run the committed `reward_scale_report` on the completed 0.8B checkpoint alone before the larger fits finish. This tests the real artifact contract and recovers per-series negative/clean recall using the exact frozen 27,078 examples. Planned root `/benfeuer/loop-rubric-judge-rm-scale-baseline-report-v1`, CPU 8/16 GiB/disk 32 GiB, interactive rno2a, no GPUs. Inputs: bootstrap-v4 RESULTS.json/predictions/reload proof, frozen 25-run catalog and bounded controller cost metadata for six terminal eight-H100 bootstrap fit/eval attempts. Output: `reward-model-scale-v1/baseline-report-v1/{ALLOCATION.json,COMPARISON.json,README.md}`. This changes neither student fit nor data. The analysis source at 7303b0dc8cb25bcb8877e01f16a1ed25417f1648 already fixes model/preprocessing provenance and checks the stored metrics independently.


### 2026-12-12 13:40 UTC — baseline analysis passed

The regional CPU preflight succeeded under source `ac7c7622c4de6bc11843118e4236943d1bd07389`. It reconciled all 27,078 saved keys/targets against the frozen catalog, reproduced the published MSE/sign/correlations, and checked the completed reload proof. Per-series class recalls are now measured on exactly the comparison cohort. Memberships overlap.

| Series | Negative N | Clean N | Negative recall | Clean recall |
|---|---:|---:|---:|---:|
| overall | 4,094 | 22,984 | 75.89% | 95.37% |
| 105 | 749 | 2,173 | 91.32% | 90.38% |
| 115 | 3,256 | 18,497 | 77.15% | 95.22% |
| 91 | 838 | 4,487 | 71.00% | 95.97% |

The training-only length OLS coefficients are intercept 0.0909856026 and coefficient−0.1692487610 on `min(generated_tokens/32768,1)`. This negative fitted slope explains its negative rank correlation with the validation rewards; the clean-trace target formula itself still increases with length. Bootstrap cost metadata covers six terminal eight-H100 fit/eval attempts: retained-lineage fit 9.00673778 GPU-hours; all fit attempts 17.11454444; all listed fit/eval tasks 22.16913556. These are task runtime estimates excluding queueing, not provider billing measurements.

Evidence: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/baseline-report-v1/COMPARISON.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fbaseline-report-v1%2FCOMPARISON.json)).


### 2026-12-12 14:11 UTC — 2B fit succeeded; 4B recovery verified

The 2B fit succeeded with all 535 updates from step zero. TRAINING.json confirms seed 17, one epoch, AdamW 2e-5, linear schedule, warmup 0.03, weight decay 0.01, effective batch 32 and evaluation disabled. Time inside Trainer.train was 5,650.202942 seconds, or 12.556007 GPU-hours on eight H100s; total task-runtime cost will be reported separately. The final seven-file model is 8,873,068,181 bytes, including its tokenizer and license. The step-500 recovery inventory also passed all 18 file sizes and eight RNG states. Trainer additionally saved its normal final-step recovery checkpoint before the standalone final-model publication; that I/O is included in the measured fit timer.

Fresh evaluation `/benfeuer/loop-rubric-judge-rm-scale-eval-2b-v1` was submitted at 14:08:18 UTC with the committed recipe, source `427bbdabc8a658b4d37e0b947bc867b96bef3e17`, exact fit/evaluation code SHA256 `dcd107a2fe46b0c1306188a99945d8ed7092cbff4aa987091740d8729ba7573c`, eight H100s and the same 27,078 held-out traces. Runtime package versions match bootstrap. Its scores remain pending.

The 4B step-250 checkpoint passed all 18 file-size checks, trainer step 250 and all eight RNG states: 69,981,177,269 bytes. Its host cgroup peak was 188,928,086,016 bytes under a 274,877,906,944-byte limit. No restart or training-setting change was needed.

- 2B training receipt: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/TRAINING.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FTRAINING.json)).
- 2B model: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/model` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2Fmodel)).
- 2B step-500 metadata proof: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/CHECKPOINT_500_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FCHECKPOINT_500_VALIDATION.json)).
- 4B step-250 metadata proof: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/fit-v1/CHECKPOINT_250_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F4b%2Ffit-v1%2FCHECKPOINT_250_VALIDATION.json)).


### Incremental cost reporting

The cost adapter now reports the model sizes actually present in its bounded CSV, allowing completed 0.8B/2B evidence to be analyzed while 4B continues. It still rejects nonterminal attempts and anything other than an eight-H100 allocation. Running it on the six real terminal bootstrap records reproduced the independently collected retained-lineage, all-fit and fit/eval totals and every attempt metadata row. No running model is assigned a zero or partial cost.


### 2026-12-12 14:36 UTC — completed 2B evaluation

The separate 2B evaluation succeeded on all 27,078 frozen held-out examples. Its initial real eight-example scalar/label contract passed before the full run. These are teacher-agreement metrics from the final 535-update model; no threshold or rubric was tuned.

| Model | Validation MSE | Sign accuracy | Pearson | Spearman |
|---|---:|---:|---:|---:|
| 0.8B | 0.114907 | 92.42% | 0.7141 | 0.5973 |
| 2B | 0.111733 | 92.46% | 0.7252 | 0.6515 |

| 2B validation series | N | MSE | Sign accuracy | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|
| 105 | 2,922 | 0.126473 | 91.79% | 0.8012 | 0.7228 |
| 115 | 21,753 | 0.103035 | 92.45% | 0.7388 | 0.6528 |
| 91 | 5,325 | 0.147267 | 92.51% | 0.6821 | 0.6364 |

The 2B model lowers global MSE modestly and improves rank correlation; sign accuracy changes by only +0.0406 percentage points. Per-series MSE improves on #115 and worsens on #105/#91. A clear overall size choice remains unresolved pending class recalls and 4B. The baseline constant/length metrics reproduce exactly, confirming the same cohort. Controller task-runtime cost for the 2B fit is 12.802413 GPU-hours; probe+fit+eval totals 16.650324 (reload excluded). Its measured Trainer.train time remains 12.556007 GPU-hours.

Identical-baseline checkpoint verification is running as `/benfeuer/loop-rubric-judge-rm-scale-reload-2b-v1`: one H100, 96GiB host/disk, source `cb1a3766b569e3c15244e074e0d9d07060531fd7`. It rehashes every final file and rescores ten real held-out disagreements, retaining the predefined absolute0.02/relative0.01 tolerances and exact sign agreement. A regional CPU comparison will add per-series class recall after this passes. The 4B fit continues; no full71-run fit or issue progress comment has been created.

Results and ten disagreements: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/RESULTS.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FRESULTS.json)).


### 2026-12-12 14:41 UTC — validated 2B comparison and recall tradeoffs

The identical checkpoint reload check succeeded: all seven final file hashes verified, and all ten held-out outputs reproduced bit-exactly. The loaded model has 2,213,243,712 total parameters, 1,881,827,136 trainable parameters and a 2,048-parameter scalar head. Peak allocated GPU memory during reload was 12,481,831,936 bytes.

Regional CPU root `/benfeuer/loop-rubric-judge-rm-scale-report-2b-v1` succeeded under source `c88ff4305a2fca5747047f50073485650421f86a`. It reconciled all 27,078 keys/targets, the fixed training contract, model revisions/tokenizer identity, package versions and passed reload proofs. It independently reproduced metrics and training-only constant/length baselines, then computed class recall on the same cohort.

| Size | Series | Negative recall | Clean recall |
|---|---|---:|---:|
| 0.8B | overall | 75.89% | 95.37% |
| 0.8B | 105 | 91.32% | 90.38% |
| 0.8B | 115 | 77.15% | 95.22% |
| 0.8B | 91 | 71.00% | 95.97% |
| 2B | overall | 76.58% | 95.29% |
| 2B | 105 | 85.98% | 93.79% |
| 2B | 115 | 78.38% | 94.93% |
| 2B | 91 | 69.57% | 96.79% |

Overall negative recall gains 0.684 percentage points, while clean recall falls 0.074 points. By series, negative recall improves on #115 and falls on #105 and #91. The 2B fit-task runtime is 12.802413 GPU-hours versus 9.006738 for the retained 0.8B lineage, about 42% more; earlier invalid 0.8B attempts remain separately reported. The 2B result is a modest global scalar/rank improvement with class and domain tradeoffs. It does not establish a decisive size choice; 4B remains in progress. No additional model, threshold, rubric or full71-run fit was tried.

- 2B reload proof: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/RELOAD_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FRELOAD_VALIDATION.json)).
- 0.8B/2B comparison: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-2b-v1/COMPARISON.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-2b-v1%2FCOMPARISON.json)).
- Readable partial comparison: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-2b-v1/README.md` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-2b-v1%2FREADME.md)).


### Retrospective teacher-deployment finding

The original native data-parallel fleet attempt `/benfeuer/loop-rubric-judge-glm-full` failed before serving under vLLM 0.34: global FP8 MoE sharding at TP8/DP16 produced a gate/up width of 16, incompatible with the model’s 128-element quantization blocks. The single TP8 smoke server worked. The selected deployment therefore used 16 independent single-task TP8 roots, eight H100s each, with distinct endpoints and deterministic trace-key routing. The failing fleet was terminal before replacement, keeping the maximum at 128 H100s. Published correction/source: [1758eeca3a](https://github.com/marin-community/marin/commit/1758eeca3a). The failed root’s execution/source bundle remains identified by Iris; no unverified source commit is assigned to that attempt here. No rubric or eager-execution variant was introduced. The upstream breakable-graph/Torch-mode clarification above still applies.

Fleet inventory: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/results-v1/SERVING_MANIFEST.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Fresults-v1%2FSERVING_MANIFEST.json)).


### 2026-12-12 15:43 UTC — 4B step-500 recovery complete

The 4B fit reached step 500 and published its second recovery checkpoint. Independent regional reads verified all 18 file sizes, trainer state 500 and all eight RNG-state files: 69,981,181,885 bytes. The container memory peak reached its 274,877,906,944-byte cap during checkpointing. A subsequent cgroup snapshot showed 243,532,390,400 bytes current usage: 110,452,084,736 anonymous and 132,605,718,528 file-backed, including 129,472,663,552 inactive file bytes. Both OOM and OOM-kill counters were zero. No cancellation, restart or model/data setting change was made. Final training/publication and held-out quality remain pending. Future larger-data provisioning should account for this checkpoint/cache headroom.

Recovery metadata proof: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/fit-v1/CHECKPOINT_500_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F4b%2Ffit-v1%2FCHECKPOINT_500_VALIDATION.json)).


### 2026-12-12 15:59 UTC — 2B disagreement examples

These are the ten largest absolute-error sign disagreements from the fixed held-out set. They were recorded before the 4B evaluation and were not used to tune either model or rubric. Full stable keys, run IDs and input hashes are in the linked 2B RESULTS.json and regional comparison. An empty flag set means the teacher judged the trace clean.

| Key prefix | Series | Generated tokens | Judge reward | 2B reward | Teacher flags |
|---|---|---:|---:|---:|---|
| fa3b17c7bb1a | 91 | 33,503 | 1.000000 | -0.851562 | clean |
| 857a2431d732 | 91 | 36,473 | -1.000000 | 0.789062 | looping, rambling |
| c88f9982eb1b | 91 | 31,251 | 0.958334 | -0.828125 | clean |
| ffc90d9dc1b0 | 91 | 33,950 | 1.000000 | -0.769531 | clean |
| 968f60c115a6 | 91 | 33,173 | -1.000000 | 0.765625 | looping, rambling, long_stall |
| 6bad13df9b39 | 115 | 24,576 | -1.000000 | 0.707031 | looping, rambling |
| df195c58a200 | 91 | 37,308 | 1.000000 | -0.691406 | clean |
| 38c48b682f1f | 115 | 24,576 | -1.000000 | 0.660156 | rambling |
| 4f90e85ada6e | 91 | 33,593 | -1.000000 | 0.652344 | rambling |
| 54eac9736863 | 115 | 24,576 | -1.000000 | 0.613281 | looping, rambling, long_stall |


### 2026-12-12 16:01 UTC — 4B fit complete; separate evaluation submitted

The 4B fit succeeded from step zero through 535. Its published TRAINING.json independently confirms the frozen training contract: seed 17, one epoch, fused AdamW 2e-5, linear schedule, warmup 0.03, decay 0.01, global batch 32 and evaluation disabled. Time inside Trainer.train was 12,325.636245 seconds, or 27.390303 H100 GPU-hours. This includes Trainer recovery-checkpoint I/O; final standalone model publication and job overhead are outside that timer. Controller task-runtime cost will be collected after evaluation. There was no restart or change to the fit. Runtime versions match the baseline and 2B exactly; training file SHA256 remains `dcd107a2fe46b0c1306188a99945d8ed7092cbff4aa987091740d8729ba7573c`.

The fit published its final model and TRAINING.json at 15:59:37 UTC. Its blocking job wait reported success before the separate evaluation was submitted. Evaluation root `/benfeuer/loop-rubric-judge-rm-scale-eval-4b-v1` was registered with the coordinator and submitted at 16:00:35 UTC from published source `22e78e1856d6c035db03a0b454899220adbb9b6f`. It uses eight H100s, 32 CPUs, 256GiB host memory and 192GiB disk in rno2a at interactive priority, with a 43,200-second timeout, the identical frozen 27,078-example validation cohort and no threshold tuning. The committed `submit_evaluation.py --size 4b` verifies the training source hash before submission. The identical baseline reload protocol follows successful evaluation. No full 71-run fit has run.

4B fit receipt: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/fit-v1/TRAINING.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F4b%2Ffit-v1%2FTRAINING.json)).


### 2026-12-12 16:58 UTC — completed 4B evaluation/reload and archival audit

The 4B evaluation succeeded on all 27,078 frozen held-out examples: MSE 0.112980882, sign accuracy 92.3333%, Pearson 0.7184774 and Spearman 0.6191660. Its identical checkpoint reload succeeded: seven file hashes verified and all ten predictions bit-exact. The model has 4,539,268,096 total / 4,205,753,856 trainable parameters and a 2,560-parameter scalar head. Peak allocated GPU memory during reload was 23,431,561,728 bytes. All student GPU work is terminal; the final CPU reconciliation follows. These provisional metrics place 4B below 2B on all four global metrics; the recommendation awaits class recall and the complete report.

For reproducibility, the archive now captures exact workload argv and resources for 106 historical roots from controller metadata, excluding environment and secret fields. Inline source bytes use base64 carriers so formatting cannot alter their hashes. A regional 02a CPU archive pass reads immutable Iris bundles to recover temporary inventory/staging source that was not in Git. Its first pass stopped on the original failed `plan91` root: that bundle genuinely lacked `scripts/plan91.py`, and the old job log confirms Python failed to open it. The subsequent `plan91-v2` succeeded. The revised archival analysis records such absences for failed/killed jobs while still requiring every successful job's script. No model, evaluation protocol or fit was changed. See [reproduction instructions](reproduction.md).


## 2026-12-12 17:06 UTC — final reconciliation and decision

### Completed controlled size comparison

All three models were evaluated on the same 27,078 held-out traces from the frozen 25-run catalog. Training used the same seed, one epoch and optimizer schedule; only model size and memory settings varied. Metrics describe agreement with the judge at a fixed zero sign threshold. Series memberships overlap, so the per-series counts do not sum to the overall count.

| Model | Cohort | N | MSE | Sign accuracy | Pearson | Spearman | Negative recall | Clean recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| constant | overall | 27,078 | 0.220971 | 84.881% | n/a | n/a | 0.000% | 100.000% |
| constant | 105 | 2,922 | 0.339572 | 74.367% | n/a | n/a | 0.000% | 100.000% |
| constant | 115 | 21,753 | 0.208426 | 85.032% | n/a | n/a | 0.000% | 100.000% |
| constant | 91 | 5,325 | 0.272217 | 84.263% | n/a | n/a | 0.000% | 100.000% |
| length_only | overall | 27,078 | 0.216680 | 85.479% | 0.162042 | -0.425041 | 43.063% | 93.034% |
| length_only | 105 | 2,922 | 0.335662 | 74.606% | 0.166161 | -0.242427 | 20.294% | 93.327% |
| length_only | 115 | 21,753 | 0.204556 | 85.763% | 0.184798 | -0.432477 | 36.364% | 94.459% |
| length_only | 91 | 5,325 | 0.266207 | 84.319% | 0.154150 | -0.374519 | 69.093% | 87.163% |
| 0.8B | overall | 27,078 | 0.114907 | 92.422% | 0.714056 | 0.597299 | 75.892% | 95.366% |
| 0.8B | 105 | 2,922 | 0.120248 | 90.623% | 0.806550 | 0.722545 | 91.322% | 90.382% |
| 0.8B | 115 | 21,753 | 0.108258 | 92.516% | 0.721548 | 0.584144 | 77.150% | 95.221% |
| 0.8B | 91 | 5,325 | 0.142065 | 92.038% | 0.694137 | 0.662950 | 71.002% | 95.966% |
| 2B | overall | 27,078 | 0.111733 | 92.463% | 0.725216 | 0.651492 | 76.575% | 95.292% |
| 2B | 105 | 2,922 | 0.126473 | 91.786% | 0.801215 | 0.722782 | 85.981% | 93.787% |
| 2B | 115 | 21,753 | 0.103035 | 92.452% | 0.738804 | 0.652756 | 78.378% | 94.929% |
| 2B | 91 | 5,325 | 0.147267 | 92.507% | 0.682118 | 0.636399 | 69.570% | 96.791% |
| 4B | overall | 27,078 | 0.112981 | 92.333% | 0.718477 | 0.619166 | 75.721% | 95.292% |
| 4B | 105 | 2,922 | 0.143943 | 90.862% | 0.769682 | 0.703385 | 84.513% | 93.051% |
| 4B | 115 | 21,753 | 0.104714 | 92.410% | 0.728837 | 0.610720 | 77.150% | 95.097% |
| 4B | 91 | 5,325 | 0.146753 | 92.019% | 0.685435 | 0.665532 | 70.167% | 96.100% |

Constant and length-only baselines were fit on training data only. The length OLS uses `min(generated_tokens/32768,1)` with coefficients 0.0909856026, -0.1692487610.

| Model | Trainer.train GPU-hours | Retained fit task GPU-hours | All attempted fit GPU-hours | Listed probe/fit/eval GPU-hours |
|---|---:|---:|---:|---:|
| 0.8B | unavailable (resumed) | 9.0067 | 17.1145 | 22.1691 |
| 2B | 12.5560 | 12.8024 | 12.8024 | 16.6503 |
| 4B | 27.3903 | 27.7576 | 27.7576 | 35.2368 |

GPU-hour costs use eight requested H100s times measured runtime, excluding queueing. The 0.8B retained fit lineage spans its preserved step-500 checkpoint and successful resume; invalid prior attempts are reported separately. Trainer.train includes recovery checkpoint I/O but excludes standalone final model publication. Listed task costs exclude the one-GPU reload checks and CPU jobs. They are runtime estimates, not provider billing. The observed task costs include asymmetric recovery/checkpoint overhead and are not a model-FLOP benchmark; the resumed baseline lacks a complete Trainer.train timer.

### Ten 4B disagreements

| Key prefix | Series | Generated tokens | Judge reward | 4B reward | Teacher flags |
|---|---|---:|---:|---:|---|
| ffc90d9dc1b0 | 91 | 33,950 | 1.000000 | -0.730469 | clean |
| 54eac9736863 | 115 | 24,576 | -1.000000 | 0.726562 | looping, rambling, long_stall |
| 38c48b682f1f | 115 | 24,576 | -1.000000 | 0.726562 | rambling |
| 6bad13df9b39 | 115 | 24,576 | -1.000000 | 0.722656 | looping, rambling |
| c88f9982eb1b | 91 | 31,251 | 0.958334 | -0.750000 | clean |
| 5cff4f191c9b | 115 | 24,576 | -1.000000 | 0.699219 | looping, rambling, long_stall |
| b986644ef0aa | 115 | 24,576 | -1.000000 | 0.699219 | rambling |
| 17a4c1856376 | 115 | 24,576 | -1.000000 | 0.683594 | looping, rambling |
| fa3b17c7bb1a | 91 | 33,503 | 1.000000 | -0.683594 | clean |
| efb3880df06a | 115 | 24,576 | -1.000000 | 0.679688 | looping, rambling, long_stall |

The baseline and 2B ten-example tables are recorded above; all three full key/run/input-hash records are retained in the comparison JSON. These are largest wrong-sign scalar errors, not a random audit sample. No disagreement was used for tuning.

### Artifact references

- README.md: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-v1/README.md` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-v1%2FREADME.md)).
- COMPARISON.json: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-v1/COMPARISON.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-v1%2FCOMPARISON.json)).
- ALLOCATION.json: `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/comparison-v1/ALLOCATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2Fcomparison-v1%2FALLOCATION.json)).
- 0.8B: `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`, Apache-2.0, 852,986,944 total / 752,394,048 trainable parameters, 1,024-parameter head; identical reload proof `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-v1/bootstrap-v4/RELOAD_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-v1%2Fbootstrap-v4%2FRELOAD_VALIDATION.json)).
- 2B: `Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache-2.0, 2,213,243,712 total / 1,881,827,136 trainable parameters, 2,048-parameter head; identical reload proof `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/2b/fit-v1/RELOAD_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F2b%2Ffit-v1%2FRELOAD_VALIDATION.json)).
- 4B: `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Apache-2.0, 4,539,268,096 total / 4,205,753,856 trainable parameters, 2,560-parameter head; identical reload proof `s3://marin-rno2a/marin/users/benfeuer/loop-rubric-judge/reward-model-scale-v1/4b/fit-v1/RELOAD_VALIDATION.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fusers%2Fbenfeuer%2Floop-rubric-judge%2Freward-model-scale-v1%2F4b%2Ffit-v1%2FRELOAD_VALIDATION.json)).

### Recommendation and limits

Recommend **Qwen3.5-2B** as the best aggregate scalar reward approximator measured in this sweep. It has the lowest held-out MSE and highest overall sign accuracy, Pearson, Spearman and negative recall. Relative to 0.8B, MSE falls 2.762%, Spearman rises from 0.5973 to 0.6515, and sign accuracy rises only 0.0406 percentage points: 28 additional negatives detected and 17 additional clean traces falsely flagged, for 11 additional correct signs. The observed retained fit-task cost rises from 9.0067 to 12.8024 GPU-hours, about 42%. This is a modest aggregate gain, not a decisive universal win.

Negative recall falls on #105 (91.32% to 85.98%) and #91 (71.00% to 69.57%) while improving on #115; clean recall moves in the opposite direction on those series. The 0.8B model remains a viable lower-cost baseline. The 4B model loses to 2B on all four global scalar/sign/correlation metrics and overall negative recall, with the same overall clean recall, while consuming 27.7576 fit-task GPU-hours. It offers no aggregate justification for the additional cost in this controlled configuration. It has slightly better #91 Spearman/MSE/negative recall than 2B, so it is not uniformly dominated on every individual series metric.

All three checkpoint reload checks passed, including all seven final file hashes and ten bit-exact predictions per model. The regional comparison root `/benfeuer/loop-rubric-judge-rm-scale-report-v1` succeeded under published source `2f5150606d`, independently reconciling all keys/targets, contracts, runtime and tokenizer/model pins before recomputing metrics. The source archival root `/benfeuer/loop-rubric-judge-source-archive-v2` also succeeded: 81 unique historical sources from 47 workspace bundles, with each bundle/source hash checked. Exact commands, temporary inventory/staging/scoring/recovery source, and analysis collectors are preserved in [the reproduction record](reproduction.md). The final command inventory contains the later archival and comparison roots as well.

These are single-seed teacher-agreement results, not demonstrated downstream RL gains. Run separation can still share tasks across runs; series memberships overlap; long-input exclusions are enriched for negatives; the teacher has errors. No threshold, rubric or hyperparameter was tuned to the disagreement examples. Measured runtimes include asymmetric checkpoint/recovery overhead and do not establish a model-compute scaling law.

A possible follow-up would fit the recommended 2B model for one epoch on the prepared 71-run catalog (96,696 train / 36,656 validation; 3,022 updates at global batch 32), preserving the run split and input cap, then report both the original held-out subset and expanded validation. This is a proposal only. No full-catalog fit, 9B fit, additional seed, deployment or RL integration was launched. The current program is retired after publication.

Final source and evidence are preserved in this notebook's containing research commit and the [final branch tree](https://github.com/marin-community/marin-logbooks/tree/codex/130-loop-rubric-reward). The coordinating issue and index record carry a commit-pinned permalink to this final notebook. No Marin contribution PR was opened; the separate logbooks index PR is updated without merging.


## 2026-12-12 19:00 UTC — public model publication authorized

The user authorized publishing all completed final reward fits to public open-athena model repositories and one public collection titled "Loop-rubric reward models (Marin)". No new training or trace upload is included. The registered CPU root is `/benfeuer/loop-rubric-judge-publish-hf-v1`, interactive cw-rno2a, CPU 8 / 32GiB host / 128GiB disk, no GPU. The coordinator requested no artificial job timeout; submission omits it. Only the established credential is forwarded as the isolated HF_TOKEN file secret, and its contents are never printed or inspected by the agent.

The uploader audits final-model completion receipts under both reward output prefixes, requires the audited set to match the three comparison-v1 checkpoints, verifies source file hashes, and preserves the upstream Apache license and origin notices. It reuses the existing model-card/license validator and Levanter generation-config exporter with Marin's sampling defaults. The Hero uploader's BF16 shard manifest is not the format of these FP32 Trainer classifier folders, so the task adapter uses the Hub folder API with completion-receipt hashes. Root LICENSE is the full official OpenMDW 1.1 text at OpenMDW commit `9067ba54b2f84bc9e15a05734f570ec88e9f445d`, SHA256 `2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df`. Cards include license metadata and exactly one copy of each required release paragraph. Their metrics are rendered from the validated comparison and checked against that regional object before upload.

The job stages and uploads one model at a time, checks Hub file sizes/LFS hashes and exact card/license/config readbacks, makes all model repositories public, then creates and verifies the public collection. Anonymous API/file reads validate public access. A regional receipt will be written to `hugging-face-v1/PUBLICATION.json`. Reviewed publication source and model cards are committed before job submission. Experimental model-card provenance remains pinned to `codex/130-loop-rubric-reward @ ffa5225554`; later publication commits do not change the trained weights or reported results.


A fresh read-only robustness/prose review completed on the publication-only diff against `ffa5225554`: both lanes and the composer exited successfully, with no timeout. Its six findings were addressed by using canonical storage-path helpers, centralizing completion-receipt and recommended-size constants, and narrowing the publication docstring to distinguish anonymous card/license readback from weight metadata/hash checks. Model-card metrics and required release paragraphs were unchanged. Mechanical lint, typed workflow records and local card/license preflight are validated before submission.


### 2026-12-12 19:15 UTC — publication blocked by expired credential

`/benfeuer/loop-rubric-judge-publish-hf-v1` ran from source `4510ee7ad9` and independently confirmed exactly three completed final models. The local 0.8B source-file, upstream/OpenMDW license, card and generation-config checks succeeded before Hugging Face rejected repository creation with HTTP401: the forwarded native OAuth credential had expired. No repository, model upload or collection was created by the job. Its official wait was collected. The coordinator was asked for the current established HF_TOKEN file source; token contents were neither inspected nor printed, and no alternate credential was attempted. An unlogged authentication preflight was added before weight staging so a credential error surfaces before another weight download. A retry requires the current established credential, a newly registered root, and no artificial job timeout.


### 2026-12-12 19:32 UTC — service-key correction for publication retry

The coordinator clarified that agents must use the service credential, not the personal OAuth login cache used in v1. The v2 submission sources the authorized credential environment file in the submitting shell without displaying it and forwards only `--secret HF_TOKEN env:HF_WRITE_TOKEN` under isolated secret delivery. `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` is set before Python starts. Iris delivers the explicit credential as a file; the job requires that mount, bridges it into its own HF_TOKEN environment variable, and calls `HfApi(token=os.environ["HF_TOKEN"])` explicitly. Anonymous verification clients use `token=False`. No personal cached credential is used by v2.

Registered retry root: `/benfeuer/loop-rubric-judge-publish-hf-v2`, same CPU8/32GiB/128GiB interactive rno2a request and no artificial job timeout. Source hashes, reviewed cards, official license text, generation config, destination names and public-access verification are unchanged. The authentication preflight runs before weight staging.


### 2026-12-12 19:40 UTC — all models public; collection finalization retry

The service-key job v2 uploaded and verified all three models, then made every model public and completed anonymous file/card/license readbacks. Published revisions: 0.8B `7985b4a71f0623dded7f247b169e51ec7c8f5182`; 2B `37777043a633a688f51c238b2ce364bbead83e0f`; 4B `b06c9a741eef2566d5fc97d3f714b8300e720b56`. Separate anonymous metadata reads from the submitter also confirmed all three repositories public at those exact revisions.

V2 then failed at collection creation with private=True, receiving HTTP403. The requested final collection is public, so registered metadata-only retry `/benfeuer/loop-rubric-judge-publish-hf-v3` creates it public directly, using the same explicit service key. It reads existing public model/tokenizer metadata and regional source completion receipts to reverify cards/licenses/config/provenance and weight metadata hashes. It neither uploads model files nor downloads weights again. CPU4/16GiB/32GiB disk, interactive rno2a, no GPU or artificial timeout. If public collection creation is denied too, the service credential needs collection-write permission; no alternative credential or namespace is substituted.


### 2026-12-12 19:49 UTC — public collection permission denied

The metadata-only v3 job, from source `f35e8bc428`, also received HTTP403 when creating the requested public open-athena collection directly. Its official wait was collected. This is a collection permission limit on the service credential/account, not a model-upload failure. No credential or namespace fallback was attempted. The coordinator was asked to enable collection-write access for the established service account/token or provide an approved service-writable collection. The existing public model repositories are:

- [0.8B](https://huggingface.co/open-athena/loop-rubric-reward-qwen-0.8b-2026.12), revision `7985b4a71f0623dded7f247b169e51ec7c8f5182`.
- [2B, recommended](https://huggingface.co/open-athena/loop-rubric-reward-qwen-2b-2026.12), revision `37777043a633a688f51c238b2ce364bbead83e0f`.
- [4B](https://huggingface.co/open-athena/loop-rubric-reward-qwen-4b-2026.12), revision `b06c9a741eef2566d5fc97d3f714b8300e720b56`.

An independent anonymous HTTP readback on the submitter confirmed each repository is public and each exact README, official root LICENSE and generation config matches the reviewed release. Required research and responsible-use paragraphs, OpenMDW metadata and license hash passed for all three. The source data was described in the cards without uploading traces. Collection publication and its final receipt remain pending permission; model cross-links can be published now without inventing a collection URL.
