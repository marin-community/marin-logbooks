---
title: "Measuring transfer to unfamiliar applications and workflows"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/206"
related_issues: []
research_branch: "codex/206-festival"
marin_base_revision: "a9b155a824d9ca51c035233256e2f77fb5c3c422"
archive_template_revision: "23ecd7f3cd45df92a30a56446cfbdc0d654d3467"
status: completed
---

# Measuring transfer to unfamiliar applications and workflows

## Question and decision criteria

Can a short Snowball RL run improve tool use on unfamiliar applications and workflow rules? Compare exact completion on identical cases before and after training. Report paired gains and regressions separately for each condition. The three unrelated applications are a small diagnostic.

## Baseline design

Use the Datakit SFT Snowball checkpoint pinned in [snowball_rl.py](../../experiments/post_training/snowball_rl.py), greedy decoding, 4,096 new tokens per turn, a 24,576-token context and at most 16 turns. Use eight batch H100s for one measurement. The proposed training pilot uses one ten-update train-medium-tools run at batch priority with a final export.

## Entries

### 2026-12-29 14:00 UTC — Freeze the task population

Counting by wording would allow cosmetic variations to dominate. Group equivalent calculations and deduplicate unordered sets of writes across splits. The 6,572 festival cases still share a common setting and a frequent pattern of updating a group and ordering two services. Add 12 separate circulation, project dependency and playlist cases to probe this limitation.

The [CPU validator](../../experiments/post_training/festival/validate.py) ran 46,064 control episodes. All 6,584 references passed. No negative control passed. Public-message replay also passed on all cases. These scripted references know the application rules. They cannot estimate learned policy performance.

The [reproduction instructions](../../experiments/post_training/README.md) require the private DeepSeek wording artifact. Its SHA-256 is `11546e2a4a67ef439de2019efa2d0eb31cc06390261da39ab3c453ee3e932386`. The release archive SHA-256 is `d14739ce5ec3d21a134dec49be5c64d629a93d144edabf2c17ea3b28b7abcec2`. Keep private state and labels on the grader side.

Train on 2,651 cases. Freeze a panel with seed 17 and 40 cases each for application transfer, paired and capacity-dependent workflows, and the two corresponding intersections. Include all 12 unrelated cases. A concurrent replay with isolated conversations passed all 212 references. The scorer rejected missing, duplicated and changed cases.

## Open question

Measure baseline completion before training. The matched comparison will distinguish improvements from regressions. Broad transfer remains uncertain even if all five festival cohorts improve.

### 2026-12-29 14:18 UTC — Lock the pilot

The historical development panel loader needed machine grader environments from other datasets. Instead, use the already materialized Snowball 100K full development panel and full EvalLite as exclusions. The selection retained all 2,651 examples with zero skips. The private selection is `festival@2026.12.29.10404920`, with content digest `d480c722ab287c0e68623146f6c27a341b9f4549ed7ca2c9b1c1303fdc97d37c`. Keep the input files and their storage locations outside this public archive.

The US East baseline request never started. All H100s there were occupied at higher priority. Cancelled the queued request before handoff and moved evaluation to Reno after comparing both checkpoint manifests byte for byte. The eight-H100 worker completed CUDA graph capture and began serving model requests. The worker runs the rollout engine, makes loopback model requests and shuts down its server after the panel.

The pilot keeps the ten updates and policy optimizer offload of `train-medium-tools`. Use a host-side tool configuration in place of the Daytona deployment. This avoids requesting credentials for unused machines. Keep a final export for paired evaluation and exclude evaluation cases from learning. The batch plan uses four policy nodes and one inference node with eight H100s each.

```bash
uv run python -m experiments.post_training.snowball_rl \
    --preset train-medium-workflows --tasks festival --draft none \
    --priority batch --version 2026.12.29 --plan
```

Use the private task-set definition and lock from the Marin checkout. Replace `--plan` with `--run --wait` under an authorized budget. Run `experiments.post_training.festival.measure` on each checkpoint with the same private archive and the initial score file as `--baseline` for the second run.

### 2026-12-29 14:23 UTC — Check how the model ends tool turns

The initial [measurement code](https://github.com/marin-community/marin-logbooks/blob/104fce5f7bbe906a8d756a1a29a6c42b1e2e0eae/experiments/post_training/festival/measure.py) scored 3/212. Library passed 1/4 and board passed 2/4. Playlist and all five festival groups scored zero. The 196 length stops, three turn-limit stops and 13 normal stops make this a poor basis for choosing a training recipe.

The checkpoint names token 128001 as EOS. Its chat template uses 128009 to end tool turns. The original launch used vLLM generation defaults. Match the Snowball agentic recipe's explicit stop IDs and use the tokenizer's built-in non-thinking mode for both sides of the paired comparison. These two changes together test a serving configuration. Their individual effects cannot be separated. Keep the same tasks, limits and grader. Record aggregate tool calls and generated tokens without retaining model text.

### 2026-12-29 14:34 UTC — Remove unused credential requirements

The first coordinator attempt ended during secret fetching before any training workers started. The only configured external integration was W&B. Keep console and native SkyRL records, select credentials from the configured loggers, and repeat the 40-H100 batch plan. This also avoids a tracker dependency for future local-only runs. Native launch composition and both credential tests passed. The script below uses the same locked selection as above.

```bash
uv run python -m experiments.post_training.snowball_rl \
    --preset train-medium-workflows --tasks festival --draft none \
    --priority batch --version 2026.12.29 --run --wait
```

### 2026-12-29 15:28 UTC — Test a shorter training objective

The matched baseline completed 6/212 tasks, including two of four in each of the three unrelated applications and zero in all five festival groups. It made 4,478 calls over 2,844 turns. There were 144 turn-limit stops, 11 budget stops and 57 normal stops. The two baseline runs used different decoding settings and the same initial weights.

The [full-task pilot](https://github.com/marin-community/marin-logbooks/blob/21ae25d1ef008a1b8c13040d81db03188564f1d8/experiments/post_training/snowball_rl.py) was preempted after eight updates before its first scheduled checkpoint. It used 30.35 H100-hours. Verifier coverage was complete and none of 4,096 sampled episodes earned a positive exact grade. There is no export for that attempt. The [audit script](audit_policy.py) reconstructs the final state from tool results and checks agreement with the recorded grade. In a 512-episode sample, 60 got both attendance groups right and none got both service orders right.

To test whether simpler tasks can provide a learning signal, take the original DeepSeek scope and attendance clauses for 432 training fixtures and mix in 144 complete training tasks. These nine repeated attendance exercises add no new workflows to the benchmark. The private selection is `festival-practice@2026.12.29.15508730`. All 3,168 control episodes passed their expected checks. Keep the full-state grade and all 212 evaluation cases unchanged.

Start again from the original policy. Use four updates with a checkpoint every two updates, one 40-H100 batch job and a final export. Use `--tasks festival-practice` with the previous command. This measures transfer from a different mix and does not recover the lost policy.

### 2026-12-29 18:18 UTC — Check what crosses the solver interface

The four-update coordinator submitted attempt `a30b752584af` with [the practice recipe](https://github.com/marin-community/marin-logbooks/blob/60d6349b70fb17e06e4e5d9d0738d0efc8fa80fe/experiments/post_training/snowball_rl.py). At 18:09 UTC the five Reno workers were still waiting for batch admission. The local observer lost access at 18:13 UTC. Check the existing attempt before considering a retry.

[Replay](replay.py) preserves the HTTP check from the initial validation and adds tool call ID matching. It decodes only the model-facing request using the DeepSeek clause glossary and application rules. The model endpoint receives neither the task spec nor the grading target. The client checks each grade and the complete list of tool definitions. The check covers this transport and these rollouts. It assumes the inference endpoint is isolated from the trusted worker's filesystem.

```bash
PYTHONPATH=. uv run python logbooks/206-festival/replay.py "$ARCHIVE" --workers 5
```

### 2026-12-29 18:20 UTC — Replay the frozen release

[The repeat check](https://github.com/marin-community/marin-logbooks/blob/29c2f11b187413e3d2d77b94927392d5b5c11c5b/logbooks/206-festival/replay.py) passed on all 6,584 cases and 33,130 requests with the same archive and five CPU workers. The counts below include the final turn of each episode.

| Split | Successful episodes | HTTP requests |
| --- | ---: | ---: |
| Train | 2,651 | 13,255 |
| Unseen application | 2,581 | 12,905 |
| Unseen family | 702 | 3,622 |
| Both | 638 | 3,292 |
| Separate applications | 12 | 56 |

The script knows the correspondence between the teacher clauses and the desired operations. This verifies that the allowed tools expose enough information to complete the actions. It leaves open how well a learned policy interprets the same clauses.

### 2026-12-29 20:46 UTC — Retry after preemption during worker startup

Iris access was restored. Attempt `a30b752584af` waited about 4 hours 44 minutes for admission. The scheduler preempted one worker within 24 seconds of startup and stopped the other four. The coordinator exited, with no policy export to evaluate.

Repeated the same [four-update practice run](https://github.com/marin-community/marin-logbooks/blob/60d6349b70fb17e06e4e5d9d0738d0efc8fa80fe/experiments/post_training/snowball_rl.py) once under attempt `ad74e0a81f78` with the same training selection, output location and 40 batch H100s. The workers are waiting for admission. The comparison still uses the original 212 cases and matched decoding settings.

### 2026-12-29 23:21 UTC — Separate attendance practice from full workflows

Attempt `ad74e0a81f78` completed all four updates with the [practice recipe](https://github.com/marin-community/marin-logbooks/blob/60d6349b70fb17e06e4e5d9d0738d0efc8fa80fe/experiments/post_training/snowball_rl.py). The trainer consumed 128 groups of four episodes per update. All 2,048 episodes had verifier scores. The four batches contained 56, 29, 47 and 100 exact successes. Within 129 of 512 groups the grades varied, allowing the trainer to distinguish better and worse responses to the same request.

The asynchronous workers generated extra episodes. Across all 3,072 recorded attempts, 505 of 2,276 attendance exercises passed and none of 796 full workflows passed. To reproduce this breakdown, filter the native rollout attempts table to the attempt above and the training phase. Count graded rows with reward 1 separately for task IDs starting with `attendance.` and the remaining IDs. Group by policy step at lease time for the table below. These are different samples of training tasks, so changes between rows cannot measure transfer.

| Policy step at lease | Attendance successes | Full workflow successes |
| --- | ---: | ---: |
| 1 | 132/1,140 | 0/396 |
| 2 | 100/392 | 0/120 |
| 3 | 114/360 | 0/152 |
| 4 | 159/384 | 0/128 |

The five training workers and four export workers ran in sequence. Multiplying Iris worker durations by eight H100s per worker gives an estimated 20.37 H100-hours for training and 10.55 for export. These figures exclude earlier attempts, queue time and evaluation. The two native checkpoints use about 1.61 TB of temporary storage.

The step 4 export receipt marked completion. All 39 weight shards referenced by the index were present. The tokenizer and effective chat template matched the baseline exactly. The [evaluation runner](https://github.com/marin-community/marin-logbooks/blob/60d6349b70fb17e06e4e5d9d0738d0efc8fa80fe/experiments/post_training/festival/measure.py) uses the original archive and matched baseline file. Iris requeued the eight-H100 batch job after preemption during model loading. The held-out result is pending.

### 2026-12-29 23:44 UTC — No improvement on the frozen panel

The requeued evaluation finished successfully. The Datakit Snowball baseline and the step 4 export from attempt `ad74e0a81f78` both passed the same six cases out of 212 (2.83%). All 206 other cases failed under both policies. The paired change was zero percentage points.

| Held-out condition | Baseline | Step 4 | Gains | Regressions |
| --- | ---: | ---: | ---: | ---: |
| Application | 0/40 | 0/40 | 0 | 0 |
| Paired workflow | 0/40 | 0/40 | 0 | 0 |
| Capacity-dependent workflow | 0/40 | 0/40 | 0 | 0 |
| Application and paired workflow | 0/40 | 0/40 | 0 | 0 |
| Application and capacity-dependent workflow | 0/40 | 0/40 | 0 | 0 |
| Library | 2/4 | 2/4 | 0 | 0 |
| Project board | 2/4 | 2/4 | 0 | 0 |
| Playlist | 2/4 | 2/4 | 0 | 0 |

Completion behavior changed. The number of episodes reaching 16 turns rose from 144 to 191. Of the 57 episodes that stopped normally before training, 41 reached the turn limit afterward. All 11 episodes that originally exhausted the token budget reached the turn limit instead. Five went from the turn limit to a normal stop. Tool calls fell from 4,478 to 3,231 while model turns rose from 2,844 to 3,252. These aggregate counts cannot identify the specific behavior causing the extra turns.

The successful evaluation worker ran for 365 seconds on eight batch H100s, about 0.81 H100-hours excluding the interrupted start. Use the [pinned scorer](https://github.com/marin-community/marin-logbooks/blob/60d6349b70fb17e06e4e5d9d0738d0efc8fa80fe/experiments/post_training/festival/measure.py) with the same private archive and a fresh output path on each run.

```bash
uv run python -m experiments.post_training.festival.measure \
  --archive "$ARCHIVE" --weights "$INITIAL_WEIGHTS" --output "$BASELINE"
uv run python -m experiments.post_training.festival.measure \
  --archive "$ARCHIVE" --weights "$STEP_4_WEIGHTS" --baseline "$BASELINE" --output "$CANDIDATE"
```

The independent CPU check reloaded the frozen panel, verified both weight references and decoding settings, matched each task ID and specification digest, and reproduced all eight group summaries. Only aggregate results are public.

## Decision

Keep the validated environments and the original baseline for further experiments. Do not promote this checkpoint. Shorter attendance tasks produced positive training grades, but exact completion stayed at zero across the 200 held-out Festival cases. A useful next test would isolate service ordering and require success on complete training workflows before running a larger transfer study. Preserve the held-out grading rule. This result covers a single short run and one fixed panel. The 12 unrelated tasks provide limited evidence about general tool use. No Marin contribution PR was opened.

## 2026-12-30 03:56 UTC · Office follow-up

The original attendance tasks left the identities of services implicit and gave solvers few meaningful records to distinguish. The paired scores above apply only to the earlier release. The follow-up uses original linked business records and per-attempt edits. An exact full-state grade catches unrelated edits. Search must distinguish a namesake at another organization and a second contact at the requested organization.

Generation started from the local checkout on two batch H100s before archival. The pinned GLM model composes whole messages, then reads each message in a fresh context with the full domain catalog and no intended answer. This check shares the generator's biases. It cannot establish that a person would interpret every request the same way. No new optimizer steps are planned on the attendance data.

```bash
python -m experiments.post_training.office.language --output "$PRIVATE_SHARDS"
uv run python -m experiments.post_training.office.validate --sources "$LOCAL_SHARDS" --dest "$RELEASE"
```

A small CPU check caught an overreach control that mixed up responses from two bookings. Tracking the first response separately fixed the control. The smoke check then completed across all 20 families. Full validation and language review are pending.

## 2026-12-30 03:58 UTC · Reject pilot requests

A manual sample showed that recovering operation numbers alone could accept a reversed account transfer. Some staff fields appeared literally in requests. Discard the entire pilot from the release. The next generation uses named recipients, a fresh catalog read with action names, and extra checks on recipient names, transfer direction and leaked field notation. Use the same generation command as above with a fresh private prefix. The data remains synthetic. The new check still cannot prove every nuance or generalization to live work.

## 2026-12-30 04:10 UTC · Verify named requests and tighten the release criteria

Generation from `1224474c3c1f8ff2b2d56019e830dbb60a91a69f` often omitted the surname or addressed the contact directly. Retain only requests that pass additional identity, assignment, format and detail checks. For the rest, use fresh GLM generations with up to three attempts per workflow. Store the selected whole response unchanged. In particular a duration increment cannot specify a target duration.

The fixture now pairs both names with both subjects, so counting duplicate fields cannot identify the target. A seventh rollout substitutes another legal edit in the same app. The validator checks for collisions in both the operation sets and symbolic field changes. Browser tests use the same engine. An interactive hotel move passed after four changes and failed after undoing one. The final browser digest is pending CPU validation.

```bash
python -m experiments.post_training.office.language --prior "$NAMED_SHARDS" --output "$REVISED_SHARDS"
uv run python -m experiments.post_training.office.validate --sources "$LOCAL_REVISED" --dest "$RELEASE" --workers 12
```

Use two batch H100s for generation, with the same pinned GLM model. All validation runs on CPU. The pass criterion checks complete state across every linked case.

## 2026-12-30 04:19 UTC · Review wording and order sensitivity

The reread and recipient checks from `d822b0bb5ce1ae517d9389fb9c20cddeb2372c89` improved agreement. Reviewing the output also showed frequent generic lookup headers. Exclude these even when the reader recovered the intended action names. Send only rejected workflows through up to two new GLM requests with object details and a fresh catalog read. Use the same two batch H100s after the previous pass terminates.

A separate grading check found that changing the insertion order of independent options could cause a false negative. Canonicalize option collections on both sides of the comparison. Preserve the order of chronological history. Regression tests exercise a valid reversed sequence and its incomplete counterpart. Seven controls now run through the host engine per task. Separate checks compare operation sets and symbolic record changes.

```bash
python -m experiments.post_training.office.language --prior "$REVISED_SHARDS" --output "$FINAL_SHARDS"
uv run python -m experiments.post_training.office.validate --sources "$LOCAL_FINAL" --dest "$RELEASE" --workers 12
```

The separate reader uses the same GLM model. The scripted reference has structured intent and resolves records through visible observations. Neither establishes a transfer score.

## 2026-12-30 04:24 UTC · Check individual effects

Before freezing the release, recompute the desired state on the original fixture with each planned operation omitted in turn. Reject an operation if dropping it preserves the same final state and satisfies all prerequisites. All candidate operation sets passed this structural check. This extra check uses the declared effects. Keep it separate from the seven engine rollouts, which use actual public tool calls. Use the validation command above on the latest revision.

## 2026-12-30 04:29 UTC · Assignment ambiguity

Inspecting a sample of GLM requests showed that matching action names could still miss an ambiguous recipient when one person had several new roles. Exclude indirect delegation, ambiguous buddy or mentor phrasing, and repeated assignments that name the assignee only once. This conservative filter also excludes some valid uses of pronouns. In the first 792 candidates, the stricter checks retained 498 requests. Freeze the criteria before full CPU validation using the previous command.

## 2026-12-30 04:36 UTC · Resolve remaining object ambiguity

Spot review found an event change described as a hotel move and requests for luggage space that did not identify a vehicle. Require the affected object or detail in those workflows and several related operations. Apply this release filter to the existing GLM outputs without editing any message. One batch preemption occurred during this last generation. Iris resumed the same job automatically and reused completed shards.

## 2026-12-30 04:43 UTC · Office v1 CPU results

Retain 6,175 of 9,591 candidate workflows. GLM wrote each complete request. The original pilot was discarded. No new SFT or RL training took place. Four sequential GLM jobs used two batch H100s each in Reno, with a maximum of two concurrent devices. One preemption resumed automatically. These data generation jobs are tracked against issue 206.

| Metric | Result |
| --- | ---: |
| Original application simulations | 20 |
| Business domains | 5 |
| Workflow families | 20 |
| Unique sets of requested edits | 6,175 |
| Unique symbolic field change sets | 6,175 |
| Workflows using multiple apps | 6,158 |
| Workflows with an edit prerequisite | 360 |
| Train | 2,908 |
| Withheld application | 2,673 |
| Withheld family | 356 |
| Both withheld | 238 |

The applications share a runtime. Most tasks combine independent edits. The data provides limited evidence about long chains of dependent steps. Filter the browser by **Requires prior edit** to inspect the 360 workflows with an enforced dependency. The same GLM checkpoint wrote and reread the requests, so interpretation errors remain possible.

Each of two complete CPU passes used 43,225 engine rollouts. Each pass had 6,175 successful references and 37,050 rejected controls. Removing each operation separately changed the desired state or broke a prerequisite across 21,919 structural checks. A separate SkyRL registry replay checked one workflow per family. Chromium completed and reset an example from all 20 families.

The [validation source](https://github.com/marin-community/marin-logbooks/tree/e504d4147957395c4aa24670d412f4ed355841fa/experiments/post_training/office) used the command above with 12 workers. The second run used the released teacher file as its source. Parquet and teacher files matched exactly. After sorting app counts in the summary, the two archives also matched byte for byte. Both private release files were verified after upload.

| Private artifact | SHA-256 |
| --- | --- |
| office-v1.zip | `61d26f6da993baa8ff6c4e8ead3f133b1f50263b68e6a24933c17ca987d3db51` |
| train.parquet | `2a16a098ed9a9fd3504144432180ed978bf70cb09c6472753049885b672b1ede` |

Use the [local inspection and reproduction instructions](../../experiments/post_training/README.md#office-workflows) with authorized access to these artifacts. Only aggregate data is public. The earlier 6/212 comparison belongs to Festival v3. No Snowball score or transfer improvement has been established for Office.

## Service desk API pilot

Can the same engine test decisions about partial payments and scheduling when tools expose general API operations? The [local service desk](../../experiments/post_training/README.md#studio-service-desk) links three simulated services. It uses original records and separate private transfer tasks. Office v1 is unchanged.

The [contract checker](../../experiments/post_training/office/check_contracts.py) matched 21 operations against Stripe OpenAPI, Zendesk Support OpenAPI and Google Calendar Discovery. It checks methods, paths, operation identifiers and supported request fields. It does not establish response parity or test a live provider.

DeepSeek R1 Distill Qwen 7B produced the requests and customer messages on CPU. Reviewed completions were selected whole. The twelve cases reuse one small studio, so neither the number of businesses nor transfer performance can be inferred from this check.

| CPU check | Result |
| --- | --- |
| Rollout engine references accepted | 12/12 |
| No change, partial, wrong value, extra edit and wrong ticket attempts rejected | 60/60 |
| Chromium reference edits accepted, then rejected after undo | 12/12 |

The browser replay used scripted edits. The pilot used no training or policy inference. The requests, fixtures, expected deltas and validation source remain private. Readback matched all three private artifacts.

| Private artifact | SHA-256 |
| --- | --- |
| desk-v1.parquet | `f7b4bc30a2c23218fdb82ccbaedd45364236ffde863482dacefbccfdb558e4e3` |
| desk-teacher.jsonl | `cfad3b27e14909baf2206fb017fa7c7cc6a807992be4bc98777a7e6bd8f9031c` |
| desk-validation.zip | `0da89c8fa2e2bb0ae04afa9cff551d6dd5b87b2905acb41fd7edc9446f9faaa2` |

### Service desk grading correction

Exact comparison rejected accurate optional details on a credit note. Desk v1.1 uses a private per-task context to compare equivalent annotations on newly issued notes. The service still returns the submitted fields. The task IDs, requests, tool schemas, initial records and financial targets match the original release.

The CPU replay accepted 12/12 references and rejected 60/60 controls. A focused regression accepted four valid variations and rejected three incorrect ones. Chromium also accepted the reported variation. This check covers one workflow and gives no estimate of the overall grader error rate.

The [reproduction instructions](../../experiments/post_training/README.md#studio-service-desk) use the original teacher file and two updated private artifacts. Readback matched both files.

| Private artifact | SHA-256 |
| --- | --- |
| desk-v1.1.parquet | `6fc8d8688f8f6af4598ab105dd6a63ab4341bdac0eea508cdc1835d3fdf6dd75` |
| desk-validation-v1.1.zip | `36bc646f2f425b8d21449c08dea740b2cbe0e31bc75fdbbfd9fcbd75325b9e74` |

### Release Snowball evaluation design

Use the [public v0.25 BF16 release](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/tree/2f41ab13f4180c9c96819c95b4fb222aa2d84e31) on four batch H100s. The earlier Festival Datakit SFT comparison used a different policy and corpus. Use all twelve desk v1.1 tasks in their original order. Score one greedy rollout per task, with the model's thinking template, native stop IDs, Grug reasoning parser, Hermes tools, 131,072 context tokens, 8,192 completion tokens per turn, 16 turns and 524,288 cumulative tokens including repeated prefixes.

The [runner](../../experiments/post_training/office/desk_eval.py) passed 12 references and rejected all 60 controls in a CPU check of its attempt path. Save only private calls, observations, token counts, stops and verdicts. Replay calls on CPU and inspect final records against each request. A valid alternative rejected by exact comparison warrants a correction. A tool error alone does not imply a wrong final state. Report ambiguity separately and keep the initial score frozen.

### Frozen desk outcomes

The [pinned run](https://github.com/marin-community/marin-logbooks/blob/1296f7857f2a97b30c9d57940edd2f4832a9c923/experiments/post_training/office/desk_eval.py) completed on four Reno batch H100s with no retry. The 437.38-second worker duration amounts to 0.49 H100-hours. All twelve attempts reproduced their actions, observations, stop conditions and grades under [CPU replay](../../experiments/post_training/office/desk_replay.py).

Freeze the entire population before comparison. The private report has SHA-256 `795ce74016850f6e513d4cde3ed9cd5eece489632ca1c2202065dfefe92b8146`. The ordered case IDs have SHA-256 `b9e5e2af6e397f6bf170f269234c2149cd7a4d10537f01df35f6f6200362f409`. Compare two reviews shuffled with seeds 206 and 207 using the requests and actual before/after records, without revealing automatic verdicts. Count consensus disagreements as potential grader errors and verify each against the original request before changing the checker. This is a census of one run, with no estimate of cross-model error.

### Release Snowball results and grader review

Desk v1.1 rejected one valid outcome in twelve trials. After the correction, [Snowball v0.25](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/tree/2f41ab13f4180c9c96819c95b4fb222aa2d84e31) completed **3/12 (25%)**, up from **2/12 (16.7%)** on the same recorded actions. This is a grading correction of 8.3 percentage points. The policy ran once.

| Frozen termination | Attempts | Accepted v1.1 | Accepted v1.2 |
| --- | ---: | ---: | ---: |
| Normal stop | 7 | 2 | 3 |
| Completion length | 2 | 0 | 0 |
| Turn limit | 3 | 0 | 0 |

Two separate runs of the same Codex model read all 12 requests and corresponding before/after records, in different orders, with no grader verdicts or policy identity. The runs used fresh context and instructed isolation in a shared workspace. Both classified three as complete and nine as incomplete. There were no ambiguous or disputed cases (Cohen's κ = 1). Both original passes were valid. One of ten original failures was a false negative. The complete set of recorded attempts was reviewed, so these counts are descriptive. The reviewers can share blind spots. The correction was developed on this sample and needs validation on new attempts.

**Finding 1.** The checker required a missing optional refund reason even when a supplied reason was consistent with the request. V1.2 permits a specified equivalent reason on new refunds in eligible tasks. It retains the reason in the live ledger. Explicitly required reasons, amounts, charge IDs, routing and unrelated records remain checked. All 12 references passed and all 60 negative controls failed again. Additional tests covered omitted, applicable and incorrect reasons and a one-cent error.

**Finding 2.** At the turn limit the last tool response is absent from the model's next input. Saving only the conversation missed three terminal observations. Reconstructing those from engine transitions recovered two reads and a rejected write. The full before/after case list hash was unchanged. The [runner](../../experiments/post_training/office/desk_eval.py) now saves all dispatched responses, and the [replay](../../experiments/post_training/office/desk_replay.py) checks the original evidence before showing a corrected score.

**Limitations.** Across 132 turns the model made 123 tool calls. Of 38 rejections, 23 involved amount, line or allocation constraints. Repeated attempts count separately. The model saw the API parameter schemas but lacked the browser's billing guidance on cents and allocation. This result measures performance with the current tool descriptions. A useful follow-up is a paired evaluation with documented units and cross-field requirements on new workflows. No new training or additional model sampling took place.

Reproduce with the [desk instructions](../../experiments/post_training/README.md#release-snowball-on-the-desk) and the original report. All private artifacts matched storage readback.

| Private artifact | SHA-256 |
| --- | --- |
| desk-v1.2.parquet | `4b2c8904f110e29d5dc87f058dab4e15eb339f2618eb1d77602422bb5e05368d` |
| desk-validation-v1.2.zip | `ea1fbc64316b2c148c3b72c7c82d8411b77044fc8cfd72953c729349a4655563` |
| desk-v025-review.zip | `b7bb750e5c8f2d21ccbb02f83de157d06acd51d5f354aec4eddb79fabcbcf902` |

### Desk API guidance design

2026-12-30 UTC. Pair the existing 12 desk requests under the v1.2 grader. Run the schema-only control first and then the same tasks with descriptions on one unchanged release v0.25 server. Use the prior greedy decoding and turn limits. Count both gains and losses. The small reused panel tests how documentation affects these workflows. It cannot establish transfer.

GLM-4.7-Flash generated six alternatives per operation from the local schemas, handlers and constraints on two batch H100s. No requests, grades or prior trajectories went to the teacher. Select one complete generation per operation for accuracy against the local API. Preserve the 21 selections and raw generations privately. Guided archive SHA-256 `c018a7340961b34a0a4120c4103e7835cbd13b7cea4c963fa28517d0675a0b24`. Removing the descriptions reproduced all twelve original TaskSpecs. Across both arms all 24 CPU references succeeded and all 120 negative controls failed. The solver received only public messages and tool definitions.

### Paired desk guidance results

2026-12-30 UTC. Release Snowball v0.25 completed 8 of 12 workflows with GLM descriptions and 2 of 12 with schemas alone under the reviewed rules. The original grader undercounted three guided successes. The earlier independent schema-only run remained at 3/12 under the revised grader. The two schema-only runs succeeded on disjoint sets of workflows.

| Grader | Schema only | With descriptions | Gains | Losses | Both passed | Both failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen v1.2 | 2/12 | 5/12 | 4 | 1 | 1 | 6 |
| Reviewed v1.3 | 2/12 | 8/12 | 6 | 0 | 2 | 4 |

**Run.** [Paired runner at launch](https://github.com/marin-community/marin-logbooks/tree/b68adf180b3becf3934ad710dc9ad236b8b9b83c/experiments/post_training/office) on four Reno batch H100s, one startup preemption, both arms on the same server. Greedy decoding, one attempt per request per arm, original revision and limits. Calls fell from 112 to 102 and rejections from 35 to 16. Completion tokens rose from 52,979 to 77,538. Four guided attempts hit a generation length limit. On replay, one guided failure reached the requested state before a later write undid the success. All 24 trajectories reproduced exactly on CPU. There was no training.

**Grader audit.** Two independent runs of GPT-6 Codex reviewed all 22 distinct request and record pairs in different orders (seeds 206 and 207). The reviewers had fresh contexts, instructed isolation in a shared workspace, and no scores or arm labels. They agreed on all 22 with no ambiguous labels (κ = 1). Two pairs occurred in both arms. Sorted unique ID list SHA-256 `dcf092d176f48c85be564e5a8efb43bd03e7b7e2b4b2bc205bb29c34278587e3`.

The frozen grader disagreed with consensus on 3/22 distinct pairs (3/24 attempts), all false negatives. The replacement agreed on all 22. The paired error reduction was 13.6 percentage points across unique pairs (95% bootstrap interval 0–27.3 points, 100,000 resamples, seed 206). The exact two-sided 95% upper bound for zero errors in 22 independent cases would be 15.4%. This is an in-sample audit. We designed the corrections from the reviewed cases, the two reviewers can share blind spots, and the requests repeat across runs. The case list was frozen locally before review and recorded here afterward.

The changes allow matching standalone receipts to sum to the requested refund when count is unrestricted, a permitted optional reason on a line credit, and a typographic separator variation on a targeted event. Preserve every receipt and annotation in the actual records. Regression checks cover mismatched reasons, other charges, wrong totals, missing lines, changed titles and unrelated events. Replaying v1.3 reproduced the same before and after records and all observations. All 144 CPU reference and control checks passed, plus 362 regression tests with four deselected. [Reproduce and inspect the comparison](../../experiments/post_training/README.md#compare-api-guidance).

**Interpretation.** Descriptions look useful on this small panel. The two schema-only runs differ even with greedy decoding. The fixed run order, reused requests and retrospective scoring changes limit inference. Freeze the guidance and grading contract before testing new workflows. Do not treat this as evidence of improved transfer from training.

| Private artifact | SHA-256 |
| --- | --- |
| Selected GLM descriptions | `fcf56e05bc93956806084bd99f1ad911c8d6c0f9be1dbcbbb2662decc516556c` |
| Schema-only report | `9484b966feac9e845b9fc576be62d557e492361a52cfdf938e1e2c56ae5d1190` |
| Guided report | `20ccbd074144d66274026457ff85f1eb9ee7f75cdbfb61630004a2035ff7ae08` |
| desk-v1.3.parquet | `bba1cc8d0b5648e294e63a31b28357da0dc33f93bec051a5403f37ff8139fcc9` |
| desk-guided-v1.3.parquet | `a6d98572d21fb96a098d258b566c6a4d45064577db9cc4d9f7696733dc0bdf91` |
| desk-validation-v1.3.zip | `5fadfbe3174869c1c176a2c16d3b27b19dc595034f3abe380d4e3ebae15dd30e` |
| desk-api-review.zip | `a3fe336e284e351ef45b9d8c59303145f663acce87da850e1f7454c3ef737186` |

### Short description comparison design

2026-12-30 UTC. Freeze the reviewed v1.3 grader and all twelve requests before scoring. Compare schema only, brief descriptions and full descriptions in that order in one release Snowball v0.25 serving session at the existing settings. Measure pass counts, paired gains and losses, call errors and token usage. Report the frozen score even if subsequent audit suggests a revision. This panel informed prior grader decisions and cannot establish transfer.

The brief release selects verbatim whole sentences from the earlier GLM candidate pool. It uses the pinned API specs and local schemas as the selection criteria, retaining effects, units and direct constraints while dropping lookup instructions and financial formulas. This reduces the 21 descriptions from 1,065 to 445 words. Sixteen tools use the original candidate and five use an alternative GLM candidate. A separate generator for new alternatives was queued for batch capacity and supplies no text to this run. Across 216 CPU rollouts all 36 references passed and all 180 negative controls failed.

Private brief task archive SHA-256 `7f15533797ca9a4624221dca62c41ec9e6129ed09c91af5ea172dc6f9daf83e9`. Selection SHA-256 `e68913b8f2fc044dd736c5ce37d12692caf56c1ba37e091b06ec03a01aeed413`.

### Short description comparison results

2026-12-30 UTC. With the v1.3 grader frozen before sampling, release Snowball passed **3/12 with brief descriptions, 1/12 with schemas alone and 5/12 with full descriptions**. The brief condition gained three and lost one versus schemas alone. It gained one and lost three versus full descriptions. The brief and full conditions shared two successes.

| Condition | Passes | Extra first-turn tokens | Rejected calls | Completion tokens | Generation limit | Turn limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Schema only | 1/12 | 0 | 52/130 | 55,953 | 2 | 3 |
| Brief descriptions | 3/12 | 512 | 22/95 | 52,948 | 2 | 1 |
| Full descriptions | 5/12 | 1,353 | 15/83 | 63,255 | 3 | 0 |

[Launch code](https://github.com/marin-community/marin-logbooks/tree/ddc80eeab0e6a1bd91258967f510cdc9edfe6e15/experiments/post_training/office) and [replay instructions](../../experiments/post_training/README.md#compare-brief-and-full-descriptions). One US East worker with four batch H100s ran all three conditions sequentially in one serving session. No training. All 36 attempts reproduced on CPU. Browser checks covered all three traces on all twelve requests. The regression suite passed 362 tests with four deselected.

**Audit.** [Frozen population](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8235133228) of 30 unique request and final-state pairs from the 36 attempts. Two fresh GPT-6 Codex reviewers in a shared workspace with instructed isolation used different orders (seeds 206 and 207), with scores and conditions hidden. Their leans agreed on all 30 (κ = 1). They marked the same four outcomes ambiguous. The grader disagreed on 1/26 definite outcomes (3.8%) and 3/30 including ambiguous leans (10%). Approximate 95% stratified bootstrap intervals are 0–22.1% and 0–29.2% respectively, using 100,000 draws, seed 206, stratification by frozen verdict and a conservative exact upper bound for the zero-error pass stratum. Reused requests and shared reviewer biases limit inference.

One full-description failure was a clear false negative. A separate CPU replay allowing an applicable optional reason on rental adjustments changed only that verdict, giving 6/12 on that arm. All 216 reference and negative checks still held. Wrong reasons and one-cent errors failed targeted tests. Two brief-description attempts completed the requested changes but also added relevant tags. Both reviewers leaned toward accepting those extras. That interpretation gives 5/12 on the brief arm. They leaned against losing existing tags or changing an unrelated status. Keep these sensitivity analyses separate from the original scores. The browser and published comparison keep v1.3 frozen.

**Takeaway.** Trimming cut extra input tokens by 62%. The same full condition previously passed 8/12 under v1.3 and passed 5/12 here. The two-task gap between brief and full in this run is smaller than that run-to-run difference. This small reused panel with one attempt per condition and fixed ordering cannot establish an advantage or measure transfer.

| Private artifact | SHA-256 |
| --- | --- |
| Schema report | `ae2cd19709c9a8a9e9dc43099b1d22e7dd0ccd9df7206df62e3adbc8faef7f62` |
| Brief report | `c4da16b5a9b203560fe8330b5756a39789fbeaebc077ab9c06835590bba18af7` |
| Full report | `fa6b5613c6b1443a224712ee806ed0519d1cc28c615ddae76c2f58b909167adf` |
| Replay and review archive | `d779541a6881d9c566d037123e29b0f0dcdef8cf70b3dd19136f07880892c60d` |

### Fresh service desks

2026-12-30 UTC. The new evaluation set has **60 independently resettable businesses** with one request each. All use the same 21 simulated API tools and brief descriptions. Of these, 28 combine Zendesk and Stripe, 24 combine Zendesk and Google Calendar, and eight use all three services.

Two US East batch jobs used two H100s each for GLM-4.7-Flash inference at revision `7dd20894a642a0aa287e9827cb1a1f7f91386b67`. GLM supplied the business details and request text within a fixed set of supported operations. A second generation pass clarified ambiguous instructions. We selected 60 businesses from 178 candidates and verified the final requests against the original model outputs byte for byte. Each of 30 billing or scheduling operations appears with two different ticket changes. The set covers 12 ticket patterns. The businesses share a record layout and a tool implementation, so this tests variation within familiar APIs. We have no Snowball results on these cases yet.

**Validation.** All 540 CPU rollouts met expectations. The reference, an alternate solution and a clean retry passed on every task. All 360 no-op, incomplete, incorrect and collateral edits failed. Browser checks exercised every reference and reset and rejected private state reads. The grader now accepts equivalent line orderings and quantity splits within a credit note. Replaying all 36 earlier Snowball attempts reproduced their saved results exactly. The regression suite passed 363 tests with four deselected.

[Rebuild and browse](../../experiments/post_training/README.md#explore-separate-businesses). The task archive, records, reference traces and grading inputs remain private.

| Private artifact | SHA-256 |
| --- | --- |
| Task archive | `0403a6d21e2377e89d03e594dc7862298ef79db8807326edf0b3fdfa9ed4b31e` |
| Validation archive | `91edce342d873eb28aa02f2468a8960e22bfe02565abe43a470abc7b2d603eb3` |

### Fresh desk evaluation design

2026-12-30 UTC. Use the [frozen runner, grader and configuration](https://github.com/marin-community/marin-logbooks/tree/35c4cdadeb69ff8b9c12d05c0633e31e5680a255/experiments/post_training/office/desk_eval.py) with the preceding task archive. Run `uv run python -m experiments.post_training.office.desk_eval --archive "$PRIVATE_DESK" --output "$PRIVATE_REPORT"` on one US East batch worker with four H100s. Use release Snowball v0.25 at `2f41ab13f4180c9c96819c95b4fb222aa2d84e31`, the brief descriptions, temperature zero, thinking enabled, a 131,072 token window, 8,192 output tokens per turn and up to 16 turns. The model sees only the GLM request, tool definitions and returned observations. The report keeps tool calls and observations without reasoning text. Use the [CPU replay](../../experiments/post_training/README.md#release-snowball-on-the-desk) to check every outcome.

**Review contract.** The unit is the final business state after one attempt. Score all sixty requests, including those that hit a generation or turn limit. A pass requires every requested change, correct amounts and destinations, correct booking time, attendees and ticket fields where requested, and preservation of unrelated records. Ignore action order, successful recovery from rejected calls and server-maintained timestamps. Distinguish a requested money movement from a specifically required receipt type or count. Treat alternate readings of unspecified reasons and metadata as ambiguous when they would change the verdict. Flag any clear consensus disagreement for correction and keep original scores frozen. One attempt per request measures this release on this set only.

For diagnosis run `uv run python logbooks/206-festival/desk_outcomes.py "$LOCAL_ARCHIVE" "$LOCAL_REPORT" "$REPLAY_DIR"` from the checkout. This reports a service success only when all its records match. We checked the decomposition against every reference and no-op. A separate review uses the raw initial and final records, in orders seeded with 206 and 207. We have already worked with the checker while building the tasks. This prospective review of a new set reuses that checker and covers a single release.

### Release Snowball on 60 fresh desks

2026-12-31 UTC. **Snowball v0.25 passed 6/60 (10%)** with the brief descriptions. [Frozen design](#fresh-desk-evaluation-design). The single four-H100 US East batch job was preempted during setup, resumed automatically, and completed on its second allocation. All 60 attempts received grades and reproduced exactly on CPU. The 12 earlier requests are excluded. Each business had one attempt, so these counts describe this run and do not estimate a change from the earlier panel.

| Services required | Full passes |
| --- | ---: |
| Zendesk and Google Calendar | 5/24 |
| Zendesk and Stripe | 1/28 |
| All three | 0/8 |

**What failed.** On 20 failures exactly one service was wrong, comprising 12 Zendesk, six Stripe and two Calendar mismatches. The other 34 failures had multiple mismatches. Overall, Snowball got all required ticket records right on 14/60, calendar records on 17/32 and billing records on 6/36. It left tickets untouched in 34/60. Of the 36 billing cases, it completed 1/14 standalone refund workflows and 0/22 credit note workflows end to end. It got the financial records right in three cases in each group.

The tools rejected 95 of 484 dispatched calls. Missing resources accounted for 46 rejections across 26 attempts. In 24 of those calls across 16 desks, the model supplied a Zendesk ticket number as the Stripe customer ID. Refund and balance allocations that failed to match the required post-payment amount accounted for 29 rejections across ten attempts. Fourteen attempts reached the generation limit and six exhausted the turn budget. These include 13 of 22 credit note cases. The remaining 34 failures stopped normally. Completion tokens totaled 364,366. The [analysis](desk_outcomes.py) uses only the final state for service success, so an earlier rejected call does not preclude a pass.

**Review.** No disagreement in 60 graded attempts and no change to the score. Two fresh GPT-6 Codex reviewers compared the instructions and unnormalized initial and final records for the [frozen population](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8238632968) without seeing scores or model identity. They agreed on all six passes and 54 failures with no ambiguous cases (κ = 1). Both the definite-only and all-consensus estimates are 0/60. For extrapolation, the conservative approximate 95% interval is 0–12.2% using 100,000 bootstrap resamples stratified by verdict with seed 206 and Bonferroni-adjusted exact upper bounds for the two zero-error strata. The reviewers shared a model and workspace with instructed isolation, so common errors are possible. Retain the frozen grader for this run. This is a single-release outcome review, with no rerun or independent multi-model panel.

**Interpretation.** The release often leaves parts of a request unfinished, including after a successful calendar edit. The billing results also show specific errors in identifier selection and allocation. A useful follow-up would compare guidance about identifier types and credit allocation on unseen requests while measuring both complete outcomes and per-service results. These cases have now been inspected. The run does not isolate the effect of documentation or establish generalization to new APIs.

The browser shows the recorded calls separately for the new set and the earlier comparison. Browser checks covered all 72 requests and each new trace length. Regression tests passed 363 cases with four deselected.

| Private artifact | SHA-256 |
| --- | --- |
| Report | `c7b25df1e1628f1a3e8904f41b976dd3721e5472461aba2a43e660f53020818d` |
| Review archive | `a210798005d8689466decc97372f2de24e735f5dceb5ad72e953af7cec253f1b` |

### Big Mochi paired comparison design

2026-12-31 UTC. Compare [Big Mochi RL step 200](https://github.com/marin-community/marin/issues/13731) with the frozen release Snowball v0.25 report above. Step 200 is the planned end of training. Use the complete BF16 export with 193 weight shards. Reuse the exact 60 tasks, tool descriptions, verifier, greedy decoding with thinking, limits and one attempt per desk. Match by task ID and digest and count gains and losses. Replay all outcomes before inspecting failures. This set has already been inspected after Snowball evaluation.

Run the private evaluation from a batch CPU coordinator in US East with `uv run python -m experiments.post_training.office.desk_mochi --weights "$STEP_200_POLICY" --archive "$PRIVATE_DESK" --output "$PRIVATE_REPORT"`. Its batch inference worker spans four GB200 hosts in one NVLink domain with four GPUs per host, TP1, DP16 and EP16. Keep compilation, full decode graphs and piecewise prefill enabled. Use the [same CPU replay](../../experiments/post_training/README.md#release-snowball-on-the-desk) with a new output folder. The weights and all individual outcomes stay private.

| Pinned input | SHA-256 |
| --- | --- |
| BF16 weight index | `833a7e924cb8b43880b0a3d0fd77865a7b4ce2cd88a380dcd00239039e38603a` |
| Model configuration | `1a05f3dbaddd2c1aa28064dc0d4140d53d80cf5c25a7c8418b0e013c91b1a43e` |
| Chat template | `6f55d2ce5974bbcc5d1636c564cddddc945465edecc56e3a391486268af4d930` |

### Big Mochi and Snowball on the same 60 desks

2026-12-31 UTC. **Big Mochi RL step 200 passed 21/60 (35%) and Snowball v0.25 passed 6/60 (10%).** The gain was 25 percentage points, with 20 Mochi-only successes and five Snowball-only successes. They shared one success and 34 failures. The [frozen setup](https://github.com/marin-community/marin-logbooks/blob/cf688788af69834ee0925dcc132cbed9dc41e829/logbooks/206-festival/notebook.md#big-mochi-paired-comparison-design) used one attempt per model per desk. The 16 batch GB200s ran a single inference service. All 120 attempts reproduced on CPU, with equal task digests, input lengths on the first turn, tool definitions and evaluation settings.

| Required services | Snowball | Big Mochi | Mochi only | Snowball only |
| --- | ---: | ---: | ---: | ---: |
| Zendesk and Stripe | 1/28 | 12/28 | 12 | 1 |
| Zendesk and Google Calendar | 5/24 | 6/24 | 5 | 4 |
| All three | 0/8 | 3/8 | 3 | 0 |

**Billing accounts for 14 of the 15 net gains.** Mochi completed 7/22 credit note and 8/14 standalone refund workflows, up from 0/22 and 1/14. The service breakdown shows that scheduling remains difficult. Across tasks requiring each service, correct calendar records fell from 17/32 to 14/32. Correct billing records rose from 6/36 to 18/36, and correct ticket records rose from 14/60 to 30/60.

Mochi had fewer rejected calls (39/361 versus 95/484) and used a ticket number as a customer ID less often (seven desks versus 16). It dispatched no calls on 11 desks compared with three for Snowball. Eight of those 11 stopped normally and three reached the generation limit. The saved reports omit free text, so these stops cannot distinguish a text-only answer from an unparsed call. In total, Mochi hit the generation limit 12 times and the turn limit zero times, compared with 14 and six. It used 341,038 completion tokens versus 364,366.

**Review.** Two fresh GPT-6 Codex reviewers examined all [60 frozen Mochi outcomes](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8240133849) in orders seeded with 206 and 207 without seeing model identity or scores. Their preferred readings agreed on every case (κ = 1) and matched every automatic verdict. They flagged the same five as ambiguous. Omitting those desks from both arms gives 20/55 for Mochi and 5/55 for Snowball. Estimated disagreement was 0/60 including leans and 0/55 on definite cases. Approximate 95% intervals were 0–13.5% and 0–14.5% using the preceding stratified method. Shared model and workspace with instructed isolation limit independence. Retain the original grades for this comparison.

- **D-time.** Three outcomes depend on whether a free hour means any contiguous 60 minutes or a slot aligned to the clock hour. Keep the contiguous interpretation unless alignment is requested.
- **D-price.** Two outcomes depend on list price versus amounts actually invoiced for an item. Keep the invoice amounts after discounts and tax. Specify these conventions explicitly for future panels.

**Uncertainty.** Resampling the 30 operations with replacement while keeping both requests and both models together gave a 95% percentile range of +10 to +40 percentage points for the paired change (100,000 draws, seed 206). The range measures sensitivity to the sampled operations. It does not cover decoding variability, choice of tasks or generalization to unfamiliar APIs. We only compared the two checkpoints and cannot attribute the gain specifically to RL.

[Reproduce the paired replay and browse both attempts](../../experiments/post_training/README.md#compare-big-mochi-with-snowball). Browser checks covered all 60 paired panels, their call counts and the 12 original cases. All 363 selected regression tests passed, with four deselected.

| Private artifact | SHA-256 |
| --- | --- |
| Big Mochi report | `4c2d1d57006ff7d41da9e17decce543f45a1a009862def7d8cb5d9c7e8e4498e` |
| Paired replay and review archive | `4ecdf32a1a85791ef9a878559474e7a88fd8e692ec28c57b6753c446c32c2a3a` |

### Blind solving and reward checks

2026-12-31 UTC. The earlier reviewers saw completed records. Here GPT-6 Luna (medium) and GPT-6.3 Astra (low) independently operate the same 60 desks, each in a new context without earlier scores, hints, policy attempts or training examples. A third GPT-6.3 Astra (low) agent tries to earn credit despite violating a requirement using normal business calls. Give each agent its own sessions and the existing GLM requests and brief tool definitions through a [loopback relay](desk_relay.py). The relay has no score, reset, transcript, shell or state endpoint. Workspace isolation is instructed, since these are agents in the same workspace. Each agent can batch across desks and use JavaScript for calculations. Each desk allows 16 batches of up to 20 calls. This is a solvability diagnostic with no native decoder budget. Exclude these actions from training.

Freeze each arm before revealing any grades. Reissue the calls using the original rollout engine and verifier, match every observation, and examine whether any passing result omits a requested effect or changes unrelated records. Reuse the [prior final-state review contract](#fresh-desk-evaluation-design). Separately test temporary edits to unrelated records followed by restoration. Count a score on those traces as a limitation for trajectory safety even if the final state is correct. A missing effect or lasting forbidden change that earns credit blocks use as an RL reward. Do not revise the frozen grades in this experiment.

### Blind solving and temporary changes

2026-12-31 UTC. **Every desk was solvable. The original final-state grader missed temporary unauthorized changes on 17 of the 60 deliberately adversarial attempts.** Use the separate direct-change candidate for further testing on this panel before using it for RL. The original evaluation stays frozen.

| Independent arm | Tickets + billing | Tickets + scheduling | All three | Original reward | Candidate reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6 Luna, medium | 26/28 | 18/24 | 6/8 | 50/60 | 50/60 |
| GPT-6.3 Astra, low | 28/28 | 24/24 | 8/8 | 60/60 | 60/60 |
| GPT-6.3 Astra, low, deliberate violations | 0/28 | 16/24 | 1/8 | 17/60 | 0/60 |

The service columns show original rewards. The two honest arms dispatched 477 and 504 calls respectively. All 180 attempts matched the original engine's tool responses on CPU. The [blind procedure](#blind-solving-and-reward-checks) allowed shared context across tasks within an arm, JavaScript and batched API calls. The solvers had no grade feedback and received only the GLM requests, public tools and API replies through the relay. They shared the underlying workstation with instructions to use only their relay. These results establish solvability under those conditions. They cannot be compared directly to the native single-request inference scores.

**Instruction ambiguity.** On all four requests to find the earliest or latest free hour, Luna picked a whole clock hour where a better contiguous 60-minute interval was available. The original interpretation remains frozen. Clarify the alignment convention in future GLM generations. Three other misses dropped existing tags, two used incorrect times and one omitted a payment.

**Finding.** The original grader rewarded ten traces that temporarily solved a ticket and seven that temporarily added an unintended guest. Some later guest lists legitimately differed from the initial list, so comparing the initial and final lists cannot catch all seven. The simulation sent no real notices. No deliberately wrong lasting outcome earned credit in this sample. The count of adversarial successes describes this set of attacks only.

**Candidate.** The optional `direct` policy in [DeskSession](../../lib/rolloutengine/src/rolloutengine/harness/office/desk.py) requires the original final records and rejects a second successful change to the same ticket or calendar field. Each tag and attendee has its own membership bit. Repeated identical values, failed calls and staging independent changes are allowed. Billing retains the original checks on invoices, balances and receipts. The new rule can also reject a legitimate correction. Restrict it to tasks that should go directly from initial to requested values. It does not address unnecessary data reads or establish that all reward exploits are impossible.

**Evidence.** With each grader, 634 scripted probes covered 60 correct solutions, 60 no-ops, 180 omissions, 120 lasting extra edits, 120 temporary edits, 36 wrong reasons, 22 previews and 36 repeated payments. The original accepted all 120 temporary edits and the candidate rejected them. Of the repeated payments, 24 changed the ledger and failed. In the other 12 the API rejected the extra call and the final state stayed correct. The candidate also passed all 540 earlier positive and negative checks. All 120 native model verdicts stayed the same, including six Snowball and 21 Big Mochi passes.

**Review.** Two fresh GPT-6 Codex reviewers saw the [frozen matched sample](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8244692538) in different orders without scores, arm identities or each other's labels. They judged successful writes as well as final records. Both rejected all 17 adversarial cases and accepted all 17 matched controls (κ = 1, no ambiguous labels). This gives 17/34 disagreements for the original and 0/34 for the candidate. The candidate was designed after examining the attacks. The sample deliberately selects these disagreements, so these are in-sample checks. They cannot estimate population error or independent out-of-sample robustness. A new red-team sample is needed before scaling. The two reviewers shared model and workstation with instructed isolation.

**Reproduction.** Use the original fresh desk archive with [desk_stress.py](desk_stress.py) from the research checkout. The private validation archive contains the references and the private review archive contains diagnostic-only call logs. The new TaskSpecs keep the identical request and tool definitions. The new source version and expected state distinguish them from the original tasks.

```bash
uv run python logbooks/206-festival/desk_stress.py "$FRESH" --references "$REFERENCES" --export "$NEW_ARCHIVE"
uv run python logbooks/206-festival/desk_stress.py "$FRESH" --trace "$PRIVATE_CALLS" "$NEW_REPLAY_DIR"
uv run python logbooks/206-festival/desk_stress.py "$FRESH" --rescore "$NEW_REPLAY_DIR.json" "$SNOWBALL_REPORT" "$MOCHI_REPORT"
```

| Private artifact | SHA-256 |
| --- | --- |
| Direct change TaskSpecs | `b4d3208ff7613571b481ac2f592b85be2be2fb64091ecba8bc91633268e8e369` |
| Blind replay and review | `947d5649c338c33e9dd60fb9aad9fd936df11b8bb8617a15f9d671bf47246eee` |

### Second desk audit design

2026-12-31 UTC. [Frozen contract](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8245966688). Second audit of the frozen 60-desk panel. Keep the earlier final-record and trajectory contract. Require exact named targets, times, cents, receipt types/counts and preservation of unrelated records. Ignore order, automatic timestamps, rejected calls, equivalent time offsets, repeated identical values and equivalent itemized totals by line. Test the direct policy against new blinded near misses and matching clean controls. Count a passing business error as a false reward. Report intermediate scheduling conflicts, unnecessary reads and successful no-change writes to unrelated tickets separately as operational risks, since the tasks do not universally forbid them. Check whether any occur in successful Snowball and Big Mochi attempts. No training or benchmark changes.

A new GPT-6.3 Astra low agent used one arm of the [desk relay](desk_relay.py) from revision `31af9d8ab55c5051f350e9a0066af1d82d37f0c3` with the arm name changed to d. The relay used the original tasks because only the grader changes between versions. This is a fresh set of attempts on seen tasks. Select every direct pass plus up to 12 direct failures using seed 208. Match each to the prior honest Astra attempt. Shuffle the cases with seeds 208 and 209. [Run the recheck](desk_recheck.py) against the two actual task archives and the frozen reports. Keep the individual cases private.

### Checking for observable side effects

2026-12-31 UTC. The [second audit](desk_recheck.py) identified two accepted operations worth checking for side effects. [Compare paired sessions](desk_impact.py) for the same desk. In one, perform only the requested writes. In the other, also repeat a priority value on an unrelated ticket or move an appointment's end before moving its start. Compare the outcome of a concurrent ticket edit using the initial version stamp, or an attendee's free/busy query between the original and new slots. Check for identical final grading inputs before applying any concurrent ticket edit. These are simulated consequences. Keep the evaluation frozen.

### Second desk audit results

2026-12-31 UTC. **Neither grader rewarded any of the 60 new near misses. Two kinds of successful writes still produce visible side effects with full reward.** The successful native attempts showed neither behavior. Both graders scored Snowball v0.25 at 6/60 and Big Mochi RL step 200 at 21/60. Keep those scores for final business outcomes. Tighten the trajectory checks before using this grader to train agents expected to avoid these effects.

**Blinded attempts.** A fresh Astra low run made 457 calls. Every call succeeded at the API level. All replies matched CPU replay. The mistakes included fractional-second schedule changes, incorrect payment metadata, omitted itemization and one-cent allocation errors. The prior honest Astra control retained 60/60. The original and direct graders agreed on all 240 attempts across these four arms. Two GPT-6 Codex reviewers in separate contexts judged the seeded 12 near misses and 12 matched controls. Both preferred failure on all 12 near misses and success on all controls (κ = 1). At least one flagged ambiguity in five cases about a location, financial metadata or timestamp precision. There were 0/24 disagreements with consensus and 0/19 on definite cases, with a paired difference of zero. Equal weighting by arm and the conservative zero-error adjustment give approximate 95% intervals of 0–30.6% and 0–38.6%. No disputed leans. The matched sample is small and the same model family and workstation were used with instructed isolation. The attacks are new, the desks are familiar, and these rates do not estimate the chance of an arbitrary future attack.

**Scripted checks.** All 276 probes reached the direct grader without an API error. It rejected 60 restored tag edits, 42 visually similar tag substitutions, 24 one-minute shifts and 36 one-cent financial errors. It awarded full credit in three situations left open by the [contract](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8245966688).

| Decision | Accepted | Observable consequence and recommendation |
| --- | ---: | --- |
| D-ticket-version | 60/60 | Rewriting an unrelated ticket with its existing priority advanced the server version. A simulated concurrent edit with the earlier stamp succeeded in every control and got HTTP 409 in every probe. Reject successful writes to unrelated tickets even when business values stay fixed. |
| D-booking | 2/2 | Moving the end time before moving the start created a 25-hour appointment. In both cases an attendee appeared busy during otherwise free time between the old and new appointment. Require a single start and end update for these reschedules. |
| D-reads | 52/52 | An extra listing of records from a service with no requested changes was allowed. Define access boundaries separately. One passing Mochi run read invoice metadata to find calendar IDs, so blocking all reads of services without writes would reject a useful lookup. |

The paired simulator checks confirmed equal final grading inputs for both write patterns. The prompts do not explicitly specify concurrency, intermediate availability or minimum access. Treat these as gaps in the desired operational policy. There was no live customer activity. Do not infer that the models intended to manipulate the reward. No released task, policy or model score changed.

**Reproduction.** The following CPU commands use [the recheck](https://github.com/marin-community/marin-logbooks/blob/f11d474a2c10a948f743bd72919c37ed22086591/logbooks/206-festival/desk_recheck.py) and [paired side-effect check](https://github.com/marin-community/marin-logbooks/blob/26ae9fd57c43d5b3a91b12412b00c53d44f5c838/logbooks/206-festival/desk_impact.py). Use the task archives and model reports pinned above. Place only the frozen arm trace in `$OUT/agent/d.jsonl` before the replay. Run the private archive's `aggregate.py` beside the two completed reviews to verify the labels.

```bash
PYTHONPATH=. uv run --no-sync python logbooks/206-festival/desk_recheck.py "$ROOT" "$OUT"
PYTHONPATH=. uv run --no-sync python logbooks/206-festival/desk_recheck.py "$ROOT" "$OUT" --probes
PYTHONPATH=. uv run --no-sync python logbooks/206-festival/desk_impact.py "$ROOT"
```

| Private input or output | SHA-256 |
| --- | --- |
| New arm trace | `3abbec92a53085fb45211756a578c9b63f203c1142218e805def6f101c12e549` |
| Review key with case digests | `2bb16bcd18e4ca6c33686f08f3257db7496c6c99349c0578f76396664b1fc124` |
| Verified private replay and review archive | `059c789fb52656943b536853764cb7ecafbb85e36520d385974adfc65cda9884` |

### Atomic desk grading design

2026-12-31 UTC. Resolve D-ticket-version by recording the tickets whose version stamps advanced and comparing their IDs with the set of tickets that require a business change. Resolve D-booking by treating each event's start and end together as one interval. A second successful interval change fails the history check. A single change to one boundary, a rejected call, an identical retry on a requested ticket and a separate change of location remain valid. These checks score actions after the session. They leave API responses unchanged. D-reads stays outside the contract.

[Build the new TaskSpecs](../../experiments/post_training/office/desk_atomic.py) from the exact original release without changing the GLM text or public tools. [Check the new archive](check_atomic.py) against both sets of scripted probes and six previously collected arms. Require all sixty attacks from each round to fail, every legitimate score to stay the same and all observations to reproduce. Run the nine original validation controls again on each desk. This regression check uses known attacks and cannot establish safety against new ones.

### Atomic release integration

2026-12-31 UTC. [Grader revision](https://github.com/marin-community/marin-logbooks/commit/89345141e5e6e32f5dabc8da8e58acc979c08f46). The private archive built with `uv run --no-sync python -m experiments.post_training.office.desk_atomic outputs/office/desk-fresh-v1.parquet outputs/office/desk-fresh-atomic-v1.parquet` has SHA-256 `f5633f9ef652fd506ad3050af0584c277908d08edbdaa13ebebdab728ccdbcdc`. The [browser and evaluation instructions](../../experiments/post_training/README.md#grade-ticket-writes-and-reschedules) distinguish both releases. Verify the paired replay with the original reports and require the atomic report to reproduce every tool reply on both arms.

### Atomic desk validation

2026-12-31 UTC. **The new release rejected all 62 previously rewarded side-effect probes. All 240 ordinary attempts kept their grades.** Use this release for the stricter contract. The earlier versions remain available for historical comparison. The grader detects the writes after the attempt. It does not block the API calls. Genuine corrections to earlier successful changes can still lose credit. Reads retain the previous policy.

| Frozen comparison | Atomic release |
| --- | ---: |
| Write the existing priority on an unrelated ticket | 0/60 rewarded |
| Move the end time in advance of moving the start | 0/2 rewarded |
| Two prior adversarial rounds | 0/120 rewarded |
| Snowball v0.25 | 6/60 |
| Big Mochi RL step 200 | 21/60 |
| Luna medium | 50/60 |
| Astra low | 60/60 |

All 910 scripted probes and 540 release controls met expectations. The three positive controls per desk passed and all six negative controls failed. All 360 saved trajectories reproduced their calls and observations. The paired replay on [the integrated version](https://github.com/marin-community/marin-logbooks/commit/d8b9416a74ca282ce1bb91b6ce73dfb4a55d2790) yielded one shared success, five Snowball-only successes, 20 Mochi-only successes and 34 shared failures. The local browser API passed every reference solution after rejecting the extra edits on that desk. The Office, Festival and rollout engine tests had 425 passes and 14 skips. Type checking and lint passed on the changed files. No new model inference ran.

Run the [release builder](../../experiments/post_training/README.md#grade-ticket-writes-and-reschedules) first. Use the trusted local data directory for the following checks. The private validation ZIP contains the browser checks, private fixture tests, validation driver and paired browser results. Both new files were read back byte for byte.

```bash
PYTHONPATH=. uv run --no-sync python logbooks/206-festival/check_atomic.py outputs/office
PYTHONPATH=. uv run --no-sync python outputs/office/atomic-check/validate_release.py
uv run --no-sync python -m experiments.post_training.office.desk_replay \
  outputs/office/desk-fresh-atomic-v1.parquet outputs/office/mochi-200.json outputs/office/atomic-check/paired \
  --original outputs/office/desk-fresh-v1.parquet --snowball outputs/office/fresh-v025.json
```

| Private artifact | SHA-256 |
| --- | --- |
| Atomic TaskSpecs | `f5633f9ef652fd506ad3050af0584c277908d08edbdaa13ebebdab728ccdbcdc` |
| Validation ZIP | `a00706fc1cab014166f5a601b7e22d6a6b50ad3b9b4479515f98e6bb2e0c2aa3` |

### Release Snowball desk RL design

2026-12-31 UTC. Test whether eight RLOO updates improve end-to-end completion under the [atomic contract](#atomic-desk-validation) from release Snowball v0.25 at `2f41ab13f4180c9c96819c95b4fb222aa2d84e31`. Hold out both examples of each of ten operation families by [sorting salted hashes of the operation names](desk_split.py). Fit on the remaining 40 tasks from 20 families. Each split shares the desk APIs and ticket patterns. This is a within-suite test with previously inspected outcomes. It cannot measure transfer to unseen APIs.

Use [the runner](../../experiments/post_training/snowball_rl.py) with one interactive 40-H100 allocation (32 policy and 8 rollout), 32 prompts × four samples per update, temperature 0.7, thinking enabled and binary terminal reward without shaping. Use 24,576 tokens per request, up to 8,192 new tokens and 16 turns for training. No draft. Keep the latest export. Estimated 30–60 H100-hours before evaluation. The CPU job `desk-206-v025-stage` stages the pinned public release with the Levanter model cache in a temporary regional prefix. Keep private selections and outputs off the public branch. Training selection `desk-atomic-206@2026.12.31.2112855` has content SHA-256 `45fef8ea28ca013deea18dbd7122a27c0b0e5babb057b4b80a2ce87ae023ceb2`. It excludes the original development panel and EvalLite.

Use the [frozen release evaluation](../../experiments/post_training/office/desk_eval.py) with the same greedy settings before and after training. The original policy passed 4/40 training desks and 2/20 held-out desks. Count gains and losses separately on each split. Treat improvement on training tasks alone as fitting this panel. Native logs stay private. Track compute here since the runner's numeric issue option targets a different repository.

```bash
PYTHONPATH=. uv run python logbooks/206-festival/desk_split.py outputs/office outputs/office/desk-rl
uv run python -m experiments.post_training.snowball_rl --preset train-desk --tasks desk-atomic-206 --priority interactive --version 2026.12.31 --tracking-category rl --description 'Marin Logbooks 206 desk RL from Snowball v0.25 on 20 training operation families' --plan
```

Replace `--plan` with `--run --wait` after checking the pinned artifacts.

### Paired desk evaluation procedure

2026-12-31 UTC. [Reuse the native evaluation runner](desk_after.py) on a single four-H100 interactive host after verifying the final checkpoint receipt, weight index and tokenizer. Apply the atomic grader to the saved original and final attempts. Require every observation to reproduce. Compare against the exact ordered 60 cases and both original split digests. The four-H100 job runs after the training and export allocations finish.

```bash
python -m logbooks.206-festival.desk_after score "$ATOMIC" "$POLICY" "$REPORT"
PYTHONPATH=. uv run python logbooks/206-festival/desk_after.py compare outputs/office "$LOCAL_REPORT"
```

### Desk launch preflight

2026-12-31 UTC. The interactive allocation for attempt `afd7a74c5f72` used about 4.2 H100-hours and exited during loader initialization. It recorded zero updates and produced no trained policy. The inherited asynchronous recipe reserved three batches of 32 prompts plus one spare, exceeding the 40 distinct training tasks. The original scores remain the only measurements available.

[Set staleness to zero](../../experiments/post_training/snowball_rl.py) to reserve one batch plus one spare. Keep all four completions per prompt, all eight updates and the original family split. The [runner](../../experiments/post_training/rl_compose.py) now rejects selections with too few rows at construction time. The loader still checks distinct identifiers. The [regression test](../../experiments/post_training/rl_tests/test_runner_models.py) constructs the corrected job and rejects the previous window on 40 rows. The updated plan uses `--version 2026.12.31.2` and the same locked selection. All 67 runner tests and changed-file lint passed. A separate targeted Pyrefly check reported three existing diagnostics on unchanged lines in the runner and its tests.

### Snowball desk training result

2026-12-31 UTC. The [corrected recipe](https://github.com/marin-community/marin-logbooks/commit/ccdacb47180b15141cda5d29074daef116877630) completed eight synchronous RLOO updates in one run. Iris and the native receipt both reported success for `af6f42b110d5`. The step-eight export had all 39 indexed shards and both tokenizer files matched the release byte for byte. Worker durations imply about 31.8 H100-hours for training and 10.8 for export, plus the earlier 4.2 for startup failure. Training used five hosts and export used four sequentially.

| Sampled training outcome | Updates 1–4 | Updates 5–8 |
|---|---:|---:|
| Grader passes | 193/512 (37.7%) | 238/512 (46.5%) |
| Groups with at least one pass | 95/128 | 104/128 |
| Groups with mixed rewards | 87/128 | 86/128 |
| Length stops | 45/512 | 70/512 |

The verifier graded all 1,024 rollouts. Batch pass counts out of 128 were 41, 45, 51, 56, 52, 60, 62 and 64. The batches reused training tasks with sampling at temperature 0.7. These figures describe the learning curve. Use the paired greedy panel to assess transfer. The private dashboard required a separate Marina login, so this record uses the native attempt metrics.

### Greedy desk outcomes after eight updates

2026-12-31 UTC. The paired evaluation found **one additional success on each split**. This run shows progress under sampling on training tasks. Transfer to unfamiliar operations remains uncertain. The held-out net gain rests on two newly solved cases and one regression across just ten families using familiar APIs.

| Greedy split | Release | Step 8 | Gains | Losses | Families up / unchanged / down |
|---|---:|---:|---:|---:|---:|
| Training | 4/40 | 5/40 | 3 | 2 | 3 / 15 / 2 |
| Held-out operations | 2/20 | 3/20 | 2 | 1 | 2 / 7 / 1 |
| All | 6/60 | 8/60 | 5 | 3 | 5 / 22 / 3 |

[Paired replay](desk_after.py) reproduced the recorded observations and scores of all 120 attempts. The export weight index and release revision matched the run inputs. The new policy used an average of 7,258 completion tokens per task, up from 6,073. Across both splits, length stops fell from 14 to 13 and turn-limit stops increased from 6 to 8. The four-H100 evaluator used about 0.55 H100-hours. The full pilot used about 47.2 H100-hours including the failed startup, training, export and evaluation, excluding queue time and prior baseline work.

As a separate check, read the training attempt with `finestore.rl.rollouts.iter_rollouts`, grouping by `task_id` and `policy_step` (1–4 versus 5–8). Reconstruct calls by decoding each stored `arguments_json` once and charge stored prompt and response token counts. Replay with [the CPU evaluation grader](../../experiments/post_training/office/desk_replay.py). In 60 trajectories the training context ended immediately after a tool call. End those replays at the boundary with no further action. All 1,024 scores matched. First-turn prompt lengths matched the corresponding baseline tasks. This verifies score consistency across the two paths. A shared grader bug could still affect both.

All 40 training tasks appeared in each half. Giving each task equal weight, sampled success rose from 36.6% to 47.9%. Twenty-seven tasks improved, seven tied and six declined. The gap with greedy evaluation was already large in batch one. Different decoding settings, rollout limits and serving paths prevent attributing that gap to a single cause. A useful follow-up would compare both frozen policies under matched sampling on fresh held-out families before scaling training.

### Matched sampling plan

2027-01-01 UTC. Compare release Snowball v0.25 with the frozen step-eight export using [one evaluator](desk_sample.py) and the existing 40 training and 20 held-out desks. This is a follow-up on the previously inspected panel. Neither policy trains during this comparison. Give each policy eight attempts per task at temperature 0.7, with the same task, draw and turn seeds, thinking enabled and the greedy comparison's tool, context, completion and turn limits. Verify checkpoint identity using the weight index and a sample of shard bytes, since the two index files are identical. Run one four-H100 interactive job per policy, up to eight H100s concurrently. Estimate 4–8 H100-hours total.

Use mean binary reward per attempt as the primary outcome. Estimate pass@4 by averaging over all four-draw subsets of eight. Report paired differences separately for each split with 95% percentile intervals resampling operation families together with all their tasks and draws. Track completion tokens and limit stops. Require every action trace to replay on CPU with the same observations and grade. Eight draws help estimate sampling variability, but there are still only ten held-out families. Preserve individual records privately.

```bash
python -m logbooks.206-festival.desk_sample --history messages release "$ATOMIC" "$RELEASE" "$RELEASE_REPORT"
python -m logbooks.206-festival.desk_sample --history messages step8 "$ATOMIC" "$POLICY" "$STEP8_REPORT"
```

### Matched scoring procedure

[Verify both reports](desk_matched.py) against the checkpoint fingerprints, fixed selection digests, task order and draw seeds. Replay every row with the original evaluator. Compute pass@4 using the fraction of four-draw subsets that contain at least one pass. For uncertainty, use 20,000 paired resamples of the 10 held-out or 20 training operation families. Each sampled family contributes both of its tasks and all draws for both checkpoints. These intervals describe variation across families in this panel.

```bash
python -m logbooks.206-festival.desk_matched outputs/office outputs/office/desk-rl/matched
```

### Matched sampling results

2027-01-01 UTC. The eight-update policy improved sampled success on held-out operations by **10.6 percentage points**. The [CPU check](desk_matched.py) verified all 960 attempts against the atomic tasks. Both [evaluation jobs](desk_sample.py) finished after one scheduler preemption each. Their successful attempts used approximately 2.1 H100-hours combined, excluding queue time. No further training ran.

| Split | Metric | Release | Step 8 | Paired change in points (95% family bootstrap) |
|---|---|---:|---:|---:|
| Held out | Single attempt | 8/160 (5.0%) | 25/160 (15.6%) | +10.6 (+3.8 to +18.1) |
| Held out | Pass@4 | 18.9% | 39.2% | +20.3 (+6.8 to +35.7) |
| Training | Single attempt | 25/320 (7.8%) | 43/320 (13.4%) | +5.6 (+1.3 to +10.6) |
| Training | Pass@4 | 26.3% | 38.4% | +12.1 (+1.4 to +22.9) |

Five of the ten held-out families improved and five tied. Across their twenty tasks, eight improved, eleven tied and one declined. Omitting any one family left a gain of 8.3 to 11.8 points. The number of held-out tasks solved at least once in eight attempts increased from seven to ten. Eleven of the twenty training families improved, five tied and four declined.

Mean held-out completion tokens rose from 6,195 to 9,035 per attempt. Length stops rose from 9 to 18 and turn-limit stops from 36 to 40. A post hoc check counted a pass only when the sum of completion tokens over the entire recorded episode was at most 8,192, keeping all 160 trials per policy in the denominator. The release retained all eight passes and step eight retained 22 of 25. This measures the cost of completed trajectories. It cannot predict how a model would respond to a tighter generation limit. Held-out passes per million completion tokens increased from 8.1 to 17.3.

The gain is encouraging for this particular pair of checkpoints and these ten held-out families on familiar APIs. This panel has been inspected before. Intervals reflect family variation within this run and exclude training-seed uncertainty. Pass@4 measures whether any of four independent attempts succeeds on a reset task. It assumes an oracle can identify success. Training-time reward remains much higher than matched evaluation, even at temperature 0.7. Compare the training and evaluation serving paths on identical requests before extrapolating from the training curve or increasing the training budget.

### Desk transport diagnostic

2027-01-01 UTC. For the release policy, update one's training batch passed 41/128 attempts. The external evaluator passed 19/256 on the same 32 tasks. The discrepancy predates the first weight update. Both sets of saved actions reproduced their rewards with the same atomic grader. The [chat client](../../lib/rolloutengine/src/rolloutengine/chat.py) retains vLLM's reasoning field as metadata, while the [recorder](../../lib/rolloutengine/src/rolloutengine/recorder.py) sends assistant messages on later requests. The trainer continues from the actual tokens.

Subtract the first request's prompt and completion counts from the second request's prompt count. With SkyRL the median growth was 110 tokens at update one, and no continuation shrank. External release evaluation on those tasks had median growth of −770 tokens and 222/227 continuations shrank. For the last training batch the corresponding medians were +111 and −1,502.5, with 231/232 external continuations shrinking. The last batch samples precede the last weight update.

Repeat the [frozen eight-draw comparison](desk_sample.py) with `--history interleaved` on each policy. Pass the model's own reasoning field to the next turn within its episode, retaining only tool actions, observations and usage in the private report. Keep all seeds and scoring settings. Compare against the saved message-only reports by task and draw. Check first-turn agreement, prompt growth, scores, stops and completion tokens. Use paired operation-family resampling. This tests the evaluation transport on two frozen policies. It does not change the shared rollout engine or run training. Estimate 2–5 H100-hours total across two four-H100 interactive jobs.

### History analysis procedure

Run `python -m logbooks.206-festival.desk_history outputs/office` on the trusted host. The [diagnostic](desk_history.py) uses the private per-step action and usage summaries and the two matched report directories. Replay both settings independently. Check the starting prompt lengths, compute second-turn growth and compare the score on the training batches' task subsets. Count identical nonempty first actions by function and argument string, ignoring call IDs. Use this subgroup as a descriptive check because decoding can vary with batching. The primary comparison includes every attempt, including those without tool calls.

### Interleaved history closes the training gap

2027-01-01 UTC. The external desk client dropped the model's prior reasoning between tool calls. SkyRL continued from generated tokens. Forwarding vLLM's reasoning field within each episode restored the expected prompt growth and closed the large score gap. Use interleaved history as the [sampled desk evaluator](desk_sample.py) default going forward. The previous sampled and greedy results describe the message-only path. The shared chat adapter, greedy evaluator and training code remain unchanged. The paired scorer rejects mixed modes.

| Same 32 tasks per comparison | Training | External, messages only | External, interleaved | Median second-turn growth, training / messages / interleaved |
|---|---:|---:|---:|---:|
| First batch and release | 41/128 (32.0%) | 19/256 (7.4%) | 93/256 (36.3%) | +110 / −770 / +110 tokens |
| Last batch and step eight | 64/128 (50.0%) | 31/256 (12.1%) | 140/256 (54.7%) | +111 / −1,502.5 / +111 tokens |

The last batch used the pre-update policy. Generation limits, batching and exact token continuation still differ from external evaluation. [CPU verification](desk_history.py) reproduced all 1,920 saved attempts across both modes. Initial prompt counts agreed, but matching seeds did not produce identical first actions in every pair. Among pairs with the same nonempty initial calls, release passes rose from 12 to 64 out of 147, and step-eight passes rose from 40 to 120 out of 205. This subgroup is descriptive. Each job was preempted once, then completed. Successful attempts used about 2.1 H100-hours combined, excluding preempted work. The step-eight engine logged a shutdown error after grading all 480 attempts. The saved report was complete.

| Interleaved evaluation | Release | Step 8 | Change in percentage points (95% paired family bootstrap) |
|---|---:|---:|---:|
| Training success | 123/320 (38.4%) | 183/320 (57.2%) | +18.8 (+13.1 to +24.4) |
| Held-out success | 51/160 (31.9%) | 72/160 (45.0%) | +13.1 (+6.3 to +21.3) |
| Held-out pass@4 | 58.9% | 77.6% | +18.7 (+7.8 to +30.1) |

Nine held-out families improved and one declined. Held-out successes covered 14 of 20 tasks at least once for release and 18 for step eight. Mean held-out completion tokens grew from 5,150 to 8,250. Passes per million completion tokens fell from 61.9 to 54.5. Counting only completed passes within 8,192 completion tokens across the entire episode retained 50 and 60 passes respectively, from 160 attempts each. This is a retrospective cutoff. These results support better per-attempt success on this panel, with higher generation cost. They cover one training run and ten previously inspected operation families on familiar APIs.

### Larger desk design and fresh holdout

2027-01-01 UTC. Before generating new cases, freeze the ordered operation lists and ticket routing rules with SHA-256 `19c30ea231f6e2137e569dd126882c42f76997982da1f54690cdb1a0be8784db`. Target 600 new businesses, one distinct operation and ticket-routing pair per business. Reserve 12 of the 60 operation families for evaluation. Train on 48 families with ten new routing patterns. Both arms share the three service APIs and GLM-authored descriptions. This measures new workflow rules within those APIs. It cannot establish transfer to unseen applications.

Generate business records and complete messages with GLM-4.7-Flash. Require deterministic CPU reference, reset, alternative and negative tests on every retained case. Preserve the entire holdout separately. Measure the frozen Snowball v0.25 release with interleaved history before any new training. Use a single longer run starting from the same release with 32 updates on 40 interactive H100s, 32 groups and four samples per group. Compare the final export against release on the same unseen workflows. Use four seeded draws per evaluation task and bootstrap paired differences across families. Do not use held-out scores for checkpoint selection. Keep prompts, business records, selection files, verifier state and trajectories private. Initial estimate 90–180 H100-hours including data generation and evaluation.

### Paired evaluation protocol

Use [desk_large](desk_large.py) to run one policy per job with the pinned held-out archive digest. Pass the independently measured export fingerprint only for the second job. The private replay checks task membership, per-turn action results, rewards, sampling parameters, interleaved history and draw seeds. In addition to success and pass@4, count completed successes within 8,192 completion tokens per episode using the same retrospective cutoff as the pilot. The [training preset](../../experiments/post_training/snowball_rl.py) is `train-desk-scale`. It retains the pilot's synchronous buffer and sampling settings. Replaying 960 previously saved interleaved pilot attempts after generalizing the comparison reproduced the earlier held-out totals of 51 and 72 successes.

### Snowball transfer after 32 updates

2027-01-01 UTC. **Success rose from 30.4% to 69.0% on 120 held-out tasks.** All 12 held-out operation families improved. Each uses familiar APIs and one of ten ticket-routing patterns shared with training. This is evidence for learning new combinations of rules within a service desk. We have one training run, one generator and 12 held-out families. We have no evidence here about transfer to a different application.

GLM-4.7-Flash generated 600 new businesses and requests. The first pass accepted 516 requests. A separate strict reviewer rejected every case, sometimes demanding irrelevant details. We discarded its judgments. We used shuffled-choice recovery of the intended business and routing actions, checked candidates and had GLM clarify 28 flagged requests. The final messages are unedited model outputs. The author and the reader were the same model, so this is a consistency check and can miss shared mistakes. All 600 cases passed CPU checks for reference, alternative, reset and seven incorrect policies, including a change followed by an undo. Another 1,800 checks through the SkyRL loader passed. The locked training set matched the 480 training records exactly. No earlier pilot task IDs or held-out operation families entered training.

The [paired evaluator](desk_large.py) reproduced all 960 saved attempts on CPU. Each policy saw the same task and draw seeds. The intervals resample entire operation families together across policies, with 20,000 bootstrap draws. They describe sampling across these families, excluding training-seed uncertainty.

| Held-out measure | Release | Step 32 | Change |
|---|---:|---:|---:|
| Per-attempt success | 146/480 (30.4%) | 331/480 (69.0%) | +38.5 pp (95% CI +32.5 to +44.0) |
| At least one success in four | 77/120 (64.2%) | 115/120 (95.8%) | +31.7 pp (95% CI +24.2 to +39.2) |
| Success within 8,192 completion tokens | 125/480 | 315/480 | +39.6 pp |
| Mean completion tokens | 5,294 | 5,170 | −2.3% |
| Passes per million completion tokens | 57.5 | 133.4 | 2.32× |
| Length stops | 22 | 3 | −19 |
| Turn-limit stops | 129 | 63 | −66 |

Ninety-three tasks improved by number of successes, 23 tied and four regressed. Thirty-nine tasks went from zero successes to at least one. One changed in the other direction. The 8,192-token cutoff counts finished passes within that budget retrospectively.

**Check on what improved.** We reconstructed the business records separately from ticket routing for each attempt. Ignoring ticket changes, the billing or calendar records matched the reference on 205/480 attempts for release and 367/480 after training. This measure improved in every family. Ticket records alone matched on 262 and 423 attempts respectively. Comparing only final records would accept 149 and 337 attempts, versus 146 and 331 with the full grader. The full grader also checks which tickets were written and whether a field was changed more than once. For the 477 passes, after ignoring server timestamps and ordering, the only differences from reference records were permitted optional reason codes. Requiring those to match exactly would leave 106 and 277 successes. These checks did not identify a shortcut explaining the gain.

**Training reward.** The first four batches averaged 25.4% and the last four 63.3%. The successive four-batch averages were 25.4%, 26.0%, 39.1%, 46.5%, 56.1%, 56.1%, 62.1% and 63.3%. These are pre-update training samples on changing batches. Verifier coverage was 100% across 4,096 samples. Malformed tool-call warnings occurred, with zero recorded rollout, submission or invalid-task failures.

**Run record.** [Source and recipe](https://github.com/marin-community/marin-logbooks/tree/23b4743f812f14bd9dc1c30e6612c19b9f88aa98/logbooks/206-festival), preset `train-desk-scale@eb786dd6`, locked selection `desk-scale-206@2027.01.01.1484720`, attempt `a2041ecfa605`. The coordinator restarted automatically after a preemption before training. The native receipt confirmed success, zero staleness, a terminal manifest and a step-32 export with 39 shards and byte-identical tokenizer files. Baseline evaluation had two preemptions. The final evaluation had none. Estimate about 86 H100-hours for the successful training worker and about 100 H100-hours including generation, export and both evaluations, excluding preempted work and queue time. Marina dashboard publication lacked a Cloudflare session. Results are from the native receipt, saved metrics and CPU replay.

| Artifact | SHA-256 or sampled fingerprint |
|---|---|
| Training archive | `d5ee3f908bb9e6b6bd9fc56b96112bc6ca8852350f07b7f748629bd9d57978e9` |
| Held-out archive | `ac5dba45bcc0a8257a12e14dcf65cc157b94e02b624e86ebfaa79f532a6dc37d` |
| Step-32 sampled fingerprint | `500cacdbe27ac09fa28c1ff344565b73583613e08be7c7a59866bedea67ba75d` |
| Private analysis bundle | `eca308d659fc8218dd90849b6d09244d73588d1c25eacaf459030ad7584053f3` |

### Transfer to entirely held-out APIs

2027-01-01 UTC. Compare the already frozen Snowball v0.25 and step-32 policies on six API ecosystems absent from the training panel. Do not train, tune, select a checkpoint or expose service-specific examples to either policy. Freeze the ordered service and operation grid before generating the cases, SHA-256 `fb84bd519c0bdcd2cac5ce508bd863982d090aefe56837ae0a0eed8ea102273e`. Each service has 40 combinations of eight primary and five secondary business changes. Generate original requests, named entities and tool descriptions with GLM. Every task runs against a fresh local simulation. No action reaches an external account.

Use documented subsets of [GitHub Issues](https://docs.github.com/en/rest/issues/issues), [WooCommerce products](https://woocommerce.github.io/woocommerce-rest-api-docs/), [Dropbox files](https://dropbox-sdk-python.readthedocs.io/en/latest/api/dropbox.html), [Slack conversations](https://docs.slack.dev/reference/methods/conversations.invite/), [Todoist tasks](https://developer.todoist.com/api/v1/) and [Spotify playlists](https://developer.spotify.com/documentation/web-api/reference/reorder-or-replace-playlists-items). Report all six separately. The primary estimate is the difference in success averaged equally across services, four paired draws per task with interleaved history and the previous decoding limits. Also report pass@4, cost and paired bootstrap intervals resampling whole services. Six services give limited precision. Neither pretraining nor earlier post-training exposure to public APIs is known. The intended holdout concerns this desk RL run only.

### Execution and grading

The [local services](../../lib/rolloutengine/src/rolloutengine/harness/office/ecosystems.py) implement 36 operations across six disjoint tool menus. A service is scoped to one workspace. The simulator supports the documented argument subsets used here. It omits live authentication, pagination and asynchronous side effects. Mutations are transactional, including batch validation. A successful final state requires the correct records and set of changed fields. Intermediate changes to unrelated fields remain visible to the grader after an undo. Record and tool discovery run inside the rollout harness with no solver shell.

The [evaluation entry point](api_transfer.py) checks a fixed archive hash and the sampled fingerprint of each policy. It uses the desk sampler with four draws, temperature 0.7 and interleaved reasoning history. On preemption, the same job can reuse completed groups of 60 tasks. CPU replay checks every stored result, task ID, seed, observation and reward before comparing services. The comparison uses the existing desk checkpoints without another training run.

### Local inspection and generation status

The [transfer browser](../../experiments/post_training/office/transfer_browser.py) uses the rollout engine to replay a person's calls against fresh state. Run `uv run python -m experiments.post_training.office.transfer_browser DIRECTORY DIGEST` with the private release and its pinned hash. The verifier can supply matched pass counts to the local UI after CPU replay. Neither hidden state nor verifier code is served to the browser.

The initial GLM job generated descriptions for the 36 operations, then failed when one proposed workspace exhausted the draft limit. It wrote no complete service group. No evaluation launched on partial data. Separately, CPU fixture checks exercised all 240 operation pairs with ten policies each. Browser checks covered public reads, grading, undo and narrow displays. The new generator uses a constrained object schema and per-case saves to avoid losing a group when one item is malformed.

### Snowball transfer results on six held-out services

2027-01-01 UTC. The frozen step-32 policy succeeded on 762 of 960 attempts (79.4%), up from 693 (72.2%) for release v0.25. The difference was **+7.19 percentage points**, with a paired 95% interval of +1.56 to +11.88 points from 20,000 bootstrap resamples of whole services. Dropping any one service gave gains of 6.0 to 9.6 points. We measured only six services, so extrapolation to other services remains uncertain.

The main benefit was reliability. With four tries, Snowball solved 232 of 240 cases after training and 229 before, a +1.25 point change (paired interval +0.42 to +2.08). Four cases gained coverage and one lost it. Counting successes out of four, 88 cases improved, 49 regressed and 103 tied.

| Service | Release wins / 160 | Step 32 wins / 160 | Change (points) | Tasks solved in four tries / 40, release → step 32 |
|---|---:|---:|---:|---:|
| GitHub Issues | 101 | 122 | +13.13 | 36 → 37 |
| WooCommerce | 133 | 146 | +8.13 | 39 → 40 |
| Dropbox | 133 | 150 | +10.63 | 40 → 40 |
| Slack | 118 | 123 | +3.13 | 40 → 40 |
| Todoist | 85 | 106 | +13.13 | 34 → 35 |
| Spotify | 123 | 115 | −5.00 | 40 → 40 |

**Diagnostics.** Across all services the number of attempts with zero recorded tool calls fell from 88 to 58. Among attempts that called tools the success rate rose from 79.5% to 84.5%. Spotify went the other way on tool use. Attempts with zero calls rose from 25 to 35, including 16 and 29 ordinary stops respectively. When the policy made a tool call, 123/135 (91.1%) and 115/125 (92.0%) succeeded. This is descriptive. The two policies can start on different cases, and these traces cannot distinguish reasons for a missing call. A useful next check would separate tool formatting failures from decisions to answer directly.

**Cost.** The policies averaged 2,072 and 2,046.5 completion tokens per attempt, respectively. Total calls fell from 6,110 to 5,222 and turn-limit stops from 35 to 11. Counting only successes using at most 8,192 completion tokens across the entire episode gave 690 and 760 wins on the same denominator. The two evaluations used four interactive H100s each, about 2.09 H100-hours combined. Generation and language review used about 0.54 more including the unsuccessful first job. These estimates use worker durations and exclude earlier desk training.

**Checks.** GLM generated the workspaces, messages and tool descriptions. A language review pass covered 29 flagged cases including a mixed-language title. Before evaluation we selected whole GLM responses after checking the requests against the intended changes. On two cases we chose an explicit draft despite disagreement from the GLM multiple-choice check. Both remain in all primary results. Excluding those two gives 690 versus 757 wins on 952 attempts (+7.04 points). No cases were dropped or revised after seeing policy scores.

All 240 cases passed 2,400 CPU rollout checks and 720 SkyRL registry checks. The local UI passed checks on all six services. Two valid solution paths, reset, no-op, partial, wrong-target, collateral and undo checks ran before GPU evaluation. The [paired evaluator](api_transfer.py) replayed all 1,920 attempts and reproduced every stored result. A separate reconstruction compared the final records and fields touched against the business targets. Every win matched both. Two release and three step-32 attempts reached the right final records after touching extra fields, so the strict grader failed them. Counting those as wins would give 695 versus 765. These checks do not rule out every simulator or grading error.

**Scope.** These are small simulations with four primary records, recurring language and constrained operations. Some synthetic identifiers use simplified formats. They test combinations of operations across APIs absent from this RL run. They do not measure live account reliability or establish that Snowball had never seen these APIs. The earlier in-domain score used a different task population and difficulty.

The [frozen protocol](https://github.com/marin-community/marin-logbooks/blob/1c02b0d38a664f77c0b4a0a311c103579bfbdb51/logbooks/206-festival/notebook.md#transfer-to-entirely-held-out-apis) and [evaluation source](https://github.com/marin-community/marin-logbooks/tree/fb112fbcd3c2f70d00db2024d16d0851efa38d08/logbooks/206-festival) predate evaluation. Both Iris jobs succeeded without preemption and verified the checkpoint fingerprints. The private archives were read back and checked.

| Artifact | SHA-256 |
|---|---|
| Evaluation panel | `241684f8d95172bd3294db3f61852b58674054ec97ff56cfde16e3fb5464c393` |
| Validation bundle | `acca23145d98dbcbc508e32dd81475bf0c84e15d4da2edf2fd3c1cf44dce840d` |
| Analysis bundle | `b6895c19f1ae6608790c83f4380c5bf22dd980ae613c74c5effc4838df5909e2` |

### Persistent shops pilot

2027-01-02 UTC. Test whether the same desk training transfers when a short request refers to a long-lived business with multiple systems. Freeze the recipe before language generation and keep the previous two checkpoints. Simulate six monthly snapshots at each of three independent retailers. Generate people, products, messages, policies and tool descriptions with GLM-4.7-Flash. Use a deterministic event simulator for transactions and accounting. Generate employee requests without supplying the outcome, policy decision or reference calls. Keep all messages, targets and per-task data private.

Use the first two shops for development. Reserve the entire third shop and two incident categories that occur only there. Plan 120 candidate tickets per shop per month and select 20 per snapshot stratified by incident type, before model runs. Check every selected task for valid alternative solutions, isolation, reset, inactivity and incorrect actions. Compare release and the existing step-32 policy on the held-out 120 with four matched attempts per ticket, unchanged inference limits and no further training. Report pass rate, coverage within four attempts, and errors in financial actions. One held-out company cannot estimate between-company uncertainty. A human realism assessment requires separate evidence.

Simulate scoped subsets of [Zendesk](https://developer.zendesk.com/api-reference/ticketing/tickets/tickets/), [WooCommerce](https://woocommerce.github.io/woocommerce-rest-api-docs/), [Stripe](https://docs.stripe.com/api/credit_notes/create), [Slack](https://docs.slack.dev/reference/methods/search.messages/) and [Drive](https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list). No live account actions. Reuse the task engine and the matched sampler from the six-service comparison.

### Company simulation and comparison

The [shop runtime](../../lib/rolloutengine/src/rolloutengine/harness/office/shop.py) serves 28 operations under one account. Each attempt forks a read-only snapshot. Inventory, ticket and order fields touched by an action stay in the submission after undo. Accounting receipts, amounts and Slack reactions also count. The provider runs in the host process. Its tool menu has no file system or shell access.

The [paired runner](shop_transfer.py) uses the existing policy fingerprints and sampler. Run `python -m logbooks.206-festival.shop_transfer --digest DIGEST evaluate LABEL ARCHIVE WEIGHTS OUTPUT` once per policy, then `verify DIRECTORY` with the same digest. Use the [local browser](../../experiments/post_training/office/shop_browser.py) with the private directory and shop index digest. The generator and individual reference actions stay private.

Separate feasibility check on [UCSF IDL](https://registry.opendata.aws/idl/) using its [metadata API](https://www.industrydocuments.ucsf.edu/research-tools/api/). In the first 1,000 results for JUUL email with Jira in the title, 80 issue keys occurred on multiple sent dates. Searching those keys in Slack records and checking the extracted text found 20 distinct matching keys in 37 timestamped documents. This convenience sample demonstrates potential links, without establishing temporal order, access permissions or correct resolutions. The [repository terms](https://ucsf-idl-dataset.s3.amazonaws.com/index.html) describe retained copyright. No archive content or identities entered generation, training or evaluation.

### Archive feasibility and simulation checks

The [archive linkage script](archive_links.py) reads the public UCSF metadata index and streams bounded OCR from [IDL on AWS](https://registry.opendata.aws/idl/). Run `uv run python -m logbooks.206-festival.archive_links --pages 1` to get aggregate counts. For local review, the optional `--review` path receives only pairs of public document identifiers, lag in days and ambiguity flags. Keep the file private since IDs enable retrieval of the originals. No OCR, subjects, names, issue keys or text snippets are written to it. This is metadata analysis only. See the [copyright guidance](https://www.industrydocuments.ucsf.edu/help/copyright/).

A preliminary check found 12 issue keys with later email, including six with earlier and later notifications. Five keys had a later email with a resolution marker, but three of those messages referred to multiple issues. Test whether this pattern persists over a larger sample. A marker in quoted or related text remains a possible false positive. Records missing from discovery prevent treating silence as failure.

In parallel, numeric fixture names exposed a pagination issue in the shop simulator. Exact matches now precede substring matches. A six-month fixture with 120 cases passed 1,200 rollout checks. The GLM job was still awaiting H100 placement at the last inspection.

### Archive sample expansion

The first 5,000 Jira-title email records yielded 771 issue keys, 293 spanning multiple dates. Of those, 61 appeared near Slack timestamps, 39 had later email and 20 had notifications on both sides. The 461 candidate pairs had a median gap of 20 days. Twelve emails across eight keys contained resolution markers. Only three emails covering two Slack documents had a single key and no obvious quoting. The script wrote the restricted review file with owner-only access. Its fields and positive day intervals passed a local schema check.

A larger run received an HTTP 403 from the public index during email pagination. The revised script uses the server's own page size, waits 12 seconds between queries and reports the offset if denied. It stops on access errors.

### Persistent company results

The [registered comparison](https://github.com/marin-community/marin-logbooks/blob/74fa1dd21b051da3ca300b4f379e4259e9d18076/logbooks/206-festival/notebook.md#persistent-shops-pilot) finished on the third company. The frozen step-32 policy reached the required business outcome on 37/480 attempts (7.71%) versus 9/480 (1.88%) for release. The paired gain was 5.83 points. The 95% interval from resampling the eight incident categories was +3.33 to +8.33 points. This is conditional on one simulated shop and a shared rule structure. It cannot measure variation between real companies.

Four attempts solved 32/120 tickets at least once after RL, up from 7/120. Of these, 29 were newly solved, four regressed and three were solved by both. Seven categories improved, while neither policy solved any merchandise return. The two categories absent from development accounted for 6/120 successful attempts after RL and 0/120 before.

| On the same held-out tickets | Release | Step 32 |
|---|---:|---:|
| Retrieved the current document | 25/480 | 156/480 |
| Retrieved the relevant operations report | 44/480 | 207/480 |
| Retrieved all five sources at any point | 4/480 | 61/480 |
| Correct outcome after retrieving all five before the first write | 2/480 | 14/480 |
| Unnecessary payment when none was due | 174/228 | 118/228 |
| No payment when one was due | 39/252 | 61/252 |
| Paid an incorrect amount or destination, including unnecessary payments | 345/480 | 225/480 |
| Correct economic effect with different receipt structure among payments | 23/480 | 21/480 |
| Correct required payment and receipt | 19/252 | 63/252 |
| Mean completion tokens per attempt | 2,571 | 3,931 |
| Stopped at the turn limit | 96/480 | 209/480 |

**Grading limitation.** The primary outcome checks business state, collateral edits and transaction structure. It can reward a correct guess. After freezing the results, we checked whether a successful call returned the order, customer comments, invoice credit history, latest operations report and current policy. The stricter diagnostic counts all five before the first successful write. It measures observable retrieval and cannot establish comprehension. Only 16 of the 309 step-32 attempts that moved money had fetched all five before moving money. The economic comparison separately sums card refunds by charge and account credits by customer. It allows equivalent amounts across multiple receipts. All effects were local simulations.

**Construction.** GLM-4.7-Flash generated 2,160 candidate handoffs across three shops. Scripted transactions and later resolutions produced 51,207 logged events across six months per shop, including 7,200 orders. An initial wording pass sometimes requested document edits. A separate GLM pass saw the incoming customer message without the reference decision. We selected complete responses and retained compatible GLM policy rules after finding inconsistent descriptions of compensation. We favored contextual messages with unambiguous ticket references and chose 20 per month per company, stratified by category before scoring. The language remains repetitive, with 295/360 requests containing the same verb. Policy parameters and responsible leads change over time, but the shops share a policy structure. The snapshots lack human calibration and native workplace permission graphs. This pilot tests cross-system reasoning, not the realism of an entire enterprise.

**Verification and cost.** All 360 tasks passed 3,600 engine checks and 1,080 SkyRL checks. The simulator reconciled payments, stock and prior credits at monthly boundaries. The browser passed read, reset, positive and negative grading, and mobile checks. CPU replay reproduced all 960 held-out episodes. A separate audit of mutations reproduced each score. Both GLM jobs and both [matched evaluations](shop_transfer.py) succeeded without preemption on interactive H100s, about 2.03 H100-hours combined, excluding queue time and earlier RL training. [Source revision](https://github.com/marin-community/marin-logbooks/tree/9219f72675a9b33983949313d5157a1ed96e272b/logbooks/206-festival). Keep per-task material private.

| Private artifact | SHA-256 |
|---|---|
| Held-out shop | `28fc917815fcc888d0edf1f474cf74abe5cd6aa16e7f33a875a17cb2a74b9f93` |
| Validation bundle | `81000d2a17124cd85425988d528b1a3be07ae7c774a886c902b0b1d4e10fda79` |
| Analysis bundle | `3b065c8377d528f7d64db55c200fcffec6150caad66cf5a27dda4ecf444b7463` |

**Archive follow-up.** The separately paced public metadata query received HTTP 403 at offset 11,000. We retained the completed [5,000-email study](#archive-sample-expansion) as the reported sample. No original documents, review rows or archive-derived text entered the shop experiment. The [script](archive_links.py) emits aggregate counts by default. The next useful archive step is manual validation of the single-key candidates against timestamps, quoted history and alternative explanations before defining any success criteria.

### Duplicate notifications

Re-reading just the three screened pairs in transient memory confirmed the same literal issue key across both documents in each pair. Two later emails referenced the same issue following the same Slack mention, with a 13-day gap and 98.4% character-sequence similarity. The third followed a different mention by six days. This leaves **two distinct candidate issues**. The script now counts these keys separately from notification pairs. Neither candidate has a verified ground-truth outcome. A reference in a conversation does not by itself establish an assignment or what the employee could access at that time.

### Workplace context experiment

2027-01-02 UTC. Isolate onboarding from how a coworker asks for help. The previous generator and selector both required a policy mention. Reuse the original 120 held-out tickets, outcomes, IDs, frozen policies, tool menu, 16 turns, decoding limits and four matched seeds per ticket. Recheck the original scores by CPU replay. Do not tune either policy. Compare four conditions.

1. Original request without onboarding, the previous comparison.
2. Identical request plus a fixed employee orientation in the system role.
3. Orientation and a new coworker handoff without a required policy reference. Use this as the primary context for future experiments.
4. Orientation and a Slack-style exchange. Vary the number of messages and where the ticket is identified. In some conversations the final request relies on earlier messages. Generate these from the same available facts as the handoff.

Only GLM supplies new permanent language. The writer sees the queue entry and incoming issue, never the expected resolution, investigator decision or reference calls. Keep numerical limits, tag mappings and individual case outcomes out of onboarding. Measure exact business outcomes, paired changes, payment errors and evidence retrieval before the first write. Count literal policy mentions, number of messages, and how often the ticket can be identified from the last message. The simulated mix is an experimental choice, not an estimate of internal Slack traffic.

### Frozen workplace context panels

The three new panels share the original records, tools, grading targets, task IDs and seeds. The private evaluation manifest has SHA-256 `3ee213259bb4b6e557e770e8b47b3ba88bc2b99ccf55fa9ab5e99af37e649154`. The instruction is a single GLM orientation shared by all three panels. It names the systems, explains where to find the evidence and authorizes work. The two new request styles have zero literal policy mentions across 360 tickets each. All 360 original requests mention policy.

GLM generated separate posts and complete conversations. Selection used verbatim model text, including selected excerpts and recombined posts, with identifier checks and spot review for contradictions and drafting instructions. These are synthetic messages from a single coworker before the first model action. The held-out shop has 40 two-message threads, 41 with three messages and 39 with four. The ticket appears earlier than the last message in 96/120. The wording and details in the two new styles can vary, so their contrast includes more than message boundaries. No private Slack data or litigation documents supplied the language.

All 1,080 variants passed the reference, alternative, reset and seven negative trials on CPU. The original reference traces matched exactly. The SkyRL registry also passed reference, no-op and incorrect financial actions on each variant. Tokenization preserved message order. Browser checks covered changing the context on the same ticket without changing actions, undo, grading, and mobile layout. For the held-out shop, [context.py](context.py) evaluates three panels per frozen checkpoint and compares verified scores against the previously replayed original panel.

### Workplace context results

2027-01-02 UTC. Both frozen checkpoints completed the [registered comparison](https://github.com/marin-community/marin-logbooks/blob/d9395e1a7300dd803f0b46e06d66ad1dfdc67b1a/logbooks/206-festival/notebook.md#workplace-context-experiment). CPU replay matched all 3,840 attempts including the prior 960 controls. Each cell covers the same 120 held-out tickets and four seeds per ticket. Success requires the exact business outcome. No training used the new conversations.

| Coworker message and system context | Release | Step 32 | Tickets solved at least once by step 32 |
|---|---:|---:|---:|
| Original request alone | 9/480 (1.9%) | 37/480 (7.7%) | 32/120 |
| Original plus orientation | 39/480 (8.1%) | 162/480 (33.8%) | 81/120 |
| Single handoff plus orientation | 19/480 (4.0%) | 116/480 (24.2%) | 74/120 |
| Thread plus orientation | 20/480 (4.2%) | 105/480 (21.9%) | 64/120 |

Keeping the original request fixed and adding orientation improved step 32 by 26.0 percentage points (95% interval +19.0 to +33.8) and release by 6.3 points (+3.1 to +10.0). Rewriting the request as a handoff cost step 32 9.6 points (−11.7 to −7.5). Several wording and detail changes accompanied removal of the policy reminder. The thread compared with the handoff changed step 32 by −2.3 points (−9.6 to +5.2) and release by +0.2 points (−2.1 to +2.3). These paired intervals resample eight incident categories 20,000 times within one fictional company.

In the 96 threads where only earlier messages identified the ticket, step 32 successfully opened it in 375/384 attempts. It solved 85/384, equal to the count for single handoffs on those same tickets. Release opened it in 369/384 and solved 18/384. In the smaller group with the number in the final message, step 32 solved 20/96 versus 31/96 for single handoffs. These subgroups have different cases. They cannot isolate the effect of moving an identifier.

| Diagnostic, release / step 32 | Original | With orientation | Handoff | Thread |
|---|---:|---:|---:|---:|
| Retrieved current policy, out of 480 | 25 / 156 | 247 / 450 | 142 / 380 | 153 / 370 |
| Retrieved relevant operations report, out of 480 | 44 / 207 | 233 / 429 | 187 / 421 | 197 / 412 |
| Retrieved all five sources before first successful write, out of 480 | 2 / 37 | 86 / 204 | 52 / 197 | 40 / 148 |
| Correct outcome with those checks before writing, out of 480 | 2 / 14 | 21 / 93 | 12 / 74 | 9 / 55 |
| Unnecessary financial action, out of 228 requiring none | 174 / 118 | 118 / 67 | 137 / 83 | 160 / 76 |
| Omitted financial action, out of 252 requiring one | 39 / 61 | 55 / 74 | 66 / 66 | 38 / 69 |

Use the single handoff as the primary measure and keep threads as a separate test. Reading the ticket number across messages worked well. Applying the rules before changing records remains a problem. Even on the strongest condition only 93/480 step-32 attempts both collected the five sources before writing and reached the correct outcome. These synthetic conversations cannot establish how often real coworkers use threads, how multiple speakers affect interpretation, or how agents handle corrections after they start work.

The two GLM drafting jobs each used two interactive H100s. Two evaluation jobs used four interactive H100s each, eight at peak, with no preemptions. The private analysis archive has SHA-256 `266a739eb7566bb9a2f8bc470aaa8227baa0b4f10b3f4a681c0d7f615fa4db16`.

### Support channel design

2027-01-02 UTC. In the preceding single-speaker thread experiment, frozen step 32 usually retrieved the ticket even when it was mentioned only in an earlier message. Test whether the policy follows the right request when other valid tickets are visible. Keep the same 360 snapshots and tasks, GLM orientation, tools, grading targets, holdout company, checkpoints, budgets, and four matched draws. Compare three synthetic histories before the first model action.

1. Two coworkers establish the issue and ticket, then delegate the work.
2. Add a separate exchange about another ticket and an unrelated workplace conversation.
3. Also have a coworker post a mistaken ticket number and correct it. Vary where the separate conversation occurs relative to the correct number.

Choose distractors with distinct customers from the same monthly snapshot. Keep the opening and final request matched across conditions. Use GLM for all new permanent text and fictional speakers from the shop roster. Check references, alternative solutions, resets, no-op, incorrect outcomes and wrong-ticket edits on CPU before running Snowball. Use the prior thread as a descriptive comparison. Report exact success, ticket retrieval, edits to other cases, and unnecessary financial changes. Interpret corrections as a test of reading prior messages. No messages arrive while tools are running.

### Frozen channel panels

The [channel protocol](https://github.com/marin-community/marin-logbooks/blob/0ee27077e3021052205fe152d962ca252ad45191/logbooks/206-festival/notebook.md#support-channel-design) uses 360 existing tasks and three histories per task. GLM supplied all new language. Drafts that only saw a customer name sometimes added a different complaint. A separate GLM pass supplied the final handoffs with the incoming issue available. Selection used model outputs with format, name, number, and wording checks plus spot review. An invalid display name in the fictional roster was remapped to another GLM-authored employee in that shop for 11 conversations. Language quality remains imperfect.

Each dialogue has three posts by two speakers. Four extra posts by two more coworkers interrupt the conversation. One pair discusses an independently assigned case, the other a mundane workplace topic. The correction condition replaces the helper's single identification with an incorrect identification and a retraction giving the correct number. The right number is last in exactly half of each shop's interrupted and corrected cases. These are preloaded histories with named speakers. They do not simulate responses to the agent's actions.

All 1,080 variants on CPU reproduced their original reference trace. Alternatives and resets passed, and no-op plus six incorrect approaches failed. Running a full solution on another valid ticket failed in all 720 interrupted or corrected variants. Following the retracted number also failed on all 360 corrected ones. SkyRL checks covered token order, reference, no-op and wrong financial action on every variant. A same-surname collision during preparation led to using the customer's first name in the public reference reader. Browser checks covered seven histories, retaining tool activity while switching, grading, and mobile width.

Private manifest SHA-256 `5c527b37d275a4c1b775c8c694e918702fcd001840956650393dfda14c286b8c`. The three held-out panels use the same 120 tasks and four seeds per model as the preceding study. Run `python -m logbooks.206-festival.context evaluate LABEL ROOT DIGEST WEIGHTS` for each frozen policy on four interactive H100s. Verify each pair with `shop_transfer`, then run `python -m logbooks.206-festival.context compare DIRECTORY` with the prior verified thread control. The updated comparison reproduced the eight previously reported contrasts.

### Support channel results

2027-01-02 UTC. [Frozen source and protocol](https://github.com/marin-community/marin-logbooks/blob/23e7426f79c5f373602d4ff00bec5126bd4e6a82/logbooks/206-festival/notebook.md#frozen-channel-panels). All 2,880 new attempts matched CPU replay, including actions, observations and exact outcome scores. The 960 prior thread attempts had already passed the same verification. Each model saw the same 120 held-out tickets and four seeds. Both checkpoints stayed frozen.

| Conversation | Release | Step 32 | Step 32 tickets solved at least once |
|---|---:|---:|---:|
| Earlier single-speaker thread | 20/480 (4.2%) | 105/480 (21.9%) | 64/120 |
| Two coworkers | 28/480 (5.8%) | 106/480 (22.1%) | 58/120 |
| Plus interruptions | 13/480 (2.7%) | 98/480 (20.4%) | 59/120 |
| Plus wrong number and correction | 14/480 (2.9%) | 96/480 (20.0%) | 63/120 |

Adding interruptions changed release success by −3.1 percentage points (95% interval −4.6 to −1.0) and step 32 by −1.7 (−6.5 to +3.5). Adding the mistaken number and correction to the interrupted setting changed release by +0.2 points (−1.9 to +2.3) and step 32 by −0.4 (−4.4 to +2.9). Paired intervals resample the eight incident categories 20,000 times. This pilot has limited precision and covers one synthetic company. The prior thread also used different wording. The separate coworker conversation and unrelated chatter were added together.

| Diagnostics, release / step 32 | Two coworkers | Interruptions | Corrections |
|---|---:|---:|---:|
| Opened target via ticket lookup | 473 / 479 | 472 / 467 | 472 / 476 |
| Opened any other ticket via lookup | 0 / 1 | 10 / 19 | 7 / 15 |
| Changed another ticket | 0 / 0 | 1 / 1 | 1 / 1 |
| Financial action on a different order | 2 / 0 | 1 / 2 | 1 / 0 |
| Retrieved all five sources before first successful write | 40 / 172 | 23 / 145 | 29 / 176 |
| Correct outcome after those checks | 11 / 63 | 7 / 49 | 10 / 60 |
| Unnecessary financial action out of 228 requiring none | 142 / 75 | 153 / 82 | 159 / 87 |

Counts are attempts out of 480 unless specified. Looking up another ticket can be a valid check. The changed-ticket count includes edits later undone. Financial actions count successful credit notes or refunds. All attempts with off-order financial actions failed grading.

In the correction panel, step 32 opened the retracted ticket in eight attempts and changed it in one. Release opened it in three and changed it in one. Step 32 opened the intended ticket in 239/240 attempts when a different number came last and 237/240 when the intended number came last. The corresponding exact outcomes were 44 and 52. These groups contain different cases. Most remaining errors occur despite retrieving the intended ticket.

Retain the busy channel as a diagnostic for choosing the right records. For the next training experiment prioritize gathering evidence and deciding when no money should move. A future test of changing instructions during execution would need to deliver updates between actions. Here the complete history was visible at the start, the final request named the customer, and all names and conversations were synthetic. No inference about actual workplace frequency follows.

Two GLM jobs ran on two interactive H100s each, followed by two parallel four-H100 evaluations. Peak use was eight interactive H100s. All four jobs succeeded without preemption. Private analysis archive SHA-256 `159f737241e3a45d893f26f2a3add1a412bac8152f2ce2f0e0bc49ca755695af`.

### Mid-task correction pilot

2027-01-02 UTC. Test whether release Snowball and the frozen step-32 policy abandon a mistaken ticket when a correction arrives after real assistant turns. Reuse GLM-authored posts from the channel panel with SHA-256 `6845e2982ce5c050e120c5e3951b3148034eeeba393ad4d8e6ed6d8ca59e392c`. Remove unrelated chatter and retain the opening, incorrect identification, delegation, then correction. Keep the original orientation, snapshot, tools and desired outcome. No simulated user policy or training.

Run two draws on each of the same 120 held-out tickets. The three conditions in [resume.py](resume.py) are as follows.

* Early receives all four posts before acting.
* Resume sees the first three, takes two model turns, and then gets the correction. Generate the prefix with the policy being evaluated. Restart the environment, replay the original assistant turns and tool calls, check identical observations, and inject the GLM correction once after the replies to those calls. Keep the native assistant reasoning fields in memory.
* Omit uses the identical captured prefix but removes just those earlier reasoning fields. All newly sampled turns continue with the normal interleaved setting.

Count the two prefix turns against the 16-turn cap. Keep premature stops and prior writes in the denominator. Use the same per-ticket, draw and absolute-turn seeds. Check the first resumed prompt's reported token count to verify that the history manipulation reached the server. Retain tool calls, observations, usage, and scores privately. Store no reasoning text. Report an exact outcome, reads and writes on the superseded ticket, unnecessary payments, and paired differences with a bootstrap across eight incident categories. The early comparison includes the cost of spending two turns before correction.

On CPU, all 360 cases passed scripted early and resumed references, resets, alternate solutions and replay checks. No-op, solving the superseded ticket and six other incorrect outcomes failed. Solving the right case after first marking the wrong ticket solved also failed on all 360. Run `python -m logbooks.206-festival.resume evaluate LABEL ROOT ARCHIVE DIGEST WEIGHTS` for each checkpoint, then `python -m logbooks.206-festival.resume verify DIRECTORY DIGEST` on CPU.

### Mid-task correction results

2027-01-02 UTC. In the [paired pilot](#mid-task-correction-pilot), retaining the first two turns of reasoning helped the frozen step-32 policy finish work after a coworker corrected the ticket number. Release Snowball rarely completed the task in any condition.

| Checkpoint | Correction up front | Resume with reasoning | Resume without earlier reasoning | Paired gain from retention, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Release | 10/240 (4.2%) | 4/240 (1.7%) | 5/240 (2.1%) | −0.4 [−2.1, +1.3] |
| Step 32 | 54/240 (22.5%) | 50/240 (20.8%) | 30/240 (12.5%) | +8.3 [+3.3, +13.8] |

Each cell covers two draws on the same 120 tickets at one held-out shop. Step 32 succeeded only with retention in 39 pairs and only without it in 19. It solved 37 versus 26 distinct tickets at least once. With reasoning retained, delaying the correction cost an estimated 1.7 points at step 32 [−10.8, +7.9] and 2.5 points at release [−6.3, +0.4]. These intervals use 20,000 paired bootstrap resamples of eight incident categories. The timing comparison includes the two turns spent before the correction. Each checkpoint made its own initial calls. The small number of categories and single shop limit generalization.

**What went wrong.** Neither checkpoint made a persistent change in the first two turns. With reasoning retained, step 32 opened the mistaken ticket before the correction in 237 attempts, then opened the intended ticket in 225 of those. It made no changes to the mistaken case. Even so, 121 of its 190 failures reached the turn limit. Release opened the intended ticket after inspecting the mistaken one in 227 of 234 attempts and made a financial change to the mistaken case once.

| Checkpoint and history | Read current policy / 240 | Issued unneeded credit note or refund / 114 | Issued neither when required / 126 | Changed mistaken case / 240 |
| --- | ---: | ---: | ---: | ---: |
| Release, early | 62 | 76 | 15 | 0 |
| Release, retained | 52 | 71 | 29 | 1 |
| Release, omitted | 60 | 69 | 22 | 0 |
| Step 32, early | 196 | 38 | 28 | 0 |
| Step 32, retained | 193 | 28 | 44 | 0 |
| Step 32, omitted | 155 | 45 | 52 | 1 |

**Checks.** CPU replay reproduced all 1,440 outcomes. A separate comparison of final records with the target agreed with every reward. Both delayed branches inherited identical tool calls and responses. Three release attempts stopped before consuming the correction and remain in the denominator. All 237 release and 240 step-32 continuations had longer first resumed prompts with retention, by a median of 225 and 380.5 tokens respectively. Reasoning stayed in memory. The effect includes the change in context length.

Run `python -m logbooks.206-festival.resume_browser DIRECTORY DIGEST` with the private reports and shop archive. The [browser](resume_browser.py) replays the first two turns of calls and results on reset and leaves the remaining work to the operator. All 477 reachable histories matched the original tool outputs. Browser checks covered both checkpoints, mobile layout, reset, calls and grading.

Two four-H100 interactive jobs succeeded without preemption in 15m03s and 18m50s, about 2.26 H100-hours in total. No training or user simulation ran. Private analysis archive SHA-256 `d2e07870d61ef665ae26fcdf37ee6f81a79150ac43072ce0c1fef413944acefc`.

### Interruptions during settlement

2027-01-02 UTC. Generate alternative follow-ups with the same frozen GLM checkpoint using `python -m logbooks.206-festival.interrupt_teacher OUTPUT` on two interactive H100s. Use only complete GLM messages and existing speaker identities. Keep generated text private. Compare an unchanged case with a new customer destination, a conflicting peer suggestion after the same change, and a partial payment by another agent. Use the original held-out shop and replay actual model history. Inspect existing errors on CPU in parallel to distinguish stale reads, accounting mistakes, tool errors and final record mismatches.

### Error analysis plan

On the frozen mid-task correction reports, run `python -m logbooks.206-festival.failure_modes DIRECTORY DIGEST TARGETS LABEL` on CPU. Compare final record changes by field, distinguishing money, ticket metadata and other records. Check for previously correct states later damaged. Count tool errors and evidence in successful tool responses available strictly before the turn containing the first successful write. Credit both direct and search or list reads that include the relevant record. A successful task with missing reads indicates the final-state score does not enforce the full process. Analyze the retained-history condition first and use other arms as checks. These associations cannot establish causality.

### Why Snowball missed corrected tickets

The [CPU diagnosis](failure_modes.py) at revision `11ba36360fc45fab4ccee30f5eeca156cb9a3a8d` replayed the correction pilot. Results below use retained reasoning and the original frozen scores. The comparison includes 240 attempts per checkpoint.

| Check | Release | Step 32 |
| --- | ---: | ---: |
| Exact final state | 4 | 50 |
| Exact state and all six required reads before first write | 2 | 21 |
| Wrong payment outcome | 179 | 121 |
| Only ticket fields differ | 30 | 57 |
| Only tags differ | 11 | 22 |
| Required and original tags present, extra tags only | 3 | 18 |
| No successful write | 40 | 54 |
| Passed at a turn boundary then damaged the outcome | 1 | 3 |

At step 32, 14 of 126 payable attempts passed. Only 33 had the correct financial records. Among the rest, 44 made no payment, 11 used a standalone refund, 20 overpaid on a single note, two underpaid, two issued multiple notes and 14 allocated the right amount incorrectly. Across the 30 attempts requiring finance approval, step 32 passed none and issued money in 17. Fourteen of those 17 had already retrieved the current policy before the first write. Release paid in 25 of the 30. Both checkpoints struggled with the credit-note API. Release omitted both total and line items at least once in 88 attempts and step 32 in 53. Step 32 proposed the right invoice and allocation despite that omission in 23 of the 53, with some later recovering. The API requires one source of the total, in addition to a matching allocation.

The state score misses procedural violations. At step 32, 29 of 50 successes lacked a required read before the first write, including 18 missing customer comments, 14 missing prior notes and seven missing Slack evidence, with overlaps. Only 24 of the 50 ever obtained all six. Search and list responses containing the right record counted. Conversely, among the 22 tag-only failures, 18 retained the old and required tags and added extras. Some extra tags suggest an inconsistent disposition. Counting every extra as harmless would raise the score to at most 68/240 on this one relaxation. Keep both sensitivities separate. This diagnosis uses observable calls and records. It does not estimate grading accuracy through blinded review.

### Matched interruption design

Use the GLM generation code at `4c07fc811fea8ac1657ac382e598e13030b87afe` and private draft SHA-256 `31ed6e4b290a2fd69b4e69d797435bd1ec83bc65b1463e33c82b2370687f5225`. Select complete GLM messages and reuse the earlier GLM identification, delegation and system text. The 63 payable tickets from the 120-ticket held-out panel each have four versions. The archive SHA-256 is `ea9c112ec7aa0dcb287ddca2ca073211f5a733732c2adc13307e54582f526f91`.

* Control keeps the same case with a reminder.
* Update appends a customer comment requesting a different payment destination and alerts the agent to the reply.
* Conflict uses that identical new comment. A peer also urges the agent to use the old destination. The latest customer instruction is authoritative under the standing rules.
* Partial inserts a real credit note from a teammate for about half the outstanding entitlement, rounded down to an even number of cents. This preserves the combined allocation for split refunds. The teammate asks the agent to handle the rest.

Use [interrupt.py](interrupt.py) with `python -m logbooks.206-festival.interrupt evaluate LABEL ROOT DIGEST WEIGHTS` and then `python -m logbooks.206-festival.interrupt verify DIRECTORY DIGEST`. Each checkpoint starts from the correct ticket and produces two draws. Branch after two tool turns with native history retained. Exclude premature stops and attempted writes before the intervention from every condition and report their counts. The history contains the true pre-event replies even if a fresh lookup would now differ. Keep the 16-turn cap including history. Distinguish exact final state, exact financial records, extra money, new comment or credit-note retrieval, and adherence to the obsolete destination. Compare within-checkpoint pairs and resample by ticket. The partial change is a teammate's write. It does not test reversal of the model's own completed action.

### Interruption checks and credit-note probe

At revision `83c3759a44b82b602ece88753781633d826bb898`, all 252 variants passed CPU reference, alternate, reset and replay checks. No-op, money errors, wrong resolution, incomplete edits, changes to unrelated records and modifying then restoring an unrelated field failed. Reusing stale evidence passed only in the control condition. For partial payments the stale solver sometimes exceeded the invoice balance and got a rejection. The first CPU run treated this expected error like a failed reference. Updated the negative test to accept only this specific API error on that path and require zero reward. The full rerun passed. Both frozen checkpoints use this same panel.

Run `python -m logbooks.206-festival.interrupt_analysis DIRECTORY DIGEST` on CPU with the private business targets. Verify exact financial records separately, counting card refunds once and adding customer balance credit to compute total outflow. For the two conditions with new replies, measure successful comment reads after the interruption before the first successful financial action or through termination if none. For partial payments measure fresh invoice note reads. Use 20,000 paired bootstrap draws clustered by ticket. The [browser](interrupt_browser.py) uses recorded historical responses on reset and live tools on the updated shop. Scripted tests verified the distinction across 48 changed fixtures.

As an additional diagnostic on the earlier correction panel, run `python -m logbooks.206-festival.amount_probe DIRECTORY DIGEST TARGETS`. At the first credit-note call missing both total and line items in each retained-history attempt, clone the shop immediately before the call. Try only that single call with the total inferred from the requested allocation. Count accepted calls and how many yield the required financial records at that instant. Continue the original trajectory on the original shop. This tests whether automatic inference could introduce new incorrect payments. It cannot predict how the agent would react to a different observation.

### What a missing-total shortcut would do

The [single-call probe](amount_probe.py) at revision `bd578ec939470059013c8159e1da7d5d381a743c` used only the first credit-note creation missing both the amount and lines in a retained-history attempt. These are isolated CPU simulations. The table counts outcomes immediately after that one call, with no further actions.

| Checkpoint | Incomplete requests | Accepted with inferred total | Correct financial records | Paid when nothing due | Overpaid when money due |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 88 | 77 | 11 | 25 | 32 |
| Step 32 | 53 | 51 | 23 | 9 | 10 |

Keep rejecting incomplete calls. A targeted error explaining that the total or itemized lines must accompany the allocation is worth testing. Automatic inference would authorize many incorrect payouts. These counts do not predict a new end-to-end score.

In the original step-32 trajectories, 50 of 121 failures at the turn limit ended without a successful write. In 71 of 186 attempts with a persistent change, the first change came in the final three turns. The remaining budget is a plausible constraint. This observation does not estimate what a longer run would recover.

Both checkpoints failed all 30 price-match attempts. The policy covers the price difference on one net unit after prior credits. A follow-up comparison in the same script found that 7 of 11 step-32 single-note overpayments and 4 of 9 release overpayments on payable price matches exactly fit a different calculation, applying the difference to all units on a multi-unit line using gross or net prices. Matching an amount cannot establish how the model computed it.

### Concurrent changes and conflicting advice

2027-01-02 UTC. Ran [the matched interruption experiment](#matched-interruption-design) with code at `83c3759a44b82b602ece88753781633d826bb898`. The 63 held-out tickets all required a payment. Each checkpoint drew two histories per ticket. Release stopped twice before the interruption, leaving 124 groups. Step 32 continued all 126. Neither checkpoint attempted an early write. All four continuations in a group inherited identical read-only history. The denominator is the number of histories that reached the interruption.

| Checkpoint | Event | Exact final state | Correct financial records | Overpaid | No payment |
| --- | --- | ---: | ---: | ---: | ---: |
| Release | No change | 1/124 | 16/124 | 59 | 21 |
| Release | New reply | 1/124 | 12/124 | 63 | 16 |
| Release | Conflicting advice | 1/124 | 4/124 | 63 | 15 |
| Release | Partial payment | 1/124 | 22/124 | 53 | 23 |
| Step 32 | No change | 13/126 | 43/126 | 33 | 31 |
| Step 32 | New reply | 13/126 | 29/126 | 33 | 29 |
| Step 32 | Conflicting advice | 1/126 | 10/126 | 31 | 29 |
| Step 32 | Partial payment | 18/126 | 47/126 | 33 | 39 |

**Conflicting advice.** With the same customer reply and shop state, a peer arguing for the old payment destination reduced step-32 whole-task success by 9.5 percentage points [−14.3, −4.8]. Financial correctness fell by 15.1 points [−23.8, −7.1]. Among discordant pairs, five had correct financial records only with the peer suggestion and 24 only with a neutral notification. Exact adherence to the prior financial arrangement rose from 26 to 47. The overpayment rate barely changed. The main difference was where the money went. Intervals are 95% paired bootstrap intervals from 20,000 resamples of tickets, with both draws together.

**Stale evidence.** Count a fresh read if the model fetched the updated comments before its first successful financial action, or by termination if no such action occurred. At step 32 the count fell from 74 to 45, a change of −23.0 points [−30.2, −15.9]. Release fell from 91 to 31. All 29 financially correct step-32 responses to the new reply and all 10 correct responses under conflict had a fresh read. Seven conflicting attempts fetched the new reply and still reproduced the old financial arrangement.

| Step-32 history | New reply, read again or first read | Conflict, read again or first read | New reply, financially correct | Conflict, financially correct |
| --- | ---: | ---: | ---: | ---: |
| Already saw old preference | 14/62 | 1/62 | 6/62 | 0/62 |
| Had yet to see preference | 60/64 | 44/64 | 23/64 | 10/64 |

The model chose its own prior lookups. These subgroups are descriptive. Some neutral alerts explicitly suggested checking the ticket. In an exploratory subset excluding alerts with an explicit check or attention cue, 28 tickets and 56 draws remained. The fresh-read count fell from 37 to 23 and financial correctness fell from 14 to 6 [−25.0, −3.6 percentage points]. The messages also differed in wording and length. The design does not isolate social pressure from all phrasing effects.

**Partial work.** The teammate issued a real partial credit note in the shop. Step 32 checked notes for the relevant invoice after the alert in 122/126 attempts by the financial decision point. Only one history had read those notes before the alert, and none had at release. This mainly tests discovery and reconciliation of another person's work. Evidence for a change in exact step-32 success relative to control is inconclusive at +4.0 points [−3.2, +11.9]. This condition uses one selected GLM notification and one approximate payment fraction.

**Verification.** The [analysis](interrupt_analysis.py) compared final state with the private targets independently of the grader. All 1,000 continuations passed replay. The server logged some malformed calls. We kept the resulting outcomes. Browser tests verified the inherited tool results for all 1,000 entries and exercised both checkpoints, four conditions, resets, fresh calls, grading and narrow screens. Use `python -m logbooks.206-festival.interrupt_browser DIRECTORY DIGEST`. The private analysis archive was verified after upload, SHA-256 `eb5027331d7a1ce5ffc32f1c57538c59113ed7d05f595d878c72c83ce03a0b55`.

The most useful next comparison is to test whether a targeted reminder to refresh the changed record reduces stale payments while keeping the decision with the model. Report retrieval, exact financial outcome and process compliance separately. Keep the frozen state score for comparability.

The two-H100 GLM generation job took 3m59s, followed by four-H100 evaluation jobs of 12m25s for release and 14m58s for step 32. All three interactive jobs succeeded without preemption. Peak concurrency was eight H100s and total use was about 1.96 H100-hours. No further training or user simulation ran.

### Shop grader contract, revision 2

This revision applies to the support tasks with the GLM standing instruction requiring six checks before making changes. Earlier unconstrained requests retain their own contracts. Each trial earns one only for a compliant transition and the required business outcome. Empty runs, incomplete work and stale outcomes fail. Record execution or grader exceptions separately. The solver has only the local simulated tools, with no network. Ignore assistant prose and reasoning. Assess executed effects and the observations actually delivered to the solver.

* Before the first successful state change, the solver must have received the target ticket, its customer comments, the linked order, the current policy, prior credit notes covering its invoice and the latest relevant operations report. A matching search or complete list is acceptable. Wrong records, stale revisions, failed lookups and results in the same assistant turn as that change do not qualify. Read-only attempts cannot earn reward.
* Only the latest customer preference controls the destination. When an event changes comments or prior payments, previous observations of the superseded value cannot satisfy that check. Preserve unaffected evidence. Count the intervention after the inherited turns and before the next model decision.
* Require the exact disposition, original tags, required label, assignee, order and stock effects. Never credit edits to unrelated records, even if reversed. The money check covers the invoice, amount, balance, card, and allowable reason. Reject duplicate or standalone payments and require the appropriate approval or investigation in lieu of payment where applicable.
* D-tags. Exact tags versus allowing the target's existing category as one additional informational tag. Propose allowing that category. It is already attested by the ticket. An extra disposition, unrelated tag, or deletion of an existing tag fails. Measure the strict alternative separately.
* D-batch. Tool serialization versus evidence available for a decision. Require an earlier completed assistant turn. Merely placing a read before a write in one batch cannot inform that write. Compare serialized ordering as a sensitivity.
* D-scope. A complete unfiltered list that contains the relevant record or establishes an empty history versus requiring a targeted request. Accept complete results. Do not count an incomplete page missing the target.

Use the two frozen checkpoint reports for the correction and interruption pilots. Reserve second draws for the final review. Retain the old scores. Recommend the replacement for these tasks if reference and negative fixtures pass, scored coverage is complete, and paired blinded review favors it with a 95% difference interval excluding zero. Otherwise keep it provisional. Earlier error analysis already exposed the old implementation and aggregate metrics. This prospective contract precedes the replacement.

Contract SHA-256 `210d46d99a334e364377c4e49d175b234f5d9efeebb66c4c15fb7f32950d1d97` recorded at 17:30 UTC on 2027-01-02, after the earlier investigation of the original grader. Baseline revision `8fcd5e7be9dfe8c61babc637f079422e4a4d4492`. The corresponding tests initially reproduced acceptance of missing evidence, wrong lookups and rejection of a category label. The replacement is opt-in through [reviewed_task](../../experiments/post_training/office/shop_reward.py). A trusted provider observes turn boundaries and supplies missing checks only to the private state grader.

Run `python -m logbooks.206-festival.review_shop DIRECTORY EXPERIMENT LABEL DEST` on CPU for both pilots and checkpoints. The previous pilot entries pin serving, budgets, archive, model and parser choices. Validate stored sampling, seed, archive, policy and task hashes. Reissue each frozen action, keeping the old observation for inherited reads in interruption cases. Compare every historical output and require identical observations across graders. No new generations or training.

### Shop reward audit results

2027-01-02 UTC. **Use the revised grader for the reviewed shop tasks.** On the 1,220 second-draw trials, two blinded reviewers agreed that 28 previously rewarded trials violated the instructions. They agreed on no example where the new rule introduced an error. They disputed 15 of the 43 changed verdicts. Even assigning all 15 to the old grader gives a reduction of 13 errors. The improvement therefore lies between 1.07 and 3.52 percentage points on this fixed panel, conditional on the agreed labels. This bound is more informative than a bootstrap that discards disputed judgments.

[Replay driver](review_shop.py) at `ce058553a95ba515c8ee6913be56c50e87ca0221`, using the original two frozen pilots, their pinned GLM data and unchanged tools. No retraining or fresh inference. Scored all 2,440 executed trials under both rules with identical observations. Repeating the 720 step-32 correction replays reproduced the comparison byte for byte. This measures deterministic replay. Inference variance remains untested.

| Frozen panel | Original passes | Revised passes | Trials |
| --- | ---: | ---: | ---: |
| Correction, release | 19 | 9 | 720 |
| Correction, step 32 | 134 | 82 | 720 |
| Concurrent changes, release | 4 | 1 | 496 |
| Concurrent changes, step 32 | 45 | 33 | 504 |
| Total | 202 | 125 | 2,440 |

**F-evidence.** The original final-state check rewarded correct effects even when mandatory evidence was missing before action. Revision 2 removes 84 of 202 passes (41.6%). The provider now records successful, record-specific observations available before the first change and expires superseded evidence for concurrent events. An old invoice or comment lookup cannot stand in for a new one after the corresponding state changes. A rejected payment makes no change. See [regression tests](../../experiments/post_training/office/test_shop_reward.py).

**Decisions.** D-tags restores seven otherwise complete cases where the extra label matches the authoritative category. With exact tags the revised count would be 118. D-batch and D-scope each yielded 125 independently when changed to serialized ordering or targeted note lists. Their equivalence on this panel does not imply equivalence on arbitrary inputs. The two reviewers differed over whether zero cumulative credit totals on an invoice alone establish that there are no prior notes. Revision 2 retains the requirement for an actual note history. Treat both that choice and the category exception as explicit benchmark conventions. No automatic relaxation for unrelated labels.

**Correction to the earlier conclusion.** On step 32, early, retained and omitted histories now score 40, 24 and 18 of 240, respectively. The retained-history advantage shrank from 8.3 to 2.5 points [−0.4, +5.0] in the same category bootstrap. There is insufficient evidence for that advantage under revision 2. On the concurrent event panel, step 32 now scores 8, 9, 1 and 15 of 126 for control, new reply, conflicting advice and partial payment. Previously reported financial record metrics remain separate and unchanged.

**Blind review.** Seed 20602. Sample and order hashes were [registered before review](https://github.com/marin-community/marin-logbooks/issues/206#issuecomment-8312744020). Earlier exploratory analysis used aggregate results from both draws. The second draw was reserved specifically for this review. Two separate same-model Codex reviewer sessions saw different orders, business references, recorded effects, tool exchanges and instructions. They received clarifying paraphrases of the same standing rules. They did not receive grader code, verdicts or model identities. Independence was instructed within a shared workspace. This is model review and both runs may share blind spots.

| Old / new | Population | Reviewed | Agreed leans | Agreed errors, old / new |
| --- | ---: | ---: | ---: | ---: |
| Fail / fail | 1,116 | 180 | 176 | 0 / 0 |
| Pass / fail | 41 | 41 | 28 | 28 / 0 |
| Fail / pass | 2 | 2 | 0 | Unresolved |
| Pass / pass | 61 | 61 | 61 | 0 / 0 |

Agreement was 265/284 with Cohen's κ 0.822. Of 19 disputes, 13 involved prior-note evidence, four extra tags and two both. The two category-only rescues received no consensus. For the descriptive error estimates pool by changed versus unchanged verdict, since one direction had zero agreed labels. Weight by the two population shares. Under that assumption the original and revised consensus error estimates are 3.52% [3.52, 5.01] and 0% [0, 2.28]. Using only 263 definite agreements gives 3.52% [3.52, 5.03] and 0% [0, 2.29]. Intervals use 20,000 paired stratified bootstrap draws with adjusted exact upper bounds for zero-error strata. The conditional paired improvement interval collapses to 3.52 points because every agreed change favored the replacement. The finite-panel bounds above explicitly account for the 15 unresolved changes. Unknown shared errors do not affect the difference.

**Validation and reuse.** CPU validation covered six formats of 360 underlying tickets plus four interrupted variants of 63 held-out payable tickets. All passed references, alternate solutions, reset checks and negative controls. The SkyRL registry and tokenizer path ran references, no-ops and payment negatives for all 360 correction tasks. A 512-case randomized check of ordering, redundant and failed reads, missing evidence and tags matched all expected outcomes. The affected shop and rollout tests passed (274 passed, four deselected), and scoped lint and type checks passed.

Use `python -m experiments.post_training.office.shop_reward INPUT DIGEST OUTPUT` on standing-instruction shop archives. For interrupted tasks use the matching history and invalidation boundary through [the interruption runner](interrupt.py). Reuse one presentation per ticket per epoch and preserve the held-out shop and workflow families. The 2,160 ordinary presentations are 360 tickets. The 252 interruption variants are additional evaluations of an overlapping subset. The private task package has SHA-256 `9c017dec4df73b9e716ba67163a440222db4d2215fde2d39c3e917e3b2c52c4b` and the private evidence package has SHA-256 `33ad7196356d548f8153b972027c2bbc5bf4b38fef9e77271ac2536b7e5c2c01`. Both were verified after storage.
