---
title: Mochi structure closure
source_repository: marin-community/marin
task_issue: https://github.com/marin-community/marin-logbooks/issues/104
related_issues: ["https://github.com/marin-community/marin/issues/10079", "https://github.com/marin-community/marin/pull/10625"]
research_branch: codex/104-mochi-structure-closure
marin_base_revision: 672a9a15afc44cb64e0b2faad744bc28761ec1ad
archive_template_revision: bf8fc58b2562d8643292cacf99624daddae3e7bf
status: active
---

# Mochi structure closure

Determine whether Mochi-native verified repair (A) or plain RL with token-marker credit (B) improves closure without content or capability regressions. See [DESIGN.md](DESIGN.md). CPU rendering and bounded staging have succeeded; full-policy save/export and FTPO training remain gated.

## 2026-12-01 — design and evidence

The user requested a Mochi redo of marin#10079, INTERACTIVE on08a, at most256GB200 wide. Tracking issue104 is the public entry point; raw Mochi data/traces will remain private. Metadata-only inspection resolved the400407 initializer to cfc315a0dcd12d8be5eb0023c0693c435af98998. The model lacks an embedded chat template; mochi_assets.py/mochi_sft.py identify tokenizer-tools3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09 as training matched. Source .18 config and v6/scorer revisions are pinned in the design. No weights or datasets were downloaded to the Mac.

Current FTPO requires CP1/sequence1/unpacked batches and exact token-ID alternatives from local engines. A proposes PP24×DP4/EP4 policy96 plus5×16 BF16TP1 inference80,176total, with colocated frozen reference. PP48policy192+64inference is only a conditional256fallback. Neither layout is qualified yet for400407FTPO. The exact integrated runtime commit remains an open pre-submission gate.

Auditor review conditionally accepted the first design, requiring identical closure repeat counts/seeds at baseline and0/1/2, exact integrated runtime SHA before qualification, and a fresh storage reading plus peak checkpoint/export budget before training. V2 adopts all three; each arm has triplicate seeds42/43/44, own step0 comparison, and source-clustered uncertainty. Two arms' worst-case retained native+export footprint is provisionally20TiB, so17%free alone is insufficient proof on a500TiB quota. No protected deletions are authorized by this design.

The user directive adds B, plain RL with marker credit from10611/merged10625 (51f1873030b4e3df0b897f056911945cb7446e77). Main config now spells it reasoning_span.target=marker. The implementation handles malformed reasoning spans, not generic structural closing errors; unlocated markers fall back to rollout penalties. B is separate from FTPO, uses one-sample reward advantages with batch normalization, and calibrates p over.03/.10/.30 on a train-only gradient fixture before freezing it. A+B is not run: repair suffix substitution rejects auxiliary token channels, and FTPO finalization drops loop_advantages. Required compatibility changes are recorded rather than bypassed.

A/B share baseline, prompt draws, two-update schedule, rates, CP1layout, evals and gates, and run sequentially. No validation-driven magnitude selection is allowed. The design is sent to the coordinator and auditor before any submission.

## Decisions and remaining gates

- Approved scope: new structure-closure work only; old LR-study training stop remains.
- Accepted: coordinator A/B direction and auditor V2 review, with the calibration-receipt additions below.
- Pending: integrated runtime and scorer/rendering implementation; exact source/image/config pins; fresh collector and peak reservation; exact job registration.
- No measurements, qualification pass or efficacy claim yet. All tolerances are proposed and fixed before baseline measurement.

## 2026-12-01 — measured storage bounds, no submissions

Read-only metadata inventories measured400407HF=1,070,990,318,666bytes(.974060TiB),739MuonHnative25=4,316,150,039,498bytes(3.925516TiB),745native25=4,290,928,402,930bytes(3.902577TiB),and739HF25=1,070,983,205,769bytes(.974054TiB). No object bodies beyond small metadata were read, and no objects were modified/deleted. Dense inventories stay private locally; these are existing-artifact measurements, not empirical new-FTPO run peaks.

Conservative two-distinct-native+two-HF persistent footprint is9.799151TiB per arm before staging. The reported83.7TiB free has8.7TiB above the75TiB floor, or7.7TiB with the design buffer. Thus sequential arms alone are insufficient under that worst case. Proposed for a ruling: retain best/final model checkpoints as HF plus full optimizer/native state only at final,5.873636TiB persistent; this would leave1.826TiB for measured/qualified transients after the buffer. No policy change or deletion is implemented. Actual temporary peak, exact integrated runtime and storage admission remain open. The coordinator accepts A/B direction but requires safe sizing before any submission.

Fresh maintained collector reading21:17UTC gives83.3TiB free/16.7%, so current headroom is8.3TiB above floor,7.3TiB after buffer. The proposed one-native/two-HF policy would leave1.426TiB for transients; it remains unapproved and unmeasured for a new run. No submission follows this reading.

## 2026-12-01 — auditor calibration receipt additions

The auditor approved DESIGN v2 and requested two additions to the train-only marker calibration receipt. Require a non-degenerate 64-prompt fixture: nonzero task-reward standard deviation and nonzero eligible marker violations. Record both marker and task gradient norms, reward standard deviation, maximum marker violations in any single response, and p99 absolute per-token advantage after marker credit. Inspect per-response gradient contributions for domination by one runaway trajectory. These are receipt requirements, not measured results; calibration has not run.

Training/export remain held on the peak-footprint reservation and exact integrated runtime pin. The proposed smaller retention policy is unapproved. Retained A holdings must count against B admission; even the proposed5.874TiB per arm would not fit both arms in the current7.3TiB buffered headroom. No protected object was deleted and no structure-closure job was submitted.

## 2026-12-01 — storage ruling and runtime integration

Coordinator96dc76ad relayed user approval for HF-best/HF-final plus one native-final retention (5.873636TiB measured analogue per arm). After A finishes, copy its holdings to02a, verify count/size/hash inventory, then delete only those verified A objects from08a before B. This authorizes the new-arm archive, not protected legacy deletion. Coordinator60957625 separately assigned sweep cleanup to another worker;104needs no sweep checkpoint. Its400407 SFT initializer remains excluded. Fresh collector and real transient reservation remain required.

Integrated the relevant shared runtime fixes20642114c6 (pinned host cache) and342037afe4 (scheduler-pulled micro-batches) onto the672a main base, producingbed319c159 thenb367119e88. Focused CPU checks at low parallelism:13passed/1CUDA-only skipped. No GPU qualification or model run has occurred. A bounded real-writer synthetic staging probe is being prepared; it does not touch model checkpoints and does not claim a full-model peak. The current native writer streams remote shards and permits only one pending checkpoint; save completion and retention overlap still count against the reservation.

## 2026-12-01 — bounded staging submitted; renderer CPU behavior

Coordinator5c7f1756 registeredmochi-sc-staging-20261201-v1. Accepted18:48:33EST on exact8689fef602716f835cb7d5114ad0cb923377cddb, pinned image867,8CPU/64GiB/32GB/1800s INTERACTIVE08a, frozen SkyRLCPU extra. It reads no model/checkpoint and writes≤64MiB synthetic state. One-shot receipt is active/mochi-structure-closure/staging-receipt.json; the coordinator owns the terminal wake. No GPU run is submitted.

Prepared the regional native renderer from pinned v6 token-row semantics (59,094train/14,784validation cases;2,814/704 source tasks). All historical prompt/target IDs are discarded. New Mochi assistant-prefill tokens are stored in the private machine-free ClosureReplaySession contract so FTPO retains closure diagnostics. The generic text-grader conversion would not supply that contract. The current format shares Mochi's tool/reasoning delimiters; the tokenizer/template is explicitly pinned. Four CPU tests exercise real task replay and content-sensitive grading, including trailing whitespace; all pass. The first gate caught a missing explicit32768max-total-token limit, which was fixed before any render job. Full source-count/split audit and native-tokenizer regional rendering remain unexecuted.

## 2026-12-01 — in-region staging receipt

The registered staging job's remote receipt reports exact restore of two synthetic native checkpoints,8,388,608bytes peak staged per save under a4,194,304byte budget (one indivisible8MiB record),33,566,644total destination bytes across four objects, and487,190,528bytes process high-water RSS from a352,108,544byte import baseline. Receipt: s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/staging/2026.12.01.v1/receipt.json . It explicitly records full_model_transient_peak_measured=false. This establishes the real regional writer/reader path only, not a535B-model save/export budget.

The renderer is published at30f84ad8229740a298535a57c2b4b897c399bddf. Beyond the4offline replay/grading tests, a disposable CPU gate using the actual pinned Mochi tokenizer passed JSON trailing-whitespace/tool/reasoning prefix checks. Regional render rootmochi-sc-render-20261201-v1 has been requested for registration (8CPU/64GiB/32GB/60min,≤1GiB output), but is not submitted. GPU qualification, full-model peak, baseline measurements and train-only p calibration remain outstanding.


## 2026-12-01 — full-policy storage gate ready for submission

Coordinator registered `/benfeuer/mochi-sc-save-export-pp24-20261201-v1`: INTERACTIVE08a,96GB200 (24×4), at most6h and6TiB of outputs. The protected400407 input is read-only. Native construction/import succeeds on CPU and resolves a policy-only24-node allocation. Six focused cgroup/preservation tests and explicit-file lint pass. GPU backend imports run through the maintained frozen Megatron setup; they have not been exercised on the Mac.

This diagnostic warms a fresh MuonH optimizer with one zero-gradient update, saves complete native state, closes the training workers, then restores model state through the canonical checkpoint exporter. It records per-rank GPU peaks, kernel cgroup lifetime peaks, native/HF object bytes and rank-zero complete-HF local staging. Require10% GPU margin, host peak below90% of the declared813GiB limit, complete native size at least3.5TiB and total output at most6TiB. The exporter legitimately stages a complete roughly1TiB HF directory locally; the probe requests2TiB ephemeral disk per task. No input or legacy deletion is performed. Output reuse is refused.

Disk-backed sizing-state preservation is ported from the maintained long-loop implementation to avoid cloning model/optimizer/master snapshots into RAM. The storage probe itself disables training sizing: it does no forward/backward and cannot qualify FTPO, maximum-context training, serving parity or efficacy. Arm A remains blocked on those separate gates. A fresh collector and the15% floor plus1TiB reservation buffer are required before submission; an old17.5% sample is not treated as fresh evidence. The user-approved trimmed retention and verified A→02a archive plan remain in effect.


## 2026-12-01, 23:00 EST — storage probe submitted; FTPO sizing gap fixed forward

The registered save/export root was accepted at23:00:03.938EST on08a, source54b70435a1960e66f07533ccc036dd9eacc67f48,96GB200 INTERACTIVE. Iris confirms24/24 tasks running. Collector22:24EST reports136.62TiB free/27.32%; Coordinator directly authorized admission using this cleanup sample (36min old at submission, explicitly recorded as an exception to the planned30min recency). The6TiB output reservation leaves ample15%+1TiB headroom. No protected holdings were deleted by this lane.

Policy init and the zero-gradient optimizer warm each have96 passed rank receipts. Warmup's worst GPU margin is47.28699%; maximum kernel container peak199.78265GiB, maximum process peak46.63342GiB. These are interim initialization/warm measurements, not save/export or FTPO peaks. Save/export remains in flight; phase receipts are under the probe's export/measurements prefix.

A/B now build through an artifact main, with protected model and frozen validation adopted read-only, exactly44four-GPU nodes (176GPUs), three matched evaluation seeds42/43/44, two updates and explicit INTERACTIVE execution. Family-filtered training data must be frozen after the baseline; the current unfiltered render is only a construction input. B's numerical magnitude argument does not replace the required train-only calibration receipt. Neither arm was submitted.

Code inspection found the existing memory profile constructed only PPO payloads and omitted replay routes. It cannot exercise FTPO or enabled router replay as written. The forward fix adds a real synthetic FTPO boundary plus disjoint maximal repair span, with distinct balanced synthetic replay targets, and labels those routes as synthetic rather than captured. CPU tests execute the actual FTPO loss/backward and replay geometry/masking, alongside state-preservation regressions (6passed). This is a CPU behavior check; GPU FTPO capacity and captured-rollout numerical qualification remain open. Future runtime image is pinned to867; the running storage probe stays on its published54b source. No guard was disabled for training.


## 2026-12-01, 23:22 EST — export placement leak, v2 correction

The first save/export root failed after completing native save. Stored phase receipts show96/96 native-save ranks passed, with no missing ranks; slowest912.2176s, worst GPU margin47.28593%, maximum container lifetime peak227.38538GiB. Native output is4,290,925,531,138bytes (3.90257TiB). No HF-export phase receipt or exported object exists. Thus no save rank was stuck at the failure. The coordinator's error tail reports a180s Ray readiness wait; the preserved core-driver log records two CreatePlacementGroup requests and disconnect at04:22:25UTC.

The source allocates a96GPU implicit placement group for training. kill_actors() kills its actors but does not release that group. Constructing a second96GPU export group therefore waits against a gang already fully reserved by the first group. This is an export-placement lifecycle defect, not evidence that the535B save needs a longer ray.get timeout. Save and export calls themselves have no180s get deadline in this probe.

V2 owns one explicit policy placement reservation across both actor phases, reuses it for export and releases it on both success and error. Failure receipts now identify phase and exception. A real local-Ray one-CPU scarcity test runs sequential save/export actors in the same reservation, then proves the resource is available outside the scope; success and injected export failure both pass (2tests, sequential,8.9s). CPU construction/import and explicit-file lint remain required. Protected400407 is unchanged. The first diagnostic native checkpoint is retained while v2 completes; it is not a training input. Coordinator pre-registered `/benfeuer/mochi-sc-save-export-pp24-20261201-v2` with the same96GB200 INTERACTIVE/6h/6TiB bounds. A fresh collector is dispatched before retry admission.


## 2026-12-02 — full-policy save/export passes

V2 succeeded. The canonical exporter verified its HF output and all six measured phases have96passed rank receipts. Input400407 remains read-only. Native is4,290,925,531,138bytes (3.90257TiB); HF is1,070,983,205,770bytes (0.97405TiB); observed completed prefix inventory is5,366,066,250,727bytes (4.88046TiB), including logs. This is the measured end inventory, not a sampled billing history of in-flight multipart storage. Complete-HF local staging before publication is1,070,978,551,508bytes (0.97405TiB); local staging is separate from S3 holdings.

|Phase|Slowest rank seconds|Largest GPU reserved GiB|Worst GPU headroom|Maximum container lifetime peak GiB|
|---|---:|---:|---:|---:|
|export_init|17.43|12.63|78.19%|226.03|
|export_restore|182.53|19.63|74.39%|226.03|
|hf_export|3319.97|21.10|73.60%|719.48|
|native_save|899.83|69.53|47.29%|226.03|
|optimizer_warm|5.18|69.53|47.29%|199.51|
|policy_init|17.06|62.95|50.89%|46.86|

The native-save peak is226.03GiB. HF export raises kernel container peak to719.48GiB,88.50% of813GiB, passing the90% host gate with little spare margin. Process RSS is only16.77GiB in export, so the container high-water includes charges beyond process RSS (including file cache); it is not attributed wholly to a Python allocator. GPU and host maxima can belong to different ranks. HF export took55.33min; native save15.00min.

Receipts: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/save-export-pp24-20261201-v2/receipt.json`; phase files under `export/measurements/`; local-stage receipt `export/hf-local-staging.json`; verified model `exports/global_step_1/policy`. The diagnostic receipt explicitly says training_qualified=false.

Next proposed registered root is `/benfeuer/mochi-sc-qualify-pp24-20261202-v1`,176GB200 INTERACTIVE,8h timeout against a provisional2–4h initialization/sizing/two-update projection, and bounded diagnostic outputs. Before submission, CPU preflight must close the FTPO+R3 suffix-repair and raw-logprob frozen-probe incompatibilities, preserving sampled-prefix route validity rather than inventing routes for synthesized suffixes. Qualification uses a fixed train-only64-case fixture; no validation-based choice or Arm A efficacy inference.


## 2026-12-02 — FTPO qualification integration before allocation

The next artifact main uses stage=qualify, a fixed64-case uniform seed42 sample from the hash-pinned training parquet, and two passes over that same fixture for two optimizer updates. Its internal validation-loader fixture is also train-only, solely to feed the maintained frozen-token mismatch collector. Development validation is not read. The scope is qualification, not an efficacy arm; no checkpoint/HF save callbacks are registered. Persistent diagnostics are bounded at64GiB. The root is proposed as `/benfeuer/mochi-sc-qualify-pp24-20261202-v1`, INTERACTIVE176GPUs,8h (provisional2–4h runtime plus queue/compile margin), through the canonical artifact coordinator construction.

CPU preflight exposed two genuine integration incompatibilities. First, verified suffix repair rejected sampled router routes. The forward integration preserves captured routes only for unchanged emitted-prefix tokens; every injected/replaced suffix position receives the established all-zero native-routing sentinel. Captures for the first repaired token are conservatively discarded too, even though its preceding history can still agree. Other sampled-token shaping guards remain. Original rollouts are untouched. Real trainer collation with DP padding now repairs a learner response while preserving route-prefix identity and native suffix routing.

Second, the generic mismatch collector used objective-adapted response IDs and required processed probabilities. It now freezes sampled collation before FTPO suffix substitution. Its raw-probability contract is restricted to standalone FTPO at temperature1 with every sampler processor neutral and generation_config=vllm; non-neutral sampling and raw PPO remain refused. This is not a guard bypass: ordinary FTPO still requires raw top32, and the probe compares actual original sampled IDs across engine re-read/native/repeat/replay scoring. The learner repair branch and sampled scoring branch are separate and tested. Reference boundary scoring still runs through the real FTPO pipeline.

The actual cgroup-v2 helper is shared by save/export and trainer sizing, replacing the experiment-only copy. Sizing now refuses a container lifetime high-water over90% of its limit, including startup and disk-backed snapshot charges; unknown accounting remains fatal. It retains the10% GPU guard and the full32768/1024 unpacked FTPO/replay fixture. These synthetic balanced routes do not replace captured-rollout numerical analysis.

Focused CPU checks:18passed, including real trainer repair/probe branch isolation, route masking for shortened/extended repairs, non-neutral-probability rejection, fixture identity, cgroup namespaces, sizing gradients, state preservation and existing mismatch collection/archive behavior. Native recipe composition and direct Trainer import pass; artifact construction resolves44×4GPUs with export_hf=false. FullGPU qualification, the exact repeat-update numerical floor, selected-candidate identity analysis and calibration gradient ratios are not claimed by these CPU results; all must be reported from actual measurements or explicitly left open.


The final CPU-coordinator boundary check also caught asset constants importing the native SkyRL cloud package transitively. Those immutable constants now live in a dependency-free assets module; the root artifact graph imports and builds with native SkyRL/GPU packages explicitly unavailable. The separate native CPU environment still validates FTPO and mismatch semantics. No accelerator submission preceded this correction.


## 2026-12-02 — qualification CLI failure before GPU allocation

The first qualification CPU coordinator failed with exit2 before running the graph: Click interpreted StrEnum choices as enum member names FTPO/MARKER, while the canonical command passed lowercaseftpo (andqualify). Builder-only CPU checks missed this public parser behavior. No fixture ran and no GPU child was submitted. The fix passes explicit enum values to Click. A public CliRunner dry run using the exact lowercase protocol/version flags now passes, along with a real fixture I/O test sealing identical train-only probe parquet files. Five qualification tests pass after the fix. Retry root is `/benfeuer/mochi-sc-qualify-pp24-20261202-v2`, fresh artifact2026.12.02.2, same176GPU INTERACTIVE/8h diagnostic scope; no efficacy training.

## 2026-12-02 — complete qualification preflight

Qualification v2 failed in its CPU coordinator before submitting any GPU child. It sealed the fixed 64-row train-only fixture, then the maintained mismatch validator rejected the task-compendium wrapper. Qualification now uses the standard synchronous wrapper, which calls the same BasePPOExp driver and preserves the task-session data contract. The mismatch restriction remains in force.

Running the complete serialized launch through both native launch and driver validation also exposed stale restrictions: synthetic sizing still rejected the implemented FTPO and replay payloads, uniform advantages had an irrelevant group-baseline minimum, and driver validation forced processed probabilities over FTPO's required raw top-K. The supported sizing modes now match the tested implementation; uniform/reward estimators specify no group minimum; standalone FTPO retains raw probabilities under its existing temperature-one, neutral-sampling validation. Other probability, topology and memory guards remain unchanged.

The regression executes the actual artifact-to-YAML-to-native-driver path rather than only composing recipe fragments. It resolves synchronous training, 44 four-GPU nodes and raw logprobs. Eight qualification/cgroup tests pass, including public CLI parsing, real fixture I/O and the complete native boundary. Retry root is `/benfeuer/mochi-sc-qualify-pp24-20261202-v3`, fresh artifact version `2026.12.02.3`, with the same 176-GPU INTERACTIVE, eight-hour, no-checkpoint diagnostic scope. GPU qualification and the repeat-update numerical floor remain unmeasured.

## 2026-12-02, 01:53 EST — rack-placement blocker before GPU allocation

Qualification v3 passed native launch/driver validation but the regional backend rejected its 44-node gang before submission. The generic GB200 placement requires equal 10–16-node rack slices, and 44 does not divide across three racks. The existing role-locality mode is also unsuitable: it requires each whole policy inside one domain, while this policy spans 24 nodes. No GPU child was created and no topology guard was weakened.

A proposed 192-GPU layout retains the 96-GPU PP24/CP1/EP4 policy and adds a sixth 16-GPU TP1/BF16 inference engine. It changes rollout concurrency only; batch 64×1, optimizer and two-update objective are unchanged. The complete native driver and actual backend coscheduling construction pass for 48 nodes in three 16-node rack slices. This stays below the approved 256-GPU ceiling but differs from the explicit 176-GPU design, so the Coordinator has been asked to approve the geometry and root `/benfeuer/mochi-sc-qualify-pp24-20261202-v4`. No v4 submission or source recipe change has occurred pending that decision. Issue Status and comment 7337541332 record the blocker. Fresh 01:43 EST storage was 129.63 TiB / 25.93% free.

## 2026-12-02 — approved 192-GPU placement

Coordinator approved and registered `/benfeuer/mochi-sc-qualify-pp24-20261202-v4` at 192 GB200, INTERACTIVE, eight hours. Qualification and both A/B arms now use the same layout: 96 policy GPUs (PP24/CP1/EP4, TP1) plus six 16-GPU BF16/TP1 engines. Relative to the 176-GPU proposal, only rollout concurrency rises; objective, batch, samples, optimizer and updates are unchanged. The 48-node gang admits three 16-node rack slices. DESIGN records the operational difference.

The six qualification CPU tests pass, including exact submitted Click argv with --run, complete serialized native-driver validation, and actual backend coscheduling construction. Explicit-file lint passes. GPU memory, host memory, numerical and efficacy gates remain active and unmeasured by this change.

Qualification v4 was accepted at 02:00:55 EST, source `494aa2bebcd6d1698ac71a36d816a077f1b2129d`. Iris confirms the regional GPU child exists and is running, submitted 02:01:47 EST: `/benfeuer/mochi-sc-qualify-pp24-20261202-v4/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.4-a7489d863fbe`. Task 0 is PodInitializing with four GB200s, 813 GiB host and 2 TiB disk. This clears CPU launch construction only; actual sizing, numerics and update results remain pending. #104 comments 7337679784 and 7337703083 record submission and child confirmation. Coordinator was notified to wake this lane on terminal/progress events; no local poller was installed.

## 2026-12-02, 02:06 EST — bounded streamed loading before v5

Qualification v4 reached vLLM startup, then Ray's host-memory guard killed an engine actor before policy setup or any FTPO update. The Marin-hub child task-0 traceback reports 774.84/813 GiB (95.31%) on node 10.186.210.53; four EngineCore processes used 191.69, 192.29, 193.29 and 194.15 GiB. Task 0 failed; 47 siblings were co-scheduled failures. This was engine-startup host memory, not a CUDA OOM or an FTPO loss failure.

This matches the documented unlimited distributed RunAI buffer default in https://github.com/marin-community/marin/issues/11638. The entrypoint sets distributed=true when settings are omitted; pinned RunAI 0.16.1 then permits unlimited buffering. The pinned vLLM loader accepts finite memory_limit, concurrency and distributed fields. Qualification and A/B now explicitly reuse the established bounded NVL72 settings: distributed=false, concurrency4, memory_limit8GiB per worker. Four workers therefore have32GiB of configured streamer buffers per host; this is not a bound on total process or container memory. Ray's95% guard and our90% host/10% GPU qualification gates remain active. No host-limit raise or memory-monitor bypass was made.

The v4 engine config also reported cudagraph_mode=NONE despite enforce_eager=false. Compilation mode3 and FULL_AND_PIECEWISE CUDA graphs are now explicit, as required by the design. Actual capture and startup memory must be verified on the retry; CPU construction alone does not establish either.

Eight qualification CPU tests pass. New coverage calls the actual streamed-engine configuration/retry factory for the qualification and marker recipes, replaces only the external GPU allocation boundary, and verifies RunAI selection plus bounded loader and enabled compile/graph settings survive the entrypoint's defaults. Complete native driver/backend placement and exact Click --run argv remain covered. This CPU gate does not execute model loading or GPU compilation. Registered retry is `/benfeuer/mochi-sc-qualify-pp24-20261202-v5`, fresh version2026.12.02.5, unchanged192-GPU geometry, INTERACTIVE/eight hours/no checkpoints.

v5 accepted at 02:20:19 EST, source `52d621e461f5ea7ffb10e3d08ed58c4fbb64676a`. Iris confirms GPU child creation at 02:21:15 EST, pending on 08a: `/benfeuer/mochi-sc-qualify-pp24-20261202-v5/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.5-abcc45657078`. Fresh 02:17 EST collector reports121.73TiB/24.35% free, satisfying the64GiB diagnostic reservation plus1TiB buffer. Failure/fix is posted on#104 comment7338051272; actual startup host peak and CUDA capture remain unmeasured. Coordinator has the exact child for terminal/progress wakes.

## 2026-12-02, 02:35 EST — sampler reserve before v6

v5 passed engine startup with bounded loading, then failed in TrainingContext's PromptLoader constructor: the64-row dataset needs65 distinct prompt UIDs to fill its64-slot synchronous batch and retain one spare. The sampler guard remains unchanged. Qualification now uniformly samples72 train-only rows at the same recorded seed42. Its frozen mismatch panel stays64 prompts. Batch64×1 and max_steps2 are unchanged; the two batches can now cycle through the72-row pool rather than repeating an exactly64-row pool.

Ten qualification tests and lint pass. The added regression renders genuine closure TaskRolloutSpec rows into parquet, runs prepare_fixture, constructs the real SourceTaskDataset with tokenizer filtering, then calls TrainingContext.from_config. Only external Ray-buffer creation is replaced; dataset, sampler, admission/config and collation execute normally. The64-row case reproduces the exact needs65 rejection. The72-row case draws two full batches of64 distinct live UIDs and an available spare after each batch. The test confirms max_steps2 and batch64 explicitly. This is sampler preflight, not evidence of an optimizer update. Registered retry is `/benfeuer/mochi-sc-qualify-pp24-20261202-v6`, fresh artifact2026.12.02.6, same192-GPU INTERACTIVE/eight-hour scope.

v6 accepted at02:49:01EST, source `b1e981d782a942578e46dc4d1041df4bdc566e1b`. Iris confirms child creation at02:49:55EST, pending08a: `/benfeuer/mochi-sc-qualify-pp24-20261202-v6/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.6-a750b13394c2`. The48×4GB200 launch preserves INTERACTIVE/eight hours and the memory/probability guards. Fresh02:47EST storage cleared the reservation. Coordinator has the child for terminal/progress wakes; no optimizer update result is claimed.

## 2026-12-02, 03:07 EST — reference-provider offload configuration before v7

Full child task-0 logs from the Marin hub identify the fatal exception during policy/reference model initialization: MegatronRefWorkerBase.init_model → GrugModelProvider.provide raised "Grug checkpoint CPU offload requires full/uniform recomputation and pipeline parallelism" at03:07:18EST. Ray surfaced actor98480c50ae06af16e2a3defd31000000, PID17478 on10.186.210.173. Its logical global/PP rank is not in the preserved traceback or matching forwarded log rows; PID17478 on a different host is a different worker and is not used to infer the rank. The driver was still in build_models; no FTPO update was reached. Earlier config-parser retries and later Prometheus scrape noise were not the terminal exception.

The shared geometry accidentally put policy activation CPU offload on the frozen reference, whose transformer defaults have no recomputation. The recipe now applies that flag only to the policy, preserving its full/uniform recomputation and PP24; reference scoring remains forward-only without activation offload. Policy, objective, batch, optimizer, weights and topology are unchanged.

The existing provider compatibility check is factored into one CPU-safe function and reused by both launch validation and GrugModelProvider.provide. It also accounts for gradient_checkpointing=false clearing recomputation. No provider guard was removed. The regression passes the resolved qualification recipe, reproduces the old reference-offload conflict before GPU construction, and rejects clearing policy recomputation while keeping its offload enabled. Actual Megatron provider/model construction, CUDA allocation and forward/backward cannot run in this Mac CPU environment; v7 must exercise those GPU-only paths. CPU coverage is the same causal compatibility check, not a claim of GPU model execution.

Validation:11 qualification tests and115 existing launch-config tests passed locally at low parallelism. Explicit-file lint and syntax checks pass. Retry root `/benfeuer/mochi-sc-qualify-pp24-20261202-v7` is pre-registered; use fresh artifact2026.12.02.7 with the same192-GPU INTERACTIVE/eight-hour scope,72-row fixture,64 mismatch prompts and two batch64 updates.

v7 accepted03:21:00EST, source `9bb5d2889e11f7755015dbd228df37f1f87ebfbe`; GPU child confirmed running on08a, submitted03:21:49EST: `/benfeuer/mochi-sc-qualify-pp24-20261202-v7/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.7-a994f3a84c94`. #104 failure/fix comment7339303687 records the full causal traceback and CPU/GPU coverage limits. No FTPO or numerical PASS is claimed. Coordinator has the exact child for terminal/progress wakes.

## 2026-12-02, 03:52 EST — real sizing capacity verdict before v8

v7 completed engine startup and policy/reference construction, then ran the legal32768-token synthetic FTPO/replay forward/backward and first optimizer-sizing step. No real task rollout or real FTPO update1 occurred. The guard failed on policy rank45 (PID16642,10.186.210.177) at03:52:42EST: peak allocated99,622,439,424bytes, reserved109,601,357,824bytes, estimated free16,930,766,848 of197,890,015,232bytes (8.56%, below10%). Host peak441,343,934,464 of872,952,102,912bytes (~50.6%). The cold-optimizer pass returned, but the failing rank did not reach the separate warmed-optimizer pass. The stored rank45 receipt under `exports/trainer-sizing/rank-45.json` was verified with fsutil; Prometheus/NCCL errors after the guard were teardown effects.

Initial shared-reference setup left reference weights and allocator cache resident during policy-only sizing. The real batch-scoring path already offloads that shared reference before policy training. The runtime now waits for shared-reference weight offload and cache release after model setup, before entering sizing. Dedicated-reference layouts retain their residency. This changes startup memory lifecycle only:192-GPU geometry, objective, optimizer, batches and10%/90% guards are unchanged. The recovered GPU margin must be measured on v8; it is not inferred as a PASS from the CPU test.

128 CPU tests pass. The new actual model-setup regression uses actor-completion fakes at the Ray RPC boundary to verify that offload completes before cache release, policy stays resident, and a dedicated reference remains resident. CPU tests cannot measure CUDA memory or run actual FTPO kernels. DESIGN records the lifecycle. Pre-registered retry is `/benfeuer/mochi-sc-qualify-pp24-20261202-v8`, fresh artifact2026.12.02.8, INTERACTIVE/eight hours.

The remaining GPU-only checklist is posted on#104 comment7340298474: all-rank warmed max-context/captured-route capacity; initial policy→engine sync and real closure generation; frozen-token/reference/candidate-identity/repeat-update numerics; two real FTPO updates and post-update sync; then baseline/family filtering, matched efficacy evaluations and trained-arm handoffs. The isolated save/export mechanism has passed. Arm A and marker-gradient calibration have not started.

v8 accepted04:06:08EST, source `919593a9ca863a5714479a882c5e4508677d9ae1`; GPU child confirmed running on08a, submitted04:07:09EST: `/benfeuer/mochi-sc-qualify-pp24-20261202-v8/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.8-acae75606bb2`. Fresh04:02EST storage cleared the reservation. No recovered-margin or FTPO PASS is claimed.

Additional unresolved serving conformance: v7's initial engine repr still reports CUDAGraphMode.NONE despite serialized compilation mode3/FULL_AND_PIECEWISE and enforce_eager=false. The same explicit request is preserved in v8. Actual graph capture/replay must be demonstrated; initial configuration text is not a capture receipt. Coordinator has been alerted. Pinned vLLM source inspected at36cef9c0caf3: AsyncEngineArgs accepts the compilation dict; SkyRL's DP engine path calls create_engine_config on the controller before from_vllm_config. No intentional eager mode or acknowledgement was supplied. This remains a separate gate from the trainer-sizing residency fix; no new graph-related code change was made in v8.


## 2026-12-02, 04:30 EST — ShortConv graph override and mandatory capture evidence

The pinned vLLM runtime is `0.0.0.dev20261124+marin.36cef9c0caf3`. Its GrugMoeForCausalLMConfig.verify_and_update_config checks ShortConv before engine construction: PIECEWISE or FULL_AND_PIECEWISE requires `vllm::grug_moe_short_conv` in splitting_ops. Without it, the guard overwrites the requested graph mode with NONE. v8 forwarded the exact warning at09:10:11–21UTC. This is the missing split-operation list, not evidence of a DP/EP incompatibility or an intentional eager exception. Prior work in marin#11430 records the same ShortConv requirement.

A read-only CPU call inside the actual v8 container invoked that installed verifier with the same BF16/ShortConv model metadata. Missing operations resolved to NONE; the canonical three-operation list resolved to FULL_AND_PIECEWISE. The complete list is unified_attention_with_output, unified_kv_cache_update and grug_moe_short_conv, each under vllm::. A second regional CPU import confirmed both capture-counter APIs exist in this installed version; its fresh CPU process correctly reported zero captures. No model allocation, running config change or training occurred in these checks. This demonstrates the config correction only; GPU compilation, graph capture and replay remain unmeasured.

The shared qualification/A/B recipe now supplies those operations. Worker RPCs report each actual resolved mode, capture sizes, num_gpu_runner_capture_triggers and num_cudagraph_captured from the GPU process. Startup rejects disabled compilation, NONE, absent captures, missing workers or duplicate GPU identities before training. Qualification writes a small capture receipt. Arm training additionally requires that measured receipt and its exact SHA256 as an artifact dependency before GPU allocation; synthetic fixtures used in CPU tests are not admissible experiment evidence. All 96 serving workers are checked again at arm startup.

Focused CPU tests:19 passed, one optional installed-vLLM test skipped on the Mac; the installed verifier itself passed the regional CPU check above. Ruff, Black, headers and syntax checks pass. The required lint entrypoint also attempted workspace Pyrefly, which failed on missing dependencies in this unsynchronized worktree environment, including pydantic/fastapi/pyarrow; it did not produce a passing type-check result. No broad suite was rerun locally. The actual capture RPC and GPU counters remain GPU-only paths to exercise.

Proposed `/benfeuer/mochi-sc-cudagraph-ep16-20261202-v1` is a 16-GB200 INTERACTIVE, two-hour, read-only initializer probe with at most64MiB of receipts and a matched prompt decode. It has not been submitted and awaits Coordinator registration. v8 remains running on its immutable source; even a capacity PASS will not waive graph conformance. Arm A remains blocked.

## 2026-12-02, 04:38 EST — registered EP16 graph diagnostic

Coordinator approved `/benfeuer/mochi-sc-cudagraph-ep16-20261202-v1`: 16 GB200 on 08a, INTERACTIVE, at most two hours, read-only 400407 and no checkpoints. It uses the same artifact main with `--arm ftpo --stage graphs --version 2026.12.02.101 --run`. The generation-only native entrypoint constructs one TP1/PP1/DP16/EP16 engine across four four-GPU nodes, then evaluates one seeded train-only closure prompt. No learner or optimizer is allocated. It retains the production BF16, bounded RunAI loader, context, sampling and required ShortConv splitting operations. Actual capture counters on all 16 GPUs must pass before generation; the receipt is the prerequisite for subsequent arm allocation, and arm startup repeats the check across all 96 serving workers.

The Marin generation-plan adapter previously rejected this cross-host EP case, although the native role planner and engine factory support it. Its generation plan now uses the same one-GPU placement-atom accounting as the native planner for TP1/PP1 with EP=DP greater than node width. It still rejects non-vLLM backends and cross-host non-EP engines. The full serialized native driver preflight and exact submitted Click argv execute in CPU regressions for both generation and FTPO qualification; the generation footprint is exactly 16 GPUs and main_generate, with no HF export or save callbacks. CPU validation does not execute graph capture or decode.

Expanded focused selection: 86 passed, one installed-vLLM test skipped, and one failure in the macOS high-file-descriptor stderr test because `cp /dev/stderr` attempts unsupported fchmod/extended-attribute operations. The failing launcher function is byte-identical to the pre-change source, and neither its helper nor that test was modified by this work. The probe's construction, native launch and generation-placement tests passed. Ruff/Black/headers/syntax pass. Workspace type checking remains blocked by the previously recorded missing environment dependencies. Fresh collector46852619878 completed successfully; sample09:36UTC has quota549755813888000bytes and used417218503751097bytes, clearing the64MiB+1TiB reservation. The aggregate with running v8 is208 GPUs, within256. Actual GPU graph capture is still pending submission/results.

## 2026-12-02, 04:49 EST — graph v1 fails before model startup; v2 gate wiring

Graph v1 was accepted at04:39:34EST on published source92b03fdda7. Its16-GPU child `.../users-benfeuer-checkpoints-mochi-structure-closure-graphs-ftpo-2026.12.02.101-a6e8a36ec91a` was submitted04:40:40EST, then task0 failed after70.36seconds and three siblings were co-scheduled failures. No model loading, ShortConv compilation, graph capture or decode was reached. No Python model traceback exists: the shell's pre-Ray interconnect gate stopped startup with `missing_transport_evidence`. Hub/regional child-log queries return no rows at that stage; task diagnostics and all four preserved regional gate reports provide the actual cause.

Every one of16 ranks passed the collective benchmark with returncode0, NVLS rank count16 and at least15 MNNVL links. Allreduce bus bandwidth ranges436.12–437.84GB/s; alltoall409.34–432.39GB/s. The task command omitted `--gate-single-nvlink-domain`: it recognized only an explicit role topology, whereas this four-node generation job uses ordinary `nvlink.domain` coscheduling. Consequently the existing strict gate ignored its valid interhost NVLink evidence and demanded a NET/IB channel record. NCCL2.32.6 selected NVLS/MNNVL for these collectives.

The backend now shares the actual coscheduling derivation between submission and gate-command construction. Only a whole single NVLink domain enables the existing evidence path; sliced/multiple domains retain the network requirement. No transport parser, positive-evidence requirement, socket rejection or collective-failure guard was relaxed. Twelve focused CPU checks pass: full serialized launch to submission state to command for the four-node generation and48-node sliced qualification; nested submissions; existing NVLS/MNNVL, socket and failed-collective verdicts; exact Click argv. Lint and native-backend syntax pass. These checks cannot execute CUDA graphs.

Receipts: `s3://marin-us-east-08a/tmp/ttl=14d/skyrl/marin/users/benfeuer/mochi-structure-closure/runs/users/benfeuer/checkpoints/mochi-structure-closure/graphs-ftpo/2026.12.02.101/attempts/rendezvous/interconnect-gate/attempt-0/gate-results-task{0,1,2,3}.json`. Coordinator pre-registered `/benfeuer/mochi-sc-cudagraph-ep16-20261202-v2`, fresh artifact2026.12.02.102, same16-GPU INTERACTIVE/two-hour/no-checkpoint bounds. The192-GPU v8 remains unchanged and running. Arm A still requires an actual passing capture receipt plus the remaining qualification gates.

Graph v2 accepted04:50:17EST on source `2abe9b9376961a5606c48cdc6f5fa220e9f8ac7b`. Iris confirms the16-GPU child running on08a, submitted04:51:21EST: `/benfeuer/mochi-sc-cudagraph-ep16-20261202-v2/users-benfeuer-checkpoints-mochi-structure-closure-graphs-ftpo-2026.12.02.102-a604cfcef371`. Fresh04:36EST collector reports120.54TiB/24.11% free. The launch operator reran complete native preflight and asserted the single-domain gate flag before submitting. Source, plan, storage and single-attempt receipts are preserved in the external task directory. Capture receipt is expected at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/qualification/2026.12.02.102/cuda-graph-capture.json`; it is not yet a measured PASS. #104 comment7341556441 records the causal failure/fix, and the Coordinator owns the terminal wake.

## 2026-12-02, 05:08 EST — v8 warmed sizing passes; step-0 rollout concatenation fails

All96 stored rank receipts have both cold and warmed legal32,768-token FTPO/replay measurements with outcome=passed. Cold worst GPU headroom11.82178% (rank90), maximum reserved107.07031GiB, slowest738.50986seconds. Warmed worst headroom11.13403% (rank94), maximum reserved108.31055GiB, slowest36.92932seconds. Container lifetime peak613.22473/813GiB (rank3),75.43%, passes90%. These are balanced synthetic routes and optimizer warmup, not actual rollout updates or captured-route training qualification. Receipts are the96 `rank-*.json` objects under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/users/benfeuer/checkpoints/mochi-structure-closure/qualify-ftpo/2026.12.02.8/exports/trainer-sizing/`.

v8 progressed through initial policy→engine setup into64 real step-0 mismatch-probe requests. Admission recorded64 finished attempts over180.13seconds; finished does not mean successfully scored. Some calls timed out with AgentTimeoutError at the180-second model deadline. At04:43:19EST, MismatchProbeCallback.on_train_begin → ProbeCollector._generate → concatenate_trajectory_batches → normalize_trajectory_batches raised `ValueError: student-selected top-K evidence cannot be concatenated with missing rollout scores`. The train loop was at global_step0: no real update1, no frozen numerical bank or mismatch PASS. Later Gloo/engine-dead messages occurred during teardown. Hub child log key is the full v8 child plus `/0:0`, with the fatal at epoch1796204599713ms; query scope was04:10–05:10EST and the causal traceback was read in sequence order.

Concatenation now uses the existing invalid-top-K sentinel convention only for groups fully excluded from both loss and baseline, matching per-batch task projection. Successful IDs/scores remain exact, failed-row masks and exception types survive either completion order and repeated concatenation, and missing active or partially present evidence still raises. The train-only fixture extends model/turn/attempt deadlines to900/960/1,020seconds while retaining task definitions, tokenizer hashes, context and output caps. This prevents legal1,024-token answers at the observed4.7–5.3tokens/second from automatically exceeding180seconds. Source data is untouched; version9 has new fixture bytes and records the new deadline. Matching deadline preparation remains mandatory before the frozen baseline/A/B efficacy runs.

## 2026-12-02, 05:08 EST — actual CUDA capture and decode are sealed

Graph probe v2 root and child succeeded. Its receipt was written05:01:55EST and passes the actual hard-gate validator:16 unique GPU identities, compilation mode3 and FULL_AND_PIECEWISE on every worker, one capture trigger and3,678 captured graphs per worker. The registered capture sizes span1–128; vLLM version is0.0.0.dev20261124+marin.36cef9c0caf3 and model URI is the protected400407 input. SHA256 is `41db93ae11bf0ebe6bdb234c9873ff774fde9fa13ff06f8fc1f111eb96676295`, at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/qualification/2026.12.02.102/cuda-graph-capture.json`. This is measured GPU evidence, not the earlier CPU config proof. Hub logs show one real request finished with1,024 active sampled tokens in29.2783seconds. This timing is observational; it is not an isolated causal speedup measurement against v8.

Pre-registered qualification v9 will pin this receipt and SHA as an artifact prerequisite, repeat the per-worker capture gate on all96 serving workers, and include the v8 fixes. Twenty-six focused CPU tests pass, one installed-vLLM test is skipped locally; the real installed-runtime GPU receipt above supplies capture evidence. CPU coverage includes masked-failure concatenation, active-evidence rejection, fixture deadline/task/token preservation, exact CLI/native launch and actual graph dependency lowering. Lint/syntax pass. No numerical tolerance or memory gate was weakened, and Arm A remains unstarted.

v9 accepted05:12:51EST on source `35c3986f9edf2a0b81bb0ee4ccdc81c62204d5d5`, through the canonical artifact coordinator. Exact CLI includes the measured v2 receipt URI and SHA, so its CPU artifact gate runs before accelerator allocation. Native preflight, graph lowering and FTPO/frozen-probe validators passed. Fresh05:08EST collector46858003265 reports113.46TiB/22.69% free, clearing64GiB diagnostics plus1TiB buffer. At05:14EST the hub root is running; regional GPU child is not yet confirmed. #104 comment7342111606 contains the failure/fix and measured graph verdict. No actual FTPO update or numerical PASS is claimed.

## 2026-12-02, 05:17 EST — v9 CPU receipt-reader failure; no GPU allocation

The v9 root stopped at05:13:34EST in its graph-receipt artifact prerequisite, before any GPU child was submitted. Hub traceback: accept_graph_capture → StoragePath.open → s3fs session construction raised `TypeError: AioSession.__init__() got an unexpected keyword argument 'block_size'`. The reader's block_size argument was forwarded as a filesystem/session option by this wrapper. Earlier tests had validated a local copy of the receipt, so they did not exercise the actual S3 path. The measured v2 graph result is unchanged.

The receipt reader/writer now uses the canonical bucket-routed filesystem_for interface, with no unsupported file options. The read still requests at most1MiB+1byte, retains the size/SHA/content/worker checks, and uses the declared CoreWeave credential/endpoint routing rather than ambient generic S3 defaults. An actual operational CPU check read the exact regional receipt through this interface, passed the full validator, and produced the byte-identical7,204-byte accepted receipt. Eight graph-gate tests passed, one installed-vLLM test skipped; the new oversized-input regression preserves the bounded-read rejection. Lint passed. This is an I/O correction, not a change to graph or numerical qualification.

Next proposed root is `/benfeuer/mochi-sc-qualify-pp24-20261202-v10`, fresh artifact2026.12.02.10, identical192-GB200 INTERACTIVE/eight-hour/no-checkpoint scope. Its launch preflight must execute this actual routed S3 read before any submission. The name requires Coordinator registration; no unregistered retry is submitted. Arm A remains unstarted.

The v10 preflight on published source `48707ba910fb39ed8ed67bf2cfec20af53eba419` also passed a complete real S3→validator→S3 round-trip. Its accepted7,204-byte receipt is `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/qualification/2026.12.02.10/receipt-preflight/accepted.json`, with the same exact SHA256 as the measured v2 producer. Native artifact lowering, complete launch/driver and FTPO/frozen-probe validators pass. The operator and plan are prepared outside the repository. Coordinator registration/ACK was requested for the exact v10 root; no v10 job has been submitted.

## 2026-12-02, 05:26 EST — registered v10 and filesystem-factory regression

Coordinator pre-registered v10 and directed submission. The additional CPU regression executes the actual graph artifact's built configuration through the real declared-bucket factory, S3File and AioSession construction. Only object-store requests are replaced by an in-memory fake; dummy credentials and a loopback endpoint prevent external requests. It verifies source HEAD/read and accepted-receipt write without replacing the factory/session path that failed in v9. Nine graph-gate tests pass, one installed-vLLM test skips locally; lint passes. The runtime fix remains the published bucket-routed I/O correction, with no numerical, memory or capture-gate change. The launch operator also reruns the actual regional S3 receipt read as a preflight before submission.

v10 accepted05:27:48EST on source `af53b68ef435e0c1238dbe143568f8dd1717b888`, at the registered192-GB200 INTERACTIVE/eight-hour bounds. The actual cluster CPU graph-receipt prerequisite passed and wrote its7,204-byte accepted receipt at05:28:18EST: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/users/benfeuer/documents/mochi-structure-closure/cuda-graph-gate/2026.12.02.10/accepted.json` (ETag matches the sealed producer). The native launcher then submitted48 four-GPU replicas at05:28:40EST, child `/benfeuer/mochi-sc-qualify-pp24-20261202-v10/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.10-a016ba0f5d8e`. Thus the failing v9 CPU I/O path is demonstrably passed in the cluster environment; trainer/rollout qualification remains pending. Fresh05:08EST storage113.46TiB/22.69% cleared the reservation. No memory, numerical or graph gate was waived.


## 2026-12-02, 06:38 EST — v10 fails the warm GPU headroom gate

Manual regional job reconciliation found both v10 root and child failed.
The actual CPU graph-receipt prerequisite and serving startup passed. Cold
balanced synthetic32768-token FTPO sizing passed96/96. Warm sizing terminated
at06:01:17EST on rank94 before real rollout generation or FTPO update1.

The durable rank94 receipt is
`s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/users/benfeuer/checkpoints/mochi-structure-closure/qualify-ftpo/2026.12.02.10/exports/trainer-sizing/rank-94.json`.
Cold reserved104.193GiB/allocated88.591GiB, effective headroom24.637GiB;
warm reserved116.922GiB/allocated94.628GiB, effective headroom11.907GiB of
184.299GiB (6.46%, below10%). Warm update took36.335seconds. Host peak433.591GiB
against813GiB was not the failure. The22.29GiB reserved-minus-allocated gap is a
candidate allocator effect, not proof of the cause; external process usage is
also included in effective headroom. No capacity/numerical gate is waived.

Prepared a policy-only expandable-segments allocator candidate, leaving the
192-GPU layout, serving capture, objective, precision, batches and10% gate
unchanged. A CPU regression executes model-group construction with and without
the setting, preserves NCCL buffer settings, and checks it never reaches the
reference actors. Two targeted cases passed; full qualification CPU cases run
next. Added current/free/external and allocator-active/inactive-split telemetry
for the next GPU receipt. This is a hypothesis awaiting GPU qualification,
not an ArmA launch. Requested registration for
`/benfeuer/mochi-sc-qualify-pp24-20261202-v11` at the same INTERACTIVE192-GPU/eight-hour
bounds. No v11 submission yet. The remaining GPU-only paths are the warm memory
margin, first real rollout, frozen-token/ref numerical comparison, two actual
FTPO updates, and post-update synchronization.

Allocator reference: https://docs.pytorch.org/docs/main/notes/cuda.html
(expandable segments can reduce fragmentation; it does not guarantee capacity).

## 2026-12-02, 07:03 EST — registered v11 submitted on fresh storage

Coordinator confirmed the exact v11 registration and directed immediate
submission. The canonical coordinator accepted
`/benfeuer/mochi-sc-qualify-pp24-20261202-v11` at07:01:28EST, source
`8cec5e19992d8ce76d5895eedf7b126895681d92`,192GB200 INTERACTIVE/eight-hour
bounds. Local import/construction and complete serialized native/driver/FTPO
validators passed, including explicit policy allocator and unchanged0.10
headroom checks, plus an actual in-region graph-receipt read. The17native CPU
qualification tests passed. Policy-only `expandable_segments:True` is the only
new operational setting; ref/serving settings and all numerical gates remain.

Fresh Finelog storage collector at11:58:26–27UTC measured quota549755813888000,
used429664755937476, free120091057950524bytes =109.222TiB/21.844%. The64GiB
qualification diagnostic reservation plus1TiB buffer clears the15%floor. No
checkpoint/export or protected-holding deletion is part of this gate.

The hub's `iris job list` confirms the root RUNNING and the GPU child submitted
07:02:25EST (pending peer admission at07:03):
`/benfeuer/mochi-sc-qualify-pp24-20261202-v11/users-benfeuer-checkpoints-mochi-structure-closure-qualify-ftpo-2026.12.02.11-ac7a9e886d36`.
GPU warm capacity, real rollout, frozen-token/ref numerics and two actual FTPO
updates remain unproved until this gate finishes. Coordinator owns terminal
wakes; no local poller was installed. The loop-judge#105 workstream was handed
to its dedicated lane after containing its CPU-test children; this session
continues only#104.

## 2026-12-02, 08:14 EST — v11 execution passes; numerical qualification fails

Both v11 root and192-GPU child SUCCEEDED. This is not a scientific all-gates
PASS. Source remains `8cec5e19992d8ce76d5895eedf7b126895681d92`. Arm A is HELD;
no Arm A job has been submitted or requested for registration.

| Gate | Measured result | Verdict |
|---|---|---|
| Cold32768-token balanced FTPO/replay sizing |96/96 pass; worst15.45996%GPU margin, rank26; max reserved100.363GiB; slowest751.34s|PASS|
| Warm sizing |96/96 pass; worst14.20309% margin, rank0; max reserved103.939GiB; slowest54.97s|PASS|
| Host sizing |max container lifetime peak588.343/813GiB, below90%|PASS|
| Serving capture |96distinctGPU workers; mode3/FULL_AND_PIECEWISE; one trigger and3,678actual captures each|PASS|
| Frozen step0 input identity |64/64 prompt and response identities exact;27,142loss tokens;832score rows across updates0/1/2|PASS|
| Real FTPO execution |steps1/2 applied, zero skipped; policy training149.81/59.96s, total step516.99/144.01s;9/11loss-mask tokens including3/5repair tokens|PASS (execution only)|
| Production replay vs generation, step0 |k3=0.001397796; abs p99=0.220712; max=0.853441|FAIL versus≤0.001/0.05/0.5|
| Independent repeated optimizer update / frozen-reference candidate equality |not established by these receipts|OPEN|

All192sizing measurements record policy allocator `expandable_segments:True`,
free/current/external/active/reserved bytes, with no weakened margin. On the
same rank94 warm fixture, v10 reserved116.922GiB versus v11's98.646GiB; the
reported reserved-peak minus allocated-peak gap fell from22.294GiB to4.099GiB.
This supports the allocator candidate's capacity benefit; it does not imply
bitwise numerical equivalence. The separate Iris task series has48tasks and
2,215samples, maximum reported memory_peak_mb/1024=470.060GiB; it is not a
substitute for the cgroup lifetime high-water used by the guard.

The complete mismatch manifest is pinned to commit
`12a90ca6654e4fe8bada92291f53477a`, sequence8. The maintained
`experiments/post_training/mismatch_probe/report.py` regenerated the report
with1,000prompt-cluster resamples (seed2534321021). Production replay's k3
95%CI is[0.001254,0.001553], p99CI[0.209571,0.233175]. Native-vs-generation is
worse: k3=0.003080, p99=0.327586, max=1.740754. Native-vs-uncached-rescore
(the manifest's step0 summary) is0.002963/0.320592/1.407261. These are distinct
comparisons; neither should be substituted for the replay-on production path.

Captured top-k expert-set agreement is100% for router replay at all three
updates, versus79.254% for native step0. Exact replay IDs therefore do not
eliminate the logprob mismatch. Native/reordered-microbatch repeat differs by
p99=0.303742/max1.430287; that comparison includes fresh native routing and is
NOT an independent same-state optimizer-update repeat. The probe archives
policy scores and serving re-scores, not a same-token frozen-reference scoring
row, so that gate is not silently counted as passed.

Both updates have finite raw gradient norms1423.54/2038.49 and one applied
optimizer step each, zero skips;7/64examples contribute FTPO targets in each.
The low eligible count is execution evidence, not an efficacy conclusion.
The post-completion NCCL store-reset messages occur after step2/archive close
and do not change the successful job disposition.

Raw receipts remain under the v11 export `trainer-sizing/` prefix and
`s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/runs/qualification/2026.12.02.11/mismatch`.
The96-worker capture receipt SHA256 is
`e80c603b081eaaabc20b0e720b854c426b5717ad04a2496eda481dec44e064fa`.
Small local copies and derived summaries are in the lane's `v11-receipts/`;
raw probes/checkpoints are not committed. `analysis/v11_numerics.py` reproduces
the maintained numerical report from the existing archive without GPUs.

Next diagnostic is fixed-route repeat plus same-token frozen-reference/candidate
scoring on this existing64-answer archive, followed by the missing independent
update repeat. No tolerance widening, eager-mode waiver, blind precision change,
new GPU probe or Arm A launch is authorized by the successful process exit.
Send any proposed probe's exact bounded job specification for registration first.

## 2026-12-02, 08:50 EST — CPU audit identifies the missing numerical controls

The existing v11 archive cannot distinguish full-route nondeterminism from
kernel or precision differences. The maintained report reproduced the sealed
production result exactly on CPU. The bounded audit at source `0830378a01`
reads the same64answers,27,142loss tokens and832score rows, with archive commit
`12a90ca6654e4fe8bada92291f53477a`/sequence8 and the original probe hash.
Run `uv run python logbooks/104-mochi-structure-closure/analysis/v11_diagnostic_audit.py
--output <external-output.json>` with regional read credentials. No weights or
GPU allocation are needed; raw answers and token IDs are omitted from its output.

| Step0 comparison, target minus reference | k3 | absolute p99 | absolute max |
|---|---:|---:|---:|
| Policy response-route replay vs generation |0.001397796|0.220712|0.853441|
| Policy response-route replay vs uncached serving rescore |0.002974509|0.306072|1.473177|
| Uncached serving rescore vs generation |0.002661377|0.303303|1.387101|
| Reordered native policy repeat vs native policy |0.002651107|0.303742|1.430287|

These descriptive comparisons use the same frozen loss masks. The k3 direction
is target minus reference; reversing it changes k3. The earlier paired-summary
file reverses some comparisons, so its k3 is not interchangeable with this table.
The original prompt-cluster confidence intervals remain in the maintained report.

Response replay matches both expert sets and their exact order on all1,302,816
response/layer rows at each of updates0/1/2. Expert ordering on those rows therefore
does not explain the residual. The native repeat reverses64sample positions and
changes microbatch size1→2. It is neither a fixed-route, fixed-layout repeat nor
a repeated optimizer update. The collector writes no frozen-reference scores
for this panel. It captures response prediction routes only; generation-time
prompt routes and mixture weights are not archived. Replay gathers live router
scores, so exact expert IDs do not imply equal mixture weights or equal prefix
states. The uncached serving rescore also differs from generation and cannot be
treated as an exact generation reference.

The proposed diagnostic first captures full prompt/response routes and normalized
mixture weights, then repeats the same frozen inputs with identical order,
microbatch size and full routes, and scores the frozen reference. Comparing an
additional fixed-mixture pass can distinguish changed gate weights from downstream
computation. Such new scores cannot recover the missing historical generation-time
prompt routes or weights; causal attribution must retain that limit.

Coordinator approved and pre-registered
`/benfeuer/mochi-sc-numerics-diag-20261202-v1` on08a at08:46EST. It is scoring-only
on the existing64answers, with no new generation, optimizer updates, checkpoint
writes or exports. GPU count and timeout will be recorded from the complete
preflight before submission. TP1/BF16, graph settings and all numerical tolerances
stay fixed. Arm A remains held. No diagnostic GPU job has been submitted.

## 2026-12-02, 09:02 EST — bounded numerical-pass specification and CPU preflight

Coordinator registered `/benfeuer/mochi-sc-numerics-diag-20261202-v1` and approved
8GB200 (two four-GPU nodes), PP2/EP4/TP1/CP1, forward-only BF16, eight scoring
phases, an eight-hour deadline and16GiB output. The pinned HF index declares
1,070,954,213,376weight bytes: four184GiB GPUs cannot hold the BF16 model, while
eight are the smallest supported PP×EP allocation with sufficient aggregate
capacity. Per-rank≥10% GPU and≤90% cgroup host headroom remain measured gates.
Actual8-GPU fit is not yet proved. Policy and reference load sequentially into
one reservation, with no optimizer, gradient buffers, serving gang, new answer
generation, checkpoints or HF export. Serving compilation/graph settings remain
enabled in the resolved source config; this pass does not instantiate serving
or establish new serving-capture evidence. PP2 diagnoses numerical causes and
does not qualify the192-GPU/PP24 training layout.

The scorer reuses v11's exact64answers and27,142loss tokens. Its actual CPU
collation preserves every prompt/response ID and route shape, produces
`[64,1207]` token inputs with maximum1,207real tokens, and retains20,845,056compact
route bytes. Same order, microbatch1 and fixed weights are used throughout.
The eight phases are policy native, policy response replay, two policy full-route
repeats, reference native, reference response replay, reference full-route replay,
and reference full-route plus fixed-mixture scoring. Full routes cover every
actual prompt/response position; normalized mixture weights and ordered expert IDs
are archived per layer, rank and microbatch. An installed reference probe
controller supplies all-sentinel routes for native scoring and captured response
routes for the response-replay comparison.

The sealed config has policy replay enabled and frozen-reference replay disabled.
The reference response-replay phase directly tests enabling that path; full-route
and fixed-mixture controls test the remaining differences. Missing historical
generation-time prefix routes and weights remain an attribution limit.

The two new behavioral route tests pass, including fixed expert IDs with changing
live mixtures, exact fixed-mixture output, and variable-length microbatch order
across two repeats. The affected safe-test runner passes both tests. Existing
checkpoint configuration tests pass; both actual Ray reservation lifecycle cases
pass with `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, which prevents the test invocation's
uv environment from being repackaged during a15-second reservation check. Lint
passes. No test timeout, numerical threshold or memory limit was relaxed.

The executable is `experiments.post_training.structure_closure.numerics_diag`;
the checked submission operator is `analysis/submit_numerics_diag.py` with
`--priority interactive` and an external `--state-directory`. It records the
published source SHA, exact immutable task image, command and single submission
receipt. Output goes to the fresh regional qualification prefix
`numerics-diag-20261202-v1`. Coordinator explicitly accepted the11:58UTC storage
receipt (109.2TiB/21.8% free) for this16GiB diagnostic while dispatching a fresh
collector. No protected data deletion is part of admission. Arm A remains held.

Registered v1 accepted09:03:55EST on published source
`19b2cf4d7a6eab376172b18563fb87653106b477`. The final standalone regional archive
read and config check passed after binding named CoreWeave credentials through
the existing helper; worker-provided S3 configuration retains precedence.
Iris09:04EST confirms both tasks assigned,0/2complete. No scoring result is
claimed yet. The exact operator command uses `PYTHONPATH="$PWD"` with
`uv run --frozen --project vendor/skyrl --extra cpu python
logbooks/104-mochi-structure-closure/analysis/submit_numerics_diag.py
--priority interactive --state-directory <external-receipt-directory> --submit`.
The external directory contains the checked plan, single-attempt marker and
accepted receipt. Coordinator's registered watchdog owns future wakes.

## 2026-12-02, 09:24 EST — reference routing explains its gap; serving gap remains

The registered8-GPU diagnostic succeeded on source `19b2cf4d7a`, both tasks
exit0 with zero failures/preemptions, each lasting9minutes43.69seconds.
The receipt has64answers,27,142loss tokens, zero new generations and zero
optimizer updates. Eight phases produced64rank/phase memory receipts: worst
GPU margin16.6706% and peak reserved135.897GiB; maximum cgroup lifetime peak
47.162GiB/813GiB (5.801%). All sizing guards pass. Output inventory at receipt
close is516,158,725bytes, below16GiB. Raw scores and full-route/mixture arrays
remain in the regional `qualification/numerics-diag-20261202-v1` prefix.

| Same-token comparison, target minus reference | k3 | absolute p99 | absolute max |
|---|---:|---:|---:|
| Policy response replay vs historical generation |0.001397796|0.220712|0.853441|
| First full-route repeat vs policy response replay |0|0|0|
| Second full-route repeat vs first |0|0|0|
| Native reference vs native policy |0|0|0|
| Native reference vs replay policy |0.002507827|0.289594|1.471246|
| Response-replay reference vs replay policy |0|0|0|
| Full-route reference vs replay policy |0|0|0|
| Full-route/fixed-mixture reference vs replay policy |0|0|0|

Missing reference replay causes the reference/policy mismatch on this panel.
Enabling reference response replay makes scores bit-exact. Both full-route
repeats and all replayed-reference modes also match ordered expert IDs and
normalized mixture weights on all1,580,016captured prompt/response token-layer
rows. Their repeat differences and1,000-resample confidence intervals are zero.
The native reference and native policy have identical scores and identical
route/mixture differences against replay policy, independently confirming the
configuration difference. This tests the sampled answers; selected repair
candidate equality and an independent optimizer-update repeat remain separate.

The serving/policy gap is unchanged down to every reported float from the
earlier PP24 result, despite running PP2 without an optimizer. Its prompt-cluster
bootstrap uses the sealed seed2534321021 and1,000draws: k3CI
[0.001253759,0.001552521], p99CI[0.209571,0.233175]. Native-reference versus
replay-policy k3CI is[0.002180635,0.002849907], p99CI[0.269558,0.313758].
The production gap exceeds all three registered0.001/0.05/0.5limits and is
unacceptable under the current FTPO qualification. Stable same-layout policy
forwards rule out a measured within-policy nondeterminism floor of that size;
they do not identify historical generation-time prefix routes or cross-framework
arithmetic. Arm A remains held, with no tolerance change.

Coordinator approved the recipe correction. `moe_router_replay=True` now belongs
to the geometry shared by policy and reference; reference activation offload
stays disabled. A new regression builds the full qualification recipe, runs
native FTPO/Megatron validation, and verifies both worker roles request replay
while retaining their different activation-offload settings. The18qualification
tests pass; qualification plus graph-gate checks give27passed/1installed-vLLM
skip in the CPU profile. The passing command uses the vendored CPU environment,
workspace Marin/Fray source paths, pytest-timeout and JAX for artifact hashing.
The existing measured GPU capture receipt supplies serving-capture evidence;
this diagnostic does not rerun serving or qualify PP24 training.

Published analysis `analysis/diagnostic_report.py` at source `f256d3b111` reads
the bounded archives, validates rank/sample/layer alignment, regenerates the
bootstrap, and compares full routes and mixtures. Derived aggregate report and
capacity summary are retained outside the repository; raw outputs are not
committed.

The next smallest candidate is a deterministic router-precision ablation on
the same64answers. The pinned vLLM
[`GrugMoeMLP._router_logits`](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/models/grugmoe.py#L732)
rounds Hero router logits to hidden BF16 before FP32 bias and mixture
computation. Current Megatron Grug routing uses FP32 gate logits without that
rounding; this is confirmed in the SHA-verified0.18.0source distribution and
the shared bridge's `moe_router_dtype=fp32`. This source difference is a
hypothesis for the remaining deterministic gap, not a measured cause. An
8-GPU baseline/rounding comparison can test it without new generation or
changing model dtype, TP, graphs or tolerances. A serving trace replay is an
alternative, but the pinned API requires runnerV2; switching runners would add
another implementation change. No v2 job has been submitted.

## 2026-12-02, 09:33 EST — registered four-phase router-rounding discriminator

Coordinator registered `/benfeuer/mochi-sc-numerics-diag-20261202-v2` on08a for
8GB200 (2×4), PP2/EP4/TP1/CP1, BF16, INTERACTIVE, eight hours,16GiB output and
zero retries. It reuses the exact sealed64answers,27,142loss tokens, order and
microbatch1. No generation, optimizer, checkpoint or export is included.
The policy-only groups load the protected initializer sequentially into one
reservation; graph configuration and all other kernels/settings stay fixed.

Four phases separate the router effects: unchanged response-replay baseline;
BF16-rounded gate logits with captured response routes; the same rounding with
all baseline prompt/response expert IDs fixed; and the same rounding with both
baseline full IDs and normalized mixtures fixed. The last phase must cancel
the perturbation if router selection/mixture are its only effects. The baseline
is also compared directly against the archived PP24 replay scores. Full routes,
mixtures, per-rank memory and score identities are archived as in v1. The
rounding hook requires BF16 hidden states and FP32 baseline gate logits, then
casts FP32→BF16→FP32 before FP32 query bias and sigmoid.

The ablation remains confined to the diagnostic worker; no production router
implementation is changed. Its CPU regression uses near-tied logits and small
FP32 biases to distinguish rounding before bias from rounding after bias, checks
the resulting expert choices and normalized mixtures, and preserves source
logits. All three routing tests pass. The actual regional64-answer config/read
preflight passes. The source and operator will be published before submission.
Current operator calls require `--attempt v1` or `--attempt v2`; the historical
v1 command above remains reproducible from its pinned19b2cf4d7a source.

V1's aggregate report and memory summary are now published under
`s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/numerics-diag-20261202-v1/analysis/f256d3b111/`
([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fqualification%2Fnumerics-diag-20261202-v1%2Fanalysis%2Ff256d3b111%2F)).
Arm A stays held; a favorable PP2 ablation would still require a maintained
router fix and PP24 qualification. No v2 job has been submitted yet.

V2 accepted09:32:57EST on published source
`bf23ac8dc055fddf07774d0e94b94e5ad6670897`, with the exact registered bounds.
All three routing/arithmetic tests also pass through the required affected
safe-test runner. The operator invocation includes `--attempt v2 --priority
interactive`; its checked plan and accepted receipt remain external. The
same-token regional archive-read preflight passed. No numerical result is
claimed until scoring receipts arrive. The aggregate report CLI now takes
an explicit `--root` and discovers recorded scoring phases, so it can analyze
both registered diagnostics without allocating accelerators.

## 2026-12-02 — router rounding does not clear the serving mismatch

V2 succeeded on source `bf23ac8dc0`,2/2tasks exit0, no failures/preemptions;
task durations9m47.02s/9m38.82s. The same64answers and27,142loss tokens were
scored with zero generation/optimizer updates. All32rank/phase capacity checks
pass: worst GPU margin16.5117%, peak reserved136.051GiB, maximum lifetime
cgroup peak48.308GiB/813GiB (5.942%). Receipt-close output is273,519,258bytes.

| Comparison against historical generation | k3 | absolute p99 | absolute max |
|---|---:|---:|---:|
| Unchanged replay baseline |0.001397796|0.220712|0.853441|
| BF16-rounded dots, captured response routes |0.001413381|0.222827|0.789855|
| BF16-rounded dots, fixed full baseline routes |0.001387554|0.217369|0.914852|
| BF16-rounded dots, fixed full routes and mixtures |0.001397796|0.220712|0.853441|

The unchanged PP2 baseline is bit-exact on every scored token against the
archived PP24 replay scores. Both rounded variants still fail all three
registered0.001/0.05/0.5limits. For rounded response replay, the1,000prompt-cluster
bootstrap gives k3CI[0.001262074,0.001576444], p99CI[0.212392,0.233951]; with
full routes fixed, k3CI[0.001251054,0.001523869], p99CI[0.207589,0.231046].
These are absolute-gap intervals; no claim of a statistically equivalent
configuration follows from their overlap.

The intervention is observable: rounded response replay changes ordered
routes on152,219/1,580,016full token-layer rows; among the1,427,797ordered
matches, every normalized mixture row changes (p99 maximum-component
difference0.0513654). Fixing full routes gives1,580,016/1,580,016ordered
matches while every mixture still changes (p99 component difference0.0383239).
Fixing both IDs and mixtures cancels the perturbation exactly in every score,
route and mixture row. Rounding therefore changes this numerical path but is
insufficient to explain or repair its serving mismatch. No production
`GrugTopKRouter` change is justified by this result; the ablation remains
diagnostic-only. The independently demonstrated reference-replay recipe fix
remains in place.

Arm A stays held. The remaining serving/policy gap is unacceptable under the
registered FTPO gate; no tolerance or graph waiver is taken. Historical
generation-time prompt routes and normalized mixtures are still unavailable.
A next discriminator should preserve the production serving runner, replay the
same archived answer bytes with unmodified raw probabilities, capture its full
prompt/response routes, then force those routes in Megatron. The pinned native
`trace_decode_token_ids` API requires runnerV2, which would introduce another
implementation change. A production-runner trace using the documented logits
processor extension is being inspected; it must preserve raw logprobs before
token injection and verify every output ID. No further GPU job is registered
or submitted. PP24/candidate scoring and independent optimizer-repeat gates
remain unmeasured by these forward-only runs.

## 2026-12-02 — fresh serving/full-route v3 preflight

The coordinator approved and registered `/benfeuer/mochi-sc-numerics-diag-20261202-v3` on08a. The bounded pass reserves16GB200 (4×4) for runnerV1 TP1/BF16 EP16, then kills its serving actors/releases its placement reservations and uses8of those GPUs for PP2/EP4/TP1 Megatron. INTERACTIVE,8h,16GiB output,0Iris/model-load retries. No optimizer, new answer bank, checkpoint or weight export. Both forced serving passes use the same sealed64answers, sample order,4requests per DP actor and per-answer length. Prefix caching is disabled in both passes to require complete prompt-route capture; compilation mode3, FULL_AND_PIECEWISE and the three registered splitting operators remain intact, with a mandatory actual16-worker CUDA-capture receipt.

`serving_replay_diag` uses the pinned vLLM V1 request-level adapter. At each step only the next archived token can be emitted; every returned token vector must equal the archived answer. `raw_logprobs` are computed before the argmax-changing injection in the pinned sampler; the driver checks the installed36cef9c0 source ordering/version before loading weights and rejects missing/nonfinite/degenerate post-injection scores. CPU tests exercise forced IDs with differing natural argmaxes and distinguish their retained raw scores from the forced distribution's zero logprobs. They also verify variable-length full-route alignment, including the final prompt token that predicts the first answer token. Both tests pass in the native CPU profile and the affected-test runner; explicit-file lint passes. Installed GPU sampler/adapter execution remains part of the GPU measurement.

Serving archives all prompt and response prediction expert IDs twice. A response ofRtokens requiresP+R−1captured model-input rows; fail if any row/layer is missing, duplicated/sentinel or out of range. Megatron also computes the final response input row, which predicts no scored token. That unscored causal tail uses the preceding captured expert IDs and is excluded from serving route-repeat comparisons. The two Megatron phases keep fresh serving response IDs fixed, then add fresh prompt IDs; normalized mixture weights remain live and are archived by the existing router hook. This isolates prompt expert selection from remaining serving/kernel/mixture differences without pretending that the historical generation-time prompt routes were recorded.

Comparisons are serving repeat2vs1, fresh serving vs historical generation, fresh response-replay Megatron vs fresh serving, full-route Megatron vs fresh serving, and full vs response-only Megatron. A repeat gap identifies serving path variability; closure under full routes isolates missing prompt routing. A remaining full-route gap leaves combine weights, attention/expert/ShortConv kernels or precision unresolved. The existing0.001/0.05/0.5limits do not change. The new one-engine scheduling differs from historical six-engine generation; this diagnoses a fresh matched comparison, not exact reproduction of that historical serving schedule. Arm A stays HELD, and PP2 does not qualify PP24.

## 2026-12-02, 10:01 EST — fresh-route v3 submitted

The registered `/benfeuer/mochi-sc-numerics-diag-20261202-v3` was accepted15:01:27.080772UTC on source`18902e221c746ceb3dfc279d869c390101d9b740`. Bounds are16GB200/4×4, INTERACTIVE,28,800s,17,179,869,184output bytes and0failure/preemption/model-load retries. Exact planning/attempt/acceptance receipts are preserved outside the repository; the coordinator received the source and bounds. Source is published before execution. The official root completion wait is attached. Process and numerical outcomes are pending; Arm A stays HELD.

## 2026-12-02, 10:07 EST — v3 metadata transport failure; v4 correction

V3 FAILED after2m27.98s: task0exit1, three coscheduled siblings terminated,0preemptions. Hub Finelog (`marin`, namespace`log`, cluster`cw-us-east-08a`, task`/benfeuer/mochi-sc-numerics-diag-20261202-v3/0:0`,15:03:37UTC, sequences32533846803–32533846909) shows `ReplayEngine.__init__ → vLLM ModelConfig.maybe_pull_model_tokenizer_for_runai → runai_model_streamer_s3.list_files → boto3.ListObjectsV2 → PathStyleRequestNotAllowed`. The random-seed/multiprocessing warning is incidental. Regional Finelog returned no rows for that exact bounded task/time query while hub logs contained the traceback. The incomplete diagnostic receipt has `passed=false`; no serving score, route bank or CUDA-capture receipt was produced. This is no numerical result.

The standalone checkpoint/diagnostic bootstrap bypassed `task_runtime.main`, whose existing `_pin_boto3_s3_addressing_style()` writes the virtual-hosted AWS config before Ray starts on every node. The bootstrap now reuses that maintained helper before starting either head or worker. fsspec's virtual addressing alone did not cover RunAI's separate boto3 client. Actual CPU preflight against the protected model prefix returned HTTP200 and one listed object with `client.meta.config.s3.addressing_style=virtual`, reading0weight bytes. Its receipt and the exact hub exception are preserved outside the repository. No new transport helper, credential change or kernel/graph change was added.

The coordinator approved and registered `/benfeuer/mochi-sc-numerics-diag-20261202-v4`, same16GPU/8h/16GiB/0retry/INTERACTIVE specification and identical numerical phases. Submit only after publishing the correction and the successful boto3 listing evidence. Arm A stays HELD; v3 has not reduced the serving–policy uncertainty.

## 2026-12-02, 10:08 EST — virtual-addressing v4 submitted

Registered v4 was accepted15:08:55.854683UTC on published source`553ba522fb5ee3ded55d6d00debaf38655b6e937`. All16GB200, INTERACTIVE,28,800s,17,179,869,184bytes and0retry bounds are unchanged. Explicit-file lint passes; the affected-test selector chooses no additional tests for this bootstrap-only correction. The actual boto3 metadata-list preflight above exercises the failed transport. Root completion wait attached; no serving score or parity result yet. Coordinator received exact source, root and bounds. Arm A remains HELD.

## 2026-12-02, 10:19 EST — V1 splitting assertion; native config preflight

V4 passed the previous S3 failure and then FAILED after3m29s, with no score or graph-capture receipt. Hub Finelog at15:12:06UTC (seq32534224635) records `CudagraphDispatcher.__init__ → CompilationConfig.is_attention_compiled_piecewise()` rejecting FULL_AND_PIECEWISE with mode3 and the three explicit split operators. Pinned source36cef9c0 confirms mode3already means VLLM_COMPILE. The false condition is `splitting_ops_contain_attention()`, which requires every pinned `_attention_ops` entry. The previous measured graph recipe used runnerV2; forcing runnerV1 exposes its stricter dispatcher contract. This is no evidence that the exact-token adapter is incompatible with compilation.

The diagnostic now supplies all16pinned canonical attention operators, both KV-update operators and GrugShortConv (19total), preserving VLLM_COMPILE3/FULL_AND_PIECEWISE. The coordinator registered `/benfeuer/mochi-sc-vllm-config-20261202-v1`:1GB200,8CPU/64GiB/64GiB disk, INTERACTIVE,30min,≤64MiB output,0retries. That allocation supplies the real pinned Linux CUDA platform/device capability, unavailable on the Mac. It runs only CPU-side configuration work: the real serving wrapper builds AsyncEngineArgs, its real `create_engine_config()` builds VllmConfig, then its real CudagraphDispatcher reproduces the old assertion and accepts the corrected config. Instrumentation stops before AsyncLLMEngine/model workers/weights/forward/capture; this config receipt cannot claim measured graphs. Parallel configuration remains TP1/DP16/EP16 with the actual adapter and BF16/raw-logprob settings; rendezvous addresses/ports are inert local placeholders.

Registered16-GPU v5 must wait for this native preflight to succeed. Its submission helper requires the successful stored receipt, pins its hash and refuses a changed serving config relative to that preflight source. No tolerance, CUDA-graph or eager exception is requested. Arm A stays HELD.

## 2026-12-02, 10:21 EST — one-device native engine-config preflight submitted

Registered `/benfeuer/mochi-sc-vllm-config-20261202-v1` accepted15:21:36.049659UTC on published source`ff5eef9a3d5a5a7fd6c2e80be9c79178e1c35194`:1GB200,8CPU,64GiB RAM/64GiB disk, INTERACTIVE,1,800s,67,108,864output bytes,0retries. Local recipe/OmegaConf, source AST and lint pass; no additional safe tests are selected. The native constructor/dispatcher result is pending. No model worker, weight load or forward is requested. Completion wait attached; v5 remains unsubmitted and Arm A HELD.

## 2026-12-02 — native config preflight passes; coordinator redirects launch plan

The one-device native config preflight SUCCEEDED in 1m29.94s, with zero failures/preemptions. Receipt source `ff5eef9a3d5a5a7fd6c2e80be9c79178e1c35194` reproduced the original V1 dispatcher assertion and accepted all 19 splitting operators with VLLM_COMPILE3/FULL_AND_PIECEWISE, BF16, TP1/DP16/EP16, the exact-token adapter and raw logprobs. It started zero model workers and performed zero weight reads/forwards. Receipt SHA256 `02bcd20e6cfd7a8f816a3b228ad830f1e5416df3370270e58dbdf262d26c9281` is at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/qualification/numerics-diag-vllm-config-20261202-v1/receipt.json`. This is config acceptance, not measured graph capture.

Coordinator message `a769fd0ae23c5ed0ec52c4b9979bb36c` superseded the pending v5 action before any v5 planning/submission. Stop the serving-repeat chase, retain the real reference-replay fix, characterize the serving gap without treating it as a launch blocker, and port scientific deltas onto the proven Doom FTPO and Mochi campaign paths. All standalone diagnostics stay archived. No new GPU job follows until the coordinator approves the base/commit/gate plan.

## 2026-12-02 — production numerical calibration and proposed surviving deltas

Queried hub Finelog `telemetry_v1.marinskyrl`, `training_metric_value`, over `[1795737600000,1796225400000)`, preserving full job/execution/step identity and only completed trainer payloads. Exact queries are [samples](analysis/production_gate_samples.sql) and [coverage](analysis/production_gate_coverage.sql). The 226 pooled update observations cover `.715` steps1–50, `.735` steps1–150 and `.739` steps1–26, with no duplicate keys. Their full-run pooled p95 is 0.009155518797940576; late `.735` spikes, maximum 0.17976774778565474, make that a poor healthy envelope. The sealed #91 record identifies `.735`'s best evaluation at75 and final host failure at150; `.739` completed26 updates before a stride-overflow failure. These are completed update measurements, not claims that every complete run was healthy or efficacious.

Use the pre-existing common 50-update campaign window and **staleness0** metric, matching v11's step-0 comparison with no policy staleness. Undefined zero-token buckets are omitted. Every included bucket has positive selected tokens and 100% finite scores; token coverage ranges 1,557–1,749,937 per observation, median95,126. Each completed-update mean receives equal weight.

| Run | Defined zero-lag observations in first50 | Median k3 | p95 k3 |
| --- | ---: | ---: | ---: |
| `.715` | 40 | 0.0007780696163476319 | 0.0018273890923866775 |
| `.735` | 34 | 0.0007638285163167335 | 0.0016663364262947226 |
| `.739` | 7 | 0.0006323734074755727 | 0.000834369829923065 |
| Combined | 81 | See stored report | **0.0018258898412262248** |

This is a deliberate post-measurement numerical-gate amendment, now explicit in DESIGN. Production computes mean(exp(delta)−1−delta), delta=trainer−serving on valid response tokens, with exponent clipping at±20. The real production `ratio_statistics` run on the existing v11 archive returns **0.0013977961484401558**, all27,142 selected tokens finite, maximum absolute delta0.853441 below the clip. It reproduces the archived metric and passes the proposed operational threshold. For transparency, the same first50 **pooled** metric has126 observations/p95 0.0006964124767595004 and would fail v11; zero-lag is selected for comparability, not silently interchanged with pooled. Production zero-lag p99 gaps range0.115–0.309 and maxima0.232–10.928 in these windows, so the original p99≤0.05/max≤0.5 limits were not calibrated to the operating stack. Preserve those failed original results; p99/max and independent update/candidate parity remain characterization items. This comparison does not establish universal numerical equality or FTPO efficacy.

Reproducer: [production_gate.py](analysis/production_gate.py). Private inputs, SHA inventory and report are at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/production-gate-20261202/production-gate-report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Fproduction-gate-20261202%2Fproduction-gate-report.json)). The script verifies complete pooled step coverage, no duplicate/nonfinite records and fully finite positive zero-lag buckets before calculating the gate.

Proposed base/port plan: A starts from `benfeuer/mochi-doom-ftpo` at `3f18f0b54ce7fd1da20db1db449bb8839d6057b7` and its existing Preset/Recipe→`rl` artifact path; B starts from `codex/91-mochi-rl-data-campaign` at `f79a99ac900b20057cbdd90695d6fb0aca605472` and its existing Mochi campaign artifact path. Create isolated port worktrees and preserve the shared trees, including campaign's pre-existing untracked files. Both bases already contain closure-training support; the Doom FTPO recipe already enables reference replay and expandable allocator segments.

Of the original63 research commits, port only scientific hunks from `30f84ad822` (native renderer/tests, adopting its already published data), `4b25aa6f9e` (closure/marker objective and matched protocol parameters, excluding launcher/runtime/sizing changes), and `248332e230` (both-role replay contract/regression). Carry marker calibration requirements from `3903b810a4`/`8689fef602` as protocol records. No entire research-branch merge/cherry-pick: preserve evidence here and omit standalone checkpoint/graph/numerics bootstraps, the V1 harness, custom submit/placement helpers, profiling instrumentation and archive workflow removals. Preserve protected initializer/tokenizer identities, matched192-GPU PP24/CP1/EP4 plus6×16TP1/BF16 layout, two-step design and evaluation/storage protocol pending coordinator approval. B still needs its train-only marker calibration. No new GPU submission is authorized by this proposed plan alone.

## 2026-12-02 — approved gate and isolated scientific ports

Coordinator message `13f62ec7241c2ff3be73c6f6ea7e53ab` approved the published base/port plan and the deliberate calibrated gate amendment. The operational gate is k3≤0.0018258898412262248; existing v11 scores 0.0013977961484401558 and passes. The original failures, alternative pooled envelope and unresolved serving characterization remain recorded above. The serving-repeat v5 stays canceled. Arm A goes first, within256GB200 and INTERACTIVE; every new Iris root still requires registration, and the auditor reviews the ports before GPU submission.

Arm A is published on Marin branch `codex/104-proven-ftpo`, base `3f18f0b54ce7fd1da20db1db449bb8839d6057b7`, scientific port [9655ab905e](https://github.com/marin-community/marin/commit/9655ab905eb7821d53cbce9827b54014fed2976e), followed by license-header cleanup and the data publisher's established S3 initialization at [4dddc219ec](https://github.com/marin-community/marin/commit/4dddc219ec0f274895808859c7ab732ce982c5c9). It composes the existing Doom Preset/Recipe→`rl` interface. The matched trainer is192GB200:96policy PP24/CP1/EP4/TP1 and6×16TP1/BF16 serving. The full-panel baseline uses the established generation preset with5×16=80GB200. Both are INTERACTIVE, preserve the400407 initializer/tokenizer and leave the proven compilation/serving path intact. No shared runtime, adapter or submission helper was changed.

Six focused CPU tests pass: four native-prefill/content-grading cases now also check that conversion to the canonical selection row preserves the exact TaskSpec; the other tests bind frozen-reference route replay and confirm repeat profiles are due at steps0,1,2. Explicit-file lint passes. Native recipe/layout construction passes. Existing additional callback hooks provide seed43/44 at every primary seed42 evaluation; no extension of the shared Preset types is necessary. Per-step HF export requests retain both comparison candidates. Both native states are held transiently until the maintained exporter converts the selected comparison steps; the subsequent retention action must seal scientific best/final and reduce persistent native holdings to the one final state. This is not a claim that deferred export requests have already produced HF models.

Arm B is published on Marin branch `codex/104-proven-rl`, base `f79a99ac900b20057cbdd90695d6fb0aca605472`, port [4a4815ea78](https://github.com/marin-community/marin/commit/4a4815ea787d09abd641c8eb963d5d8355e4c4c3). Its campaign round binds regular/reward RL with marker credit, batch advantage normalization, no FTPO/KL/entropy/TIS, one completion, zero staleness, both-role replay and the matched192-GPU geometry. It replaces the campaign control's SFT2100 binding with protected400407 and removes the unrelated speculative draft and dataset routes. Native recipe and role-plan validation and lint pass. The pre-existing400407 export-manifest pin was checked directly:3,379,601bytes, SHA256 `1a7886b05df25338a12642b25f25525c0eb6c5551384934a2f089d7ec5b4a88d`, identifying native checkpoint step400407. No weights were read. B remains held for the train-only marker gradient/count receipt and a matching published campaign pool.

The canonical native-selection adapter is running on CPU against the existing approximately63MB rendered inputs. It validates file hashes, case/source coverage, source disjointness and exact private prompt contracts, then reuses Doom's `publish_task_files`; it performs no generation or tokenization. Full-bank publication and the real artifact CLI dry run remain pending at this checkpoint. The full three-seed closure baseline, BFCL/Micro210 admission, target-family selection and fresh storage receipt are still required before training. No new Iris/GPU job has been submitted by these ports. The auditor has both exact port commits; final registration names follow the canonical source/input identities, rather than a custom launcher name.

## 2026-12-02, 11:58 EST — canonical selection and approved baseline submission

Full-bank CPU publication succeeded without generation or retokenization. The native selection is `s3://marin-us-east-02a/marin/rl-data/task-selection/mochi-structure-closure-native/2026.12.02.1`; its `summary.json` SHA256 is `0c07270b9d29aac20865abbf4aa9a8b30380aaa6d8bc1c377c1f967ebec8d54d`. It contains59,094 train and14,784 full-validation cases, with all rendered file hashes and the2,814/704 disjoint source-task counts checked. The private verifier contract and native prompt token IDs survive exactly. The first local metadata access exposed a missing caller-side S3 initialization; the publisher now uses the same maintained `configure_coreweave_s3()` call as Doom's publisher. It failed before outputs and allocated no GPU.

The actual `--plan` also exposed a caller error in the old preset interface: `source="tasks"` counts the training population even when the chosen file is `full_validation`. [ec1f1d94a2](https://github.com/marin-community/marin/commit/ec1f1d94a271795ee0cb4051f615c162d4b3768c) uses the existing held-out binding and adds a regression. All three configuration tests pass; the four renderer/contract tests remain valid. The clean source tree hash is `9afb10a651`. The corrected real baseline CLI plan passes with20×4=80GB200 and the14,784-case evaluation population, all three fixed seeds, protected400407/tokenizer, TP1/BF16 and inherited mode3/PIECEWISE. Its private receipt is `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/proven-path-20261202/baseline-plan.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Fproven-path-20261202%2Fbaseline-plan.json)), SHA256 `4efbcd6373b9885507fadbaa649470bcba7533fe5db067d9c80528207742187b`.

Fresh hub Finelog `storage.usage` at16:53:21UTC (collector16:53:20.695, sequences24744–24747) reports500TiB quota and95.545398823TiB free,19.109079765%. Preserve provider/zone/bucket/storage-class identity, sum the three STANDARD used-byte snapshots once, and subtract from the single zone quota. Exact bounded query: `SELECT provider, zone, bucket, storage_class, metric, value_bytes, observed_at, collected_at, seq FROM "storage.usage" WHERE zone='US-EAST-08A' AND observed_at>=TIMESTAMP '2026-12-02 16:53:00' AND observed_at<TIMESTAMP '2026-12-02 16:54:00' ORDER BY seq`. The coordinator admitted the output-only baseline on this receipt; training must recheck after baseline and size the transient native-export holdings.

Coordinator message `c9d9184701bf1ee3e76997c46b6723ed` approved immediate baseline submission and registered its immutable artifact root plus descendants. The canonical CLI appends UUIDs to coordinator/attempt names; the coordinator explicitly accepted receiving the full accepted Iris root immediately for watchdog re-keying. No custom naming/submission path was introduced.

Command on source `ec1f1d94a271795ee0cb4051f615c162d4b3768c`: `python -m experiments.post_training.structure_closure.launch --version 2026.12.02.1 --preset closure-baseline --priority interactive --run`, using the established native CPU dependencies and regional credentials. Accepted16:58:12.275177UTC via hub `marin`, target08a, root `/benfeuer/users-benfeuer-checkpoints-mochi-structure-closure-closure-baseline-9afb10a651-in-fac81a19-2026.12.02.1-coordinator-a791f24c`. The full ID was immediately sent to the coordinator. Artifact root: `users/benfeuer/checkpoints/mochi-structure-closure/closure-baseline-9afb10a651-in-fac81a19@2026.12.02.1`. This is80GB200 evaluation only, INTERACTIVE, with no policy optimizer or checkpoint. At16:58:29 the hub root was pending; no GPU descendant or serving/evaluation result had yet been observed. Official completion wait is attached; monitoring ownership remains here with the coordinator's registered watchdog. Arm A training has not been submitted: its target selection and final root registration follow baseline measurement; B still requires marker calibration.

At 17:00:55 UTC, all 20 GPU tasks were running. The child is the coordinator root above plus `/users-benfeuer-checkpoints-mochi-structure-closure-closure-baseline-9afb10a651-in-fac81a19-2026.12.02.1-a6bcd04e677a`, submitted at 16:59:28.563 UTC. Native startup logs confirm all 20 Ray nodes joined with 80 GPU resources at 17:01:15; the eval driver initialized at 17:01:39. Compilation and actual evaluations remain pending observations. At 12:01 EST, auditor message `7662380a48b9fe53481b6aacc0f18d6f` approved the exact Arm A port `ec1f1d94a2`, verifying its seven experiment files, held-out binding, three-seed callbacks, export requests, transient retention and regional output enforcement. The coordinator's separate baseline registration/storage/submission approval was already in force.

## 2026-12-02 — completed native baseline, frozen targets and Arm A review

Verified completion at 22:05 UTC: the hub root succeeded with zero failures/preemptions. Its GPU child's terminal receipt reports success at **21:30:07.457 UTC**, with source `ec1f1d94a2`, tree `9afb10a651`, attempt `a6bcd04e677a`, and no optimizer/checkpoint/model export. All three evaluation dumps are present. Seed 42 wrote outputs at 20:29 UTC, seed 43 at 21:07 UTC, and seed 44 at 21:29 UTC.

The full CPU audit covers **14,784 cases per seed, 44,352 executions, 704 source tasks**. Every seed has exactly the frozen case set, all cases verified, no missing/duplicate tasks, no prompt-token mismatches, and no recomputed/native score mismatches across all five closure-region metrics. Recomputed verification scores also match. The repeated executions are not independent tasks. Response-length stops numbered 1,776 / 1,816 / 1,587 for seeds 42 / 43 / 44; these remain graded outputs, not exclusions.

Counts below are ordered **42 / 43 / 44**. The denominator is the number of constructed cases in one seed, not independent source tasks.

| Family | Cases per seed | Syntax failures | Content preserved | Trailing output |
| --- | ---: | --- | --- | --- |
| Code fence | 1,408 | 920 / 832 / 713 | 234 / 301 / 348 | 220 / 172 / 265 |
| JSON array | 2,112 | 954 / 1,150 / 1,089 | 711 / 708 / 761 | 1,072 / 955 / 951 |
| Nested JSON | 2,112 | 1,003 / 895 / 992 | 453 / 532 / 594 | 920 / 853 / 755 |
| JSON object | 2,112 | 941 / 798 / 1,109 | 739 / 850 / 483 | 1,016 / 1,227 / 871 |
| JSON string escape | 2,112 | 394 / 498 / 649 | 365 / 375 / 333 | 1,445 / 1,448 / 1,354 |
| Reasoning delimiter | 1,408 | 430 / 630 / 458 | 10 / 1 / 1 | 946 / 766 / 897 |
| Repeated opener retention | 1,408 | 657 / 792 / 770 | 359 / 265 / 246 | 365 / 191 / 125 |
| Tool delimiter | 2,112 | 528 / 543 / 776 | 1,266 / 1,257 / 1,096 | 487 / 493 / 247 |

Across all cases, syntax-complete counts are 8,957 / 8,646 / 8,228; content-preserved counts are 4,137 / 4,289 / 3,862; whole-response successes are 1,460 / 1,330 / 1,614. The conservative exact-reference-prefix early-closure diagnostic counts 186 / 198 / 177. This diagnostic does not detect every semantic premature closure. Content and trailing-output errors are substantial; syntax alone cannot select an efficacy checkpoint.

**Target decision:** every family has nonzero syntax failures in every seed. No family meets the registered three-pass ceiling exclusion rule. Retain all eight families and all 59,094 training rows, including every continuation/content/opener-retention control. The full 14,784-case evaluation remains intact. Arm A still compares its matched triplicate step-1/2 outputs to its own triplicate step 0; this baseline establishes target selection, not training efficacy.

The reproducible audit and freeze code is published at [fd555c64bd](https://github.com/marin-community/marin-logbooks/commit/fd555c64bdbe5b8bf06f951b328fbeae590b50c6): [native_baseline.py](analysis/native_baseline.py) audits the local small-file copies against the sealed validation SHA and native scorer; [freeze_targets.py](analysis/freeze_targets.py) reuses Doom's publisher from the selected Arm A worktree. Both pass explicit-file lint. The full audit ran against the existing native grader libraries in that worktree; no new generation or GPU job was used. Raw dumps total about 302 MB and remain outside the repository.

Private report: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/native-baseline-20261202/baseline-report.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Fnative-baseline-20261202%2Fbaseline-report.json)), SHA256 `5c0b190c7d88d97c603f06d18c909dff01af582beae64d2318ed99e6093316f7`. It records full per-seed family/control counts, file hashes, identity coverage and score parity.

Frozen target: `s3://marin-us-east-02a/marin/rl-data/task-selection/mochi-structure-closure-targets/2026.12.02.1`, summary SHA256 `c8ffa95429cd8043e85233b2a754ec3e7b06fdb347782f5e1ec596c8fbb41023`. The `selection-binding.json` receipt ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Ftask-selection%2Fmochi-structure-closure-targets%2F2026.12.02.1%2Fselection-binding.json)) has SHA256 `e07866db413511089e0802907476729635d3c260eb99bc206b11001ded37c370` and binds the report, source split and native parent. The target's train/validation/full-validation parquet files are **byte-identical** to that parent: train SHA256 `0be2314d4d6a95c4c633102943c5408504883b540c6714953a914ff372e62b83`, both validation files `0f37e8e7a662e3667d9df22edc358d795dc69bae60e5425e035094779b360aff`. Source-task overlap remains zero.

### Proposed Arm A configuration for pre-launch review

Full canonical Arm A preflight exposed two caller settings that the earlier generation-only preflight did not exercise. First, `trainer.dump_eval_results` is runner-owned and must not be authored in the recipe; removing the duplicate leaves the rendered value true. Second, inherited `role_topology="nvlink.domain"` attempts to fit the entire 96-GPU policy in a 64-GPU domain and is rejected before allocation. The minimal proposed change uses the existing default placement (`role_topology=None`) for training and explicitly retains the baseline's domain placement. **This gives up the per-role single-domain affinity guarantee, including serving, with unmeasured throughput impact. It needs coordinator/auditor review; it is not a placement qualification result.** No shared runtime or custom placement helper was added.

Draft source [1aaaa731c1](https://github.com/marin-community/marin/commit/1aaaa731c13680a14a65638b2676bc8df151313a), clean tree `e5f51ae473`, passes the actual canonical `--plan` and native materialized-config construction. All three configuration regression tests pass again; the four renderer/contract tests are unaffected. The draft remains two updates, batch/mini-batch 64, one completion, seed 42, staleness 0, 32,768/1,024 context/output caps, TP1/BF16, compiled mode 3/PIECEWISE, PP24/CP1/EP4, six 16-GPU engines and both-role router replay. MuonH LR is 1e-5, ordinary Adam LR 2.307692307692308e-6, clipping 0.5 and weight decay 0. The registered FTPO objective and step-0/1/2 three-seed evaluation/export/retention callbacks remain bound.

Actual draft artifact root: `users/benfeuer/checkpoints/mochi-structure-closure/closure-ftpo-e5f51ae473-in-e8a4ec08@2026.12.02.1`. Allocation is 48×4 = 192 GB200, INTERACTIVE, 120 CPU / 813 GiB RAM / 2 TiB disk per task, 72-hour job timeout. Review files are under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/native-baseline-20261202/`: `arm-a-plan.json`, `arm-a-review.json`, `arm-a-recipe.yaml`, and `arm-a-launch-review.yaml` ([launch Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Fnative-baseline-20261202%2Farm-a-launch-review.yaml)). Recipe SHA256 is `097626331bfc27a2cb7abfaf5b430d5f68efd3695bb81a5cfa4c3c209b80961c`; launch-review SHA256 is `8bcfe056267d29728d38299cf8666b476d82bd03a2e24a28a82ced0e285b7e70`. The materialized preview contains a generated review-only attempt ID; no Iris job was created and the real CLI will generate a fresh attempt.

**Not submitted.** Placement review and exact root registration are pending. The latest hub storage receipt found in the bounded 20:00–23:00 UTC query is 20:39:37 UTC, 90.9453 TiB / 18.1891% free; it is too old for the ≤30-minute admission rule. Two measured native inventories plus two HF exports total about 9.7533 TiB of payload, which is not a measured complete transient peak. Final storage/peak-budget admission remains with the coordinator. Canonical Micro210 and six-execution BFCL-Parity initializer baselines remain outstanding in the protocol, and B still requires its train-only marker calibration. The calibrated numerical gate already passes existing v11 data and was not tightened again.


### 2026-12-02 17:35 EST — Placement approved; fresh storage and timing reference

Coordinator approved source `1aaaa731c1`, default `role_topology=None`, and the unchanged PP24/192-GB200 geometry (Rhizome `2b0f2926ee39af2d42f42e8eb379f051`). Use INTERACTIVE, inherited72h timeout, and canonical artifact submission. Exact artifact root remains `users/benfeuer/checkpoints/mochi-structure-closure/closure-ftpo-e5f51ae473-in-e8a4ec08@2026.12.02.1`; send the generated Iris UUID name immediately after acceptance. No training submission yet.

Storage collector [46985200615](https://github.com/marin-community/marin/actions/runs/46985200615) succeeded. Hub `storage.usage`, sample22:28:31 UTC, seq24858–24861: quota549755813888000B; used42218011709725B hero,409783166435765B marin,2210277913862B rhoarnet. Free86.897087TiB/17.379417%. The coordinator explicitly relays the user's temporary10% line and approves admission; this is a deliberate launch-specific override of the earlier15% rule, not a claim that the older peak inequality passed. Sequential A/B retention and archive obligations remain.

Doom S1 reference from hub Finelog `log`, taskkey suffix`a780bde9cd33/0:0`, November25 train `WANDB_MIRROR` steps1/2:

| Metric | Step1 | Step2 |
| --- | ---: | ---: |
| Full `timing/step`,s |6780.725809|5865.915375|
| `async/performance/core_seconds`,s |3224.913908|2400.659288|
| `timing/eval`,s |2605.533496|2518.558975|
| `timing/save_checkpoints`,s |949.943712|946.351862|
| Generated response tokens |542798|565849|
| Rollout wait,s |2540.277658|2279.080549|
| Response tokens / rollout wait,tok/s |213.676642|248.279509|
| `vllm/median_generation_throughput` |16.415513|15.312956|

Reference uses112GB200, PP12 policy48 +64 serving GPUs,32K response budget. Closure uses192GB200, PP24 policy96 +96 serving GPUs,1K response budget; report this limitation with comparisons. The coordinator requires timing/serving reports for first three states, stopping/reporting above1.5×reference without silent tuning. Closure has step0 evaluation plus two optimizer updates; no third update is added. Full timing includes44,352-response closure evaluations versus128-response Doom pilots. Requested confirmation of core timing as the placement stop metric, reporting full wall/eval/save separately; no threshold has been silently redefined.

A CPU credential check found `WANDB_API_KEY` unavailable through the named secret resolver or environment, including after loading the established CoreWeave credential file; no local netrc exists. The inherited logger requires this key at runtime. Requested the coordinator's established credential reference/location without plaintext transfer; no logger/config change or GPU submission while this is unresolved.


### 2026-12-02 17:44 EST — Arm A submitted through the proven path

Coordinator confirmed the subtractive stop metric and provided the established local credential reference (`186d4187cb827c246f5e0a0f0b509e15`). Required W&B/HF credential presence was verified without printing values; canonical Iris secret inheritance and logger remain unchanged.

Canonical artifact CLI accepted Arm A at **22:43:36.391244 UTC**. Exact Iris coordinator root:
`/benfeuer/users-benfeuer-checkpoints-mochi-structure-closure-closure-ftpo-e5f51ae473-in-e8a4ec08-2026.12.02.1-coordinator-661f9c01`.

Clean source`1aaaa731c1`,192GB200 on08a via marin hub, PP24/CP1/EP4/TP1 policy96 +six16-GPU BF16/TP1 serving engines, default placement, INTERACTIVE,72h timeout. Root and descendants sent immediately to coordinator for watchdog binding and to auditor. Initial controller signal is pending, zero failures/preemptions; no optimizer or evaluation completion is claimed. Official Iris completion wait attached, monitoring owner remains this session.

Stop rule uses exactly `timing/step − timing/eval − timing/save_checkpoints`, not the separately emitted approximate `async/performance/core_seconds`: matching Doom updates1/2 are3225.248601/2401.004538s, giving1.5×limits4837.872902/3601.506806s. Report fullwall/eval/save, response tokens divided by rollout wait, and all available serving metrics separately. Step0 evaluation plus two optimizer updates remain the full experiment; no extra update or silent tuning.


### 2026-12-02 20:06 EST — Step0 evaluation continues; update timing unavailable

Iris hub reports coordinator`661f9c01` running at01:05:54 UTC December3, zero failures/preemptions, elapsed2h21m52s. Step0 evaluation began23:01:49 UTC. Latest progress records at01:04:53/01:05:01/01:05:03 show1598/14784 and585/14784 and587/14784, elapsed7380s. These are **unlabeled progress reporters**, not sealed seed-specific results; do not assign seed labels or sum them as verified coverage. Source confirms primary evaluation and the two additional profiles execute concurrently in one shared evaluation pool, each with its own generic progress reporter.

No completed evaluation/train `WANDB_MIRROR` exists in the checked root/descendant logs from submission through01:05Z; only startup metrics. Thus step0 results are pending and update1 subtractive `core_seconds` is **unavailable**. No pass/fail against4837.872902s can be claimed. Serving continues processing requests, but individual worker throughput snapshots are not a measured whole-rollout rate. Evaluation is unexpectedly slow; completion/runtime projection needs review. No tuning, cancellation, new GPU job or resubmission occurred.

Posted milestone [comment7363962364](https://github.com/marin-community/marin-logbooks/issues/104#issuecomment-7363962364) and sent same status to coordinator (`a85c698505597738958c1ed96cab6d96`, source clarification`f7fbade9867f49083831a7a61201cd5e`). The earlier queued self-follow-up did not execute between turns and is not a reliable autonomous wakeup. Monitoring state records that failure; do not reuse that mechanism or claim scheduled checks from it. The registered coordinator watchdog remains the external liveness source.


### 2026-12-02 20:34 EST — Serial retention backpressure; baseline admission restored

The slowdown is evaluation admission backpressure from required synchronous trajectory retention. In the 01:00–01:10 UTC December 3 window, hub `telemetry_v1.marinskyrl` has 10,312 current request-count snapshots across all 96 serving workers: 87.44% of observed snapshots have zero running requests, the sum of per-engine mean running requests is 13.10, and every waiting-request snapshot is zero. These are serving request gauges, not physical GPU utilization; publication losses mean they are observed samples rather than complete time coverage. Iris hardware utilization is null for this run, so it supplies no contrary utilization evidence.

A live thread dump of rollout worker 21128 shows its retention thread waiting at `SharedTrajectorySink.retain → ray.get`. The shared `TrajectorySink` actor 19165 is waiting in `retain → _retain_locked → _publish_queued → ProcessTrajectoryPublisher.execute`, under the sink's single lock. `required=True` makes this publication synchronous. Evaluation only releases its admission slot after the worker finishes this retention call. The baseline admitted all 14,784 requests; training inherited 1,024 shared across three concurrent profiles. Baseline serving could be fed before the same sink drained, whereas the smaller pool was backpressured by that sink.

The baseline comparison is more specific than the initial 38-minute claim: primary seed42 measured 11,501.737 seconds; seed43/44 admission completion times were 2,272.948/1,251.277 seconds. `Generation.evaluation_patch(answer_count)` explicitly sets admission to the full answer count; `Training.evaluation_patch` is empty. Both use 32 rollout workers. Both actual submitted retention configurations include train and eval with `required=True`; eval sampling logprobs are already null, so requesting top-32 eval logprobs is not the demonstrated cause.

Coordinator ruling `98a15afb30b6ed7b0920a7337a9348fa`: **keep train and eval retention**, preserving the user's complete rollout/verifier visibility directive. The proposed train-only retention restriction was not applied. Restore admission to the proven baseline's 14,784 with no shared-runtime change. The measured baseline host peak is 90.332 GiB across all 20 task attempts at that admission; old Arm A peaked at 103.855 GiB across 48 attempts. The request remains 813 GiB. Baseline has no resident policy/reference state or R3 evaluation payload, so its peak is admission evidence, not a direct measurement of replacement peak memory.

At 01:29:09 UTC, `iris-cancel-own` cancelled only the exact owned coordinator `661f9c01`. The root and child were confirmed killed. Required retention is unchanged. Source `17db17089c` changes one recipe parameter, `trajectory_runner.max_concurrent_tasks: 1024 → 14784`; the recipe comparison confirms all other parameters are identical. Required lint, three existing configuration regressions and canonical CPU preflight pass.

Replacement accepted at **01:31:49.924159 UTC**, INTERACTIVE, 72-hour timeout, 192 GB200 with unchanged PP24/TP1/BF16 and compiled serving. Exact Iris root:
`/benfeuer/users-benfeuer-checkpoints-mochi-structure-closure-closure-ftpo-0e6bf4328e-in-e8a4ec08-2026.12.02.1-coordinator-2b8a3243`.

The new source hash gives fresh checkpoint/output storage; declared recipe and frozen dataset versions remain 2026.12.02.1. No old partial step0 result or checkpoint seeds this attempt. The exact root was sent to coordinator and auditor. Initial root state is running with zero failures/preemptions; replacement performance, memory peak, step0 result and optimizer core timings remain pending. Report remaining sink-drain time separately rather than changing retention or shared runtime silently.

Evidence packet: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/eval-slowdown-20261203/summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Feval-slowdown-20261203%2Fsummary.json)); sibling files hold raw stacks, gauge aggregates, baseline metrics, memory inventory and guarded cancellation receipts. [Issue milestone](https://github.com/marin-community/marin-logbooks/issues/104#issuecomment-7364486782).


### 2026-12-03 04:56 EST — Step0 preserved; R3 conflicts with closure repair before update1

Replacement attempt `abfb8a29e12e` completed all three step0 evaluations at09:40:30 UTC. Independent frozen-bank audit verifies44,352/44,352 records:14,784 exact task IDs per seed,704 source tasks, identical prompt tokens, no duplicates/unscored cases, and zero recomputed-native-score mismatches. Native mean scores for42/43/44 are0.279288420/0.289434524/0.261093074; mean0.276605339. Dump SHA256s:

- 42: `069876af688caad709ccf5711280c5a53857e271494d29cb9ada603da2415ead`
- 43: `1bc32360d10fc4c2a970b78332534df5ad3f94121e7f33a3cb76c9ee7f0a49d2`
- 44: `c63c0a8eb0f8bbe01c7cd448d0fc6da2198fd4c8a2f93f7b9c770439b1ab4d11`

These full dumps are already in the durable run output, outside TTL storage. Audit SHA256`500f2cca04b05e8c8d81d86b3219b955b4a0cc52a4f300f696efee1341d6c5b2`; summary, audit, exception and complete metric projection are preserved at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/arm-a-failure-20261203/` ([Filer summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Farm-a-failure-20261203%2Farm-a-failure-summary.json)).

Startup evaluation wall was13,571.64156s (3h46m12s). Update1 began09:40:31.760Z and collected64 rollout groups in317.04s. `convert_to_training_input` failed in0.44s at09:45:49.252Z; failed-step wall317.49s. No optimizer update, weight sync or checkpoint stage was entered. **Completed update1 core_seconds is unavailable**, so317.49s is not a passing result against4837.87s. Update2 was not reached. Retention ledger preserves64 `train:1` records (204,676B), and no checkpoint prefix exists.

Exact driver exception: `ValueError: Closure repair training does not support sampled-token auxiliary channels`. Its traceback is `convert_rollout_groups_to_training_input → convert_to_training_input`, whose suffix-repair guard rejects non-null routed experts. Actual serving captures routes and both policy/reference replay are enabled; the runtime resolved384 experts at conversion, which only happens when route data is present. The proven-path port kept R3 but omitted the archived repair-route mapping from `2ff9f72021`. This combined path was not exercised by the earlier configuration tests.

By09:48:26Z, coordinator`2b8a3243` had also FAILED: root task exit3; one cumulative task failure exceeds limit0. The child has no replacement descendant. No automatic retry is pending, and no cancellation/resubmission was performed during diagnosis. [Issue diagnosis](https://github.com/marin-community/marin-logbooks/issues/104#issuecomment-7374412890).

Coordinator `84223c27ebc88feb37f04e29b3aed327` holds resubmission until ACK of one proposal: correct repaired-suffix routing with numerical consequences, reuse of the valid step0 evidence, and a tiny before/after conversion regression. Local proposal work may not launch GPU work. Keep R3 and all train/eval visibility unless explicitly approved otherwise.


### 2026-12-03 05:12 EST — Repair-route candidate and step0 reuse proposed; launch held

[Marin candidate 87f0c59c9e](https://github.com/marin-community/marin/commit/87f0c59c9e74ebf3626ffa2f9baa1c8fc6de547b) retains R3, maps captured routes only before each verified repair boundary, and fills the synthetic suffix with the existing zero sentinel. The replay worker recomputes native routes at sentinel positions. It preserves all routes on unchanged responses, the model-determined int16 dtype for384 experts, and original rollout arrays. This ports the missing scientific helper/integration from2ff9f72021 without its batch-collation refactor or launch plumbing. Shaping, span-tag and loop-advantage repair guards remain.

The synthetic suffix has no serving logprob or route to replay. Policy/reference route it natively; equivalence is unmeasured. The operational k3 gate measured on original generated answers does not certify counterfactual repair-token equivalence. The conversion fixture exercises the real trainer: before this patch both captured-route cases fail with the production ValueError while both native-route cases pass. Afterward all five focused tests pass, including shorter/longer repaired responses. Batch-assembly plus replay-plumbing suites pass73 tests; configuration suite passes3. The affected-test runner passes45 other tests, but cannot collect the configuration file in its workspace environment without optional omegaconf; the separate3-test run supplies the runtime import paths/dependencies. Required lint passes. No GPU training validation is claimed.

Reuse the audited abfb8a29e12e initial-policy panel, bound to the same protected SFT model, tokenizer and frozen validation/target hashes. Both initial-evaluation triggers are disabled, but all three seeds remain after each update; a real callback-event probe yields[false,true,true] for step0/update1/update2 on both callbacks. Start with fresh optimizer state from SFT, since the failed attempt made no update or checkpoint. Count the reused initial SFT checkpoint exactly once in later scientific selection and do not relabel its outputs as new-attempt generations. Frozen data remains2026.12.02.1. The training recipe has fresh revision2026.12.03.1.

Canonical preflight on clean source87f0c59c9e passes with zero guards/gaps. Proposed artifact: `users/benfeuer/checkpoints/mochi-structure-closure/closure-ftpo-7650b682e6-in-e8a4ec08@2026.12.03.1`;192GB200, PP24/TP1/BF16, default placement, mode3/PIECEWISE, admission14784, required train+eval retention. Future approved submission remains INTERACTIVE/72h. No new job was submitted or failed root cancelled. Fresh storage and exact registration remain prelaunch requirements after ACK.

[One proposal posted to #104](https://github.com/marin-community/marin-logbooks/issues/104#issuecomment-7374854139), sent to coordinator as2ec57badd5afceeadb746a64fa7dd500 and auditor as3479164ea032bb89c51e91dcac71006a. Delivery means queued, not read or approved. Resubmission is HELD pending the coordinator's explicit ACK. Proposal manifest SHA256`42832509960383e13e47dff5d8f64fa6e4a7df925b2ca9b94e5ec37589a8278b`: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/arm-a-repair-proposal-20261203/closure-repair-proposal.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Farm-a-repair-proposal-20261203%2Fclosure-repair-proposal.json)). Siblings preserve the before/after logs, checks, resolved proposed launch and canonical plan. Full response dumps remain in the prior durable run output.


### 2026-12-03 05:27 EST — Recovery ACK received; fresh storage admission fails

Auditor fb925bd7 approved87f0c59c9e and coordinator eba5897bfce7d4ff682ee6f1a2723dfb ACKed the one recovery proposal: keep R3, prefix replay/native synthetic-suffix routing, reuse audited abfb8a29e12e step0, fresh2026.12.03.1 recipe. Native synthetic-suffix serving equivalence remains an explicitly accepted, unmeasured limitation. The coordinator requires fresh storage, an estimate of this run's writes and>10% free through the run before INTERACTIVE/72h submission. No further scientific change is requested.

[Collector47085378746](https://github.com/marin-community/marin/actions/runs/47085378746) succeeded. Hub `storage.usage` sample10:23:08.641UTC, seq25124–25127:500TiB quota; used438,496,773,423,120B marin,42,224,987,433,458B hero and2,210,277,913,862B rhoarnet. Free60.775869TiB/12.155174%, only10.775869TiB above the50TiB floor. Previous08:48:10.637UTC sample had68.771629TiB free. The interval's zone growth is5.051722TiB/h; the coordinator attributes the burn to another writer. Continuing that observed trend reaches the floor in2.133108h even without this run. This is a projection, not a guarantee that growth continues.

The existing read-only footprint inventory gives a conservative native analogue4,316,150,039,498B and HF analogue1,070,990,318,666B. Two native checkpoints and two HF exports total9.799151TiB payload before transients. A12TiB planning reservation includes contingency; it is not an empirically measured full transient peak. At current growth, a12h planning horizon requires122.620669TiB start-free (50TiB floor+12TiB own reservation+60.620669TiB projected external growth),61.844800TiB more than measured. The two post-update panels alone would take7.539801h at the previous step0 wall, before startup, updates, checkpoints and export. The72h timeout is not the runtime estimate. Even the payload-only reservation leaves less than1TiB margin before external growth.

Admission therefore FAILS. No new job, cancellation, checkpoint deletion, retention change or source change occurred. Coordinator was sent the numbers as b645634066cdd9ea780766eef7608601. Need capacity freed and/or external growth stopped or bounded, followed by a fresh collector and recalculation. Preserve the approved source/root and all original experiment settings while waiting.

Evidence: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/arm-a-repair-proposal-20261203/recovery-storage-admission-20261203.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Farm-a-repair-proposal-20261203%2Frecovery-storage-admission-20261203.json)); sibling `recovery-storage-samples-20261203.jsonl` preserves the complete provider/zone/bucket/storage-class snapshots. Query: hub Finelog, observed_at in[2026-12-03 08:00:00,11:00:00), zoneUS-EAST-08A, ORDER BY observed_at DESC,seq DESC LIMIT32. Sum each bucket's STANDARD used snapshot once per collected_at; subtract from the single quota snapshot.


### 2026-12-03 05:32 EST — Storage gate withdrawn; approved recovery submitted

Coordinator message `0e4221c3cdfae39c11b975dee34933c0` explicitly withdraws the through-run 10% condition as an invented gate and relays the user's ruling that the 10% threshold must not block work. Storage pressure is handled separately. This changes the admission instruction; the preceding measured storage projection remains valid and is not relabeled PASS. No storage was deleted or retention changed.

The canonical artifact CLI accepted recovery at **10:31:57.820506 UTC**, exit 0, clean approved source `87f0c59c9e74ebf3626ffa2f9baa1c8fc6de547b`. Exact Iris root:
`/benfeuer/users-benfeuer-checkpoints-mochi-structure-closure-closure-ftpo-7650b682e6-in-e8a4ec08-2026.12.03.1-coordinator-08751e78`.
Artifact: `users/benfeuer/checkpoints/mochi-structure-closure/closure-ftpo-7650b682e6-in-e8a4ec08@2026.12.03.1`.

The unchanged approved allocation is 192 GB200 on cw-us-east-08a via the Marin hub, INTERACTIVE, 72h; PP24/TP1/BF16, default placement, compiled mode 3/PIECEWISE, evaluation admission 14,784 and required train+eval retention. R3 remains on; captured prefixes are replayed and synthetic suffixes use native routing. Synthetic-suffix numerical equivalence remains **unmeasured**, and the original-answer k3 gate does not certify those tokens. Reuse the 44,352 audited initial-policy outputs from abfb8a29e12e; both initial-evaluation triggers are off and all three seeds remain at updates 1 and 2. No optimizer state is resumed.

The full UUID root was sent immediately to coordinator (`ff5da02b650c41c06377c3a63ebefd3b`) for watchdog registration and auditor (`1c1c583adbcea3f6ef9e98cc4b2bef0e`). Initial Iris read reports root running with zero failures/preemptions. Child `aef05ebdddba` was created at 10:32:48 UTC and is pending on peer 08a. No optimizer, post-update eval or checkpoint success is claimed.

Monitoring state is `scratch/20261203_103157_monitoring_state.json` in the external task directory; the old failed root's state links forward to it. Source snapshot and full submission output are preserved there. Keep the matching update-1/update-2 core limits 4837.872902/3601.506806s, using `timing/step − timing/eval − timing/save_checkpoints`; report full wall, eval, save and serving tokens/rollout wait separately. No silent tuning or automatic resubmission is authorized. The prior self-follow-up timer is known unreliable and is not rearmed.


### 2026-12-03 06:30 EST — First optimizer update and checkpoint complete; evaluation running

A user-requested bounded status check at 11:28–11:30 UTC found root `08751e78` and child `aef05ebdddba` RUNNING, zero failures/preemptions. Startup reused the prior initial-policy panel as intended: after initial weight sync, step-1 rollout admission began at 10:50:39 UTC without initial evaluation. The previous failing conversion returned successfully in 0.69s with 384-expert captured routes.

The first optimizer update completed at **11:13:00.051 UTC** and serving weight sync at **11:13:05.859 UTC**. Forward/reference scoring took 690.59s, policy training 342.42s, and the full training window 1033.31s. The 64 rollouts produced 15,037 response tokens in 306.985s (48.982849 tokens/s); Doom S1 reference is 213.676642 tokens/s, with a 32K response budget versus closure's 1K and different first-request compilation/length overhead. Do not infer a controlled throughput ratio from those different workloads. No tuning occurred.

The checkpoint-save phase finished at 11:27:17 UTC after 851.01s. An independent `fsutil cat --raw` read of the new run's `checkpoints/latest_ckpt_global_step.txt` returned **1**, verifying a committed native checkpoint. Post-update three-seed evaluation began at 11:27:17.355 UTC and remains incomplete. Step 2 has not begun. The full step-1 mirror/timing record is not emitted until callbacks finish, so **final subtractive core_seconds remains unavailable**; no PASS against 4837.872902s is claimed from partial timers.

Logged objective diagnostics: FTPO active-example fraction 0.09375, final loss 6.2106625, replay hit fraction 1.0 and sentinel fraction 0.0174127. These confirm execution and masked routing, not native synthetic-suffix numerical equivalence or improved held-out performance. The audited initial-policy mean remains 0.276605339; no trained-policy score is available yet.

Progress receipt: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/arm-a-repair-proposal-20261203/arm-a-update1-progress-20261203.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Farm-a-repair-proposal-20261203%2Farm-a-update1-progress-20261203.json)). Coordinator notified as `5d3aa1c8228671fd9acb4d1f032dc145`.

Coordinator `07e2e24c0d84585d279d5028cf2548a2` confirmed root registration, killed the attached local Iris wait under the house rule that blocking waits count as pollers, and owns milestone/failure wakes through watchdog/codex-relaunch. This status read does not rearm any local wait or timer. Active monitoring state records that handoff and the pending final timing/evaluation checks.


### 2026-12-03 06:58 EST — Longer schedule conditionally approved; B cluster smoke launched in parallel

The user requested a longer matched A/B budget, Auditor review, and B cluster smokes while approval proceeds, explicitly waiving the prior GPU ceiling and requiring INTERACTIVE for all work. The source of the prior two-step budget is Snowball `2026.10.13.18`: its pinned comparison purpose is literally a two-update full-pipeline smoke. It was carried into the December1 design without Mochi learning-curve evidence; both current two-step arms are now classified as plumbing pilots.

The longer proposal is **100 updates /6,400 prompt draws per arm**, fresh identical SFT and optimizer state, with baseline plus learning-curve points20/40/50/60/80/100. Intermediate monitor panels are2,048 cases at three seeds; full14,784×3 panels at50/100 supply those monitor slices without duplicate generation. Primary endpoint100 is fixed; only50/100 are eligible trained selections, with initial SFT fallback if neither passes the fixed closure/content/capability gates. The full numeric selection rule and earliest-checkpoint tie-break are in DESIGN. Proposed72h per arm and measured pilot timings inform a55–65h planning range, not a convergence or completion guarantee.

Auditor `8c4827e41dd5c4fec7b56cd2a96cbbce` conditionally approved this core design with four revisions. The updated DESIGN adopts every20 monitor cadence, one rolling native state plus protected50 until HF seals (including explicit atomic-save transient accounting), prelaunch artifact/penalty freeze, and monitor/full identity/scoring checks. Final long-arm locking still requires both completed pilot timings, B's train-only gradient calibration, common effective runtime/sampler seed42, and tested20/40/50/60/80/100 event scheduling. Existing profiles cannot express arbitrary per-profile intervals; no accidental full-panel evaluation every20 is allowed. No long arm is submitted.

Frozen monitor manifest SHA256 `d12735be9dd11f3fb80f198ef23c836ccfc99553ee9ff0e4d451aec9645f637a` covers all704 source tasks, two or three cases each, with all eight families and five controls. Unit regression passes for manifest order, profile-seed binding, prompt-token hashes and unchanged native grading fields. Independent re-audit of all6,144 extracted baseline records passes with zero prompt/grade mismatches. Seed identity comes from the pinned launch/profile metadata because native rows have no seed field. Identical GPU batching/generation between standalone and full panels is unmeasured; primary comparisons use the full panels. Manifest, parquet and audit are stored under `data/learning-curve-monitor-20261203-v1` in the task's08a prefix. Measured actual A native checkpoint1 is4,290,925,653,972B/107objects (3.90TiB).

B smoke source `61e043ecad` adds a canonical `@rl_build_options` entrypoint through `adopted_round_rl`, without standalone launch plumbing. It freezes256 train-only cases,32 per family, with exact validation task-ID disjointness, and runs two full64-row regular-RL updates with provisional marker p0.10, captured routes, native checkpointing, zero evaluation and no HF export. The B recipe incorrectly copied FTPO's positive top32 logprob request; the strict preflight rejected it, and regular RL now requests chosen-token-only logprobs0. Native preflight, required lint and66 existing batch-assembly tests pass. This smoke does not choose final p. Its campaign run seed is20261020, while pool selection uses42; this difference is explicit and must be eliminated for matched long arms.

V1 root `/benfeuer/mochi-structure-closure-marker-smoke-20261203-v1` submitted11:49:22UTC but its CPU coordinator failed before any GPU child: inherited unused remote task-session configuration required `DAYTONA_EVAL_API_KEY`. Source `bb170b05bb24c86a5651bec3bdf6c626f677327a` removes unused remote judge/Daytona task-session settings. Actual `config_task_environment` preflight now passes, with no secret values printed. No unrelated credentials were fetched. The retry uses fresh RL artifact revision2026.12.03.2 and fresh root `/benfeuer/mochi-structure-closure-marker-smoke-20261203-v2`, submitted11:55:24UTC. The campaign's explicit coordinator name is literal; there is no CLI UUID suffix. Both names were sent before submission and exact accepted roots reported afterward to Coordinator and Auditor.

V2's CPU coordinator passed the failing stage and submitted the192-GB200 child at11:56:50UTC: `/benfeuer/mochi-structure-closure-marker-smoke-20261203-v2/mochi-structure-closure-marker-smoke-2026.12.03.2-a80b6d4c6a22`. Fullbatch64, two updates, PP24/TP1/BF16, mode3/PIECEWISE, INTERACTIVE, inherited48h timeout and0retries; projected smoke1–2h plus startup/checkpoint remains unmeasured. Required train+eval visibility is preserved. This runs alongside A under the user's GPU-ceiling override. No smoke success or marker-gradient calibration is claimed from submission. The watchdog/coordinator owns milestone/failure wakes; no local blocking wait or poller is installed. Auditor now receives direct CCs on every milestone, blocker and registration request.


### 2026-12-03 07:25 EST — Protocol approved; B smoke moved to the shared qualified runtime

Auditor `9df29ded0f1c81e7904184d751b1baf0` **APPROVED** the revised100-update protocol at78a6b110, with its explicit readiness conditions before long-arm launch: train-only B penalty calibration, completed A/B pilot timings, common runtime/seed42, and tested nonuniform event cadence. The design review request is complete; no long arm is launched.

The Bv2 GPU child later failed at11:59:09UTC while constructing SourceTaskDataset, before model initialization or any optimizer update. Its frozen native TaskSpecs are schema0.31, while the legacy campaign checkout supports0.30. My preflight validated configuration but omitted actual task construction; this missed an error detectable without GPUs. V1 and V2 roots are terminal with no leaked GPU jobs. Neither is a successful smoke.

The legacy long_loop campaign code has been consolidated into the maintained `mochi_rl.py` Preset/Recipe path on the source used by A. Isolating a schema file would require incompatible grader/runtime changes. The recovery therefore uses a dedicated worktree/branch based directly on qualified A source87f0c59c9e and adds only a51-line experiment preset; it does not relabel the schema, relax validators, transplant libraries or add launch plumbing. New source `3c198c3473f8b286cab8cff7a2829ef9175e9729` is on `codex/104-marker-smoke-current`; vendored runtime tree72b9c3fd2a13273284705c5e9e6e99f39eef7025 is identical to A. Seed42 is explicit. The objective is regular reward-advantage RL with batch normalization and provisional marker p0.10; the FTPO branch/config is removed, chosen-token logprobs0 retained, other shaping zero. Model/tokenizer, optimizer, PP24/TP1/BF16 geometry, compiled serving and required train+eval retention match A.

Before retrying, the actual composed launch and driver validation pass, followed by the real SourceTaskDataset constructor on all256 fixture rows, with the pinned tokenizer, schema0.31 and backend secret resolution. Dataset construction drops zero rows. The shared-runtime batch-assembly suite passes69 tests and required lint passes. The same fixture was published through the maintained typed task-selection builder, which validates every native TaskSpec and creates its selection identity manifest; no task or prompt content was changed. This closes both the schema mismatch and actual trainer-seed mismatch identified for the older smoke.

Canonical CLI accepted v3 at12:20:59.770968UTC. Exact root:
`/benfeuer/users-benfeuer-checkpoints-mochi-structure-closure-closure-marker-smoke-e9cca393c8-in-45179420-2026.12.03.3-coordinator-d03b3a7c`.
Artifact `users/benfeuer/checkpoints/mochi-structure-closure/closure-marker-smoke-e9cca393c8-in-45179420@2026.12.03.3`;192GB200 INTERACTIVE, inherited72h bound, two full64-row updates, seed42, p0.10 provisional, zero eval/no HF export. Initial root read12:21:23UTC is pending on08a with zero failures; no GPU startup or optimizer success is inferred from submission. Exact family was sent before submit; accepted UUID root sent immediately to Coordinator (`da58ee9e7f87c011761931ce516e691c`) and Auditor (`5072d72b68173f79511a2f73a5107c8a`).

State: `scratch/20261203_122059_marker_smoke_state.json`. Native preflight logs,69-test result and submission receipt are under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/analysis/marker-smoke-20261203/` ([Filer receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-structure-closure%2Fanalysis%2Fmarker-smoke-20261203%2Fmarker-smoke-v3-submission-receipt.json)). Watchdog/coordinator wake ownership remains; no local poller or blocking job wait is installed. Native synthetic-suffix numerical equivalence remains an unmeasured A limitation; marker p0.10 is not a final calibration receipt for B.


V3 startup follow-up: GPU child `a66209b08182` created12:22:01UTC. At12:26:38UTC it is RUNNING with48/48 tasks, zero failures/preemptions. Actual cluster log12:24:25.824UTC confirms `Total dataset size: 256`, passing the stage that killed v2. Model/optimizer smoke completion remains pending; no local wait or timer is armed.


## 2026-12-03 — B smoke completes, but marker coverage fails qualification

The source3c198c3473f8b286cab8cff7a2829ef9175e9729 smoke root coordinator-d03b3a7c and GPU child a66209b08182 succeeded with48/48 tasks, zero failures/preemptions, trainer seed42 and the same vendored runtime tree as A. Two64-row optimizer updates and both native saves completed. The terminal manifest reports succeeded, finished13:31:45Z; native latest checkpoint marker is2. No evaluation or HF export was requested.

| Update | Full step | Eval | Native save | Subtractive core | Response tokens / rollout time |
| --- | --- | --- | --- | --- | --- |
| 1 | 1843.388 s | 0 | 836.710 s | 1006.678 s | 13,750 /319.790 s =43.00 tokens/s |
| 2 | 1193.491 s | 0 | 862.666 s | 330.825 s | 12,614 /311.890 s =40.44 tokens/s |

Core uses the agreed full-step minus eval minus save definition, rather than the slightly different emitted async core metric. Warm forward/policy times are3.106/9.563 seconds, versus371.806/308.911 at the cold first update. Raw gradient norms8.487 and4.375 show optimizer signal, not marker signal or learning benefit. Training verifier scores0.296875/0.15625 are not held-out comparisons.

Both batches have zero reasoning-span incidence, zero reasoning penalty and zero marker credit. Pinned model_clients.py's assistant-prefix path bypasses the chat parser and constructs results without reasoning violation/location evidence. task_worker.py explicitly rejects reasoning_markup=reject for this transport because rejection cannot fire. Therefore this is regular-RL/checkpoint plumbing PASS only; marker mechanism qualification and train-only p calibration remain incomplete. A successful process exit must not be substituted for that qualification.

The exact terminal artifact is `users/benfeuer/checkpoints/mochi-structure-closure/closure-marker-smoke-e9cca393c8-in-45179420@2026.12.03.3`. B's local state now records succeeded, two updates, checkpoint2 and no mechanism qualification. Coordinator and auditor received the result and the wiring diagnosis. No further job was submitted.

## 2026-12-03 — Expand the design to normal agent tool execution

The user identified ordinary SWE-bench Science evaluation as the motivating failure context and asked whether the current synthetic data elicits that failure without assistant-prefill continuation. The existing baseline does not answer that question. It measures completion of supplied partial answers, not normal agent generation or successful tool dispatch. The subsequent auditor review calls for expanded normal-chat coverage while preserving every conventional closure and capability guard; new long arms and smokes remain held for review.

A reproducible observational classifier now separates parsed channel placement, strict tool JSON validity, envelope completeness, tag completion, finish reason and historical raw-token availability. Two behavioral fixture tests pass. The private diagnostic source/receipt is kept outside this public branch; neither raw contexts nor restricted report links are published here. Historical raw token IDs are absent in the inspected source attempts. This prevents exact historical parser replay and means a reconstructed missing closer must not be presented as observed raw text.

The serving revision893498dcec776802e1d892e4fafe331ddb5aea3d's multi-think plugin uses different tool-handoff behavior for streaming and non-streaming extraction. A controlled execution of the pinned scanner source confirms that the same reconstructed unclosed-span fixture routes its tool tag differently under those settings; inserting the native closer routes it to content in either case. This is a source-level scanner check, not a full Hermes/engine replay and not recovery of the original completion. Full parser/request-mode replay remains a qualification item.

DESIGN.md now proposes a second normal-chat stratum, a fixed32+32 draw mixture per64-row update, explicit reasoning-to-tool and JSON/action sub-modes, source-disjoint agentic training/generalization data, and a separate protocol evaluation panel at all seven curve points. Already-inspected Science contexts are development diagnostics. Both arms must use the same pinned real chat/parser path for this stratum; the conventional prefix-continuation panel remains intact. FTPO repairs require preserved sampled payload and verified authorized action; B's local credit needs observed sampled-token evidence and train-only calibration. Parser/runtime improvements require unchanged-weight baselines shared by both arms and cannot count as RL gains.

The100-update horizon, seeds42/43/44, conventional monitor/full panels and content/capability gates remain. The new mixture and protocol gates are proposals requiring coordinator/auditor review, fresh panel manifests, measured natural-generation incidence and revised runtime estimates. Existing audited step0 data can cover only unchanged conventional inputs. The running narrow A pilot remains separately identified; this redesign neither cancels nor extends it. No new GPU job, background poller or blocking Iris wait is started.


## 2026-12-03 — Auditor approves expanded design with category-specific qualification

Auditor review5706259135a855daa7905454e4daa20e approves the expanded design at bdb53ff1, including the proposed protocol thresholds, and adds two readiness requirements. Freeze an independent three-seed baseline with at least20 observed failures before applying the relative reduction gate; report absolute percentage-point change and distinct affected sources, keeping repeated evaluation seeds clustered. An undersized baseline requires reviewed panel revision, not silent selection by failures.

Training qualification must show nonzero learning signal in both content-only and reasoning-only failure categories for both arms. For A this means verified bounded content repairs and reasoning-transition repairs with nonzero learner contribution in each category. For B, content-only failures need outcome-reward gradient signal; eligible premature-opener failures need localized marker signal. A nonzero total gradient or outcome score is insufficient, and the reasoning marker must not be represented as a localizer of arbitrary JSON defects.

DESIGN.md records these checks explicitly. Design approval is separate from launch approval: pinned full parser/mode replay, frozen source-disjoint data/panels, measured panel overhead, train-only calibration and materialized matching receipts remain outstanding. The historical serving source config pins vLLM47a8e415bff17b9376f02d9b92edcc67e962eaee. Inspection of its Hermes extraction confirms that any invalid JSON block or missing name/arguments aborts the entire non-streaming tool extraction and returns the original text, so multiple well-formed blocks elsewhere in a response do not establish successful parsing. That source inspection is not full engine replay. No new Iris job, restart, local wait or poller was started.


## 2026-12-03 — A update1 timing passes; regional parser job registered

Bounded Iris inspection finds root08751e78 still running with zero failures/preemptions. Its update1 mirror reports full16363.159760 seconds, evaluation14164.793472 and save851.007831. The agreed subtractive core is **1347.358457 seconds**, below4837.872902, so the matching step-time stop rule passes. Rollout remains15037 response tokens/306.985456 seconds,48.98 tokens/second. Do not substitute emitted async core1346.827523 for the subtractive definition.

The three evaluation profiles report scores42=0.2818587662,43=0.2912608225,44=0.2635957792, mean0.2789051227, versus reused initial mean0.2766053391; delta0.2300 percentage points. All three mirror verifier-score coverage fields are1.0. Raw dump identity and row-level gates have not yet been independently audited for this update. This narrow pilot difference is not an efficacy or natural-agent transfer result. Evaluation consumed3.935hours and must enter the revised long-arm budget. Update2 final timing remains unobserved in this read.

Coordinator463106facc4f0658f7f337184f78f1fe registered CPU-only `/benfeuer/mochi-sc-parser-readiness-20261203-v1` on cw-us-east-02a. Plan:8CPU,64GiB RAM,128GiB disk,2h,zero retries,INTERACTIVE,output at most1GiB. Read only the56 exact named source attempts from their02a archive and audited commit; no bulk object reads on the Mac, no weights, generation or optimizer. Install the historical promoted vLLM profile and verify actual Hermes/delegating parser source hashes before invoking full public parser APIs with the pinned plugin. Test non-streaming and1/7/64-token streaming chunks, exact tokenizer reconstruction and valid/malformed/no-tool controls. Preserve failures as receipts rather than converting them to success.

The private original token arrays are empty. Retained field projections and counterfactual closer insertions are labeled reconstructions, and permissive tool schemas test parsing only, not recovered historical request contracts or semantic action acceptance. This is a regional parser qualification, not a new training smoke or100-update launch. Frozen independent contexts, at least20 baseline failures and category-specific gradient calibration are still required; diagnostic Science failures cannot serve as the independent holdout. Source compilation, parent CLI construction and required lint are local preflights, not an installed-parser PASS.


## 2026-12-03 — Regional parser v1 stops at package resolution

Registered CPU root `/benfeuer/mochi-sc-parser-readiness-20261203-v1` was submitted18:15:14Z from23616944a3 and reached the regional data read. At18:16:02Z its isolated vLLM install failed before any parser execution: uv refused beta opentelemetry-semantic-conventions versions required by opentelemetry-sdk. The resolver explicitly recommends prerelease=allow. This is not a parser, model, or gradient result. The parent preserved a failure receipt in the named02a output prefix and propagated exit1; it did not mark the qualification passed. No GPU was allocated.

A small local dependency-only probe reproduces the same resolution failure with opentelemetry-sdk>=1.27.0 and the same package indexes. Adding prerelease=allow resolves SDK1.45.3/semantic-conventions0.66b3 and executes successfully, without downloading a vLLM wheel or reading object-store data on the Mac. Source for v2 applies that resolver policy, retains all parser/plugin/tokenizer pins and source-hash checks, and records installed dependency versions. Streaming results distinguish emitted call records from JSON-object argument validity; permissive parser schemas still do not certify semantic action acceptance. Requested fresh CPU root `/benfeuer/mochi-sc-parser-readiness-20261203-v2` with unchanged resources and fresh output prefix; no submission before registration.

For the subsequent data audit, the maintained agentic_preset already supplies Pi0.87.0 in chat-template mode and a50/50 agentic/nonagentic mixture. Its snowball-100k-agentic recipe names a sealed5,608-row SWE TaskSpec input and derivation manifest in02a. This is a candidate for a regional repository/source/schema inventory, not a frozen training or independent holdout selection: the recipe's license field is unverified, source grouping and current schema compatibility are not yet audited, and no baseline failure count or category-specific gradient qualification has been claimed. Reuse the maintained Pi path rather than implementing another agent harness.


The next requested metadata root is `/benfeuer/mochi-sc-agentic-inventory-20261203-v1`,02a CPU2/16GiB/32GiB,1h,zero retries,INTERACTIVE,at most64MiB outputs. It reads the one sealed SWE parquet and derivation manifest, verifies SHA/row count, and reports current TaskSpec validation, source identities, duplicate IDs and explicit repository fields. It never rewrites schema tags or infers repository independence from different task IDs. Source compilation, CLI help and required lint are preflights; regional execution and verifiable source/repository grouping are not yet claimed.


## 2026-12-03 — Parallel regional readiness jobs submitted

Coordinator8726de0f0dbdb935cd96fbd27f73c4fd registered both follow-up roots. Clean published source2fa872ec6411782acd3d75327196f3b1f50eb4ea submitted `/benfeuer/mochi-sc-parser-readiness-20261203-v2` at18:22:10Z and `/benfeuer/mochi-sc-agentic-inventory-20261203-v1` at18:22:28Z, via Marin to02a. Both are CPU-only,INTERACTIVE,zero retries,with their2h/1h bounds respectively. Coordinator and auditor received both exact names immediately after submission.

Outputs are the corresponding `analysis/parser-readiness-20261203-v2/` and `analysis/agentic-inventory-20261203-v1/` prefixes under the task's02a analysis root. This entry records submission, not completion or qualification. All named-object bulk reads happen in-region. No model weights, new generation, optimizer, new GPU run or training smoke was launched. No local poller or Iris job wait is installed; registered watchdog/coordinator owns terminal wakes.

The next scientific decisions depend on real receipts: installed-parser/mode behavior,source/repository/schema evidence,then a frozen independent panel with adequate baseline failures and train-only category-specific gradient calibration. Until those are present,the100-update launch remains held. Aupdate1 passes the agreed core-time stop check and its three profile mirror results are reported above;Aupdate2 remains under the existing watchdog.


## 2026-12-03 — User status request and evaluation-cadence implementation

The user asked why evaluation costs nearly four hours, what happened to B, and what became of the redesign. Coordinator/auditor received a plain-English status and explicit targets: cadence/source split by16:00EST today,parser replay target15:00,independent-panel qualification target18:00,calibration Dec4at10:00,first redesigned training smoke target Dec4at12:00,and long-arm target Dec4at18:00 only if measured qualification and review pass. These are working targets with explicit blockers,not assured launches. A should finish its already-declared two-update pilot unchanged,with no extension.

The intended conventional schedule generates113,280answers across100updates:4×2048×3 monitors plus2×14784×3 full panels. That is97.45% fewer answers than a full three-seed panel after every update,and48.92% fewer than full panels every20updates. An initial coordinator note incorrectly said92% for the every20comparison; an immediate correction supplied these exact counts. This is generation-work arithmetic,not a measured speedup,and excludes the new agentic panel. At current first-update speed,a monitor scales to about33minutes and the full audit remains roughly4hours; per-update compute without evaluation is estimated6–23minutes until A's warm step2 is measured. Retention ledger growth can affect later costs. No rollout/verifier visibility or three-seed endpoint guard is dropped.

Implementation source1f7bb36a37290640f6458505c2b3150e496d7c0f on codex/104-eval-cadence adds explicit-step evaluation profiles and primary-dataset scheduling. The shared #104 callback requests monitor20/40/60/80 and full50/100; primary monitor is skipped at full checkpoints. The running A87f0c59c source is untouched. Nine focused CPU runtime/evaluation/retention tests pass,as do three recipe tests and required lint/type checks. The broader affected suite reports1944passed and10Harbor failures with GNU-chown/process-cleanup errors on macOS; baseline reproduction is in progress,so no blanket test PASS or pre-existing classification is claimed yet. Materialized A/B recipes still need to replace the old callbacks and bind the frozen monitor/seed42 before launch.

Regional source inventory succeeded:5608unique tasks from long-loop-smartie-swesmith,serialized schema0.30,all accepted through the current maintained TaskSpec validation/upgrade path. Explicit repository label fields are absent. Existing curation code provides the SWE-smith clone-URL parser and snapshot naming examples; a regional repository mapping must verify setup/context/resource origins before freezing independent sources. No holdout failure count or gradient qualification has run.

CPU parser v2 passed dependency resolution but failed during import because TorchAudio's CUDA13.0 build mismatched Torch13.2. No parser result was produced. The official CPU TorchAudio2.11.0 wheel forcp312/x86_64 was located and its metadata checked;v3pins that same-version audio-only wheel without changing vLLM/Torch/parser/tokenizer source pins. A new CPUv3root was requested for registration. This correction affects only CPU parsing qualification,not training kernels or graphs.


## 2026-12-03 — Cadence approved; source split and parser boundary preflight

Auditor b7b6ff98e4b0410d2070a22b0f439382 approves cadence implementation1f7bb36a37. The docstring schedule nit is corrected in6e505ce8f7; runtime behavior is unchanged. All10failed Harbor node IDs also fail on the exact unchanged3c198c3473 base,with GNUchown/process errors on macOS; there are no changed-branch-only failed nodes in that comparison. The broader result remains1944passed/10failed,not a blanket PASS. Nine focused runtime/evaluation/retention tests and three recipe tests pass. No running A code/config was changed.

Regional parser v3 reached the installed parser after successful dependency/source checks,then failed at18:59:21Z because the replay harness passed a tokenizer BatchEncoding where streaming expected list[int]. The source now explicitly requests return_dict=False and checks the flat integer-list boundary. A local pinned-tokenizer preflight returned23integer IDs. This fixes the harness,not the model/parser. Requested CPUv4has the same resources and fresh output prefix; per-mode partial receipts are now saved so a later failing fixture does not erase completed measurements. Historical raw token recovery remains impossible from the inspected archives.

The proposed regional source-split job is `/benfeuer/mochi-sc-agentic-split-20261203-v1`:CPU4/16GiB/64GiB,1h,zero retries,INTERACTIVE,at most2GiB outputs. The source helper reuses maintained SWE-smith clone-URL recognition across setup/context/inline bootstrap/build resources; requires an unambiguous owner__project.snapshot origin; and conservatively groups before the first dot so project snapshots cannot cross partitions. Unknown or ambiguous origins are excluded. Two behavior tests cover snapshot/task variants,inline bootstrap evidence and refusal to guess missing/ambiguous origins. The80/20group split and512-case holdout plus32train-qualification IDs are selected by frozen hashes without model outcomes. Task/source/repository overlap is asserted empty. Candidate parquets are source allocations,not completed protocol tasks: original SWE patch graders are not first-turn action graders,and the receipt explicitly records protocol_tasks_built=false and auditor_review_passed=false. The next task is to review real repository evidence and build the one-completion action contract before inference/calibration; no independent baseline failure count or learning signal is claimed.


## 2026-12-03 — Registered parser and source-allocation follow-ups submitted

Coordinator f8c76003a92d839075c1adc9fa760849 registered both CPU roots. Clean published source b68adb572dc723f0f8b5f90140af515da8ae56af submitted `/benfeuer/mochi-sc-parser-readiness-20261203-v4` at19:13:47Z (8CPU/64GiB/128GiB,7200seconds) and `/benfeuer/mochi-sc-agentic-split-20261203-v1` at19:14:05Z (4CPU/16GiB/64GiB,3600seconds), both through Marin to cw-us-east-02a, INTERACTIVE and zero retries. Exact roots were sent immediately to coordinator and auditor. The respective output bounds are1GiB and2GiB. No local waiter or poller is installed; existing registered watchdog owns terminal wakes. No new GPU or optimizer work was launched.

The parser run measures the pinned public parser on reconstructed retained fields and controlled fixtures; it cannot recover absent historical raw tokens. The source-allocation run proposes repository-grouped, outcome-independent source partitions; its original SWE graders are not first-turn protocol graders. Neither submission establishes readiness. Next, inspect their small receipts, review repository evidence, and build the normal-chat one-completion action contract before inference qualification and category-specific learning-signal calibration. The100-update training launch remains held on those measured requirements, not GPU capacity or a storage percentage.


## 2026-12-03 — Positive parser control catches disabled tool-parser construction

Parser CPUv4 completed308fixture/mode rows but exited1 because the valid closed reasoning/tool-call control emitted zero calls in every mode. The receipt is complete and controls_pass=false; none of its zero-call archived-fixture results can establish parser behavior. Source inspection of pinned vLLM47a8e415 shows why: ParserManager.get_tool_parser returnsNone unless enable_auto_tools is enabled at factory construction. The harness enabled it only later on parse(),which cannot instantiate the absent tool parser. The historical production serving constructor passes the flag to ParserManager.get_parser. Source for requested CPUv5 now does the same; it does not change the pinned plugin/parser/model. The reconstructed unclosed control still showed reasoning versus content mode differences, but full tool attribution remains unqualified until positive controls pass. No GPU was allocated.

Source-split CPUv1 completed operationally but excluded all5608rows because no clone origins were recognized. It produced no train/heldout parquets and no independent panel. Empty intersections in this manifest are not evidence of a usable split. The helper had omitted archived instruction.md resources from provenance inspection. Requested CPUv2 includes that source, preserves bounded structure examples for diagnosis,and now propagates failure after preserving a manifest when fewer than512holdout or32qualification tasks can be allocated. These are candidate provenance checks,not an assertion that the missing origins will be recovered. Two split behavior tests pass,including archived-instruction evidence; required lint passes. Both revised CPU names were sent for registration,with unchanged shapes/timeouts/zero retries and fresh outputs; submission awaits registration.

Small receipts only were fetched to the Mac:parser106735bytes and source manifest909436bytes. All named-attempt/parquet reads and dependency installation remained in02a. Coordinator/auditor received both failed qualification findings immediately. Independent baseline failure count,first-turn protocol contracts and category-specific learning signals remain outstanding. No new training or optimizer launch follows these results.


## 2026-12-03 — Corrected CPU follow-ups registered and accepted

Coordinator4c30f3525e8f5b56b5aeaa18e338aef9 registered parser-v5 and source-split-v2. Clean published21f0a511024d6a8dfbbfc2a6737ea5c0276077b9 submitted `/benfeuer/mochi-sc-parser-readiness-20261203-v5` at19:28:16Z (8CPU/64GiB/128GiB,7200seconds,at most1GiB output) and `/benfeuer/mochi-sc-agentic-split-20261203-v2` at19:28:32Z (4CPU/16GiB/64GiB,3600seconds,at most2GiB output),both INTERACTIVE/zero retries via Marin to02a. Exact roots were sent immediately to coordinator and auditor. One bounded post-submit inspection at19:29:39–40Z finds both root states running with tasks building behind scheduling gates; neither task has started executing the analysis. No local waiter/poller is attached; registered watchdog owns terminal wakes. This records admission status,not a positive control or data qualification result.

The auditor/coordinator also received a concrete next-action contract proposal: reuse maintained native TaskSpec ActionSubmission and existing public-context semantic action grading with actual captured Pi0.87 chat requests/tools. A one-completion SWE answer cannot be graded as an entire repaired repository; that would provide all-zero outcome rewards. Parser/schema acceptance,context-supported action grading,and sandbox/episode success must remain separate measurements. This is a proposal awaiting review,not a substitution already applied to the frozen training design. Required raw-token evidence,bounded action-preserving repairs,quoted/no-tool controls and category-specific gradients still need implementation/qualification.


## 2026-12-03 — Full parser controls pass; mode-dependent extraction reproduced

CPUparser-v5 succeeded in73.66seconds with zero failures. The complete receipt contains308fixture/mode rows and controls_pass=true. The valid closed-transition control emits exactly one JSON-object call in non-streaming and1/7/64-token streaming; no-tool controls emit none. Its malformed-JSON control emits no non-streaming call but emits streaming records with invalid argument JSON,which must not receive action credit.

Across the56retained-field reconstructions,non-streaming emits zero tool calls. All56emit streaming call records in each chunking mode,but only37/32/36cases have at least one JSON-object argument at1/7/64token chunks,respectively. These counts do not certify full schemas,authorized actions or sandbox acceptance. Explicit native closer insertion before the tool opener in17reasoning-channel reconstructions restores non-streaming calls in16;the remaining case has invalid JSON. This directly reproduces the mode confound and a controlled closer effect. It cannot attribute exact missing original tokens because the audited archive has no raw token IDs. The fixtures use permissive parser-only schemas,not recovered historical schemas. The parser/mode readiness control now passes,while independent data and training-signal qualification do not.

Source-split-v2 failed its explicit insufficiency check after preserving a complete diagnosis manifest:zero origins and no allocation. Its bounded structure examples reveal a different provenance format:the sealed setup command passes base64JSON to `/opt/long-loop-swe/grading.py bootstrap`;repository is a named field in that object. Reading only that field recovers explicit SWE-smith snapshot URLs from all three examples. Source for requested v3 decodes this DATA ONLY without execution,records the bootstrap-command hash,and never uses hidden reference/solution fields for grouping or public model context. Three behavior tests pass,including the actual encoded-bootstrap shape and snapshot grouping;required lint passes. The next regional receipt must demonstrate full-bank origins and nonempty independent partitions before any freeze. No GPU qualification follows from the three examples.

Auditor dc124cc4fa99e320976fb465da66f9b1 approves materializing the next-action proposal with three invariants:hard parser/schema gating before semantic tool-action credit;one pinned maintained judge provider/model across both arms with fail-closed errors;and no GPU qualification or split freeze until parser controls and repository/source evidence pass. The implementation must preserve auto tool choice:the existing FinalAction(require_call=true) also forces constrained required-tool generation,which would alter the target failure process. Grader-side gating must enforce required actions while leaving ordinary-chat generation unconstrained. No new training launch is authorized by source examples or parser acceptance alone.


## 2026-12-03 — Next-action reward contract materialized for review

Published WIP source17f9bcad9473fb3252876c0083f34883ef5e4aa3 on Marin branch codex/104-agentic-protocol,based on6e505ce8f7(the approved cadence branch),implements the auditor-approved reward contract. The experiment factory binds captured ordinary-chat context/tools to typed native actions. CALL cases require the serialized parser-extracted function_call envelope,name from the advertised set,and arguments satisfying that tool's JSON Schema before remote credit. TEXT controls require a typed message instead. Literal tool markup in a text reply cannot satisfy CALL,even if a remote judge would answer PASS.

A small shared Verifyit candidate_schema gate reuses its existing JSON-Schema grader and runs after declared candidate rewriting but before exact-match shortcuts or provider requests. Schema defects fail as task errors;provider failures remain unscored infrastructure outcomes. The safe positive-control generator no longer promises a reference will pass when an additional schema gate exists. Existing tasks without this gate keep their previous behavior. The experiment uses no candidate rewriting,so tool arguments are not altered by reasoning-text stripping.

The contract reuses the maintained public-context native-action prompt,glm-5.3 model and relay configuration,and supplies one shared recipe/endpoint-receipt helper for both arms. The actual resolved endpoint receipt is still required when materializing matched recipes. This is the maintained pinned-judge alternative allowed by the auditor,not a claim that a Together endpoint was exercised. Generation remains automatic tool choice;FinalAction(require_call=true) would force required-tool generation and change the motivating failure process. The next-action stratum permits one call per completion;Science development diagnostics must preserve their separately pinned original request/mode settings.

Validation:254focused tests pass across public task grading,judge behavior and the new contract;the final nine contract cases were rechecked after clarifying no-tool fixture context. Tests cover malformed/unparsed text,missing/wrong argument types,unadvertised calls,valid calls,no-tool controls,model binding,and provider errors. TOML round-trip plus file grading proves an exact-reference shortcut cannot bypass the schema gate. Required lint passes;root Pyrefly reports0errors against the existing baseline. The broader affected command reports1944passed/10failed in109.75seconds with macOS Harbor chown/process/cleanup failures. Nine exact failed IDs match the prior unchanged-base reproduction;the remaining currentFalsecleanup variant was also reproduced on unchanged3c198c3473 in17.02seconds. The broad command is not a blanket PASS.

Coordinator and auditor received the commit-pinned implementation review packet. No final A/B training configs were launched or declared ready. Actual captured Pi requests,reviewed nonempty source allocation,independent baseline incidence,FTPO repair targets,premature-opener marker integration and category-specific gradient calibration remain required. Parser-v5 control PASS is not a training-signal or new-generation result. Source-v3 awaits coordinator registration before submission. No local Iris wait or poller is attached.
