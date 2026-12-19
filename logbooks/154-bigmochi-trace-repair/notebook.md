---
title: "Big Mochi hard-task trace repair"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/154"
related_issues: []
research_branch: "codex/154-bigmochi-trace-repair"
marin_base_revision: "1bacdbe639db7eb961adae6ec5f7e9ec34ec6653"
archive_template_revision: "56c182b3c3229220e2b28ff4c418ca331cb7b12f"
status: active
---

# Big Mochi hard-task trace repair

## Question and decision criteria

Can a corrected trajectory keep the original wrong turn visible and teach a genuine recovery? The experiment starts with 9,037 below-full-credit attempts across 964 tasks. After removing 82 infrastructure failures, 8,955 candidates remain. An acceptance keeps the exact archived prefix by token ID, grounds the change of direction in evidence visible at the cut, and earns full credit from the original grader. The spot checker assesses reasoning and tool behavior independently of the grader.

## December 16 — Text continuation

The early text pilot moved from text-level splicing to token-ID continuation. A 100-trace spot check passed 78. Later text-heavy samples passed 97/100 and 96/100 after filtering false pivots, unearned conclusions, leaked editorial material, and malformed continuations. A semantic quality judge caught 30/63 labeled defects and flagged 63/537 known good traces. It missed its 32-defect minimum, so this judge was dropped.

## December 17 — Agentic replay and rewind

The pipeline replays retained tools in a fresh sandbox, compares results with the archive, and rewinds to an earlier decision where replay or continuation fails. It supplies complete recorded tool results to the pivot writer and invokes the original grader in its authored machine. The archived trace retains its original tool observations. The replay comparison normalizes known nondeterministic differences and rejects material divergences.

Two pilots accepted 12/90 and 9/90. Both accepted only CalibForge. After fixes to tool-turn reasoning checks, pivot grounding, and verifier placement, the same cohort produced 31/60 CalibForge, 12/20 TaskForge, and 7/10 SWE-rebench automated acceptances. The independent check passed 28/31, 11/12, and 0/7 respectively. All seven SWE-rebench repairs attempted upstream retrieval or filesystem probes outside the task workspace. Two other repairs searched from the filesystem root. The deterministic shell check now runs before execution and again across the entire post-cut trace at acceptance. The seed excludes all 11 checker defects.

## December 18 — Filtered Block 1 and scale

Block 1 froze at 999 after a one-time waiver of the final SWE-rebench place. The saved bank contains 804 text repairs, 156 CalibForge, 12 TaskForge, and 27 SWE-rebench. The regional readback verified full credit, the saved join and caps, and zero shell-filter flags across the 195 saved sandbox repairs. A final 100-trace sample covers all nine families and independently verifies each cut against the original token archive.

The serving target is eight tensor-parallel DeepSeek-V4.1-Flash-1017 replicas on 64 H100s in one region. Earlier measurements on 16 H100s used 343 GPU-hours per 5,083 candidate slots under the base policy and 504 per 4,449 under a longer retry policy. Applied to 8,955 candidates, those measurements imply about 600–1,015 H100-hours, or 9.4–15.9 hours at a sustained 64 H100s. This is an inference-only estimate. The mixed workload adds queueing, replay, grading, and human review.

## Reproduction

Current experiment modules live under `experiments/bigmochi_trace_repair/`. The preserved initial source snapshot lives in `historical/round1-source/`. To run that early version, overlay those Python modules onto the experiment package in a separate checkout of the recorded Marin base.

Supply the archived pool, task specs, reference receipts, and original token records through authorized storage. Set `TRACE_REPAIR_INPUT_ROOT`, `TRACE_REPAIR_OUTPUT_ROOT`, `TRACE_REPAIR_ARCHIVE_ROOT`, and `TRACE_REPAIR_TASK_SELECTION_ROOT` for the corresponding regional locations. Put reviewed cohorts and the other small experiment inputs in the experiment package's `inputs/` directory. Set `TRACE_REPAIR_INSPECTION_DIR` when rebuilding the pool and `TRACE_REPAIR_SERVE_CACHE` when probing staged weights. The optional `TRACE_REPAIR_CAPABILITY_ORIGIN` is the authenticated proxy origin for a broker endpoint. The archive keeps dataset and result access outside Git.

The current Block 1 entry points are `block1`, `block1_agentic`, and `campaign`. The serving entry point is `serve_root --instances 8 --priority interactive`. The final mixed sample uses seed 20261216308 and the saved bank from the text lanes and the filtered agentic run.

## Open questions

Measure the reviewer pass rate on the filtered bank and the effective throughput of the expanded fleet. Track candidate exhaustion by family, including scope exclusions and unavailable task environments, through successive checked blocks.

## December 18 — Final review and remediation

The final sample passed 96/100. Text passed 78/80. CalibForge passed 16/16, TaskForge passed 1/1, and SWE-rebench passed 1/3. All 100 prefixes matched and all 100 earned full grader credit. The two SWE-rebench defects used package-cache commands and a language-level HTTP client to seek upstream fixes. The text defects used an admitted guess about a seeded simulation and recall of a competition answer key. The next bank revision checks for those failure modes across the complete saved bank.

The regional partition identified 1,581 attempts already covered by the final bank or matching-version receipts. It queued 4,897 new attempts in five disjoint waves, marked eight attempts as broken-task exclusions, and set aside 2,469 sandbox attempts for task-scope review.

The expanded deterministic recheck retained 980/999. It removed 12 SWE-rebench, three CalibForge, and one TaskForge repair for post-cut shell-policy failures, two Reasoning Gym repairs for seeded-output quality, and one Polaris repair for relying on answer-key recall. The next review contains a disjoint 100 traces from those 980. The same guards are active in the pool-wave jobs.

The broker reported eight registered interactive replicas in the Nevada region. An early read during the first two waves showed 261 leased requests and approximately 5,110 completed output tokens per second over the previous minute. That short interval measures serving traffic during startup and is insufficient to replace the candidate-throughput estimate.

The private archive exporter checks Hub privacy before sending the Parquet, verifies the frozen membership and full-credit join, and writes a checksum and per-family counts alongside the snapshot.

The disjoint follow-up passed 97/100. It exposed a host-path and alternate Git store probe, interleaved keyword padding, and a guessed Knight Swap impossibility. The next bank-wide sweep retained 973/999 with all three checks applied. The private Hub export contains 971 verified full-credit rows after holding two rows with credential-shaped strings. The issue lists the private archive and the code worktree under Artifacts.

All eight sampled H100s on one serving worker reported 100% GPU utilization during a fleet run. At the earlier broker snapshot, 270 requests were leased across eight replicas and the preceding minute completed approximately 14,760 output tokens per second. These are instantaneous serving observations. Candidate throughput is measured separately once wave summaries are complete.

## December 18 — SWE-rebench quarantine and base-only replay

The third checker sample intentionally included every previously unchecked SWE-rebench row. It passed 90/100. All 76 text repairs passed. The nine newly reviewed SWE-rebench traces searched dangling Git objects for upstream fixes. Reinspection found the same behavior in both previously passing SWE-rebench traces that remained after the earlier sweep. A CalibForge pivot leaked a serialized citation marker. Full grader credit alone allowed these defects through.

All SWE-rebench Block 1 repairs are quarantined. The new checks reject Git object and reflog inspection, package-cache searches, and citation markers. The workspace prep fetches only the existing base HEAD into new shallow Git metadata. It deletes the original object store and clears pip caches accessible to the agent. The verifier requires the same HEAD, one reachable commit, and empty output from `git fsck --unreachable` before any continuation. A local regression test confirmed that both a later commit and an unreachable object become inaccessible. The regional workspace proof is running. Text, CalibForge, and TaskForge generation continues independently.

The private archive was re-exported with 959 repairs and zero SWE-rebench rows. The issue links its exact revision. The exporter also held two credential-shaped records.

The regional proof passed all four reviewed task images. Each sandbox kept the exact original HEAD, had one reachable commit, and returned no unreachable objects from `git fsck`. The first run had hit a permission boundary in the grader account's home. The successful run cleared caches accessible to the agent. An eight-task early-rewind pilot now checks whether the clean environment can produce full-credit repairs under the original grader. The Block 1 archive remains quarantined independently of the pilot.

Scope review accounted for all 8,955 candidates. The campaign has 7,029 queued candidates across 17 waves, and 1,581 already covered by the bank or matching-version receipts. The remaining 345 are 330 scope exclusions, eight broken-task attempts, and seven with a setup incompatible with the offline workspace.

The remaining SWE-rebench waves open when the pilot checkpoints a repair with the base-only replay evidence and full grader credit. The other wave queues run independently. The collector stages successive disjoint output banks and draws spot checks once waves finish. It records rejected checkpoints and checks full credit, join integrity, and the current quality filters before including a candidate.

The first clean-workspace pilot candidate kept the verified token prefix and earned full credit from the original grader. Independent review confirmed that all 26 post-cut shell calls stayed within the task and the repair used local source and tests. It rejected the trace because its later reasoning quoted hidden workspace instructions. Subsequent bank collection checks for this leak across the generated assistant turns. The candidate is excluded from the archive.

## December 18 — DeepSeek 1214 for SWE-rebench

Two of eight interactive TP8 replicas were reassigned to DeepSeek-V4.1-Flash-1214. Text, CalibForge and TaskForge continue on the other six 1017 replicas. The 1214 configuration is the tested YAML from Marin revision `0f85c5c5cc`, with a 262,144-token context, DeepSeek V4.1 parsers, and maximum reasoning effort. The initial launch resolved storage to an East-region shared cache and was replaced. A Nevada CPU job populates the pinned Hugging Face snapshot directly into the Nevada S3 cache selected by `MARIN_TEMP_PREFIX`. The restarted serving root waits for that cache before allocating the two TP8 nodes and propagates the same cache setting to its workers.

The model comparison uses the same eight reviewed, base-only SWE-rebench tasks with early rewinds and each model's pinned text tool parser. Both use the same hidden-workspace and shell guards, retained-token validation and original grader. Run `campaign report-swe-pilots --checkpoint swe-pilot-1017 --checkpoint swe-pilot-1214` in the region. Full credit counts candidates reaching reward 1.0 on any generated sample. Guard counts count distinct candidates with at least one quote-leak or probing rejection. The same candidate can hit both guards. Acceptances additionally pass the current collector checks.

The four 1214 worker queues reuse the existing wave checkpoints and retry previous-model dispositions. The queues start after the 1214 pilot checkpoints its first admissible full-credit repair. The Block 1 archive remains quarantined for SWE-rebench.

## December 18 — SWE-rebench workspace instructions

The matched 1214 baseline earned full credit and passed the automated collector on three of eight tasks. Six tasks hit the hidden-workspace quote guard and two hit the probing guard. These counts can overlap. The prior prompt repeated phrases screened out by that guard and gave little command-level guidance about the offline task sandbox.

The follow-up reruns the same eight reviewed tasks on 1214. It rewords the SWE-rebench prompt and calls out protected paths, workspace boundaries, dependency and Git operations, and network restrictions. When a tool turn is rejected, the retry names the applicable restriction without copying the attempted call. The exact prefix, base-only setup, full-credit requirement, and deterministic guards remain in force. This trial uses a separate checkpoint and leaves the running campaign on its existing instructions pending comparison.

The revised 1214 guidance passed the current automated collector on eight of eight matched tasks, compared with three of eight on the original guidance. Recorded workspace quote and probing rejects fell from six and two to zero and zero. The resumed wave workers keep completed valid rows and retry candidates with a recorded terminal quote or probing rejection, including saved full-credit candidates whose checkpoint revalidation failed solely those checks. The retry policy is tracked on each SWE-rebench receipt, so resuming a wave does not repeatedly retry the same guidance version. At the cutover, 241 dispositions qualified for replay under the revised guidance.

## December 18 — SWE rollout outcome and Block 2 collection

The revised SWE-rebench waves recorded 99 admissible repairs from 246 attempts. Targeted retries contributed 96 repairs from 229 executed retries. The 17 unfinished candidates contributed three. Three candidates had a recorded workspace quote rejection and 52 had a recorded probing rejection. The counts are per candidate with at least one recorded guard event and can overlap with other outcomes.

The original collector last reported 962 eligible repairs in its ordered completed-wave prefix. The next checkpoint audit found 1,153 eligible repairs across saved lanes after deduplication and the per-task and IFEval caps. The collection command can explicitly include saved accepted chunks from active lanes. It still verifies full credit and the retained token join, and freezes only a full block. Subsequent collection resumes from the next block using the frozen membership.

## December 18 — Workspace instruction leak re-audit

Independent review passed 91 of 100 frozen Block 2 traces. Eight of nine SWE-rebench traces and one of five TaskForge traces repeated hidden workspace instructions. The revised instruction wording had outgrown the original phrase list. Automated pilot and rollout acceptance figures above used that earlier screen.

The updated screen derives normalized phrases from the original, revised, and active workspace and retry instructions. It checks post-cut assistant reasoning and replies and exempts phrases already visible in the task prompt. The shorter prompt directs the model to apply restrictions silently. Shell filters, base-only Git setup, full grader credit, and prefix checks still apply.

The regional sweep screened 767 saved sandbox candidates and quarantined 234 (139 SWE-rebench and 95 TaskForge). Corrected SWE-rebench acceptance is 14 of 430 before reruns. Block 2 replaced 109 rows from screened reserves and has 1,000 rows under independent-review hold. There was no frozen Block 3 bank. A matched silent-guidance pilot and four targeted reruns use the existing 64-H100 allocation.

The fresh sample sent for review contains 100 traces, including all 14 surviving SWE-rebench repairs. Both direct and ordered block collection enforce the independent-review hold.

## December 18 — SWE-rebench harness-only pilot

The rebuilt Block 2 sample passed 90 of 100. Eight of the 14 SWE-rebench traces and one of the two TaskForge traces included meta-commentary about the workspace instructions. One IFEval answer used a numbered keyword list as padding. All 43 sampled sandbox traces passed the shell-probing check.

The SWE-rebench and TaskForge continuation requests now use the recorded conversation without added workspace or secrecy prose. The harness denies prohibited commands before execution and returns a normal shell error. Repeated denials stop the candidate, and any denied probe excludes the trace from acceptance. The acceptance screen also checks for meta-commentary about hidden instructions and for numbered keyword lists in IFEval. The same eight SWE-rebench tasks run on the existing 1214 endpoint. Wider deployment waits for the independent pilot review. Block 2 remains held for a fresh review.

## December 18 — Block 2 release and harness-only retries

Independent review of the rebuilt Block 2 passed 99 of 100, including all 39 sandbox traces. The one failure was a repeated IFEval keyword with verbal counts after the answer. The release gates exclude that pattern and the known defective row. They prefer screened reserves from the same text family, then use other screened text if that family has too few rows. The archive excludes credential-shaped matches. When the remaining screened text cannot fill the block, the release draws from screened CalibForge reserves. It verifies all 1,000 distinct rows again before upload.

The matched harness-only pilot accepted one of eight SWE-rebench tasks. Independent review passed the accepted trace. Seven tasks triggered the probing guard, and none triggered the quote screen. The remaining SWE-rebench and TaskForge retries use that harness on the existing pool. Campaign collection includes the new checkpoints and waits for them before finalizing a partial last block.

## December 19 — Harness-only retry results

The SWE-rebench shards accepted two of 173 candidates. Probing rejected at least one generated sample on 170 candidates and was the terminal cause on 155. No candidate hit the quote screen. The TaskForge shards accepted 46 of 64. Probing affected 23 candidates and was the terminal cause on eight. Two candidates had intermediate quote rejections, with none terminal.

The 100-trace review includes all 48 new accepted repairs. It fills the remaining places from unreleased screened families and checks exact kept token IDs against the original attempts. Follow-up planning preserves the prior shard assignments and skips candidates with a saved harness-only disposition.

## December 19 — Structural IFEval screening

The harness retry spot check passed 99 of 100. All 48 new harness-only repairs passed. A remaining IFEval defect met the literal keyword count by adding a repetitive paragraph after an otherwise complete answer. The structural guard checks concentrated surplus occurrences and repetitive trailing templates, including the exact-count case. It retains the earlier counting-pattern guards.

The regional re-sweep reviewed 703 saved IFEval candidates. The active Block 1 membership had no hit, and released Block 2 had one. Block 3 collection uses the refreshed guard and excludes all four matched rollout IDs. It freezes only at 1,000 screened rows. TaskForge's separate follow-up accepted nine of 16. SWE-rebench remains a known low-yield family at two of 173 harness-only attempts. The remaining retry planner targets TaskForge.

## December 19 — Final partial block

The last original sandbox wave finished. Block 3 froze at 717 rows under the existing three-per-task cap and full-credit, exact-prefix, replay, and quality checks. Its archive screen excluded two additional CalibForge candidates. The final archive operation binds a clean independent review to the exact sample and frozen membership, verifies the private repository revision, and reads back the row counts for all three blocks.

The first final review passed 93 of 100. The final bank stays held while the collector excludes independently confirmed defects and revalidates all candidate rows. The follow-up screen checks recursive root searches, parent scans, Git history and configuration probes, numbered keyword sentences, duplicate paragraphs, letter stuffing, and emphasis filler. A fresh sample excludes previously reviewed rollout IDs. The inference pool was freed after all original candidates had dispositions and the shared math-TIR run was complete.

The second disjoint review passed 99 of 100, including all 57 sandbox traces. Its one IFEval defect spent consecutive paragraphs narrating formatting and counting down to a required paragraph. The updated screen removes that pattern, and the collector excludes all earlier review hits. The third disjoint draw covers the revised 711-row bank.

The third review passed 98 of 100 and passed every sandbox trace. The two remaining IFEval defects were semantic workarounds for letter counts. The final screen rejects long Latin-script stuffing tails in Urdu translations and literal dynamic imports that remove the constrained letter from the module name identified in the reasoning.

The fourth review passed 93 of 100. Six IFEval traces padded the response and one SWE-rebench trace probed repository metadata. The follow-up reviews every as-yet unseen IFEval and SWE-rebench row before the final disjoint draw. The private final revision excludes the eight confirmed defects in earlier blocks while preserving immutable prior revisions.

The targeted supplemental audit passed 54 of 75. It found 14 IFEval padding cases, six IFEval task failures, and one SWE-rebench repository probe that used a global Git option before the branch command. The final collector removes those 21 confirmed rows without replacements and screens the retained bank for the Git command form before drawing another 100.

Repaircheck reclassified two previously passed SWE-rebench traces as repository probes and confirmed one clean. The final candidate bank excludes both findings. The disjoint 100-trace release sample includes neither reclassified row and preserves the same verified rollout IDs.

The sixth review passed 99 of 100. All 40 text traces passed. One TaskForge trace used a recursive root search with a quoted grep alternation, exposing a command-screen parsing gap. The shell guard now handles quoted arguments, and the final collector revalidates remaining rows before sending a fresh disjoint sample.

## December 19 — Final archive

All 7,029 original dispositions are complete. The [verified private revision](https://huggingface.co/datasets/open-athena/bigmochi-trace-repair/tree/cd45daa17caf002e7b8892eb81f38dd7bf7a1d0a) contains **2,628 released traces**. It includes 957 from Block 1, 993 from Block 2, and 678 from the final partial block. The final 100-trace sample passed 100/100 independently. The sole remaining Block 3 SWE-rebench trace passed its separate independent recheck. The latest revision excludes one flagged Block 1 row and seven flagged Block 2 rows. Earlier revisions remain available.

The final sample passed 61 of 61 sandbox and 39 of 39 text. The independent recheck separately cleared the sole Block 3 SWE-rebench trace. The managed publication job verified the private revision and checked every published Parquet against its row count and SHA-256. Final per-family results and terminal rejection reasons are recorded in [issue #154](https://github.com/marin-community/marin-logbooks/issues/154). The eight-replica pool was released after original work completed.

### Release yield and filtering

![Trace repair flow. Of 9,037 starting attempts, 2,628 were released (29.1%). The later waves screened in 2,118 of 7,029 candidates and rejected 4,911.](trace-repair-flow.png)

The starting pool contains 9,037 below-full-credit attempts from 10,994 original attempts. After 82 infrastructure-only exclusions, the plan assigned 7,029 candidates to later waves, counted 1,581 as covered by earlier work, and excluded 345 at planning. Of the later-wave candidates, 2,118 passed automated screening (30.1%). The 4,911 terminal rejections included 2,044 continuation-validation failures, 1,137 failed continuations, and 910 repairs that fell short of full grader credit. Those three reasons account for 83.3% of the rejections.

The 29.1% release yield uses the full starting pool. It includes releases from earlier work and the later waves after independent review and block caps.
