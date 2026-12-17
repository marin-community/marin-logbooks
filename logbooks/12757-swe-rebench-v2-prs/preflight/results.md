# What a fresh SWE-rebench supplement PR yields

**24 of 100 fresh PRs qualified for an offline, test-based reward.** Eighteen had a clean reference command and six had only pre-existing failures. Each came from a different repository. Requiring every named regression to fail explicitly before the fix leaves 21. Requiring at least one named preservation test leaves 23. Applying both restrictions and requiring a clean reference command leaves 15.

This measures execution on the [shared runner](https://github.com/marin-community/marin/tree/c983cc2e029c1c5f0a681345492653ae70f5c00c/experiments/post_training/task_curation/datasets/swe_rebench_v2). Prompt quality, agent difficulty, training value and Atlas admission remain open. The earlier [88 of 100](https://github.com/marin-community/marin/issues/12757#issuecomment-7811322280) measured retention among tasks already selected for working online.

## Where the 100 random draws went

| Step | PRs remaining | What changed |
| --- | ---: | --- |
| Draw exact-A ranks 351–450 | 100 | 91 repositories |
| Try the reference fix | 99 | One Cargo task deferred after matching failures |
| Receive a reference reward | 96 | Three attempts reached the control deadline |
| Earn 1 on the reference fix | 53 | 43 earned 0 |
| Run fresh unchanged code | 44 | Nine fixes earned 1 but the supplied command failed the acceptance rule |
| Earn 0 on unchanged code | 44 | All 44 produced the expected pair of rewards |
| Verify a named regression and preservation tests | 25 | Nine had no usable test results and ten had no named regression failure |
| Check for new failures and lost passes | **24** | One introduced three new failing test IDs |

The [paired rule](README.md#how-to-replay-the-controls) needs evidence that the unchanged checkout fails a named regression. A zero caused by a broken environment gives a misleading reward signal. In `aaugustin/websockets#1042`, all 43 named tests passed after the fix, but the unchanged checkout failed during collection. In `anchore/grype#2553`, the unchanged checkout failed to compile. Neither showed a named test failure.

The reverse can happen too. In `serverless/serverless#7383`, the reference fix earned 1 and the parser reported no failures. The command exited 9, and the log contained failed assertions. Seven of the nine PRs rejected on the reference command had a nonzero exit with no parsed failure or error ID. The run kept the full command as supplied.

## Resource estimate

The 100 draws consumed 7.03 aggregate sandbox-hours for 99 reference controls and 44 unchanged controls. Each used one vCPU and 4 GiB of RAM. Setup including provisioning and cache preparation took 62% of the time. The three timeouts alone accounted for 20% of it. The median draw used 1.95 minutes and the mean used 4.22 minutes. The run spent 17.6 sandbox-minutes per qualifying task, including time spent on unsuccessful attempts.

| Projection for 68,608 exact-A PRs | Central estimate | Approximate 95% sampling interval |
| --- | ---: | ---: |
| Yield | 24% | 16.7–33.2% |
| Aggregate sandbox-hours | 4,825 | 3,537–6,113 |
| Days at 24 continuously occupied workers | 8.4 | 6.1–10.6 |
| Compute, memory and disk at list rates | $558 | $409–708 |

The sample suggests about 16,500 tasks could meet these execution criteria. The [calculation](assess.py) uses a Wilson interval for the proportion and a normal approximation for the mean time per draw. A few long tasks can shift the forecast. A shared incident or a change to cache preparation can affect many PRs together. These intervals only describe sampling variation.

The projection includes control creation through teardown. It excludes staging, safety margins, idle time, repairs, future retries, model calls and quality review. The price illustration assumes USD 0.0504 per vCPU-hour, USD 0.0162 per GiB-hour of memory and USD 0.000108 per GiB-hour for five billable GiB of disk. The [Daytona list price](https://www.daytona.io/pricing) gives $0.11574 per sandbox-hour. Provider billing can differ from the controller's elapsed time.

## Random draw by runtime

| Runtime | Drawn | Qualified | Sandbox-hours |
| --- | ---: | ---: | ---: |
| Go | 35 | 6 | 3.47 |
| Python | 20 | 12 | 0.31 |
| Node | 18 | 3 | 1.68 |
| Rust | 12 | 0 | 0.13 |
| Java | 10 | 2 | 1.34 |
| Elixir | 2 | 0 | 0.04 |
| Clojure | 1 | 1 | 0.02 |
| Swift | 1 | 0 | 0.02 |
| Julia | 1 | 0 | 0.02 |

These are small groups. Rust accounted for 12% of the draw and less than 2% of its runtime because the grader failed quickly. A shared Cargo fix could recover substantial coverage. Skipping the language would save relatively little compute in this sample.

## How much time might a shorter control limit save?

| Minutes per control | Random PRs affected | Observed qualifiers lost | Estimated time saved |
| ---: | ---: | ---: | ---: |
| 5 | 17 | 3 | 37.3% |
| 10 | 5 | 1 | 15.6% |
| 15 | 3 | 0 | 9.4% |
| 20 | 3 | 0 | 5.8% |

This [retrospective calculation](assess.py) caps each observed control from provisioning through cleanup and drops the unchanged checkout if the reference would have timed out. It assumes immediate cancellation at the cutoff. The actual controller allowed 1,690 seconds per control. On the additional 113 coverage draws, the 15-minute cutoff would have saved 3.5% of the time and preserved all 14 observed qualifiers. These timings should be tested on fresh draws before changing the limit. A solver's time budget is a separate choice.

## Runtime coverage

The 113 targeted draws yielded **14 qualifying pairs** from 107 attempted PRs. They exercise unusual combinations deliberately. Keep them separate from the estimate above. Together, the two samples exercised 56 of 59 base and parser combinations on ten shared image digests. At least one PR qualified in 17 combinations.

The table combines the two groups to show observed support. The targeted sample overrepresents rare setups, so its proportions should not be extrapolated to the full population. Counts of unresolved cases include timeouts, incomplete commands and controls with no usable test evidence.

| Runtime | Drawn | Tried | Qualified | Clean | Failed checks | Unresolved | Deferred | Control hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C/C++ | 7 | 5 | 0 | 0 | 4 | 1 | 2 | 0.44 |
| Clojure | 3 | 3 | 1 | 1 | 0 | 2 | 0 | 0.07 |
| Dart | 6 | 6 | 0 | 0 | 0 | 6 | 0 | 0.12 |
| Elixir | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0.08 |
| Go | 42 | 42 | 6 | 6 | 21 | 15 | 0 | 3.97 |
| Java | 28 | 28 | 6 | 3 | 13 | 9 | 0 | 3.53 |
| Julia | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0.05 |
| Kotlin | 14 | 14 | 1 | 1 | 2 | 11 | 0 | 1.24 |
| Lua | 2 | 2 | 1 | 0 | 1 | 0 | 0 | 0.02 |
| Node | 35 | 35 | 9 | 6 | 21 | 5 | 0 | 2.49 |
| OCaml | 7 | 6 | 0 | 0 | 3 | 3 | 1 | 1.71 |
| PHP | 4 | 4 | 0 | 0 | 2 | 2 | 0 | 0.24 |
| Python | 20 | 20 | 12 | 8 | 6 | 2 | 0 | 0.31 |
| R | 3 | 3 | 2 | 2 | 1 | 0 | 0 | 0.07 |
| Rust | 24 | 23 | 0 | 0 | 0 | 23 | 1 | 0.30 |
| Scala | 9 | 6 | 0 | 0 | 0 | 6 | 3 | 0.04 |
| Swift | 3 | 3 | 0 | 0 | 0 | 3 | 0 | 0.11 |
| Total | 213 | 206 | 38 | 27 | 74 | 94 | 7 | 14.78 |

Five PRs needed missing parsers, one stayed on content hold and one Rust PR matched a confirmed tool failure. The remaining 206 PRs reached the runner. The following repeated errors suggest narrow checks before running an entire group.

| Grader observation | Trials affected | Where to check first |
| --- | ---: | --- |
| Cargo unavailable in the grader shell | 23 of 23 attempted Rust PRs across 16 repositories and five version labels | Grader user and tool search path in the shared Rust image |
| sbt unavailable | 6 of 6 attempted Scala PRs | Tool availability for the Scala test command |
| Julia unavailable | 3 of 3 | Grader shell in the Julia image |
| Mix could not find Hex | 3 of 3 Elixir PRs | Package manager state under the grader home |
| Access denied to the same workspace-state lock | 3 of 3 Swift PRs | Lock ownership after setup |

Two R tasks qualified under the R parser. The third used the R JUnit parser and did not show a named regression failure. None of five attempted C/C++ tasks qualified. The causes varied, including missing required passes and one unchanged checkout that already earned credit. A language-wide exclusion would conflate these cases.

## Run accounting

The three controller sessions ran 206 reference fixes and 83 unchanged checkouts. No control ran twice. Of these 289 attempts, 284 returned a reward, including some with no test evidence. Four timed out during grading and one during setup. All 38 qualifying pairs also passed a separate check of the raw test IDs, rewards, sandbox identities and checkout pins. Setup through the network cutoff took a median 65.9 seconds and a 90th percentile of 306.7 seconds among attempts with a reward. The control as a whole took a median 101.5 seconds and a 90th percentile of 460.1 seconds across all attempts.

Peak concurrency was 24. From the start of staging to final inventory reconciliation, about 87 minutes elapsed, including the two interruptions. Controls took 14.78 aggregate sandbox-hours. Staging and five-second allowances brought the budget ledger to 15.23 hours. Holding back an additional 0.11 hours for the cleanup warning brought the total to 15.34 hours against the 100-hour limit. Final inventory showed no remaining sandboxes for this run. The attempt records used 14.9 MiB, excluding inputs and converted tasks.

Both restarts were operator-initiated. The controller reconstructed prior results and spending automatically. Recovery after loss of the controller host and fully unattended restart still need validation. This preflight did not dispatch the full dataset.
