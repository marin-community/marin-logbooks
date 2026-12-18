# Which supplement tasks should run first?

Start with the **20 combinations of declared base and log parser that have produced at least one qualifying pair** across the two offline pilots. They cover 53,749 of the 68,608 eligible PRs (78.3%). This is the size of the candidate pool. Every new PR still needs both controls before it can qualify. Estimate yield across the pool from [24 successes in 100 fresh random draws](https://github.com/marin-community/marin-logbooks/blob/1cb5f832c3ca1d93925d707da4c6cc9ae12e6e5a/logbooks/12757-swe-rebench-v2-prs/preflight/results.md).

## Keep a record of every draw

| Evidence | Combinations | Eligible PRs | Proposed handling |
| --- | ---: | ---: | --- |
| At least one qualifying pair | 20 | 53,749 | Run the unchanged recipes in seeded order. |
| No qualifying pair yet, mixed or sparse evidence | 26 | 6,648 | Keep a sample in the queue. Check Go 1.21.13 (2,527) and C/C++ with the v3 parser (1,532) first if adding diagnostic probes. |
| Same failure across multiple repositories | 10 | 8,116 | Separate the affected commands for diagnosis. Keep variants with different setup eligible for probes. |
| Missing parser | 3 | 95 | Defer before allocating a sandbox. These need parser support. |

The fresh preflight found 17 working combinations covering 48,518 candidates. Joining the [earlier frozen panel](https://github.com/marin-community/marin/issues/12757#issuecomment-7811322280) added Go 1.22.12, Go 1.20.14 and Java 21 with `parse_java_mvn`. Those three cover another 5,231 candidates. Each went zero for three or four on fresh PRs. Dropping every group that went zero in this small sample would lose known working configurations.

Preserve the original seeded rank and a reason for every hold. The group with demonstrated successes includes Python, Go, Node, Java, Clojure, R, Lua and Kotlin. A successful task on a shared image does not validate every language or version on it. Keep estimates from complete random blocks separate from any targeted selection. Report yield on the original denominator as well as yield among attempted tasks. The earlier 100 were selected for passing online and the 113 extra probes deliberately increased runtime diversity.

## What the releases share

The [main release loader](https://github.com/marin-community/marin/blob/806918574d4ba9819820ff4847d0dff60abf4537/experiments/post_training/task_curation/datasets/swe_rebench_v2/sealed.py) and [supplement importer](https://github.com/marin-community/marin/blob/c983cc2e029c1c5f0a681345492653ae70f5c00c/experiments/post_training/task_curation/datasets/swe_rebench_v2/supplement.py) both run the [same grader warm-up](https://github.com/marin-community/marin/blob/806918574d4ba9819820ff4847d0dff60abf4537/experiments/post_training/task_curation/datasets/swe_rebench_v2/grader_warmup.py) during setup and use each package's own command when grading offline.

- Every image digest in the 7,207 main packages appears in the supplement, eight in all. The supplement used two further images for Julia and Swift. The shared controller checksum matched across all 7,207 main packages and 207 packaged supplement tasks.
- 7,007 main tasks share an image, declared base and parser with the supplement. In the other direction, 67,282 of 68,608 supplement PRs (98.1%) have a base and parser represented in main. That is configuration overlap. Task identity, dependency lists, code revisions, test commands and outcomes can all differ.
- A base image supplies tools and files. Setup chooses versions, installs dependencies and runs the test command as the grader to fill caches while online. Grading starts a new shell with the network cut. An export in an installation subprocess can disappear before grading. A tool available to root can also be inaccessible to the grader. Check both the warm-up and the final grader as the actual user before changing the base image.

## Repeated failures worth isolating

| Runtime | Observation in fresh attempts | Eligible PRs in these combinations | First diagnostic |
| --- | --- | ---: | --- |
| Rust | Cargo unavailable on 23/23 across 16 repositories and five versions. One more PR was deferred. | 6,502 | Verify the installed Cargo binary under the grader account and test the main release's path selection. |
| Elixir | Mix could not find Hex on 3/3. | 759 | Check that setup and tests use the same writable home and package cache. |
| Julia | Julia unavailable on 3/3. | 495 | Check the binary and its search path as the grader. |
| Scala | sbt unavailable on 6/6. | 289 | Check for sbt in the JVM image. The 74 rows missing a parser are counted separately. |
| Swift | The same workspace-state lock failed with an access error on 3/3. | 71 | Check ownership of temporary files left by setup. |

These combinations accounted for 16 of 100 random draws and used only 2.9% of random control time. Deferral mainly avoids repeating known failures. The potential gain from repair is extra coverage. The counts above measure how often each configuration occurs. Yield after repair remains unknown.

**Rust is the first reusable repair to try.** All 151 main Rust test commands include `/usr/local/cargo/bin`, and 150 begin with the same explicit path export. None of the 6,502 eligible Rust commands in the supplement contain that directory. Of those, 6,442 mention Cargo directly. The same Rust image digest serves both datasets. The 23 graded attempts all failed before collecting any tests. [Marin #13467](https://github.com/marin-community/marin/pull/13467) reports that seven of eight Rust reference fixes worked after the offline Cargo change and use of the test environment. That result involved main tasks. The shared helper already sets Cargo offline when applicable, but that requires the shell to find Cargo first.

Test a single change to the tool search path on several original failures, leaving the image, test selection and rewards fixed. Verify that both execution phases find the right version. Then require the reference fix to pass and the unchanged checkout to fail a named regression. Preserve original results alongside any repaired results. Only build and repin an image if a required shared tool is missing or unusable on the current image. A successful path lookup alone cannot show that all dependencies are cached.

**Elixir gives a second comparison.** Both main tasks set `HOME=/workspace` in the test command and both passed the main reference check. Only 30 of 759 eligible Elixir commands mention that setting. None of the three fresh probes did. Check the cache used by Mix before copying any home setting. Other languages on the JVM or minor image have working tasks, so an image-wide hold would discard useful work. Three Kotlin/JDK 11 Maven commands also failed to load Maven's launcher even though both Java and Maven were discoverable. Keep those distinct from Gradle and the missing Scala tool.

## Controller checks

The next controller requests cancellation after **900 seconds per control**, including provisioning, setup and grading. Teardown can take longer. A pair can consume two such limits. The original preflight used 1,690 seconds. A retrospective cap keeps all 38 fresh qualifiers and saves 9.4% of time in the random arm. In the earlier selected panel it keeps 87 of 88 observed qualifiers. The slow reference took 979 seconds. Keep timeouts unresolved and preserve completed results under their original protocol.

The [local rehearsal](https://github.com/marin-community/marin-logbooks/blob/7cefdda5a978102ac6cfd0359260768e24d45439/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py) runs real controller subprocesses against a simulated provider. It kills the controller after a completed reference and during the unchanged checkout. A second scenario kills it after the reward is recorded. It also simulates the timeout warning that interrupted the preflight. No sandbox, model call, training job or full run is part of this check.

- After a hard kill with no saved grade, the supervisor resumed from the ledger, charged the full outstanding reservation and retried only the interrupted control. It observed a simulated live sandbox, waited for an empty inventory and verified the known ID before resuming.
- A saved grade without a test report remained unresolved. The controller never ran that control again. A grading timeout with a cleanup warning needed confirmation by sandbox ID. After confirmation the task stayed unresolved and the controller charged the full reservation including the cleanup allowance.
- A still-visible ID, exhausted budget, isolation error or pause prevented new work. The supervisor allowed at most two restarts. The rehearsal shortened only the supervisor's 30- and 180-second delays.

The original live run resumed twice with operator intervention. This new check validates local process recovery while the supervisor, host and ledger survive. A live controller loss, a host restart and a full-scale scheduler remain untested. The current launcher is bound to the finite preflight manifest and limits. The full pass still needs its own launch decision.

## Reproduction

Use the [commands and input pins](https://github.com/marin-community/marin-logbooks/blob/7cefdda5a978102ac6cfd0359260768e24d45439/logbooks/12757-swe-rebench-v2-prs/preflight/README.md) and [comparison script](https://github.com/marin-community/marin-logbooks/blob/7cefdda5a978102ac6cfd0359260768e24d45439/logbooks/12757-swe-rebench-v2-prs/preflight/compare_runtime.py). The main analysis reads the December 11 release at `2e60e03b38381e916f7a57c05b25e4ce5d98de9c` through the [local checkout-only rewrite](https://github.com/marin-community/marin/blob/1fb73145b86e86fe87a8e53e0da4260b5d6376ff/experiments/post_training/task_curation/datasets/swe_rebench_v2/repair_release.py). The rewrite leaves the image and native test assets unchanged. The public supplement metadata comes from `fbf0ecf50f268d5344149e2f0097db6bede83737`. The earlier panel comparison SHA-256 is `bb33c2b5bc5a5505086dd54638eadbc138cc857160110c03e73d9c383198c465`. The fresh per-recipe summary SHA-256 is `b332d55e8ebb02a1d4700a17518b7ad00a6942f1a9af7bfaf1456606a3c972b4`. The row-level artifacts remain with the experiment outputs.
