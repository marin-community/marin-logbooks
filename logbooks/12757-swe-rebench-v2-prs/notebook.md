---
marin_base: e6e2fd1ff17365b38bff6da29d2788960b271199
archive_template_revision: a4ac990ec8f0be4cb6174c843c4643c1df1987e8
issue: https://github.com/marin-community/marin/issues/12757
---

# Can SWE-rebench V2-PRs supply verifiable RL tasks?

## Three-repository result as of 2026-12-02

All 30 sampled PRs produced the expected empty-patch and reference-fix rewards twice. For 25, an identified regression test actually failed at base. Of those, 22 also had a clean reference command on both repeats. My prompt and verifier review shortlists five packages as supplied, plus one xgcm task after a setup repair. The experiment measured executable training-data yield. Training value remains unmeasured. [Results by repository](#three-repository-extension) · [Per-PR results and candidate identities](results.md)

## Initial xgcm pilot

All ten frozen PRs from `xgcm/xgcm` ran in Harbor. Six had a reproducible, individually observed regression, and one (#456) is my candidate for formal curation after prompt and test review. The review identified a missing optional dependency even for that candidate. This is a single-repository feasibility result. No model training was part of the pilot. [Marin issue #12757](https://github.com/marin-community/marin/issues/12757)

## Inventory and overlap

| Measure | Result |
| --- | ---: |
| Supplement rows | 126,300 |
| Distinct case-normalized PR IDs | 122,910 |
| Repositories represented | 3,221 |
| Distinct PRs with a pinned base mapping and a named fail-to-pass test | 122,910 |
| Also have a nonempty test command and a known log parser | 122,738 (99.86%) |
| Match a PR in main V2 | 156 |
| Match a PR in Marin's 7,207-task V2.1 retained release | 13 |

The denominator for recipe coverage is distinct PRs. For repeated IDs, take the first occurrence in parquet shard and row order. All 172 unsupported recipes named parsers absent from the pinned converter: sbt (139), OCaml v3 (25), cpp (6), and googletest (2). The inventory checks field presence and parser lookup. A recognized recipe can still fail at installation, test collection, execution, or grading. [Pinned supplement](https://huggingface.co/datasets/nebius/SWE-rebench-V2-PRs/tree/fbf0ecf50f268d5344149e2f0097db6bede83737) · [Pinned main release](https://huggingface.co/datasets/nebius/SWE-rebench-V2/tree/d7608f017a29ab256400ad4b73d5248d97204966) · [Counts](inventory-summary.json)

For the V2.1 overlap, reconstruct Marin's task ID from each upstream row locator and importer version, join to the retained census, and compare case-normalized PR IDs. All 7,207 retained IDs resolved to distinct upstream PRs. None of the ten pilot PRs matched. Other Atlas sources may contain the same repair under a different identity. The inspected serving catalog listed six declarations matching SWE-rebench and zero explicitly naming SWE-rebench-V2-PRs. This pilot has admitted zero rows to curation. [Matched PRs and release](atlas-overlap.json)

## Pilot selection

xgcm implements operations on staggered grids. Its 13 distinct supplement PRs use one declared Python 3.10 base and pytest runner. This gives a scientific use case and lets us test whether environment setup transfers across PRs. Choose the first ten by a seeded hash of PR ID before reading outcomes. Keep the original membership even when a PR has weak tests. This selection measures feasibility in one supported repository. It cannot estimate the percentage of the whole supplement that will pass. [Frozen IDs, base commits and row locators](pilot.json)

## Packaging and patch preflight

The adapter reuses the V2.1 converter's shared Python image binding, setup command, verifier renderer, protected grading contract, and native Harbor importer. It derives the source working directory from the repository name, supplies Python for this pilot, and derives test paths from the test patch. The runtime workspace is `/testbed`. Missing descriptive tags and quality flags become empty lists. The upstream task-image reference is unnecessary for this converter. It keeps the supplied prompt under Marin's environment preamble and preserves the test and solution patch bytes. [Converter revision](https://github.com/marin-community/marin/blob/5c189924504d39376e0618936885d49dcaf84bab/experiments/post_training/task_curation/datasets/swe_rebench_v2/convert.py)

All ten serialized TaskSpecs round-tripped through the typed model and the native package writer. The checks compare every materialized file with the packaged bytes, unpack the private verifier data, verify the supplied test command and test IDs, and check the shell entry points. Harbor loaded all 40 planned trial configurations. Each reference patch applied at its exact base commit, and each test patch applied both before and after the reference change. These 30 git checks fetched touched files at the pinned commit and executed no repository code. [Package IDs and checksums](packaging.json) · [Patch evidence](patch-checks.json)

## What the preliminary review found

- There are nine distinct test patches among the ten PRs. Both #383 and #385 add the same assertion that a call with `keep_coords=False` emits a deprecation warning. #385 also asks the solver to remove a dependency. The active regression assertion provides no evidence about dependency removal, and the supplied command runs one test file. Count these separately when reporting verified PRs and distinct verifiers. [#383](https://github.com/xgcm/xgcm/pull/383) · [#385](https://github.com/xgcm/xgcm/pull/385)
- #218 has a closer match. The new test constructs a grid with scalar boundary and fill arguments and another with equivalent per-axis dictionaries, then compares both attributes of the resulting axis. The assertion tests the requested behavior and allows different implementations. [#218](https://github.com/xgcm/xgcm/pull/218)
- Four rows supply zero pass-to-pass IDs (#362, #368, #418, #441). Report this explicitly for those rows. They can provide evidence of a regression being repaired, but their designated test lists cannot establish preservation of existing behavior.

## Original control design

Run the Harbor `nop` and `oracle` agents twice per PR in separate fresh sandboxes under the SWE-rebench DATA organization. Start with the first frozen PR (#270) and inspect its four control outputs before spending on the remaining nine. Keep the full supplied test command. Require reward 0 and at least one observed named regression failure on the empty patch, reward 1 and all required tests observed passing on the reference fix, and all designated existing tests passing on both. Distinguish a collection error, missing named result, reward mismatch, and disagreement between repeats. Retain the Harbor result, verifier report, parsed test results, and execution log for each attempt. [Marin trial driver](https://github.com/marin-community/marin/blob/5c189924504d39376e0618936885d49dcaf84bab/experiments/post_training/task_curation/swe_rebench_fidelity_driver.py)

## Executed controls

All 40 original Harbor trials finished in fresh Daytona DATA sandboxes. Each PR had two empty-patch trials and two reference-fix trials. Every PR scored 0/0 on the empty patch and 1/1 on the reference. Each pair reproduced the same named outcomes. The stricter rule yielded six verified PRs, representing five distinct test patches. All 40 sandbox deletions were confirmed before the next allocation.

| PRs | Empty checkout | Reference fix | Interpretation |
| --- | --- | --- | --- |
| #218, #270, #354, #383, #385, #456 | At least one named regression failed. Every named existing test passed. | All required tests passed. | Six mechanical passes. #383 and #385 share the same runtime, grading contract and executable Python fix. |
| #362, #368, #418, #441 | Pytest could not collect the module because the new API did not exist at the base commit. Zero named regressions ran. | All required tests passed. | Four informative API changes, each excluded by the issue's rule requiring a named baseline failure. A collection error would need a distinct acceptance rule. |

On five PRs (#362, #368, #418, #441, #456), the reference fix earned full reward even though the test command exited 1. In each case, an unlisted test attempted to use SciPy and failed on import. Record the command exit status and any unlisted failures alongside the reward. The first four also have zero designated pass-to-pass tests. [Per-PR results and candidate identities](results.md)

The 40 original runs used **29.65 sandbox-minutes**, measured conservatively from each creation request to confirmed deletion. Median time from provision start to agent setup was 24.8 seconds, including image and repository preparation. At public rates for 4 vCPUs, 8 GiB RAM and 10 GiB disk, the estimate is **$0.164 total, or $0.027 per mechanically verified task**, including all unsuccessful controls. Actual organizational billing was unavailable. All ten original packages used one shared conversion recipe and required zero manual edits per PR. Human review time was not instrumented. [Daytona pricing](https://www.daytona.io/pricing)

## Curation decision

I would carry #456 forward because the assertions test the requested public behavior against independently calculated arrays. #218 is a reasonable guided debugging exercise, though its prompt nearly gives away the one-line fix. #354 has substantial scientific software content; its exact private helper name appears in the supplement's separate interface field, which the pilot does not give the solver. #270 combines several requests. #383 and #385 use identical graders for materially different prompts. These are reviewer judgments, not measured training effects. [Per-PR review](prompt-review.md)

The native TaskSpecs use the V2.1 audit branch's `integrity_contract` and `execution_requirements` fields. The checkout's main-line TaskSpec reader rejects those two extra fields; neither field was declared in the main-branch schema inspected at `9868ba3f04e7c698b2257e23d02c81ffa880b90b`. Main's Harbor package importer can instead lower the materialized package to a ScriptGrader TaskSpec with episode settings. The handoff stores that separate representation and identity. The executed controls qualify the native representation. Registering the candidate in the selected curation lane, qualifying its representation there, publishing the retained population, and refreshing the serving catalog remain pending. [Per-PR results and candidate identities](results.md) · [Main-line importer](https://github.com/marin-community/marin/blob/e6e2fd1ff17365b38bff6da29d2788960b271199/lib/taskcompendium/src/taskcompendium/importers/harbor/package.py#L379)

The three-repository extension below repeats the frozen pilot sampling procedure. Review three inexpensive checks ahead of handoff: whether the whole reference command succeeded, whether an actual named regression failed at the base commit, and whether other PRs have the same base and grading inputs. Preserve legitimate collection-only cases for a separate study. A filter based solely on a nonempty list of pass-to-pass tests needs evidence from more repositories.

## Setup repair and local handoff

Adding a digest-pinned SciPy 1.15.3 wheel to #456's setup fixed the unrelated failure. The original and repaired packages have separate IDs. The image, original test command, hidden test patch, named test lists, reference fix and prompt were preserved. Both repaired reference runs exited 0 with 55 tests passing, one skipped and seven expected failures. Both empty runs still showed exactly the intended named regression and all 53 designated existing tests passed. The four extra controls took 2.74 sandbox-minutes. Total usage for the original sample and repair was **32.4 of 240 approved sandbox-minutes**, about **$0.18** at public list prices. All 44 sandbox identities were unique and all deletions were confirmed.

The locally staged candidate for curation is the repaired native TaskSpec for #456. The manifest gives its ID, the verified package checksum, the four underlying evidence directories, and the ID of the main-import staging version. The latter has static validation only. Production curation admission and serving publication are pending. [Per-PR results and candidate identities](results.md)

## Reproduction

The checkout base is `e6e2fd1ff17365b38bff6da29d2788960b271199`. The adapter, TaskCompendium helpers, and Harbor schema come from `5c189924504d39376e0618936885d49dcaf84bab`. The inventory used Python 3.12, PyArrow and huggingface_hub. It streamed projected columns in 95 seconds with peak RSS 421,944 KiB. Detailed inventory, source rows and candidate TaskSpecs sit under `artifacts/issue-12757/` in the worktree. The package hashes identify the exact spec bytes independently of that location.

From the checkout root, use the Marin Python environment with the pinned adapter's dependencies installed. The first command extracts the referenced Git revision; the inventory and row fetches read public HF data. The overlap script also needs an authorized path to the retained release census.

```bash
book=logbooks/12757-swe-rebench-v2-prs
bash "$book/prepare_adapter.sh"
python "$book/inventory.py"
python "$book/fetch_pilot.py"
bash "$book/run_package.sh"
python "$book/check_patches.py"
PYTHONPATH=artifacts/issue-12757/adapter/lib/taskcompendium/src python "$book/atlas_overlap.py" "$CENSUS_PATH"
```

`prepare_control.py DESTINATION INSTANCE_ID {nop,oracle} {1,2}` materializes one package in a fresh directory and validates its trial configuration with the pinned Harbor version. Running the resulting Harbor trial is a separate, billable step.

To reproduce the native package identity, use the exact [xgcm packager](executed/xgcm/package_pilot.py) in place of `package_pilot.py`. The checkout scripts include later formatting. The original package identity includes the adapter source digest.

## Three-repository extension

Choose ten distinct PRs per repository. The supplement contains 13 distinct PRs for xgcm (grid-aware array operations), 14 for specutils (astronomical spectra), and 12 for libpysal (spatial analysis). Selecting projects that share the same Python 3.10 image and pytest parser tests whether one packaging route transfers across projects. The comparison covers a single runtime family. All 30 sampled IDs are absent from the 7,207-PR sealed V2.1 census. [Frozen extension sample](three-repo-extension.json) · [Retained V2.1 overlap](atlas-overlap.json)

Build and check the 20 new packages against their pinned base commits. For each PR, the test patch applied at base, the reference patch applied at base, and the test patch applied after the reference. Interleave the two new repositories during replay. Run the empty and reference controls twice each on fresh workers. Report the original 120 controls separately from setup repairs. A clean command means that the entire test command supplied in the row exited zero on both reference runs. It can cover as little as one test module.

| Repository | Sampled PRs | Expected rewards twice | Named regression reproduced | Also clean on both reference runs | Distinct clean verification setups |
| --- | ---: | ---: | ---: | ---: | ---: |
| xgcm/xgcm | 10 | 10 | 6 | 5 | 4 |
| astropy/specutils | 10 | 10 | 10 | 9 | 7 |
| pysal/libpysal | 10 | 10 | 9 | 8 | 8 |
| **Total** | **30** | **30** | **25** | **22** | **19** |

Four xgcm baselines stopped during test collection. On libpysal #761, both baseline pytest commands exited zero with 46 tests passing. Registering the exponential kernel in the reference fix added the 47th test case, so the declared regression was missing on both baselines. Its numeric assertions passed on both reference runs. This is evidence of a feature being added, with no directly observed failing assertion before the fix.

Three more tasks earned reward 1 despite failures elsewhere in the reference test command. Xgcm #456 needed SciPy. Specutils #1184 failed a WCS transformation test with an unexpected world-coordinate argument. Libpysal #678 exercised APIs removed by the installed NumPy and Shapely versions. Three pairs of distinct PR IDs shared the same repository, base, installation configuration, test patch and named tests, leaving 19 distinct verification setups among the 22 clean PRs.

**Five original packages** are staged for curation review. Specutils #1104 checks FITS mask values and types across a write/read cycle, #1141 checks spectral moments against expected values and physical units, and #1185 exercises automatic SDSS-V spectrum loading including BOSS-only inputs. Libpysal #640 checks subgraph edges, order and isolates, and #709 checks the relationship between Gabriel and Delaunay triangulations. With the separately repaired xgcm #456 there are **six candidates across three projects**. The shortlist is a single reviewer's judgment. For example, libpysal #721 also ran cleanly, but its added assertion checks the dimensions of a catalog while the task asks for a specific dataset. The main-import versions have static schema validation. The live controls exercised the native packages. All six await formal Atlas curation. [Review by PR](extension-review.md) · [Per-PR results and candidate identities](results.md)

The 120 original control runs used 87.62 sandbox-minutes. The four separate setup-repair runs bring cumulative usage to **90.36 of 240 approved sandbox-minutes**. All 124 sandboxes were unique, their lifetimes did not overlap, and deletion was confirmed for each. Median provisioning and setup time was 24.8 seconds for xgcm, 26.8 for specutils, and 30.4 for libpysal. [Per-PR results and candidate identities](results.md)

For the next batch, reuse this image and converter on more repositories with the same declared runner. Record whether the baseline actually runs the regression, whether the full supplied reference command succeeds, and whether another PR has the same verifier. Inspect the prompt and assertions on the surviving rows before staging them for training. The three selected projects demonstrate that this workflow transfers. A broader yield estimate needs repositories sampled across other image and parser families.

### Reproduce the extension

Use the same pinned adapter and Harbor environment as the original pilot. From the checkout root:

```bash
book=logbooks/12757-swe-rebench-v2-prs
python "$book/extend_sample.py"
python "$book/extension_packages.py"
python "$book/check_patches.py" --extension
# The following replay step uses a billable DATA organization.
python "$book/extension_replay.py"
python "$book/summarize_replay.py" --extension
python "$book/compare_repositories.py"
# Use the main-schema TaskCompendium environment for the final static import.
python "$book/stage_candidate.py" --extension
```

The sample uses the same seed and first-occurrence rule as xgcm. The [extension packager](executed/extension/package_pilot.py) preserves the source bytes used in the original package identities. [Row-level prompt review](extension-review.md)

## Upstream diagnoses across the full supplement

**An exact `meta.llm_metadata.code == "A"` filter selects 70,466 of 126,300 released rows (55.79%), or 68,608 of 122,910 distinct PRs (55.82%).** This covers every repository and language in the pinned PR supplement. The upstream LLM compared the task statement, test changes, and reference fix. Its structured `code` can be read directly. The separate `reasoning` field explains its judgment. [Authors’ diagnostic rubric, Appendix A.3.6](https://arxiv.org/pdf/2602.23866#page=19) · [Pinned release](https://huggingface.co/datasets/nebius/SWE-rebench-V2-PRs/tree/fbf0ecf50f268d5344149e2f0097db6bede83737)

| Stored code | What the upstream judge flagged | Released rows | Distinct PRs | Share of distinct PRs |
| --- | --- | ---: | ---: | ---: |
| A | Solvable as written. The judge considered the requirements clear and the tests aligned. | 70,466 | 68,608 | 55.82% |
| B1 | Coupled tests. An otherwise correct fix can fail a test for unrelated behavior. | 6,145 | 5,993 | 4.88% |
| B2 | Implicit naming. Tests require a name or function signature the prompt leaves unspecified. | 7,529 | 7,356 | 5.98% |
| B3 | External information. Solving the task requires material available only through an external link. | 1,418 | 1,370 | 1.11% |
| B4 | Ambiguous specification. Expected behavior, reproduction details, or acceptance criteria are missing. | 28,826 | 27,996 | 22.78% |
| B5 | Unrelated patch changes. Tests can require incidental edits bundled with the reference fix. | 7,749 | 7,548 | 6.14% |
| B6 | Implicit knowledge. The solver needs information it cannot infer from the prompt or repository. | 626 | 609 | 0.50% |
| B7 | Inline test. A test is included in the solution patch itself. | 0 | 0 | 0.00% |
| Multiple B codes | Multiple B codes stored together, such as `B2\|B4`. | 2,333 | 2,250 | 1.83% |
| A plus B codes | A and at least one B code stored together, such as `A\|B5`. | 127 | 123 | 0.10% |
| Missing | The released row has no usable code. | 1,077 | 1,053 | 0.86% |
| Unrecognized | An incomplete code or free text occurs in the code field. | 4 | 4 | <0.01% |
| **Total** | | **126,300** | **122,910** | **100%** |

The table counts each PR once using its first row in shard order after case-folding `instance_id`. Duplicate rows gave different code strings for 861 PRs. For 522 of those, the choice of row can change whether the PR passes the exact-A filter. The filter excludes mixed strings such as `A|B5`.

**Multiple diagnoses can apply.** To find all PRs flagged for an issue, read the Boolean fields in `meta.llm_metadata.detected_issues`. For example, 30,461 distinct PRs have the ambiguity flag set, while 27,996 carry the single code `B4`. True-flag counts overlap across categories. B7 appears in the paper’s rubric. This release has zero B7 codes and no populated Boolean B7 field.

**How this relates to the execution pilot.** An `A` is an upstream prediction about the task. A clean replay requires an observed named failure before the fix and a successful full test command after the fix, reproducibly. Of our 30 sampled PRs, 22 earned an upstream `A`, 22 passed clean replay as supplied, and only 16 met both criteria. Libpysal #721 met both even though adding the wrong dataset could satisfy its catalog-size assertion. The six shortlisted tasks reflect a separate, single-LLM review of the prompt and the behavior the tests reward. The full-supplement counts above measure label prevalence. Execution yield and training benefit across the full supplement remain open.

On the first row for each distinct PR, the numbers of true Boolean flags were B1 (6,636), B2 (9,316), B3 (2,027), B4 (30,461), B5 (8,259), B6 (769). 6 exact-A PRs also had at least one true Boolean flag. Run `python logbooks/12757-swe-rebench-v2-prs/diagnosis_counts.py` with the same Python environment as the inventory. [Counting code](diagnosis_counts.py)

## Which filters should we apply?

Two decisions have the largest measured effect here. We can select tasks the upstream LLM considered clearly specified. Independently, we can select tasks whose reference fix runs cleanly in our environment. Both are deterministic filters once the annotations and replay logs are available. Their usefulness for training is an empirical question.

| Choice | What changes if we require it? | Original pilot PRs retained |
| --- | --- | ---: |
| **Upstream annotation** | Include any code, keep only exact `A`, or exclude selected diagnoses. For example, a workflow with access to external material might keep B3. The choice also needs an explicit rule for mixed and missing codes. | **30/30** unrestricted, **22/30** exact A |
| **Released reward** | Require the empty patch to earn 0 and the reference fix to earn 1 on both repeats. The reward checks the tests listed in the row. A missing test on the original code can still yield the expected reward of 0. | **30/30** |
| **Observed failure on the original code** | In addition to the reward check, require at least one listed fail-to-pass test to actually run and fail at base, all listed pass-to-pass tests to stay green, and repeatable named outcomes. This excludes four collection errors and one test case discovered only after the fix. | **25/30** |
| **Clean reference command** | Require the whole test command supplied in the row to exit 0 on both reference runs, including tests outside the named lists. A nonzero exit can also be routed to setup repair. Recording the exit code costs no extra run. | **23/30** on its own, **22/30** together with the observed-failure rule |
| **Entire repository suite** | Run the project’s broader suite when the supplied command targets only selected files. This may catch unrelated regressions, takes additional compute, and needs a reproducible suite command per repository. A successful supplied command can also include skipped tests. | Not measured |
| **Duplicate verification setups** | After filtering, optionally keep one PR per identical repository, base commit, install configuration, test patch and named-test lists. Different prompts can share the same reward signal. | **19 distinct setups** among the 22 PRs satisfying both execution rules |
| **Prompt and grader quality** | Optionally review a sample, send flagged tasks for a second judgment, or require review for every candidate. Check whether a plausible wrong answer can earn credit and whether a correct answer needs information missing from the prompt. | One LLM reviewer shortlisted **5 of the 22** as supplied. A separately repaired xgcm task brought the shortlist to **6**. |

**Combining rules.** Exact A plus both execution rules retains **16/30** as supplied. Six B-coded PRs passed both execution rules. Conversely, six A-coded PRs fell short on at least one execution rule. The 30 PRs were sampled from three Python repositories and cannot establish how many of the 68,608 exact-A PRs would pass at scale. [Pilot outcomes](https://github.com/marin-community/marin-logbooks/blob/fb254441cbbdf7cae991cfee8e08630ece174c6d/logbooks/12757-swe-rebench-v2-prs/results.md)

For the next batch, record the upstream code and flags, named test outcomes, and full command exit separately. That lets us compare retention under several policies from the same runs. Sampling some B-coded PRs alongside exact-A PRs would show what an A-only policy discards. Keep a setup-repaired task as a separate version when reporting yield.

## December 3 · Cross-repository exact-A panel

We froze 100 distinct PRs across 87 repositories after upstream code-A selection. The manifest and seed are in [exact-a](exact-a/README.md). The experiment measures execution-based yield and the cost of verification across the sampled population. Source fields were staged for all 100. Native package validation succeeded on 97 standard packages and all ten smaller-worker variants. The three first-pass holds stay in the yield denominator.

The coordinator runs up to four isolated Harbor controls concurrently under a cumulative 24 sandbox-hour allowance. NoP and oracle each get a fresh checkout. The first Rust pair produced two zeros after both test commands failed to locate Cargo. In contrast, geopy #483 supplied positive evidence on both controls. The reference fix on dtsgenerator #244 earned reward 1 and exited 1. These are individual examples; the population estimate requires the complete panel.

[Source reader](fetch_exact_a.py) · [Native packaging](package_exact_a.py) · [Control dispatcher](replay_exact_a.py) · [Pair and resource accounting](summarize_exact_a.py)

## December 4, 2026 · Larger qualification sample and first coding-agent result

Of the original 100 distinct PRs, 23 qualified with a clean reference command and eight qualified with persistent failures outside the named tests. For those eight, the fixed checkout preserved the previously passing tests, introduced no parsed failures or errors, and passed every named test. The unchanged checkout had to fail a named regression. Packaging holds remain in the original denominator. [Control-pair qualification](atlas_qualification.py)

The expansion takes the next 250 distinct exact-A PRs in the same seeded order across 220 repositories. All 250 source rows were recovered from the pinned release. Of these, 241 are packaged for execution. Four large rows await a higher-memory packaging path and five are held for content review. This is a checkpoint during qualification. Each packaged task uses its supplied command, with up to 30 minutes for that command, 40 minutes for verification and 60 minutes for environment setup. Each control uses 1 vCPU and 4 GiB. [Draw](freeze_atlas_sample.py) · [Packaging](package_atlas_sample.py) · [Control scheduling](replay_atlas_sample.py) · [Attempt deadlines and accounting](replay_exact_a.py)

On the previously qualified geopy/geopy#483 task, Terminus-2 with GLM-5.3 moved the geocoder implementation to the requested module and provided compatibility for the old import path. The packaged grader awarded 1. The run took 246 seconds from coordinator start through grading and teardown. It made 13 model requests. This single hand-picked task validates the agent and grader integration. The difficulty estimate will use one attempt on each of 100 seeded qualified tasks. [Original PR](https://github.com/geopy/geopy/pull/483)

### December 4, 2026 · Source checkpoint for the 16-sandbox expansion

The [run-code index](run-code.md) maps each experiment stage to its driver, records the deployment settings and source digests, and identifies the completed smoke tests and pending full-panel measurements.

## December 17, 2026 · Fresh PRs with offline grading

[Marin #12757](https://github.com/marin-community/marin/issues/12757) needs a yield estimate before screening the 68,608 distinct PRs labeled A. The [earlier paired controls](https://github.com/marin-community/marin/issues/12757#issuecomment-7811322280) retained 88 of 100 tasks that already worked online. The new [preflight](preflight/README.md) samples 100 fresh PRs for the estimate and another 113 for coverage. It runs the supplied reference fix first to avoid paying for an unchanged checkout where the fix cannot qualify.

Of 213 PRs, five needed an unavailable parser and one remained on content hold. All 207 others converted on the same shared runner as the frozen panel. On 183 historical controls with available receipts, the classifier reproduced 182 earlier classifications. One incomplete report moved from no test evidence to missing report. Neither outcome qualifies.

The controller drained four reference attempts before restarting. The next invocation found zero live sandboxes, recovered those four receipts and retained the same 0.254 sandbox-hours, including staging and safety margins. Two fixes earned full credit but the supplied commands exited nonzero with no parsed failure IDs. Both stopped there. The other two advanced to fresh unchanged checkouts. Neither produced a named regression failure. The WebSockets task failed test collection and the Grype task failed to compile.

The source checkpoint follows dispatch. The two controller sessions began at 20:38 and 20:46 UTC under the run label `p12757-preflight-6f63a9e0b4`. The second filters the cleanup inventory by label, distinguishes setup timeouts and can pause repeated tool or report failures within a shared recipe. The archived scripts include formatting, an optional comparison with private pilot receipts and a simplified staging command. They retain the input and converted catalog hashes used for dispatch. The original controller source snapshot is stored with the experiment under SHA-256 `be69a843ea1434abf0ecd16116b25b957f057d3c9bafef4ef023a8705afdacc5`.

### December 17, 2026 · Grader timeout and recovery

A timeout during grading on SourceCred #1676 also raised a process cleanup warning. The controller stopped admitting work and let existing controls finish. The provider reported both this sandbox and the timed-out Marp #359 sandbox absent on direct lookup. Nine other sandboxes matched running controls. [Recovery](preflight/batch.py) requires the run inventory to empty and verifies deletion by ID for the timeout with a cleanup warning. [Accounting](preflight/schedule.py) retains the original warning and the remaining reservation. Neither timed-out control gets a second attempt.

### December 17, 2026 · Fresh execution yield and scale estimate

**24 of 100 random PRs qualified** on the shared runner. Of the 44 that produced the expected pair of rewards, 19 lacked sufficient evidence on unchanged code and one introduced new failures. Requiring a clean reference command would retain 18. The [stage counts, timings and runtime coverage](preflight/results.md) include a separate 14 qualifying tasks in 113 targeted probes. The preflight used no solver and changed no catalog entries.

The third controller session resumed at 21:35 UTC using [the recovery checkpoint](https://github.com/marin-community/marin-logbooks/commit/366f86f5db07ca8d130596712278673ad7f576bc). It recovered 251 receipts and retained the unused part of the reservation for the cleanup warning. Final inventory at 21:55 UTC was empty. The run counted 15.34 of its 100 allowed sandbox-hours including staging and margins. The 289 attempts covered 206 distinct PRs without repeating a control.

At 4.22 minutes per random draw, a pass over all 68,608 exact-A PRs would need roughly 4,825 sandbox-hours. The estimate includes failed controls. Three timeouts consumed a fifth of random-sample time. A retrospective 15-minute limit on each control would have saved 9.4% and kept all 24 observed qualifiers. Cargo was unavailable on 23 of 23 attempted Rust PRs. That failure is frequent but cheap. Check shared runtime setup and unattended recovery before scaling. The full pass remains unlaunched.

### December 18, 2026 · Shared runtimes and automatic recovery

**Twenty combinations of declared base and log parser have produced at least one qualifying pair.** Their 53,749 candidates include 5,231 in three combinations that passed in the earlier panel but yielded no successes on the fresh draws. Keep the original seeded rank and record holds. [Triage and transfer from the main release](preflight/readiness.md)

The two sources share all eight main image digests. The Rust test command includes the system Cargo directory in 151 of 151 main packages and zero of 6,502 eligible supplement PRs. Try matching the grader environment before rebuilding an image. Guard against treating a working executable as a working task. Each candidate still needs both controls.

The [source checkpoint](https://github.com/marin-community/marin-logbooks/blob/7cefdda5a978102ac6cfd0359260768e24d45439/logbooks/12757-swe-rebench-v2-prs/preflight/README.md) records the local checks and metadata scans. The published scripts reproduced the overlap counts and passed both scheduling checks on Python 3.12 with a local provider and temporary ledgers. A real controller process was killed while its supervisor stayed up. The interrupted control with no grade was the only one retried. Cleanup uncertainty required direct confirmation, and the spending cap and isolation failure stopped dispatch. This checks automatic recovery on a surviving host. A live service interruption remains untested. The new 15-minute control limit would retain all 38 fresh qualifiers and 87 of 88 earlier ones. No new Daytona allocation, solver run or full pass was started.

### December 18, 2026 · Rust repair on five original failures

The main release’s test path restored Cargo lookup on all five supplement PRs without changing the image. **None passed the reference checks.** Two needed uncached packages, Wasmtime failed to compile after the reference script excluded one Rust source file, Solana reached the 900-second deadline and rust-analyzer earned 1 while two other tests failed. Its supplied regression also appears unrelated to the requested change. The extra five controls used 32.6 aggregate sandbox-minutes. The controller verified that all five sandboxes were gone. [Results and file-selection check](preflight/rust.md#results-on-december-18)

Use the [pinned Rust commands](https://github.com/marin-community/marin-logbooks/blob/edd035ec3b45cbb45d531d1b66a630df05c54b5b/logbooks/12757-swe-rebench-v2-prs/preflight/rust.md), with no changes to test IDs or the paired rule. The new packages were built alongside the originals. Defer a large Rust run and prioritize the combinations that already produced working pairs. The five deliberately selected failures give no population yield estimate.

### December 18, 2026 · First pass through the supplement

**53,535 PRs across 2,386 repositories remain for packaging and offline checks.** Start with the 20 combinations of base environment and log parser that produced at least one qualifying pair in either pilot. They cover 53,749 of the 68,608 unique PRs with diagnosis A. Keep the original random order across all repositories. Preserve the other 14,859 ranks for later sampling (6,648), investigation of shared failures (8,116, including Rust) or missing parsers (95).

Set aside eight existing packaging holds and 206 earlier offline attempts in the selected combinations. The 206 include the frozen 100, 81 random draws and 25 coverage probes. The [queue builder](https://github.com/marin-community/marin-logbooks/blob/a68046f9256e825c66f9f731dd867e13eb2fa1b1/logbooks/12757-swe-rebench-v2-prs/preflight/screen.py) checked the task hashes and 356 control records. It reproduced the verdicts of graded controls from the saved reports, named tests and logs. Five attempts without a grade remain unresolved. Of 126 qualifying pairs, nine have existing content holds. One of those nine took more than 900 seconds on a control. Retain their original results. Reuse requires a matching task and execution configuration. None of these checks grants training admission.

The first 159 pending PRs come from the older draws. They still need the offline protocol, and removing the selected panel makes this opening block unrepresentative. The next pending PR has global rank 452. For a fresh yield estimate use complete random blocks beyond the original 450 ranks and account for coverage probes at their natural ranks. Report any packaging holds in the denominator.

**Capacity estimate.** Applying a 900-second cap per control retrospectively to the 81 random draws in scope gives 21,237 seconds, or 4.37 sandbox-minutes per PR. Skip the unchanged checkout after a reference timeout. That projects to about 3,899 sandbox-hours, 6.8 days at 24 busy workers or 10.2 at 16. The [preflight price assumptions](preflight/results.md#resource-estimate) give about $451. This is a planning estimate from a small sample that helped choose the configurations. It excludes staging, retries, extra cleanup time, idle capacity and model calls. No paid work started. Test live recovery on a bounded block before unattended execution.

#### Reproduce the queue

Use Python 3.12.3 with PyArrow and huggingface_hub, the [pinned supplement](https://huggingface.co/datasets/nebius/SWE-rebench-V2-PRs/tree/fbf0ecf50f268d5344149e2f0097db6bede83737) and the archived local pilot evidence. The task packages, receipts and row-level manifests stay with the experiment outputs. The public source alone cannot reproduce the exclusions without those records. The [runtime comparison](preflight/readiness.md#reproduction) produced `focus.csv` with SHA-256 `a2fe0d54a5ac00d0130dad3bb4c2fb56ffad1ae3703004aa664dfbbe901eb873`.

```bash
export ROOT="$PWD/artifacts/issue-12757/preflight-20261217"
book=logbooks/12757-swe-rebench-v2-prs
export PYTHONPATH="$book/preflight:$book"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run --no-project --python 3.12.3 --with pyarrow==23.0.1 --with huggingface_hub==1.21.0 \
  python -B "$book/preflight/screen.py" "$ROOT/../readiness-20261218/focus.csv" "$ROOT/../screen-20261218"
```

A second pass using the published script reproduced all three file hashes. The queue preserved the first 450 random draws and all 113 additional probes. Merging the two output streams by rank recovered 68,608 distinct PRs in the original hash order. The SHA-256 digests below identify the local files.

| File | SHA-256 |
| --- | --- |
| `queue.csv` | `4472379d29631ba36e4370267b6127ea791c8ed3aa2f6f283d1300a492f4094e` |
| `held.csv` | `cf2502cd091469295f0ff7934c08dd927ac3bc41472f5437ad341feb37d4ee82` |
| `summary.json` | `11a2611531701a7c562427eb03abe7571d2f178f4af0859e2eff1f5d26d3e273` |

### December 18, 2026 · Automatic restart on two live PRs

**The supervisor recovered after one controller crash between sandboxes.** It preserved the first grade and submitted only the interrupted control on restart. It needed no operator intervention. This exercises the controller and its local ledger while the host and supervisor remain available. It leaves recovery with a live orphaned sandbox, a provider outage or host loss untested.

Use the [pinned commands](https://github.com/marin-community/marin-logbooks/blob/2b640627adc3978d2a6c5d804c510ce24210f05e/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#live-recovery-on-the-first-two-queued-prs) with Python 3.12.3, the Data account and the archived rows at queue positions 1 and 2, global ranks 3 and 4. The converted catalog SHA-256 was `4d02e6cf5ba891f0cc67516c3ef09337a8a060290d530adf42e9011c809dc27a`. The test allowed one CPU sandbox at a time, network access for setup, offline grading, 900 seconds per control, one automatic restart and a two-hour cap. It used no model.

The [test](https://github.com/marin-community/marin-logbooks/blob/2b640627adc3978d2a6c5d804c510ce24210f05e/logbooks/12757-swe-rebench-v2-prs/preflight/live_controls.py) sent SIGKILL to its own controller after the first sandbox closed and the next reservation reached disk. The supervisor waited 30 seconds. The controller recovered the ledger 32 seconds after the interruption, then retried the reservation at 52 seconds. PennyLane’s first reservation never opened a sandbox. The audit matched the original receipt hash, reproduced all three graded verdicts, and confirmed an empty inventory and the absence of each of the three sandbox IDs. The controls used 260.769 seconds (4.35 sandbox-minutes). The budget ledger counted 2,380.769 seconds (39.68 minutes) including 2,105 seconds for the interrupted reservation and five seconds per completed control. The provider bill was not checked.

- [dtsgenerator #244](https://github.com/horiuchi/dtsgenerator/pull/244) earned 1 on the reference and passed all 50 required tests. Mocha reported 52 passing and one failing. A separate test requested a remote JSON schema. The offline connection failed. Both earlier online references had also failed the same test, receiving HTML. The parser listed no failed test ID, so exit 1 could not enter the persistent-failure comparison. The runner held the task before the unchanged control.
- [PennyLane #7347](https://github.com/PennyLaneAI/pennylane/pull/7347) passed all 43 named tests on the reference. The unchanged checkout earned 0 because two test modules could not import new symbols. Pytest stopped during collection with exit 2. No named regression actually ran and failed, so the pair did not qualify. Both earlier online runs showed the same collection errors.

The local continuation record contains the four receipt hashes, including the unused reservation, and the next PR. Its SHA-256 is `7204b3a0c06b739e004ad8b88fef7f4ceb0637db946051dafc8b81a88528304d`. Keep the frozen queue intact. Resume with position 3 (global rank 5), leaving 53,533 entries for packaging and execution. These two cases test recovery and come from the earlier draws. They provide no independent estimate of yield. No full run has started.

### December 18, 2026 · Launch of the offline runtime screen

**50,358 of 53,533 PRs (94.1%) packaged.** The [packager](https://github.com/marin-community/marin-logbooks/blob/6d72a46475b2c9be503ea1d0be301d3a3ce2f714/logbooks/12757-swe-rebench-v2-prs/preflight/pack.py#L27-L48) held 530 source records over 2,000,000 bytes and flagged 2,645 others for content review based on the prompt or patches. None of these 3,175 PRs reached a control. Packaging measures whether we could construct a task. Execution, quality review and training admission are separate decisions.

Starting at 16:19 UTC, the [controller](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/queue_run.py) dispatched the reference fix first. It schedules an unchanged checkout in a fresh sandbox only when the reference passes the [first check](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/decision.py). Each control uses one vCPU and 4 GiB on Daytona Data, permits network access during setup, checks the base commit and ancestry after the cutoff, and grades offline. The limit is 900 seconds including setup. There are no model calls.

**Run order.** Both rebuilt specs at positions 1 and 2 matched the earlier ones. We kept their saved grades. Positions 3–159 finish the original draws, with 148 packaged and nine held. This block excludes previously selected tasks. For yield estimates within the 20 selected runtime combinations, use complete blocks from position 160 onward, include packaging holds in the denominator and account for the earlier coverage probes at their original ranks.

**Limits.** The total cap is 5,000 aggregate sandbox-hours through January 3, 2027 at 00:00 UTC. Staging had a separate allowance of 48 hours within the cap. All 15 staging sandboxes were deleted. Their ledger used 9,942.382 seconds (2.76 hours), including cleanup margins and two bootstrap failures. The control ledger has 4,952 hours, including retries and cleanup reservations. It cannot use the balance of the staging allowance. The runner starts each block at four concurrent controls and can rise to 8, 16 and 24 as receipts arrive. The supervisor can restart an interrupted controller on a surviving host up to six times per block. An isolation error, inability to confirm cleanup, insufficient disk space, or exhausted budget halts dispatch.

#### First checks

At 16:26:12 UTC the runner reached 24 concurrent controls. The first 28 completed controls all returned grades after the network cutoff and recorded sandbox closure. Of 22 references, ten passed the reference checks. Six of those had a completed unchanged control. None of the six pairs qualified. That left 18 completed PR decisions and four pending comparisons. The 28 controls debited 0.636 sandbox-hours including margins. These early completions favor short runs and come from the earlier draws.

[GitbookIO/markup-it #96](https://github.com/GitbookIO/markup-it/pull/96) illustrates a false negative in the named regression check. Mocha reported 313 passing and one failing on the unchanged checkout, then 314 passing with the fix. The raw output showed `1) not-list` and `✓ not-list`, respectively. Both runs passed all 187 required preservation tests. The [JavaScript parser](https://github.com/marin-community/marin/blob/5c189924504d39376e0618936885d49dcaf84bab/experiments/post_training/task_curation/datasets/swe_rebench_v2/upstream/log_parsers.py#L1102-L1172) recognizes the check mark but skips the numbered failure. Replaying `parse_log_js_4` on both saved logs reproduced the recorded sets of test IDs by status. The parser returned 187 and 188 distinct passes with no failed IDs. The unchanged checkout earned 0 and the reference earned 1. We kept the PR out of the qualifying set.

[oclif/core #664](https://github.com/oclif/core/pull/664) shows the same problem. Mocha reported 507 passes and three numbered failures on the unchanged checkout, then 510 passes on the reference. Two failures shared the same test name. The parser returned 412 passes and no failed IDs on the unchanged checkout. It recognized both required regression names as passes on the reference. The rewards were again 0 and 1. A repair would have to account for repeated names.

The queue contains 11,145 PRs with `parse_log_js_4` after the two recovery cases. Of these, **10,633 packaged (21.1% of packaged PRs)**. This counts parser use. The fraction affected by missed failures remains unknown. To reproduce the counts, filter `queue.csv` to positions 3 onward and this `log_parser`, then count entries with that `parser` in the `converted.json` member of each of the 106 archives. The runner retains the last 32 KiB of test output. Counting confirmed examples in those logs would give a lower bound.

#### Reproduction and evidence

Use the [pinned inputs and commands](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#december-18-queue) with Python 3.12.3 and Daytona SDK 0.200.2. Staging used [this source](https://github.com/marin-community/marin-logbooks/blob/6d72a46475b2c9be503ea1d0be301d3a3ce2f714/logbooks/12757-swe-rebench-v2-prs/preflight/queue_stage.py) after resolving a CLI dependency conflict and missing imports in the packaging guest. The [local checks](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/check_queue.py) validated all 148 initial packages, replayed the earlier three grades and unused reservation, compared the archived files byte for byte, and rejected a changed results file on resume.

```bash
export ROOT="$PWD/artifacts/issue-12757/queue-20261218"
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/queue_run.py" run
```

The launch uses the same queue and continuation hashes as the preceding entry. The local run directory holds the receipts and archives. The public code requires those inputs for an exact replay. For the package digest, hash one ASCII line per pending block in ascending position order, each containing the start position, a space, the ZIP SHA-256 and a newline. The four logs below are in `blocks/3/attempts/<key>/<control>-1/test_output.log`. The archive `blocks/3/evidence.zip` preserves the same relative paths under `attempts` when the block finishes.

| Local artifact | SHA-256 |
| --- | --- |
| `prep.tar.gz` | `ea7eace3bb007df73a18de884a1fa6eca2b1690ef68ac8eacf21fd42b06c1813` |
| `inventory.json` | `67abac4d377519eac23d8dd8f221f1818f178b6a2592e0000b3e90ce52640ea1` |
| 106 pending package digests | `711319e450725f7c76f5e0ed5283c49d321db1677f542ac32a324915cb24ce60` |
| `00096b4494e2e9e5` unchanged | `e78a71b28d6ccbece37439a1b17e0bd33f4eb00f3b87de139b1f7f9e6a391b1e` |
| `00096b4494e2e9e5` reference | `52bfaf721b78263390c69a268631f09acf8e701392ae4860d876b7381dd44560` |
| `0014fbccc7ae9a4a` unchanged | `29f7f0be00b6aebc84c5255f784b3d8bddccba8e6483af81af6216c54be39358` |
| `0014fbccc7ae9a4a` reference | `2945e8f7275ca1719fc51680546244475f2cfc3c57e96793c5df4f0aba3c03d4` |

### December 18, 2026 · First complete batch of fresh PRs

**169 of 512 fresh PRs qualified for offline execution (33.0%).** We drew the batch from 20 selected combinations of base image and log parser. The earlier [100-PR sample](preflight/results.md) drew from all 59 combinations and used a longer deadline. The new rate does not measure a change in grader quality or predict yield for the full supplement.

| Queue positions | Drawn | Held before execution | Failed checks | Unresolved | Qualified | Clean reference among qualifiers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3–159, earlier draws | 157 | 9 | 97 | 46 | 5 | 3 |
| 160–671, fresh PRs | 512 | 35 | 215 | 93 | 169 | 131 |

The first row excludes tasks selected for the frozen pilot. Keep it separate from estimates for new PRs. The second row covers 378 repositories. Packaging held 27 PRs for content review and eight for size. Of the 477 attempted PRs, 169 qualified (35.4%). Requiring a zero exit from the reference command would exclude 38 of these. Their remaining failures were present on the unchanged checkout and every previously passing test still passed.

Of 215 PRs that failed checks, 104 references missed required tests, 24 failed the command check and one introduced a new regression. On the other 86, the unchanged checkout earned credit once, earned zero without a named regression failure 77 times, and failed to preserve required tests in eight cases. The 93 unresolved cases include 68 with no usable test evidence, 19 timeouts, four incomplete commands and two patch failures. Preserve the original results when auditing parser errors.

The fresh batch ran 764 controls and returned 743 grades. It used 33.85 aggregate sandbox-hours across all attempts, or 12.0 sandbox-minutes per qualifying PR. The ledger counted 34.91 hours with the five-second margin per control. The [launch configuration and commands](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#december-18-queue) are unchanged. There were no solver attempts in these batches.

To verify the counts, use the completed `blocks/<position>/outcomes.csv` files under the run directory from the launch entry. Check one distinct case-insensitive PR ID per consecutive queue position, count `result` and `reason`, and sum `attempts`, `graded` and `seconds`. The [block audit](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/queue_controls.py#L137-L160) records the checksums in `sealed.json`. The row-level evidence remains in the run directory.

| Local artifact | SHA-256 |
| --- | --- |
| `blocks/3/outcomes.csv` | `50fb1227097d13358e1c9195bba3469cd7348757e4a117ff920b8bb1436a813c` |
| `blocks/160/outcomes.csv` | `fb5b77fc93107e58d619e1bbc22539022aeaab5f23020a5dd127109e475d20b1` |

In the next batch (position 672), one grader timeout left cleanup uncertain. Controller session `1797619281104861085` stopped dispatch and drained the running controls. At 19:22 UTC, session `1797621743607736910` confirmed the sandbox was absent by ID and the run inventory was empty. It recovered all 205 receipts and resumed with 24 controls. The timed-out control remains unresolved. This partial batch is outside the table.

### December 19, 2026 · A Daytona sandbox kept outbound access after setup

**1,750 of 5,632 fresh PRs (31.1%) qualified in the first 11 complete batches.** Positions 160–5791 include 315 packaging holds, 2,259 failed checks and 1,308 unresolved cases. Of the qualifiers, 1,420 had a clean reference command and 330 had only persistent failures. The batches ran 8,410 controls in 378.23 sandbox-hours including unsuccessful attempts, or 13.0 sandbox-minutes per qualifier. With the controller’s margins, they debited 394.87 hours. Reproduce by summing the corresponding `blocks/<position>/sealed.json` counts and `hours` fields. This estimate applies to the selected runtime combinations.

At 14:49:51 UTC, the reference sandbox for [nvim-lua/plenary.nvim#347](https://github.com/nvim-lua/plenary.nvim/pull/347) at position 6134 still allowed a public TCP connection after the 60-second [network cutoff check](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L946-L965). Shellbox raised `MachineOperationFailed: The Daytona sandbox has egress although its network is blocked: 'OPEN'`. The controller stopped new work before applying or grading this reference fix. No solver ran. The worker inventory was empty at 15:02:42 UTC. This is a failure to establish isolation. There is no evidence of a solver retrieving a fix here.

At the stop, 6,145 of 53,533 positions had a decision including holds and 1,846 PRs qualified, counting the earlier draws and the partial block. The ledger debited 431.60 hours before diagnostics. The active block at 5792 had 508 control receipts, 325 completed PR decisions and 91 qualifying tasks. The original receipt SHA-256 is `85896dd7cdca5e7a376a3d2b913489739c178ee159a946e19ee72fdd03bc0fd1`.

#### Independent cutoff check

At 16:57:59 UTC the [recovery script](https://github.com/marin-community/marin-logbooks/blob/494fd32f1a11838da026bac290e4ef732eceb74b/logbooks/12757-swe-rebench-v2-prs/preflight/check_cutoff.py#L69-L116) started a fresh one-vCPU, 4 GiB Daytona Data sandbox using the same TaskCompendium build context and pinned base image. It ran no checkout, package installation, solution or grader. The standard probe returned `OPEN` before the cutoff. [Shellbox’s own check](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L886-L896) still returned `OPEN` after the cutoff, reproducing the error on the first of three planned probes. The script stopped there. A direct check by sandbox ID and an empty run inventory confirmed cleanup. The full 2,105-second reservation remains on the separate probe ledger. The original failed receipt remains unresolved.

Use the December 18 environment, the saved queue and [revision 494fd32](https://github.com/marin-community/marin-logbooks/commit/494fd32f1a11838da026bac290e4ef732eceb74b). The first command replays the saved block and checks the original accounting. The second was a one-time paid diagnostic guarded by the queue lock and the original receipt checksum.

```bash
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/check_cutoff.py" inspect
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/check_cutoff.py" verify
```

Of 50,358 packaged PRs, 25 share base image digest `sha256:848569ed10df7a7e924bfb700cec2dfede6660adafb07cad60ad4be2283e27ab` (20 Lua, five R). Count the `image` and `recipe` fields in each `packages/<position>.zip` archive’s `converted.json` for positions 3 onward. None of those 25 had a result in a completed block. The failed probe narrows the problem beyond the repository setup. It does not establish the cause or prove all 25 fail. [#13595](https://github.com/marin-community/marin/issues/13595) reported a similar symptom at offline startup. [#13547](https://github.com/marin-community/marin/pull/13547) retries that startup case, while [post-setup cutoffs still fail closed](https://github.com/marin-community/marin/blob/71f8cf60b8ff82c76f44f220afc9af446ac6f5f8/lib/shellbox/src/shellbox/backends/daytona/machine.py#L977-L989).

### December 19, 2026 · Resumed after checking the other four images

We kept **25 PRs unresolved** because they share the base image that retained network access. The original failed reference for [plenary.nvim#347](https://github.com/nvim-lua/plenary.nvim/pull/347) keeps its receipt and cost. The [image filter](https://github.com/marin-community/marin-logbooks/blob/205d61b0e1c82c7789ecb25abd4cdbec646a879f/logbooks/12757-swe-rebench-v2-prs/preflight/queue_plan.py#L28-L57) skips the other 24 before dispatch. This accounts for 20 Lua and five R PRs across the 50,358 packaged rows. The 24 unstarted tasks have no grades. Their unresolved status is a precaution. They remain in the yield denominator as their blocks are processed.

We scanned the `converted.json` members of all 106 queued packages, then opened one fresh Daytona Data sandbox for each remaining digest. Each used its pinned TaskCompendium build context and ran only connectivity checks. The standard probe had to reach a public TCP endpoint before the cutoff. Shellbox then had to verify the cutoff, and a second probe had to report `CLOSED`. We checked deletion by ID and confirmed an empty run inventory before continuing.

| Runtime family | Base image SHA-256 prefix | Packaged PRs | Before cutoff | After cutoff | Deleted |
| --- | --- | ---: | --- | --- | --- |
| Python | `1f112d4b64` | 15,874 | OPEN | CLOSED | Yes |
| Java, Clojure, Kotlin | `85282cf21e` | 3,230 | OPEN | CLOSED | Yes |
| Node.js | `892470b7c8` | 11,219 | OPEN | CLOSED | Yes |
| Go | `8c9be5b316` | 20,010 | OPEN | CLOSED | Yes |

The [initial check](https://github.com/marin-community/marin-logbooks/blob/ae3fabd2fe6acaaea63becb7405658c32fd1becf/logbooks/12757-swe-rebench-v2-prs/preflight/check_cutoff.py#L108-L166) paused when deletion of the Python sandbox was not immediately verifiable. We confirmed its absence, [reused that observation and allowed time for deletion checks](https://github.com/marin-community/marin-logbooks/blob/205d61b0e1c82c7789ecb25abd4cdbec646a879f/logbooks/12757-swe-rebench-v2-prs/preflight/check_cutoff.py#L105-L178). The four checks debited 117.394 sandbox-seconds, including margins and the wait to confirm cleanup. Including the earlier failed probe’s full reservation brings the separate diagnostic ledger to 2,222.394 seconds within the 48-hour setup allowance. Each new task sandbox still has to pass its own cutoff. One successful probe per image cannot guarantee future isolation or identify the cause of the original failure.

Use the December 18 environment and queue, the [published controller](https://github.com/marin-community/marin-logbooks/tree/205d61b0e1c82c7789ecb25abd4cdbec646a879f/logbooks/12757-swe-rebench-v2-prs/preflight), and the original checkpoint at block 5792. The diagnostic is a one-time operation on a stopped queue. It writes the 25 keys to `cutoff-checks/holds.json` and records `recovery.json` only after [all four results validate](https://github.com/marin-community/marin-logbooks/blob/205d61b0e1c82c7789ecb25abd4cdbec646a879f/logbooks/12757-swe-rebench-v2-prs/preflight/queue_plan.py#L41-L46). The [dispatcher](https://github.com/marin-community/marin-logbooks/blob/205d61b0e1c82c7789ecb25abd4cdbec646a879f/logbooks/12757-swe-rebench-v2-prs/preflight/queue_controls.py#L103-L125) rechecks that evidence on each new block.

```bash
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/check_cutoff.py" verify
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/queue_run.py" run
```

At 22:16:46 UTC we restarted the same service. Controller session `1797718611569274911` recovered all 508 prior control receipts in the interrupted block, including 325 completed PR decisions and 91 qualifiers. By 22:17:49 UTC, 24 workers were active and four new controls had returned grades. The first was the unchanged checkout of [tornadoweb/tornado#1689](https://github.com/tornadoweb/tornado/pull/1689), which earned zero. One more PR had qualified. All 508 receipt checksums matched the saved checkpoint. No new attempt repeated an old PR and control pair or used a held image. The original deadline and budget are unchanged.

### December 19, 2026 · Git checkout verification stopped dispatch on a Python PR

At 22:18:08 UTC the reference control for [mila-udem/fuel#156](https://github.com/mila-udem/fuel/pull/156) at queue position 6155 passed the network cutoff but stopped at the [Git check](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L213-L225). The runner [uses `isolation_error` for both failures](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L156-L159). In this case the receipt records `cutoff=true`, `phase=checkout` and `exception=ValueError`. There is no verified commit ID, ancestry count or grade. The reference patch never ran. No further control started after that receipt. At 22:21 UTC a direct lookup confirmed the sandbox was gone.

The [probe](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L26-L38) checks that the working directory is writable, there are no Git remotes, all visible commits belong to the history of `HEAD`, and the checkout matches the requested commit. The interval from opening to the final receipt was 35.375 seconds including cleanup, close to the [35-second command limit](https://github.com/marin-community/marin-logbooks/blob/9c052b69d7a36e402646c4343e891a64033e9c7a/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L96-L97). A timeout is plausible. The receipt lacks the command exit reason and output, so we cannot distinguish a timeout from a failed checkout check. Neither a history leak nor a second network failure is established.

At the same `python_base_37` configuration, both controls on [fuel#315](https://github.com/mila-udem/fuel/pull/315) and [fuel#133](https://github.com/mila-udem/fuel/pull/133) previously passed checkout and returned grades. Compare the receipts in the evidence archives for blocks 672 and 4768. They record the expected commit IDs and 963 and 523 reachable commits, respectively. The unresolved receipt in block 5792 is `attempts/1e536cd055596f3c/reference-1/receipt.json` (SHA-256 `341e6416d9c318c01489c19fff9eb3cbedcdbeeedb75d5620c7239bb8d9fb222`).

All 34 controls that had started finished by 22:26:15 UTC. Of the 33 that returned grades, 11 ran on the same Python image. Five more PRs qualified. At this checkpoint the queue had processed 6,168 of 53,533 PRs including holds and qualified 1,851. The ledger counted 433.805 sandbox-hours with margins and no outstanding reservations. These totals include earlier draws and an incomplete batch.

The [checkout recovery](https://github.com/marin-community/marin-logbooks/blob/db77d9999efa2d1f51730f17f9c51cc0af1dc08d/logbooks/12757-swe-rebench-v2-prs/preflight/check_cutoff.py#L88-L108) confirmed the failed sandbox was absent by ID and the run inventory was empty. It saved the decision alongside the original receipt. [Replay](https://github.com/marin-community/marin-logbooks/blob/db77d9999efa2d1f51730f17f9c51cc0af1dc08d/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L36-L50) accepts the hold only for that exact ungraded receipt with cleanup evidence. Replaying all 542 receipts preserved the charges and all 96 qualifying decisions in the interrupted batch. The only change was to count fuel#156 as an unresolved checkout. [Future attempts record the Git exit code and reason](https://github.com/marin-community/marin-logbooks/blob/db77d9999efa2d1f51730f17f9c51cc0af1dc08d/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L214-L225). The Git and network checks and their stop conditions are unchanged.

Use the [pinned runner](https://github.com/marin-community/marin-logbooks/tree/db77d9999efa2d1f51730f17f9c51cc0af1dc08d/logbooks/12757-swe-rebench-v2-prs/preflight) with the stopped December 19 queue and its saved image checks. The first command acknowledges the single original receipt and requires an empty inventory. The second resumes paid controls from that checkpoint.

```bash
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/check_cutoff.py" hold-checkout
uv run --no-project --no-cache --offline --python "$VIRTUAL_ENV/bin/python" python -B "$LOG/queue_run.py" run
```

At 22:29:06 UTC we restarted the same service with 24 workers, session `1797719350757547550`. The first seven new controls returned grades and recorded closure. All 542 checkpoint receipts matched their saved checksums. No new attempt repeated an earlier control or used a held task. At 22:30:06 UTC the 24 live sandboxes for the run included none of the completed controls in the batch or the four successful image probes. Separate lookups confirmed the absence of the fuel#156 sandbox and the first newly graded sandbox ([streamlink#1595](https://github.com/streamlink/streamlink/pull/1595), unchanged, reward 0).

#### PRs to revisit after the two December 19 stops

The first four repositories share the affected base image. Restore and verify the network cutoff before reconsidering those 25 PRs. Only plenary.nvim#347 actually encountered the cutoff failure. The other 24 were held before execution. For fuel#156, check whether Git can verify the pinned checkout and capture the command result before considering a new control. These 26 are the holds from these two stops. Other unresolved tasks have separate reasons in each batch’s outcomes.

| Repository | Held | PR numbers |
| --- | ---: | --- |
| [nvim-lua/plenary.nvim](https://github.com/nvim-lua/plenary.nvim) | 18 | 110, 123, 126, 128, 133, 170, 236, 288, 290, 347, 348, 355, 442, 501, 505, 515, 538, 635 |
| [nvim-lualine/lualine.nvim](https://github.com/nvim-lualine/lualine.nvim) | 2 | 833, 835 |
| [paleolimbot/rbbt](https://github.com/paleolimbot/rbbt) | 3 | 7, 17, 37 |
| [r-lib/debugme](https://github.com/r-lib/debugme) | 2 | 21, 44 |
| [mila-udem/fuel](https://github.com/mila-udem/fuel) | 1 | 156 |

### December 20, 2026 · Recovered the verification queue after a rounding error

**2,045 of 6,656 fresh PRs (30.7%) qualified in the first 13 complete batches.** Of those, 1,664 had a clean reference command and 381 had only persistent failures. We held 383 PRs at packaging, 2,676 failed the checks, and 1,552 remain unresolved. These batches covered 19 of the 20 selected base image and parser combinations. The 9,893 controls used 445.29 sandbox-hours, or 13.1 sandbox-minutes per qualifier including unsuccessful attempts. The ledger counted 464.65 hours with margins. Reproduce from the sealed batches starting at 160 through 6304 in steps of 512, covering positions 160–6815. Sum the counts and debits in `sealed.json`, the seconds in `outcomes.csv` and count distinct pairs of `base_image_name` and `log_parser` in the corresponding plans.

At 01:38 UTC, block 6816 stopped after the [elm-language-server#298](https://github.com/elm-tooling/elm-language-server/pull/298) reference grader timed out. The sandbox passed checkout and the network cutoff. It produced no grade and remains unresolved. The provider confirmed deletion on automatic recovery. The subsequent accounting check stopped dispatch before any new task started. At 12:46 UTC a second lookup confirmed deletion and an empty run inventory. At the stop, 2,142 of 7,085 processed PRs had qualified, including earlier draws and the partial batch.

The 385 receipts in that block total exactly 58,990.158 seconds including five seconds per attempt. That is 16.386155 hours. Floating-point addition in completion order and replay order produced different five-decimal displays, 16.38615 and 16.38616. We [sum integer milliseconds](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L138-L149) for [reservations](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L220-L230) and [the final audit](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/queue_controls.py#L154-L165). This preserved the original equality check. The timed-out attempt retains an additional 1,189.880 seconds to cover its full reservation. The [regression test](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/check_schedule.py#L38-L48) reproduced the earlier failure and checks the budget down to one millisecond. A separate test exposed tied file timestamps during replay. [Recovery now uses the recorded start time and attempt path](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L89-L96).

The [published runner](https://github.com/marin-community/marin-logbooks/tree/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight) passed `check_schedule.py`, `check_queue.py` and `check_recovery.py` locally. We replayed block 6816 with all 385 receipt checksums intact, 371 grades, 235 PR decisions and 92 qualifiers. The checksum manifest `blocks/6816/before-accounting-recovery.json` has SHA-256 `74448aedbac31b75266a5937d34bbfe9da01f964e5a116d8501e5976562c4ce3`. We used the [December 18 resume command](https://github.com/marin-community/marin-logbooks/blob/ab8193955e93fe907de5d9dc9082c2d71a54fcc8/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume) with the same queue, budget and deadline. Session `1797771109399803125` started at 12:51:44 UTC. By 12:53:10 UTC, 24 workers had started 33 new controls without repeating any saved control. Nine returned grades, two more PRs qualified, and the first six completed sandboxes were confirmed absent by ID. The provider can still show a sandbox as deleting for several seconds after a successful close.

### December 20, 2026 · Resumed after a sandbox connection failure during setup

**2,683 of 8,704 fresh PRs (30.8%) qualified in the first 17 complete batches.** The 12,916 controls used 571.57 sandbox-hours including unsuccessful attempts, averaging 12.8 sandbox-minutes per qualifier. Of the qualifiers, 2,182 had a clean reference command and 501 had only persistent failures. We held 522 PRs at packaging, 3,486 failed checks and 2,013 remain unresolved. Use the same calculation as the preceding entry through block 8352 (positions 160–8863). These batches covered 19 of the 20 selected image and parser combinations.

In block 8864 the supervisor recovered from a timeout grading [parcel#5107](https://github.com/parcel-bundler/parcel/pull/5107) after confirming deletion. At 19:23 UTC Daytona could not resolve the sandbox IP while opening the reference environment for [celery#9432](https://github.com/celery/celery/pull/9432). Dispatch paused and outstanding work finished by 19:34 UTC. Neither affected attempt had a grade. At the checkpoint, 2,725 of 9,020 processed PRs qualified, including earlier draws and the partial batch.

The [runner](https://github.com/marin-community/marin-logbooks/blob/ef4cf7f1459c1506fc43b992199a6f20174d1fed/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L39-L76) can now read the sandbox ID from that specific provider message when the failure occurs before the usual ID record. [Recovery](https://github.com/marin-community/marin-logbooks/blob/ef4cf7f1459c1506fc43b992199a6f20174d1fed/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L29-L51) requires an empty inventory and direct confirmation that the ID is gone. A visible sandbox or an unrecognized error still stops dispatch. The controller retains the original receipt and full reservation. The task remains unresolved as `setup_interrupted`. Local tests in `check_recovery.py`, `check_schedule.py` and `check_queue.py` verified recovery, stop conditions and accounting.

Before restarting, we verified both sandbox deletions and an empty run inventory. Replay preserved all 204 original control receipts including 195 grades, 127 completed PR decisions and 37 qualifiers. The checksum manifest `blocks/8864/before-setup-recovery.json` has SHA-256 `e53e79266f41ccaee2e84c7d7acd1e87dbaadb8da38cf84773a5e4d19579993e`. We [resumed the same queue](https://github.com/marin-community/marin-logbooks/blob/ef4cf7f1459c1506fc43b992199a6f20174d1fed/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume) at 21:01:32 UTC, session `1797800497740961969`. By 21:02:28 UTC, 24 workers had started 27 new controls without repeating a saved one. The first three returned grades and the provider confirmed deletion of all three by ID.

### December 21, 2026 · Resumed after a Git check timed out

**4,090 of 13,312 fresh PRs (30.7%) qualified in the first 26 complete batches.** The reference command exited cleanly for 3,327 qualifiers. The other 763 had only failures that already occurred on unchanged code. Packaging held 794 PRs, 5,308 failed the checks and 3,120 remain unresolved. The 19,741 controls used 868.98 sandbox-hours including unsuccessful attempts, or 12.75 sandbox-minutes per qualifier. The ledger counted 909.18 hours with margins. These batches cover 19 of the 20 selected image and parser combinations. Use the December 20 calculation for positions 160–13471, through block 12960.

At 14:18 UTC in block 13472, [scionproto/scion#3629](https://github.com/scionproto/scion/pull/3629) passed network cutoff but the [Git check](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L214-L225) reached its [35-second limit](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L96-L97) without an exit code. It received no grade. Other work finished by 14:32 UTC. All 24 PRs from this repository in the first 26 batches had at least one grade, so we held only #3629 for follow-up. Check its pinned checkout before reconsidering it.

The [runner](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L39-L89) can now leave a timed-out checkout unresolved after [confirming deletion](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47) and an empty inventory. It retains the original receipt and the full reservation. A failed cutoff or completed Git check that reports a mismatch still stops dispatch. The [offline recovery tests](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L153-L161) covered the timeout, a sandbox that remains visible and a checkout mismatch. The queue and scheduling checks also passed.

We verified deletion by ID and an empty inventory before resuming. Replay preserved all 753 receipts, 726 grades, 477 PR decisions and 162 qualifiers in this batch. The checksum manifest `blocks/13472/before-checkout-timeout-recovery.json` has SHA-256 `b4feb38399bdff7aaf511e19a100b8255bdbab904ea5f1fecde91dae3656d38b`. At 14:59:36 UTC [the same queue](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume) resumed with session `1797865176460868390`. The first seven controls checked unchanged code for the remaining seven PRs. None repeated a completed control. By 15:00:56 UTC the first two had grades and Daytona confirmed deletion of both sandboxes by ID.

### December 21, 2026 · Grading connections failed across five PRs

**4,424 of 14,336 fresh PRs (30.9%) qualified across 28 complete batches.** Of those, 3,584 had a clean reference command and 840 had only persistent failures. Packaging held 846 PRs, 5,697 failed checks and 3,369 remain unresolved. The 21,269 controls used 935.87 sandbox-hours, or 12.69 sandbox-minutes per qualifier. The ledger counted 978.99 hours with margins. The batches covered 19 of the 20 selected runtime configurations. Use the December 20 calculation for positions 160–14495, through block 13984.

At 18:01 UTC, five Daytona connections failed during offline grading in block 14496. None of the five controls had a grade. They were the unchanged checkouts for [go-github#1163](https://github.com/google/go-github/pull/1163) and [ts-proto#357](https://github.com/stephenh/ts-proto/pull/357), and reference fixes for [pgmpy#892](https://github.com/pgmpy/pgmpy/pull/892), [atlas#2323](https://github.com/ariga/atlas/pull/2323) and [go-libp2p#1266](https://github.com/libp2p/go-libp2p/pull/1266). The controller stopped taking new work. Thirteen more controls returned grades and closed before it exited at 18:14 UTC. A scheduled health check logged the stop at 21:05 UTC. This stop required manual recovery.

We confirmed an empty run inventory and all five deletions by ID. At 23:20:55 UTC we [resumed the same queue](https://github.com/marin-community/marin-logbooks/blob/7c1ea15861d965536c718b0a621831a93240d5e9/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume), session `1797895255349682280`. The 562 original receipts included 537 grades. The checksum manifest `blocks/14496/before-provider-recovery.json` has SHA-256 `d1cae7eb29fe198e9f5c590e0e006cbfb1b848a0b7c74e8312f000ecebb8d779`. By 23:30 UTC all 562 checksums matched and 89 more controls had returned grades, including the five retries. No completed grade was repeated. Daytona confirmed deletion of the five retry sandboxes.

Starting with the next controller, [automatic recovery](https://github.com/marin-community/marin-logbooks/blob/fd0123f22dd725d39afc2ae3a275738ccd13ec2f/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L212-L222) can use the existing restart allowance after a burst of grading connection errors. It requires an empty inventory, no fatal error, [a later offline grade with successful closure and confirmation of each affected deletion](https://github.com/marin-community/marin-logbooks/blob/fd0123f22dd725d39afc2ae3a275738ccd13ec2f/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L50-L71). Replay of the original checkpoint rejected recovery without the later grades and allowed it with all the evidence. [Local checks](https://github.com/marin-community/marin-logbooks/blob/fd0123f22dd725d39afc2ae3a275738ccd13ec2f/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L171-L199) also cover a visible sandbox and missing or conflicting evidence. The new rule has yet to run on a live outage.

### December 22, 2026 · Resumed after six provider operations failed across three runtimes

**5,962 of 19,456 fresh PRs (30.6%) qualified in the first 38 complete batches.** The reference command exited cleanly for 4,834 qualifiers. The other 1,128 had only failures also seen on unchanged code. Packaging held 1,165 PRs, 7,681 failed checks and 4,648 remain unresolved. The 28,842 controls used 1,278.26 sandbox-hours, or 12.86 sandbox-minutes per qualifier. The ledger counted 1,336.01 hours with margins. All 20 selected image and parser combinations now appear in the sample. Only [config4k#306](https://github.com/config4k/config4k/pull/306) used Kotlin with JDK 21 and the custom Gradle parser. Use the December 20 calculation for positions 160–19615, through block 19104.

In block 19616, six attempts ended without grades between 17:54:48 and 17:54:57 UTC. The unchanged control for [stellar/go#5113](https://github.com/stellar/go/pull/5113) lost its connection during grading. [uber/makisu#258](https://github.com/uber/makisu/pull/258) and [line/line-bot-sdk-python#229](https://github.com/line/line-bot-sdk-python/pull/229) passed network cutoff but lost their connections before the Git check returned a result. [Redocly/redocly-cli#1834](https://github.com/Redocly/redocly-cli/pull/1834), [pymc-devs/pymc#5808](https://github.com/pymc-devs/pymc/pull/5808) and [apache/camel-k#2635](https://github.com/apache/camel-k/pull/2635) reported `MachineOperationFailed` while opening their environments. Revisit these five setup and checkout cases along with the earlier timeout on [kubernetes/kompose#1452](https://github.com/kubernetes/kompose/pull/1452).

The checkout errors halted dispatch. The three setup errors also triggered the [cross-runtime stop](https://github.com/marin-community/marin-logbooks/blob/92bf3ff5cfd58436452aaf2e9bfb178ec91e6e2b/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L191-L207). While the queue drained, 14 other controls returned grades and closed successfully across Go, Python and Node. The timing suggests a transient connection problem. The logs do not establish the underlying cause or show a checkout mismatch. The service exited at 18:07:23 UTC and the failure watcher queued an alert one second later.

We confirmed an empty run inventory and deletion by ID for the three interrupted attempts with recorded sandbox IDs. The other three failed before the runner recorded an ID. [Recovery](https://github.com/marin-community/marin-logbooks/blob/92bf3ff5cfd58436452aaf2e9bfb178ec91e6e2b/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L39-L96) now allows an ungraded checkout to stay unresolved when the Git check loses its connection after network cutoff, with no result and no diagnostic markers. The runner requires an empty inventory and confirmation of deletion by ID, then reserves the full cleanup allowance. [Local recovery tests](https://github.com/marin-community/marin-logbooks/blob/92bf3ff5cfd58436452aaf2e9bfb178ec91e6e2b/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L154-L170) verified that a checkout mismatch, a network warning or a sandbox still visible to the provider stops dispatch. The scheduling and queue checks also passed.

At the checkpoint, 6,086 of 20,016 processed PRs qualified across the queue. The checksum manifest `blocks/19616/before-connection-recovery.json` has SHA-256 `1557fe5e2a876a2e908e58ae5202157fe37cece2c1a00c4195359431ee0ebaca`. Replay preserved 574 control receipts, 553 grades, 368 PR decisions and 119 qualifiers in this batch. The [same queue](https://github.com/marin-community/marin-logbooks/blob/92bf3ff5cfd58436452aaf2e9bfb178ec91e6e2b/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#december-18-queue) resumed at 18:14:02 UTC, session `1797963242517013661`, with 24 workers under the original limits.

By 18:16:28 UTC, 17 new controls had returned grades. All 574 checksums matched. Among 41 new starts, only the ungraded unchanged control for stellar/go#5113 repeated an earlier attempt. It returned reward 0 but the parser reported zero tests, so the PR remains unresolved along with the five setup and checkout cases. Daytona confirmed deletion of the retry sandbox and the first four newly graded sandboxes by ID.

### December 23, 2026 · Recovered from a lost grading connection and a cleanup warning

**8,095 of 26,624 fresh PRs (30.4%) qualified in the first 52 complete batches.** The reference command exited cleanly for 6,565 qualifiers. The other 1,530 had only failures also seen on unchanged code. Packaging held 1,606 PRs, 10,474 failed the checks and 6,449 remain unresolved. Of the unresolved PRs, 4,853 had no usable test evidence and 1,238 timed out. The 39,358 controls used 1,763.64 sandbox-hours, or 13.07 sandbox-minutes per qualifier including unsuccessful attempts. The ledger counted 1,841.89 hours with margins. Use the December 20 calculation for positions 160–26783, through block 26272.

In block 26784, the supervisor recovered from a grading timeout for [stoplightio/spectral#2625](https://github.com/stoplightio/spectral/pull/2625). At 20:50:04 UTC the reference control for [celery/celery#9055](https://github.com/celery/celery/pull/9055) lost its connection during grading. It had passed network cutoff and checkout. Its only diagnostic marker was 502 and cleanup was uncertain. The runner stopped dispatch and 21 other controls returned grades and closed before the service exited at 21:01:41 UTC. The failure watcher detected the exit one second later. Both interrupted PRs remain unresolved.

We confirmed an empty inventory and checked both sandbox IDs directly. [Recovery](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L61-L76) now recognizes an ungraded connection loss during offline grading when checkout succeeded, cleanup raised a warning and the only marker is 502, 503 or 504. After [confirming deletion by ID](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47), [replay](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L101-L110) records `no_grade` and retains the full reservation. The original receipt remains unchanged. [Local tests](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L167-L187) exercised the 502 case and confirmed that a sandbox still visible by ID or a network warning stops dispatch. The scheduling and queue checks also passed.

At the checkpoint, 8,183 of 27,104 processed PRs qualified across all batches. The checksum manifest `blocks/26784/before-proxy-recovery.json` has SHA-256 `c4b57bdd16938e761d0763ec917dcad0cbf6f4cbaa7a0da37a50ba55c35adfe3`. Replay preserved 461 control receipts, 445 grades, 292 PR decisions and 83 qualifiers in this batch. We [resumed the same queue](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#december-18-queue) at 21:08:02 UTC with session `1798060082766460885` and the original limits.

By 21:09:18 UTC, 24 workers had started 32 new controls and returned eight grades. The interval between the last completed attempt and the first new start was 6 minutes 48 seconds. All 461 checksums matched. No new start repeated a previous control. Daytona confirmed deletion of the first four newly graded sandboxes by ID.

### December 23, 2026 · Restored the controller after a grading timeout

**8,247 of 27,136 fresh PRs (30.4%) qualified across 53 complete batches.** Of those, 6,690 had a clean reference command and 1,557 had only failures also observed on unchanged code. Packaging held 1,637 PRs, 10,683 failed the checks and 6,569 remain unresolved. Of the unresolved PRs, 4,946 lacked usable test evidence and 1,262 timed out. The 40,116 controls used 1,796.22 sandbox-hours, or 13.07 sandbox-minutes per qualifier including unsuccessful attempts. The ledger counted 1,876.42 hours with margins. The December 20 calculation covers all 20 runtime configurations for positions 160–27295, through block 26784.

The reference check for [stoplightio/spectral#917](https://github.com/stoplightio/spectral/pull/917) timed out during offline grading in block 27296. Cleanup could not immediately confirm deletion. As the queue drained, 19 other controls returned grades. The automatic restart failed at 22:26:02 UTC because Python could no longer import `OTLPSpanExporter` from temporary storage. The controller now uses a run-specific copy of the same package versions, checked against the cached wheels. The missing files affected the host. We kept the same [runner](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#december-18-queue), task images, grading rules and limits.

Daytona showed an empty run inventory before dispatch. The [deletion check](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47) confirmed the sandbox was gone. The PR remains unresolved as a timeout. Replay preserved all 179 control receipts, including 173 grades, 110 PR decisions and 39 qualifiers in the partial batch. The checksum manifest `blocks/27296/before-recovery-f11a961c7a.json` has SHA-256 `2447d446d483b87b9a836d39dc77157dbf4b47dbe2afac586ae22a785231c3c2`.

At the checkpoint, 8,291 of 27,431 processed PRs qualified across all draws. Session `1798065228156897738` started its first new control at 22:33:48 UTC, 8 minutes 44 seconds after the last receipt. By 22:35 UTC, 24 workers had started 33 controls and returned nine grades. All 179 original checksums matched and none of the 33 starts repeated a prior control. Direct lookups confirmed deletion of the six timed-out sandboxes and the first four newly graded sandboxes.

### December 24, 2026 · Held one Go PR after a network cutoff failure

**8,872 of 29,184 fresh PRs (30.4%) qualified in 57 complete batches.** Of those, 7,189 had a clean reference command and 1,683 had only failures also seen on unchanged code. Packaging held 1,759 PRs, 11,481 failed the checks and 7,072 remain unresolved. Of the unresolved PRs, 5,333 lacked usable test evidence and 1,366 timed out. The 43,144 controls used 1,932.89 sandbox-hours, or 13.07 sandbox-minutes per qualifier including unsuccessful attempts. The ledger counted 2,017.96 hours with margins. Use the December 20 calculation for positions 160–29343 across all 20 runtime configurations.

At 05:16:17 UTC the [network check](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L946-L965) for [goadesign/goa#3119](https://github.com/goadesign/goa/pull/3119) still returned `OPEN` after the cutoff. The runner stopped dispatch before applying or grading this reference fix. Fifteen other controls returned grades as the queue drained. Nine on the same Go image finished setup with a verified cutoff after the failure, including two using Go 1.23.8. The service exited at 05:27:40 UTC.

The [runner records the sandbox ID after cutoff](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L213-L219), so the failed setup left no ID for a direct lookup. Both the run inventory and a separate query for this attempt’s labels were empty before resuming. We verified deletion by ID for all eight timed-out controls that had recorded one.

Under the queue lock, we used [the same connectivity check](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/check_cutoff.py#L135-L190) on four fresh Data sandboxes, one at a time. We built the first machine specification from the pinned task for goa#3119 in package 29344. For each other image, we used its first task in the same package. Calls to `await probe(spec, image, number)` used numbers 6–9 in Go, Python, JVM and Node.js order. Each probe returned `OPEN` before cutoff and `CLOSED` after it. We checked deletion by ID and confirmed an empty inventory between probes. These checks used 54.095 sandbox-seconds including margins. They did not execute repository code.

The fresh check did not reproduce the failure. Its cause remains unknown. We [held only the failed PR](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L85-L100) after [checking the four new results](https://github.com/marin-community/marin-logbooks/blob/69230ffb1f0832f44ffc39b172a4ae3919b532ea/logbooks/12757-swe-rebench-v2-prs/preflight/queue_plan.py#L42-L47). The previous 25 image holds and all per-task cutoff checks remain in force. At the checkpoint, 8,894 of 29,447 processed PRs qualified including earlier draws and the partial batch. The local checksum manifest `blocks/29344/before-recovery-7f5b8c7002.json` has SHA-256 `0261bc38e8ec0b81f605bd6f0e03ab3e0cf2c595be524129e23076af648660d5`. The original failed receipt at position 29407 has SHA-256 `9e84ef22a64ffcd550ebb560c33fa3286032c52091b67699ee8362a91c5daf66`.

Session `1798090372632753168` resumed at 05:32:52 UTC, 5 minutes 39 seconds after the last completed attempt. Replay preserved all 113 receipts, 103 grades and 76 PR decisions in the partial batch. By 05:34:35 UTC, 24 workers had started 41 new controls and returned 17 grades across all four images. None repeated a previous control. Direct lookups confirmed that the first six newly graded sandboxes were gone.

### December 24, 2026 · Verified cleanup after interrupted setup and grading

At 06:21:06 UTC the runner lost its connection while grading [box/box-python-sdk#246](https://github.com/box/box-python-sdk/pull/246). Six seconds later it lost contact during setup for [HypothesisWorks/hypothesis#4383](https://github.com/HypothesisWorks/hypothesis/pull/4383). Both errors carried a `502` marker. The setup error identified the sandbox but had no detail after the command failure. The runner could not recognize this case for automatic cleanup verification. The underlying cause of the connection losses remains unknown.

While the queue drained, 21 other controls returned offline grades and [sourcecred/sourcecred#1534](https://github.com/sourcecred/sourcecred/pull/1534) timed out during grading. The service stopped at 06:32:28 UTC. All three interrupted PRs remain unresolved. We confirmed an empty run inventory and checked that each sandbox was gone by ID. The ledger retained the full reservation for each interruption.

The [setup check](https://github.com/marin-community/marin-logbooks/blob/8a8488ac2cef651a0191c77737eac605128beb70/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L79-L98) now recognizes this exact error format with one 502, 503 or 504 marker. It rejects a marker that could have come from the sandbox ID itself. The runner still [checks deletion by ID](https://github.com/marin-community/marin-logbooks/blob/8a8488ac2cef651a0191c77737eac605128beb70/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47) before it can [record an interrupted setup](https://github.com/marin-community/marin-logbooks/blob/8a8488ac2cef651a0191c77737eac605128beb70/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L117-L127). The [recovery tests](https://github.com/marin-community/marin-logbooks/blob/8a8488ac2cef651a0191c77737eac605128beb70/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L256-L268) covered an ambiguous ID, an egress warning and a sandbox still visible to the provider. The scheduler and queue tests also passed.

At the checkpoint, 8,982 of 29,704 processed PRs qualified, including earlier draws and the partial batch. We checked all 524 saved receipts in batch 29344 against the local manifest `blocks/29344/before-recovery-4f837a3c25.json` (SHA-256 `ae14b5bcfc37770a2f7ade859d9486ded9eba6aa4992029cc383956e480cf4ba`). Replay preserved all 499 grades and 333 PR decisions, including the earlier hold on goa#3119.

Session `1798094461184540205` started its first new control at 06:41:01 UTC, nine minutes after the last receipt. By 06:43:24 UTC it had started 41 new controls and returned 17 offline grades. None repeated a previous control. All 24 live sandboxes matched work in progress. Direct lookups confirmed that the three interrupted sandboxes and the first four newly graded sandboxes were gone.

### December 24, 2026 · Held one interrupted Git check after network cutoff

At 06:46:59 UTC the sandbox for [google/go-flow-levee#63](https://github.com/google/go-flow-levee/pull/63) terminated during the [Git check](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L214-L225) at queue position 29742. Network cutoff had passed. The receipt recorded `MachineTerminated` with only a `timeout` marker and no checkout result. The runner never applied the reference fix or graded the task. Twenty other controls returned offline grades while the queue drained, including 17 on the same image. The service stopped at 07:00:29 UTC.

The 45.1 seconds between setup and termination are consistent with the [35-second command timeout](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L96-L97) and [10 seconds](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/docker/machine.py#L48) to [stop the command](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L592-L599). Shellbox can also [report termination during cleanup](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L763-L807). The receipt cannot distinguish these paths. We left this checkout unverified.

We found no live sandboxes for the run and confirmed deletion of the affected sandbox by ID. The [recovery rule](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L41-L61) now recognizes this termination only after cutoff, with no Git result or grade and no other marker. It still requires [proof of deletion](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47) and [retains the full reservation](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L116-L125). The [local recovery tests](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L187-L206) confirmed that a returned result, an egress warning or a still-visible sandbox prevents dispatch. The scheduler and queue checks passed.

At the checkpoint, 8,991 of 29,744 processed PRs qualified, including earlier draws and the partial batch. Replay changed only this checkout in batch 29344. It preserved all 588 receipts, 559 grades and 114 qualifiers. The local manifest `blocks/29344/before-recovery-6a8836d384.json` has SHA-256 `b6cfb48e500fc21d5914f697d112f55c58bf981e798d60e7e6058538e8965f73`. The interrupted receipt has SHA-256 `6cc0657d2432fbc5c1c1fec0527a7a53dfbd858f2d5def2d0a83a0da572e614a`.

The [same queue](https://github.com/marin-community/marin-logbooks/blob/909948fb2247a221645d7aeaeb8115c98417b808/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume) resumed in session `1798096088688753307` at 07:08:08 UTC, 8 minutes 6 seconds after the last receipt. By 07:08:56 UTC the first 27 controls had returned three new offline grades with no repeated attempts. All 24 live sandboxes matched pending controls. Direct checks confirmed the interrupted sandbox and all three newly graded sandboxes were gone.

### December 24, 2026 · Held an unchanged checkout with missing grader output

**10,239 of 33,792 fresh PRs (30.3%) qualified in 66 complete batches.** Of those, 8,304 had a clean reference command and 1,935 had only failures also seen on unchanged code. Packaging held 2,014 PRs, 13,341 failed the checks and 8,198 remain unresolved. Of the unresolved PRs, 6,183 lacked usable test evidence and 1,576 timed out. All 20 selected runtime configurations were represented. The 49,978 controls used 2,238.73 sandbox-hours, or 13.12 sandbox-minutes per qualifier including unsuccessful attempts. The ledger counted 2,338.17 hours with margins. We used the December 20 calculation for positions 160–33951 and verified each results file against its recorded checksum.

At 22:32:32 UTC the [unchanged control](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/native.py#L214-L245) for [canonical/operator#505](https://github.com/canonical/operator/pull/505) lost grading output at queue position 34067. Both checkouts passed the network and Git checks. The reference fix earned 1 with all 179 tests passing. The other sandbox returned `DaytonaOutputUnavailable` with a timeout marker and a cleanup warning. [Shellbox can raise this error while collecting command output](https://github.com/marin-community/marin/blob/878a4a27f355cba3e053e670bad31f947a99001a/lib/shellbox/src/shellbox/backends/daytona/machine.py#L742-L762). We have no grade for the unchanged code, so we cannot establish that the tests detect the bug. Twenty other controls returned grades as the queue drained. The service stopped at 22:47:22 UTC.

We confirmed an empty run inventory and checked both sandboxes were gone by ID. The [recovery rule](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L62-L82) now recognizes this error only after network cutoff and successful checkout, with no recorded reward and only a timeout marker. It still requires [proof of deletion](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/batch.py#L30-L47), [retains the full reservation and records the missing grade](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/schedule.py#L121-L131). The [local recovery tests](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/check_recovery.py#L195-L205) preserved the reference result, left the PR unresolved and blocked dispatch for an egress warning or a still-visible sandbox. The scheduler and queue tests passed.

At the checkpoint, 10,277 of 34,102 processed PRs qualified including earlier draws, holds and the partial batch. Replay preserved all 183 receipts, 176 grades and 33 qualifiers in batch 33952. The local manifest `blocks/33952/before-recovery-58ef675895.json` has SHA-256 `93cdf7293400933df5148acfda7fbf294bf9612c9cbb80c5d8e32b6f6b9ee311`. The interrupted receipt has SHA-256 `c3626f87baa70eca868ff2c2c37fceac37e26e4d672120e34db78a37ed1886ab`.

The [same queue](https://github.com/marin-community/marin-logbooks/blob/ff575e7e570207403ddaf5cf0cc407edcd1398c9/logbooks/12757-swe-rebench-v2-prs/preflight/README.md#run-and-resume) resumed in session `1798152925177330281` at 22:55:25 UTC, 8 minutes 30 seconds after the last receipt. By 22:56:07 UTC, 24 workers had started 26 new controls with no repeats. Two had returned offline grades. Both newly graded sandboxes were gone and all 24 live sandboxes matched pending work.
