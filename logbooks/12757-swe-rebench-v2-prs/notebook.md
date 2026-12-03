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
