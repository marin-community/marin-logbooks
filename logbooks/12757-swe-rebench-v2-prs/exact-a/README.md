# Exact-A cross-repository pilot

The frozen manifest supplies 100 distinct PRs and the 10 IDs used for the repeat and worker-size comparison. Each trial uses a fresh Daytona DATA sandbox. The first pass applies the supplement’s original dependency instructions. Source failures remain in the denominator.

## Reproducing the run

From the experimental checkout, copy `exact-a/manifest.json` to `artifacts/issue-12757/exact-a-pilot/manifest.json`. The following Python entry points live in the parent logbook directory.

1. Run `fetch_exact_a.py` with PyArrow and Hugging Face Hub. The reader selects conversion fields at pinned Parquet coordinates and checks each PR against the manifest. The original fetch peaked at 752 MiB RSS. Run this step on a host that permits that working set.
2. Stage the pinned Marin adapter with `prepare_adapter.sh`. Put its tree and its taskcompendium, rigging, verifyit, shellbox and finestore source directories on the Python path, as in `run_package.sh`. Run `package_exact_a.py` with these dependencies and tomlkit. It writes native TaskSpecs and per-profile package dispositions. Keep the emitted specimens with the run because their IDs cover the packaging code.
3. Use the pinned native Harbor, taskcompendium, rigging, verifyit and shellbox runtime, resolve the DATA credential through the approved provider, then run `replay_exact_a.py --concurrency 4`. The dispatcher reserves 23 minutes per outstanding trial against a shared 24-hour cumulative ceiling, charges elapsed time through cleanup and requires a provider deletion or absence event before recording completion. An interrupted trial requires reconciliation before restart.
4. Each local trial directory contains the Harbor result, structured source grader report, test output, sandbox lifecycle log and compact `record.json`. The control rule requires an observed named failure on the unmodified checkout, the preservation checks to pass, and a clean full supplied command on the reference fix. The failure-name comparison is exact. Alternate spellings can leave a real failure unconfirmed.

## Initial dispositions

The converter round-tripped 97 standard packages and all 10 smaller equivalents. One unsupported parser, one oversized grading configuration (245,821 preservation tests), and one explicit vulnerability reproduction are held. The oversized configuration is a host capacity limitation. Execution establishes the reward and usable yield separately.
