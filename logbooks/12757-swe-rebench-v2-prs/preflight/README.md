# Fresh PRs on the shared SWE-rebench runner

The original 100 tasks had passed earlier controls. To estimate yield on fresh data, use the next 100 distinct PRs in seeded order. A second group of 113 PRs exercises less common combinations of base image and test parser. Keep that group out of the population estimate. [Marin #12757](https://github.com/marin-community/marin/issues/12757)

## Inputs

| Item | Pin |
| --- | --- |
| [SWE-rebench V2-PRs](https://huggingface.co/datasets/nebius/SWE-rebench-V2-PRs/tree/fbf0ecf50f268d5344149e2f0097db6bede83737) | `fbf0ecf50f268d5344149e2f0097db6bede83737` |
| [Base converter](https://github.com/marin-community/marin/tree/5c189924504d39376e0618936885d49dcaf84bab/experiments/post_training/task_curation/datasets/swe_rebench_v2) | `5c189924504d39376e0618936885d49dcaf84bab` |
| [Supplement importer and shared runner](https://github.com/marin-community/marin/tree/c983cc2e029c1c5f0a681345492653ae70f5c00c/experiments/post_training/task_curation/datasets/swe_rebench_v2) | `c983cc2e029c1c5f0a681345492653ae70f5c00c` |
| [Manifest](draw.py) SHA-256 | `6f63a9e0b42f2a025c1fac182bf2e845e4e87f30776ad3d26a8ceecbd551cd47` |
| [Converted catalog](convert_fresh.py) SHA-256 | `19c0cc424e0e39aebbf97686f50a857e776b9a1b808a0089797cb5e306f3e97d` |

The draw keeps the first row for each case-insensitive PR ID in shard order, then requires upstream code A. It sorts by the SHA-256 of the original seed, a slash and the lowercased ID. Ranks 351–450 form the estimate. For each of 59 base and parser combinations, take the next unseen repositories until three are represented or the pool runs out. This covers 199 repositories in total. Five PRs require a missing parser. The [content screen](pack.py) held one additional row after review. The [reviewed input hashes](reviewed-inputs.json) identify 13 false positives for this draw.

## How to reproduce the draw

Use a Marin checkout with the pinned converter commit available in Git and Python 3.12 with PyArrow and Hugging Face Hub. Run from the repository root. The [frozen first 100](../exact-a/manifest.json) and [next 250](../freeze_atlas_sample.py) guard against a change in sampling order. The fresh draw reads metadata from the public dataset.

```bash
export BOOK="$PWD/logbooks/12757-swe-rebench-v2-prs"
export LOG="$BOOK/preflight"
export ROOT="$PWD/artifacts/issue-12757/preflight-20261217"
export A="$PWD/artifacts/issue-12757/adapter"
export PYTHONPATH="$LOG:$BOOK"
mkdir -p "$ROOT/rows" "$ROOT/../atlas-sample" "$ROOT/../exact-a-pilot"
cp -n "$BOOK/exact-a/manifest.json" "$ROOT/../exact-a-pilot/"
uv run python "$BOOK/freeze_atlas_sample.py"
uv run python "$LOG/draw.py"
```

## How to replay the controls

The [original preflight](https://github.com/marin-community/marin-logbooks/tree/1cb5f832c3ca1d93925d707da4c6cc9ae12e6e5a/logbooks/12757-swe-rebench-v2-prs/preflight) allowed 1,690 seconds per control. The next version below uses 900 seconds, including setup. Use a fresh output root for a new allocation. The controller refuses to mix deadlines in one ledger.

These commands describe the paid experiment. Use an approved Daytona Data allocation with access to the pinned shared images. The controller reads its Data credential through Rigging. It sends no model requests. Use a separate clean checkout at the supplement importer pin for `Q`, and an activated environment with Marin's task curation dependencies and Daytona SDK 0.200.2. The two Python paths select the appropriate source tree for each conversion step.

```bash
: "${Q:?Set Q to the absolute path of the pinned importer checkout}"
bash "$BOOK/prepare_adapter.sh"
export CURRENT="$Q:$(printf '%s:' "$Q"/lib/*/src)$LOG"
export LEGACY="$LOG:$BOOK:$A:$A/vendor/harbor/src:$(printf '%s:' "$A"/lib/*/src)"
export PYTHONPATH="$CURRENT"
uv run --active --no-sync python "$LOG/check_schedule.py"
uv run --active --no-sync python "$LOG/check_recovery.py"
uv run --active --no-sync python "$LOG/stage.py"
PYTHONPATH="$LEGACY" uv run --active --no-sync python "$LOG/pack.py"
uv run --active --no-sync python "$LOG/convert_fresh.py"
uv run --active --no-sync python "$LOG/verify_inputs.py"
uv run --active --no-sync python "$LOG/batch.py" --stop-after 4
uv run --active --no-sync python "$LOG/supervise.py"
uv run --active --no-sync python "$LOG/assess.py"
```

[Staging](stage.py) reads the selected Parquet rows in one disposable sandbox. [Packaging](pack.py) uses the pilot's [wrapper builder](../package_pilot.py) for fresh inputs. [Conversion](convert_fresh.py) calls the draft importer's lowering function with each new wrapper. It verifies the pin, setup, image digest, resource profile and network cutoff. This sidesteps the draft source's fixed input archive for this experiment. It leaves the catalog unchanged.

Each control gets a fresh sandbox with one vCPU, 4 GiB of RAM and 10 GiB of disk. Setup downloads dependencies and warms grader caches. The shared runner applies the network cutoff before running the control. The [checkout probe](native.py) checks the expected HEAD, no remotes, and equality between the set of commits reachable from all local refs and those reachable from HEAD. This tests reachable history. It cannot rule out every possible artifact elsewhere in the image.

Use the [paired rule](decision.py) on the full supplied command. The reference fix must earn 1, pass every required test and either exit cleanly or exit 1 with identified failures. Only then run unchanged code. It must earn 0, fail at least one named regression and pass every designated preservation test. For a nonzero reference exit, the fixed run must preserve all previously passing IDs and introduce no failed or errored IDs. Missing results, parse failures and timeouts have separate statuses. A named reward alone cannot establish that the controls passed.

## Budget and recovery

The [controller](batch.py) increases concurrency from 4 to 8, 16 and 24. [Reservations](schedule.py) include the staging cost, every finished attempt plus five seconds, and 2,105 seconds for each outstanding control. The run stops admitting work at 100 aggregate sandbox-hours or eight hours after starting staging, whichever comes first. The 30-minute sandbox expiry and cleanup allowance protect the budget if cancellation is slow. Setup still allows 600 seconds per command. At 900 seconds the controller requests cancellation of the whole control. A timeout leaves the case unresolved.

The first invocation stops after four submissions and drains the workers. The second requires an empty run inventory, checks the saved spending total and skips completed controls. Reuse the same output directory if resuming. Keep it exclusive to one controller and preserve the receipts. A local `pause` file stops dispatch and allows running attempts to finish. If inventory or cleanup is uncertain, investigate before relaunching. An interruption with no saved grade consumes the full reservation. A saved grade without its test evidence remains unresolved. At most two retries are available for a transient failure without a grade.

The [assessment](assess.py) reproduces the decision from saved reports, checks distinct sandboxes and writes `outcomes.csv`, `by-recipe.csv` and `assessment.json` under the output root. The pilot stored task payloads and detailed logs separately from this archive. The optional `verify_inputs.py --compare-prior` check needs the earlier 100-task pilot's local receipts.

For a timeout during grading with an explicit cleanup warning and no reward, the controller also checks the sandbox ID directly after the inventory is empty. Only a confirmed missing sandbox permits recovery. A separate deletion receipt preserves the original warning. The task stays unresolved and the controller retains the balance of the original reservation against its budget. Other cleanup warnings still stop the run.

The [supervisor](supervise.py) can relaunch the controller at most twice after a hard kill or that specific timeout warning. It records the original limits and backs off for 30 and then 180 seconds. The controller checks the run inventory again and verifies any known sandbox ID for an interrupted attempt before dispatching. To stop deliberately, create the pause file in the output root. The supervisor needs a surviving host, process and persistent ledger.

For a local rehearsal, run just the two check scripts above. [The recovery check](check_recovery.py) uses temporary ledgers and a local provider, sends a real kill signal to a controller subprocess and skips the supervisor delays. The controller's own retry delay still applies. It makes no remote calls.

## Compare runtime coverage

Run the [comparison](compare_runtime.py) with the original preflight outputs, the earlier panel's final comparison table and the pinned December 11 release or its checkout-only rewrite. The two manifests for earlier draws live under the same parent as the preflight output. The supplement scan streams five public metadata columns. The comparison reads commands as text and never executes them.

```bash
export PYTHONPATH="$LOG:$BOOK"
mkdir -p "$OUTPUT"
uv run --active --no-sync python "$LOG/compare_runtime.py" "$OUTPUT" --main "$TASKS_PARQUET"
uv run --active --no-sync python "$LOG/compare_runtime.py" "$OUTPUT" --supplement
uv run --active --no-sync python "$LOG/compare_runtime.py" "$OUTPUT" --panel "$COMPARISON_CSV"
```

## Live recovery on the first two queued PRs

The [pair](recovery_pair.py) uses cached source rows for global ranks 3 and 4 in the December 18 [queue](screen.py). Use the pinned environments above, the original pilot files, and a separate run directory. Only the launch creates sandboxes. Use an approved Data allocation. The [supervisor](live_recovery.py) allows one restart, one sandbox at a time, 900 seconds per control and two hours each for wall time and aggregate reservations.

```bash
export ROOT="$PWD/artifacts/issue-12757/live-recovery-20261218"
PYTHONPATH="$LEGACY" uv run --active --no-sync python -B -P -c 'from pack import package_rows; from recovery_pair import pair; package_rows(pair())'
export PYTHONPATH="$CURRENT:$BOOK"
uv run --active --no-sync python -B -P -c 'from convert_fresh import convert; from recovery_pair import pair; convert(pair())'
uv run --active --no-sync python -B "$LOG/live_controls.py" check
uv run --active --no-sync python -B "$LOG/live_recovery.py"
uv run --active --no-sync python -B "$LOG/live_controls.py" audit
```

The [worker](live_controls.py) kills its own controller after the first graded sandbox closes and the next reservation reaches disk, before opening that sandbox. The supervisor stays up. Require exactly one automatic restart, the same saved receipt, one retry of the interrupted reservation, consistent charges, distinct sandboxes for real controls, and confirmed deletion of each ID. The interrupted reservation costs 2,105 seconds against the ledger even though the provider received no request for it. This tests a controller crash between sandboxes. It leaves the behavior during an active sandbox, provider outage or loss of the host untested.

## December 18 queue

[Queue planning](queue_plan.py) verifies the frozen CSV, the continuation record and the four receipts from the recovery test. Preserve those files alongside the pinned pilot inputs. The first two packages are rebuilt only for a hash comparison. Runtime controls start at position 3. The next 157 PRs finish the earlier draws. The other blocks each have 512 PRs except the last.

### Prepare packages

Use Python 3.12, the two source commits above and the existing Data credential through Rigging. The [bundle](prep_bundle.py) takes the converter from the original adapter commit and the lowering definitions from the supplement importer. It omits the registry and training pipeline imports. The [guest](prep_guest.py) fetches source rows anonymously, builds packages without running repository code, and returns compressed specs and grading inputs. Verify the first two specs against the local pair before bulk staging. Raw data, logs and package archives stay outside Git.

```bash
export ROOT="$PWD/artifacts/issue-12757/queue-20261218"
export PYTHONPATH="$CURRENT:$BOOK"
mkdir -p "$ROOT"
uv run --active --no-sync python -B "$LOG/queue_plan.py"
uv run --active --no-sync python -B "$LOG/prep_bundle.py"
uv run --active --no-sync python -B "$LOG/queue_stage.py" verify
uv run --active --no-sync python -B "$LOG/queue_stage.py" bulk
uv run --active --no-sync python -B "$LOG/queue_controls.py" inventory
uv run --active --no-sync python -B "$LOG/check_queue.py"
```

The two staging commands require the approved allocation. Up to 12 disposable packaging guests share 48 sandbox-hours reserved out of 5,000. A completed download must match the assigned manifest and guest checksum. Keep the verified bundle for retries. The bulk command skips saved packages. Any outstanding staging sandbox blocks execution.

### Run and resume

Use the [controller](queue_run.py) only with this queue's allocation. The first command dispatches paid controls and the second reads local status.

```bash
uv run --active --no-sync python -B "$LOG/queue_run.py" run
uv run --active --no-sync python -B "$LOG/queue_run.py" status
```

The run uses Data only, with at most 24 simultaneous one-CPU sandboxes. The budget for all control blocks is 4,952 sandbox-hours including retry and cleanup reservations. Each control has a 900-second deadline. Dispatch stops when the next reservation would exceed the remaining budget or the January 3, 2027 00:00 UTC deadline. A 6 GiB free-space floor, uncertain cleanup and isolation failures also stop dispatch. No solver or training job is part of this screen.

To drain, create `$ROOT/pause` and wait for in-flight controls to exit. Before resuming, inspect the active block's `progress.json`, receipts and live inventory. Clear a requested pause only when the cause is resolved. Use the same run directory, code and command. Do not reset any limits, archived blocks or supervisor state.

The supervisor allows up to six restarts per block after a killed controller or a [recognized interruption](schedule.py). It can set aside ungraded attempts in three phases.

- During setup, Daytona must identify the sandbox in its command error. The runner recognizes an unresolved container IP or an empty error message with a single 502, 503 or 504 marker. For an empty message, it rejects a marker that also occurs in the sandbox ID.
- After network cutoff, the runner marks a Git checkout unverified if the probe explicitly times out without an exit code. If the probe returns no result at all, the runner accepts only a connection loss with no diagnostic markers or a terminated machine with `timeout` as its sole marker. Neither case qualifies the task.
- During grading, the runner records a grader timeout as `timeout`. If network cutoff and checkout succeeded, it records `no_grade` for a lost proxy connection with a single 502, 503 or 504 marker, or for `DaytonaOutputUnavailable` with only a `timeout` marker. A missing grade on the unchanged checkout leaves the PR unresolved even if the reference fix passed.

In each case the runner waits for an empty run inventory and verifies deletion by ID before resuming. It preserves the original receipt, retains the full reservation and leaves the task unresolved. A failed network cutoff, checkout mismatch, unknown ID or unconfirmed deletion still stops dispatch.

Five provider failures in ten results stop new work. After the remaining controls finish, the supervisor can use the same restart allowance if all provider failures in that session were ungraded connection losses during offline grading. A later control must have returned a grade and closed successfully after the last error. The runner checks the inventory is empty and confirms each affected sandbox is gone by ID. A fatal error or missing proof keeps the queue stopped. The scheduler preserves completed grades and allows at most two retries per interrupted control.

Each [block](queue_controls.py) reads one spec at a time from its pinned archive. A block advances only after replaying its evidence, reconciling the budget and verifying an archive of every attempt file. Keep `blocks/<position>/outcomes.csv`, `evidence.zip`, `sealed.json` and the corresponding `packages/<position>.zip`. `status.json` counts completed blocks. The in-progress block's counters are separate. Qualifying controls establish execution behavior only. Training admission remains a separate decision.
