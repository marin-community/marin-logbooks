# Can the main Rust test path restore Cargo in the PR supplement?

Test one change to each affected test shell. Prefix the supplied command with `export PATH=/root/.cargo/bin:/usr/local/cargo/bin:$PATH && `, as in 150 of 151 Rust tasks in the December 11 main release. Keep the original command and install script otherwise intact. The [comparison](readiness.md) found that none of the 6,502 eligible supplement Rust commands include the system Cargo directory.

## Design

Take the first observed Cargo lookup failure for each of five Rust version labels in the [preflight](results.md), in seeded order, skipping repositories already selected. [Freeze the five IDs](rust_path.py) before using the results. These cases measure whether a mechanism works on the chosen failures. They cannot estimate Rust yield.

[Packaging](rust_pack.py) passes a derived row into the supplement packager. Keep the original row and both checksums. This leaves the original conversion and the frozen panel unchanged. [Conversion](rust_lower.py) checks the original and repaired specs against each other and verifies that the grader warm-up gets the revised command. Each control runs on the original image digest, with one vCPU and 4 GiB of memory.

[Controls](rust_controls.py) use the same checkout, online setup, network cutoff, offline grading and [paired rule](decision.py) as the preflight. The new controller requests cancellation at 900 seconds per control. Check Cargo lookup with and without the path prefix under the grader account before applying the reference fix. A lookup alone cannot demonstrate task quality. Check that the reference produces actual test results, then run a fresh unchanged checkout only if the reference passes the existing checks. Keep a timeout unresolved. Limit this run to five concurrent Data sandboxes and a maximum of ten attempts with no retries or model calls.

## Reproduce

Use the [original staging and Python environments](README.md) and the December 17 results. Set `PREVIOUS` to that preflight output directory and `ROOT` to a separate empty directory. The controls verify the exact converted catalog before dispatch. The first three commands run locally. The launch requires an approved Data allocation. The final audit reads only local receipts.

```bash
PYTHONPATH="$LEGACY" uv run --active --no-sync python "$LOG/rust_pack.py"
PYTHONPATH="$CURRENT" uv run --active --no-sync python "$LOG/rust_lower.py"
PYTHONPATH="$CURRENT" uv run --active --no-sync python "$LOG/rust_controls.py" check
PYTHONPATH="$CURRENT" uv run --active --no-sync python "$LOG/rust_controls.py" launch
PYTHONPATH="$CURRENT" uv run --active --no-sync python "$LOG/rust_controls.py" audit
```

## Results on December 18

[Code and commands](https://github.com/marin-community/marin-logbooks/blob/edd035ec3b45cbb45d531d1b66a630df05c54b5b/logbooks/12757-swe-rebench-v2-prs/preflight/rust.md) · [Cargo prefix](https://github.com/marin-community/marin-logbooks/blob/edd035ec3b45cbb45d531d1b66a630df05c54b5b/logbooks/12757-swe-rebench-v2-prs/preflight/rust_path.py) · [Decision rule](https://github.com/marin-community/marin-logbooks/blob/edd035ec3b45cbb45d531d1b66a630df05c54b5b/logbooks/12757-swe-rebench-v2-prs/preflight/decision.py)

**Cargo became available on all five PRs. None passed the reference checks required to start an unchanged checkout.** The same grader account could find Cargo only with the added prefix, at `/usr/local/cargo/bin/cargo`. That held across all five declared versions on the original shared Rust image. The paired gate and command selection stayed fixed. Compared with the original preflight, the time limit also changed from 1,690 to 900 seconds.

| Declared Rust base | Reference fix | Reward | Result |
| --- | --- | ---: | --- |
| 1.77 | [Wasmtime 1223](https://github.com/bytecodealliance/wasmtime/pull/1223) | 0 | Compilation failed. The patch application excluded a Rust source file. |
| 1.78 | [Solana Program Library 5741](https://github.com/solana-labs/solana-program-library/pull/5741) | — | Timed out during grading at 900 seconds, including 348 seconds of setup. No reward recorded. |
| 1.79 | [cargo-dist 353](https://github.com/axodotdev/cargo-dist/pull/353) | 0 | Offline Cargo needed `linked-hash-map 0.5.6`. |
| 1.81 | [Typify 334](https://github.com/oxidecomputer/typify/pull/334) | 0 | The fix needs `serde_json 1.0.99`. The offline cache lacked that version. |
| 1.84 | [rust-analyzer 4376](https://github.com/rust-lang/rust-analyzer/pull/4376) | 1 | All 379 named tests passed. Two additional tests failed and Cargo exited 101. |

### What prevented a reliable control pair?

**A dependency can change with the solution.** The warm-up runs on the original checkout. Typify changes both the dependency declaration and the lockfile. The log showed Cargo trying to fetch that new version offline. In cargo-dist, neither supplied patch names the missing dependency. A check for explicit changes to the missing package would have caught just one of those two cases.

**A reference script can omit part of the fix.** Wasmtime removes `EntryRights` from `entry.rs` and its import from `crates/wasi-common/src/snapshots/wasi_snapshot_preview1.rs`. The [reference script](https://github.com/marin-community/marin/blob/5c189924504d39376e0618936885d49dcaf84bab/experiments/post_training/task_curation/datasets/swe_rebench_v2/upstream/templates/solve.sh#L7-L11) skips `**/snapshots/**`. Comparing Git’s file lists with and without the exclusions gave 54 of 55 paths. The omitted file still imported the removed type at line 1 in the compiler log. No other PR in these five lost a path.

All 7,207 main packages also contain this pattern. A read-only check found no main reference patch where that pattern alone removed a path. To reproduce, decode each package's `solution/gold.patch` and compare the NUL-delimited path lists below. Only patches containing `/snapshots/` need the second check. This measures file selection without applying the patches or rerunning the main tasks.

```bash
git apply --numstat -z < gold.patch
git apply --numstat -z --exclude='**/snapshots/**' < gold.patch
```

**Reward 1 can hide a weak task.** Rust-analyzer produced 380 passing and two failing test IDs. Both failures were snapshot tests. The supplied regression ID was `conv::test::snap_clippy_pass_by_ref`. The patch concerned byte-string inference and changed tests in `ra_hir_ty`. The link between the named regression and the requested behavior is unclear. The paired rule permits a nonzero reference exit only for exit 1 with identified failures and a matching baseline. This run exited 101. The controller did not run the unchanged checkout, so there is no evidence here about whether those failures predate the fix.

### Decision and run accounting

Keep the path change for future Rust experiments. Leave Rust out of the initial high-volume screen and prioritize the [20 combinations with successful pairs](readiness.md). The existing image supplied Cargo in every case. Focus further diagnosis on dependency availability, patch handling and test selection. Keep the current reward checks. These cases were selected for an earlier failure, so the result cannot establish zero yield across the 6,502 eligible Rust PRs.

The five reference controls used 1,953 seconds (32.6 aggregate sandbox-minutes), compared with 322 seconds before the repair when all five stopped at Cargo lookup. Four returned rewards. Solana reached the control deadline with no grade and stayed unresolved. The controller checked an empty run inventory and confirmed all five sandbox IDs were gone by direct lookup. The run used no retries, unchanged controls or model calls.

The December 18 run used Python 3.12.3, Daytona SDK 0.200.2, the Data account and the [published source](https://github.com/marin-community/marin-logbooks/tree/edd035ec3b45cbb45d531d1b66a630df05c54b5b/logbooks/12757-swe-rebench-v2-prs/preflight). The converted catalog SHA-256 is `eb69935514b21037976630a4a0cf75b5cb1ba3f362b3d3d80c8d94fba0a7b313`. The SHA-256 of the manifest of 54 local evidence files is `70682de22c6d40aedd1cf9f4091bdd9d27774ec31a54196cbb5abc9519fef2e9`. The audit verified that only the prefix changed in each native test script and rechecked the recorded decisions. The experiment leaves the main dataset, shared image, frozen supplement panel and catalog unchanged.
