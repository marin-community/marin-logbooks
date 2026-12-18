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
