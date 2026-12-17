# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Audit all Phase 1 seals against full record.json and raw trial files, and refit scaling laws."""

import argparse
import json
import math
from collections import defaultdict

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

EVALS_EOS_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/evals-eos-v1"
EVALS_TB2_FULL_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/evals-tb2-full-eos-v1"
EVALS_ORIG_ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/evals"
DOSES = (1000, 3162, 10000, 31623, 94334)
BENCHMARKS = ("swe100", "tb2", "bfcl", "aime")


def _score_from_results_dir(results_dir: StoragePath) -> dict | None:
    if not results_dir.exists():
        return None
    by_task: dict[str, list[float]] = defaultdict(list)
    n_files = 0
    n_timeouts = 0
    for child in results_dir.ls():
        res_path = StoragePath(str(child)) / "result.json"
        if not res_path.exists():
            continue
        n_files += 1
        d = json.loads(res_path.read_text())
        task = d.get("task_name") or StoragePath(str(child)).name.split("__")[0]
        exc = d.get("exception_info") or {}
        if exc.get("exception_type") == "AgentTimeoutError":
            n_timeouts += 1
        vr = d.get("verifier_result") or {}
        rewards = vr.get("rewards") or {}
        if "reward" in rewards and rewards["reward"] is not None:
            by_task[task].append(float(rewards["reward"]))
        elif rewards:
            by_task[task].append(float(next(iter(rewards.values()))))
        else:
            by_task[task].append(0.0)
    if not by_task:
        return None
    all_vals = [v for vs in by_task.values() for v in vs]
    task_means = [float(np.mean(vs)) for vs in by_task.values()]
    return {
        "n_trials": len(all_vals),
        "n_tasks": len(by_task),
        "n_result_files": n_files,
        "n_timeouts": n_timeouts,
        "trial_mean": float(np.mean(all_vals)),
        "task_mean": float(np.mean(task_means)),
        "task_se": float(np.std(task_means, ddof=1) / math.sqrt(len(task_means))) if len(task_means) > 1 else 0.0,
    }


def _fit_log_linear(xs: list[float], ys: list[float]) -> dict:
    log_x = np.log10(np.asarray(xs, dtype=np.float64))
    y = np.asarray(ys, dtype=np.float64)
    n = len(log_x)
    x_mean = float(np.mean(log_x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((log_x - x_mean) ** 2))
    sxy = float(np.sum((log_x - x_mean) * (y - y_mean)))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    pred = intercept + slope * log_x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    slope_se = math.sqrt((ss_res / max(n - 2, 1)) / sxx) if n > 2 else 0.0
    return {
        "intercept": intercept,
        "slope_per_decade": slope,
        "slope_se": slope_se,
        "r2": r2,
        "n_points": n,
    }


def audit_root(root_url: str) -> dict:
    root = StoragePath(root_url)
    seals_dir = root / "seals-v1"
    all_entries = [StoragePath(str(p)) for p in root.ls()]
    run_dirs = {p.name: p for p in all_entries if p.name != "seals-v1"}

    report: dict = {"root": root_url, "doses": {}, "fits": {}}
    for dose in DOSES:
        seal_path = seals_dir / f"n{dose}.json"
        seal = json.loads(seal_path.read_text()) if seal_path.exists() else {}
        seal_benchmarks = seal.get("benchmarks") or {}
        dose_out: dict = {}
        for bench in BENCHMARKS:
            seal_b = seal_benchmarks.get(bench)
            # Find matching run directories for this dose and benchmark.
            token = f"-n{dose}-"
            matches = sorted(name for name in run_dirs if token in name and f"-{bench}-" in name)
            runs_info = []
            for m in matches:
                rdir = run_dirs[m]
                rec_path = rdir / "record.json"
                rec = json.loads(rec_path.read_text()) if rec_path.exists() else None
                raw = _score_from_results_dir(rdir / "results")
                runs_info.append(
                    {
                        "run_dir": m,
                        "record_metrics": rec.get("metrics") if rec else None,
                        "record_status": rec.get("status") if rec else None,
                        "raw_results": raw,
                    }
                )
            dose_out[bench] = {"seal": seal_b, "runs": runs_info}
        report["doses"][str(dose)] = dose_out

    # Fit log-linear scaling law per benchmark from full records (preferring record_metrics / raw task_mean).
    for bench in BENCHMARKS:
        xs_full, ys_full, xs_seal, ys_seal = [], [], [], []
        for dose in DOSES:
            entry = report["doses"][str(dose)][bench]
            if entry["seal"] and entry["seal"].get("score") is not None:
                xs_seal.append(float(dose))
                ys_seal.append(float(entry["seal"]["score"]))
            # Pick the most complete run for this dose/bench.
            best_score = None
            best_n = -1
            for r in entry["runs"]:
                raw = r["raw_results"]
                if raw and raw["n_trials"] > best_n:
                    best_n = raw["n_trials"]
                    best_score = raw["trial_mean"]
            if best_score is not None:
                xs_full.append(float(dose))
                ys_full.append(best_score)
        report["fits"][bench] = {
            "seal_fit": _fit_log_linear(xs_seal, ys_seal) if len(xs_seal) >= 2 else None,
            "full_fit": _fit_log_linear(xs_full, ys_full) if len(xs_full) >= 2 else None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        fit = _fit_log_linear([1000, 10000, 100000], [0.5, 0.6, 0.7])
        assert abs(fit["slope_per_decade"] - 0.1) < 1e-9
        assert abs(fit["r2"] - 1.0) < 1e-9
        print("LOCAL DRY-RUN OK:", json.dumps(fit))
        return
    configure_coreweave_s3()
    eos_report = audit_root(EVALS_EOS_ROOT)
    tb2_report = audit_root(EVALS_TB2_FULL_ROOT)
    print(json.dumps({"evals_eos_v1": eos_report, "evals_tb2_full_eos_v1": tb2_report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
