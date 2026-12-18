# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade saved one-reply Lean 4 attempts with lean_grade.py inside the pinned Lean image on Iris CPU."""

import argparse
import concurrent.futures
import json
import logging
import multiprocessing
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.datasets.lean import lean_grade

DEFAULT_WORKERS = 8


def _grade_one(item: tuple[int, dict]) -> dict:
    index, row = item
    if row.get("error") is not None:
        return {**row, "reward": 0.0, "grade_status": "generation_error", "grade_details": {"error": row["error"]}}
    reply = row.get("content") or ""
    if not reply.strip():
        status = "length_stop_empty" if row.get("finish_reason") == "length" else "empty_reply"
        return {**row, "reward": 0.0, "grade_status": status, "grade_details": {}}

    work = Path(f"/tmp/lean-grade-worker/{index}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(mode=0o755, parents=True)
    lean_grade.WORK = work
    try:
        lean = (lean_grade.LEAN_ROOT / "lean-bin").read_text().strip()
        lean_path = (lean_grade.LEAN_ROOT / "lean-path").read_text().strip()
        uid = 20000 + (index % 39000)
        steps = lean_grade.GraderSteps(time.monotonic(), lean, lean_path, uid)
        contract = lean_grade.Contract.from_config(row["contract"])
        reward, details = lean_grade.grade(contract, reply.encode("utf-8"), steps)
        return {
            **row,
            "reward": reward,
            "grade_status": details.get("status", "unknown"),
            "grade_details": details,
            "grade_seconds": steps.timings,
        }
    except lean_grade.GraderFailure as exc:
        return {**row, "reward": None, "grade_status": "grader_failure", "grade_details": {"error": str(exc)[:1000]}}
    except Exception as exc:  # noqa: BLE001
        return {**row, "reward": None, "grade_status": "crashed", "grade_details": {"error": repr(exc)[:1000]}}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _summarize(benchmark: str, graded: list[dict]) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for row in graded:
        by_task[row["name"]].append(row)
    task_means = []
    task_any = []
    for name in sorted(by_task):
        rows = by_task[name]
        rewards = [1.0 if r["reward"] == 1.0 else 0.0 for r in rows]
        task_means.append(float(np.mean(rewards)))
        task_any.append(1.0 if any(r == 1.0 for r in rewards) else 0.0)
    rng = np.random.default_rng(0)
    means_arr = np.array(task_means)
    any_arr = np.array(task_any)
    boot_p1 = np.mean(rng.choice(means_arr, size=(5000, len(means_arr)), replace=True), axis=1)
    boot_p8 = np.mean(rng.choice(any_arr, size=(5000, len(any_arr)), replace=True), axis=1)

    status_counts = Counter(r["grade_status"] for r in graded)
    finish_counts = Counter(r.get("finish_reason") for r in graded)
    return {
        "benchmark": benchmark,
        "tasks": len(by_task),
        "attempts": len(graded),
        "proved_attempts": sum(1 for r in graded if r["reward"] == 1.0),
        "proved_tasks_pass8": int(any_arr.sum()),
        "avg8_pass1": round(float(means_arr.mean()), 6),
        "avg8_pass1_ci95": [round(float(np.percentile(boot_p1, 2.5)), 6), round(float(np.percentile(boot_p1, 97.5)), 6)],
        "pass8": round(float(any_arr.mean()), 6),
        "pass8_ci95": [round(float(np.percentile(boot_p8, 2.5)), 6), round(float(np.percentile(boot_p8, 97.5)), 6)],
        "grader_failures": sum(1 for r in graded if r["reward"] is None),
        "grade_status_counts": dict(status_counts),
        "finish_reason_counts": dict(finish_counts),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replies-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--benchmarks", default="minif2f,proofnet_verified")
    args = parser.parse_args()

    configure_coreweave_s3()
    for path in ("/tests", "/app"):
        Path(path).mkdir(mode=0o755, exist_ok=True)
    lean_grade.close_grader_files()
    lean_grade.close_shared_directories()
    if "fork" in multiprocessing.get_all_start_methods():
        multiprocessing.set_start_method("fork")

    replies_dir = StoragePath(args.replies_dir)
    out_dir = StoragePath(args.output_dir)
    summaries = {}
    benchmarks = tuple(b.strip() for b in args.benchmarks.split(",") if b.strip())
    for bench in benchmarks:
        src = replies_dir / f"{bench}.jsonl"
        rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
        logging.info("Grading %s: %d attempts with %d workers", bench, len(rows), args.workers)
        graded: list[dict] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for idx, res in enumerate(pool.map(_grade_one, enumerate(rows)), start=1):
                graded.append(res)
                if idx % 100 == 0 or idx == len(rows):
                    proved = sum(1 for r in graded if r["reward"] == 1.0)
                    logging.info("[%s] %d/%d graded (proved=%d)", bench, idx, len(rows), proved)
        summary = _summarize(bench, graded)
        summaries[bench] = summary
        (out_dir / f"{bench}_graded.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in graded) + "\n", auto_mkdir=True
        )
        (out_dir / f"{bench}_summary.json").write_text(json.dumps(summary, indent=2), auto_mkdir=True)
        logging.info("SUMMARY %s: %s", bench, json.dumps(summary))
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), auto_mkdir=True)


if __name__ == "__main__":
    main()
