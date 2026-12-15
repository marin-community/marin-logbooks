"""Read the #134 score archives and emit aggregate evidence for a dated table."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from pathlib import Path
from statistics import fmean

from fsspec.core import url_to_fs
from marin.evaluation.harbor.driver_config import preflight_harbor_configs
from rigging.filesystem.conditional_object import conditional_object
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from evaluate import EOS_RECORDS, EOS_TB_TASKS
from phase2_evaluate import V4_EVALS
from phase2_inputs import ROOT as PHASE2_ROOT
from phase3_inputs import ROOT as PHASE3_ROOT
from seal_evaluation import RECORDS, scored_reward


LANE = Path(__file__).parent
SIZES = (0, 1000, 3162, 10000, 31623, 94334)
PHASE3_ARMS = ("base", "pooled-n1000", "pooled-n3162", "pooled-n10000", "pooled-n31623",
               "pooled-nmax", "deepswe-n1000", "deepswe-n3162", "deepswe-nmax")
IMO_ASSIGNED = {"imo_answer": 399 * 4, "imo_proof": 60 * 8}


def read(path):
    payload = conditional_object(str(path)).read()
    return json.loads(payload.data) if payload is not None else None


def modified(path):
    fs, key = url_to_fs(str(path))
    return fs.modified(key).astimezone(UTC).isoformat()


def result(score, scored, assigned, path, sealed_at=None, *, state=None, **metadata):
    assert 0 <= scored <= assigned
    return {"score": score, "scored": scored, "assigned": assigned, "path": str(path),
            "sealed_at": sealed_at, "state": state or ("sealed" if sealed_at else "projection"), **metadata}


def mean(values):
    return fmean(values) if values else None


def harbor_records(root, prefix, taxonomy, task_ids, attempts):
    lock_pattern = root / f"{prefix}-*/results/harbor_jobs/*/lock.json"
    locks = lock_pattern.glob()
    if len(locks) > 1:
        raise ValueError(f"Multiple archives matched {lock_pattern}: {locks}")
    if not locks:
        return lock_pattern, [], None
    trial_root = locks[0].parent
    paths = (trial_root / "*/result.json").glob()

    def score_path(path):
        raw = json.loads(path.read_bytes())
        if not raw.get("finished_at"):
            return None
        name = raw["trial_name"]
        task = Path(raw["config"]["task"]["path"]).name
        if name != path.parent.name or task not in task_ids:
            raise ValueError(f"Unexpected trial identity: {path}")
        value, error = scored_reward(raw, taxonomy)
        return task, name, value, error, raw["finished_at"]

    with ThreadPoolExecutor(max_workers=32) as pool:
        records = [row for row in pool.map(score_path, paths) if row]
    grouped = defaultdict(list)
    for row in records:
        grouped[row[0]].append(row[1])
    if any(len(names) > attempts or len(set(names)) != len(names) for names in grouped.values()):
        raise ValueError(f"Duplicate or excess trials in {trial_root}")
    return trial_root, records, max((row[4] for row in records), default=None)


def phase1(dose, cohorts, taxonomies):
    root = StoragePath(EOS_RECORDS if dose else RECORDS)
    path = root / f"seals-v1/n{dose}.json"
    seal = read(path)
    cells = {}
    for benchmark, tasks in cohorts.items():
        if benchmark == "tb2":
            tasks = EOS_TB_TASKS
        assigned = 3 * len(tasks)
        if seal is not None:
            assert seal["traces"] == dose
            assert 10 * sum(point["scored"] for point in seal["benchmarks"].values()) >= 9 * sum(
                point["assigned"] for point in seal["benchmarks"].values())
            scores = [row["score"] for row in seal["trials"] if row["benchmark"] == benchmark
                      and row["task_id"] in tasks and row["score"] is not None]
            if dose or benchmark != "tb2":
                assert seal["benchmarks"][benchmark]["scored"] == len(scores)
                assert seal["benchmarks"][benchmark]["assigned"] == assigned
            extras = {}
            if not dose and benchmark == "tb2":
                full = [row["score"] for row in seal["trials"] if row["benchmark"] == benchmark
                        and row["score"] is not None]
                extras = {"full_base": {"score": mean(full), "scored": len(full),
                                         "assigned": seal["benchmarks"]["tb2"]["assigned"]}}
            cells[benchmark] = result(mean(scores), len(scores), assigned, path, seal["sealed_at"], **extras)
        else:
            prefix = f"sftscale134-n{dose}-eos-v1-{benchmark}"
            archive, records, latest = harbor_records(root, prefix, taxonomies[benchmark], tasks, 3)
            scores = [row[2] for row in records if row[2] is not None]
            cells[benchmark] = result(mean(scores), len(scores), assigned, archive, latest_trial=latest,
                                      observed=len(records))
    return cells


def phase2(tasks, taxonomy):
    root = StoragePath(PHASE2_ROOT) / V4_EVALS
    summary_path = root / "summary.json"
    summary = read(summary_path)
    cells = {}
    for arm in ("base", "sft"):
        path = root / f"seals/{arm}.json"
        seal = read(path)
        if seal is not None:
            assert seal["arm"] == arm and seal["assigned"] == len(tasks) * 8
            assert 10 * seal["scored"] >= 9 * seal["assigned"]
            scores = [row["score"] for row in seal["trials"] if row["score"] is not None]
            assert len(scores) == seal["scored"]
            if summary is not None:
                metric = summary["metrics"]["pass@1"]
                assert summary["coverage"][arm]["scored"] == seal["scored"]
                cells[arm] = result(metric["paired_estimate"][arm]["value"], len(scores), seal["assigned"],
                                    path, seal["sealed_at"], paired_tasks=metric["paired_tasks"],
                                    summary_path=str(summary_path), summary_at=modified(summary_path))
            else:
                cells[arm] = result(mean(scores), len(scores), seal["assigned"], path, seal["sealed_at"],
                                    state="projection", paired_pending=True)
        else:
            name = f"sftscale134-phase2-{arm}-transport-v4-swe100-mini-swe"
            archive, records, latest = harbor_records(root, name, taxonomy, tasks, 8)
            scores = [row[2] for row in records if row[2] is not None]
            cells[arm] = result(mean(scores), len(scores), len(tasks) * 8, archive, latest_trial=latest,
                                observed=len(records))
    return cells


def phase3(model, suite):
    cohort = model.removesuffix("-n1000")
    record_folder = "evals-v1" if model == "base" else "evals-eos-v1"
    root = StoragePath(PHASE3_ROOT) / record_folder / suite / cohort
    path = root / "seal.json"
    seal = read(path)
    suite_counts = IMO_ASSIGNED if suite == "imo" else {"healthbench": 1000}
    if seal is not None:
        sealed_at = modified(path)
        if suite == "imo":
            reports = seal["benchmarks"]
            key = "mean"
        else:
            reports = {"healthbench": seal}
            key = "stratified_score"
        cells = {}
        for name, assigned in suite_counts.items():
            report = reports[name]
            assert report["assigned"] == assigned and 10 * report["scored"] >= 9 * assigned
            cells[name] = result(report[key], report["scored"], assigned, path, sealed_at)
        return cells

    trial_root = root / "trials"
    paths = (trial_root / "*.json").glob()
    with ThreadPoolExecutor(max_workers=32) as pool:
        records = list(pool.map(lambda path: json.loads(path.read_bytes()), paths))
    scores = defaultdict(list)
    seen = set()
    for record in records:
        if suite == "imo":
            name = record["suite"]
            identity = (name, record["problem_id"], record["repeat"])
        else:
            name, identity = "healthbench", record["id"]
        assert identity not in seen and name in suite_counts
        seen.add(identity)
        if record["score"] is not None:
            scores[name].append(record["score"])
    return {name: result(mean(scores[name]), len(scores[name]), assigned, trial_root)
            for name, assigned in suite_counts.items()}


def main():
    configure_coreweave_s3()
    cohorts = json.loads((LANE / "cohorts.json").read_text())
    policies = {name: LANE / f"harbor/{name}.yaml" for name in cohorts}
    policies["phase2"] = LANE / "harbor-phase2/mini-swe.yaml"
    configs = preflight_harbor_configs([(path, {}) for path in policies.values()], judge_model=None)
    taxonomies = {name: config.error_taxonomy for name, config in zip(policies, configs, strict=True)}
    started = datetime.now(UTC).isoformat()
    for dose in SIZES:
        print(json.dumps({"snapshot_row": f"p1-n{dose}", "cells": phase1(dose, cohorts, taxonomies)}), flush=True)
    for arm, cell in phase2(cohorts["swe100"], taxonomies["phase2"]).items():
        print(json.dumps({"snapshot_row": f"p2-{arm}", "cells": {"phase2": cell}}), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {(model, suite): pool.submit(phase3, model, suite)
                   for model in PHASE3_ARMS for suite in ("imo", "healthbench")}
        for model in PHASE3_ARMS:
            cells = {**futures[model, "imo"].result(), **futures[model, "healthbench"].result()}
            print(json.dumps({"snapshot_row": f"p3-{model}", "cells": cells}), flush=True)
    print(json.dumps({"snapshot_finished": datetime.now(UTC).isoformat(), "snapshot_started": started}), flush=True)


if __name__ == "__main__":
    main()
