# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract exact per-item marin-2026-12-10 Agent-6 eval rewards, paired deltas/SEs, and GPU-hours
for all Snowball and Mochi RL checkpoints (#193 Phase 4 / COORD-1820).
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime
import gzip
import json
import logging
import math
from pathlib import Path
import re
from typing import Any

from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.extract_dec_eval_paired")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
PREREG_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/phase4_preregistration.json"
EVALS_ROOT = "s3://marin-us-east-02a/marin/evals"
AG6_BENCHMARKS = (
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
)

# Canonical model-token prefix in policy-marin-2026-12-10-<token>-<benchmark>-...
CHECKPOINT_EVAL_TOKENS: dict[str, list[str]] = {
    "snowball-0921-sft": ["sftscale134-base-0921"],
    # NOTE: `snowball-1005-sft` (`inputs/1005`, Agent-6 14.65% in december_scores.json) is the unpacked
    # 2026.10.05 checkpoint, NOT the later `snowball-67b-a2b-packed-1005-eot-262k` archive (22.67%).
    # Omit it here so Phase 4 never assigns `packed-1005-eot` scores to `snowball-1005-sft`.
    "snowball-v0.1": ["marin-snowball-67b-a2b-v0.1"],
    "snowball-arm-a": ["snowball-67b-a2b-packed-longctx-swap-262k"],
    "snowball-v0.2": ["snowball-arm-a-doom-rlvr-step40"],
    "mochi-sft-400407": ["mochi-sft-step400407"],
    "mochi-105-control": ["mochi-rl-loop-judge-control-step50"],
    "mochi-105-treatment": ["mochi-rl-loop-judge-treatment-step50"],
    "mochi-115-treatment": ["mochi-rl-closure-compiler-treatment-step50"],
    "mochi-launch27": ["mochi-launch27-step50"],
    "mochi-launch28": ["mochi-launch28-step24"],
    "mochi-sft2-404731": ["mochi-sft2-step404731"],
    "big-mochi-rl-step105": ["mochi-sft-step400407-big-mochi-rl-step105"],
    "big-mochi-rl-step150": ["mochi-sft-step400407-big-mochi-rl-step150"],
    "big-mochi-rl-step200": ["mochi-sft-step400407-big-mochi-rl-step200"],
}


def parse_gpu_count(hw: dict[str, Any] | None) -> tuple[str, int]:
    if not hw:
        return "unknown", 0
    acc = str(hw.get("accelerator") or "")
    m = re.match(r"([A-Za-z0-9]+)[xX](\d+)", acc)
    gpu_type = m.group(1) if m else acc
    per_task = int(m.group(2)) if m else 1
    task_count = int(hw.get("task_count") or 1)
    instances = int(hw.get("instances") or 1)
    return gpu_type, per_task * task_count * instances


def extract_record_gpu_hours(rec: dict[str, Any], rv: ReadView | None = None) -> dict[str, Any]:
    hw = rec.get("hardware") or {}
    gpu_type, total_gpus = parse_gpu_count(hw)
    timing = rec.get("timing") or {}
    wall_s: float | None = None
    timing_source = "none"
    if timing.get("wall_time_seconds") is not None:
        wall_s = float(timing["wall_time_seconds"])
        timing_source = "record.timing.wall_time_seconds"
    elif timing.get("started_at") and timing.get("finished_at"):
        t0 = datetime.fromisoformat(str(timing["started_at"]).replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(str(timing["finished_at"]).replace("Z", "+00:00"))
        wall_s = max(0.0, (t1 - t0).total_seconds())
        timing_source = "record.timing.span"
    elif rv is not None:
        # Fallback: compute wall-clock span across FineStore attempts timestamps if present
        ts_vals: list[float] = []
        for tbl in ("attempts", "rollouts", "samples"):
            try:
                for row in rv.iter_rows(tbl):
                    for k in ("started_at", "finished_at", "created_at", "updated_at", "timestamp", "started_at_ms", "finished_at_ms"):
                        v = row.get(k)
                        if v is None:
                            continue
                        if isinstance(v, (int, float)):
                            ts_vals.append(float(v) / 1000.0 if v > 1e12 else float(v))
                        elif isinstance(v, str) and "T" in v:
                            try:
                                ts_vals.append(datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp())
                            except ValueError:
                                pass
                if len(ts_vals) >= 2:
                    break
            except Exception:
                continue
        if len(ts_vals) >= 2:
            wall_s = max(0.0, max(ts_vals) - min(ts_vals))
            timing_source = "finestore.attempt_timestamp_span"
    gpu_hours = (wall_s * total_gpus / 3600.0) if (wall_s is not None and total_gpus > 0) else None
    return {
        "gpu_type": gpu_type,
        "total_gpus": total_gpus,
        "wall_seconds": round(wall_s, 1) if wall_s is not None else None,
        "gpu_hours": round(gpu_hours, 4) if gpu_hours is not None else None,
        "timing_source": timing_source,
        "record_keys": sorted(rec.keys()) if wall_s is None else None,
        "hardware_raw": hw if wall_s is None else None,
    }


def extract_record_headline(rec: dict[str, Any]) -> float | None:
    cm = rec.get("canonical_metrics") or {}
    for k in ("reward", "accuracy", "score", "pass_rate"):
        if k in cm and isinstance(cm[k], (int, float)):
            return float(cm[k])
    for v in cm.values():
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, dict) and isinstance(v.get("value"), (int, float)):
            return float(v["value"])
    return None


def read_per_item_scores(results_path: str) -> tuple[dict[str, Any], ReadView]:
    """Read per-task mean reward across trials from a FineStore eval results archive."""
    rv = ReadView(results_path)
    attempts = terminal_attempts(rv)
    samples = {(row["trial_id"], row["doc_id"]): row for row in logical_samples(rv)}
    by_task: dict[str, list[float]] = defaultdict(list)
    n_scored = 0
    n_unscored = 0
    for key, att in attempts.items():
        if att["outcome"] not in SCORED_OUTCOMES:
            n_unscored += 1
            continue
        skey = (f"{att['dataset']}/{att['trial']}/{att['retry']}", att["task_id"])
        sample = samples.get(skey)
        if sample is None:
            n_unscored += 1
            continue
        obs = dict(sample.get("metrics") or {})
        val = obs.get("reward")
        if val is None:
            val = (sample.get("grading") or {}).get("score")
        if val is None:
            for mk in ("accuracy", "score", "exact_match", "pass"):
                if mk in obs and obs[mk] is not None:
                    val = obs[mk]
                    break
        if val is None:
            n_unscored += 1
            continue
        task_key = str(att["source_row"])
        by_task[task_key].append(float(val))
        n_scored += 1

    item_means = {tk: float(np.mean(vs)) for tk, vs in sorted(by_task.items())}
    mean_pct = 100.0 * float(np.mean(list(item_means.values()))) if item_means else None
    se_pct = (
        100.0 * float(np.std(list(item_means.values()), ddof=1) / math.sqrt(len(item_means)))
        if len(item_means) > 1
        else None
    )
    trials_per_task = float(np.mean([len(vs) for vs in by_task.values()])) if by_task else 0.0
    return {
        "n_tasks": len(item_means),
        "n_scored_trials": n_scored,
        "n_unscored_trials": n_unscored,
        "trials_per_task": round(trials_per_task, 2),
        "mean_pct": round(mean_pct, 4) if mean_pct is not None else None,
        "unpaired_se_pct": round(se_pct, 4) if se_pct is not None else None,
        "item_means": item_means,
    }, rv


def pick_best_eval_dir(
    candidates: list[str],
    expected_pct: float | None,
) -> tuple[str, dict[str, Any], dict[str, Any], ReadView] | None:
    """Pick the succeeded full-coverage eval record matching expected_pct (if known) or latest created_at."""
    parsed: list[tuple[str, dict[str, Any], float | None, int]] = []
    for dname in candidates:
        base = prefix_join(EVALS_ROOT, dname)
        rp = StoragePath(prefix_join(base, "record.json"))
        if not rp.exists():
            continue
        try:
            rec = json.loads(rp.read_text())
        except Exception:
            continue
        if rec.get("status") != "succeeded":
            continue
        res_path = rec.get("results_path") or prefix_join(base, "results")
        if not StoragePath(prefix_join(res_path, "_archive.json")).exists():
            continue
        # Score coverage & match
        cov = rec.get("coverage") or {}
        n_scored = 0
        for cv in cov.values():
            if isinstance(cv, dict):
                n_scored += int(cv.get("n_scored") or 0)
        hl = extract_record_headline(rec)
        hl_pct = hl * 100.0 if (hl is not None and hl <= 1.0001) else hl
        parsed.append((dname, rec, hl_pct, n_scored))

    if not parsed:
        return None

    # Sort by: if expected_pct is known, closest to expected_pct (within 0.6pp preferred), then highest coverage, then latest created_at
    def _rank(item: tuple[str, dict[str, Any], float | None, int]):
        dname, rec, hl_pct, n_scored = item
        created = str(rec.get("created_at") or "")
        if expected_pct is not None and hl_pct is not None:
            diff = abs(hl_pct - expected_pct)
            return (0 if diff <= 0.6 else 1, diff, -n_scored, "" if created else "z")
        return (0, -n_scored, created)

    if expected_pct is not None:
        parsed.sort(key=_rank)
    else:
        parsed.sort(key=lambda x: (x[3], str(x[1].get("created_at") or "")), reverse=True)

    dname, rec, _, _ = parsed[0]
    res_path = rec.get("results_path") or prefix_join(prefix_join(EVALS_ROOT, dname), "results")
    item_data, rv = read_per_item_scores(res_path)
    return dname, rec, item_data, rv


def paired_agent6_bootstrap(
    ckpt_a_items: dict[str, dict[str, float]],
    ckpt_b_items: dict[str, dict[str, float]],
    *,
    n_boot: int = 10_000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compute paired Agent-6 macro delta, analytical paired SE, and 10k paired task-bootstrap SE/CI."""
    rng = np.random.default_rng(seed)
    per_bench: dict[str, Any] = {}
    boot_bench_deltas: list[np.ndarray] = []
    point_deltas: list[float] = []
    var_sum = 0.0
    unpaired_var_sum = 0.0

    for b in AG6_BENCHMARKS:
        ia = ckpt_a_items.get(b) or {}
        ib = ckpt_b_items.get(b) or {}
        common = sorted(set(ia.keys()) & set(ib.keys()))
        if len(common) < 2:
            per_bench[b] = {"n_common": len(common), "delta_pp": None, "paired_se_pp": None}
            continue
        va = np.array([ia[k] * 100.0 for k in common], dtype=np.float64)
        vb = np.array([ib[k] * 100.0 for k in common], dtype=np.float64)
        diff = vb - va
        delta = float(np.mean(diff))
        se_p = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
        se_u = float(math.sqrt(np.var(va, ddof=1) / len(va) + np.var(vb, ddof=1) / len(vb)))
        point_deltas.append(delta)
        var_sum += se_p**2
        unpaired_var_sum += se_u**2
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        b_del = np.mean(diff[idx], axis=1)
        boot_bench_deltas.append(b_del)
        lo, hi = np.percentile(b_del, [2.5, 97.5])
        per_bench[b] = {
            "n_common": len(common),
            "mean_a_pct": round(float(np.mean(va)), 3),
            "mean_b_pct": round(float(np.mean(vb)), 3),
            "delta_pp": round(delta, 4),
            "paired_se_pp": round(se_p, 4),
            "unpaired_se_pp": round(se_u, 4),
            "paired_z": round(delta / se_p, 3) if se_p > 1e-12 else None,
            "ci95_pp": [round(float(lo), 4), round(float(hi), 4)],
        }

    if len(point_deltas) != len(AG6_BENCHMARKS):
        return {"complete_6": False, "per_bench": per_bench}

    macro_delta = float(np.mean(point_deltas))
    macro_se_anal = math.sqrt(var_sum) / len(AG6_BENCHMARKS)
    macro_se_unpaired = math.sqrt(unpaired_var_sum) / len(AG6_BENCHMARKS)
    boot_macro = np.mean(np.stack(boot_bench_deltas, axis=0), axis=0)
    macro_se_boot = float(np.std(boot_macro, ddof=1))
    lo, hi = np.percentile(boot_macro, [2.5, 97.5])
    p_pos = float(np.mean(boot_macro > 0.0))
    return {
        "complete_6": True,
        "delta_ag6_pp": round(macro_delta, 4),
        "paired_se_pp": round(macro_se_anal, 4),
        "paired_se_boot_pp": round(macro_se_boot, 4),
        "unpaired_se_pp": round(macro_se_unpaired, 4),
        "variance_reduction": round(macro_se_unpaired / macro_se_anal, 3) if macro_se_anal > 1e-12 else None,
        "paired_z": round(macro_delta / macro_se_anal, 3) if macro_se_anal > 1e-12 else None,
        "ci95_pp": [round(float(lo), 4), round(float(hi), 4)],
        "p_b_gt_a": round(p_pos, 4),
        "mdd_80pct_pp": round(2.8016 * macro_se_anal, 4),
        "per_bench": per_bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-s3",
        default="s3://marin-rno2a/marin/users/benfeuer/agentic-macro-bpb/v4/december_eval_paired.json",
    )
    parser.add_argument("--emit-b64-gz", action="store_true")
    args = parser.parse_args()

    configure_coreweave_s3()
    dec = json.loads(DEC_JSON.read_text())
    dec_by_id = {c["id"]: c for c in dec["checkpoints"]}
    prereg = json.loads(PREREG_JSON.read_text())

    logger.info("Listing %s...", EVALS_ROOT)
    all_dirs = [str(p).rstrip("/").split("/")[-1] for p in StoragePath(EVALS_ROOT).ls()]
    dec_dirs = [d for d in all_dirs if d.startswith("policy-marin-2026-12-10-")]
    logger.info("Found %d policy-marin-2026-12-10-* dirs", len(dec_dirs))

    ckpt_records: dict[str, Any] = {}
    ckpt_items: dict[str, dict[str, dict[str, float]]] = {}

    for cid, tokens in CHECKPOINT_EVAL_TOKENS.items():
        expected_scores = (dec_by_id.get(cid) or {}).get("scores") or {}
        ckpt_items[cid] = {}
        bench_meta: dict[str, Any] = {}
        total_gpu_hr = 0.0
        gpu_types: set[str] = set()
        n_with_gpu_hr = 0

        for b in AG6_BENCHMARKS:
            cands = []
            for d in dec_dirs:
                for tok in tokens:
                    prefix = f"policy-marin-2026-12-10-{tok}-{b}-"
                    if d.startswith(prefix):
                        cands.append(d)
            exp = expected_scores.get(b)
            picked = pick_best_eval_dir(cands, exp)
            if picked is None:
                logger.warning("MISSING eval for %s / %s (cands=%d)", cid, b, len(cands))
                continue
            dname, rec, idata, rv = picked
            cost = extract_record_gpu_hours(rec, rv)
            if cost["gpu_hours"] is not None:
                total_gpu_hr += cost["gpu_hours"]
                n_with_gpu_hr += 1
            if cost["gpu_type"]:
                gpu_types.add(cost["gpu_type"])
            ckpt_items[cid][b] = idata["item_means"]
            bench_meta[b] = {
                "dir": dname,
                "n_tasks": idata["n_tasks"],
                "n_scored_trials": idata["n_scored_trials"],
                "n_unscored_trials": idata["n_unscored_trials"],
                "trials_per_task": idata["trials_per_task"],
                "mean_pct": idata["mean_pct"],
                "unpaired_se_pct": idata["unpaired_se_pct"],
                "expected_pct": exp,
                "cost": cost,
                "jobs": rec.get("jobs"),
                "hardware": rec.get("hardware"),
            }

        ag6_vals = [bench_meta[b]["mean_pct"] for b in AG6_BENCHMARKS if b in bench_meta and bench_meta[b]["mean_pct"] is not None]
        ag6_mean = round(float(np.mean(ag6_vals)), 4) if len(ag6_vals) == len(AG6_BENCHMARKS) else None
        ckpt_records[cid] = {
            "id": cid,
            "n_benchmarks_found": len(bench_meta),
            "agent_6_mean_pct": ag6_mean,
            "total_agent6_gpu_hours": round(total_gpu_hr, 3) if n_with_gpu_hr == len(AG6_BENCHMARKS) else None,
            "n_benchmarks_with_timing": n_with_gpu_hr,
            "gpu_types": sorted(gpu_types),
            "benchmarks": bench_meta,
        }
        logger.info(
            "  %-22s: %d/6 benches, Ag6=%s, timing=%d/6 (%.2f %s-hr)",
            cid,
            len(bench_meta),
            ag6_mean,
            n_with_gpu_hr,
            total_gpu_hr,
            "/".join(sorted(gpu_types)),
        )

    # Compute exact paired Agent-6 stats for all pre-registered pairs
    pair_groups = prereg["primary_adjacent_and_close_pairs"]
    paired_results: dict[str, list[dict[str, Any]]] = {}
    for gname, pairs in pair_groups.items():
        if gname == "snowball_null_control":
            continue
        rows = []
        for a, b in pairs:
            if a in ckpt_items and b in ckpt_items:
                res = paired_agent6_bootstrap(ckpt_items[a], ckpt_items[b])
                rows.append({"a": a, "b": b, **res})
        paired_results[gname] = rows

    out_doc = {
        "version": "v4_december_eval_paired",
        "evals_root": EVALS_ROOT,
        "benchmarks": list(AG6_BENCHMARKS),
        "checkpoints": ckpt_records,
        "paired_agent6": paired_results,
    }
    StoragePath(args.out_s3).write_text(json.dumps(out_doc, indent=2))
    logger.info("Wrote %s", args.out_s3)

    if args.emit_b64_gz:
        blob = base64.b64encode(gzip.compress(json.dumps(out_doc).encode("utf-8"))).decode("ascii")
        print("<<<DEC_EVAL_PAIRED_GZ_B64_START>>>")
        for i in range(0, len(blob), 1200):
            print(blob[i : i + 1200])
        print("<<<DEC_EVAL_PAIRED_GZ_B64_END>>>")


if __name__ == "__main__":
    main()
