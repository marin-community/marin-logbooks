# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region cw-us-east-02a verification of Arm D MXFP8+DSpark 23-family mean and full
marin-2026-12-10 baseline ranking (COORD-1110).

Scans all `policy-marin-2026-12-10-*` runs under `s3://marin-us-east-02a/marin/evals/`,
verifies live Arm D MXFP8+DSpark scores (including interim/retry tb2, swebench-science,
ot-tblite directly from FineStore), and ranks Arm D against every canonical December-policy
baseline on the exact 23-family set with equal weights (23-family, chat-17, agent-6 means).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.eval_measurements import measurement_from_record
from evalrecords.metric_selection import declared_metric
from evalrecords.records import EvalRunRecord
from evalrecords.rollout_results import (
    RUN_OBJECT,
    SCORED_OUTCOMES,
    logical_samples,
    metric_trial_reduction,
    summarize_trials,
    terminal_attempts,
    upgraded_protocol,
)
from finestore.reader import ReadView
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, SelectionStatus
from taskcompendium.evaluation.spec import EvaluationProtocol, SummaryKind

DOCS_MODELS_14 = frozenset({
    "beam-1.0-501b-a23b-nvfp4",
    "command-a-plus-05-2026-bf16",
    "deepseek-v4.1-flash-1017",
    "gemma-4-31b-it",
    "glm-5.3-flash",
    "granite-4.2-30b",
    "inkling-2-small",
    "k2-horizon-375b-a23b",
    "marin-snowball-67b-a2b-v0.1",
    "mistral-large-4-1t-a52b",
    "muse-glimmer-30b",
    "nvidia-nemotron-3.5-super-vl-120b-a12b-bf16",
    "qwen3.8-27b",
    "trinity-large-thinking",
})
MOCHI_PRIORITY_MODELS = frozenset({
    "mochi-sft2-step404731",
    "mochi-sft-step400407",
    "mochi-sft-step400407-big-mochi-rl-step200",
    "mochi-sft-step400407-big-mochi-rl-step150",
    "mochi-sft-step400407-big-mochi-rl-step105",
    "mochi-sft2-step404731-mxfp8",
    "mochi-sft2-step404731-loopfix-armd-mxfp8",
})
PRIORITY_SLUGS = DOCS_MODELS_14 | MOCHI_PRIORITY_MODELS

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
DEFAULT_OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/coord_1110_dec2026_ranking.json"

CHAT_17 = [
    "gpqa-diamond",
    "arc-agi-2",
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "genomeqa",
    "physics-verified",
    "pdbthink",
    "frontierscience-olympiad",
    "frontierscience-research",
    "ifbench",
    "livecodebench",
    "mrcr",
    "longbench-v2",
    "multichallenge",
    "supergpqa-2500",
]
AGENT_6 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
]
FAMILIES_23 = CHAT_17 + AGENT_6
FAMILIES_BY_LEN = sorted(FAMILIES_23, key=len, reverse=True)

# Canonical fallback primary metric names if metadata is missing
FALLBACK_PRIMARY_METRICS = {
    "gpqa-diamond": "accuracy",
    "arc-agi-2": "accuracy",
    "simpleqa-verified": "accuracy",
    "facts-grounding-v2": "factuality",
    "imo-answerbench": "accuracy",
    "imo-proofbench": "score",
    "genomeqa": "genomeqa_macro",
    "physics-verified": "accuracy",
    "pdbthink": "macro_accuracy",
    "frontierscience-olympiad": "pass_rate",
    "frontierscience-research": "pass_rate",
    "ifbench": "strict_prompt_accuracy",
    "livecodebench": "accuracy",
    "mrcr": "accuracy",
    "longbench-v2": "accuracy",
    "multichallenge": "accuracy",
    "supergpqa-2500": "accuracy",
    "tb2": "reward",
    "ds-1000": "reward",
    "ot-tblite": "reward",
    "swebench-multilingual": "reward",
    "swebench-pro-hard": "reward",
    "swebench-science": "reward",
}

HASH_TAIL_RE = re.compile(r"-[0-9a-f]{32}-[0-9a-f]{12}-a(\d+)$")


def _parse_dir_name(name: str) -> tuple[str, str, str, int] | None:
    """Return (protocol, model_slug, family, attempt_num) or None."""
    if name.startswith("policy-marin-2026-12-10-tool7200-"):
        protocol = "tool7200"
        rest = name[len("policy-marin-2026-12-10-tool7200-") :]
    elif name.startswith("policy-marin-2026-12-10-"):
        protocol = "standard"
        rest = name[len("policy-marin-2026-12-10-") :]
    else:
        return None

    m_tail = HASH_TAIL_RE.search(rest)
    if m_tail:
        attempt_num = int(m_tail.group(1))
        body = rest[: m_tail.start()]
    else:
        attempt_num = 0
        body = rest

    for fam in FAMILIES_BY_LEN:
        suffix = f"-{fam}"
        if body.endswith(suffix):
            model_slug = body[: -len(suffix)]
            if model_slug:
                return protocol, model_slug, fam, attempt_num
    return None


def _extract_primary_from_record_dict(rec: dict[str, Any], fam: str) -> tuple[float | None, str | None, dict[str, Any]]:
    """Fallback extractor from raw record.json dict if EvalRunRecord validation fails."""
    ev = rec.get("evaluation") or rec.get("eval") or {}
    tasks = ev.get("tasks") or []
    metrics = rec.get("metrics") or {}
    canon = rec.get("canonical_metrics") or {}
    cov_map = rec.get("coverage") or {}

    for t in tasks:
        if not isinstance(t, dict):
            continue
        bench = t.get("benchmark") or t.get("metadata") or {}
        pm = bench.get("primary_metric") if isinstance(bench, dict) else None
        if pm:
            for src in (canon, metrics):
                if not isinstance(src, dict):
                    continue
                for tname, mdict in src.items():
                    if isinstance(mdict, dict) and pm in mdict and mdict[pm] is not None:
                        return float(mdict[pm]), str(pm), cov_map.get(tname) or {}

    pm_guess = FALLBACK_PRIMARY_METRICS.get(fam)
    for src in (canon, metrics):
        if not isinstance(src, dict):
            continue
        for tname, mdict in src.items():
            if not isinstance(mdict, dict) or not mdict:
                continue
            if pm_guess and pm_guess in mdict and mdict[pm_guess] is not None:
                return float(mdict[pm_guess]), pm_guess, cov_map.get(tname) or {}
            picked = declared_metric(mdict, None)
            if picked is not None:
                return float(picked[1]), str(picked[0]), cov_map.get(tname) or {}
    return None, None, {}


def _score_from_finestore(run_url: str, results_url: str | None = None) -> dict[str, Any]:
    """Compute exact primary score and coverage from FineStore using column projection (no trace/prompt I/O)."""
    res_url = results_url or f"{run_url}/results"
    reader = ReadView(res_url)
    payload = reader.read_blob(RUN_OBJECT)
    if payload is None:
        raise ValueError("missing run.json blob")
    run = json.loads(payload)
    protocols = {
        entry["dataset"]: EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"]))
        for entry in run["datasets"]
    }
    attempts = terminal_attempts(
        reader, columns=("dataset", "source_row", "task_id", "trial", "retry", "phase", "outcome")
    )
    samples = {
        (row["trial_id"], row["doc_id"]): row
        for row in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading"))
    }
    selected: dict[str, set[str]] = defaultdict(set)
    try:
        for row in reader.iter_rows(SELECTIONS_TABLE, columns=("dataset", "source_row", "status")):
            if row["status"] == SelectionStatus.SELECTED:
                selected[row["dataset"]].add(row["source_row"])
    except Exception:
        pass

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in run["datasets"]:
        groups[protocols[entry["dataset"]].benchmark].append(entry)
    if not groups:
        raise ValueError("no dataset groups in run.json")

    vals: list[float] = []
    pms: set[str] = set()
    total_scored = 0
    total_attempted = 0
    total_benchmark = 0
    for _bname, entries in groups.items():
        protocol = protocols[entries[0]["dataset"]]
        pm = str(protocol.primary_metric)
        pms.add(pm)
        datasets = {e["dataset"] for e in entries}
        reduction = metric_trial_reduction(protocol, pm)
        observations: list[tuple[str, float, float]] = []
        scored = 0
        for attempt in attempts.values():
            if attempt["dataset"] not in datasets or attempt["outcome"] not in SCORED_OUTCOMES:
                continue
            sample = samples.get((f"{attempt['dataset']}/{attempt['trial']}/{attempt['retry']}", attempt["task_id"]))
            if sample is None:
                continue
            observed = dict(sample["metrics"] or {})
            if pm not in observed:
                sc = (sample["grading"] or {}).get("score")
                if sc is None:
                    continue
                observed[pm] = sc
            val_item = observed.get(pm)
            if val_item is None or not math.isfinite(val_item):
                continue
            scored += 1
            weight = 1.0
            if protocol.summary is SummaryKind.WEIGHTED_MEAN:
                detail_raw = (sample["grading"] or {}).get("detail")
                if detail_raw:
                    grade = json.loads(detail_raw) if isinstance(detail_raw, str) else detail_raw
                    weights = (grade.get("detail") or {}).get("metric_weights", {}) if isinstance(grade, dict) else {}
                    weight = float(weights.get(pm, 1.0))
            observations.append((f"{attempt['dataset']}:{attempt['source_row']}", float(val_item), weight))
        reduced = summarize_trials(observations, *reduction)
        if reduced is None:
            raise ValueError(f"no observations for {pm}")
        vals.append(float(reduced[0]))
        total_scored += scored
        total_attempted += sum(len(selected[e["dataset"]]) * protocol.trials.count for e in entries)
        total_benchmark += sum(e["manifest"]["rows"] * protocol.trials.count for e in entries)

    return {
        "score": sum(vals) / len(vals),
        "primary_metric": next(iter(pms)) if len(pms) == 1 else "mean",
        "n_scored": total_scored,
        "n_attempted": total_attempted or None,
        "n_benchmark": total_benchmark or None,
    }


def _read_one_run(args: tuple[str, str, str, str, int]) -> dict[str, Any]:
    run_url, protocol, model_slug, fam, attempt_num = args
    fs, rec_path = fs_factory.url_to_fs(f"{run_url}/record.json")
    has_rec = fs.exists(rec_path)
    out: dict[str, Any] = {
        "run_url": run_url,
        "protocol": protocol,
        "model_slug": model_slug,
        "family": fam,
        "attempt_num": attempt_num,
        "has_record": has_rec,
        "status": "no_record",
        "score": None,
        "primary_metric": None,
        "n_scored": None,
        "n_attempted": None,
        "n_benchmark": None,
        "created_at": "",
        "model_name": None,
        "results_path": None,
        "is_capped": False,
        "source": None,
    }
    if has_rec:
        try:
            with fs.open(rec_path, "rb") as f:
                raw_bytes = f.read()
            rec = json.loads(raw_bytes.decode("utf-8"))
            out["status"] = str(rec.get("status", "unknown"))
            out["created_at"] = str(rec.get("created_at", ""))
            mref = rec.get("model") or {}
            out["model_name"] = mref.get("name")
            rp = rec.get("results_path")
            if isinstance(rp, str) and rp:
                out["results_path"] = rp
            ev = rec.get("evaluation") or {}
            cur = ev.get("curated") or {}
            settings = cur.get("settings") or {}
            if settings.get("source_limit") is not None or settings.get("source_rows"):
                out["is_capped"] = True
            # Check if record.json already carries canonical metrics (non-curated)
            try:
                rec_obj = EvalRunRecord.model_validate(rec)
                m = measurement_from_record(rec_obj)
                if m is not None:
                    out["score"] = float(m.value)
                    out["primary_metric"] = str(m.metric)
                    out["n_scored"] = m.coverage.n_scored
                    out["n_attempted"] = m.coverage.n_attempted
                    out["n_benchmark"] = m.coverage.n_benchmark
                    out["source"] = "evalrecords"
            except Exception as val_exc:
                out["evalrecords_err"] = f"{type(val_exc).__name__}: {str(val_exc)[:160]}"
            if out["score"] is None:
                score, pm, cov = _extract_primary_from_record_dict(rec, fam)
                if score is not None:
                    out["score"] = score
                    out["primary_metric"] = pm
                    if isinstance(cov, dict) and cov:
                        out["n_scored"] = cov.get("n_scored")
                        out["n_attempted"] = cov.get("n_attempted")
                        out["n_benchmark"] = cov.get("n_benchmark")
                    out["source"] = "record_fallback"
        except Exception as exc:
            out["status"] = f"record_parse_err:{type(exc).__name__}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evals-root", default=EVALS_ROOT_02A)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    t0 = time.monotonic()
    fs, base = fs_factory.url_to_fs(args.evals_root.rstrip("/"))
    entries = fs.ls(base, detail=False)

    tasks: list[tuple[str, str, str, str, int]] = []
    unmatched_dec: list[str] = []
    for entry in entries:
        name = entry.rstrip("/").split("/")[-1]
        if not name.startswith("policy-marin-2026-12-10-"):
            continue
        parsed = _parse_dir_name(name)
        if parsed is None:
            unmatched_dec.append(name)
            continue
        protocol, model_slug, fam, attempt_num = parsed
        if model_slug not in PRIORITY_SLUGS:
            continue
        tasks.append((f"{args.evals_root.rstrip('/')}/{name}", protocol, model_slug, fam, attempt_num))

    print(f"Found {len(tasks)} priority policy-marin-2026-12-10-* runs ({len(unmatched_dec)} unmatched names)", flush=True)

    with ThreadPoolExecutor(max_workers=32) as pool:
        rows = list(pool.map(_read_one_run, tasks))
    n_scored_rows = sum(1 for r in rows if r["score"] is not None)
    n_has_rec = sum(1 for r in rows if r["has_record"])
    n_val_errs = sum(1 for r in rows if r.get("evalrecords_err"))
    print(
        f"Read {len(rows)} probes in {time.monotonic()-t0:.1f}s "
        f"(has_record={n_has_rec}, scored={n_scored_rows}, evalrecords_err={n_val_errs})",
        flush=True,
    )
    sample_errs = [r for r in rows if r.get("evalrecords_err")][:3]
    for se in sample_errs:
        print(f"  sample evalrecords_err: {se['run_url'].split('/')[-1]} -> {se['evalrecords_err']}", flush=True)
    sample_dbg = [r for r in rows if r.get("debug_keys")][:3]
    for sd in sample_dbg:
        print(f"  sample succ_no_score: {sd['run_url'].split('/')[-1]} -> {sd['debug_keys']}", flush=True)

    # Group by (protocol, model_slug) -> fam -> list[row]
    by_model: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model[(r["protocol"], r["model_slug"])][r["family"]].append(r)

    # Curated policy-marin-2026-12-10 runs store scores in FineStore results/ (not inline in record.json).
    # For all priority models (docs/evaluations/models + Mochi/Snowball/Arm D) AND any model with >=18 families,
    # score the best candidate run(s) per (model, family) directly from FineStore in parallel!
    armd_key = ("tool7200", "mochi-sft2-step404731-loopfix-armd-mxfp8")
    armd_all_candidates: dict[str, list[dict[str, Any]]] = {}

    fs_targets: list[tuple[tuple[str, str], str, list[dict[str, Any]]]] = []
    for mkey, fam_map in sorted(by_model.items()):
        for fam, cand_list in sorted(fam_map.items()):
            fs_targets.append((mkey, fam, cand_list))

    print(
        f"Scoring {len(fs_targets)} (model, family) cells across "
        f"{len({t[0] for t in fs_targets})} priority models from FineStore (column-projected)...",
        flush=True,
    )

    def _score_cell(item: tuple[tuple[str, str], str, list[dict[str, Any]]]) -> tuple[tuple[str, str], str, list[dict[str, Any]]]:
        mkey, fam, cand_list = item
        is_armd = mkey == armd_key

        def _cand_order(c: dict[str, Any]) -> tuple[int, int, str, int, str]:
            is_succ = 1 if c["status"] == "succeeded" else 0
            uncapped = 0 if c.get("is_capped") else 1
            return (is_succ, uncapped, c["created_at"], c["attempt_num"], c["run_url"])

        ordered = sorted(cand_list, key=_cand_order, reverse=True)
        has_succ = any(c["status"] == "succeeded" and not c.get("is_capped") for c in ordered)
        scored_any_succ = False
        out_list: list[dict[str, Any]] = []
        for c in ordered:
            c_copy = dict(c)
            need_fs = False
            if is_armd:
                need_fs = True
            elif c_copy["score"] is None:
                if has_succ:
                    # Only score the newest uncapped succeeded run (fallback to next if it errors)
                    if c_copy["status"] == "succeeded" and not c_copy.get("is_capped") and not scored_any_succ:
                        need_fs = True
                else:
                    # No uncapped succeeded run: inspect up to top 2 non-succeeded candidates
                    if len([x for x in out_list if x.get("finestore") or x.get("finestore_err")]) < 2:
                        need_fs = True

            if need_fs:
                rp = c_copy.get("results_path")
                res_url = rp if (isinstance(rp, str) and rp.startswith("s3://marin-us-east-02a/")) else f"{c_copy['run_url']}/results"
                fs_res, res_p = fs_factory.url_to_fs(res_url)
                if fs_res.exists(res_p):
                    try:
                        fs_info = _score_from_finestore(c_copy["run_url"], res_url)
                        c_copy["finestore"] = fs_info
                        if c_copy["score"] is None:
                            c_copy["score"] = fs_info["score"]
                            c_copy["primary_metric"] = fs_info["primary_metric"]
                            c_copy["n_scored"] = fs_info["n_scored"]
                            c_copy["n_attempted"] = fs_info["n_attempted"]
                            c_copy["n_benchmark"] = fs_info["n_benchmark"]
                            c_copy["source"] = "finestore_live"
                        if c_copy["status"] == "succeeded" and not c_copy.get("is_capped"):
                            scored_any_succ = True
                    except Exception as exc:
                        c_copy["finestore_err"] = f"{type(exc).__name__}: {str(exc)[:180]}"
            out_list.append(c_copy)
        return mkey, fam, out_list

    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_score_cell, item) for item in fs_targets]
        done_n = 0
        for fut in as_completed(futs):
            mkey, fam, enriched = fut.result()
            by_model[mkey][fam] = enriched
            if mkey == armd_key:
                armd_all_candidates[fam] = enriched
            done_n += 1
            if done_n % 50 == 0 or done_n == len(futs):
                print(f"  FineStore progress: {done_n}/{len(futs)} cells ({time.monotonic()-t0:.1f}s)", flush=True)

    print(f"Finished FineStore scoring in {time.monotonic()-t0:.1f}s", flush=True)

    # Select best record per (model, family) and compute means
    leaderboard: list[dict[str, Any]] = []
    all_models_summary: list[dict[str, Any]] = []
    for (protocol, model_slug), fam_map in sorted(by_model.items()):
        selected: dict[str, dict[str, Any]] = {}
        model_names = set()
        for fam in FAMILIES_23:
            cands = fam_map.get(fam, [])
            if not cands:
                continue
            def _rank(c: dict[str, Any]) -> tuple[int, int, int, str, int, int]:
                is_succ = 1 if c["status"] == "succeeded" else 0
                has_score = 1 if c["score"] is not None else 0
                ns = int(c["n_scored"] or 0)
                nb = int(c["n_benchmark"] or 0)
                if is_succ:
                    is_full = 1 if (nb == 0 or ns >= nb) else 0
                    return (1, has_score, is_full, c["created_at"], ns, c["attempt_num"])
                return (0, has_score, ns, c["created_at"], ns, c["attempt_num"])
            best = max(cands, key=_rank)
            if best["score"] is not None:
                selected[fam] = best
                if best.get("model_name"):
                    model_names.add(best["model_name"])

        n_cov = len(selected)
        n_succ = sum(1 for v in selected.values() if v["status"] == "succeeded")
        n_chat = sum(1 for f in CHAT_17 if f in selected)
        n_agent = sum(1 for f in AGENT_6 if f in selected)
        chat_mean = sum(selected[f]["score"] for f in CHAT_17 if f in selected) / n_chat if n_chat else None
        agent_mean = sum(selected[f]["score"] for f in AGENT_6 if f in selected) / n_agent if n_agent else None
        all_mean = sum(selected[f]["score"] for f in FAMILIES_23 if f in selected) / n_cov if n_cov else None

        missing = [f for f in FAMILIES_23 if f not in selected]
        non_succ = {
            f: {"status": selected[f]["status"], "n_scored": selected[f]["n_scored"], "n_attempted": selected[f]["n_attempted"], "score": round(selected[f]["score"], 5), "source": selected[f]["source"]}
            for f in FAMILIES_23
            if f in selected and selected[f]["status"] != "succeeded"
        }
        entry = {
            "protocol": protocol,
            "model_slug": model_slug,
            "model_names": sorted(model_names),
            "n_families": n_cov,
            "n_succeeded": n_succ,
            "n_chat": n_chat,
            "n_agent": n_agent,
            "mean_23_pct": round(all_mean * 100.0, 4) if all_mean is not None else None,
            "mean_chat17_pct": round(chat_mean * 100.0, 4) if chat_mean is not None else None,
            "mean_agent6_pct": round(agent_mean * 100.0, 4) if agent_mean is not None else None,
            "missing_families": missing,
            "non_succeeded_families": non_succ,
            "per_family_pct": {f: round(selected[f]["score"] * 100.0, 4) for f in FAMILIES_23 if f in selected},
            "per_family_meta": {
                f: {
                    "status": selected[f]["status"],
                    "n_scored": selected[f]["n_scored"],
                    "n_attempted": selected[f]["n_attempted"],
                    "n_benchmark": selected[f]["n_benchmark"],
                    "primary_metric": selected[f]["primary_metric"],
                    "source": selected[f]["source"],
                    "run_id": selected[f]["run_url"].split("/")[-1],
                }
                for f in FAMILIES_23
                if f in selected
            },
        }
        all_models_summary.append({
            "protocol": protocol,
            "model_slug": model_slug,
            "n_families": n_cov,
            "n_succeeded": n_succ,
            "mean_23_pct": entry["mean_23_pct"],
            "mean_chat17_pct": entry["mean_chat17_pct"],
            "mean_agent6_pct": entry["mean_agent6_pct"],
        })
        if n_cov >= 15:
            leaderboard.append(entry)

    leaderboard.sort(key=lambda x: (x["n_families"] == 23, x["mean_23_pct"] or -1.0), reverse=True)

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_total_dirs_scanned": len(tasks),
        "unmatched_sample": unmatched_dec[:30],
        "all_models_index": all_models_summary,
        "leaderboard_ge15": leaderboard,
        "armd_all_candidates": armd_all_candidates,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "coord_1110_dec2026_ranking.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    print("COORD1110_BEGIN", flush=True)
    print(json.dumps({
        "elapsed_sec": report["elapsed_sec"],
        "n_total_dirs_scanned": report["n_total_dirs_scanned"],
        "all_models_index": all_models_summary,
        "armd_all_candidates": armd_all_candidates,
    }, separators=(",", ":")), flush=True)
    for row in leaderboard:
        print(f"COORD1110_MODEL {json.dumps(row, separators=(',', ':'))}", flush=True)
    print("COORD1110_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
