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
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, benchmark_scores, terminal_attempts
from finestore.reader import ReadView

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
    """Extract canonical primary score, metric name, and coverage dict from raw record.json."""
    ev = rec.get("eval") or {}
    tasks = ev.get("tasks") or []
    metrics = rec.get("metrics") or {}
    canon = rec.get("canonical_metrics") or {}
    cov_map = rec.get("coverage") or {}

    # Identify best task & primary metric from metadata
    best_score: float | None = None
    best_metric: str | None = None
    best_cov: dict[str, Any] = {}

    for t in tasks:
        if not isinstance(t, dict):
            continue
        tname = t.get("name")
        meta = t.get("metadata") or {}
        pm = meta.get("primary_metric")
        if tname and pm:
            cdict = canon.get(tname) or {}
            mdict = metrics.get(tname) or {}
            val = cdict.get(pm)
            if val is None:
                val = mdict.get(pm)
            if val is not None:
                best_score = float(val)
                best_metric = str(pm)
                best_cov = cov_map.get(tname) or {}
                return best_score, best_metric, best_cov

    # Fallback: scan canonical_metrics then metrics
    pm_guess = FALLBACK_PRIMARY_METRICS.get(fam)
    for src in (canon, metrics):
        if not isinstance(src, dict):
            continue
        for tname, mdict in src.items():
            if not isinstance(mdict, dict) or not mdict:
                continue
            if pm_guess and pm_guess in mdict:
                return float(mdict[pm_guess]), pm_guess, cov_map.get(tname) or {}
            # Try common metric names
            for k in ("accuracy", "pass_rate", "reward", "score", "factuality", "macro_accuracy", "strict_prompt_accuracy", "genomeqa_macro"):
                if k in mdict:
                    return float(mdict[k]), k, cov_map.get(tname) or {}
    return best_score, best_metric, best_cov


def _score_from_finestore(run_url: str) -> dict[str, Any]:
    """Compute exact primary score and coverage directly from FineStore results/."""
    res_url = f"{run_url}/results"
    reader = ReadView(res_url)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=False)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    pm = str(bench_score.protocol.primary_metric)
    val = float(bench_score.metrics.get(pm, 0.0))
    n_total = len(attempts)
    n_scored = sum(1 for a in attempts.values() if a.get("outcome") in SCORED_OUTCOMES)
    return {
        "score": val,
        "primary_metric": pm,
        "n_scored": n_scored,
        "n_attempted": n_total,
        "n_benchmark": getattr(bench_score.coverage, "n_benchmark", None),
        "coverage_n_scored": int(bench_score.coverage.n_scored),
        "coverage_n_attempted": getattr(bench_score.coverage, "n_attempted", None),
        "metrics_all": {k: round(float(v), 6) for k, v in bench_score.metrics.items() if isinstance(v, (int, float))},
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
        "source": None,
    }
    if has_rec:
        try:
            with fs.open(rec_path, "rb") as f:
                rec = json.loads(f.read().decode("utf-8"))
            out["status"] = str(rec.get("status", "unknown"))
            out["created_at"] = str(rec.get("created_at", ""))
            mref = rec.get("model") or {}
            out["model_name"] = mref.get("name")
            score, pm, cov = _extract_primary_from_record_dict(rec, fam)
            out["score"] = score
            out["primary_metric"] = pm
            if isinstance(cov, dict) and cov:
                out["n_scored"] = cov.get("n_scored")
                out["n_attempted"] = cov.get("n_attempted")
                out["n_benchmark"] = cov.get("n_benchmark")
            if score is not None:
                out["source"] = "record.json"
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
        tasks.append((f"{args.evals_root.rstrip('/')}/{name}", protocol, model_slug, fam, attempt_num))

    print(f"Found {len(tasks)} policy-marin-2026-12-10-* runs ({len(unmatched_dec)} unmatched names)", flush=True)

    with ThreadPoolExecutor(max_workers=24) as pool:
        rows = list(pool.map(_read_one_run, tasks))

    # Group by (protocol, model_slug) -> fam -> list[row]
    by_model: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model[(r["protocol"], r["model_slug"])][r["family"]].append(r)

    # Always scan FineStore directly for Arm D runs missing record.json or incomplete (plus all Arm D agent runs for verification)
    armd_key = ("tool7200", "mochi-sft2-step404731-loopfix-armd-mxfp8")
    armd_all_candidates: dict[str, list[dict[str, Any]]] = {}
    if armd_key in by_model:
        for fam, cand_list in sorted(by_model[armd_key].items()):
            enriched: list[dict[str, Any]] = []
            for r in cand_list:
                r_copy = dict(r)
                if r_copy["score"] is None or fam in AGENT_6 or r_copy["status"] != "succeeded":
                    fs_res, res_p = fs_factory.url_to_fs(f"{r_copy['run_url']}/results")
                    if fs_res.exists(res_p):
                        try:
                            fs_info = _score_from_finestore(r_copy["run_url"])
                            r_copy["finestore"] = fs_info
                            if r_copy["score"] is None:
                                r_copy["score"] = fs_info["score"]
                                r_copy["primary_metric"] = fs_info["primary_metric"]
                                r_copy["n_scored"] = fs_info["n_scored"]
                                r_copy["n_attempted"] = fs_info["n_attempted"]
                                r_copy["n_benchmark"] = fs_info["n_benchmark"]
                                r_copy["source"] = "finestore_live"
                        except Exception as exc:
                            r_copy["finestore_err"] = f"{type(exc).__name__}: {exc}"
                enriched.append(r_copy)
            by_model[armd_key][fam] = enriched
            armd_all_candidates[fam] = enriched

    # For any other model with >=15 families, if a family has no record.json score yet, check FineStore too
    for mkey, fam_map in sorted(by_model.items()):
        if mkey == armd_key or len(fam_map) < 15:
            continue
        for fam, cand_list in fam_map.items():
            if any(c["score"] is not None and c["status"] == "succeeded" for c in cand_list):
                continue
            for c in cand_list:
                if c["score"] is None:
                    fs_res, res_p = fs_factory.url_to_fs(f"{c['run_url']}/results")
                    if fs_res.exists(res_p):
                        try:
                            fs_info = _score_from_finestore(c["run_url"])
                            c["score"] = fs_info["score"]
                            c["primary_metric"] = fs_info["primary_metric"]
                            c["n_scored"] = fs_info["n_scored"]
                            c["n_attempted"] = fs_info["n_attempted"]
                            c["n_benchmark"] = fs_info["n_benchmark"]
                            c["source"] = "finestore_live"
                        except Exception:
                            pass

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
            def _rank(c: dict[str, Any]) -> tuple[int, int, int, int, str]:
                is_succ = 1 if c["status"] == "succeeded" else 0
                has_score = 1 if c["score"] is not None else 0
                ns = int(c["n_scored"] or 0)
                return (is_succ, has_score, ns, c["attempt_num"], c["created_at"])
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
