# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Clean, deduplicate, and classify the harvested cw-us-east-02a Snowball eval records.

Runs in-region on cw-us-east-02a against cw_evals_harvest.json, inspects actual metric
and coverage schemas (rejecting infrastructure errors, never counting them as 0),
joins with infra/marina/apps/snowball_family_tree/graph-data.json, and emits a clean
cohort catalog + gap analysis for COORD-0755.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any

from rigging.filesystem.factory import open_url
from rigging.filesystem.s3_compat import configure_coreweave_s3
from scipy.stats import kendalltau, spearmanr

METRIC_PRIORITY = (
    "accuracy",
    "accuracy_avg",
    "acc,none",
    "pass_at_1",
    "pass@1",
    "mean_reward",
    "reward",
    "exact_match",
    "score",
    "resolved_rate",
    "pass_rate",
    "micro_accuracy",
    "macro_accuracy",
    "bfcl_accuracy",
)


def extract_metric_and_cov(rec: dict[str, Any]) -> tuple[float | None, str | None, dict[str, Any]]:
    """Return (primary_score, metric_key, merged_coverage_summary) for a record."""
    cov_map = rec.get("coverage") or {}
    # Aggregate coverage across tasks
    n_bench = 0
    n_att = 0
    n_scored = 0
    n_unans = 0
    n_err = 0
    has_cov = False
    for _, c in cov_map.items():
        if not isinstance(c, dict):
            continue
        has_cov = True
        if c.get("n_benchmark") is not None:
            n_bench += int(c["n_benchmark"])
        if c.get("n_attempted") is not None:
            n_att += int(c["n_attempted"])
        if c.get("n_scored") is not None:
            n_scored += int(c["n_scored"])
        if c.get("n_unanswered") is not None:
            n_unans += int(c["n_unanswered"])
        errs = c.get("errors") or {}
        if isinstance(errs, dict):
            n_err += sum(int(v) for v in errs.values() if isinstance(v, (int, float)))

    cov_info = {
        "has_cov": has_cov,
        "n_benchmark": n_bench if has_cov else None,
        "n_attempted": n_att if has_cov else None,
        "n_scored": n_scored if has_cov else None,
        "n_unanswered": n_unans if has_cov else None,
        "n_errors": n_err if has_cov else None,
    }

    # Try canonical_metrics first, then metrics
    for bucket_name in ("canonical_metrics", "metrics"):
        bucket = rec.get(bucket_name) or {}
        if not isinstance(bucket, dict) or not bucket:
            continue
        # Prefer priority keys
        for key in METRIC_PRIORITY:
            vals = []
            for _, m in bucket.items():
                if isinstance(m, dict) and key in m and isinstance(m[key], (int, float)) and not math.isnan(m[key]):
                    vals.append(float(m[key]))
            if vals:
                return sum(vals) / len(vals), f"{bucket_name}:{key}", cov_info
        # Fallback: any numeric non-stderr metric
        for _, m in bucket.items():
            if not isinstance(m, dict):
                continue
            for k, v in m.items():
                kl = k.lower()
                if any(bad in kl for bad in ("stderr", "std_err", "count", "num_", "n_", "tokens", "time", "latency")):
                    continue
                if isinstance(v, (int, float)) and not math.isnan(v):
                    return float(v), f"{bucket_name}:{k}", cov_info
    return None, None, cov_info


def is_valid_eval_record(rec: dict[str, Any], cov: dict[str, Any]) -> tuple[bool, str]:
    if rec.get("status") != "succeeded":
        return False, f"status={rec.get('status')}"
    ss = rec.get("step_status")
    if ss is not None and ss.upper() != "SUCCESS":
        return False, f"step_status={ss}"
    if cov["has_cov"]:
        n_att = cov["n_attempted"] or 0
        n_sc = cov["n_scored"] or 0
        if n_sc == 0:
            return False, "n_scored=0"
        if n_att > 0 and n_sc < 0.80 * n_att:
            return False, f"low_coverage={n_sc}/{n_att}"
        # Only reject infra errors, NOT scored model timeouts (Harbor records AgentTimeoutError in errors)
        cov_map = rec.get("coverage") or {}
        infra_errs = 0
        for _, c in cov_map.items():
            if not isinstance(c, dict):
                continue
            for ek, ev in (c.get("errors") or {}).items():
                if not isinstance(ev, (int, float)):
                    continue
                ekl = str(ek).lower()
                if any(tok in ekl for tok in ("infra", "sandbox", "daytona", "connection", "http", "environment", "setup", "502", "503", "504", "cancelled")):
                    infra_errs += int(ev)
        if n_att > 0 and infra_errs > 0.15 * n_att:
            return False, f"infra_errors={infra_errs}/{n_att}"
    return True, "ok"


def canonical_eval_key(rec: dict[str, Any]) -> str:
    fam = (rec.get("eval_family") or "").strip().lower()
    name = (rec.get("eval_name") or "").strip().lower()
    raw = fam or name
    # Normalize common aliases
    if "gpqa" in raw and "super" not in raw:
        return "gpqa-diamond"
    if "supergpqa" in raw:
        return "supergpqa"
    if raw in ("terminal-bench-2.1", "terminal-bench-2", "tb2", "tb2-recovery") or "terminal-bench-2" in raw or "tb2-recovery" in raw:
        return raw
    if "swebench-verified" in raw or raw == "swebench-recovery" or "swebench" in raw:
        return raw
    if "tau3" in raw or "tau2" in raw or "tau-bench" in raw:
        return raw
    if "bfcl" in raw:
        return "bfcl"
    return raw


def canonical_model_id(rec: dict[str, Any]) -> tuple[str, str]:
    """Return (canonical_key, display_location)."""
    loc = (rec.get("model_location") or "").strip().rstrip("/")
    rev = (rec.get("model_revision") or "").strip()
    mname = (rec.get("model_name") or "").strip()
    # Map staged S3 mirrors of HF repos back to HF repo when obvious
    m = re.search(r"/(open-athena|laion|penfever|hrshtv|marianna13)--([^/@]+?)(?:--([0-9a-f]{40}))?$", loc)
    if m:
        org, repo, sha = m.group(1), m.group(2), m.group(3)
        return f"{org}/{repo}".lower(), f"{org}/{repo}" + (f"@{sha}" if sha else "")
    m2 = re.search(r"quick-serve-models/(open-athena|laion|penfever)_([^_]+)_([0-9a-f]{40})", loc)
    if m2:
        org, repo, sha = m2.group(1), m2.group(2), m2.group(3)
        return f"{org}/{repo}".lower(), f"{org}/{repo}@{sha}"
    if loc.startswith(("open-athena/", "laion/", "penfever/", "hrshtv/", "marianna13/")):
        return loc.lower(), loc + (f"@{rev}" if rev else "")
    if loc:
        return loc.lower(), loc + (f"@{rev}" if rev else "")
    return mname.lower(), mname


def gpqa_length_bucket(rec: dict[str, Any]) -> int | None:
    for k in ("curated_max_tokens", "evalchemy_max_gen_toks", "max_gen_tokens", "serve_max_gen_toks", "max_model_len"):
        v = rec.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest-path", required=True)
    ap.add_argument("--graph-path", required=True)
    ap.add_argument("--output-path", required=True)
    args = ap.parse_args()

    configure_coreweave_s3()
    with open_url(args.harvest_path, "r") as f:
        harvest = json.load(f)
    records = harvest["records"]
    print(f"Loaded {len(records)} harvested Snowball records")

    # Inspect metric key distribution for succeeded records
    key_counts = Counter()
    unextracted_examples = []
    valid_records = []
    rejected_reasons = Counter()
    for r in records:
        sc, mkey, cov = extract_metric_and_cov(r)
        ok, reason = is_valid_eval_record(r, cov)
        if not ok:
            rejected_reasons[reason.split("=")[0]] += 1
            continue
        if sc is None:
            if len(unextracted_examples) < 10:
                unextracted_examples.append(
                    (r.get("model_name"), r.get("eval_name"), r.get("eval_family"), r.get("metrics"), r.get("canonical_metrics"))
                )
            continue
        key_counts[mkey] += 1
        r["_score"] = sc
        r["_metric_key"] = mkey
        r["_cov"] = cov
        r["_eval_key"] = canonical_eval_key(r)
        valid_records.append(r)

    print(f"Valid scored records: {len(valid_records)} | rejected: {dict(rejected_reasons)}")
    print("Top extracted metric keys:", key_counts.most_common(15))
    if unextracted_examples:
        print(f"Unextracted examples ({len(unextracted_examples)}):")
        for ex in unextracted_examples[:5]:
            print(" ", str(ex)[:260])

    # Load graph-data.json
    graph = json.loads(Path(args.graph_path).read_text())
    graph_by_model = {}
    for n in graph["nodes"]:
        if n.get("model"):
            graph_by_model[n["model"].lower()] = n

    # Group valid records by canonical model id
    models: dict[str, dict[str, Any]] = {}
    for r in valid_records:
        cid, disp = canonical_model_id(r)
        if cid not in models:
            gnode = graph_by_model.get(cid)
            models[cid] = {
                "canonical_id": cid,
                "display_location": disp,
                "model_names": set(),
                "graph_node_id": gnode["id"] if gnode else None,
                "graph_stage": gnode.get("stage") if gnode else None,
                "graph_lane": gnode.get("lane") if gnode else None,
                "graph_title": gnode.get("title") if gnode else None,
                "graph_parents": gnode.get("parents") if gnode else [],
                "evals": defaultdict(list),
            }
        m = models[cid]
        if r.get("model_name"):
            m["model_names"].add(r["model_name"])
        m["evals"][r["_eval_key"]].append(
            {
                "run_id": r.get("run_id"),
                "created_at": r.get("created_at"),
                "eval_name": r.get("eval_name"),
                "eval_family": r.get("eval_family"),
                "mechanism": r.get("mechanism"),
                "version": r.get("version"),
                "score": r["_score"],
                "metric_key": r["_metric_key"],
                "max_tokens": gpqa_length_bucket(r),
                "n_attempted": r["_cov"]["n_attempted"],
                "n_scored": r["_cov"]["n_scored"],
                "n_errors": r["_cov"]["n_errors"],
            }
        )

    print(f"\nDeduplicated unique Snowball checkpoints with >=1 valid scored record: {len(models)}")

    # Count coverage across key benchmarks
    eval_model_counts = Counter()
    for cid, m in models.items():
        for ek in m["evals"]:
            eval_model_counts[ek] += 1
    print("\nDistinct deduplicated Snowball checkpoints per eval:")
    for ek, cnt in eval_model_counts.most_common(45):
        print(f"  {cnt:4d}  {ek}")

    # Build clean per-model score matrix for GPQA-D (split by length!) and major agentic targets
    agentic_targets = [
        "swebench-verified",
        "swebench-recovery",
        "swebench-verified-100",
        "swebench-verified-c48",
        "terminal-bench-2.1",
        "tb2-recovery",
        "ot-tblite-recovery",
        "tau3-pi",
        "bfcl",
        "bixbench-pi",
        "browsecomp",
        "deepsearchqa",
        "swebench-pro",
        "swebench-science",
        "paperbench",
    ]
    summary_rows = []
    for cid, m in sorted(models.items()):
        evs = m["evals"]
        # Best / latest GPQA-D by length bucket
        gpqa_runs = evs.get("gpqa-diamond", [])
        gpqa_full = [x for x in gpqa_runs if (x["max_tokens"] or 0) >= 60000]
        gpqa_32k = [x for x in gpqa_runs if 28000 <= (x["max_tokens"] or 0) < 60000]
        gpqa_16k = [x for x in gpqa_runs if 12000 <= (x["max_tokens"] or 0) < 28000]
        gpqa_any = gpqa_runs

        def best_val(runs: list[dict[str, Any]]) -> float | None:
            if not runs:
                return None
            # Prefer highest n_scored, then latest created_at
            runs_sorted = sorted(runs, key=lambda x: (x["n_scored"] or 0, x["created_at"] or ""), reverse=True)
            return round(runs_sorted[0]["score"], 4)

        ag_scores = {}
        for t in agentic_targets:
            if t in evs:
                ag_scores[t] = best_val(evs[t])

        # Also check any other agentic-looking eval
        for ek, runs in evs.items():
            if ek not in ag_scores and re.search(r"swe|tb2|terminal|tau|browse|deepsearch|tblite|bixbench|paperbench", ek):
                ag_scores[ek] = best_val(runs)

        # Compute core agentic composite (SWE + TB2 + Tau3 + BFCL) if available
        row = {
            "canonical_id": cid,
            "display_location": m["display_location"],
            "model_names": sorted(m["model_names"])[:4],
            "graph_stage": m["graph_stage"],
            "graph_lane": m["graph_lane"],
            "graph_title": m["graph_title"],
            "n_evals": len(evs),
            "gpqa_full": best_val(gpqa_full),
            "gpqa_32k": best_val(gpqa_32k),
            "gpqa_16k": best_val(gpqa_16k),
            "gpqa_any": best_val(gpqa_any),
            "gpqa_max_toks": sorted({x["max_tokens"] for x in gpqa_any if x["max_tokens"]}),
            "agentic": ag_scores,
        }
        summary_rows.append(row)

    # Save cleaned catalog to S3
    out_payload = {
        "n_unique_models": len(summary_rows),
        "eval_model_counts": dict(eval_model_counts.most_common(100)),
        "models": summary_rows,
    }
    with open_url(args.output_path, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nWrote cleaned catalog to {args.output_path}")

    # Coverage stats & preliminary correlations (with valid-only filter!)
    n_gpqa_full = sum(1 for r in summary_rows if r["gpqa_full"] is not None)
    n_gpqa_any = sum(1 for r in summary_rows if r["gpqa_any"] is not None)
    n_ag = sum(1 for r in summary_rows if len(r["agentic"]) > 0)
    n_both_any = sum(1 for r in summary_rows if r["gpqa_any"] is not None and len(r["agentic"]) > 0)
    n_both_full = sum(1 for r in summary_rows if r["gpqa_full"] is not None and len(r["agentic"]) > 0)
    print(
        f"\n=== COVERAGE ===\n"
        f"Unique models: {len(summary_rows)}\n"
        f"GPQA-D full (>=60k): {n_gpqa_full} | GPQA-D any: {n_gpqa_any}\n"
        f">=1 valid agentic eval: {n_ag}\n"
        f"BOTH GPQA-D(any) & >=1 agentic: {n_both_any} | BOTH GPQA-D(full>=60k) & >=1 agentic: {n_both_full}"
    )

    print("\n=== PRELIMINARY HARVEST CORRELATIONS (valid records only) ===")
    for gpqa_col in ("gpqa_full", "gpqa_any"):
        for target in ("swebench-verified", "swebench-recovery", "tb2-recovery", "terminal-bench-2.1", "tau3-pi", "bfcl", "ot-tblite-recovery"):
            pairs = [(r[gpqa_col], r["agentic"][target], r["canonical_id"]) for r in summary_rows if r[gpqa_col] is not None and target in r["agentic"] and r["agentic"][target] is not None]
            if len(pairs) >= 5:
                xs = [p[0] for p in pairs]
                ys = [p[1] for p in pairs]
                rho, pval = spearmanr(xs, ys)
                tau, _ = kendalltau(xs, ys)
                print(f"  {gpqa_col:10s} vs {target:22s}: n={len(pairs):3d}  rho={rho:+.3f} (p={pval:.3g})  tau={tau:+.3f}")

    # Print all models that have BOTH gpqa_any and >=1 agentic eval
    both_rows = [r for r in summary_rows if r["gpqa_any"] is not None and r["agentic"]]
    both_rows.sort(key=lambda r: (-len(r["agentic"]), -(r["gpqa_full"] or r["gpqa_any"] or 0)))
    print(f"\n=== ALL {len(both_rows)} DEDUPLICATED MODELS WITH BOTH GPQA-D AND >=1 AGENTIC EVAL ===")
    for r in both_rows:
        st = r["graph_stage"] or "?"
        ln = r["graph_lane"] or "?"
        g_str = f"full={r['gpqa_full']}" if r["gpqa_full"] is not None else f"any={r['gpqa_any']}@{r['gpqa_max_toks']}"
        ag_str = ", ".join(f"{k}={v}" for k, v in sorted(r["agentic"].items()))
        print(f"  [{ln:4s}|{st:6s}] {r['canonical_id'][:68]:68s} | {g_str:18s} | {ag_str}")

    # Also print models with GPQA-D only (no agentic yet!) — prime chat-only / math-RL candidates!
    gpqa_only = [r for r in summary_rows if r["gpqa_any"] is not None and not r["agentic"]]
    print(f"\n=== {len(gpqa_only)} MODELS WITH GPQA-D ONLY (NO AGENTIC YET) ===")
    for r in gpqa_only[:40]:
        st = r["graph_stage"] or "?"
        ln = r["graph_lane"] or "?"
        print(f"  [{ln:4s}|{st:6s}] {r['canonical_id'][:72]:72s} | gpqa_full={r['gpqa_full']} gpqa_any={r['gpqa_any']}@{r['gpqa_max_toks']}")

    # Inspect December policy / terminal-bench-2.1 / v0.2 / v0.25 / chat / sft models specifically
    print("\n=== SPOT CHECK: v0.2, v0.25, arm-a, packed, sftscale134, snowball-chat, snowball-sft, terminal-bench-2.1 ===")
    for r in summary_rows:
        cid = r["canonical_id"]
        if any(tok in cid for tok in ("v0.2", "v0.25", "arm-a", "packed", "sftscale134", "wildchat", "sft-s1", "sft-s2", "sft_s1", "sft_s2", "12677", "exp7")):
            evs = {k: v for k, v in sorted(r["agentic"].items())}
            print(f"  {cid[:74]:74s} | n={r['n_evals']:2d} gpqa_full={r['gpqa_full']} gpqa_any={r['gpqa_any']} | ag={evs}")


if __name__ == "__main__":
    main()
