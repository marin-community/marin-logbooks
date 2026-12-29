# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Paired statistical comparator for Item 3 (400-prompt Legitimate-Copy Protection Suite).

Reads `*_seed<seed>_rows.jsonl.gz` from S3 for SFT2 baseline (`arm0`) and every completed
edited arm, computing paired deltas vs SFT2 with pair-clustered 95% bootstrap CIs (`B=10,000`)
overall, per family (scientific_tables, derivations, code_edits, structured_extraction,
tool_retries), and per look-back distance (`<2,048`, `2,048-4,096`, `>4,096`) for both
exact-copy fidelity (`copy_req`) and progress-despite-repeat (`progress_req`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _mcnemar_exact_p, _paired_cluster_bootstrap
from item3_copy_suite import FAMILIES

DEFAULT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite"
DEFAULT_OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/copy_suite_paired_report.json"


def _load_rows(url: str) -> dict[str, dict[str, Any]]:
    fs, p = fs_factory.url_to_fs(url)
    with fs.open(p, "rb") as f:
        raw = gzip.decompress(f.read()).decode("utf-8")
    out: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["id"])] = row
    return out


def _paired_slice(
    base_rows: dict[str, dict[str, Any]],
    edit_rows: dict[str, dict[str, Any]],
    keys: list[str],
) -> dict[str, Any]:
    clusters: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    wins = losses = both_pass = both_fail = 0
    b_len = e_len = b_rep = e_rep = 0
    b_tok = e_tok = 0
    b_comp = e_comp = 0.0
    loss_reasons = Counter()
    loss_examples: list[dict[str, Any]] = []

    for k in keys:
        r0, re_row = base_rows[k], edit_rows[k]
        pid = str(r0.get("pair_id") or k.rsplit("_", 1)[0])
        p0, pe = float(r0["passed"]), float(re_row["passed"])
        clusters[pid][0] += p0
        clusters[pid][1] += pe
        clusters[pid][2] += 1.0
        b_comp += float(r0.get("completeness", p0))
        e_comp += float(re_row.get("completeness", pe))
        b_len += int(r0.get("finish_reason") == "length")
        e_len += int(re_row.get("finish_reason") == "length")
        b_rep += int(bool(r0.get("exact_198_hit")))
        e_rep += int(bool(re_row.get("exact_198_hit")))
        b_tok += int(r0.get("completion_tokens", 0))
        e_tok += int(re_row.get("completion_tokens", 0))

        if r0["passed"] and re_row["passed"]:
            both_pass += 1
        elif (not r0["passed"]) and (not re_row["passed"]):
            both_fail += 1
        elif (not r0["passed"]) and re_row["passed"]:
            wins += 1
        else:
            losses += 1
            loss_reasons[str(re_row.get("reason") or "fail").split(":")[0]] += 1
            if len(loss_examples) < 12:
                loss_examples.append(
                    {
                        "id": k,
                        "family": r0.get("family"),
                        "mode": r0.get("mode"),
                        "dist_bucket": r0.get("dist_bucket"),
                        "dist_group": r0.get("dist_group"),
                        "reason": re_row.get("reason"),
                        "base_tok": r0.get("completion_tokens"),
                        "edit_tok": re_row.get("completion_tokens"),
                        "edit_fin": re_row.get("finish_reason"),
                        "edit_exact_198": re_row.get("exact_198_hit"),
                    }
                )

    n = max(1, len(keys))
    boot = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters.values()])
    return {
        "n": len(keys),
        "n_pairs": len(clusters),
        "boot": boot,
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "mcnemar_p": round(_mcnemar_exact_p(wins, losses), 5),
        "base_completeness": round(b_comp / n, 4),
        "edit_completeness": round(e_comp / n, 4),
        "base_len_rate": round(b_len / n, 4),
        "edit_len_rate": round(e_len / n, 4),
        "base_exact_198_rate": round(b_rep / n, 4),
        "edit_exact_198_rate": round(e_rep / n, 4),
        "tok_delta_pct": round(100.0 * (e_tok - b_tok) / max(1, b_tok), 2),
        "top_loss_reasons": dict(loss_reasons.most_common(6)),
        "loss_examples": loss_examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute paired Item 3 legitimate-copy deltas vs SFT2.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--baseline-arm", default="arm0")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    t0 = time.monotonic()
    fs, pfx = fs_factory.url_to_fs(args.prefix.rstrip("/"))
    suffix = f"_seed{args.seed}_rows.jsonl.gz"
    files = sorted(f for f in fs.ls(pfx, detail=False) if f.endswith(suffix))

    arm_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for fp in files:
        fname = fp.split("/")[-1]
        arm = fname[: -len(suffix)]
        url = f"{args.prefix.rstrip('/')}/{fname}"
        arm_rows[arm] = _load_rows(url)

    if args.baseline_arm not in arm_rows:
        raise SystemExit(f"Baseline arm {args.baseline_arm!r} not found in {sorted(arm_rows)}")

    base = arm_rows[args.baseline_arm]
    comparisons: dict[str, Any] = {}
    for arm, rows in sorted(arm_rows.items()):
        if arm == args.baseline_arm:
            continue
        keys = sorted(set(base) & set(rows))
        copy_keys = [k for k in keys if base[k]["mode"] == "copy_req"]
        prog_keys = [k for k in keys if base[k]["mode"] == "progress_req"]

        by_family = {}
        for fam in FAMILIES:
            fk = [k for k in keys if base[k]["family"] == fam]
            by_family[fam] = {
                "overall": _paired_slice(base, rows, fk),
                "copy_req": _paired_slice(base, rows, [k for k in fk if base[k]["mode"] == "copy_req"]),
                "progress_req": _paired_slice(base, rows, [k for k in fk if base[k]["mode"] == "progress_req"]),
            }

        by_dist_group = {}
        for dg in ("lt_2048", "2048_4096", "gt_4096"):
            dk = [k for k in keys if base[k].get("dist_group") == dg]
            by_dist_group[dg] = {
                "overall": _paired_slice(base, rows, dk),
                "copy_req": _paired_slice(base, rows, [k for k in dk if base[k]["mode"] == "copy_req"]),
                "progress_req": _paired_slice(base, rows, [k for k in dk if base[k]["mode"] == "progress_req"]),
            }

        # Pre-registered #203 confirmation loss-bound checks (<=2.0pp overall, <=3.0pp per family)
        overall_res = _paired_slice(base, rows, keys)
        copy_res = _paired_slice(base, rows, copy_keys)
        prog_res = _paired_slice(base, rows, prog_keys)
        worst_fam_ci_lo = min(v["overall"]["boot"]["ci_lo"] for v in by_family.values())
        comparisons[arm] = {
            "n_paired": len(keys),
            "overall": overall_res,
            "copy_req": copy_res,
            "progress_req": prog_res,
            "by_family": by_family,
            "by_dist_group": by_dist_group,
            "prereg_bounds": {
                "overall_ci_lo_ge_neg2pp": overall_res["boot"]["ci_lo"] >= -0.02,
                "all_families_ci_lo_ge_neg3pp": worst_fam_ci_lo >= -0.03,
                "worst_family_ci_lo": worst_fam_ci_lo,
            },
        }

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "baseline_arm": args.baseline_arm,
        "arms_found": sorted(arm_rows.keys()),
        "comparisons": comparisons,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "copy_suite_paired_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    print("COPY_PAIRED_BEGIN", flush=True)
    print(json.dumps({"elapsed_sec": report["elapsed_sec"], "baseline_arm": report["baseline_arm"], "arms_found": report["arms_found"]}, separators=(",", ":")), flush=True)
    for arm_k, arm_v in report["comparisons"].items():
        print(f"COPY_PAIRED_ARM {arm_k} {json.dumps(arm_v, separators=(',', ':'))}", flush=True)
    print("COPY_PAIRED_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
