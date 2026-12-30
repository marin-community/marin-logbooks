# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region cw-us-east-08a paired audit for DIRECTIVE-1230-0700 BF16 tool7200+sticky 6-agent runs.

Pairs Arm H3-orth (`loopv2-armH3-orth-tool7200-<fam>`) directly against its matched unpatched
SFT2 step-404731 BF16 baseline (`loopv2-sft2-bf16-tool7200-<fam>`) under
`s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10_tool7200`,
and optionally cross-checks against the pre-indexed MXFP8 tool7200 baseline.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_h3_orth_23fam import AGENT_6, DEFAULT_BASELINES_GZ, _pair_vs_baseline
from audit_mxfp8_23fam import BENCH_CAPS, _scan_run_02a

TOOL7200_PREFIX_08A = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10_tool7200"
DEFAULT_EDIT_PREFIX = "loopv2-armH3-orth-tool7200-"
DEFAULT_BASE_PREFIX = "loopv2-sft2-bf16-tool7200-"
DEFAULT_OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/h3orth_tool7200_audit.json"


def _probe_run(fs: Any, run_dir: str) -> tuple[bool, str, int, int]:
    rec_url = f"{run_dir}/record.json"
    res_url = f"{run_dir}/results"
    has_rec = fs.exists(fs_factory.url_to_fs(rec_url)[1])
    has_res = fs.exists(fs_factory.url_to_fs(res_url)[1])
    if not has_rec and not has_res:
        return False, "pending", 0, 0
    status = "in_progress"
    if has_rec:
        try:
            status = str(getattr(read_record(rec_url), "status", "unknown"))
        except Exception:
            status = "record_unreadable"
    n_scored = n_total = 0
    if has_res:
        try:
            att = terminal_attempts(ReadView(res_url))
            n_total = len(att)
            n_scored = sum(1 for a in att.values() if a.get("outcome") in SCORED_OUTCOMES)
        except Exception:
            pass
    return True, status, n_scored, n_total


def _pack_run_as_b_meta(run: dict[str, Any]) -> dict[str, Any]:
    packed: dict[str, list[Any]] = {}
    for ik, row in run["items"].items():
        packed[ik] = [
            row["cluster_key"],
            row["score"],
            row["weight"],
            bool(row["passed"]),
            int(row["n_tokens"]),
            bool(row["is_length_stop"]),
            bool(row["cheap_115"]),
            bool(row["detectors"]["jais_4copy_char"]["hit"]),
            bool(row["runaway_strict"]),
            str(row["stop_reason"] or ""),
            bool(row["merged_boundary_110"]),
            bool(row["empty_final_content"]),
        ]
    return {
        "run_dir": run["run_dir"],
        "n_scored": run["n_scored"],
        "n_total": run["n_total"],
        "primary_score_recorded": run["primary_score_recorded"],
        "items": packed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit paired BF16 tool7200+sticky 6-agent runs on cw-us-east-08a.")
    parser.add_argument("--root-prefix", default=TOOL7200_PREFIX_08A)
    parser.add_argument("--edit-prefix", default=DEFAULT_EDIT_PREFIX)
    parser.add_argument("--base-prefix", default=DEFAULT_BASE_PREFIX)
    parser.add_argument("--baselines-gz", default=DEFAULT_BASELINES_GZ)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--min-coverage", type=float, default=0.90)
    parser.add_argument("--include-in-progress", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    bfs, bp = fs_factory.url_to_fs(args.baselines_gz)
    with bfs.open(bp, "rb") as f:
        baselines = json.loads(gzip.decompress(f.read()).decode("utf-8"))
    bf16_std_base = baselines.get("bf16", {})
    mxfp8_base = baselines.get("mxfp8_tool7200", {})

    fs8, _ = fs_factory.url_to_fs(args.root_prefix.rstrip("/"))
    audited: dict[str, Any] = {}
    in_progress: dict[str, Any] = {}
    pending: list[str] = []

    for fam in AGENT_6:
        e_dir = f"{args.root_prefix.rstrip('/')}/{args.edit_prefix}{fam}"
        b_dir = f"{args.root_prefix.rstrip('/')}/{args.base_prefix}{fam}"
        e_exists, e_st, e_ns, e_nt = _probe_run(fs8, e_dir)
        b_exists, b_st, b_ns, b_nt = _probe_run(fs8, b_dir)
        exp_n = (mxfp8_base.get(fam) or bf16_std_base.get(fam) or {}).get("n_total", 0)
        if not e_exists and not b_exists:
            pending.append(fam)
            continue

        e_cov = round(e_ns / exp_n, 4) if exp_n else 0.0
        b_cov = round(b_ns / exp_n, 4) if exp_n else 0.0
        e_ready = (e_st == "succeeded") or (e_cov >= args.min_coverage) or (args.include_in_progress and e_ns > 0)
        b_ready = (b_st == "succeeded") or (b_cov >= args.min_coverage) or (args.include_in_progress and b_ns > 0)

        if not (e_ready and b_ready):
            in_progress[fam] = {
                "edit": {"status": e_st, "n_scored": e_ns, "n_attempted": e_nt, "coverage": e_cov},
                "base": {"status": b_st, "n_scored": b_ns, "n_attempted": b_nt, "coverage": b_cov},
                "n_expected": exp_n,
            }
            continue

        cap = BENCH_CAPS.get(fam, 131072)
        e_run = _scan_run_02a(e_dir, fam, cap)
        b_run = _scan_run_02a(b_dir, fam, cap)
        b_meta = _pack_run_as_b_meta(b_run)

        entry: dict[str, Any] = {
            "category": "agent_tool7200_sticky",
            "edit_run_dir": e_dir,
            "base_run_dir": b_dir,
            "edit_status": e_st,
            "base_status": b_st,
            "edit_coverage": f"{e_run['n_scored']}/{e_run['n_total']}",
            "base_coverage": f"{b_run['n_scored']}/{b_run['n_total']}",
            "n_expected": exp_n,
            "primary_metric": e_run["primary_metric"],
            "base_recorded_score": b_run["primary_score_recorded"],
            "edit_recorded_score": e_run["primary_score_recorded"],
            "vs_bf16_tool7200_sticky": _pair_vs_baseline(fam, b_meta, e_run),
        }
        if fam in mxfp8_base:
            entry["vs_mxfp8_tool7200"] = _pair_vs_baseline(fam, mxfp8_base[fam], e_run)
        audited[fam] = entry

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_audited": len(audited),
        "n_in_progress": len(in_progress),
        "n_pending": len(pending),
        "in_progress": in_progress,
        "pending": pending,
        "families": audited,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "h3orth_tool7200_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    print("H3ORTH_TOOL7200_BEGIN", flush=True)
    print(
        json.dumps(
            {
                "elapsed_sec": report["elapsed_sec"],
                "n_audited": report["n_audited"],
                "n_in_progress": report["n_in_progress"],
                "n_pending": report["n_pending"],
                "in_progress": in_progress,
                "pending": pending,
            },
            separators=(",", ":"),
        ),
        flush=True,
    )
    for fam, fdata in audited.items():
        print(f"H3ORTH_TOOL7200_FAMILY {fam} {json.dumps(fdata, separators=(',', ':'))}", flush=True)
    print("H3ORTH_TOOL7200_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
