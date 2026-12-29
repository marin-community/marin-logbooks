# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Auto-discover and audit sealed Phase 2 #203 screen arms (E/F/G/F1/F2) vs Arm 0 & Arm D.

Runs in-region on `cw-us-east-08a` (`BATCH`). Checks each arm's 6 benchmarks
(`genomeqa`, `arc-agi-2`, `ifbench`, `gpqa-diamond`, `livecodebench`, `pdbthink`)
under `s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-<arm_tag>-<bench>`.
For every benchmark whose `record.json` has `status == "succeeded"`, runs full paired
forensics against Arm 0 baseline (#198 core-4 + #203 held-out), computes question-clustered
95% bootstrap CIs, `#110` extraction re-checks, overlap with Arm D's losses, and flags any
family regression or copying/formatting loss.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _compare_group
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

V2_EVALS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1"
STRAT_V1_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/strat_v1"
LOOPSAE_EVALS_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/evals/v1"
LOOPSAE_STRAT_PREFIX = "s3://marin-us-east-08a/marin/experiments/loop-sae/evals/strat_v1"
V1_EVALS_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1"
DEFAULT_OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/screen_arms_audit.json"

BASELINES: dict[str, dict[str, Any]] = {
    "genomeqa": {
        "cap": 65536,
        "arm0": f"{V1_EVALS_PREFIX}/loopinterp-arm0-baseline-genomeqa",
        "armD": f"{V1_EVALS_PREFIX}/loopinterp-armD-pushpull-L46-genomeqa",
    },
    "arc-agi-2": {
        "cap": 131072,
        "arm0": f"{V1_EVALS_PREFIX}/loopinterp-arm0-baseline-arc-agi-2",
        "armD": f"{V1_EVALS_PREFIX}/loopinterp-armD-pushpull-L46-arc-agi-2",
    },
    "ifbench": {
        "cap": 131072,
        "arm0": f"{V1_EVALS_PREFIX}/loopinterp-arm0-baseline-ifbench",
        "armD": f"{V1_EVALS_PREFIX}/loopinterp-armD-pushpull-L46-ifbench",
    },
    "gpqa-diamond": {
        "cap": 131072,
        "arm0": f"{V1_EVALS_PREFIX}/loopinterp-arm0-baseline-gpqa-diamond",
        "armD": f"{V1_EVALS_PREFIX}/loopinterp-armD-pushpull-L46-gpqa-diamond",
    },
    "livecodebench": {
        "cap": 131072,
        "arm0": f"{V2_EVALS_PREFIX}/loopv2-arm0-heldout-s0-r2-livecodebench",
        "armD": f"{V2_EVALS_PREFIX}/loopv2-armD-heldout-s0-r2-livecodebench",
    },
    "pdbthink": {
        "cap": 131072,
        "arm0": f"{V2_EVALS_PREFIX}/loopv2-arm0-heldout-s0-r2-pdbthink",
        "armD": f"{V2_EVALS_PREFIX}/loopv2-armD-heldout-s0-r2-pdbthink",
    },
}

DEFAULT_ARMS = [
    "armE-global-stack-s0",
    "armF-L46-strong-global-s0",
    "armG-aggressive-pushpull-s0",
    "armF1-sae-clamp-s0-r3",
    "armF2-probe-armD-s0-r3",
    "armF2-probe-armF-s0-r3",
    "loopsae:armF1-jrelu-5L-p999-a6-s0",
    "loopsae:armF1-jrelu-L45-f2g-a5-s0",
]


def _resolve_arm_url(arm_spec: str, bench: str, *, strat_v1: bool = False) -> tuple[str, str]:
    """Resolve an arm spec into (display_tag, s3_run_dir). Supports 'loopsae:<tag>' and default 'loopv2-<tag>'."""
    if arm_spec.startswith("loopsae:"):
        tag = arm_spec[len("loopsae:") :]
        pfx = LOOPSAE_STRAT_PREFIX if strat_v1 else LOOPSAE_EVALS_PREFIX
        return f"loopsae-{tag}", f"{pfx}/loopsae-{tag}-{bench}"
    pfx = STRAT_V1_PREFIX if strat_v1 else V2_EVALS_PREFIX
    return arm_spec, f"{pfx}/loopv2-{arm_spec}-{bench}"


def _check_run_status(run_dir: str) -> str:
    rec_url = f"{run_dir.rstrip('/')}/record.json"
    fs, p = fs_factory.url_to_fs(rec_url)
    if fs.exists(p):
        try:
            rec = read_record(rec_url)
            return str(getattr(rec, "status", "unknown"))
        except Exception:
            return "unreadable"
    res_url = f"{run_dir.rstrip('/')}/results"
    fs2, p2 = fs_factory.url_to_fs(res_url)
    if fs2.exists(p2):
        return "in_progress"
    return "pending"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit sealed #203 Phase 2 screen arms vs Arm 0 & Arm D.")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="Comma-separated arm tags (without loopv2- prefix)")
    parser.add_argument("--strat-v1", action="store_true", help="Audit Round-2 stratified screen (evals/strat_v1) vs arm0-strat-s0")
    parser.add_argument("--include-in-progress", action="store_true", help="Include in-progress runs (results/ present without succeeded record.json) for early diagnostic forensics")
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    t0 = time.monotonic()
    arm_tags = [a.strip() for a in args.arms.split(",") if a.strip()]
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/loopregress_screen_tok"))
    allowed_statuses = {"succeeded", "in_progress", "unknown", "running"} if args.include_in_progress else {"succeeded"}

    if args.strat_v1:
        active_baselines: dict[str, dict[str, Any]] = {}
        for bench, binfo in BASELINES.items():
            a0_url = f"{STRAT_V1_PREFIX}/loopv2-arm0-strat-s0-{bench}"
            if _check_run_status(a0_url) in allowed_statuses:
                active_baselines[bench] = {"cap": binfo["cap"], "arm0": a0_url}
    else:
        active_baselines = BASELINES

    arm_status: dict[str, dict[str, str]] = {}
    ready_arms: dict[str, dict[str, str]] = {}

    for raw_spec in arm_tags:
        st_map: dict[str, str] = {}
        ok_benches: dict[str, str] = {}
        disp_tag = raw_spec
        for bench in BASELINES:
            disp_tag, url = _resolve_arm_url(raw_spec, bench, strat_v1=args.strat_v1)
            st = _check_run_status(url)
            st_map[bench] = st
            if st in allowed_statuses and bench in active_baselines:
                ok_benches[bench] = url
        arm_status[disp_tag] = st_map
        if ok_benches:
            ready_arms[disp_tag] = ok_benches

    comparisons_out: list[dict[str, Any]] = []
    scan_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for tag, ok_benches in ready_arms.items():
        benches_cfg = {}
        for bench, url in ok_benches.items():
            binfo = active_baselines[bench]
            runs_map = {"arm0": binfo["arm0"], tag: url}
            if "armD" in binfo:
                runs_map["armD"] = binfo["armD"]
            benches_cfg[bench] = {
                "cap": binfo["cap"],
                "runs": runs_map,
            }
        edited_list = (["armD", tag] if not args.strat_v1 else [tag])
        g_cfg = {
            "group": f"{'strat_' if args.strat_v1 else 'screen_'}{tag}",
            "baseline_arm": "arm0",
            "edited_arms": edited_list,
            "benchmarks": benches_cfg,
        }
        comparisons_out.append(_compare_group(tok, g_cfg, scan_cache=scan_cache))

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "arm_status": arm_status,
        "groups": comparisons_out,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "screen_arms_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    # Compact summary (strip bulky text previews from stdout)
    compact = {
        "elapsed_sec": report["elapsed_sec"],
        "arm_status": arm_status,
        "groups": [
            {
                "group": g["group"],
                "overlap": g["overlap"],
                "results": {
                    arm: {
                        "per_benchmark": r["per_benchmark"],
                        "extraction_110_totals": r["extraction_110_totals"],
                        "losses_summary_all": r["losses_summary_all"],
                        "losses_compact": [
                            {
                                "bench": x["bench"],
                                "short_key": x["short_key"],
                                "cat": x["loss_category"],
                                "near_miss": x.get("format_near_miss"),
                                "a0_tok": x["arm0_tokens"],
                                "ed_tok": x["edited_tokens"],
                                "stop": x["edited_stop_reason"],
                                "P": x["edited_period"],
                                "if_fail": x["ifbench_failed_strict_types"],
                                "if_loose": x["ifbench_loose_prompt_acc"],
                                "a0_ext": x["arm0_stored_extracted"],
                                "ed_ext": x["edited_stored_extracted"],
                            }
                            for x in r["losses_items"]
                        ],
                    }
                    for arm, r in g["results"].items()
                },
            }
            for g in comparisons_out
        ],
    }
    print("SCREEN_AUDIT_BEGIN", flush=True)
    print(json.dumps({"elapsed_sec": compact["elapsed_sec"], "arm_status": compact["arm_status"]}, separators=(",", ":")), flush=True)
    for g in compact["groups"]:
        print(f"SCREEN_AUDIT_GROUP {g['group']} {json.dumps(g, separators=(',', ':'))}", flush=True)
    print("SCREEN_AUDIT_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
