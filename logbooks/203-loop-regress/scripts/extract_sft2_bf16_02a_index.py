# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region cw-us-east-02a extractor for canonical unmodified SFT2 step-404731 BF16 & MXFP8 baselines.

Produces a compact (~1-2 MB gzipped) per-item index across all 23 marin-2026-12-10 families so
cw-us-east-08a audits of Arm H3-orth can compute exact item-level paired cluster bootstrap CIs,
McNemar p-values, loop/length-stop deltas, and token deltas with ZERO bulk cross-region S3 reads.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_mxfp8_23fam import BENCH_CAPS, EVALS_ROOT_02A, _scan_run_02a

FAMILIES_23 = [
    "tb2",
    "ds-1000",
    "ot-tblite",
    "swebench-multilingual",
    "swebench-pro-hard",
    "swebench-science",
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

BF16_PREFIX = "policy-marin-2026-12-10-mochi-sft2-step404731-"
DEFAULT_OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft2_dec2026_baselines_compact.json.gz"


def _discover_prefix_02a(evals_root: str, run_prefix: str) -> dict[str, dict[str, Any]]:
    fs, base = fs_factory.url_to_fs(evals_root.rstrip("/"))
    cands: dict[str, list[str]] = defaultdict(list)
    for entry in fs.ls(base, detail=False):
        name = entry.rstrip("/").split("/")[-1]
        if not name.startswith(run_prefix):
            continue
        rest = name[len(run_prefix) :]
        for fam in sorted(FAMILIES_23, key=len, reverse=True):
            if rest.startswith(fam + "-"):
                cands[fam].append(f"{evals_root.rstrip('/')}/{name}")
                break

    selected: dict[str, dict[str, Any]] = {}
    for fam, urls in sorted(cands.items()):
        best = None
        for url in sorted(urls):
            rec_url = f"{url}/record.json"
            res_url = f"{url}/results"
            has_rec = fs.exists(fs_factory.url_to_fs(rec_url)[1])
            has_res = fs.exists(fs_factory.url_to_fs(res_url)[1])
            status = "unknown"
            n_scored = 0
            if has_rec:
                try:
                    status = str(getattr(read_record(rec_url), "status", "unknown"))
                except Exception:
                    status = "record_unreadable"
            if has_res:
                try:
                    att = terminal_attempts(ReadView(res_url))
                    n_scored = sum(1 for a in att.values() if a.get("outcome") in SCORED_OUTCOMES)
                except Exception:
                    pass
            rank = (1 if status == "succeeded" else 0, n_scored, url)
            if best is None or rank > best[0]:
                best = (rank, {"run_dir": url, "status": status, "n_scored": n_scored})
        if best is not None:
            selected[fam] = best[1]
    return selected


def _compact_run(run_dir: str, fam: str) -> dict[str, Any]:
    cap = BENCH_CAPS.get(fam, 131072)
    scanned = _scan_run_02a(run_dir, fam, cap)
    compact_items: dict[str, list[Any]] = {}
    # Compact list per item: [cluster_key, score, weight, passed(0/1), n_tok, is_len(0/1), cheap_115(0/1), jais4(0/1), runaway_strict(0/1), stop_reason, merged_110(0/1), empty_final(0/1)]
    for ik, row in scanned["items"].items():
        compact_items[ik] = [
            row["cluster_key"],
            round(float(row["score"]), 5),
            round(float(row["weight"]), 5),
            1 if row["passed"] else 0,
            int(row["n_tokens"]),
            1 if row["is_length_stop"] else 0,
            1 if row["cheap_115"] else 0,
            1 if row["detectors"]["jais_4copy_char"]["hit"] else 0,
            1 if row["runaway_strict"] else 0,
            str(row["stop_reason"]),
            1 if row["merged_boundary_110"] else 0,
            1 if row["empty_final_content"] else 0,
        ]
    return {
        "run_dir": scanned["run_dir"],
        "primary_metric": scanned["primary_metric"],
        "primary_score_recorded": scanned["primary_score_recorded"],
        "n_total": scanned["n_total"],
        "n_scored": scanned["n_scored"],
        "n_infra_error": scanned["n_infra_error"],
        "items": compact_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-mxfp8-json", default="logbooks/203-loop-regress/configs/sft2_mxfp8_baseline_manifest.json")
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--single-prefix", default="", help="If set, extract ONLY runs matching this prefix under EVALS_ROOT_02A")
    parser.add_argument("--single-key", default="armd_mxfp8_tool7200", help="Top-level key name when --single-prefix is set")
    args = parser.parse_args()

    t0 = time.monotonic()
    if args.single_prefix:
        disc = _discover_prefix_02a(EVALS_ROOT_02A, args.single_prefix)
        print(f"Discovered {len(disc)}/23 runs for prefix {args.single_prefix} on 02a", flush=True)
        out_map: dict[str, Any] = {}
        summary: dict[str, Any] = {}
        for fam in FAMILIES_23:
            if fam not in disc:
                continue
            print(f"  [{args.single_key}] scanning {fam} ({disc[fam]['status']} n={disc[fam]['n_scored']})...", flush=True)
            out_map[fam] = _compact_run(disc[fam]["run_dir"], fam)
            summary[fam] = {
                "run_dir": out_map[fam]["run_dir"],
                "status": disc[fam]["status"],
                "metric": out_map[fam]["primary_metric"],
                "score": out_map[fam]["primary_score_recorded"],
                "n_scored": out_map[fam]["n_scored"],
                "n_total": out_map[fam]["n_total"],
            }
            gc.collect()
        payload = {
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "schema_version": 1,
            "item_fields": [
                "cluster_key", "score", "weight", "passed", "n_tokens", "is_length_stop",
                "cheap_115", "jais_4copy", "runaway_strict", "stop_reason", "merged_110", "empty_final",
            ],
            args.single_key: out_map,
        }
        gz_bytes = gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=6)
        ofs, op = fs_factory.url_to_fs(args.out_s3)
        with ofs.open(op, "wb") as f:
            f.write(gz_bytes)
        print(f"Wrote {args.out_s3} ({len(gz_bytes)} bytes gzipped)", flush=True)
        print("BASELINES_INDEX_BEGIN", flush=True)
        print(json.dumps({"elapsed_sec": payload["elapsed_sec"], "gz_bytes": len(gz_bytes), "count": len(out_map), "summary": summary}, indent=2), flush=True)
        print("BASELINES_INDEX_END", flush=True)
        return 0

    bf16_disc = _discover_prefix_02a(EVALS_ROOT_02A, BF16_PREFIX)
    print(f"Discovered {len(bf16_disc)}/23 BF16 canonical runs on 02a", flush=True)

    mxfp8_manifest: dict[str, dict[str, str]] = {}
    for row in json.loads(Path(args.baseline_mxfp8_json).read_text(encoding="utf-8")):
        fam = row["family"].strip()
        if fam != "tb2-bf16-tool-clock-ablation":
            mxfp8_manifest[fam] = row

    bf16_out: dict[str, Any] = {}
    mxfp8_out: dict[str, Any] = {}
    summary: dict[str, Any] = {}

    for fam in FAMILIES_23:
        s_row: dict[str, Any] = {}
        if fam in bf16_disc:
            print(f"  [BF16] scanning {fam} ({bf16_disc[fam]['status']} n={bf16_disc[fam]['n_scored']})...", flush=True)
            bf16_out[fam] = _compact_run(bf16_disc[fam]["run_dir"], fam)
            s_row["bf16"] = {
                "run_dir": bf16_out[fam]["run_dir"],
                "status": bf16_disc[fam]["status"],
                "metric": bf16_out[fam]["primary_metric"],
                "score": bf16_out[fam]["primary_score_recorded"],
                "n_scored": bf16_out[fam]["n_scored"],
                "n_total": bf16_out[fam]["n_total"],
            }
        if fam in mxfp8_manifest:
            print(f"  [MXFP8] scanning {fam}...", flush=True)
            mxfp8_out[fam] = _compact_run(mxfp8_manifest[fam]["s3_uri"], fam)
            s_row["mxfp8"] = {
                "run_dir": mxfp8_out[fam]["run_dir"],
                "metric": mxfp8_out[fam]["primary_metric"],
                "score": mxfp8_out[fam]["primary_score_recorded"],
                "n_scored": mxfp8_out[fam]["n_scored"],
                "n_total": mxfp8_out[fam]["n_total"],
            }
        summary[fam] = s_row
        gc.collect()

    payload = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "schema_version": 1,
        "item_fields": [
            "cluster_key",
            "score",
            "weight",
            "passed",
            "n_tokens",
            "is_length_stop",
            "cheap_115",
            "jais_4copy",
            "runaway_strict",
            "stop_reason",
            "merged_110",
            "empty_final",
        ],
        "bf16": bf16_out,
        "mxfp8_tool7200": mxfp8_out,
    }
    gz_bytes = gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=6)
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(gz_bytes)
    print(f"Wrote {args.out_s3} ({len(gz_bytes)} bytes gzipped)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "sft2_dec2026_baselines_compact.json.gz"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(gz_bytes)

    print("BASELINES_INDEX_BEGIN", flush=True)
    print(json.dumps({"elapsed_sec": payload["elapsed_sec"], "gz_bytes": len(gz_bytes), "bf16_count": len(bf16_out), "mxfp8_count": len(mxfp8_out), "summary": summary}, indent=2), flush=True)
    print("BASELINES_INDEX_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
