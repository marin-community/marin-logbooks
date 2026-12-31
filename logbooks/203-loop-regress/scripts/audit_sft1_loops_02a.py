#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast zero-GPU read-only loop-frequency audit (_cheap_115_strict) for SFT1 across all 23 families on cw-us-east-02a."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _cheap_115_strict
from audit_mxfp8_23fam import _extract_fields_notok

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft1_loops_02a.json"
SFT1_SLUG = "mochi-sft-step400407"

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
ALL_23 = CHAT_17 + AGENT_6


def _scan_loops(run_dir: str) -> dict[str, Any]:
    rec_url = f"{run_dir.rstrip('/')}/record.json"
    results_path = f"{run_dir.rstrip('/')}/results"
    try:
        fs, path = fs_factory.url_to_fs(rec_url)
        if fs.exists(path):
            with fs.open(path, "rb") as f:
                raw = json.loads(f.read().decode("utf-8"))
            if raw.get("results_path"):
                results_path = raw["results_path"]
    except Exception:
        pass

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}

    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    n_eval = 0
    n_loop = 0
    for k in scored_keys:
        attempt = attempts[k]
        dataset, _, trial_num = k
        sample = samples_by_key.get((f"{dataset}/{trial_num}/{attempt['retry']}", attempt["task_id"]))
        if sample is None:
            continue
        raw_obj = None
        bname = attempt.get("result_blob")
        if bname and bname in blobs:
            try:
                raw_obj = json.loads(blobs[bname])
            except Exception:
                raw_obj = None
        tf = _extract_fields_notok(sample, raw_obj)
        n_eval += 1
        if _cheap_115_strict(tf["resp_text"]):
            n_loop += 1

    del blobs, samples_by_key, attempts
    gc.collect()
    return {
        "n_scored": len(scored_keys),
        "n_evaluated": n_eval,
        "n_cheap_115": n_loop,
        "cheap_115_rate": round(n_loop / max(1, n_eval), 5),
    }


def main() -> int:
    t0 = time.time()
    coord = json.loads(Path("logbooks/203-loop-regress/evidence/coord_1110_dec2026_ranking.json").read_text())
    by_slug = {r["model_slug"]: r for r in coord["leaderboard_ge15"]}
    sft1_meta = by_slug[SFT1_SLUG]["per_family_meta"]

    out: dict[str, Any] = {"elapsed_sec": 0.0, "detector": "_cheap_115_strict", "families": {}}
    for fam in ALL_23:
        rid = sft1_meta[fam]["run_id"]
        res = _scan_loops(f"{EVALS_ROOT_02A}/{rid}")
        out["families"][fam] = {
            "category": "agent" if fam in AGENT_6 else "chat",
            **res,
        }
        print(
            f"  {fam:24s} | cheap_115={res['cheap_115_rate']*100:5.2f}% ({res['n_cheap_115']}/{res['n_evaluated']})",
            flush=True,
        )

    out["elapsed_sec"] = round(time.time() - t0, 2)
    fs_out, out_p = fs_factory.url_to_fs(OUT_S3)
    with fs_out.open(out_p, "wb") as f:
        f.write(json.dumps(out, separators=(",", ":")).encode("utf-8"))

    print("SFT1_LOOPS_BEGIN", flush=True)
    print(json.dumps(out, separators=(",", ":")), flush=True)
    print("SFT1_LOOPS_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
