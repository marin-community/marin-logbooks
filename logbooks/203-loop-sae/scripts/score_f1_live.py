# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Live & sealed scorer for loop-sae (Arm F1) arms paired against Arm 0, Arm D, and F2.

Skips unstarted benchmarks gracefully, records exact period=1 counts, empty non-length-stop
finals, per-item regressions (ready to hand to loop-regress), and wall-clock throughput from
FineStore records/attempts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from score_loops import paired_comparison, score_one_run
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _extra_run_stats(run_dir: str) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    wall_s = None
    inf_tps = None
    inf_wall_s = None
    inf_gen_tok = None
    results_dir = f"{run_dir}/results"
    try:
        fs, rpath = fs_factory.url_to_fs(f"{run_dir}/record.json")
        if fs.exists(rpath):
            raw = json.loads(fs.cat_file(rpath).decode("utf-8"))
            timing = raw.get("timing") or {}
            t0 = _parse_iso(timing.get("started_at"))
            t1 = _parse_iso(timing.get("finished_at"))
            if t0 is not None and t1 is not None and t1 > t0:
                wall_s = round(t1 - t0, 1)
            im = raw.get("inference_metrics") or {}
            if im.get("generation_tokens_per_second") is not None:
                inf_tps = round(float(im["generation_tokens_per_second"]), 1)
            if im.get("wall_time_seconds") is not None:
                inf_wall_s = round(float(im["wall_time_seconds"]), 1)
            if im.get("generation_tokens") is not None:
                inf_gen_tok = int(im["generation_tokens"])
            if raw.get("results_path"):
                results_dir = str(raw["results_path"])
    except Exception:
        pass

    reader = ReadView(results_dir)
    attempts = terminal_attempts(reader)
    scored = [a for a in attempts.values() if a.get("outcome") in SCORED_OUTCOMES]
    tot_comp_tok = sum(int(a.get("completion_tokens") or 0) for a in scored)
    empty_final_after_think = 0
    for a in scored:
        fr = str(a.get("finish_reason") or "").lower()
        if fr == "length":
            continue
        resp = a.get("response") or ""
        if isinstance(resp, str):
            tail = resp.split("</think>", 1)[1] if "</think>" in resp else resp
            if not tail.strip():
                empty_final_after_think += 1
    return {
        "wall_sec": wall_s,
        "total_completion_tokens": tot_comp_tok,
        "agg_tok_per_sec": round(tot_comp_tok / wall_s, 1) if (wall_s and wall_s > 0) else None,
        "vllm_gen_tok_per_sec": inf_tps,
        "vllm_wall_sec": inf_wall_s,
        "vllm_gen_tokens": inf_gen_tok,
        "empty_final_after_think_non_len": empty_final_after_think,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--references", default="arm0,armD")
    parser.add_argument("--out-s3", default=None)
    args = parser.parse_args()

    manifest: dict[str, dict[str, str]] = json.loads(Path(args.manifest_json).read_text())
    refs = [r.strip() for r in args.references.split(",") if r.strip()]
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/loopsae_tok"))

    results: dict[str, dict[str, Any]] = {}
    trials_map: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for arm, bmap in manifest.items():
        per_b: dict[str, Any] = {}
        for bench, rdir in bmap.items():
            try:
                res = score_one_run(rdir, bench, tok, allow_incomplete=True)
            except Exception as e:
                per_b[bench] = {"status": "unavailable", "error": str(e)[:120], "n_scored": 0}
                continue
            trials = res.pop("trials")
            if not trials:
                per_b[bench] = {"status": res.get("status", "empty"), "n_scored": 0}
                continue
            trials_map[(arm, bench)] = trials
            p1_cnt = sum(1 for t in trials if t["strict"] and t["period"] == 1)
            empty_non_len = sum(1 for t in trials if (not t["length_stop"]) and t["resp_len"] <= 2)
            res["p_eq_1_count"] = p1_cnt
            res["empty_non_len_count"] = empty_non_len
            try:
                res["perf"] = _extra_run_stats(rdir)
            except Exception:
                res["perf"] = {}
            per_b[bench] = res
        results[arm] = per_b

    paired: dict[str, dict[str, Any]] = {}
    regressions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for ref in refs:
        if ref not in results:
            continue
        paired[ref] = {}
        if ref in ("arm0", "arm0-strat"):
            regressions[ref] = {}
        for arm in manifest:
            if arm == ref:
                continue
            per_b: dict[str, Any] = {}
            arm_regs: list[dict[str, Any]] = []
            for bench in manifest[arm]:
                if (ref, bench) not in trials_map or (arm, bench) not in trials_map:
                    continue
                bt = trials_map[(ref, bench)]
                tt = trials_map[(arm, bench)]
                per_b[bench] = paired_comparison(bt, tt)
                if ref in ("arm0", "arm0-strat"):
                    bm = {t["key"]: t for t in bt}
                    for t in tt:
                        b = bm.get(t["key"])
                        if b is not None and b["score"] >= 0.5 and t["score"] < 0.5:
                            arm_regs.append(
                                {
                                    "bench": bench,
                                    "key": t["key"],
                                    "base_strict": b["strict"],
                                    "treat_strict": t["strict"],
                                    "treat_period": t["period"],
                                    "treat_len_stop": t["length_stop"],
                                    "treat_len": t["resp_len"],
                                    "treat_fr": t["finish_reason"],
                                }
                            )
            paired[ref][arm] = per_b
            if ref in ("arm0", "arm0-strat"):
                regressions[ref][arm] = arm_regs

    out = {"arms": results, "paired_vs_ref": paired, "arm0_regressions": regressions}
    payload = json.dumps(out, indent=2)
    if args.out_s3:
        fs, path = fs_factory.url_to_fs(args.out_s3)
        with fs.open(path, "wb") as f:
            f.write(payload.encode("utf-8"))
    print("LOOPSAE_LIVE_SCORE_BEGIN")
    print(payload)
    print("LOOPSAE_LIVE_SCORE_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
