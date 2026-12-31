# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region cw-us-east-08a regression audit for Arm H3-orth full 23-family marin-2026-12-10 BF16 suite.

Reads Arm H3-orth runs locally on cw-us-east-08a under
`s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10/loopv2-armH3-orth-dec2026-<family>`
and pairs every scored item against the pre-extracted compact (~1 MB) unmodified SFT2 step-404731
BF16 marin-2026-12-10 baseline index (plus MXFP8 tool7200 reference, especially for agent clocks).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import SCORED_OUTCOMES, terminal_attempts
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_arms import _classify_loss, _mcnemar_exact_p, _paired_cluster_bootstrap
from audit_mxfp8_23fam import BENCH_CAPS, _scan_run_02a

H3ORTH_PREFIX_08A = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/marin_2026_12_10"
H3ORTH_RUN_PREFIX = "loopv2-armH3-orth-dec2026-"
DEFAULT_BASELINES_GZ = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/sft2_dec2026_baselines_compact.json.gz"
DEFAULT_OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/regressions/h3orth_23fam_audit.json"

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
JUDGED_CHAT_8 = {
    "simpleqa-verified",
    "facts-grounding-v2",
    "imo-answerbench",
    "imo-proofbench",
    "physics-verified",
    "frontierscience-olympiad",
    "frontierscience-research",
    "multichallenge",
}
FAMILIES_23 = CHAT_17 + AGENT_6


def _unpack_base_item(ik: str, vals: list[Any], fam: str) -> dict[str, Any]:
    # [cluster_key, score, weight, passed, n_tokens, is_length_stop, cheap_115, jais_4copy, runaway_strict, stop_reason, merged_110, empty_final]
    return {
        "bench": fam,
        "item_key": ik,
        "cluster_key": str(vals[0]),
        "score": float(vals[1]),
        "weight": float(vals[2]),
        "passed": bool(vals[3]),
        "n_tokens": int(vals[4]),
        "is_length_stop": bool(vals[5]),
        "cheap_115": bool(vals[6]),
        "jais_4copy": bool(vals[7]),
        "runaway_strict": bool(vals[8]),
        "stop_reason": str(vals[9]),
        "merged_boundary_110": bool(vals[10]),
        "empty_final_content": bool(vals[11]),
        "prompt_tokens": 0,
        "prompt_text": "",
        "final_text": "",
    }


def _pair_vs_baseline(
    fam: str,
    b_meta: dict[str, Any],
    e_run: dict[str, Any],
    *,
    max_examples: int = 12,
) -> dict[str, Any]:
    b_items_raw = b_meta["items"]
    e_items = e_run["items"]
    exact_keys = sorted(set(b_items_raw) & set(e_items))
    key_mode = "exact"
    pair_list: list[tuple[str, str, str]] = [(k, k, k) for k in exact_keys]

    # When Zephyr rebuilds an evaluation corpus, the leading `dataset` hash in
    # `dataset|source_row|trial_num` can change even though `source_row|trial_num` is identical.
    min_side = min(len(b_items_raw), len(e_items))
    if min_side > 0 and len(exact_keys) < 0.5 * min_side:
        b_by_suf: dict[str, list[str]] = defaultdict(list)
        e_by_suf: dict[str, list[str]] = defaultdict(list)
        for k in b_items_raw:
            suf = k.split("|", 1)[1] if "|" in k else k
            b_by_suf[suf].append(k)
        for k in e_items:
            suf = k.split("|", 1)[1] if "|" in k else k
            e_by_suf[suf].append(k)
        suf_pairs: list[tuple[str, str, str]] = []
        for suf in sorted(set(b_by_suf) & set(e_by_suf)):
            if len(b_by_suf[suf]) == 1 and len(e_by_suf[suf]) == 1:
                suf_pairs.append((suf, b_by_suf[suf][0], e_by_suf[suf][0]))
        if len(suf_pairs) > len(pair_list):
            pair_list = suf_pairs
            key_mode = "source_row_trial_fallback"

    if not pair_list:
        return {"n_paired": 0, "key_mode": key_mode}

    clusters_p: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    wins = losses = both_pass = both_fail = 0
    tok_b = tok_e = 0
    b_runaway = e_runaway = b_cheap = e_cheap = b_jais = e_jais = b_len = e_len = b_tt = e_tt = b_turn_to = e_turn_to = 0
    b_110 = e_110 = e_empty_nonlen = b_empty_nonlen = 0
    b_stops = Counter()
    e_stops = Counter()
    loss_cats = Counter()
    near_misses = Counter()
    loss_examples: list[dict[str, Any]] = []

    for disp_k, bk, ek in pair_list:
        r0 = _unpack_base_item(bk, b_items_raw[bk], fam)
        re_row = e_items[ek]
        ck = r0["cluster_key"]
        w = r0["weight"]
        clusters_p[ck][0] += r0["score"] * w
        clusters_p[ck][1] += re_row["score"] * w
        clusters_p[ck][2] += w

        tok_b += r0["n_tokens"]
        tok_e += re_row["n_tokens"]
        b_runaway += int(r0["runaway_strict"])
        e_runaway += int(re_row["runaway_strict"])
        b_cheap += int(r0["cheap_115"])
        e_cheap += int(re_row["cheap_115"])
        b_jais += int(r0["jais_4copy"])
        e_jais += int(re_row["detectors"]["jais_4copy_char"]["hit"])
        b_len += int(r0["is_length_stop"])
        e_len += int(re_row["is_length_stop"])
        b_sr = str(r0["stop_reason"] or "")
        e_sr = str(re_row["stop_reason"] or "")
        b_stops[b_sr] += 1
        e_stops[e_sr] += 1
        b_sr_low = b_sr.lower()
        e_sr_low = e_sr.lower()
        b_is_tt = b_sr_low == "total_tool_time"
        e_is_tt = e_sr_low == "total_tool_time"
        b_is_turn_to = "timeout" in b_sr_low
        e_is_turn_to = "timeout" in e_sr_low
        b_tt += int(b_is_tt)
        e_tt += int(e_is_tt)
        b_turn_to += int(b_is_turn_to)
        e_turn_to += int(e_is_turn_to)
        b_110 += int(r0["merged_boundary_110"])
        e_110 += int(re_row["merged_boundary_110"])
        if r0["empty_final_content"] and not r0["is_length_stop"] and not b_is_tt and not b_is_turn_to:
            b_empty_nonlen += 1
        if re_row["empty_final_content"] and not re_row["is_length_stop"] and not e_is_tt and not e_is_turn_to:
            e_empty_nonlen += 1

        if r0["passed"] and re_row["passed"]:
            both_pass += 1
        elif (not r0["passed"]) and (not re_row["passed"]):
            both_fail += 1
        elif (not r0["passed"]) and re_row["passed"]:
            wins += 1
        else:
            losses += 1
            cat, flags, nm = _classify_loss(fam, r0, re_row)
            loss_cats[cat] += 1
            if nm:
                near_misses[nm] += 1
            if len(loss_examples) < max_examples:
                loss_examples.append(
                    {
                        "item_key": disp_k,
                        "cat": cat,
                        "near_miss": nm,
                        "base_tok": r0["n_tokens"],
                        "edit_tok": re_row["n_tokens"],
                        "edit_stop": re_row["stop_reason"],
                        "edit_P": re_row["period"],
                        "edit_115": re_row["cheap_115"],
                        "edit_empty": re_row["empty_final_content"],
                    }
                )

    boot = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters_p.values()])
    n_p = max(1, len(pair_list))
    return {
        "key_mode": key_mode,
        "base_run_dir": b_meta["run_dir"],
        "base_coverage": f"{b_meta['n_scored']}/{b_meta['n_total']}",
        "base_recorded_score": b_meta["primary_score_recorded"],
        "edit_recorded_score": e_run["primary_score_recorded"],
        "n_paired": len(pair_list),
        "n_clusters": len(clusters_p),
        "paired_boot": boot,
        "is_regression": boot["delta"] < 0.0,
        "paired_flips": {
            "both_pass": both_pass,
            "both_fail": both_fail,
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
            "mcnemar_p": round(_mcnemar_exact_p(wins, losses), 5),
        },
        "loops_and_stops": {
            "base_runaway_strict": round(b_runaway / n_p, 5),
            "edit_runaway_strict": round(e_runaway / n_p, 5),
            "base_cheap_115": round(b_cheap / n_p, 5),
            "edit_cheap_115": round(e_cheap / n_p, 5),
            "base_jais_4copy": round(b_jais / n_p, 5),
            "edit_jais_4copy": round(e_jais / n_p, 5),
            "base_length_stop": round(b_len / n_p, 5),
            "edit_length_stop": round(e_len / n_p, 5),
            "base_tool_timeout": round(b_tt / n_p, 5),
            "edit_tool_timeout": round(e_tt / n_p, 5),
            "base_turn_timeout": round(b_turn_to / n_p, 5),
            "edit_turn_timeout": round(e_turn_to / n_p, 5),
            "base_stop_reasons": dict(b_stops),
            "edit_stop_reasons": dict(e_stops),
        },
        "tokens": {
            "base_total": tok_b,
            "edit_total": tok_e,
            "delta_pct": round(100.0 * (tok_e - tok_b) / max(1, tok_b), 2),
        },
        "extraction_110": {
            "base_merged_110": b_110,
            "edit_merged_110": e_110,
            "base_empty_nonlen": b_empty_nonlen,
            "edit_empty_nonlen": e_empty_nonlen,
        },
        "loss_categories": dict(loss_cats),
        "format_near_misses": dict(near_misses),
        "loss_examples": loss_examples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Arm H3-orth full 23-family marin-2026-12-10 BF16 suite on 08a.")
    parser.add_argument("--h3orth-prefix", default=H3ORTH_PREFIX_08A)
    parser.add_argument("--run-prefix", default=H3ORTH_RUN_PREFIX)
    parser.add_argument("--baselines-gz", default=DEFAULT_BASELINES_GZ)
    parser.add_argument("--armd-gz", default="", help="Optional compact Arm D MXFP8 tool7200 index for matched pairing")
    parser.add_argument("--families", default="", help="Optional comma-separated subset of families to audit")
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--min-coverage", type=float, default=0.90)
    parser.add_argument("--include-in-progress", action="store_true", help="Audit any family with >=1 scored item")
    args = parser.parse_args()

    t0 = time.monotonic()
    bfs, bp = fs_factory.url_to_fs(args.baselines_gz)
    with bfs.open(bp, "rb") as f:
        baselines = json.loads(gzip.decompress(f.read()).decode("utf-8"))
    bf16_base = baselines.get("bf16", {})
    mxfp8_base = baselines.get("mxfp8_tool7200", {})
    armd_base: dict[str, Any] = {}
    if args.armd_gz:
        afs, ap = fs_factory.url_to_fs(args.armd_gz)
        with afs.open(ap, "rb") as f:
            armd_base = json.loads(gzip.decompress(f.read()).decode("utf-8")).get("armd_mxfp8_tool7200", {})

    target_fams = [x.strip() for x in args.families.split(",") if x.strip()] if args.families else FAMILIES_23

    fs8, _ = fs_factory.url_to_fs(args.h3orth_prefix.rstrip("/"))
    audited: dict[str, Any] = {}
    in_progress: dict[str, Any] = {}
    pending: list[str] = []

    for fam in target_fams:
        cand_ids = (
            [f"{args.run_prefix}a2-{fam}", f"{args.run_prefix}{fam}", f"{args.run_prefix}batch-{fam}"]
            if fam in JUDGED_CHAT_8
            else [f"{args.run_prefix}{fam}", f"{args.run_prefix}batch-{fam}", f"{args.run_prefix}a2-{fam}"]
        )
        best_cand: tuple[tuple[int, int, int], str, str, int, int] | None = None
        for cid in cand_ids:
            c_dir = f"{args.h3orth_prefix.rstrip('/')}/{cid}"
            rec_url = f"{c_dir}/record.json"
            res_url = f"{c_dir}/results"
            has_rec = fs8.exists(fs_factory.url_to_fs(rec_url)[1])
            has_res = fs8.exists(fs_factory.url_to_fs(res_url)[1])
            if not has_rec and not has_res:
                continue
            st = "in_progress"
            if has_rec:
                try:
                    st = str(getattr(read_record(rec_url), "status", "unknown"))
                except Exception:
                    try:
                        with fs8.open(fs_factory.url_to_fs(rec_url)[1], "rb") as rf:
                            st = str(json.loads(rf.read().decode("utf-8")).get("status", "record_unreadable"))
                    except Exception:
                        st = "record_unreadable"
            ns = nt = 0
            if has_res:
                try:
                    att = terminal_attempts(ReadView(res_url))
                    nt = len(att)
                    ns = sum(1 for a in att.values() if a.get("outcome") in SCORED_OUTCOMES)
                except Exception:
                    pass
            rank = (1 if st == "succeeded" else 0, ns, 1 if st != "failed" else 0)
            if best_cand is None or rank > best_cand[0]:
                best_cand = (rank, c_dir, st, ns, nt)

        if best_cand is None:
            pending.append(fam)
            continue
        _, run_dir, status, n_scored, n_total = best_cand

        exp_n = (bf16_base.get(fam) or mxfp8_base.get(fam) or {}).get("n_total", 0)
        cov = round(n_scored / exp_n, 4) if exp_n else 0.0
        ready = (status == "succeeded") or (cov >= args.min_coverage) or (args.include_in_progress and n_scored > 0)
        if not ready:
            in_progress[fam] = {"status": status, "n_scored": n_scored, "n_attempted": n_total, "n_expected": exp_n, "coverage": cov}
            continue

        cap = BENCH_CAPS.get(fam, 131072)
        e_run = _scan_run_02a(run_dir, fam, cap)
        fam_entry: dict[str, Any] = {
            "category": "agent" if fam in AGENT_6 else "chat",
            "edit_run_dir": run_dir,
            "edit_status": status,
            "edit_coverage": f"{e_run['n_scored']}/{e_run['n_total']}",
            "n_expected": exp_n,
            "primary_metric": e_run["primary_metric"],
            "edit_recorded_score": e_run["primary_score_recorded"],
        }
        if fam in bf16_base:
            fam_entry["vs_bf16"] = _pair_vs_baseline(fam, bf16_base[fam], e_run)
        if fam in mxfp8_base:
            fam_entry["vs_mxfp8_tool7200"] = _pair_vs_baseline(fam, mxfp8_base[fam], e_run)
        if fam in armd_base:
            fam_entry["vs_armd_mxfp8_tool7200"] = _pair_vs_baseline(fam, armd_base[fam], e_run)
        audited[fam] = fam_entry
        del e_run
        gc.collect()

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
        out_p = Path(iris_out) / "h3orth_23fam_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    print("H3ORTH_23FAM_BEGIN", flush=True)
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
        print(f"H3ORTH_23FAM_FAMILY {fam} {json.dumps(fdata, separators=(',', ':'))}", flush=True)
    print("H3ORTH_23FAM_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
