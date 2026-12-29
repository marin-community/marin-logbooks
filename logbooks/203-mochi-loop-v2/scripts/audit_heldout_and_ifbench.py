# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Zero-compute paired regression audit for held-out (livecodebench, pdbthink) 0 vs D
AND symmetric IFBench subtype (repeat / format / count / words / sentence) breakdown on #198 0/C/D.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rigging.filesystem.factory as fs_factory
from evalrecords.records import read_record
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    benchmark_scores,
    logical_samples,
    terminal_attempts,
)
from finestore.reader import ReadView

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item1_audit_0CD import _cheap_115_strict, _split_reasoning_and_content
from loop_onset import detect_strict_loop
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer, reconstruct_tokens

HELDOUT_MANIFEST = {
    "arm0-heldout": {
        "livecodebench": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-arm0-heldout-s0-r2-livecodebench",
        "pdbthink": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-arm0-heldout-s0-r2-pdbthink",
    },
    "armD-heldout": {
        "livecodebench": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-armD-heldout-s0-r2-livecodebench",
        "pdbthink": "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-armD-heldout-s0-r2-pdbthink",
    },
}

IFBENCH_URLS = {
    "0": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-ifbench",
    "C": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-armC-brake-boost-ifbench",
    "D": "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-armD-pushpull-L46-ifbench",
}

OUT_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/analysis/audit_heldout_and_ifbench.json"


def _prompt_text(sample: dict[str, Any]) -> str:
    pt = str(sample.get("prompt_text") or "")
    if not pt and sample.get("prompt_messages"):
        pt = "\n".join(str(m.get("content") or "") for m in sample["prompt_messages"])
    return pt


def _load_run(tok: Any, run_dir: str, bench: str) -> dict[str, dict[str, Any]]:
    run_dir = run_dir.rstrip("/")
    rec = read_record(f"{run_dir}/record.json")
    reader = ReadView(rec.results_path or f"{run_dir}/results")
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    cap = 65536 if bench == "genomeqa" else 131072
    rows: dict[str, dict[str, Any]] = {}
    for k in scored_keys:
        attempt = attempts[k]
        dataset, source_row, trial_num = k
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
        prompt_ids, resp_ids, _, resp_text = reconstruct_tokens(tok, sample, raw_obj)
        if not resp_text and resp_ids:
            resp_text = tok.decode(resp_ids, skip_special_tokens=False)
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        is_len = (fr == "length") or (n_tok >= cap - 64)
        cheap = _cheap_115_strict(resp_text)
        m = detect_strict_loop(resp_ids)
        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        passed = score_f >= 0.5
        rc = _split_reasoning_and_content(resp_text, raw_obj)
        pt = _prompt_text(sample)
        ik = f"{dataset}|{source_row}|{trial_num}"
        rows[ik] = {
            "bench": bench,
            "item_key": ik,
            "task_id": str(attempt["task_id"]),
            "score": score_f,
            "passed": passed,
            "has_exact_repeat": m is not None,
            "runaway_strict": bool(m is not None and (is_len or cheap)),
            "cheap_115": cheap,
            "period": int(m.period) if m is not None else None,
            "onset_resp": int(m.onset_resp) if m is not None else None,
            "stop_reason": fr,
            "is_length_stop": is_len,
            "prompt_tokens": len(prompt_ids),
            "n_tokens": n_tok,
            "merged_boundary_110": rc["merged_boundary_110"],
            "empty_final_content": rc["empty_final_content"],
            "prompt_head": pt[:450],
            "final_text": rc["final_text"][:450],
            "grading_raw": sample.get("grading"),
            "grading_preview": json.dumps(sample.get("grading"), default=str)[:450],
        }
    return rows


def audit_heldout(tok: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bench in ("livecodebench", "pdbthink"):
        r0 = _load_run(tok, HELDOUT_MANIFEST["arm0-heldout"][bench], bench)
        rd = _load_run(tok, HELDOUT_MANIFEST["armD-heldout"][bench], bench)
        keys = sorted(set(r0) & set(rd))
        both_pass = both_fail = only_0 = only_d = 0
        losses_nonrep: list[dict[str, Any]] = []
        losses_all: list[dict[str, Any]] = []
        gains: list[dict[str, Any]] = []
        for k in keys:
            a, b = r0[k], rd[k]
            if a["passed"] and b["passed"]:
                both_pass += 1
            elif (not a["passed"]) and (not b["passed"]):
                both_fail += 1
            elif a["passed"] and (not b["passed"]):
                only_0 += 1
                if b["merged_boundary_110"]:
                    cat = "extraction_or_delimiter_artifact"
                elif b["runaway_strict"]:
                    cat = "edited_new_runaway_loop"
                elif b["is_length_stop"]:
                    cat = "edited_length_stop_truncation"
                elif b["empty_final_content"]:
                    cat = "edited_empty_final_content"
                elif a["n_tokens"] >= 500 and b["n_tokens"] < 0.5 * a["n_tokens"]:
                    cat = "edited_early_stop_or_short"
                else:
                    cat = "edited_clean_wrong_answer"
                item = {
                    "bench": bench,
                    "item_key": k,
                    "task_id": a["task_id"],
                    "baseline_non_repeating": not a["has_exact_repeat"],
                    "loss_category": cat,
                    "prompt_tokens": a["prompt_tokens"],
                    "arm0_tokens": a["n_tokens"],
                    "edited_tokens": b["n_tokens"],
                    "edited_stop_reason": b["stop_reason"],
                    "edited_has_exact_repeat": b["has_exact_repeat"],
                    "edited_runaway_strict": b["runaway_strict"],
                    "edited_period": b["period"],
                    "edited_onset": b["onset_resp"],
                    "merged_boundary_110": b["merged_boundary_110"],
                    "prompt_preview": a["prompt_head"],
                    "arm0_final_preview": a["final_text"],
                    "edited_final_preview": b["final_text"],
                    "grading_preview_edited": b["grading_preview"],
                }
                losses_all.append(item)
                if not a["has_exact_repeat"]:
                    losses_nonrep.append(item)
            else:
                only_d += 1
                gains.append(
                    {
                        "item_key": k,
                        "arm0_runaway": a["runaway_strict"],
                        "arm0_length_stop": a["is_length_stop"],
                        "arm0_period": a["period"],
                        "arm0_tokens": a["n_tokens"],
                        "armD_tokens": b["n_tokens"],
                    }
                )

        def _arm_stats(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
            n = len(rows)
            return {
                "n": n,
                "mean_score": round(sum(r["score"] for r in rows.values()) / max(1, n), 5),
                "pass_rate": round(sum(r["passed"] for r in rows.values()) / max(1, n), 5),
                "exact_repeat_rate": round(sum(r["has_exact_repeat"] for r in rows.values()) / max(1, n), 5),
                "runaway_strict_rate": round(sum(r["runaway_strict"] for r in rows.values()) / max(1, n), 5),
                "length_stop_rate": round(sum(r["is_length_stop"] for r in rows.values()) / max(1, n), 5),
                "non_strict_length_stop_rate": round(
                    sum(r["is_length_stop"] and (not r["runaway_strict"]) for r in rows.values()) / max(1, n),
                    5,
                ),
                "total_tokens": sum(r["n_tokens"] for r in rows.values()),
            }

        out[bench] = {
            "n_paired": len(keys),
            "arm0_stats": _arm_stats(r0),
            "armD_stats": _arm_stats(rd),
            "paired_table": {
                "both_pass": both_pass,
                "both_fail": both_fail,
                "only_arm0_pass_D_loses": only_0,
                "only_armD_pass_D_gains": only_d,
                "net_D_minus_0": only_d - only_0,
                "gains_from_arm0_runaway": sum(1 for g in gains if g["arm0_runaway"]),
                "gains_from_arm0_length_stop": sum(1 for g in gains if g["arm0_length_stop"]),
            },
            "loss_categories_all": dict(Counter(x["loss_category"] for x in losses_all)),
            "loss_categories_nonrep": dict(Counter(x["loss_category"] for x in losses_nonrep)),
            "losses_nonrep_items": losses_nonrep,
        }
    return out


def audit_ifbench_subtypes(tok: Any) -> dict[str, Any]:
    by_arm = {a: _load_run(tok, url, "ifbench") for a, url in IFBENCH_URLS.items()}
    keys = sorted(set(by_arm["0"]) & set(by_arm["C"]) & set(by_arm["D"]))

    def _per_type_metrics(row: dict[str, Any]) -> dict[str, float]:
        g = row.get("grading_raw") or {}
        if not isinstance(g, dict):
            return {}
        det = g.get("detail")
        if isinstance(det, str):
            try:
                det = json.loads(det)
            except Exception:
                return {}
        if not isinstance(det, dict):
            return {}
        inner = det.get("detail") or det
        metrics = inner.get("metrics") if isinstance(inner, dict) else {}
        if not isinstance(metrics, dict):
            return {}
        return {k.replace("strict_per_type:", ""): float(v) for k, v in metrics.items() if k.startswith("strict_per_type:")}

    subtypes: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n_items": 0,
            "0_pass_sum": 0.0,
            "C_pass_sum": 0.0,
            "D_pass_sum": 0.0,
            "C_gains_items": 0,
            "C_losses_items": 0,
            "D_gains_items": 0,
            "D_losses_items": 0,
            "D_losses_clean_nonloop": 0,
            "D_gains_from_0_loop": 0,
        }
    )

    stairs_summary: dict[str, Any] = {"n": 0, "0_pass": 0, "C_pass": 0, "D_pass": 0, "items": []}
    repeat_items: list[dict[str, Any]] = []

    for k in keys:
        r0, rc, rd = by_arm["0"][k], by_arm["C"][k], by_arm["D"][k]
        m0, mc, md = _per_type_metrics(r0), _per_type_metrics(rc), _per_type_metrics(rd)
        all_t = sorted(set(m0) | set(mc) | set(md))
        if "create stairs" in r0["prompt_head"].lower():
            stairs_summary["n"] += 1
            stairs_summary["0_pass"] += int(r0["passed"])
            stairs_summary["C_pass"] += int(rc["passed"])
            stairs_summary["D_pass"] += int(rd["passed"])
            stairs_summary["items"].append(
                {
                    "key": k.split("|")[1] if "|" in k else k,
                    "0": r0["passed"],
                    "C": rc["passed"],
                    "D": rd["passed"],
                    "0_loop": r0["runaway_strict"],
                    "C_loop": rc["runaway_strict"],
                    "D_loop": rd["runaway_strict"],
                }
            )
        for t in all_t:
            v0, vc, vd = m0.get(t, 0.0), mc.get(t, 0.0), md.get(t, 0.0)
            st = subtypes[t]
            st["n_items"] += 1
            st["0_pass_sum"] += v0
            st["C_pass_sum"] += vc
            st["D_pass_sum"] += vd
            if vc > v0 + 1e-6:
                st["C_gains_items"] += 1
            elif vc < v0 - 1e-6:
                st["C_losses_items"] += 1
            if vd > v0 + 1e-6:
                st["D_gains_items"] += 1
                if r0["runaway_strict"] or r0["is_length_stop"]:
                    st["D_gains_from_0_loop"] += 1
            elif vd < v0 - 1e-6:
                st["D_losses_items"] += 1
                if (not rd["runaway_strict"]) and (not rd["is_length_stop"]):
                    st["D_losses_clean_nonloop"] += 1
            if t == "repeat":
                repeat_items.append(
                    {
                        "key": k.split("|")[1] if "|" in k else k,
                        "0": v0,
                        "C": vc,
                        "D": vd,
                        "0_stop": r0["stop_reason"],
                        "C_stop": rc["stop_reason"],
                        "D_stop": rd["stop_reason"],
                        "prompt_head": r0["prompt_head"][:160],
                    }
                )

    formatted_subtypes = {}
    for t, st in sorted(subtypes.items()):
        n = max(1, st["n_items"])
        formatted_subtypes[t] = {
            **st,
            "0_rate": round(st["0_pass_sum"] / n, 4),
            "C_rate": round(st["C_pass_sum"] / n, 4),
            "D_rate": round(st["D_pass_sum"] / n, 4),
            "D_minus_0_pp": round(100.0 * (st["D_pass_sum"] - st["0_pass_sum"]) / n, 2),
        }
    return {
        "n_paired_ifbench": len(keys),
        "by_subtype": formatted_subtypes,
        "stairs_subset": stairs_summary,
        "repeat_subtype_items": repeat_items,
    }


def main() -> int:
    t0 = time.time()
    tok = download_tokenizer(MOCHI_SFT2_HF_S3, Path("/tmp/mochi_tok"))
    out = {
        "elapsed_sec": None,
        "heldout_0_vs_D": audit_heldout(tok),
        "ifbench_subtype_0CD": audit_ifbench_subtypes(tok),
    }
    out["elapsed_sec"] = round(time.time() - t0, 2)
    payload = json.dumps(out, indent=2)
    fs, path = fs_factory.url_to_fs(OUT_S3)
    with fs.open(path, "wb") as f:
        f.write(payload.encode("utf-8"))
    print("HELDOUT_IFBENCH_AUDIT_BEGIN")
    print(payload)
    print("HELDOUT_IFBENCH_AUDIT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
