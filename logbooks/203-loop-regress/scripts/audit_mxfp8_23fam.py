# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""In-region cw-us-east-02a regression audit for the 23-family December MXFP8+DSpark suite.

Compares Arm D (`policy-marin-2026-12-10-tool7200-mochi-sft2-step404731-loopfix-armd-mxfp8-*`)
against the sealed unmodified SFT2 MXFP8+DSpark baseline (`sft2_mxfp8_baseline_manifest.csv`,
same policy/recipe/tool7200 clock, so the ONLY difference is the 6-head Arm D edit).

Runs entirely in-region on `cw-us-east-02a` with zero cross-region S3 traffic.
Reads exact token IDs directly from FineStore blobs (no remote tokenizer download needed).
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
from audit_arms import (
    _arc_grid_diff,
    _cheap_115_strict,
    _classify_loss,
    _extract_gpqa_letter_post_think,
    _mcnemar_exact_p,
    _paired_cluster_bootstrap,
    _parse_grading,
    _prompt_text,
)
from detectors_3way import detect_jais_4copy_char, detect_skyrl_suffix
from loop_onset import detect_strict_loop

EVALS_ROOT_02A = "s3://marin-us-east-02a/marin/evals"
DEFAULT_ARMD_PREFIX = "policy-marin-2026-12-10-tool7200-mochi-sft2-step404731-loopfix-armd-mxfp8-"
DEFAULT_OUT_S3 = "s3://marin-us-east-02a/marin/experiments/mochi-loop-v2/regressions/mxfp8_23fam_armD_vs_sft2.json"

BENCH_CAPS = {
    "genomeqa": 65536,
}


def _parse_expected_total(cov_str: str) -> int:
    m = re.search(r"/(\d+)", cov_str or "")
    return int(m.group(1)) if m else 0


def _discover_armd_runs(
    evals_root: str,
    armd_prefix: str,
    families: list[str],
    expected_totals: dict[str, int],
) -> dict[str, dict[str, Any]]:
    """List matching Arm D run dirs on 02a S3 and select the latest sealed/highest-coverage run per family."""
    fs, base = fs_factory.url_to_fs(evals_root.rstrip("/"))
    entries = fs.ls(base, detail=False)
    candidates: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        name = entry.rstrip("/").split("/")[-1]
        if not name.startswith(armd_prefix):
            continue
        rest = name[len(armd_prefix) :]
        # Match longest family prefix first (e.g. frontierscience-olympiad vs frontierscience-research)
        matched_fam = None
        for fam in sorted(families, key=len, reverse=True):
            if rest.startswith(fam + "-"):
                matched_fam = fam
                break
        if matched_fam:
            candidates[matched_fam].append(f"{evals_root.rstrip('/')}/{name}")

    selected: dict[str, dict[str, Any]] = {}
    for fam, urls in sorted(candidates.items()):
        best = None
        for url in sorted(urls):
            rec_path = f"{url}/record.json"
            res_path = f"{url}/results"
            has_rec = fs.exists(fs_factory.url_to_fs(rec_path)[1])
            has_res = fs.exists(fs_factory.url_to_fs(res_path)[1])
            status = "unknown"
            n_scored = 0
            n_total = 0
            if has_rec:
                try:
                    rec = read_record(rec_path)
                    status = str(getattr(rec, "status", "unknown"))
                except Exception:
                    status = "record_unreadable"
            if has_res:
                try:
                    reader = ReadView(res_path)
                    att = terminal_attempts(reader)
                    n_total = len(att)
                    n_scored = sum(1 for a in att.values() if a.get("outcome") in SCORED_OUTCOMES)
                except Exception:
                    pass
            exp_n = expected_totals.get(fam, 0)
            cov_vs_expected = n_scored / exp_n if exp_n > 0 else 0.0
            info = {
                "run_dir": url,
                "status": status,
                "has_record": has_rec,
                "has_results": has_res,
                "n_scored": n_scored,
                "n_attempted": n_total,
                "n_expected": exp_n,
                "coverage_vs_expected": round(cov_vs_expected, 4),
            }
            # Prefer succeeded/sealed runs, then highest n_scored
            rank = (1 if status == "succeeded" else 0, n_scored, url)
            if best is None or rank > best[0]:
                best = (rank, info)
        if best is not None:
            selected[fam] = best[1]
    return selected


def _extract_fields_notok(sample: dict[str, Any], raw_obj: dict[str, Any] | None) -> dict[str, Any]:
    """Extract token IDs, reasoning, and final content directly from FineStore blobs without a tokenizer."""
    prompt_ids: list[int] = []
    all_resp_ids: list[int] = []
    turn_resp_ids: list[list[int]] = []
    last_reasoning = ""
    last_content = ""
    all_parts: list[str] = []
    n_turns = 0
    has_structured_msg = False

    if isinstance(raw_obj, dict):
        convs = raw_obj.get("conversations") or []
        if convs:
            conv = convs[-1]
            steps = conv.get("steps") or []
            if steps:
                n_turns = len(steps)
                for idx_s, step in enumerate(steps):
                    turn = (step or {}).get("turn") or {}
                    if idx_s == 0:
                        prompt_ids = list(turn.get("prompt_token_ids") or conv.get("prompt_token_ids") or [])
                    r_ids = list(turn.get("response_token_ids") or [])
                    if r_ids:
                        turn_resp_ids.append(r_ids)
                        all_resp_ids.extend(r_ids)
                    raw_msg = (turn.get("metadata") or {}).get("evaluation_raw_message") or turn.get("message") or {}
                    if isinstance(raw_msg, dict) and (
                        "content" in raw_msg or "reasoning_content" in raw_msg or "reasoning" in raw_msg
                    ):
                        has_structured_msg = True
                        r_txt = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
                        c_txt = str(raw_msg.get("content") or "")
                        last_reasoning = r_txt
                        last_content = c_txt
                        if r_txt and c_txt:
                            all_parts.append(f"<think>\n{r_txt}\n</think>\n{c_txt}")
                        elif r_txt:
                            all_parts.append(f"<think>\n{r_txt}")
                        elif c_txt:
                            all_parts.append(c_txt)
            if not prompt_ids:
                prompt_ids = list(conv.get("prompt_token_ids") or [])
            if not all_resp_ids:
                r_ids = list(conv.get("response_token_ids") or [])
                if r_ids:
                    all_resp_ids = r_ids
                    turn_resp_ids = [r_ids]

    resp_text = "\n".join(all_parts) if all_parts else str(sample.get("output") or "")
    delim_matches = list(re.finditer(r"(</think>|</thought>|<\|end_of_thought\|>|<\|/thought\|>)", resp_text))
    merged_boundary_110 = False
    boundary_ctx = ""
    if delim_matches:
        m = delim_matches[-1]
        pre = resp_text[max(0, m.start() - 20) : m.start()]
        post = resp_text[m.end() : m.end() + 40]
        boundary_ctx = f"{pre!r} | {m.group(0)} | {post!r}"
        if pre and post and pre[-1].isalnum() and post[0].isalnum():
            merged_boundary_110 = True

    if has_structured_msg:
        final_text = last_content.strip()
        reasoning_text = last_reasoning.strip()
        has_end_think = bool(delim_matches) or bool(final_text)
    else:
        if delim_matches:
            has_end_think = True
            reasoning_text = resp_text[: delim_matches[-1].start()].replace("<think>", "").strip()
            final_text = resp_text[delim_matches[-1].end() :].strip()
        elif resp_text.lstrip().startswith("<think>"):
            has_end_think = False
            reasoning_text = resp_text.lstrip()[len("<think>") :].strip()
            final_text = ""
        else:
            has_end_think = True
            reasoning_text = ""
            final_text = resp_text.strip()

    return {
        "prompt_ids": prompt_ids,
        "resp_ids": all_resp_ids,
        "turn_resp_ids": turn_resp_ids,
        "n_turns": max(1, n_turns),
        "resp_text": resp_text,
        "reasoning_text": reasoning_text,
        "final_text": final_text,
        "has_end_think": has_end_think,
        "merged_boundary_110": merged_boundary_110,
        "boundary_ctx": boundary_ctx[:160],
        "empty_final_content": not bool(final_text),
    }


def _scan_run_02a(run_dir: str, bench: str, cap: int) -> dict[str, Any]:
    run_dir = run_dir.rstrip("/")
    if run_dir.endswith("/record.json"):
        run_dir = run_dir[: -len("/record.json")]
    elif run_dir.endswith("/results"):
        run_dir = run_dir[: -len("/results")]

    results_path = f"{run_dir}/results"
    fs_r, rec_p = fs_factory.url_to_fs(f"{run_dir}/record.json")
    if fs_r.exists(rec_p):
        try:
            rec = read_record(f"{run_dir}/record.json")
            if rec.results_path:
                results_path = rec.results_path
        except Exception:
            pass

    reader = ReadView(results_path)
    attempts = terminal_attempts(reader)
    scores_map = benchmark_scores(reader, include_trials=True)
    _, bench_score = max(scores_map.items(), key=lambda kv: kv[1].coverage.n_scored)
    primary_metric = str(bench_score.protocol.primary_metric)
    primary_score_recorded = float(bench_score.metrics.get(primary_metric, 0.0))
    primary_trials = bench_score.primary_trials or {}
    samples_by_key = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}

    n_total = len(attempts)
    scored_keys = [k for k, a in sorted(attempts.items()) if a.get("outcome") in SCORED_OUTCOMES]
    n_infra = n_total - len(scored_keys)

    blob_names = [attempts[k]["result_blob"] for k in scored_keys if attempts[k].get("result_blob")]
    blobs: dict[str, bytes] = {}
    for i in range(0, len(blob_names), 256):
        try:
            blobs.update(reader.read_blobs(blob_names[i : i + 256]))
        except Exception:
            pass

    items: dict[str, dict[str, Any]] = {}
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

        tf = _extract_fields_notok(sample, raw_obj)
        resp_ids = tf["resp_ids"]
        resp_text = tf["resp_text"]
        comp_tok = attempt.get("completion_tokens")
        n_tok = int(comp_tok) if comp_tok is not None else len(resp_ids)
        fr = str(attempt.get("stop_reason") or sample.get("finish_reason") or "unknown")
        is_len = (fr == "length") or (tf["n_turns"] == 1 and n_tok >= cap - 64)

        best_m = None
        best_sky8 = detect_skyrl_suffix([], minimum_occurrences=8)
        best_sky4 = detect_skyrl_suffix([], minimum_occurrences=4)
        for tr_ids in tf["turn_resp_ids"]:
            m_t = detect_strict_loop(tr_ids)
            if m_t is not None and (best_m is None or m_t.run_len > best_m.run_len):
                best_m = m_t
            s8 = detect_skyrl_suffix(tr_ids, minimum_occurrences=8)
            if s8.hit and not best_sky8.hit:
                best_sky8 = s8
            s4 = detect_skyrl_suffix(tr_ids, minimum_occurrences=4)
            if s4.hit and not best_sky4.hit:
                best_sky4 = s4
        jais = detect_jais_4copy_char(resp_text)
        cheap = _cheap_115_strict(resp_text)

        p_entry = primary_trials.get(k)
        score_f = float(p_entry[0]) if p_entry is not None else 0.0
        weight_f = float(p_entry[1]) if (p_entry is not None and len(p_entry) > 1) else 1.0
        passed = score_f >= 0.5

        gp = _parse_grading(sample)
        indep_gpqa = _extract_gpqa_letter_post_think(tf["final_text"]) if bench == "gpqa-diamond" else None
        gpqa_mismatch = False
        if bench == "gpqa-diamond" and gp.get("expected") and tf["has_end_think"] and not is_len:
            gl = re.sub(r"[^A-D]", "", str(gp["expected"]).upper())[:1]
            if gl and indep_gpqa is not None and (indep_gpqa == gl) != passed:
                gpqa_mismatch = True

        ik = f"{dataset}|{source_row}|{trial_num}"
        items[ik] = {
            "bench": bench,
            "item_key": ik,
            "cluster_key": f"{dataset}|{source_row}",
            "task_id": str(attempt["task_id"]),
            "score": score_f,
            "weight": weight_f,
            "passed": passed,
            "n_turns": tf["n_turns"],
            "has_exact_repeat": best_m is not None,
            "runaway_strict": bool(best_m is not None and (is_len or cheap)),
            "cheap_115": cheap,
            "period": int(best_m.period) if best_m is not None else None,
            "onset_resp": int(best_m.onset_resp) if best_m is not None else None,
            "detectors": {
                "exact_198": {
                    "hit": best_m is not None,
                    "onset": int(best_m.onset_resp) if best_m is not None else None,
                    "period": int(best_m.period) if best_m is not None else None,
                },
                "skyrl_suffix_8": {"hit": best_sky8.hit, "onset": best_sky8.onset, "period": best_sky8.period},
                "skyrl_suffix_4": {"hit": best_sky4.hit, "onset": best_sky4.onset, "period": best_sky4.period},
                "jais_4copy_char": {"hit": jais.hit, "onset": jais.onset, "period": jais.period},
            },
            "stop_reason": fr,
            "is_length_stop": is_len,
            "prompt_tokens": len(tf["prompt_ids"]),
            "n_tokens": n_tok,
            "has_end_think": tf["has_end_think"],
            "merged_boundary_110": tf["merged_boundary_110"],
            "boundary_ctx": tf["boundary_ctx"],
            "empty_final_content": tf["empty_final_content"],
            "gpqa_extraction_mismatch": gpqa_mismatch,
            "indep_gpqa_post_think": indep_gpqa,
            "prompt_text": _prompt_text(sample),
            "final_text": tf["final_text"],
            "reasoning_tail": tf["reasoning_text"][-600:],
            "grading_parsed": gp,
        }

    return {
        "run_dir": run_dir,
        "primary_metric": primary_metric,
        "primary_score_recorded": round(primary_score_recorded, 5),
        "n_total": n_total,
        "n_scored": len(scored_keys),
        "n_infra_error": n_infra,
        "items": items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit 23-family Arm D vs SFT2 MXFP8+DSpark on cw-us-east-02a.")
    parser.add_argument(
        "--baseline-json",
        default="logbooks/203-loop-regress/configs/sft2_mxfp8_baseline_manifest.json",
    )
    parser.add_argument("--evals-root", default=EVALS_ROOT_02A)
    parser.add_argument("--armd-prefix", default=DEFAULT_ARMD_PREFIX)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    parser.add_argument("--min-coverage", type=float, default=0.90, help="Only audit Arm D cells at >= this coverage or status==succeeded")
    parser.add_argument("--max-examples-per-family", type=int, default=15)
    args = parser.parse_args()

    t0 = time.monotonic()
    baseline_rows: dict[str, dict[str, str]] = {}
    for row in json.loads(Path(args.baseline_json).read_text(encoding="utf-8")):
        fam = row["family"].strip()
        if fam == "tb2-bf16-tool-clock-ablation":
            continue
        baseline_rows[fam] = row

    families = list(baseline_rows.keys())
    expected_totals = {fam: _parse_expected_total(row.get("coverage", "")) for fam, row in baseline_rows.items()}
    discovered = _discover_armd_runs(args.evals_root, args.armd_prefix, families, expected_totals)

    family_results: dict[str, Any] = {}
    in_progress: dict[str, Any] = {}
    missing: list[str] = []

    for fam in families:
        if fam not in discovered:
            missing.append(fam)
            continue
        info = discovered[fam]
        cov = info["coverage_vs_expected"]
        if info["status"] != "succeeded" and cov < args.min_coverage:
            in_progress[fam] = info
            continue

        cap = BENCH_CAPS.get(fam, 131072)
        b_run = _scan_run_02a(baseline_rows[fam]["s3_uri"], fam, cap)
        e_run = _scan_run_02a(info["run_dir"], fam, cap)
        b_items, e_items = b_run["items"], e_run["items"]
        keys = sorted(set(b_items) & set(e_items))

        clusters_p: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        wins = losses = both_pass = both_fail = 0
        tok_b = tok_e = 0
        b_runaway = e_runaway = b_cheap = e_cheap = b_jais = e_jais = b_len = e_len = b_tt = e_tt = 0
        b_110 = e_110 = e_empty_nonlen = 0
        loss_cats = Counter()
        near_misses = Counter()
        loss_examples: list[dict[str, Any]] = []

        for k in keys:
            r0, re_row = b_items[k], e_items[k]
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
            b_jais += int(r0["detectors"]["jais_4copy_char"]["hit"])
            e_jais += int(re_row["detectors"]["jais_4copy_char"]["hit"])
            b_len += int(r0["is_length_stop"])
            e_len += int(re_row["is_length_stop"])
            b_sr_low = str(r0["stop_reason"] or "").lower()
            e_sr_low = str(re_row["stop_reason"] or "").lower()
            b_tt += int(b_sr_low == "total_tool_time")
            e_tt += int(e_sr_low == "total_tool_time")
            b_110 += int(r0["merged_boundary_110"])
            e_110 += int(re_row["merged_boundary_110"])
            if re_row["empty_final_content"] and not re_row["is_length_stop"] and e_sr_low != "total_tool_time" and "timeout" not in e_sr_low:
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
                if len(loss_examples) < args.max_examples_per_family:
                    g0, ge = r0["grading_parsed"], re_row["grading_parsed"]
                    loss_examples.append(
                        {
                            "short_key": k.split("|", 1)[1] if "|" in k else k,
                            "task_id": r0["task_id"],
                            "loss_category": cat,
                            "format_near_miss": nm,
                            "systematic_flags": flags,
                            "prompt_tokens": r0["prompt_tokens"],
                            "base_tokens": r0["n_tokens"],
                            "edit_tokens": re_row["n_tokens"],
                            "edit_stop_reason": re_row["stop_reason"],
                            "edit_period": re_row["period"],
                            "edit_onset": re_row["onset_resp"],
                            "gold_answer": g0.get("expected") or ge.get("expected"),
                            "base_extracted": g0.get("stored_extracted"),
                            "edit_extracted": ge.get("stored_extracted"),
                            "ifbench_failed_strict": [t for t, v in ge.get("strict_per_type", {}).items() if v < 1.0 - 1e-6],
                            "arc_grid_diff": _arc_grid_diff(r0["final_text"], re_row["final_text"]) if fam == "arc-agi-2" else None,
                            "pdbthink_schema": (ge.get("pdbthink_row") or {}).get("answer_schema"),
                            "prompt_head": r0["prompt_text"][:400],
                            "base_final": r0["final_text"][:400],
                            "edit_final": re_row["final_text"][:400],
                        }
                    )

        n_p = max(1, len(keys))
        boot = _paired_cluster_bootstrap([(v[0], v[1], v[2]) for v in clusters_p.values()])
        family_results[fam] = {
            "category": baseline_rows[fam]["category"],
            "flagged_9": baseline_rows[fam]["flagged_9"],
            "primary_metric": b_run["primary_metric"],
            "base_run_dir": b_run["run_dir"],
            "edit_run_dir": e_run["run_dir"],
            "edit_status": info["status"],
            "base_coverage": f"{b_run['n_scored']}/{b_run['n_total']}",
            "edit_coverage": f"{e_run['n_scored']}/{e_run['n_total']}",
            "base_recorded_score": b_run["primary_score_recorded"],
            "edit_recorded_score": e_run["primary_score_recorded"],
            "n_paired": len(keys),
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
            },
            "tokens": {
                "base_total": tok_b,
                "edit_total": tok_e,
                "delta_pct": round(100.0 * (tok_e - tok_b) / max(1, tok_b), 2),
            },
            "extraction_110": {
                "base_merged_110": b_110,
                "edit_merged_110": e_110,
                "edit_empty_nonlen": e_empty_nonlen,
            },
            "loss_categories": dict(loss_cats),
            "format_near_misses": dict(near_misses),
            "loss_examples": loss_examples,
        }

    report = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_sealed_audited": len(family_results),
        "n_in_progress": len(in_progress),
        "n_missing": len(missing),
        "in_progress": in_progress,
        "missing": missing,
        "families": family_results,
    }
    raw = json.dumps(report, indent=2).encode("utf-8")
    ofs, op = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(op, "wb") as f:
        f.write(raw)
    print(f"Wrote {args.out_s3} ({len(raw)} bytes)", flush=True)

    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_p = Path(iris_out) / "mxfp8_23fam_armD_vs_sft2.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)

    # Print compact untruncated summary (without bulky raw text previews)
    compact = {
        "elapsed_sec": report["elapsed_sec"],
        "n_sealed_audited": report["n_sealed_audited"],
        "n_in_progress": report["n_in_progress"],
        "n_missing": report["n_missing"],
        "in_progress": report["in_progress"],
        "missing": report["missing"],
        "families": {
            fam: {k: v for k, v in fdata.items() if k != "loss_examples"}
            for fam, fdata in family_results.items()
        },
    }
    print("MXFP8_23FAM_SUMMARY_BEGIN", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    print("MXFP8_23FAM_SUMMARY_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
