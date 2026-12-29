# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compute exact counterfactual EOT-truncated MRCR scores on the completed pre-fix archives.

Reads the published MRCR corpus via EvaluationCorpus to recover the exact (expected, nonce)
for every evaluated task_id, then applies taskcompendium's exact `grade_nonce_similarity`
after truncating each response at the first `<|eot_id|>` / `<|start_header_id|>` / `<|end_of_text|>`.
Also reports paired deltas with 95% CIs and the exact share of `stop_reason=length` items that
were valid answers (`eot_score >= 0.5`) vs cap mid-answer (`eot_score < 0.5`).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from typing import Any

from evalrecords.records import EvalRunRecord, RunStatus, read_record, record_path
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import SCORED_OUTCOMES, logical_samples, terminal_attempts
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import EvaluationCorpus
from taskcompendium.grader import grader_config
from taskcompendium.importers.evalchemy.scorers.long_context import grade_nonce_similarity

DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/evals"
MRCR_WINDOWS = ("mrcr-32k", "mrcr-65k", "mrcr-128k", "mrcr-256k")
EOT_MARKERS = ("<|eot_id|>", "<|start_header_id|>", "<|end_of_text|>")
Z_95 = 1.959963984540054


def _truncate_at_eot(text: str) -> tuple[str, bool]:
    earliest = len(text)
    hit = False
    for marker in EOT_MARKERS:
        pos = text.find(marker)
        if pos != -1 and pos < earliest:
            earliest = pos
            hit = True
    return (text[:earliest], True) if hit else (text, False)


def _discover_mrcr(records_prefix: str, group_prefix: str) -> dict[str, tuple[EvalRunRecord, str]]:
    root = StoragePath(records_prefix)
    token = f"{group_prefix}-"
    cands: dict[str, list[tuple[EvalRunRecord, str]]] = defaultdict(list)
    for child in root.ls():
        name = child.name.rstrip("/")
        if not name.startswith(token):
            continue
        rpath = record_path(records_prefix, name)
        if not StoragePath(rpath).exists():
            continue
        rec = read_record(rpath)
        if rec.status != RunStatus.SUCCEEDED:
            continue
        for w in MRCR_WINDOWS:
            if f"-{w}-" in name:
                cands[w].append((rec, rpath))
                break
    out: dict[str, tuple[EvalRunRecord, str]] = {}
    for w, items in cands.items():
        items.sort(key=lambda x: x[0].created_at)
        out[w] = items[-1]
    return out


def _corpus_gold_map(run_obj: dict[str, Any], wanted_rows: set[str]) -> dict[str, tuple[str, str]]:
    """Map task_id -> (expected, nonce) from the archive's bound evaluation corpus."""
    gold: dict[str, tuple[str, str]] = {}
    for entry in run_obj["datasets"]:
        # Locate corpus root from entry metadata
        corpus_root = (
            entry.get("root")
            or entry.get("corpus_root")
            or entry.get("path")
            or entry.get("dataset_path")
            or (entry.get("manifest") or {}).get("root")
        )
        if not corpus_root:
            # Fallback: scan entry values for an s3:// corpus path
            for v in entry.values():
                if isinstance(v, str) and v.startswith(("s3://", "gs://")):
                    corpus_root = v
                    break
        if not corpus_root:
            raise ValueError(f"Could not locate corpus root in RUN_OBJECT dataset keys: {sorted(entry.keys())}")
        corpus = EvaluationCorpus(corpus_root)
        for case in corpus.cases(source_rows=wanted_rows):
            cfg = grader_config(case.task)
            gold[case.task.id] = (str(cfg["expected"]), str(cfg["nonce"]))
    return gold


def _rescore_one(record: EvalRunRecord) -> dict[str, Any]:
    reader = ReadView(record.results_path)
    run_blob = reader.read_blob(RUN_OBJECT)
    assert run_blob is not None
    run_obj = json.loads(run_blob)

    attempts = terminal_attempts(
        reader,
        columns=("dataset", "source_row", "task_id", "trial", "retry", "phase", "outcome", "stop_reason"),
    )
    scored: dict[tuple[str, str], dict] = {}
    wanted_rows: set[str] = set()
    for row in attempts.values():
        if row["outcome"] not in SCORED_OUTCOMES:
            continue
        scored[(f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"])] = row
        wanted_rows.add(row["source_row"])

    gold_map = _corpus_gold_map(run_obj, wanted_rows)

    raw_by_row: dict[str, float] = {}
    eot_by_row: dict[str, float] = {}
    n_len = 0
    n_len_eot = 0
    n_len_valid_ge_05 = 0
    n_len_valid_ge_08 = 0
    n_len_mid_lt_05 = 0
    n_stop = 0
    stop_scores: list[float] = []
    len_eot_scores: list[float] = []

    for s in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading", "output")):
        tkey = (s["trial_id"], s["doc_id"])
        att = scored.get(tkey)
        if att is None:
            continue
        tid = att["task_id"]
        if tid not in gold_map:
            continue
        expected, nonce = gold_map[tid]
        resp = str(s.get("output") or "")
        observed = dict(s["metrics"] or {})
        raw_s = float(observed.get("accuracy", (s["grading"] or {}).get("score", 0.0)))
        trunc, has_eot = _truncate_at_eot(resp)
        reward = grade_nonce_similarity(expected, nonce, trunc)
        eot_s = float(reward.reward)

        sr = att["source_row"]
        raw_by_row[sr] = raw_s
        eot_by_row[sr] = eot_s

        if att.get("stop_reason") == "length":
            n_len += 1
            n_len_eot += int(has_eot)
            len_eot_scores.append(eot_s)
            if eot_s >= 0.5:
                n_len_valid_ge_05 += 1
            else:
                n_len_mid_lt_05 += 1
            if eot_s >= 0.8:
                n_len_valid_ge_08 += 1
        else:
            n_stop += 1
            stop_scores.append(raw_s)

    n = len(raw_by_row)
    raw_vals = list(raw_by_row.values())
    eot_vals = list(eot_by_row.values())
    raw_mean = statistics.fmean(raw_vals)
    eot_mean = statistics.fmean(eot_vals)
    eot_se = math.sqrt(sum((v - eot_mean) ** 2 for v in eot_vals) / (n * (n - 1))) if n > 1 else 0.0
    return {
        "n": n,
        "raw_mean": round(raw_mean, 4),
        "eot_mean": round(eot_mean, 4),
        "eot_ci_low": round(max(0.0, eot_mean - Z_95 * eot_se), 4),
        "eot_ci_high": round(min(1.0, eot_mean + Z_95 * eot_se), 4),
        "n_stop": n_stop,
        "stop_mean": round(statistics.fmean(stop_scores), 4) if stop_scores else None,
        "n_len": n_len,
        "n_len_eot": n_len_eot,
        "len_eot_mean": round(statistics.fmean(len_eot_scores), 4) if len_eot_scores else None,
        "len_valid_ge_05_pct_of_all": round(100.0 * n_len_valid_ge_05 / n, 2),
        "len_valid_ge_05_pct_of_len": round(100.0 * n_len_valid_ge_05 / max(1, n_len), 2),
        "len_valid_ge_08_pct_of_len": round(100.0 * n_len_valid_ge_08 / max(1, n_len), 2),
        "len_mid_lt_05_pct_of_all": round(100.0 * n_len_mid_lt_05 / n, 2),
        "eot_by_row": eot_by_row,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--pre-group", default="mochilce-mochi-base-step390251-merged")
    parser.add_argument("--post-group", default="mochilce-mochi-base-step393491")
    args = parser.parse_args()

    configure_coreweave_s3()
    pre_recs = _discover_mrcr(args.records_prefix, args.pre_group)
    post_recs = _discover_mrcr(args.records_prefix, args.post_group)

    out: dict[str, Any] = {}
    lines = [
        "### Counterfactual MRCR Rescore (Truncated at First `<|eot_id|>` / `<|start_header_id|>`)",
        "",
        "| Window | Pre raw -> EOT-trunc (95% CI) | Post raw -> EOT-trunc (95% CI) | Paired EOT-trunc Δ (95% CI) | Len-stop valid `>=0.5` (pre / post, % of len) | Len-stop valid `>=0.8` (pre / post, % of len) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for w in MRCR_WINDOWS:
        a = _rescore_one(pre_recs[w][0])
        b = _rescore_one(post_recs[w][0])
        shared = sorted(a["eot_by_row"].keys() & b["eot_by_row"].keys())
        diffs = [b["eot_by_row"][k] - a["eot_by_row"][k] for k in shared]
        md = statistics.fmean(diffs)
        sd = math.sqrt(sum((d - md) ** 2 for d in diffs) / (len(diffs) * (len(diffs) - 1)))
        d_lo, d_hi = md - Z_95 * sd, md + Z_95 * sd

        a_clean = {k: v for k, v in a.items() if k != "eot_by_row"}
        b_clean = {k: v for k, v in b.items() if k != "eot_by_row"}
        out[w] = {
            "pre": a_clean,
            "post": b_clean,
            "paired_n": len(shared),
            "paired_eot_delta": round(md, 4),
            "paired_eot_ci_low": round(d_lo, 4),
            "paired_eot_ci_high": round(d_hi, 4),
        }
        lines.append(
            f"| `{w}` | {100*a['raw_mean']:.1f}% -> **{100*a['eot_mean']:.1f}%** [{100*a['eot_ci_low']:.1f}, {100*a['eot_ci_high']:.1f}] "
            f"| {100*b['raw_mean']:.1f}% -> **{100*b['eot_mean']:.1f}%** [{100*b['eot_ci_low']:.1f}, {100*b['eot_ci_high']:.1f}] "
            f"| **{100*md:+.1f} pp** ([{100*d_lo:+.1f}, {100*d_hi:+.1f}]) "
            f"| {a['len_valid_ge_05_pct_of_len']:.1f}% / {b['len_valid_ge_05_pct_of_len']:.1f}% "
            f"| {a['len_valid_ge_08_pct_of_len']:.1f}% / {b['len_valid_ge_08_pct_of_len']:.1f}% |"
        )
    print("\n".join(lines))
    print("\n--- COUNTERFACTUAL_JSON_START ---")
    print(json.dumps(out, indent=2, sort_keys=True))
    print("--- COUNTERFACTUAL_JSON_END ---")


if __name__ == "__main__":
    main()
