# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Statistical analysis of four-variant agentic macro-BPB scores vs December policy scores (#193).

Runs in-region as a lightweight CPU Iris job reading the exact per-checkpoint score JSONs from S3
(cw-rno2a for Snowball, cw-us-east-08a for Mochi). Computes:
  - Cross-recipe and within-recipe Spearman / Pearson / Kendall correlations with 95% checkpoint-bootstrap CIs
  - Paired bootstrap delta vs whole-trace assistant BPB baseline (with p(beats baseline))
  - Item-bootstrap SNR, split-half SNR, and repeat-serve determinism noise (snowball-v0.2 vs repeat)
  - Per-domain x per-benchmark alignment matrix (for whole BPB, decisive BPB, and action-choice acc_norm)
  - Cost per checkpoint (wall time, GPU-hours, tokens scored)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEC_JSON = REPO_ROOT / "logbooks/193-agentic-macro-bpb/data/december_scores.json"
DEFAULT_RNO_SCORES = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/scores"
DEFAULT_E08_SCORES = "s3://marin-us-east-08a/marin/users/<user>/agentic-macro-bpb/v1/scores"
DEFAULT_OUT_S3 = "s3://marin-rno2a/marin/users/<user>/agentic-macro-bpb/v1/analysis_report.json"

DOMAINS = (
    "swe_repair",
    "terminal",
    "browsing_search",
    "tool_schemas",
    "math_code",
    "long_context_retrieval",
)

# (metric_key, label, sign) where sign=-1 means lower metric should predict higher eval score.
VARIANTS: tuple[tuple[str, str, int], ...] = (
    ("whole_assistant_bpb", "A: Whole-trace assistant BPB", -1),
    ("whole_assistant_bpb_pass", "A-pass: Whole-trace BPB (success only)", -1),
    ("decisive_bpb", "B1: Decisive-token BPB (in-trace)", -1),
    ("decisive_bpb_pass", "B1-pass: Decisive BPB (success only)", -1),
    ("decisive_nothink_bpb", "B2: Decisive-token BPB (obs-only, no think)", -1),
    ("decisive_nothink_bpb_pass", "B2-pass: Decisive obs-only BPB (success)", -1),
    ("tool_call_bpb", "Diag: Tool-call BPB", -1),
    ("final_answer_bpb", "Diag: Final-answer BPB", -1),
    ("thinking_bpb", "Diag: Thinking BPB", -1),
    ("action_choice_bits", "C-raw: Action-choice loss (unnorm bits)", -1),
    ("action_choice_bits_norm", "C-bits: Action-choice loss (byte-norm bits)", -1),
    ("action_choice_acc", "C-acc: Action-choice accuracy (unnorm)", +1),
    ("action_choice_acc_norm", "C-accN: Action-choice accuracy (byte-norm)", +1),
    ("action_choice_gold_bpb", "C-gold: Action-choice gold BPB", -1),
    ("fail_minus_success_whole_bpb", "D-whole: Fail - Success BPB gap (byte-wtd)", +1),
    ("fail_minus_success_decisive_bpb", "D-dec: Fail - Success decisive gap (byte-wtd)", +1),
    ("fail_minus_success_decisive_nothink_bpb", "D-nt: Fail - Success obs-only gap (byte-wtd)", +1),
    ("fail_minus_success_whole_trmean_bpb", "D-whole-tm: Fail - Success BPB gap (trace-mean)", +1),
    ("fail_minus_success_decisive_trmean_bpb", "D-dec-tm: Fail - Success decisive gap (trace-mean)", +1),
)


def aligned_spearman(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = spearmanr(sign * x, y)
    return float(r)


def aligned_pearson(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = pearsonr(sign * x, y)
    return float(r)


def aligned_kendall(x: np.ndarray, y: np.ndarray, sign: int) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    r, _ = kendalltau(sign * x, y)
    return float(r)


def _batch_rank_corr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Vectorized Spearman rank correlation across rows of (B, N) arrays with average tie ranks."""
    rx = rankdata(X, axis=1)
    ry = rankdata(Y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    num = np.sum(rx * ry, axis=1)
    den = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / den, np.nan)
    return r


def bootstrap_corr_ci(
    x: np.ndarray,
    y: np.ndarray,
    sign: int,
    *,
    n_boot: int = 10_000,
    seed: int = 20261228,
) -> tuple[float, float, float]:
    pt = aligned_spearman(x, y, sign)
    n = len(x)
    if n < 4 or math.isnan(pt):
        return pt, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = _batch_rank_corr(sign * x[idx], y[idx])
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return pt, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return pt, float(lo), float(hi)


def paired_bootstrap_delta(
    x_var: np.ndarray,
    sign_var: int,
    x_base: np.ndarray,
    sign_base: int,
    y: np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 20261228,
) -> tuple[float, float, float, float]:
    pt = aligned_spearman(x_var, y, sign_var) - aligned_spearman(x_base, y, sign_base)
    n = len(y)
    if n < 4 or math.isnan(pt):
        return pt, float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    by = y[idx]
    rv = _batch_rank_corr(sign_var * x_var[idx], by)
    rb = _batch_rank_corr(sign_base * x_base[idx], by)
    mask = ~(np.isnan(rv) | np.isnan(rb))
    if not np.any(mask):
        return pt, float("nan"), float("nan"), float("nan")
    arr = rv[mask] - rb[mask]
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_gt_0 = float(np.mean(arr > 0.0))
    return pt, float(lo), float(hi), p_gt_0


def compute_item_noise_sd(score_doc: dict[str, Any], *, n_boot: int = 500, seed: int = 20261228) -> dict[str, float]:
    traces = score_doc.get("traces") or []
    choices = score_doc.get("choices") or []
    if not traces:
        return {}
    ln2 = math.log(2.0)
    by_dom_tr = {d: [r for r in traces if r["domain"] == d] for d in DOMAINS}
    by_dom_ch = {d: [r for r in choices if r["domain"] == d] for d in DOMAINS}
    rng = np.random.default_rng(seed)

    tr_arrays = {}
    for d, rows in by_dom_tr.items():
        if not rows:
            continue
        tr_arrays[d] = {
            "passed": np.array([1 if r["passed"] else 0 for r in rows], dtype=np.int8),
            "asst_nll": np.array([r["assistant_nll"] for r in rows], dtype=np.float64),
            "asst_b": np.array([r["assistant_bytes"] for r in rows], dtype=np.float64),
            "asst_bpb": np.array([r["assistant_bpb"] for r in rows], dtype=np.float64),
            "dec_nll": np.array([r["decisive_nll"] for r in rows], dtype=np.float64),
            "dec_b": np.array([r["decisive_bytes"] for r in rows], dtype=np.float64),
            "dec_bpb": np.array([r["decisive_bpb"] for r in rows], dtype=np.float64),
            "nt_nll": np.array([r["decisive_nothink_nll"] for r in rows], dtype=np.float64),
            "nt_b": np.array([r["decisive_nothink_bytes"] for r in rows], dtype=np.float64),
        }
    ch_arrays = {}
    for d, rows in by_dom_ch.items():
        if not rows:
            continue
        ch_arrays[d] = {
            "bits": np.array([r["choice_bits"] for r in rows], dtype=np.float64),
            "bits_norm": np.array([r["choice_bits_norm"] for r in rows], dtype=np.float64),
            "acc": np.array([r["acc"] for r in rows], dtype=np.float64),
            "acc_norm": np.array([r["acc_norm"] for r in rows], dtype=np.float64),
            "gold_bpb": np.array([r["gold_bpb"] for r in rows], dtype=np.float64),
        }

    keys = (
        "whole_assistant_bpb",
        "decisive_bpb",
        "decisive_nothink_bpb",
        "fail_minus_success_whole_bpb",
        "fail_minus_success_decisive_bpb",
        "fail_minus_success_decisive_nothink_bpb",
        "fail_minus_success_whole_trmean_bpb",
        "fail_minus_success_decisive_trmean_bpb",
        "action_choice_bits",
        "action_choice_bits_norm",
        "action_choice_acc",
        "action_choice_acc_norm",
        "action_choice_gold_bpb",
    )
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        w_d, dec_d, nt_d = [], [], []
        gw_d, gd_d, gnt_d, gwtm_d, gdtm_d = [], [], [], [], []
        for d, arr in tr_arrays.items():
            n = len(arr["passed"])
            idx = rng.integers(0, n, size=n)
            p = arr["passed"][idx] == 1
            f = ~p
            an, ab, abpb = arr["asst_nll"][idx], arr["asst_b"][idx], arr["asst_bpb"][idx]
            dn, db, dbpb = arr["dec_nll"][idx], arr["dec_b"][idx], arr["dec_bpb"][idx]
            nn, nb = arr["nt_nll"][idx], arr["nt_b"][idx]
            w_d.append(an.sum() / (ln2 * ab.sum()))
            dec_d.append(dn.sum() / (ln2 * db.sum()))
            nt_d.append(nn.sum() / (ln2 * nb.sum()))
            if p.any() and f.any():
                gw_d.append(an[f].sum() / (ln2 * ab[f].sum()) - an[p].sum() / (ln2 * ab[p].sum()))
                gd_d.append(dn[f].sum() / (ln2 * db[f].sum()) - dn[p].sum() / (ln2 * db[p].sum()))
                gnt_d.append(nn[f].sum() / (ln2 * nb[f].sum()) - nn[p].sum() / (ln2 * nb[p].sum()))
                gwtm_d.append(abpb[f].mean() - abpb[p].mean())
                gdtm_d.append(dbpb[f].mean() - dbpb[p].mean())
        samples["whole_assistant_bpb"].append(float(np.mean(w_d)))
        samples["decisive_bpb"].append(float(np.mean(dec_d)))
        samples["decisive_nothink_bpb"].append(float(np.mean(nt_d)))
        samples["fail_minus_success_whole_bpb"].append(float(np.mean(gw_d)))
        samples["fail_minus_success_decisive_bpb"].append(float(np.mean(gd_d)))
        samples["fail_minus_success_decisive_nothink_bpb"].append(float(np.mean(gnt_d)))
        samples["fail_minus_success_whole_trmean_bpb"].append(float(np.mean(gwtm_d)))
        samples["fail_minus_success_decisive_trmean_bpb"].append(float(np.mean(gdtm_d)))

        cb, cbn, ca, can, cgb = [], [], [], [], []
        for d, arr in ch_arrays.items():
            n = len(arr["bits"])
            idx = rng.integers(0, n, size=n)
            cb.append(arr["bits"][idx].mean())
            cbn.append(arr["bits_norm"][idx].mean())
            ca.append(arr["acc"][idx].mean())
            can.append(arr["acc_norm"][idx].mean())
            cgb.append(arr["gold_bpb"][idx].mean())
        samples["action_choice_bits"].append(float(np.mean(cb)))
        samples["action_choice_bits_norm"].append(float(np.mean(cbn)))
        samples["action_choice_acc"].append(float(np.mean(ca)))
        samples["action_choice_acc_norm"].append(float(np.mean(can)))
        samples["action_choice_gold_bpb"].append(float(np.mean(cgb)))

    return {k: float(np.std(v, ddof=1)) for k, v in samples.items()}


def analyze_panel(
    panel_name: str,
    ckpts: list[dict[str, Any]],
    score_docs: dict[str, dict[str, Any]],
    targets: tuple[str, ...],
) -> dict[str, Any]:
    rows = [c for c in ckpts if c["id"] in score_docs]
    out: dict[str, Any] = {"panel": panel_name, "n_checkpoints": len(rows), "checkpoints": [c["id"] for c in rows], "targets": {}}
    if len(rows) < 3:
        return out

    for tgt in targets:
        sub = [c for c in rows if c["scores"].get(tgt) is not None]
        if len(sub) < 3:
            continue
        y = np.array([c["scores"][tgt] for c in sub], dtype=np.float64)
        bx = np.array([score_docs[c["id"]]["macro"]["whole_assistant_bpb"] for c in sub], dtype=np.float64)
        tgt_res = {}
        for key, label, sign in VARIANTS:
            vals = [score_docs[c["id"]]["macro"].get(key) for c in sub]
            if any(v is None for v in vals):
                continue
            x = np.array(vals, dtype=np.float64)
            rho, lo, hi = bootstrap_corr_ci(x, y, sign)
            d_pt, d_lo, d_hi, p_gt = paired_bootstrap_delta(x, sign, bx, -1, y)
            tgt_res[key] = {
                "label": label,
                "sign": sign,
                "n": len(sub),
                "spearman": round(rho, 4),
                "ci95": [round(lo, 4) if not math.isnan(lo) else None, round(hi, 4) if not math.isnan(hi) else None],
                "pearson": round(aligned_pearson(x, y, sign), 4),
                "kendall": round(aligned_kendall(x, y, sign), 4),
                "delta_vs_whole": round(d_pt, 4),
                "delta_ci95": [round(d_lo, 4) if not math.isnan(d_lo) else None, round(d_hi, 4) if not math.isnan(d_hi) else None],
                "p_beats_whole": round(p_gt, 4) if not math.isnan(p_gt) else None,
            }
        out["targets"][tgt] = tgt_res
    return out


def domain_alignment_matrix(
    ckpts: list[dict[str, Any]],
    score_docs: dict[str, dict[str, Any]],
    metric_key: str,
    sign: int,
    targets: tuple[str, ...],
) -> dict[str, dict[str, float | None]]:
    rows = [c for c in ckpts if c["id"] in score_docs]
    out: dict[str, dict[str, float | None]] = {}
    for d in DOMAINS:
        out[d] = {}
        for tgt in targets:
            sub = [c for c in rows if c["scores"].get(tgt) is not None]
            if len(sub) < 4:
                out[d][tgt] = None
                continue
            x = np.array([score_docs[c["id"]]["per_domain"][d][metric_key] for c in sub], dtype=np.float64)
            y = np.array([c["scores"][tgt] for c in sub], dtype=np.float64)
            r = aligned_spearman(x, y, sign)
            out[d][tgt] = round(r, 4) if not math.isnan(r) else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze agentic macro-BPB scores vs December eval policy.")
    parser.add_argument("--december-json", default=str(DEFAULT_DEC_JSON))
    parser.add_argument("--rno-scores-root", default=DEFAULT_RNO_SCORES)
    parser.add_argument("--e08-scores-root", default=DEFAULT_E08_SCORES)
    parser.add_argument("--out-s3", default=DEFAULT_OUT_S3)
    args = parser.parse_args()

    configure_coreweave_s3()
    dec = json.loads(Path(args.december_json).read_text())
    ckpts = dec["checkpoints"]
    for c in ckpts:
        s = c["scores"]
        if "swebench-multilingual" in s and "ds-1000" in s:
            s["swe_ds_mean"] = round(0.5 * (s["swebench-multilingual"] + s["ds-1000"]), 3)

    score_docs: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for c in ckpts:
        cid = c["id"]
        root = args.rno_scores_root if c["family"] == "snowball" else args.e08_scores_root
        sp = StoragePath(prefix_join(root, f"{cid}.json"))
        if sp.exists():
            score_docs[cid] = json.loads(sp.read_text())
        else:
            missing.append(cid)

    # Check repeat-serve determinism control on snowball-v0.2.
    repeat_diff: dict[str, Any] = {}
    repeat_by_domain: dict[str, Any] = {}
    rep_sp = StoragePath(prefix_join(args.rno_scores_root, "snowball-v0.2-repeat.json"))
    if rep_sp.exists() and "snowball-v0.2" in score_docs:
        rep_doc = json.loads(rep_sp.read_text())
        orig_m = score_docs["snowball-v0.2"]["macro"]
        rep_m = rep_doc["macro"]
        for k, _, _ in VARIANTS:
            if orig_m.get(k) is not None and rep_m.get(k) is not None:
                repeat_diff[k] = {
                    "run1": round(orig_m[k], 6),
                    "run2": round(rep_m[k], 6),
                    "abs_diff": round(abs(orig_m[k] - rep_m[k]), 6),
                }
        c1 = {r["question_id"]: r for r in score_docs["snowball-v0.2"].get("choices", [])}
        c2 = {r["question_id"]: r for r in rep_doc.get("choices", [])}
        for d in DOMAINS:
            p1 = score_docs["snowball-v0.2"]["per_domain"][d]
            p2 = rep_doc["per_domain"][d]
            qids = [qid for qid, r in c1.items() if r["domain"] == d and qid in c2]
            flips_acc = sum(1 for qid in qids if c1[qid]["acc"] != c2[qid]["acc"])
            flips_acc_norm = sum(1 for qid in qids if c1[qid]["acc_norm"] != c2[qid]["acc_norm"])
            max_gold_bpb_diff = max((abs(c1[qid]["gold_bpb"] - c2[qid]["gold_bpb"]) for qid in qids), default=0.0)
            repeat_by_domain[d] = {
                "n_choices": len(qids),
                "acc_run1": round(p1["action_choice_acc"], 5),
                "acc_run2": round(p2["action_choice_acc"], 5),
                "acc_flips": flips_acc,
                "acc_norm_run1": round(p1["action_choice_acc_norm"], 5),
                "acc_norm_run2": round(p2["action_choice_acc_norm"], 5),
                "acc_norm_flips": flips_acc_norm,
                "bits_norm_abs_diff": round(abs(p1["action_choice_bits_norm"] - p2["action_choice_bits_norm"]), 6),
                "max_gold_bpb_diff": round(max_gold_bpb_diff, 6),
            }

    full23 = [c for c in ckpts if c.get("complete_23")]
    snowball_full = [c for c in full23 if c["family"] == "snowball"]
    snowball_all = [c for c in ckpts if c["family"] == "snowball"]
    snowball_merges = [c for c in ckpts if c["family"] == "snowball" and (c["stage"] == "merge" or c["id"] == "snowball-v0.2")]
    mochi_full = [c for c in full23 if c["family"] == "mochi"]
    mochi_rl = [c for c in mochi_full if c["stage"] == "rl"]

    full_targets = ("agent_6_mean", "tb2", "swebench-multilingual", "swebench-pro-hard", "swebench-science", "ot-tblite", "ds-1000", "all_23_mean")
    merge_targets = ("swe_ds_mean", "swebench-multilingual", "ds-1000", "genomeqa", "gpqa-diamond")

    panels = {
        "all_full23": analyze_panel("All full-23 (Snowball + Mochi)", full23, score_docs, full_targets),
        "snowball_full23": analyze_panel("Snowball cross-recipe (full-23)", snowball_full, score_docs, full_targets),
        "snowball_all": analyze_panel("Snowball all (cross-recipe + merges)", snowball_all, score_docs, merge_targets),
        "snowball_merges": analyze_panel("Snowball v0.2 merge sweep (within-recipe)", snowball_merges, score_docs, merge_targets),
        "mochi_full23": analyze_panel("Mochi cross-recipe (full-23)", mochi_full, score_docs, full_targets),
        "mochi_rl": analyze_panel("Mochi RL only (within-recipe from SFT-400407)", mochi_rl, score_docs, full_targets),
    }

    noise_by_ckpt = {cid: compute_item_noise_sd(doc) for cid, doc in score_docs.items()}
    snr_report: dict[str, dict[str, Any]] = {}
    for pname, group in (
        ("all_full23", full23),
        ("snowball_full23", snowball_full),
        ("mochi_full23", mochi_full),
        ("snowball_merges", snowball_merges),
    ):
        present = [c["id"] for c in group if c["id"] in score_docs]
        if len(present) < 2:
            continue
        p_snr = {}
        for key, label, _ in VARIANTS:
            vals = [score_docs[cid]["macro"].get(key) for cid in present]
            noises = [noise_by_ckpt[cid].get(key) for cid in present if key in noise_by_ckpt[cid]]
            if any(v is None for v in vals) or not noises:
                continue
            sig_sd = float(np.std(vals, ddof=1))
            noise_sd = float(np.sqrt(np.mean(np.square(noises))))
            p_snr[key] = {
                "label": label,
                "signal_sd": round(sig_sd, 5),
                "item_noise_sd": round(noise_sd, 5),
                "snr": round(sig_sd / noise_sd, 2) if noise_sd > 0 else None,
            }
        snr_report[pname] = p_snr

    dom_align = {
        "whole_assistant_bpb": domain_alignment_matrix(full23, score_docs, "whole_assistant_bpb", -1, full_targets),
        "decisive_bpb": domain_alignment_matrix(full23, score_docs, "decisive_bpb", -1, full_targets),
        "decisive_nothink_bpb": domain_alignment_matrix(full23, score_docs, "decisive_nothink_bpb", -1, full_targets),
        "action_choice_acc": domain_alignment_matrix(full23, score_docs, "action_choice_acc", +1, full_targets),
        "action_choice_acc_norm": domain_alignment_matrix(full23, score_docs, "action_choice_acc_norm", +1, full_targets),
        "action_choice_bits_norm": domain_alignment_matrix(full23, score_docs, "action_choice_bits_norm", -1, full_targets),
    }

    # Within-family per-domain Spearman on agent_6_mean and leave-one-domain-out robustness.
    lodo: dict[str, Any] = {}
    per_domain_within: dict[str, Any] = {}
    for mkey, sign in (
        ("whole_assistant_bpb", -1),
        ("decisive_bpb", -1),
        ("action_choice_acc", +1),
        ("action_choice_acc_norm", +1),
        ("action_choice_bits_norm", -1),
    ):
        per_domain_within[mkey] = {}
        for d in DOMAINS:
            per_domain_within[mkey][d] = {}
            for gname, grp in (("all_full23", full23), ("snowball_full23", snowball_full), ("mochi_full23", mochi_full)):
                sub = [c for c in grp if c["id"] in score_docs and c["scores"].get("agent_6_mean") is not None]
                x = np.array([score_docs[c["id"]]["per_domain"][d][mkey] for c in sub], dtype=np.float64)
                y = np.array([c["scores"]["agent_6_mean"] for c in sub], dtype=np.float64)
                per_domain_within[mkey][d][gname] = {
                    "rho": round(aligned_spearman(x, y, sign), 4),
                    "mean": round(float(np.mean(x)), 5),
                }
        lodo[mkey] = {}
        for drop in (None, *DOMAINS):
            keep = [d for d in DOMAINS if d != drop]
            label = "all_6" if drop is None else f"drop_{drop}"
            lodo[mkey][label] = {}
            for gname, grp in (("all_full23", full23), ("snowball_full23", snowball_full), ("mochi_full23", mochi_full)):
                sub = [c for c in grp if c["id"] in score_docs and c["scores"].get("agent_6_mean") is not None]
                x = np.array([np.mean([score_docs[c["id"]]["per_domain"][d][mkey] for d in keep]) for c in sub], dtype=np.float64)
                y = np.array([c["scores"]["agent_6_mean"] for c in sub], dtype=np.float64)
                rho, lo, hi = bootstrap_corr_ci(x, y, sign)
                lodo[mkey][label][gname] = {
                    "rho": round(rho, 4),
                    "ci95": [round(lo, 4) if not math.isnan(lo) else None, round(hi, 4) if not math.isnan(hi) else None],
                }

    cost_summary = {}
    for fam in ("snowball", "mochi"):
        docs = [d for d in score_docs.values() if d.get("family") == fam]
        if not docs:
            continue
        cost_summary[fam] = {
            "n_scored": len(docs),
            "gpu_type": docs[0]["timing"]["gpu_type"],
            "total_gpus": docs[0]["timing"]["total_gpus"],
            "mean_startup_s": round(float(np.mean([d["timing"]["startup_seconds"] for d in docs])), 1),
            "mean_trace_s": round(float(np.mean([d["timing"]["trace_scoring_seconds"] for d in docs])), 1),
            "mean_choice_s": round(float(np.mean([d["timing"]["choice_scoring_seconds"] for d in docs])), 1),
            "mean_total_s": round(float(np.mean([d["timing"]["total_seconds"] for d in docs])), 1),
            "mean_gpu_hours": round(float(np.mean([d["timing"]["gpu_hours"] for d in docs])), 3),
        }

    summary_table = []
    for c in ckpts:
        cid = c["id"]
        if cid not in score_docs:
            continue
        d = score_docs[cid]
        summary_table.append(
            {
                "id": cid,
                "family": c["family"],
                "stage": c["stage"],
                "recipe": c["recipe"],
                "complete_23": c.get("complete_23", False),
                "scores": c["scores"],
                "micro210": c.get("micro210"),
                "macro": d["macro"],
                "per_domain": d["per_domain"],
                "timing": d["timing"],
            }
        )

    report = {
        "scored_checkpoints": sorted(score_docs.keys()),
        "missing_checkpoints": missing,
        "repeat_serve_noise": repeat_diff,
        "repeat_serve_by_domain": repeat_by_domain,
        "panels": panels,
        "snr": snr_report,
        "domain_alignment_full23": dom_align,
        "per_domain_within_family": per_domain_within,
        "leave_one_domain_out": lodo,
        "cost": cost_summary,
        "summary_table": summary_table,
    }
    StoragePath(args.out_s3).write_text(json.dumps(report, indent=2))
    print("=== ANALYSIS REPORT ===")
    # Print compact version without per_domain bloat in summary_table for stdout readability.
    compact = dict(report)
    compact["summary_table"] = [{k: v for k, v in row.items() if k != "per_domain"} for row in summary_table]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
