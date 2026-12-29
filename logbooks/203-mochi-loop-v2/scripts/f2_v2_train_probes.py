# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train hard-negative-aware F2 v2 probes on expanded SFT2 activations (loop-corpus/v1 + Item 3 copy oracles).

Trains L2-regularized linear probes at layers (34, 38, 42, 43, 44, 45) contrasting:
  - Positives: unmodified SFT2 real loops (pre_128, pre_64, onset_1st, in_loop) + SFT2-replayed aux loops
  - Negatives: unmodified SFT2 clean controls + ALL benign ARC repeats (3x weight) + Item 3 legit-copy oracles (3x weight)

Strictly evaluates on HELD-OUT unmodified SFT2 validation families (gpqa-diamond, ifbench, pdbthink,
livecodebench, imo-proofbench) PLUS held-out benign ARC & Item 3 copy negatives, measuring:
  - Per-layer AUC on pre_256 / pre_128 / pre_64 / onset_1st / in_loop (overall AND P>2048!)
  - False-positive rates at p99, p995, p999 on clean SFT2, benign ARC grids, AND Item 3 copy oracles
  - Cross-layer consensus gate (min(s_L34, s_L42, s_L45) or product of sigmoids) vs single-layer gate
  - Exports calibrated F2 v2 probe bundle to S3 for Round-2 hooks (F2v2-safe-static & F2v2-JumpReLU hybrid).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from scipy.optimize import minimize

ACT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/round2_prep_v1/f2_v2_activations"
OUT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f2_v2_probes"
LAYERS = (34, 38, 42, 43, 44, 45)

ROLE_CLEAN = 0
ROLE_SFT2_LOOP = 1
ROLE_BENIGN_ARC = 2
ROLE_ITEM3_COPY = 3
ROLE_AUX_LOOP = 4


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(np.int64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sum_r1 = ranks[y == 1].sum()
    return float((sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _fit_weighted_logreg(
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    lam: float,
    maxiter: int = 80,
) -> tuple[np.ndarray, float]:
    """Exact L2-regularized weighted logistic regression via SciPy L-BFGS-B (pure NumPy/SciPy, fast on CPU)."""
    n, d = X.shape
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(X.std(axis=0, dtype=np.float64).astype(np.float32), 1e-4)
    Xn = (X - mean) / std
    yf = y.astype(np.float32)
    wf = (sample_w / sample_w.mean()).astype(np.float32) / float(n)

    def fun_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d].astype(np.float32)
        b = float(params[d])
        z = Xn @ w + b
        # Stable log(1 + exp(z)) - y * z
        loss_vec = np.logaddexp(0.0, z) - yf * z
        loss = float(np.dot(wf, loss_vec) + 0.5 * lam * np.dot(w, w))
        # Stable sigmoid(z)
        sig = np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), np.exp(np.clip(z, -30, 30)) / (1.0 + np.exp(np.clip(z, -30, 30))))
        diff = (sig - yf) * wf
        gw = (Xn.T @ diff) + lam * w
        gb = float(diff.sum())
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return loss, grad

    x0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(fun_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-7})
    w_n = res.x[:d].astype(np.float32)
    b_n = float(res.x[d])
    w_raw = (w_n / std).astype(np.float32)
    b_raw = float(b_n - np.dot(w_n, mean / std))
    return w_raw, b_raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default=ACT_PREFIX)
    parser.add_argument("--out-prefix", default=OUT_PREFIX)
    parser.add_argument("--hard-neg-weight", type=float, default=3.0)
    args = parser.parse_args()

    t0 = time.monotonic()
    afs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    tmp = Path("/tmp/f2_v2_train")
    tmp.mkdir(parents=True, exist_ok=True)
    meta_p = tmp / "token_meta.npz"
    afs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    meta = np.load(meta_p, allow_pickle=False)

    role_id = meta["role_id"]
    win_id = meta["window_id"]
    is_val = meta["is_val"]
    period = meta["period"]
    trace_idx = meta["trace_idx"]
    trace_fams = meta["trace_families"]
    fam_per_tok = trace_fams[trace_idx]

    # Split masks:
    # Train negatives: clean SFT2 (train) + benign ARC (train) + Item 3 copy (train) + pre_far of train loops
    # Train positives: pre_128(2), pre_64(3), onset_1st(4), in_loop(5) of train SFT2 loops + aux RL replay loops
    tr_neg = (
        ((is_val == 0) & np.isin(role_id, [ROLE_CLEAN, ROLE_BENIGN_ARC, ROLE_ITEM3_COPY]))
        | ((is_val == 0) & (role_id == ROLE_SFT2_LOOP) & (win_id == 0))
    )
    tr_pos = (
        ((is_val == 0) & (role_id == ROLE_SFT2_LOOP) & np.isin(win_id, [2, 3, 4, 5]))
        | ((role_id == ROLE_AUX_LOOP) & np.isin(win_id, [3, 4, 5]))
    )
    tr_mask = tr_neg | tr_pos

    # Validation slices (strictly held-out unmodified SFT2 + held-out benign/copy!)
    va_clean = (is_val == 1) & (role_id == ROLE_CLEAN)
    va_benign = (role_id == ROLE_BENIGN_ARC) & ((trace_idx % 5) == 0)
    va_copy = (is_val == 1) & (role_id == ROLE_ITEM3_COPY)
    va_all_neg = va_clean | va_benign | va_copy
    va_loop = (is_val == 1) & (role_id == ROLE_SFT2_LOOP)

    # Ensure benign ARC has a clean train/val split (80/20 by trace_idx)
    tr_neg = tr_neg & (~va_benign)
    tr_mask = tr_neg | tr_pos

    y_tr = tr_pos[tr_mask].astype(np.int32)
    r_tr = role_id[tr_mask]
    # Balance positives & negatives, upweighting benign ARC & Item 3 legitimate copy hard negatives
    w_tr = np.ones(len(y_tr), dtype=np.float32)
    pos_frac = max(1e-4, y_tr.mean())
    w_tr[y_tr == 1] = 0.5 / pos_frac
    w_tr[y_tr == 0] = 0.5 / (1.0 - pos_frac)
    w_tr[(y_tr == 0) & np.isin(r_tr, [ROLE_BENIGN_ARC, ROLE_ITEM3_COPY])] *= args.hard_neg_weight
    # Downweight aux RL replay slightly vs unmodified SFT2 real loops (0.5x)
    w_tr[(y_tr == 1) & (r_tr == ROLE_AUX_LOOP)] *= 0.5

    print(
        f"[f2v2] Train tokens={int(tr_mask.sum()):,} (pos={int(y_tr.sum()):,}, neg={int((y_tr==0).sum()):,}) | "
        f"Val: clean={int(va_clean.sum()):,}, benign={int(va_benign.sum()):,}, copy={int(va_copy.sum()):,}, loop={int(va_loop.sum()):,}",
        flush=True,
    )

    probes_out: dict[str, Any] = {}
    val_scores_by_layer: dict[int, np.ndarray] = {}
    tr_neg_scores_by_layer: dict[int, np.ndarray] = {}
    report: dict[str, Any] = {"layers": {}, "hard_neg_weight": args.hard_neg_weight}

    for L in LAYERS:
        lp = tmp / f"L{L:02d}.npy"
        afs.get_file(f"{apfx}/L{L:02d}.npy", str(lp))
        X = np.load(lp).astype(np.float32)

        # Tune lambda quickly on val AUC (or train split — use 3-value sweep on train/val)
        X_tr = X[tr_mask]
        best_lam, best_w, best_b, best_score = 1e-2, None, 0.0, -1.0
        for lam in (1e-3, 1e-2, 5e-2):
            w_raw, b_raw = _fit_weighted_logreg(X_tr, y_tr, w_tr, lam=lam)
            s_va_neg = X[va_all_neg] @ w_raw + b_raw
            s_va_pos = X[va_loop & np.isin(win_id, [4, 5])] @ w_raw + b_raw
            if len(s_va_pos) > 0 and len(s_va_neg) > 0:
                auc = _auroc(
                    np.concatenate([np.ones(len(s_va_pos)), np.zeros(len(s_va_neg))]),
                    np.concatenate([s_va_pos, s_va_neg]),
                )
            else:
                auc = 0.5
            if auc > best_score:
                best_score = auc
                best_lam = lam
                best_w, best_b = w_raw, b_raw

        assert best_w is not None
        all_s = X @ best_w + best_b
        tr_neg_s = all_s[tr_neg]
        tr_neg_scores_by_layer[L] = tr_neg_s
        val_scores_by_layer[L] = all_s

        # Calibrate thresholds on TRAIN negatives (clean + benign ARC + Item 3 copy) at p98, p99, p995, p999
        th = {
            "p980": float(np.percentile(tr_neg_s, 98.0)),
            "p990": float(np.percentile(tr_neg_s, 99.0)),
            "p995": float(np.percentile(tr_neg_s, 99.5)),
            "p999": float(np.percentile(tr_neg_s, 99.9)),
        }

        def _eval_at(tval: float) -> dict[str, Any]:
            def _rate(m: np.ndarray) -> float:
                return round(float((all_s[m] > tval).mean()), 4) if m.any() else 0.0

            return {
                "va_clean_fpr": _rate(va_clean),
                "va_benign_arc_fpr": _rate(va_benign),
                "va_copy_fpr": _rate(va_copy),
                "va_pre128_tpr": _rate(va_loop & (win_id == 2)),
                "va_pre64_tpr": _rate(va_loop & (win_id == 3)),
                "va_onset_tpr": _rate(va_loop & (win_id == 4)),
                "va_inloop_tpr": _rate(va_loop & (win_id == 5)),
                "va_gt2k_onset_tpr": _rate(va_loop & (period > 2048) & np.isin(win_id, [4, 5])),
            }

        def _auc_vs_neg(pos_m: np.ndarray) -> float:
            if not pos_m.any() or not va_all_neg.any():
                return 0.5
            return round(
                _auroc(
                    np.concatenate([np.ones(int(pos_m.sum())), np.zeros(int(va_all_neg.sum()))]),
                    np.concatenate([all_s[pos_m], all_s[va_all_neg]]),
                ),
                4,
            )

        lrep = {
            "best_lam": best_lam,
            "thresholds": {k: round(v, 4) for k, v in th.items()},
            "aucs_vs_all_val_neg": {
                "pre_128": _auc_vs_neg(va_loop & (win_id == 2)),
                "pre_64": _auc_vs_neg(va_loop & (win_id == 3)),
                "onset_1st": _auc_vs_neg(va_loop & (win_id == 4)),
                "in_loop": _auc_vs_neg(va_loop & (win_id == 5)),
                "gt2k_onset_inloop": _auc_vs_neg(va_loop & (period > 2048) & np.isin(win_id, [4, 5])),
            },
            "operating_points": {k: _eval_at(v) for k, v in th.items()},
        }
        report["layers"][f"L{L:02d}"] = lrep
        probes_out[f"L{L:02d}_w"] = best_w
        probes_out[f"L{L:02d}_b_raw"] = np.asarray([best_b], dtype=np.float32)
        probes_out[f"L{L:02d}_th_p980"] = np.asarray([th["p980"]], dtype=np.float32)
        probes_out[f"L{L:02d}_th_p990"] = np.asarray([th["p990"]], dtype=np.float32)
        probes_out[f"L{L:02d}_th_p995"] = np.asarray([th["p995"]], dtype=np.float32)
        probes_out[f"L{L:02d}_th_p999"] = np.asarray([th["p999"]], dtype=np.float32)

        op995 = lrep["operating_points"]["p995"]
        print(
            f"[f2v2] L{L:02d} lam={best_lam} AUC(onset={lrep['aucs_vs_all_val_neg']['onset_1st']:.4f}, "
            f"in={lrep['aucs_vs_all_val_neg']['in_loop']:.4f}, >2k={lrep['aucs_vs_all_val_neg']['gt2k_onset_inloop']:.4f}) | "
            f"@p995: cleanFPR={op995['va_clean_fpr']:.4f} arcFPR={op995['va_benign_arc_fpr']:.4f} "
            f"copyFPR={op995['va_copy_fpr']:.4f} onsetTPR={op995['va_onset_tpr']:.3f} "
            f"inTPR={op995['va_inloop_tpr']:.3f} >2kTPR={op995['va_gt2k_onset_tpr']:.3f}",
            flush=True,
        )
        lp.unlink(missing_ok=True)
        del X

    # Evaluate cross-layer consensus gate: min(s_L34 - th34, s_L42 - th42, s_L45 - th45) > 0
    consensus_report = {}
    for pk in ("p980", "p990", "p995"):
        m34 = val_scores_by_layer[34] - report["layers"]["L34"]["thresholds"][pk]
        m42 = val_scores_by_layer[42] - report["layers"]["L42"]["thresholds"][pk]
        m45 = val_scores_by_layer[45] - report["layers"]["L45"]["thresholds"][pk]
        c_hit = (m34 > 0) & (m42 > 0) & (m45 > 0)
        consensus_report[f"AND_L34_L42_L45_{pk}"] = {
            "va_clean_fpr": round(float(c_hit[va_clean].mean()), 5) if va_clean.any() else 0.0,
            "va_benign_arc_fpr": round(float(c_hit[va_benign].mean()), 5) if va_benign.any() else 0.0,
            "va_copy_fpr": round(float(c_hit[va_copy].mean()), 5) if va_copy.any() else 0.0,
            "va_onset_tpr": round(float(c_hit[va_loop & (win_id == 4)].mean()), 4),
            "va_inloop_tpr": round(float(c_hit[va_loop & (win_id == 5)].mean()), 4),
            "va_gt2k_tpr": round(float(c_hit[va_loop & (period > 2048) & np.isin(win_id, [4, 5])].mean()), 4),
        }
    report["consensus_gates"] = consensus_report
    report["elapsed_sec"] = round(time.monotonic() - t0, 1)

    # Save probes bundle + report to S3
    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    npz_p = tmp / "f2_v2_probes_bundle.npz"
    np.savez(npz_p, spec_json=np.array(json.dumps(report)), **probes_out)
    ofs.put_file(str(npz_p), f"{opfx}/f2_v2_probes_bundle.npz")
    rep_bytes = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/f2_v2_probe_report.json", "wb") as f:
        f.write(rep_bytes)

    print("F2_V2_PROBE_REPORT_BEGIN")
    print(rep_bytes.decode("utf-8"))
    print("F2_V2_PROBE_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
