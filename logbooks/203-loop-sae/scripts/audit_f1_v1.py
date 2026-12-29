# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Audit F1 v1 SAEs and live hook (mochi-sft2-armF1-sae-clamp.npz) on f1_activations/v1.

Diagnoses:
1. Per-layer activation spectrum across L34, 35, 39, 42, 43, 44, 45, 46 (explaining L46 collapse).
2. Exact inference behavior of live mochi-sft2-armF1-sae-clamp.npz (z_pre > thresh without TopK):
   - Actual control firing rate (any-feature and per-feature) on held-out val controls!
   - Residual perturbation ratio ||delta|| / ||h|| on control vs pre-onset vs onset vs in-loop!
   - Pairwise decoder cosine similarity among selected features (collinearity / over-subtraction).
3. True z_pre precision, recall, F1, and early-warning lead-time curves (pre_far, pre_256,
   pre_128, pre_64, onset_1st, in_loop, rambling, control) using calibrated p99(z_pre) & p999(z_pre).
4. Early score of completed ifbench run from live /benfeuer/loopv2-eval-armF1-sae-clamp-s0-r3
   paired against #198 arm0-baseline and armD-pushpull-L46.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn.functional as F
from scipy import stats

ACT_PREFIX = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_activations/v1"
HOOK_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armF1-sae-clamp.npz"
OUT_S3 = "s3://marin-us-east-08a/marin/experiments/loop-sae/analysis/audit_f1_v1.json"

ALL_LAYERS = (34, 35, 39, 42, 43, 44, 45, 46)
WINDOW_NAMES = ("pre_far", "pre_256", "pre_128", "pre_64", "onset_1st", "in_loop", "uniform_bg")


def _auroc_vec(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    y = y_true.astype(bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(scores.shape[1], np.nan)
    ranks = np.apply_along_axis(stats.rankdata, 0, scores)
    u = ranks[y].sum(axis=0) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def _prec_rec_f1(y_pos: np.ndarray, fired: np.ndarray) -> dict[str, float]:
    tp = int((y_pos & fired).sum())
    fp = int(((~y_pos) & fired).sum())
    fn = int((y_pos & (~fired)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / int((~y_pos).sum()) if int((~y_pos).sum()) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default=ACT_PREFIX)
    parser.add_argument("--hook-s3", default=HOOK_S3)
    parser.add_argument("--out-s3", default=OUT_S3)
    parser.add_argument("--score-ifbench", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = Path("/tmp/loopsae_audit_v1")
    tmp.mkdir(parents=True, exist_ok=True)

    afs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    meta_p = tmp / "token_meta.npz"
    meta_json_p = tmp / "meta.json"
    afs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    afs.get_file(f"{apfx}/meta.json", str(meta_json_p))
    meta_info = json.loads(meta_json_p.read_text())
    meta = np.load(meta_p)

    role_id = meta["role_id"]  # 0=ctrl, 1=strict, 2=rambling
    split_id = meta["split_id"]  # 0=train, 1=val
    win_id = meta["win_id"]
    bench_id = meta["bench_id"]
    period = meta["period"]
    benches = meta_info["benchmarks"]

    tr_m = split_id == 0
    va_m = split_id == 1

    # Load live F1 v1 hook
    hfs, hpth = fs_factory.url_to_fs(args.hook_s3)
    hook_p = tmp / "hook_v1.npz"
    hfs.get_file(hpth, str(hook_p))
    with np.load(hook_p, allow_pickle=False) as hd:
        hook_spec = json.loads(str(hd["spec_json"].item()))
        hook_arrs = {k: hd[k].copy() for k in hd.files if k != "spec_json"}

    # Discover SAE directory location
    sae_root_candidates = [
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_sae",
        "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/f1_sae/v1",
    ]
    sae_files_found: dict[str, list[str]] = {}
    for cand in sae_root_candidates:
        try:
            sfs, spfx = fs_factory.url_to_fs(cand)
            if sfs.exists(spfx):
                sae_files_found[cand] = sorted(x.split("/")[-1] for x in sfs.ls(spfx, detail=False))
        except Exception as exc:
            sae_files_found[cand] = [f"ERR: {exc}"]

    layer_spectra: dict[str, Any] = {}
    hook_audit: dict[str, Any] = {}

    va_role = role_id[va_m]
    va_win = win_id[va_m]
    va_per = period[va_m]
    va_bench = bench_id[va_m]
    tr_role = role_id[tr_m]

    va_ctrl = va_role == 0
    va_ramb = va_role == 2
    va_strict_onset_in = (va_role == 1) & np.isin(va_win, [4, 5])
    va_strict_gt2k = (va_role == 1) & np.isin(va_win, [4, 5]) & (va_per > 2048)
    tr_ctrl = tr_role == 0

    for L in ALL_LAYERS:
        lp = tmp / f"layer_{L:02d}.npy"
        afs.get_file(f"{apfx}/layer_{L:02d}.npy", str(lp))
        X = np.load(lp)  # [N, 6144] fp16
        X_va = torch.from_numpy(X[va_m].astype(np.float32)).to(device)
        X_tr_ctrl = torch.from_numpy(X[tr_m][tr_ctrl].astype(np.float32)).to(device)
        del X

        # 1. Layer spectrum diagnosis
        rms_all = float(X_va.pow(2).mean().sqrt().item())
        norms = X_va.norm(dim=-1)
        ch_rms = X_va.pow(2).mean(dim=0).sqrt()
        ch_var = X_va.var(dim=0)
        top_ch_vals, top_ch_idx = torch.topk(ch_rms, k=10)
        top_var_vals, top_var_idx = torch.topk(ch_var, k=10)
        tot_var = float(ch_var.sum().item())
        layer_spectra[f"L{L:02d}"] = {
            "rms_scale": round(rms_all, 4),
            "norm_p50": round(float(torch.quantile(norms, 0.50).item()), 2),
            "norm_p95": round(float(torch.quantile(norms, 0.95).item()), 2),
            "norm_p99": round(float(torch.quantile(norms, 0.99).item()), 2),
            "norm_max": round(float(norms.max().item()), 2),
            "top5_ch_rms_idx": [int(x) for x in top_ch_idx[:5].tolist()],
            "top5_ch_rms_val": [round(float(x), 2) for x in top_ch_vals[:5].tolist()],
            "median_ch_rms": round(float(torch.median(ch_rms).item()), 4),
            "max_over_median_ch_rms": round(float(top_ch_vals[0].item() / max(float(torch.median(ch_rms).item()), 1e-8)), 1),
            "top1_ch_var_share": round(float(top_var_vals[0].item() / max(tot_var, 1e-12)), 4),
            "top5_ch_var_share": round(float(top_var_vals[:5].sum().item() / max(tot_var, 1e-12)), 4),
            "top10_ch_var_share": round(float(top_var_vals[:10].sum().item() / max(tot_var, 1e-12)), 4),
        }

        # 2. Exact hook audit for layers present in mochi-sft2-armF1-sae-clamp.npz
        pfx = f"f1_L{L}_"
        if (pfx + "w_enc") in hook_arrs:
            w_enc = torch.as_tensor(hook_arrs[pfx + "w_enc"], dtype=torch.float32, device=device)  # [K, D]
            b_enc = torch.as_tensor(hook_arrs[pfx + "b_enc"], dtype=torch.float32, device=device)  # [K]
            w_dec = torch.as_tensor(hook_arrs[pfx + "w_dec"], dtype=torch.float32, device=device)  # [D, K]
            b_dec = torch.as_tensor(hook_arrs[pfx + "b_dec"], dtype=torch.float32, device=device)  # [D]
            thresh_v1 = torch.as_tensor(hook_arrs[pfx + "thresh"], dtype=torch.float32, device=device)  # [K]
            alpha = torch.as_tensor(hook_arrs[pfx + "alpha"], dtype=torch.float32, device=device)  # [K]
            K = int(w_enc.shape[0])

            with torch.no_grad():
                # Exact mochi_loop_hook.py computation on val
                z_pre_va = F.linear(X_va - b_dec, w_enc, b_enc)  # [N_va, K]
                z_v1_va = torch.where(z_pre_va > thresh_v1, z_pre_va, torch.zeros_like(z_pre_va))
                delta_v1 = F.linear(z_v1_va * alpha, w_dec)  # [N_va, D]
                rel_v1 = (delta_v1.norm(dim=-1) / X_va.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

                # True z_pre percentiles on TRAIN controls!
                z_pre_tr_ctrl = F.linear(X_tr_ctrl - b_dec, w_enc, b_enc)  # [N_tr_ctrl, K]
                t_p99 = torch.quantile(z_pre_tr_ctrl, 0.99, dim=0)
                t_p995 = torch.quantile(z_pre_tr_ctrl, 0.995, dim=0)
                t_p999 = torch.quantile(z_pre_tr_ctrl, 0.999, dim=0)

                # Compare hard JumpReLU at true p99(z_pre) vs continuous excess clamping relu(z_pre - p99)
                z_hard_p99 = torch.where(z_pre_va > t_p99, z_pre_va, torch.zeros_like(z_pre_va))
                delta_hard_p99 = F.linear(z_hard_p99 * alpha, w_dec)
                rel_hard_p99 = (delta_hard_p99.norm(dim=-1) / X_va.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

                z_exc_p99 = F.relu(z_pre_va - t_p99)
                delta_exc_p99 = F.linear(z_exc_p99 * alpha, w_dec)
                rel_exc_p99 = (delta_exc_p99.norm(dim=-1) / X_va.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

                # Decoder collinearity (off-diagonal cosines)
                wd_n = F.normalize(w_dec, dim=0)
                cos_m = (wd_n.T @ wd_n).cpu().numpy()
                off_diag = cos_m[~np.eye(K, dtype=bool)]

            z_pre_np = z_pre_va.cpu().numpy()
            z_v1_np = z_v1_va.cpu().numpy()
            t_v1_np = thresh_v1.cpu().numpy()
            t_p99_np = t_p99.cpu().numpy()
            t_p995_np = t_p995.cpu().numpy()
            t_p999_np = t_p999.cpu().numpy()

            def _grp_stats(mask: np.ndarray) -> dict[str, Any]:
                return {
                    "n": int(mask.sum()),
                    "v1_any_fire_rate": round(float((z_v1_np[mask] > 0).any(axis=1).mean()), 4),
                    "v1_mean_active_k": round(float((z_v1_np[mask] > 0).sum(axis=1).mean()), 3),
                    "v1_rel_delta_mean": round(float(rel_v1[mask].mean()), 4),
                    "v1_rel_delta_p99": round(float(np.percentile(rel_v1[mask], 99)), 4),
                    "true_p99_any_fire_rate": round(float((z_pre_np[mask] > t_p99_np).any(axis=1).mean()), 4),
                    "true_p99_hard_rel_delta_mean": round(float(rel_hard_p99[mask].mean()), 4),
                    "true_p99_excess_rel_delta_mean": round(float(rel_exc_p99[mask].mean()), 4),
                    "true_p999_any_fire_rate": round(float((z_pre_np[mask] > t_p999_np).any(axis=1).mean()), 4),
                }

            eval_m = va_strict_onset_in | va_ctrl
            y_bin = va_strict_onset_in[eval_m]
            aucs_zpre = _auroc_vec(y_bin.astype(np.int32), z_pre_np[eval_m])
            eval_2k_m = va_strict_gt2k | va_ctrl
            aucs_2k = _auroc_vec(va_strict_gt2k[eval_2k_m].astype(np.int32), z_pre_np[eval_2k_m])

            per_feat = []
            for j in range(K):
                # Lead time curve at true p99(z_pre)
                lead = {}
                for wi, wname in enumerate(WINDOW_NAMES):
                    if wname == "uniform_bg":
                        continue
                    wm = (va_role == 1) & (va_win == wi)
                    lead[wname] = round(float((z_pre_np[wm, j] > t_p99_np[j]).mean()), 4) if wm.any() else None
                per_feat.append(
                    {
                        "slot": j,
                        "thresh_v1": round(float(t_v1_np[j]), 4),
                        "thresh_true_p99": round(float(t_p99_np[j]), 4),
                        "thresh_true_p999": round(float(t_p999_np[j]), 4),
                        "v1_ctrl_fpr": round(float((z_v1_np[va_ctrl, j] > 0).mean()), 4),
                        "v1_inloop_tpr": round(float((z_v1_np[(va_role == 1) & (va_win == 5), j] > 0).mean()), 4),
                        "zpre_va_auc": round(float(aucs_zpre[j]), 4),
                        "zpre_va_gt2k_auc": round(float(aucs_2k[j]), 4),
                        "at_true_p99": _prec_rec_f1(y_bin, z_pre_np[eval_m, j] > t_p99_np[j]),
                        "at_true_p999": _prec_rec_f1(y_bin, z_pre_np[eval_m, j] > t_p999_np[j]),
                        "lead_curve_p99": lead,
                        "ramb_fire_p99": round(float((z_pre_np[va_ramb, j] > t_p99_np[j]).mean()), 4) if va_ramb.any() else None,
                    }
                )

            # Per-benchmark breakdown on val
            per_val_bench = {}
            for bi, bname in enumerate(benches):
                bm_ctrl = va_ctrl & (va_bench == bi)
                bm_pos = va_strict_onset_in & (va_bench == bi)
                if not bm_ctrl.any() and not bm_pos.any():
                    continue
                per_val_bench[bname] = {
                    "n_ctrl": int(bm_ctrl.sum()),
                    "n_pos": int(bm_pos.sum()),
                    "v1_ctrl_any_fire": round(float((z_v1_np[bm_ctrl] > 0).any(axis=1).mean()), 4) if bm_ctrl.any() else None,
                    "true_p99_ctrl_any_fire": round(float((z_pre_np[bm_ctrl] > t_p99_np).any(axis=1).mean()), 4) if bm_ctrl.any() else None,
                    "true_p99_pos_any_fire": round(float((z_pre_np[bm_pos] > t_p99_np).any(axis=1).mean()), 4) if bm_pos.any() else None,
                    "true_p999_ctrl_any_fire": round(float((z_pre_np[bm_ctrl] > t_p999_np).any(axis=1).mean()), 4) if bm_ctrl.any() else None,
                    "true_p999_pos_any_fire": round(float((z_pre_np[bm_pos] > t_p999_np).any(axis=1).mean()), 4) if bm_pos.any() else None,
                }

            hook_audit[f"L{L:02d}"] = {
                "k_features": K,
                "n_thresh_v1_eq_zero": int((t_v1_np == 0.0).sum()),
                "alpha": float(alpha[0].item()),
                "w_dec_offdiag_cos_mean": round(float(off_diag.mean()), 4) if off_diag.size else 0.0,
                "w_dec_offdiag_cos_max": round(float(off_diag.max()), 4) if off_diag.size else 0.0,
                "w_dec_offdiag_cos_gt05_pairs": int((off_diag > 0.5).sum() // 2) if off_diag.size else 0,
                "groups": {
                    "val_control": _grp_stats(va_ctrl),
                    "val_pre_256": _grp_stats((va_role == 1) & (va_win == 1)),
                    "val_pre_128": _grp_stats((va_role == 1) & (va_win == 2)),
                    "val_pre_64": _grp_stats((va_role == 1) & (va_win == 3)),
                    "val_onset_1st": _grp_stats((va_role == 1) & (va_win == 4)),
                    "val_in_loop": _grp_stats((va_role == 1) & (va_win == 5)),
                    "val_rambling": _grp_stats(va_ramb),
                },
                "per_val_benchmark": per_val_bench,
                "per_feature": per_feat,
            }

        lp.unlink(missing_ok=True)
        del X_va, X_tr_ctrl

    # 4. Early live score of ifbench on loopv2-eval-armF1-sae-clamp-s0-r3
    ifbench_score: dict[str, Any] = {}
    if args.score_ifbench:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
            from score_loops import paired_comparison, score_one_run
            from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer

            tok = download_tokenizer(MOCHI_SFT2_HF_S3, tmp / "tok")
            r0 = score_one_run(
                "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-arm0-baseline-ifbench",
                "ifbench",
                tok,
            )
            rD = score_one_run(
                "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/evals/v1/loopinterp-armD-pushpull-L46-ifbench",
                "ifbench",
                tok,
            )
            rF1 = score_one_run(
                "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/evals/v1/loopv2-armF1-sae-clamp-s0-r3-ifbench",
                "ifbench",
                tok,
                allow_incomplete=True,
            )
            t0_list, tD_list, tF1_list = r0.pop("trials"), rD.pop("trials"), rF1.pop("trials")
            ifbench_score = {
                "arm0": r0,
                "armD": rD,
                "armF1_v1": rF1,
                "paired_F1_vs_0": paired_comparison(t0_list, tF1_list),
                "paired_F1_vs_D": paired_comparison(tD_list, tF1_list),
            }
        except Exception as exc:
            ifbench_score = {"error": f"{type(exc).__name__}: {exc}"}

    out = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "hook_spec": hook_spec,
        "sae_files_found": sae_files_found,
        "layer_spectra": layer_spectra,
        "hook_audit": hook_audit,
        "early_ifbench_score": ifbench_score,
    }
    payload = json.dumps(out, indent=2)
    ofs, opth = fs_factory.url_to_fs(args.out_s3)
    with ofs.open(opth, "wb") as f:
        f.write(payload.encode("utf-8"))

    print("LOOPSAE_AUDIT_V1_BEGIN")
    print(payload)
    print("LOOPSAE_AUDIT_V1_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
