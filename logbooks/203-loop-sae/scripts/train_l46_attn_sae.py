# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train Recipe (d) L46 attention-output [6144] & KV-group-0 H00-H03 [512] JumpReLU SAEs.

Implements Recipe (d) of DIRECTIVE-1145-L46: train sparse JumpReLU SAEs directly at L46's
attention head-level site (post-o_proj attention output [6144] AND pre-o_proj KV-group-0
H00-H03 [512]) before L46's MoE MLP. Evaluates L0, dead %, rel_mse, cos, copy FPR, and
held-out loop / P>2k AUC, and exports hook-ready slices to S3.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_jumprelu_sae import JumpReLUSAE, WINDOW_NAMES, _auroc_vec, _prec_rec_f1


def train_site_sae(
    site_name: str,
    X_np: np.ndarray,
    meta: dict[str, np.ndarray],
    d_sae: int,
    target_l0: float,
    unit_rms: bool,
    out_prefix: str,
    tmp: Path,
    device: torch.device,
    *,
    topk_warmup_epochs: int = 10,
    epochs: int = 18,
    batch_size: int = 4096,
    lr: float = 4e-4,
    theta_lr_mult: float = 10.0,
    top_k_export: int = 32,
    max_dec_cos: float = 0.65,
    max_copy_fpr: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n, d_in = X_np.shape
    split_id = meta["split_id"]
    role_id = meta["role_id"]
    win_id = meta["win_id"]
    period = meta["period"]
    tr_mask = split_id == 0
    va_mask = split_id == 1

    X_tr_raw = torch.from_numpy(X_np[tr_mask].astype(np.float32)).to(device)
    X_va_raw = torch.from_numpy(X_np[va_mask].astype(np.float32)).to(device)
    tr_norms = X_tr_raw.norm(dim=-1).cpu().numpy()
    norm_pcts = {
        k: round(float(np.percentile(tr_norms, q)), 2)
        for k, q in [("p10", 10), ("p50", 50), ("p75", 75), ("p95", 95), ("p99", 99), ("max", 100)]
    }

    if unit_rms:
        r_tr = (X_tr_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        r_va = (X_va_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        X_tr_t = X_tr_raw / r_tr
        X_va_t = X_va_raw / r_va
        s_scalar = 1.0
    else:
        s_scalar = float(X_tr_raw.pow(2).mean().sqrt().clamp_min(1e-3).item())
        X_tr_t = X_tr_raw / s_scalar
        X_va_t = X_va_raw / s_scalar
    del X_tr_raw, X_va_raw
    torch.cuda.empty_cache()

    n_tr, n_va = X_tr_t.shape[0], X_va_t.shape[0]
    print(
        f"[{site_name}] d_in={d_in} d_sae={d_sae} target_l0={target_l0} unit_rms={unit_rms} "
        f"n_tr={n_tr} n_va={n_va} s={s_scalar:.4f} norms={norm_pcts}",
        flush=True,
    )

    sae = JumpReLUSAE(d_in, d_sae, init_theta=0.50, bandwidth=0.25).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(X_tr_t.mean(dim=0))

    opt = torch.optim.Adam(
        [
            {"params": [sae.w_enc, sae.b_enc, sae.w_dec, sae.b_dec], "lr": lr},
            {"params": [sae.log_theta], "lr": lr * theta_lr_mult},
        ],
        betas=(0.9, 0.999),
    )

    steps_per_epoch = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_epoch
    last_fired = torch.zeros(d_sae, device=device, dtype=torch.long)
    l0_coeff = 1e-2
    k_warm = max(4, int(round(target_l0)))
    step = 0

    for ep in range(epochs):
        if ep == topk_warmup_epochs and topk_warmup_epochs > 0:
            with torch.no_grad():
                n_cal = min(16384, n_tr)
                cal_idx = torch.randperm(n_tr, device=device)[:n_cal]
                zp_cal = sae.encode_pre(X_tr_t[cal_idx])
                kth_vals = torch.topk(F.relu(zp_cal), k=k_warm, dim=-1).values[:, -1]
                global_cut = float(torch.median(kth_vals).clamp_min(0.05).item())
                active_m = zp_cal >= kth_vals.unsqueeze(-1)
                init_thetas = torch.full((d_sae,), global_cut, device=device, dtype=torch.float32)
                for cs in range(0, d_sae, 2048):
                    ce = min(d_sae, cs + 2048)
                    z_sub = zp_cal[:, cs:ce]
                    m_sub = active_m[:, cs:ce]
                    counts = m_sub.sum(dim=0)
                    z_inf = torch.where(m_sub, z_sub, torch.full_like(z_sub, 1e9))
                    mins = z_inf.min(dim=0).values
                    init_thetas[cs:ce] = torch.where(
                        counts >= 3, mins.clamp_min(max(0.05, 0.5 * global_cut)), init_thetas[cs:ce]
                    )
                sae.log_theta.data.copy_(torch.log(init_thetas.clamp(min=0.05, max=60.0)))
                test_l0 = float((zp_cal > sae.threshold()).float().sum(dim=-1).mean().item())
                print(f"[{site_name}] Transition TopK->JumpReLU ep {ep}: cut={global_cut:.3f} init_L0={test_l0:.1f}", flush=True)

        use_topk = ep < topk_warmup_epochs
        perm = torch.randperm(n_tr, device=device)
        ep_mse, ep_l0, n_b = 0.0, 0.0, 0
        for s in range(0, n_tr, batch_size):
            step += 1
            warmup_steps = max(1, int(0.05 * total_steps))
            lr_scale = (
                step / warmup_steps
                if step < warmup_steps
                else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup_steps) / max(1.0, total_steps - warmup_steps))))
            )
            opt.param_groups[0]["lr"] = lr * lr_scale
            opt.param_groups[1]["lr"] = lr * theta_lr_mult * lr_scale

            xb = X_tr_t[perm[s : s + batch_size]]
            dead_mask = (step - last_fired) > max(100, steps_per_epoch)
            if use_topk:
                z_pre = sae.encode_pre(xb)
                pre_pos = F.relu(z_pre)
                tv, ti = torch.topk(pre_pos, k=k_warm, dim=-1)
                z = torch.zeros_like(pre_pos)
                z.scatter_(-1, ti, tv)
                xh = F.linear(z, sae.w_dec) + sae.b_dec
                mse = (xb - xh).pow(2).mean()
                l0 = (z > 0).float().sum(dim=-1).mean()
                aux = torch.zeros((), device=xb.device, dtype=xb.dtype)
                if ep >= 1 and bool(dead_mask.any()):
                    res = (xb - xh).detach()
                    dead_pre = pre_pos * dead_mask.to(pre_pos.dtype)
                    k_eff = min(256, int(dead_mask.sum().item()))
                    if k_eff > 0:
                        av, ai = torch.topk(dead_pre, k=k_eff, dim=-1)
                        za = torch.zeros_like(pre_pos)
                        za.scatter_(-1, ai, av)
                        aux = (res - F.linear(za, sae.w_dec)).pow(2).mean()
                loss = mse + 0.03 * aux
            else:
                xh, z, mse, l0, aux = sae(xb, dead_mask=dead_mask)
                loss = mse + l0_coeff * (l0 / target_l0) + 0.03 * aux

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if sae.w_dec.grad is not None:
                proj = (sae.w_dec.grad * sae.w_dec.data).sum(dim=0, keepdim=True)
                sae.w_dec.grad.sub_(proj * sae.w_dec.data)
            opt.step()
            with torch.no_grad():
                sae.normalize_decoder()
                last_fired[(z > 0).any(dim=0)] = step
                if not use_topk and ep < epochs - 2:
                    rel_err = max(-1.0, min(1.0, (float(l0.item()) - target_l0) / max(target_l0, 1.0)))
                    l0_coeff = float(max(1e-5, min(25.0, l0_coeff * math.exp(0.03 * rel_err))))
            ep_mse += float(mse.item())
            ep_l0 += float(l0.item())
            n_b += 1

        if (ep + 1) in (8, 12, 16, epochs):
            with torch.no_grad():
                rel_mses, coss, l0s = [], [], []
                var_num, var_den = 0.0, 0.0
                va_mean = X_va_t.mean(dim=0)
                val_fired = torch.zeros(d_sae, device=device, dtype=torch.bool)
                for s in range(0, n_va, 4096):
                    xb = X_va_t[s : s + 4096]
                    xh, z, _, l0_v, _ = sae(xb)
                    err2 = (xb - xh).pow(2).sum(dim=-1)
                    x2 = xb.pow(2).sum(dim=-1).clamp_min(1e-8)
                    rel_mses.append(float((err2 / x2).sum().item()))
                    coss.append(float(F.cosine_similarity(xb, xh, dim=-1).sum().item()))
                    l0s.append(float(l0_v.item()) * xb.shape[0])
                    var_num += float(err2.sum().item())
                    var_den += float(((xb - va_mean) ** 2).sum().item())
                    val_fired |= (z > 0).any(dim=0)
                va_rel_mse = sum(rel_mses) / n_va
                va_r2 = 1.0 - var_num / max(var_den, 1e-12)
                va_cos = sum(coss) / n_va
                va_l0 = sum(l0s) / n_va
                dead_frac = 1.0 - float(val_fired.float().mean().item())
                print(
                    f"[{site_name}] ep {ep+1:2d}/{epochs} tr_mse={ep_mse/n_b:.5f} tr_L0={ep_l0/n_b:.1f} "
                    f"va_rel_mse={va_rel_mse:.5f} va_R2={va_r2:.4f} va_cos={va_cos:.4f} va_L0={va_l0:.1f} "
                    f"dead={dead_frac:.4f}",
                    flush=True,
                )

    # Streaming GPU feature scoring
    tr_role, tr_win, tr_per = role_id[tr_mask], win_id[tr_mask], period[tr_mask]
    va_role, va_win, va_per = role_id[va_mask], win_id[va_mask], period[va_mask]
    tr_clean, tr_copy = tr_role == 0, tr_role == 3
    tr_all_ctrl = tr_clean | tr_copy
    tr_pos = (tr_role == 1) & np.isin(tr_win, [3, 4, 5])
    tr_gt2k = (tr_role == 1) & np.isin(tr_win, [4, 5]) & (tr_per > 2048)

    va_clean, va_copy = va_role == 0, va_role == 3
    va_all_ctrl = va_clean | va_copy
    va_pos = (va_role == 1) & np.isin(va_win, [4, 5])
    va_pre = (va_role == 1) & np.isin(va_win, [1, 2, 3])
    va_gt2k = (va_role == 1) & np.isin(va_win, [4, 5]) & (va_per > 2048)

    theta_t = sae.threshold().detach()
    theta_norm = theta_t.cpu().numpy().astype(np.float32)
    sum_pos = torch.zeros(d_sae, device=device, dtype=torch.float64)
    sq_pos = torch.zeros(d_sae, device=device, dtype=torch.float64)
    sum_ctrl = torch.zeros(d_sae, device=device, dtype=torch.float64)
    sq_ctrl = torch.zeros(d_sae, device=device, dtype=torch.float64)
    sum_gt2k = torch.zeros(d_sae, device=device, dtype=torch.float64)
    tr_pos_t = torch.from_numpy(tr_pos).to(device)
    tr_ctrl_t = torch.from_numpy(tr_all_ctrl).to(device)
    tr_gt2k_t = torch.from_numpy(tr_gt2k).to(device)
    with torch.no_grad():
        for s in range(0, n_tr, 4096):
            e = min(n_tr, s + 4096)
            zp = sae.encode_pre(X_tr_t[s:e])
            z = torch.where(zp > theta_t, zp, torch.zeros_like(zp)).to(torch.float64)
            mp = tr_pos_t[s:e]
            if bool(mp.any()):
                sum_pos += z[mp].sum(dim=0)
                sq_pos += z[mp].pow(2).sum(dim=0)
            mc = tr_ctrl_t[s:e]
            if bool(mc.any()):
                sum_ctrl += z[mc].sum(dim=0)
                sq_ctrl += z[mc].pow(2).sum(dim=0)
            m2 = tr_gt2k_t[s:e]
            if bool(m2.any()):
                sum_gt2k += z[m2].sum(dim=0)

    mu_pos = (sum_pos / max(int(tr_pos.sum()), 1)).cpu().numpy()
    var_pos = np.maximum((sq_pos / max(int(tr_pos.sum()), 1)).cpu().numpy() - mu_pos * mu_pos, 0.0)
    mu_ctrl = (sum_ctrl / max(int(tr_all_ctrl.sum()), 1)).cpu().numpy()
    var_ctrl = np.maximum((sq_ctrl / max(int(tr_all_ctrl.sum()), 1)).cpu().numpy() - mu_ctrl * mu_ctrl, 0.0)
    sd = np.sqrt(0.5 * (var_pos + var_ctrl) + 1e-8)
    cohen_d = (mu_pos - mu_ctrl) / sd
    mu_gt2k = (sum_gt2k / max(int(tr_gt2k.sum()), 1)).cpu().numpy() if tr_gt2k.any() else np.zeros(d_sae)
    cohen_d_2k = (mu_gt2k - mu_ctrl) / sd

    cand_ids = sorted(set(np.argsort(-cohen_d)[:80].tolist() + np.argsort(-cohen_d_2k)[:40].tolist()))
    cand_idx_t = torch.tensor(cand_ids, device=device, dtype=torch.long)
    w_enc_c = sae.w_enc.detach()[cand_idx_t]
    b_enc_c = sae.b_enc.detach()[cand_idx_t]
    b_dec_d = sae.b_dec.detach()

    @torch.no_grad()
    def _enc_c(X_sub: torch.Tensor) -> np.ndarray:
        out = np.empty((X_sub.shape[0], len(cand_ids)), dtype=np.float32)
        for s in range(0, X_sub.shape[0], 8192):
            e = min(X_sub.shape[0], s + 8192)
            out[s:e] = F.linear(X_sub[s:e] - b_dec_d, w_enc_c, b_enc_c).cpu().numpy()
        return out

    Zpre_tr_c = _enc_c(X_tr_t)
    Zpre_va_c = _enc_c(X_va_t)

    zp_tr_ctrl = Zpre_tr_c[tr_all_ctrl]
    zp_tr_copy = Zpre_tr_c[tr_copy] if tr_copy.any() else None
    t_learn_c = theta_norm[cand_ids]
    t_p99_c = np.maximum(t_learn_c, np.percentile(zp_tr_ctrl, 99.0, axis=0))
    t_p995_c = np.maximum(t_learn_c, np.percentile(zp_tr_ctrl, 99.5, axis=0))
    t_p999_c = np.maximum(t_learn_c, np.percentile(zp_tr_ctrl, 99.9, axis=0))
    if zp_tr_copy is not None and zp_tr_copy.shape[0] >= 100:
        t_p99_c = np.maximum(t_p99_c, np.percentile(zp_tr_copy, 99.0, axis=0))
        t_p995_c = np.maximum(t_p995_c, np.percentile(zp_tr_copy, 99.5, axis=0))
        t_p999_c = np.maximum(t_p999_c, np.percentile(zp_tr_copy, 99.9, axis=0))

    va_eval_m = va_pos | va_all_ctrl
    y_va = va_pos[va_eval_m]
    va_aucs = _auroc_vec(y_va.astype(np.int32), Zpre_va_c[va_eval_m])
    va_2k_m = va_gt2k | va_all_ctrl
    va_2k_aucs = _auroc_vec(va_gt2k[va_2k_m].astype(np.int32), Zpre_va_c[va_2k_m])
    va_pre_m = va_pre | va_all_ctrl
    va_pre_aucs = _auroc_vec(va_pre[va_pre_m].astype(np.int32), Zpre_va_c[va_pre_m])

    w_enc_raw = sae.w_enc.detach().cpu().numpy().astype(np.float32)
    b_enc_raw = (sae.b_enc.detach().cpu().numpy() * s_scalar).astype(np.float32)
    w_dec_raw = sae.w_dec.detach().cpu().numpy().astype(np.float32)
    b_dec_raw = (sae.b_dec.detach().cpu().numpy() * s_scalar).astype(np.float32)

    feat_rows = []
    for idx_c, fid in enumerate(cand_ids):
        zp_va_j = Zpre_va_c[:, idx_c]
        zp_tr_j = Zpre_tr_c[:, idx_c]
        lead_p99 = {}
        for wi, wname in enumerate(WINDOW_NAMES):
            if wname == "uniform_bg":
                continue
            wm = (va_role == 1) & (va_win == wi)
            lead_p99[wname] = round(float((zp_va_j[wm] > t_p99_c[idx_c]).mean()), 4) if wm.any() else None
        feat_rows.append(
            {
                "feature": int(fid),
                "cohen_d_tr": round(float(cohen_d[fid]), 3),
                "tr_rec_p99": round(float((zp_tr_j[tr_pos] > t_p99_c[idx_c]).mean()), 4),
                "tr_rec_2k_p99": round(float((zp_tr_j[tr_gt2k] > t_p99_c[idx_c]).mean()), 4) if tr_gt2k.any() else 0.0,
                "va_auc": round(float(va_aucs[idx_c]), 4),
                "va_pre_auc": round(float(va_pre_aucs[idx_c]), 4),
                "va_gt2k_auc": round(float(va_2k_aucs[idx_c]), 4),
                "at_p99": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p99_c[idx_c]),
                "at_p995": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p995_c[idx_c]),
                "at_p999": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p999_c[idx_c]),
                "va_clean_fpr_p99": round(float((zp_va_j[va_clean] > t_p99_c[idx_c]).mean()), 4),
                "va_copy_fpr_p99": round(float((zp_va_j[va_copy] > t_p99_c[idx_c]).mean()), 4) if va_copy.any() else None,
                "tr_copy_fpr_p99": round(float((zp_tr_j[tr_copy] > t_p99_c[idx_c]).mean()), 4) if tr_copy.any() else 0.0,
                "lead_curve_p99": lead_p99,
                "thresh_learned_raw": round(float(t_learn_c[idx_c] * s_scalar), 5),
                "thresh_p99_raw": round(float(t_p99_c[idx_c] * s_scalar), 5),
                "thresh_p995_raw": round(float(t_p995_c[idx_c] * s_scalar), 5),
                "thresh_p999_raw": round(float(t_p999_c[idx_c] * s_scalar), 5),
            }
        )

    ranked_pos = sorted(
        [r for r in feat_rows if r["cohen_d_tr"] > 0.25 and r["tr_rec_p99"] >= 0.05 and r["tr_copy_fpr_p99"] <= max_copy_fpr],
        key=lambda r: -(r["tr_rec_p99"] + 0.30 * r["tr_rec_2k_p99"]),
    )
    selected_rows: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []
    for r in ranked_pos:
        v = w_dec_raw[:, r["feature"]]
        if selected_vecs and max(abs(float(np.dot(v, sv))) for sv in selected_vecs) > max_dec_cos:
            continue
        selected_rows.append(r)
        selected_vecs.append(v)
        if len(selected_rows) >= top_k_export:
            break

    sel_idx = np.asarray([r["feature"] for r in selected_rows], dtype=np.int64)
    ofs, opfx = fs_factory.url_to_fs(out_prefix.rstrip("/"))
    slice_fname = f"L46_{site_name}_top{len(sel_idx)}_slice.npz"
    slice_p = tmp / slice_fname
    np.savez(
        slice_p,
        layer=np.int32(46),
        site=np.array(site_name),
        input_mode=np.array("unit_rms" if unit_rms else "raw"),
        feature_ids=sel_idx.astype(np.int32),
        w_enc=w_enc_raw[sel_idx],
        b_enc=b_enc_raw[sel_idx],
        w_dec=w_dec_raw[:, sel_idx],
        b_dec=b_dec_raw,
        thresh_learned=np.asarray([r["thresh_learned_raw"] for r in selected_rows], dtype=np.float32),
        thresh_p99=np.asarray([r["thresh_p99_raw"] for r in selected_rows], dtype=np.float32),
        thresh_p995=np.asarray([r["thresh_p995_raw"] for r in selected_rows], dtype=np.float32),
        thresh_p999=np.asarray([r["thresh_p999_raw"] for r in selected_rows], dtype=np.float32),
    )
    ofs.put_file(str(slice_p), f"{opfx}/{slice_fname}")
    top5 = selected_rows[:5]
    mean_copy_fpr = float(np.mean([r["va_copy_fpr_p99"] for r in top5 if r["va_copy_fpr_p99"] is not None])) if top5 else None
    del X_tr_t, X_va_t, sae
    torch.cuda.empty_cache()

    return {
        "site": site_name,
        "d_in": d_in,
        "d_sae": d_sae,
        "unit_rms": unit_rms,
        "norm_percentiles": norm_pcts,
        "val_mean_l0": round(va_l0, 2),
        "val_dead_feature_frac": round(dead_frac, 4),
        "val_rel_mse": round(va_rel_mse, 5),
        "val_r2": round(va_r2, 4),
        "val_cos": round(va_cos, 4),
        "n_selected": len(selected_rows),
        "best_va_auc": round(max((r["va_auc"] for r in selected_rows), default=0.0), 4),
        "best_gt2k_auc": round(max((r["va_gt2k_auc"] for r in selected_rows), default=0.0), 4),
        "top5_mean_copy_fpr_p99": round(mean_copy_fpr, 4) if mean_copy_fpr is not None else None,
        "slice_s3": f"{out_prefix.rstrip('/')}/{slice_fname}",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "selected_top10": selected_rows[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default="s3://marin-us-east-08a/marin/experiments/loop-sae/activations/l46_attn")
    parser.add_argument("--out-prefix", default="s3://marin-us-east-08a/marin/experiments/loop-sae/sae_l46_recipes")
    args = parser.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = Path("/tmp/loopsae_l46_attn_sae")
    tmp.mkdir(parents=True, exist_ok=True)
    afs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    for fn in ("token_meta.npz", "l46_attn_out.npy", "l46_kvg0.npy"):
        afs.get_file(f"{apfx}/{fn}", str(tmp / fn))
    meta_npz = np.load(tmp / "token_meta.npz")
    meta = {k: meta_npz[k] for k in meta_npz.files}
    X_attn = np.load(tmp / "l46_attn_out.npy")
    X_kvg0 = np.load(tmp / "l46_kvg0.npy")

    results = [
        train_site_sae("recipe_d_attn_out_rms_d16k", X_attn, meta, 16384, 64.0, False, args.out_prefix, tmp, device),
        train_site_sae("recipe_d_attn_out_unit_rms_d16k", X_attn, meta, 16384, 64.0, True, args.out_prefix, tmp, device),
        train_site_sae("recipe_d_kvg0_h00_03_rms_d4k", X_kvg0, meta, 4096, 16.0, False, args.out_prefix, tmp, device),
        train_site_sae("recipe_d_kvg0_h00_03_unit_rms_d4k", X_kvg0, meta, 4096, 16.0, True, args.out_prefix, tmp, device),
    ]
    final = {"total_elapsed_sec": round(time.monotonic() - t_all, 1), "recipes": results}
    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    payload = json.dumps(final, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/l46_recipe_d_report.json", "wb") as f:
        f.write(payload)
    print("LOOPSAE_L46_RECIPE_D_BEGIN", flush=True)
    print(payload.decode("utf-8"), flush=True)
    print("LOOPSAE_L46_RECIPE_D_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
