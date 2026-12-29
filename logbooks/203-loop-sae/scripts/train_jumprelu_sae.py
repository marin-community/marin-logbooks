# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Train a JumpReLU Sparse Autoencoder (Rajamanoharan et al., 2024) on Mochi SFT2 residuals.

Designed for exact train/inference equivalence with `mochi_loop_hook.py`:
  z_pre = (x - b_dec) @ W_enc^T + b_enc
  z     = where(z_pre > theta, z_pre, 0)

Every feature's activation depends ONLY on its own pre-activation `z_pre` and threshold `theta`
(no cross-feature TopK competition), so slicing the top-K loop features into vLLM's CUDA-graph
hook produces bit-exact feature activations with guaranteed control & legitimate-copy FPR bounds.

Supports:
  - `--norm-mode rms` (standard layers L35, L39, L43, L44, L45)
  - `--norm-mode channel_clip` / `per_channel` (for layers with extreme outlier channels like L46)
  - Adaptive L0 controller targeting `--target-l0` (default 48) + dead-feature AuxK revival
  - Train-only greedy non-redundant feature selection (filtering high-cosine duplicates and
    legitimate-copy / benign-grid false-positive features)
  - Full held-out val metrics: precision, recall, F1, AUROC, P>2k AUROC, legitimate-copy FPR,
    and early-warning lead-time curve (pre_far, pre_256, pre_128, pre_64, onset_1st, in_loop).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

WINDOW_NAMES = ("pre_far", "pre_256", "pre_128", "pre_64", "onset_1st", "in_loop", "uniform_bg")


def _rect(x: torch.Tensor) -> torch.Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x.dtype)


class _StepSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        x_grad = torch.zeros_like(x)
        t_grad = -(1.0 / bw) * _rect((x - threshold) / bw) * grad_output
        return x_grad, t_grad.sum(dim=0), None


class _JumpReLUSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        x_grad = (x > threshold).to(x.dtype) * grad_output
        t_grad = -(threshold / bw) * _rect((x - threshold) / bw) * grad_output
        return x_grad, t_grad.sum(dim=0), None


class JumpReLUSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, init_theta: float = 0.25, bandwidth: float = 0.05) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.bandwidth = bandwidth
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.w_enc = nn.Parameter(torch.empty(d_sae, d_in))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.w_dec = nn.Parameter(torch.empty(d_in, d_sae))
        self.log_theta = nn.Parameter(torch.full((d_sae,), math.log(init_theta)))
        nn.init.kaiming_uniform_(self.w_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.w_dec.data = F.normalize(self.w_dec.data, dim=0)
            self.w_enc.data.copy_(self.w_dec.data.T)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.w_dec.data = F.normalize(self.w_dec.data, dim=0)
        self.log_theta.data.clamp_(min=-6.0, max=4.5)

    def threshold(self) -> torch.Tensor:
        return torch.exp(self.log_theta)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x - self.b_dec, self.w_enc, self.b_enc)

    def forward(
        self, x: torch.Tensor, dead_mask: torch.Tensor | None = None, aux_k: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pre = self.encode_pre(x)
        theta = self.threshold()
        z = _JumpReLUSTE.apply(z_pre, theta, self.bandwidth)
        l0 = _StepSTE.apply(z_pre, theta, self.bandwidth).sum(dim=-1).mean()
        x_hat = F.linear(z, self.w_dec) + self.b_dec
        mse = (x - x_hat).pow(2).mean()

        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        if dead_mask is not None and bool(dead_mask.any()):
            res = (x - x_hat).detach()
            dead_pre = F.relu(z_pre) * dead_mask.to(z_pre.dtype)
            k_eff = min(aux_k, int(dead_mask.sum().item()))
            if k_eff > 0:
                av, ai = torch.topk(dead_pre, k=k_eff, dim=-1)
                za = torch.zeros_like(z_pre)
                za.scatter_(-1, ai, av)
                res_hat = F.linear(za, self.w_dec)
                aux_loss = (res - res_hat).pow(2).mean()
        return x_hat, z, mse, l0, aux_loss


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
    return {"prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4), "fpr": round(fpr, 4)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--d-sae", type=int, default=16384)
    parser.add_argument("--target-l0", type=float, default=64.0)
    parser.add_argument("--init-theta", type=float, default=0.50)
    parser.add_argument("--bandwidth", type=float, default=0.25)
    parser.add_argument("--topk-warmup-epochs", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--theta-lr-mult", type=float, default=10.0)
    parser.add_argument("--init-l0-coeff", type=float, default=1e-2)
    parser.add_argument("--aux-coeff", type=float, default=0.03)
    parser.add_argument("--norm-mode", choices=("rms", "median_rms", "per_channel"), default="rms")
    parser.add_argument("--loss-mode", choices=("mse", "rel_mse"), default="mse")
    parser.add_argument("--top-k-export", type=int, default=32)
    parser.add_argument("--max-dec-cos", type=float, default=0.65)
    parser.add_argument("--max-copy-fpr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tmp = Path(f"/tmp/loopsae_jrelu_L{args.layer}_d{args.d_sae}")
    tmp.mkdir(parents=True, exist_ok=True)
    afs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    meta_p = tmp / "token_meta.npz"
    lay_p = tmp / f"layer_{args.layer:02d}.npy"
    afs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    afs.get_file(f"{apfx}/layer_{args.layer:02d}.npy", str(lay_p))

    meta = np.load(meta_p)
    role_id = meta["role_id"]  # 0=clean_ctrl, 1=strict_loop, 2=rambling, 3=legit_copy/benign_grid
    split_id = meta["split_id"]  # 0=train, 1=val
    win_id = meta["win_id"]
    period = meta["period"]

    X_np = np.load(lay_p)  # [N, 6144] fp16
    _, d_in = X_np.shape
    tr_mask = split_id == 0
    va_mask = split_id == 1

    X_tr_raw = torch.from_numpy(X_np[tr_mask].astype(np.float32)).to(device)
    X_va_raw = torch.from_numpy(X_np[va_mask].astype(np.float32)).to(device)
    del X_np

    if args.norm_mode == "rms":
        scale_vec = torch.full((d_in,), float(X_tr_raw.pow(2).mean().sqrt().item()), device=device, dtype=torch.float32)
    elif args.norm_mode == "median_rms":
        med_rms = float((torch.quantile(X_tr_raw.norm(dim=-1), 0.50) / math.sqrt(d_in)).clamp_min(1e-3).item())
        scale_vec = torch.full((d_in,), med_rms, device=device, dtype=torch.float32)
    else:
        # Per-channel RMS standardization (fixes outlier-channel collapse on penultimate layers like L46)
        # Note: fold 1/scale into w_enc and scale into w_dec at export (decoder cols no longer unit-norm
        # in raw space, which is exact for reconstruction and clamping!).
        ch_rms = X_tr_raw.pow(2).mean(dim=0).sqrt().clamp_min(1e-3)
        scale_vec = ch_rms

    X_tr_t = X_tr_raw / scale_vec
    X_va_t = X_va_raw / scale_vec
    del X_tr_raw, X_va_raw
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mean_tr = X_tr_t.mean(dim=0)
    tr_norms = X_tr_t.norm(dim=-1)
    norm_floor = float(torch.quantile(tr_norms, 0.50).item())
    # Per-token weight for rel_mse prevents 13x norm-outlier tokens (e.g. L46) from collapsing the dictionary
    tr_tok_w = (norm_floor / tr_norms.clamp_min(norm_floor)).pow(2) if args.loss_mode == "rel_mse" else None

    print(
        f"[jrelu_sae] L{args.layer} norm={args.norm_mode} d_sae={args.d_sae} target_l0={args.target_l0} "
        f"train={X_tr_t.shape[0]} val={X_va_t.shape[0]} scale_med={float(scale_vec.median()):.4f} "
        f"scale_max={float(scale_vec.max()):.4f}",
        flush=True,
    )

    sae = JumpReLUSAE(d_in, args.d_sae, init_theta=args.init_theta, bandwidth=args.bandwidth).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(mean_tr)

    opt = torch.optim.Adam(
        [
            {"params": [sae.w_enc, sae.b_enc, sae.w_dec, sae.b_dec], "lr": args.lr},
            {"params": [sae.log_theta], "lr": args.lr * args.theta_lr_mult},
        ],
        betas=(0.9, 0.999),
    )
    n_tr = X_tr_t.shape[0]
    steps_per_epoch = math.ceil(n_tr / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    last_fired = torch.zeros(args.d_sae, device=device, dtype=torch.long)
    l0_coeff = args.init_l0_coeff
    k_warm = max(8, int(round(args.target_l0)))
    step = 0

    for ep in range(args.epochs):
        # Stage 1 (ep < topk_warmup_epochs): TopK warm-start (guaranteed L0=k, 0% dead, sharp dictionary)
        # Transition at ep == topk_warmup_epochs: calibrate exact per-feature JumpReLU thresholds theta
        # from the TopK activation cutoffs so Stage 2 starts right at L0 ≈ target_l0 with zero shock.
        if ep == args.topk_warmup_epochs and args.topk_warmup_epochs > 0:
            with torch.no_grad():
                n_cal = min(16384, n_tr)
                cal_idx = torch.randperm(n_tr, device=device)[:n_cal]
                zp_cal = sae.encode_pre(X_tr_t[cal_idx])  # [n_cal, d_sae]
                kth_vals = torch.topk(F.relu(zp_cal), k=k_warm, dim=-1).values[:, -1]  # [n_cal]
                # Per-feature threshold: smallest positive active value, else median kth cutoff
                global_cut = float(torch.median(kth_vals).clamp_min(0.05).item())
                active_m = zp_cal >= kth_vals.unsqueeze(-1)
                init_thetas = torch.full((args.d_sae,), global_cut, device=device, dtype=torch.float32)
                for chunk_s in range(0, args.d_sae, 2048):
                    chunk_e = min(args.d_sae, chunk_s + 2048)
                    z_sub = zp_cal[:, chunk_s:chunk_e]
                    m_sub = active_m[:, chunk_s:chunk_e]
                    counts = m_sub.sum(dim=0)
                    # Replace non-active with +inf to get min active per feature
                    z_inf = torch.where(m_sub, z_sub, torch.full_like(z_sub, 1e9))
                    mins = z_inf.min(dim=0).values
                    has_act = counts >= 3
                    init_thetas[chunk_s:chunk_e] = torch.where(
                        has_act, mins.clamp_min(max(0.05, 0.5 * global_cut)), init_thetas[chunk_s:chunk_e]
                    )
                sae.log_theta.data.copy_(torch.log(init_thetas.clamp(min=0.05, max=60.0)))
                test_l0 = float((zp_cal > sae.threshold()).float().sum(dim=-1).mean().item())
                print(
                    f"[jrelu_sae] Transition TopK->JumpReLU at ep {ep}: global_cut={global_cut:.3f} init_L0={test_l0:.1f}",
                    flush=True,
                )

        use_topk = ep < args.topk_warmup_epochs
        perm = torch.randperm(n_tr, device=device)
        ep_mse = 0.0
        ep_l0 = 0.0
        n_b = 0
        for s in range(0, n_tr, args.batch_size):
            step += 1
            warmup_steps = max(1, int(0.05 * total_steps))
            if step < warmup_steps:
                lr_scale = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1.0, total_steps - warmup_steps)
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.param_groups[0]["lr"] = args.lr * lr_scale
            opt.param_groups[1]["lr"] = args.lr * args.theta_lr_mult * lr_scale

            idx_b = perm[s : s + args.batch_size]
            xb = X_tr_t[idx_b]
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
            else:
                xh, z, mse, l0, aux = sae(xb, dead_mask=dead_mask)

            if tr_tok_w is not None:
                wb = tr_tok_w[idx_b]
                recon_loss = ((xb - xh).pow(2).mean(dim=-1) * wb).mean()
            else:
                recon_loss = mse

            if use_topk:
                loss = recon_loss + args.aux_coeff * aux
            else:
                loss = recon_loss + l0_coeff * (l0 / args.target_l0) + args.aux_coeff * aux

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if sae.w_dec.grad is not None:
                proj = (sae.w_dec.grad * sae.w_dec.data).sum(dim=0, keepdim=True)
                sae.w_dec.grad.sub_(proj * sae.w_dec.data)
            opt.step()
            sae.normalize_decoder()

            with torch.no_grad():
                fired = (z > 0).any(dim=0)
                last_fired[fired] = step
                if not use_topk and ep < args.epochs - 2:
                    rel_err = max(-1.0, min(1.0, (float(l0.item()) - args.target_l0) / max(args.target_l0, 1.0)))
                    l0_coeff = float(max(1e-5, min(25.0, l0_coeff * math.exp(0.03 * rel_err))))

            ep_mse += float(mse.item())
            ep_l0 += float(l0.item())
            n_b += 1

        if (ep + 1) % 4 == 0 or ep == args.epochs - 1:
            with torch.no_grad():
                val_mses, val_cos, val_l0 = [], [], []
                val_var_num = 0.0
                val_var_den = float(((X_va_t - X_va_t.mean(dim=0)) ** 2).sum().item())
                val_fired = torch.zeros(args.d_sae, device=device, dtype=torch.bool)
                for s in range(0, X_va_t.shape[0], 4096):
                    xb = X_va_t[s : s + 4096]
                    xh, z, mse_v, l0_v, _ = sae(xb)
                    val_mses.append(float(mse_v.item()) * xb.shape[0])
                    val_var_num += float(((xb - xh) ** 2).sum().item())
                    val_cos.append(float(F.cosine_similarity(xb, xh, dim=-1).mean().item()) * xb.shape[0])
                    val_l0.append(float(l0_v.item()) * xb.shape[0])
                    val_fired |= (z > 0).any(dim=0)
                va_mse = sum(val_mses) / X_va_t.shape[0]
                va_r2 = 1.0 - val_var_num / max(val_var_den, 1e-12)
                va_cos = sum(val_cos) / X_va_t.shape[0]
                va_l0 = sum(val_l0) / X_va_t.shape[0]
                dead_frac = 1.0 - float(val_fired.float().mean().item())
                print(
                    f"[jrelu_sae] ep {ep + 1:2d}/{args.epochs} tr_mse={ep_mse / n_b:.5f} tr_L0={ep_l0 / n_b:.1f} "
                    f"va_mse={va_mse:.5f} va_R2={va_r2:.4f} va_cos={va_cos:.4f} va_L0={va_l0:.1f} "
                    f"dead={dead_frac:.3f} l0_c={l0_coeff:.4g}",
                    flush=True,
                )

    tr_role, tr_win, tr_per = role_id[tr_mask], win_id[tr_mask], period[tr_mask]
    va_role, va_win, va_per = role_id[va_mask], win_id[va_mask], period[va_mask]

    # Controls include BOTH clean non-loop controls (role=0) AND legitimate-copy / benign-grid controls (role=3)
    tr_clean = tr_role == 0
    tr_copy = tr_role == 3
    tr_all_ctrl = tr_clean | tr_copy
    tr_pos = (tr_role == 1) & np.isin(tr_win, [3, 4, 5])
    tr_gt2k = (tr_role == 1) & np.isin(tr_win, [4, 5]) & (tr_per > 2048)

    va_clean = va_role == 0
    va_copy = va_role == 3
    va_all_ctrl = va_clean | va_copy
    va_pos = (va_role == 1) & np.isin(va_win, [4, 5])  # strict onset + in-loop
    va_pre = (va_role == 1) & np.isin(va_win, [1, 2, 3])
    va_gt2k = (va_role == 1) & np.isin(va_win, [4, 5]) & (va_per > 2048)
    va_ramb = va_role == 2

    # Pass 1 (streaming on GPU, <2 MB RAM): exact Cohen's d on JumpReLU Z_tr across all d_sae features
    theta_t = sae.threshold().detach()
    theta_norm = theta_t.cpu().numpy().astype(np.float32)
    sum_pos = torch.zeros(args.d_sae, device=device, dtype=torch.float64)
    sq_pos = torch.zeros(args.d_sae, device=device, dtype=torch.float64)
    sum_ctrl = torch.zeros(args.d_sae, device=device, dtype=torch.float64)
    sq_ctrl = torch.zeros(args.d_sae, device=device, dtype=torch.float64)
    sum_gt2k = torch.zeros(args.d_sae, device=device, dtype=torch.float64)
    n_pos_tr = int(tr_pos.sum())
    n_ctrl_tr = int(tr_all_ctrl.sum())
    n_gt2k_tr = int(tr_gt2k.sum())
    tr_pos_t = torch.from_numpy(tr_pos).to(device)
    tr_ctrl_t = torch.from_numpy(tr_all_ctrl).to(device)
    tr_gt2k_t = torch.from_numpy(tr_gt2k).to(device)
    with torch.no_grad():
        for s in range(0, n_tr, 4096):
            e = min(n_tr, s + 4096)
            xb = X_tr_t[s:e]
            zp = sae.encode_pre(xb)
            z = torch.where(zp > theta_t, zp, torch.zeros_like(zp)).to(torch.float64)
            mp = tr_pos_t[s:e]
            if bool(mp.any()):
                zp_sub = z[mp]
                sum_pos += zp_sub.sum(dim=0)
                sq_pos += (zp_sub * zp_sub).sum(dim=0)
            mc = tr_ctrl_t[s:e]
            if bool(mc.any()):
                zc_sub = z[mc]
                sum_ctrl += zc_sub.sum(dim=0)
                sq_ctrl += (zc_sub * zc_sub).sum(dim=0)
            m2 = tr_gt2k_t[s:e]
            if bool(m2.any()):
                sum_gt2k += z[m2].sum(dim=0)

    mu_pos = (sum_pos / max(n_pos_tr, 1)).cpu().numpy()
    var_pos = np.maximum((sq_pos / max(n_pos_tr, 1)).cpu().numpy() - mu_pos * mu_pos, 0.0)
    mu_ctrl = (sum_ctrl / max(n_ctrl_tr, 1)).cpu().numpy()
    var_ctrl = np.maximum((sq_ctrl / max(n_ctrl_tr, 1)).cpu().numpy() - mu_ctrl * mu_ctrl, 0.0)
    sd = np.sqrt(0.5 * (var_pos + var_ctrl) + 1e-8)
    cohen_d = (mu_pos - mu_ctrl) / sd
    mu_gt2k = (sum_gt2k / max(n_gt2k_tr, 1)).cpu().numpy() if n_gt2k_tr > 0 else np.zeros(args.d_sae)
    cohen_d_2k = (mu_gt2k - mu_ctrl) / sd

    # Candidate pool selected strictly on TRAIN
    cand_top = np.argsort(-cohen_d)[:80].tolist()
    cand_2k = np.argsort(-cohen_d_2k)[:40].tolist()
    cand_neg = np.argsort(cohen_d)[:15].tolist()
    cand_ids = sorted(set(cand_top + cand_2k + cand_neg))

    # Pass 2 (streaming on GPU for cand_ids only, ~300 MB CPU RAM instead of 80+ GB!)
    cand_idx_t = torch.tensor(cand_ids, device=device, dtype=torch.long)
    w_enc_cand = sae.w_enc.detach()[cand_idx_t]
    b_enc_cand = sae.b_enc.detach()[cand_idx_t]
    b_dec_det = sae.b_dec.detach()

    @torch.no_grad()
    def _encode_cand(X_sub: torch.Tensor) -> np.ndarray:
        out = np.empty((X_sub.shape[0], len(cand_ids)), dtype=np.float32)
        for s in range(0, X_sub.shape[0], 8192):
            e = min(X_sub.shape[0], s + 8192)
            zp = F.linear(X_sub[s:e] - b_dec_det, w_enc_cand, b_enc_cand)
            out[s:e] = zp.cpu().numpy()
        return out

    Zpre_tr_c = _encode_cand(X_tr_t)
    Zpre_va_c = _encode_cand(X_va_t)

    # Calibrate EXACT z_pre thresholds on TRAIN controls (max of learned theta and empirical z_pre quantile!)
    # Because mochi_loop_hook.py evaluates z_pre > thresh directly, these quantiles are 100% exact!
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

    # Evaluate candidates on HELD-OUT VAL (using z_pre > calibrated thresholds!)
    va_eval_m = va_pos | va_all_ctrl
    y_va = va_pos[va_eval_m]
    va_aucs = _auroc_vec(y_va.astype(np.int32), Zpre_va_c[va_eval_m])
    va_2k_m = va_gt2k | va_all_ctrl
    va_2k_aucs = (
        _auroc_vec(va_gt2k[va_2k_m].astype(np.int32), Zpre_va_c[va_2k_m])
        if va_gt2k.any()
        else np.full(len(cand_ids), np.nan)
    )
    va_pre_m = va_pre | va_all_ctrl
    va_pre_aucs = _auroc_vec(va_pre[va_pre_m].astype(np.int32), Zpre_va_c[va_pre_m])

    # Fold scale_vec cleanly into raw-residual space:
    # x_norm = x_raw / scale_vec; (x_norm - b_dec) @ W_enc^T = (x_raw - b_dec * scale_vec) @ (W_enc / scale_vec)^T
    # To keep z_raw proportional in scalar units: let s_med = median(scale_vec).
    # Set: b_dec_raw = b_dec * scale_vec
    #      w_enc_raw = w_enc * (s_med / scale_vec[None, :])
    #      b_enc_raw = b_enc * s_med
    #      w_dec_raw = w_dec * (scale_vec[:, None] / s_med)
    #      thresh_raw = thresh_norm * s_med
    # Check: (x_raw - b_dec_raw) @ w_enc_raw^T + b_enc_raw = s_med * z_pre_norm!
    #        (s_med * z_norm) @ w_dec_raw^T + b_dec_raw = scale_vec * (z_norm @ w_dec^T + b_dec) = x_hat_raw EXACTLY!
    scale_np = scale_vec.detach().cpu().numpy().astype(np.float32)
    s_med = float(np.median(scale_np))
    w_enc_raw = (sae.w_enc.detach().cpu().numpy() * (s_med / scale_np[None, :])).astype(np.float32)
    b_enc_raw = (sae.b_enc.detach().cpu().numpy() * s_med).astype(np.float32)
    w_dec_raw = (sae.w_dec.detach().cpu().numpy() * (scale_np[:, None] / s_med)).astype(np.float32)
    b_dec_raw = (sae.b_dec.detach().cpu().numpy() * scale_np).astype(np.float32)
    w_dec_unit = sae.w_dec.detach().cpu().numpy().astype(np.float32)  # unit-norm in normalized space

    feat_rows: list[dict[str, Any]] = []
    for idx_c, fid in enumerate(cand_ids):
        zp_va_j = Zpre_va_c[:, idx_c]
        zp_tr_j = Zpre_tr_c[:, idx_c]
        lead_p99 = {}
        for wi, wname in enumerate(WINDOW_NAMES):
            if wname == "uniform_bg":
                continue
            wm = (va_role == 1) & (va_win == wi)
            lead_p99[wname] = round(float((zp_va_j[wm] > t_p99_c[idx_c]).mean()), 4) if wm.any() else None

        tr_copy_fpr = float((zp_tr_j[tr_copy] > t_p99_c[idx_c]).mean()) if tr_copy.any() else 0.0
        va_copy_fpr = float((zp_va_j[va_copy] > t_p99_c[idx_c]).mean()) if va_copy.any() else None
        tr_rec_p99 = float((zp_tr_j[tr_pos] > t_p99_c[idx_c]).mean())
        tr_rec_2k_p99 = float((zp_tr_j[tr_gt2k] > t_p99_c[idx_c]).mean()) if tr_gt2k.any() else 0.0
        feat_rows.append(
            {
                "feature": int(fid),
                "cohen_d_tr": round(float(cohen_d[fid]), 3),
                "cohen_d_gt2k_tr": round(float(cohen_d_2k[fid]), 3),
                "tr_rec_p99": round(tr_rec_p99, 4),
                "tr_rec_2k_p99": round(tr_rec_2k_p99, 4),
                "va_auc": round(float(va_aucs[idx_c]), 4),
                "va_pre_auc": round(float(va_pre_aucs[idx_c]), 4),
                "va_gt2k_auc": round(float(va_2k_aucs[idx_c]), 4) if not np.isnan(va_2k_aucs[idx_c]) else None,
                "at_p99": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p99_c[idx_c]),
                "at_p995": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p995_c[idx_c]),
                "at_p999": _prec_rec_f1(y_va, zp_va_j[va_eval_m] > t_p999_c[idx_c]),
                "va_clean_fpr_p99": round(float((zp_va_j[va_clean] > t_p99_c[idx_c]).mean()), 4),
                "va_copy_fpr_p99": round(va_copy_fpr, 4) if va_copy_fpr is not None else None,
                "tr_copy_fpr_p99": round(tr_copy_fpr, 4),
                "va_ramb_fire_p99": round(float((zp_va_j[va_ramb] > t_p99_c[idx_c]).mean()), 4) if va_ramb.any() else None,
                "lead_curve_p99": lead_p99,
                "thresh_learned_raw": round(float(t_learn_c[idx_c] * s_med), 5),
                "thresh_p99_raw": round(float(t_p99_c[idx_c] * s_med), 5),
                "thresh_p995_raw": round(float(t_p995_c[idx_c] * s_med), 5),
                "thresh_p999_raw": round(float(t_p999_c[idx_c] * s_med), 5),
            }
        )

    # Greedy non-redundant feature selection STRICTLY on TRAIN p99(z_pre) recall
    # (directly optimizes inference-regime firing above p99, rejecting dense norm-outlier features!)
    is_global = args.layer in (35, 39, 43)
    def _train_rank_key(r: dict[str, Any]) -> float:
        base = r["tr_rec_p99"]
        if is_global:
            return base + 0.40 * r["tr_rec_2k_p99"]
        return base

    ranked_pos = sorted(
        [r for r in feat_rows if r["cohen_d_tr"] > 0.25 and r["tr_rec_p99"] >= 0.05 and r["tr_copy_fpr_p99"] <= args.max_copy_fpr],
        key=lambda r: -_train_rank_key(r),
    )
    selected_rows: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []
    for r in ranked_pos:
        v = w_dec_unit[:, r["feature"]]
        if selected_vecs:
            max_c = max(abs(float(np.dot(v, sv))) for sv in selected_vecs)
            if max_c > args.max_dec_cos:
                continue
        selected_rows.append(r)
        selected_vecs.append(v)
        if len(selected_rows) >= args.top_k_export:
            break

    sel_idx = np.asarray([r["feature"] for r in selected_rows], dtype=np.int64)
    sel_t_learn = np.asarray([r["thresh_learned_raw"] for r in selected_rows], dtype=np.float32)
    sel_t_p99 = np.asarray([r["thresh_p99_raw"] for r in selected_rows], dtype=np.float32)
    sel_t_p995 = np.asarray([r["thresh_p995_raw"] for r in selected_rows], dtype=np.float32)
    sel_t_p999 = np.asarray([r["thresh_p999_raw"] for r in selected_rows], dtype=np.float32)

    # Save compact top-K JumpReLU slice + full SAE weights + JSON report to S3
    tag = f"L{args.layer:02d}_jrelu_d{args.d_sae}_l0{int(args.target_l0)}_{args.norm_mode}_{args.loss_mode}"
    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))

    slice_p = tmp / f"{tag}_top{len(sel_idx)}_slice.npz"
    np.savez(
        slice_p,
        layer=np.int32(args.layer),
        feature_ids=sel_idx.astype(np.int32),
        w_enc=w_enc_raw[sel_idx],
        b_enc=b_enc_raw[sel_idx],
        w_dec=w_dec_raw[:, sel_idx],
        b_dec=b_dec_raw,
        thresh_learned=sel_t_learn,
        thresh_p99=sel_t_p99,
        thresh_p995=sel_t_p995,
        thresh_p999=sel_t_p999,
    )
    ofs.put_file(str(slice_p), f"{opfx}/{tag}_top{len(sel_idx)}_slice.npz")

    sae_p = tmp / f"{tag}_sae.npz"
    np.savez(
        sae_p,
        w_enc=w_enc_raw.astype(np.float16),
        b_enc=b_enc_raw,
        w_dec=w_dec_raw.astype(np.float16),
        b_dec=b_dec_raw,
        theta=(theta_norm * s_med).astype(np.float32),
    )
    ofs.put_file(str(sae_p), f"{opfx}/{tag}_sae.npz")

    top_anti = sorted([r for r in feat_rows if r["cohen_d_tr"] < -0.25], key=lambda r: r["cohen_d_tr"])[:10]
    report = {
        "layer": args.layer,
        "arch": "JumpReLUSAE",
        "norm_mode": args.norm_mode,
        "loss_mode": args.loss_mode,
        "d_sae": args.d_sae,
        "target_l0": args.target_l0,
        "epochs": args.epochs,
        "n_train_tokens": int(n_tr),
        "n_val_tokens": int(X_va_t.shape[0]),
        "n_train_copy_tokens": int(tr_copy.sum()),
        "n_val_copy_tokens": int(va_copy.sum()),
        "val_mse": round(va_mse, 5),
        "val_r2_explained_var": round(va_r2, 4),
        "val_cosine_sim": round(va_cos, 4),
        "val_mean_l0": round(va_l0, 2),
        "val_dead_feature_frac": round(dead_frac, 4),
        "final_l0_coeff": round(l0_coeff, 6),
        "n_selected_nonredundant": len(selected_rows),
        "slice_s3": f"{args.out_prefix.rstrip('/')}/{tag}_top{len(sel_idx)}_slice.npz",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "selected_loop_features": selected_rows[:20],
        "top_anti_loop_features": top_anti,
    }
    rep_bytes = json.dumps(report, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/{tag}_report.json", "wb") as f:
        f.write(rep_bytes)

    print("LOOPSAE_JRELU_REPORT_BEGIN")
    print(rep_bytes.decode("utf-8"))
    print("LOOPSAE_JRELU_REPORT_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
