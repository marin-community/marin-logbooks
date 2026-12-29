# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""L46 outlier characterization + SAE recipe sweep (DIRECTIVE-1145-L46).

Runs in one shared 1x GB200 job on the existing `activations/v2/layer_46.npy` cache:
  1. Characterizes L46 p99+ outliers (no training):
     - Norm percentiles (p10..p99.9, max)
     - Breakdown by position (BOS/pos==0, early prompt, prompt, first resp tok, early/late resp)
     - Breakdown by decoded token category (special/chat-template, newlines/whitespace,
       punctuation/delimiters, normal text) + top-25 outlier tokens
     - Breakdown by loop role & window (clean_ctrl, legit_copy, rambling, strict_loop pre/onset/in_loop)
     - Channel concentration: # channels holding 50/80/90/95/99% of p99+ and normal energy + top-20 channels
  2. Trains & evaluates L46 JumpReLU SAE recipes on the same cache:
     - recipe_a_exclude_outliers: exclude BOS/special/norm>p99.5 tokens (pass-through untouched in hook)
     - recipe_b_unit_rms_d16k: post-RMSNorm / token-norm-scaled JumpReLU (d=16384; encode h/rms(h), decode*rms(h))
     - recipe_b_unit_rms_d32k: post-RMSNorm / token-norm-scaled JumpReLU (d=32768)
     - recipe_c_excise_massive_ch: remove massive outlier channels from SAE input/output (leave untouched in hook)
     - recipe_ac_exclude_and_excise: combine outlier-token pass-through + massive-channel excision
  3. Ranks all recipes by val L0, dead %, norm-weighted rel_mse, val cosine, held-out copy FPR,
     held-out loop AUC, P>2k AUC, and p99/p999 precision & recall; saves top-32 slices to S3.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from tok_helpers import MOCHI_SFT2_HF_S3, download_tokenizer
from train_jumprelu_sae import JumpReLUSAE, WINDOW_NAMES, _auroc_vec, _prec_rec_f1

DELIM_RE = re.compile(r"^[\s.,;:!?\-_|/\\()\[\]{}<>`~\"'*+=#@]+$")
WS_NL_RE = re.compile(r"^[\s]+$")


def _load_token_strings_and_flags(
    panel_s3: str, trace_idx: np.ndarray, pos: np.ndarray, tmp: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, str], set[int]]:
    """Map every cached token (trace_idx, pos) to its exact token_id, prompt_len, and flags."""
    pfs, ppth = fs_factory.url_to_fs(panel_s3)
    panel_local = tmp / "panel_v2.jsonl.gz"
    pfs.get_file(ppth, str(panel_local))

    tok = download_tokenizer(MOCHI_SFT2_HF_S3, tmp / "mochi_tok")
    special_ids: set[int] = set(int(x) for x in getattr(tok, "all_special_ids", []) if x is not None)
    # Also include any added tokens matching <|...|>
    added = getattr(tok, "added_tokens_decoder", {}) or {}
    for tid, obj in added.items():
        s = str(getattr(obj, "content", obj))
        if s.startswith("<|") and s.endswith("|>"):
            special_ids.add(int(tid))

    trace_toks: dict[int, list[int]] = {}
    trace_plen: dict[int, int] = {}
    with gzip.open(panel_local, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            ti = int(rec["trace_idx"])
            trace_toks[ti] = rec["eval_token_ids"]
            trace_plen[ti] = int(rec["prompt_len"])

    n = int(trace_idx.size)
    token_ids = np.full(n, -1, dtype=np.int32)
    prompt_lens = np.zeros(n, dtype=np.int32)
    for i in range(n):
        ti = int(trace_idx[i])
        p = int(pos[i])
        tlist = trace_toks.get(ti)
        if tlist is not None and 0 <= p < len(tlist):
            token_ids[i] = int(tlist[p])
            prompt_lens[i] = trace_plen[ti]

    uniq_ids = [int(x) for x in np.unique(token_ids) if x >= 0]
    id_to_str: dict[int, str] = {}
    for tid in uniq_ids:
        try:
            id_to_str[tid] = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            id_to_str[tid] = f"<id:{tid}>"

    is_special = np.asarray([int(tid) in special_ids for tid in token_ids], dtype=bool)
    is_ws_nl = np.asarray([bool(WS_NL_RE.match(id_to_str.get(int(tid), ""))) for tid in token_ids], dtype=bool)
    is_delim = np.asarray(
        [
            (not is_special[i])
            and (not is_ws_nl[i])
            and bool(DELIM_RE.match(id_to_str.get(int(tid), "")))
            for i, tid in enumerate(token_ids)
        ],
        dtype=bool,
    )
    return token_ids, prompt_lens, is_special, is_ws_nl | is_delim, id_to_str, special_ids


def characterize_outliers(
    X_np: np.ndarray,
    meta: dict[str, np.ndarray],
    token_ids: np.ndarray,
    prompt_lens: np.ndarray,
    is_special: np.ndarray,
    id_to_str: dict[int, str],
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, list[int]]:
    """Step 1: Full outlier characterization (no training). Returns (report, norms_np, massive_ch_ids)."""
    n, d_in = X_np.shape
    norms = np.empty(n, dtype=np.float32)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        xb = torch.from_numpy(X_np[s:e].astype(np.float32)).to(device)
        norms[s:e] = xb.norm(dim=-1).cpu().numpy()

    pcts = {
        k: round(float(np.percentile(norms, q)), 2)
        for k, q in [
            ("p10", 10),
            ("p25", 25),
            ("p50", 50),
            ("p75", 75),
            ("p90", 90),
            ("p95", 95),
            ("p98", 98),
            ("p99", 99),
            ("p995", 99.5),
            ("p999", 99.9),
            ("max", 100),
        ]
    }
    p99 = float(np.percentile(norms, 99.0))
    p995 = float(np.percentile(norms, 99.5))
    p95 = float(np.percentile(norms, 95.0))
    out99 = norms >= p99
    out995 = norms >= p995
    norm_mask = norms <= p95

    pos = meta["pos"]
    role_id = meta["role_id"]
    win_id = meta["win_id"]
    period = meta["period"]

    # Position breakdown
    rel_resp = pos - prompt_lens
    pos_buckets = {
        "pos_eq_0_bos": pos == 0,
        "pos_1_to_9": (pos >= 1) & (pos <= 9),
        "prompt_pos_ge_10": (pos >= 10) & (pos < prompt_lens),
        "resp_first_tok": rel_resp == 0,
        "resp_1_to_15": (rel_resp >= 1) & (rel_resp <= 15),
        "resp_ge_16": rel_resp >= 16,
    }
    by_position = {}
    for name, m in pos_buckets.items():
        cnt = int(m.sum())
        o99_c = int((m & out99).sum())
        o995_c = int((m & out995).sum())
        by_position[name] = {
            "total": cnt,
            "n_p99plus": o99_c,
            "share_of_p99plus": round(o99_c / max(int(out99.sum()), 1), 4),
            "rate_within_bucket_p99": round(o99_c / max(cnt, 1), 4),
            "n_p995plus": o995_c,
            "med_norm": round(float(np.median(norms[m])), 1) if cnt > 0 else None,
        }

    # Token-type breakdown
    is_nl = np.asarray(["\n" in id_to_str.get(int(t), "") and not is_special[i] for i, t in enumerate(token_ids)], dtype=bool)
    is_ws = np.asarray(
        [(not is_special[i]) and (not is_nl[i]) and bool(WS_NL_RE.match(id_to_str.get(int(t), ""))) for i, t in enumerate(token_ids)],
        dtype=bool,
    )
    is_delim = np.asarray(
        [(not is_special[i]) and (not is_nl[i]) and (not is_ws[i]) and bool(DELIM_RE.match(id_to_str.get(int(t), ""))) for i, t in enumerate(token_ids)],
        dtype=bool,
    )
    is_other = ~(is_special | is_nl | is_ws | is_delim)
    by_tok_type = {}
    for name, m in [
        ("special_or_chat_template", is_special),
        ("contains_newline", is_nl),
        ("whitespace_only", is_ws),
        ("punctuation_delimiter", is_delim),
        ("regular_word_or_num", is_other),
    ]:
        cnt = int(m.sum())
        o99_c = int((m & out99).sum())
        by_tok_type[name] = {
            "total": cnt,
            "n_p99plus": o99_c,
            "share_of_p99plus": round(o99_c / max(int(out99.sum()), 1), 4),
            "rate_within_type_p99": round(o99_c / max(cnt, 1), 4),
            "med_norm": round(float(np.median(norms[m])), 1) if cnt > 0 else None,
        }

    # Top-25 exact tokens among p99+
    c99 = Counter(int(t) for t in token_ids[out99])
    top_tokens_p99 = []
    for tid, cnt in c99.most_common(25):
        m_tid = token_ids == tid
        top_tokens_p99.append(
            {
                "token_id": tid,
                "repr": repr(id_to_str.get(tid, f"<id:{tid}>"))[:40],
                "n_p99plus": cnt,
                "share_of_p99plus": round(cnt / max(int(out99.sum()), 1), 4),
                "total_in_cache": int(m_tid.sum()),
                "p99_rate_for_token": round(cnt / max(int(m_tid.sum()), 1), 4),
                "mean_norm_in_p99": round(float(norms[m_tid & out99].mean()), 1),
            }
        )

    # Role & loop-window breakdown
    role_names = {0: "clean_ctrl", 1: "strict_loop", 2: "rambling", 3: "legit_copy"}
    by_role = {}
    for rid, rname in role_names.items():
        m = role_id == rid
        cnt = int(m.sum())
        o99_c = int((m & out99).sum())
        by_role[rname] = {
            "total": cnt,
            "n_p99plus": o99_c,
            "share_of_p99plus": round(o99_c / max(int(out99.sum()), 1), 4),
            "rate_within_role_p99": round(o99_c / max(cnt, 1), 4),
            "p50_norm": round(float(np.percentile(norms[m], 50)), 1) if cnt > 0 else None,
            "p99_norm": round(float(np.percentile(norms[m], 99)), 1) if cnt > 0 else None,
        }

    by_loop_window = {}
    for wi, wname in enumerate(WINDOW_NAMES):
        m = (role_id == 1) & (win_id == wi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        o99_c = int((m & out99).sum())
        by_loop_window[wname] = {
            "total": cnt,
            "n_p99plus": o99_c,
            "rate_within_window_p99": round(o99_c / max(cnt, 1), 4),
            "p50_norm": round(float(np.percentile(norms[m], 50)), 1),
            "p99_norm": round(float(np.percentile(norms[m], 99)), 1),
        }

    # Also check strict_loop by period bucket
    for pname, pm in [
        ("loop_in_le64", (role_id == 1) & np.isin(win_id, [4, 5]) & (period <= 64)),
        ("loop_in_65_2048", (role_id == 1) & np.isin(win_id, [4, 5]) & (period > 64) & (period <= 2048)),
        ("loop_in_gt2048", (role_id == 1) & np.isin(win_id, [4, 5]) & (period > 2048)),
    ]:
        cnt = int(pm.sum())
        if cnt > 0:
            o99_c = int((pm & out99).sum())
            by_loop_window[pname] = {
                "total": cnt,
                "n_p99plus": o99_c,
                "rate_within_window_p99": round(o99_c / max(cnt, 1), 4),
                "p50_norm": round(float(np.percentile(norms[pm], 50)), 1),
                "p99_norm": round(float(np.percentile(norms[pm], 99)), 1),
            }

    # Channel concentration (GPU streaming, exact float64)
    sq_out99 = torch.zeros(d_in, device=device, dtype=torch.float64)
    sq_norm = torch.zeros(d_in, device=device, dtype=torch.float64)
    sq_all = torch.zeros(d_in, device=device, dtype=torch.float64)
    max_abs = torch.zeros(d_in, device=device, dtype=torch.float32)
    out99_t = torch.from_numpy(out99).to(device)
    norm_t = torch.from_numpy(norm_mask).to(device)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        xb = torch.from_numpy(X_np[s:e].astype(np.float32)).to(device)
        xb2 = xb.to(torch.float64).pow(2)
        sq_all += xb2.sum(dim=0)
        max_abs = torch.maximum(max_abs, xb.abs().max(dim=0).values)
        mo = out99_t[s:e]
        if bool(mo.any()):
            sq_out99 += xb2[mo].sum(dim=0)
        mn = norm_t[s:e]
        if bool(mn.any()):
            sq_norm += xb2[mn].sum(dim=0)

    e_out99 = (sq_out99 / max(int(out99.sum()), 1)).cpu().numpy()
    e_norm = (sq_norm / max(int(norm_mask.sum()), 1)).cpu().numpy()
    e_all = (sq_all / n).cpu().numpy()
    max_abs_np = max_abs.cpu().numpy()

    frac_out99 = e_out99 / max(e_out99.sum(), 1e-12)
    frac_norm = e_norm / max(e_norm.sum(), 1e-12)
    frac_all = e_all / max(e_all.sum(), 1e-12)

    order_out = np.argsort(-frac_out99)
    cum_out = np.cumsum(frac_out99[order_out])
    order_norm = np.argsort(-frac_norm)
    cum_norm = np.cumsum(frac_norm[order_norm])
    order_all = np.argsort(-frac_all)
    cum_all = np.cumsum(frac_all[order_all])

    def _k_for(cum: np.ndarray, thr: float) -> int:
        return int(np.searchsorted(cum, thr) + 1)

    ch_conc = {
        "n_ch_for_p99plus_energy": {f"{int(t*100)}pct": _k_for(cum_out, t) for t in (0.50, 0.80, 0.90, 0.95, 0.99)},
        "n_ch_for_normal_energy": {f"{int(t*100)}pct": _k_for(cum_norm, t) for t in (0.50, 0.80, 0.90, 0.95, 0.99)},
        "n_ch_for_all_energy": {f"{int(t*100)}pct": _k_for(cum_all, t) for t in (0.50, 0.80, 0.90, 0.95, 0.99)},
        "top20_outlier_channels": [
            {
                "ch": int(c),
                "pct_p99plus_energy": round(float(frac_out99[c] * 100), 3),
                "pct_normal_energy": round(float(frac_norm[c] * 100), 3),
                "rms_p99plus": round(float(math.sqrt(e_out99[c])), 2),
                "rms_normal": round(float(math.sqrt(e_norm[c])), 2),
                "rms_ratio_out_over_norm": round(float(math.sqrt(e_out99[c] / max(e_norm[c], 1e-8))), 2),
                "max_abs": round(float(max_abs_np[c]), 1),
            }
            for c in order_out[:20]
        ],
    }

    # Select massive channels for Recipe (c): channels carrying >=0.25% of p99+ energy OR >=5x RMS ratio & >=0.05% energy
    # (typically the exact 2-32 massive activation dims; cap at 64 so >98.9% of residual dims remain in the SAE)
    massive_ch = [
        int(c)
        for c in order_out[:64]
        if (frac_out99[c] >= 0.0025) or (frac_out99[c] >= 0.0005 and math.sqrt(e_out99[c] / max(e_norm[c], 1e-8)) >= 5.0)
    ]
    if not massive_ch:
        massive_ch = [int(c) for c in order_out[:16]]

    # Norm distribution after excising massive_ch
    keep_mask = np.ones(d_in, dtype=bool)
    keep_mask[massive_ch] = False
    keep_t = torch.from_numpy(keep_mask).to(device)
    norms_clean = np.empty(n, dtype=np.float32)
    for s in range(0, n, 32768):
        e = min(n, s + 32768)
        xb = torch.from_numpy(X_np[s:e].astype(np.float32)).to(device)
        norms_clean[s:e] = xb[:, keep_t].norm(dim=-1).cpu().numpy()
    pcts_after_excise = {
        k: round(float(np.percentile(norms_clean, q)), 2)
        for k, q in [("p50", 50), ("p95", 95), ("p99", 99), ("p995", 99.5), ("max", 100)]
    }

    report = {
        "n_tokens": n,
        "d_in": d_in,
        "norm_percentiles": pcts,
        "norm_ratio_p99_over_p50": round(pcts["p99"] / max(pcts["p50"], 1e-6), 2),
        "norm_ratio_max_over_p50": round(pcts["max"] / max(pcts["p50"], 1e-6), 2),
        "by_position": by_position,
        "by_token_type": by_tok_type,
        "top25_tokens_in_p99plus": top_tokens_p99,
        "by_role": by_role,
        "by_loop_window": by_loop_window,
        "channel_concentration": ch_conc,
        "auto_massive_channels_count": len(massive_ch),
        "auto_massive_channels": massive_ch,
        "norm_percentiles_after_excising_massive_ch": pcts_after_excise,
        "norm_ratio_p99_over_p50_after_excise": round(
            pcts_after_excise["p99"] / max(pcts_after_excise["p50"], 1e-6), 2
        ),
    }
    return report, norms, massive_ch


def run_recipe(
    recipe_name: str,
    mode: str,  # "exclude_outliers" | "unit_rms" | "excise_ch" | "exclude_and_excise"
    d_sae: int,
    X_np: np.ndarray,
    norms_np: np.ndarray,
    meta: dict[str, np.ndarray],
    is_special: np.ndarray,
    massive_ch: list[int],
    out_prefix: str,
    tmp: Path,
    device: torch.device,
    *,
    target_l0: float = 64.0,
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
    pos = meta["pos"]

    tr_base = split_id == 0
    va_mask = split_id == 1

    # Outlier token cap computed strictly on TRAIN
    norm_cap = float(np.percentile(norms_np[tr_base], 99.5))
    exclude_tok = mode in ("exclude_outliers", "exclude_and_excise")
    excise_ch = mode in ("excise_ch", "exclude_and_excise")
    unit_rms = mode == "unit_rms"

    if exclude_tok:
        tr_keep_tok = tr_base & (norms_np <= norm_cap) & (pos > 0) & (~is_special)
    else:
        tr_keep_tok = tr_base

    keep_ch_np = np.ones(d_in, dtype=np.float32)
    if excise_ch:
        keep_ch_np[massive_ch] = 0.0
    keep_ch_t = torch.from_numpy(keep_ch_np).to(device)

    X_tr_raw = torch.from_numpy(X_np[tr_keep_tok].astype(np.float32)).to(device)
    X_va_raw = torch.from_numpy(X_np[va_mask].astype(np.float32)).to(device)
    if excise_ch:
        X_tr_raw = X_tr_raw * keep_ch_t
        X_va_raw = X_va_raw * keep_ch_t

    if unit_rms:
        r_tr = (X_tr_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        r_va = (X_va_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        X_tr_t = X_tr_raw / r_tr
        X_va_t = X_va_raw / r_va
        s_scalar = 1.0
    else:
        # Scalar RMS over active channels
        denom_ch = float(keep_ch_np.sum()) if excise_ch else float(d_in)
        s_scalar = float((X_tr_raw.pow(2).sum(dim=-1).mean() / denom_ch).sqrt().clamp_min(1e-3).item())
        X_tr_t = X_tr_raw / s_scalar
        X_va_t = X_va_raw / s_scalar
    del X_tr_raw, X_va_raw
    torch.cuda.empty_cache()

    mean_tr = X_tr_t.mean(dim=0)
    if excise_ch:
        mean_tr = mean_tr * keep_ch_t

    n_tr = X_tr_t.shape[0]
    n_va = X_va_t.shape[0]
    print(
        f"[{recipe_name}] mode={mode} d_sae={d_sae} n_tr={n_tr} n_va={n_va} "
        f"s_scalar={s_scalar:.4f} norm_cap={norm_cap:.1f} n_excised_ch={len(massive_ch) if excise_ch else 0}",
        flush=True,
    )

    sae = JumpReLUSAE(d_in, d_sae, init_theta=0.50, bandwidth=0.25).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(mean_tr)
        if excise_ch:
            sae.w_enc.data.mul_(keep_ch_t.unsqueeze(0))
            sae.w_dec.data.mul_(keep_ch_t.unsqueeze(1))
            sae.normalize_decoder()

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
    k_warm = max(8, int(round(target_l0)))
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
                print(f"[{recipe_name}] Transition TopK->JumpReLU ep {ep}: cut={global_cut:.3f} init_L0={test_l0:.1f}", flush=True)

        use_topk = ep < topk_warmup_epochs
        perm = torch.randperm(n_tr, device=device)
        ep_mse, ep_l0, n_b = 0.0, 0.0, 0
        for s in range(0, n_tr, batch_size):
            step += 1
            warmup_steps = max(1, int(0.05 * total_steps))
            if step < warmup_steps:
                lr_scale = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1.0, total_steps - warmup_steps)
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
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
            if excise_ch:
                if sae.w_enc.grad is not None:
                    sae.w_enc.grad.mul_(keep_ch_t.unsqueeze(0))
                if sae.w_dec.grad is not None:
                    sae.w_dec.grad.mul_(keep_ch_t.unsqueeze(1))
                if sae.b_dec.grad is not None:
                    sae.b_dec.grad.mul_(keep_ch_t)
            if sae.w_dec.grad is not None:
                proj = (sae.w_dec.grad * sae.w_dec.data).sum(dim=0, keepdim=True)
                sae.w_dec.grad.sub_(proj * sae.w_dec.data)
            opt.step()
            with torch.no_grad():
                if excise_ch:
                    sae.w_enc.data.mul_(keep_ch_t.unsqueeze(0))
                    sae.w_dec.data.mul_(keep_ch_t.unsqueeze(1))
                    sae.b_dec.data.mul_(keep_ch_t)
                sae.normalize_decoder()
                fired = (z > 0).any(dim=0)
                last_fired[fired] = step
                if not use_topk and ep < epochs - 2:
                    rel_err = max(-1.0, min(1.0, (float(l0.item()) - target_l0) / max(target_l0, 1.0)))
                    l0_coeff = float(max(1e-5, min(25.0, l0_coeff * math.exp(0.03 * rel_err))))
            ep_mse += float(mse.item())
            ep_l0 += float(l0.item())
            n_b += 1

        if (ep + 1) in (8, 12, 16, epochs):
            with torch.no_grad():
                # Compute val metrics: standard MSE, norm-weighted rel_mse (||x-xh||^2 / ||x||^2), cos, L0, dead%
                va_norms_np = norms_np[va_mask]
                va_in_cap = (va_norms_np <= norm_cap) if exclude_tok else np.ones(n_va, dtype=bool)
                va_in_cap_t = torch.from_numpy(va_in_cap).to(device)
                rel_mses, coss, l0s = [], [], []
                var_num, var_den = 0.0, 0.0
                va_mean = X_va_t[va_in_cap_t].mean(dim=0)
                val_fired = torch.zeros(d_sae, device=device, dtype=torch.bool)
                cnt_eval = 0
                for s in range(0, n_va, 4096):
                    e = min(n_va, s + 4096)
                    xb = X_va_t[s:e]
                    mb = va_in_cap_t[s:e]
                    if not bool(mb.any()):
                        continue
                    xb = xb[mb]
                    xh, z, _, l0_v, _ = sae(xb)
                    err2 = (xb - xh).pow(2).sum(dim=-1)
                    x2 = xb.pow(2).sum(dim=-1).clamp_min(1e-8)
                    rel_mses.append(float((err2 / x2).sum().item()))
                    coss.append(float(F.cosine_similarity(xb, xh, dim=-1).sum().item()))
                    l0s.append(float(l0_v.item()) * xb.shape[0])
                    var_num += float(err2.sum().item())
                    var_den += float(((xb - va_mean) ** 2).sum().item())
                    val_fired |= (z > 0).any(dim=0)
                    cnt_eval += xb.shape[0]
                va_rel_mse = sum(rel_mses) / max(cnt_eval, 1)
                va_r2 = 1.0 - var_num / max(var_den, 1e-12)
                va_cos = sum(coss) / max(cnt_eval, 1)
                va_l0 = sum(l0s) / max(cnt_eval, 1)
                dead_frac = 1.0 - float(val_fired.float().mean().item())
                print(
                    f"[{recipe_name}] ep {ep+1:2d}/{epochs} tr_mse={ep_mse/n_b:.5f} tr_L0={ep_l0/n_b:.1f} "
                    f"va_rel_mse={va_rel_mse:.5f} va_R2={va_r2:.4f} va_cos={va_cos:.4f} va_L0={va_l0:.1f} "
                    f"dead={dead_frac:.4f} l0_c={l0_coeff:.4g}",
                    flush=True,
                )

    # Streaming GPU feature scoring (exact same anti-leakage protocol as train_jumprelu_sae.py!)
    tr_role, tr_win, tr_per = role_id[tr_keep_tok], win_id[tr_keep_tok], period[tr_keep_tok]
    va_role, va_win, va_per = role_id[va_mask], win_id[va_mask], period[va_mask]
    va_norms_np = norms_np[va_mask]
    va_ok_tok = (va_norms_np <= norm_cap) if exclude_tok else np.ones(n_va, dtype=bool)

    tr_clean = tr_role == 0
    tr_copy = tr_role == 3
    tr_all_ctrl = tr_clean | tr_copy
    tr_pos = (tr_role == 1) & np.isin(tr_win, [3, 4, 5])
    tr_gt2k = (tr_role == 1) & np.isin(tr_win, [4, 5]) & (tr_per > 2048)

    va_clean = va_role == 0
    va_copy = va_role == 3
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
    # Apply exact hook pass-through mask on val (for exclude_outliers, hook outputs 0 on norm > norm_cap!)
    if exclude_tok:
        Zpre_va_eff = np.where(va_ok_tok[:, None], Zpre_va_c, -1e6)
    else:
        Zpre_va_eff = Zpre_va_c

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
    va_aucs = _auroc_vec(y_va.astype(np.int32), Zpre_va_eff[va_eval_m])
    va_2k_m = va_gt2k | va_all_ctrl
    va_2k_aucs = _auroc_vec(va_gt2k[va_2k_m].astype(np.int32), Zpre_va_eff[va_2k_m])
    va_pre_m = va_pre | va_all_ctrl
    va_pre_aucs = _auroc_vec(va_pre[va_pre_m].astype(np.int32), Zpre_va_eff[va_pre_m])

    # Export raw-space parameters (for unit_rms, weights operate directly in unit-RMS space; hook divides & rescales by rms!)
    w_enc_raw = sae.w_enc.detach().cpu().numpy().astype(np.float32)
    b_enc_raw = (sae.b_enc.detach().cpu().numpy() * s_scalar).astype(np.float32)
    w_dec_raw = sae.w_dec.detach().cpu().numpy().astype(np.float32)
    b_dec_raw = (sae.b_dec.detach().cpu().numpy() * s_scalar).astype(np.float32)
    w_dec_unit = w_dec_raw.copy()

    feat_rows = []
    for idx_c, fid in enumerate(cand_ids):
        zp_va_j = Zpre_va_eff[:, idx_c]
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
        v = w_dec_unit[:, r["feature"]]
        if selected_vecs and max(abs(float(np.dot(v, sv))) for sv in selected_vecs) > max_dec_cos:
            continue
        selected_rows.append(r)
        selected_vecs.append(v)
        if len(selected_rows) >= top_k_export:
            break

    sel_idx = np.asarray([r["feature"] for r in selected_rows], dtype=np.int64)
    ofs, opfx = fs_factory.url_to_fs(out_prefix.rstrip("/"))
    slice_fname = f"L46_{recipe_name}_top{len(sel_idx)}_slice.npz"
    slice_p = tmp / slice_fname
    np.savez(
        slice_p,
        layer=np.int32(46),
        recipe=np.array(recipe_name),
        input_mode=np.array("unit_rms" if unit_rms else "raw"),
        norm_cap=np.float32(norm_cap if exclude_tok else 0.0),
        excised_channels=np.asarray(massive_ch if excise_ch else [], dtype=np.int32),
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

    # Summary stats over top-5 selected features
    top5 = selected_rows[:5]
    best_auc = max((r["va_auc"] for r in selected_rows), default=0.0)
    best_2k = max((r["va_gt2k_auc"] for r in selected_rows), default=0.0)
    mean_copy_fpr = float(np.mean([r["va_copy_fpr_p99"] for r in top5 if r["va_copy_fpr_p99"] is not None])) if top5 else None

    del X_tr_t, X_va_t, sae
    torch.cuda.empty_cache()

    return {
        "recipe": recipe_name,
        "mode": mode,
        "d_sae": d_sae,
        "input_mode": "unit_rms" if unit_rms else "raw",
        "norm_cap": round(norm_cap, 2) if exclude_tok else None,
        "n_excised_channels": len(massive_ch) if excise_ch else 0,
        "n_train_tokens": int(n_tr),
        "val_mean_l0": round(va_l0, 2),
        "val_dead_feature_frac": round(dead_frac, 4),
        "val_rel_mse": round(va_rel_mse, 5),
        "val_r2": round(va_r2, 4),
        "val_cos": round(va_cos, 4),
        "n_selected": len(selected_rows),
        "best_va_auc": round(best_auc, 4),
        "best_gt2k_auc": round(best_2k, 4),
        "top5_mean_copy_fpr_p99": round(mean_copy_fpr, 4) if mean_copy_fpr is not None else None,
        "slice_s3": f"{out_prefix.rstrip('/')}/{slice_fname}",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "selected_top10": selected_rows[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--act-prefix", default="s3://marin-us-east-08a/marin/experiments/loop-sae/activations/v2")
    parser.add_argument("--panel-s3", default="s3://marin-us-east-08a/marin/experiments/loop-sae/activations/v2/panel_v2.jsonl.gz")
    parser.add_argument("--out-prefix", default="s3://marin-us-east-08a/marin/experiments/loop-sae/sae_l46_recipes")
    args = parser.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = Path("/tmp/loopsae_l46_recipes")
    tmp.mkdir(parents=True, exist_ok=True)

    afs, apfx = fs_factory.url_to_fs(args.act_prefix.rstrip("/"))
    meta_p = tmp / "token_meta.npz"
    lay_p = tmp / "layer_46.npy"
    afs.get_file(f"{apfx}/token_meta.npz", str(meta_p))
    afs.get_file(f"{apfx}/layer_46.npy", str(lay_p))

    meta_npz = np.load(meta_p)
    meta = {k: meta_npz[k] for k in meta_npz.files}
    X_np = np.load(lay_p)

    token_ids, prompt_lens, is_special, _, id_to_str, _ = _load_token_strings_and_flags(
        args.panel_s3, meta["trace_idx"], meta["pos"], tmp
    )

    # Step 1: Characterize L46 outliers (no training)
    outlier_rep, norms_np, massive_ch = characterize_outliers(
        X_np, meta, token_ids, prompt_lens, is_special, id_to_str, device
    )
    ofs, opfx = fs_factory.url_to_fs(args.out_prefix.rstrip("/"))
    out_bytes = json.dumps(outlier_rep, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/l46_outlier_characterization.json", "wb") as f:
        f.write(out_bytes)
    print("LOOPSAE_L46_OUTLIERS_BEGIN", flush=True)
    print(out_bytes.decode("utf-8"), flush=True)
    print("LOOPSAE_L46_OUTLIERS_END", flush=True)

    # Step 2: Train & evaluate Recipes a, b (16k & 32k), c, and a+c on the exact same cache
    recipe_specs = [
        ("recipe_a_exclude_outliers_d16k", "exclude_outliers", 16384),
        ("recipe_b_unit_rms_d16k", "unit_rms", 16384),
        ("recipe_b_unit_rms_d32k", "unit_rms", 32768),
        ("recipe_c_excise_massive_ch_d16k", "excise_ch", 16384),
        ("recipe_ac_exclude_and_excise_d16k", "exclude_and_excise", 16384),
    ]
    recipe_results = []
    for rname, rmode, dsae in recipe_specs:
        res = run_recipe(
            rname, rmode, dsae, X_np, norms_np, meta, is_special, massive_ch, args.out_prefix, tmp, device
        )
        recipe_results.append(res)

    final = {
        "total_elapsed_sec": round(time.monotonic() - t_all, 1),
        "outlier_summary": {
            "norm_percentiles": outlier_rep["norm_percentiles"],
            "auto_massive_channels_count": outlier_rep["auto_massive_channels_count"],
            "auto_massive_channels": outlier_rep["auto_massive_channels"],
            "norm_percentiles_after_excise": outlier_rep["norm_percentiles_after_excising_massive_ch"],
        },
        "recipes": recipe_results,
    }
    rep_bytes = json.dumps(final, indent=2).encode("utf-8")
    with ofs.open(f"{opfx}/l46_recipes_report.json", "wb") as f:
        f.write(rep_bytes)
    print("LOOPSAE_L46_RECIPES_BEGIN", flush=True)
    print(rep_bytes.decode("utf-8"), flush=True)
    print("LOOPSAE_L46_RECIPES_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
