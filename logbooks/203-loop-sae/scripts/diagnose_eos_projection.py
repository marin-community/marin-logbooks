# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Diagnose direct lm_head projection of L45/L46 SAE clamp vectors (-W_dec) onto EOS / <|im_end|> / </think>.

Tests loop-regress's hypothesis for the 3.4% (F1 v2) -> 5.6-5.9% (H3/F1 v3) premature <|im_end|>
before </think> failure mode on Mochi SFT2 (step-404731). Runs on 1 CPU in ~45s.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import rigging.filesystem.factory as fs_factory
from transformers import AutoTokenizer

HF_DIR = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
HOOK_F1_V3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armF1-v3-L45-L46-urms.npz"
HOOK_H2 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/hooks/mochi-sft2-armH2-armC-f2v2-jrelu.npz"


def _dl(uri: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    fs, pth = fs_factory.url_to_fs(uri)
    fs.get_file(pth, str(dest))
    return dest


def _load_tensor_from_hf(hf_dir: str, tensor_names: list[str], tmp: Path) -> dict[str, np.ndarray]:
    idx_path = _dl(f"{hf_dir}/model.safetensors.index.json", tmp / "index.json")
    wm = json.loads(idx_path.read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name in tensor_names:
        if name not in wm:
            # fuzzy fallback
            cands = [k for k in wm if k.endswith(name) or name in k]
            raise KeyError(f"{name!r} not in weight_map; candidates={cands[:10]}")
        by_shard.setdefault(wm[name], []).append(name)

    out: dict[str, np.ndarray] = {}
    for shard, names in by_shard.items():
        lp = _dl(f"{hf_dir}/{shard}", tmp / shard)
        with safe_open(str(lp), framework="numpy") as f:
            for n in names:
                arr = f.get_tensor(n)
                # safetensors numpy framework may return bf16 as uint16 or float16; handle via torch if needed
                out[n] = arr
    return out


def _bf16_to_f32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    # bfloat16 raw uint16 bits -> float32 by shifting left 16 bits
    if arr.dtype == np.uint16 or str(arr.dtype) == "bfloat16":
        u32 = arr.view(np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32)
    return arr.astype(np.float32)


def _read_safetensors_f32(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for n in names:
            meta = header[n]
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            off0, off1 = meta["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dtype_str == "BF16":
                u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape)
            elif dtype_str == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {n}")
            out[n] = arr
    return out


def main() -> int:
    tmp = Path("/tmp/diag_eos_proj")
    tmp.mkdir(parents=True, exist_ok=True)

    # Discover exact weight names for lm_head and final norm
    idx_path = _dl(f"{HF_DIR}/model.safetensors.index.json", tmp / "index.json")
    wm = json.loads(idx_path.read_text())["weight_map"]
    lm_key = "lm_head.weight" if "lm_head.weight" in wm else next(k for k in wm if "lm_head" in k and k.endswith("weight"))
    norm_key = "model.norm.weight" if "model.norm.weight" in wm else None
    print(f"Found lm_head={lm_key!r} (shard={wm[lm_key]}), final_norm={norm_key!r}", flush=True)

    need = [lm_key] + ([norm_key] if norm_key else [])
    by_shard: dict[str, list[str]] = {}
    for k in need:
        by_shard.setdefault(wm[k], []).append(k)

    tensors: dict[str, np.ndarray] = {}
    for shard, names in by_shard.items():
        lp = _dl(f"{HF_DIR}/{shard}", tmp / shard)
        tensors.update(_read_safetensors_f32(lp, names))

    lm_head = tensors[lm_key]  # [V, D]
    gamma = tensors[norm_key] if norm_key else np.ones(lm_head.shape[1], dtype=np.float32)
    print(f"lm_head shape={lm_head.shape}, gamma shape={gamma.shape}, gamma_rms={np.sqrt(np.mean(gamma**2)):.4f}", flush=True)

    # Load tokenizer
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        try:
            _dl(f"{HF_DIR}/{tok_file}", tmp / tok_file)
        except Exception:
            pass
    tok = AutoTokenizer.from_pretrained(str(tmp), trust_remote_code=True)
    probe_toks = [
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</think>",
        "<think>",
        "\n",
        "\n\n",
        ".",
        "Final",
        "Answer",
    ]
    special_ids: dict[str, int] = {}
    if tok.eos_token_id is not None:
        special_ids[f"EOS({tok.eos_token!r})"] = int(tok.eos_token_id)
    for s in probe_toks:
        tid = tok.convert_tokens_to_ids(s)
        if tid is not None and tid != tok.unk_token_id and 0 <= int(tid) < lm_head.shape[0]:
            special_ids[s] = int(tid)
        else:
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1 and 0 <= ids[0] < lm_head.shape[0]:
                special_ids[s] = int(ids[0])
    print("Tracked token IDs:", special_ids, flush=True)

    # Precompute effective unembedding rows: E_eff = lm_head * gamma[None, :]
    e_eff = lm_head * gamma[None, :]  # [V, D]
    e_norms = np.linalg.norm(e_eff, axis=1) + 1e-8

    report: dict[str, Any] = {
        "lm_head_key": lm_key,
        "final_norm_key": norm_key,
        "vocab_size": int(lm_head.shape[0]),
        "d_model": int(lm_head.shape[1]),
        "special_ids": special_ids,
        "layers": {},
    }

    # Analyze F1 v3 hook (L45 d32k, L46 unit_rms d16k) AND H2 hook (L35, L39, L43, L44)
    f1v3_path = _dl(HOOK_F1_V3, tmp / "f1v3.npz")
    h2_path = _dl(HOOK_H2, tmp / "h2.npz")
    sources = [
        ("F1v3_L45_d32k", f1v3_path, 45),
        ("F1v3_L46_urms_d16k", f1v3_path, 46),
        ("H2_L35_d16k", h2_path, 35),
        ("H2_L39_d16k", h2_path, 39),
        ("H2_L43_d16k", h2_path, 43),
        ("H2_L44_d16k", h2_path, 44),
    ]

    # Basis of EOS unembedding directions (in residual space, weighted by gamma)
    eos_names = [k for k in special_ids if ("im_end" in k or "endoftext" in k or "EOS" in k)]
    eos_id_list = sorted({special_ids[k] for k in eos_names})
    u_eos_raw = e_eff[eos_id_list]  # [M, D]
    # Orthonormal basis via QR
    q_eos, _ = np.linalg.qr(u_eos_raw.T)  # [D, M]

    for tag, npz_path, L in sources:
        with np.load(npz_path, allow_pickle=False) as d:
            w_dec = d[f"f1_L{L}_w_dec"].astype(np.float32)  # [D, K]
            alpha = d[f"f1_L{L}_alpha"].astype(np.float32)  # [K]
        k_n = w_dec.shape[1]
        # Clamping subtracts (z * alpha) @ w_dec.T -> direction pushed INTO residual is -w_dec[:, j]
        neg_w = -w_dec  # [D, K]
        logits = e_eff @ neg_w  # [V, K]
        mean_l = logits.mean(axis=0)
        std_l = logits.std(axis=0) + 1e-8

        feats_out = []
        for j in range(k_n):
            col = logits[:, j]
            w_norm = float(np.linalg.norm(neg_w[:, j]) + 1e-8)
            order = np.argsort(col)
            top_pos = [(int(i), tok.decode([int(i)]), round(float(col[i]), 3)) for i in order[-6:][::-1]]
            top_neg = [(int(i), tok.decode([int(i)]), round(float(col[i]), 3)) for i in order[:6]]
            sp_stats = {}
            for sname, tid in special_ids.items():
                val = float(col[tid])
                z = (val - float(mean_l[j])) / float(std_l[j])
                rank_hi = int((col > val).sum()) + 1  # 1 = highest boosted token in entire vocab!
                cos = val / (w_norm * float(e_norms[tid]))
                sp_stats[sname] = {
                    "dot": round(val, 4),
                    "z": round(z, 2),
                    "rank": rank_hi,
                    "cos": round(cos, 4),
                }
            # Norm fraction lost by orthogonalizing against EOS basis
            proj = q_eos @ (q_eos.T @ neg_w[:, j])
            frac_removed = float(np.dot(proj, proj) / (w_norm * w_norm))
            feats_out.append(
                {
                    "slot": j,
                    "alpha": round(float(alpha[j]), 2),
                    "w_norm": round(w_norm, 4),
                    "eos_proj_energy_frac": round(frac_removed, 6),
                    "special": sp_stats,
                    "top_boosted": top_pos,
                    "top_suppressed": top_neg,
                }
            )

        # Aggregate unweighted sum of -w_dec columns
        agg = neg_w.sum(axis=1)
        agg_norm = float(np.linalg.norm(agg) + 1e-8)
        agg_l = e_eff @ agg
        agg_m, agg_s = float(agg_l.mean()), float(agg_l.std() + 1e-8)
        agg_order = np.argsort(agg_l)
        agg_sp = {}
        for sname, tid in special_ids.items():
            val = float(agg_l[tid])
            agg_sp[sname] = {
                "dot": round(val, 4),
                "z": round((val - agg_m) / agg_s, 2),
                "rank": int((agg_l > val).sum()) + 1,
                "cos": round(val / (agg_norm * float(e_norms[tid])), 4),
            }
        report["layers"][tag] = {
            "K": int(k_n),
            "agg_special": agg_sp,
            "agg_top10_boosted": [(int(i), tok.decode([int(i)]), round(float(agg_l[i]), 3)) for i in agg_order[-10:][::-1]],
            "agg_top10_suppressed": [(int(i), tok.decode([int(i)]), round(float(agg_l[i]), 3)) for i in agg_order[:10]],
            "features": feats_out,
        }

    print("DIAG_EOS_PROJ_BEGIN", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("DIAG_EOS_PROJ_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
