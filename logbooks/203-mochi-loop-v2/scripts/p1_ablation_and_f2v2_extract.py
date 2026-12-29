# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Combined 16x GB200 Megatron diagnostic & activation extractor for #203 Round-2:

Part A — Causal P=1 Collapse Ablation & Safe-Strong Head Sweep (12 configs):
  Hooks decoder.layers[L].self_attention.linear_proj input (exact equivalence to scaling o_proj
  columns [h*128:(h+1)*128]) across 12 head-edit configs (Arm 0, Arm D, Arm E, 6 leave-one-group-out
  ablations of Arm E, and 3 safe-strong candidates without global brake over-boost).
  Measures:
    - genomeqa_dna slice: P(x_{t+1} == x_t) self-repeat probability, top-1 self-repeat rate, KL vs Arm 0
    - loop_le2k & loop_gt2k slices: entropy delta dH, copy-token prob delta dP_copy, top-1 flip off copy
    - clean / benign ARC / Item 3 copy slices: KL vs Arm 0 & top-1 flip rate.

Part B — Expanded SFT2 Activation Extraction on loop-corpus/v1/ + Item 3 copy oracles:
  Streams unmodified Mochi SFT2 (step-404731) over:
    - sft2_unmodified_real.jsonl.gz (all ~326 unmodified SFT2 real loops, incl. 75 P>2048)
    - sft2_unmodified_benign.jsonl.gz (all ~55 ARC-calibrated benign repeats)
    - sft2_unmodified_clean_ctrl.jsonl.gz (all ~96 clean SFT2 controls)
    - 120 deterministic Item 3 legitimate-copy oracles (24 per family x 4 distance buckets)
    - 200 stratified auxiliary_real.jsonl.gz (replayed through SFT2 ONLY for onset training, tagged)
  Records post-layer residual activations at layers (34, 38, 42, 43, 44, 45) for F2 v2 hysteresis
  probe training (and shared with loop-sae for F1 v2).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import megatron.core.parallel_state as mpu
import numpy as np
import skyrl_train.models.grug_megatron_bridge  # noqa: F401
import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import tensor_parallel
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_collect_token_activations import _read_s3_bytes, _write_s3_bytes, load_mochi_megatron
from item3_copy_suite import build_suite

CORPUS_V1 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v1"
TARGET_LAYERS = (34, 38, 42, 43, 44, 45)
NUM_HEADS = 48
HEAD_DIM = 128

# Role IDs for F2 v2 probe training
# 0 = clean_sft2_ctrl, 1 = sft2_real_loop, 2 = benign_arc_repeat, 3 = item3_legit_copy, 4 = aux_real_loop_replay
ROLE_CLEAN = 0
ROLE_SFT2_LOOP = 1
ROLE_BENIGN_ARC = 2
ROLE_ITEM3_COPY = 3
ROLE_AUX_LOOP = 4

# Held-out validation families (unmodified SFT2 ONLY evaluated on val)
VAL_FAMILIES = frozenset({"gpqa-diamond", "ifbench", "pdbthink", "livecodebench", "imo-proofbench"})

# 12 causal head-edit configs for Part A
ABLATION_CONFIGS: dict[str, dict[int, dict[int, float]]] = {
    "arm0_baseline": {},
    "armD_ref": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5},
        35: {1: 2.0},
    },
    "armE_global_stack": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.25, 3: 2.0},
        39: {1: 0.5, 2: 0.5, 3: 0.5},
        35: {0: 2.5, 1: 3.0, 2: 0.25, 3: 0.35},
    },
    "D_plus_L35H00_2.5": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5},
        35: {0: 2.5, 1: 2.0},
    },
    "D_plus_L35H01_3.0": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5},
        35: {1: 3.0},
    },
    "D_plus_L43H03_2.0": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5, 3: 2.0},
        35: {1: 2.0},
    },
    "D_plus_L35H02_03_cut": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5},
        35: {1: 2.0, 2: 0.25, 3: 0.35},
    },
    "D_plus_L39_cut": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.5},
        39: {1: 0.5, 2: 0.5, 3: 0.5},
        35: {1: 2.0},
    },
    "D_plus_L43H00_0.25": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.25},
        35: {1: 2.0},
    },
    "D_L46_strong": {
        46: {0: 2.5, 1: 1.5, 2: 0.25, 3: 0.25},
        43: {0: 0.5},
        35: {1: 2.0},
    },
    "D_global_copier_cut_only": {
        46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
        43: {0: 0.25},
        39: {1: 0.5, 2: 0.5, 3: 0.5},
        35: {1: 2.0, 2: 0.25, 3: 0.35},
    },
    "D_L46_strong_plus_global_copier_cut": {
        46: {0: 2.5, 1: 1.5, 2: 0.25, 3: 0.25},
        43: {0: 0.25},
        39: {1: 0.5, 2: 0.5, 3: 0.5},
        35: {1: 2.0, 2: 0.25, 3: 0.35},
    },
}


def _load_jsonl_gz(uri: str) -> list[dict[str, Any]]:
    raw = gzip.decompress(_read_s3_bytes(uri)).decode("utf-8")
    return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]


def _clamp_window(start: int, end: int, lo: int, hi: int, max_len: int) -> np.ndarray:
    a = max(lo, min(start, hi - 1))
    b = max(a + 1, min(end, hi))
    if b - a > max_len:
        return np.unique(np.linspace(a, b - 1, num=max_len, dtype=np.int64))
    return np.arange(a, b, dtype=np.int64)


def _sample_positions(prompt_len: int, seq_len: int, onset_abs: int | None, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample token positions & window IDs (0=pre_far, 1=pre_256, 2=pre_128, 3=pre_64, 4=onset_1st, 5=in_loop, 6=uniform_bg)."""
    lo = min(prompt_len, max(0, seq_len - 2))
    hi = max(lo + 1, seq_len - 1)
    if onset_abs is None or onset_abs < lo or onset_abs >= hi:
        pos = _clamp_window(lo, hi, lo, hi, 220)
        return pos, np.full(len(pos), 6, dtype=np.int8)

    p = max(1, int(period))
    far_end = max(lo + 96, onset_abs - max(3 * p, 1024))
    far_start = max(lo, far_end - 96)
    w0 = _clamp_window(far_start, far_start + 96, lo, hi, 64)
    w1 = _clamp_window(onset_abs - 256, onset_abs - 128, lo, hi, 64)
    w2 = _clamp_window(onset_abs - 128, onset_abs - 64, lo, hi, 48)
    w3 = _clamp_window(onset_abs - 64, onset_abs, lo, hi, 64)
    w4 = _clamp_window(onset_abs, onset_abs + max(p, 96), lo, hi, 80)
    in_start = min(onset_abs + max(p, 128), max(onset_abs, hi - 128))
    w5 = _clamp_window(in_start, hi, lo, hi, 96)
    w6 = _clamp_window(lo, hi, lo, hi, 96)

    pos_to_wid: dict[int, int] = {}
    for wid, arr in ((6, w6), (0, w0), (1, w1), (2, w2), (3, w3), (4, w4), (5, w5)):
        for idx in arr.tolist():
            pos_to_wid[idx] = wid
    items = sorted(pos_to_wid.items())
    return (
        np.asarray([x for x, _ in items], dtype=np.int64),
        np.asarray([w for _, w in items], dtype=np.int8),
    )


class HeadScalerHooks:
    """Temporarily scales per-head inputs to self_attention.linear_proj across layers."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.scales: dict[int, torch.Tensor] = {}
        self.active = False
        self.device = device
        self._handles = []
        for L in (35, 39, 43, 46):
            layer = model.decoder.layers[L]
            self._handles.append(layer.self_attention.linear_proj.register_forward_pre_hook(self._make_hook(L)))

    def _make_hook(self, layer_idx: int):
        owner = self

        def pre_hook(_module, inputs):
            if not owner.active or layer_idx not in owner.scales:
                return inputs
            x = inputs[0]  # [S, B, 48*128]
            sc = owner.scales[layer_idx]  # [1, 1, 48, 1]
            s, b, d = x.shape
            x_scaled = (x.view(s, b, NUM_HEADS, HEAD_DIM) * sc.to(x.dtype)).reshape(s, b, d)
            return (x_scaled,) + inputs[1:]

        return pre_hook

    def set_config(self, cfg: dict[int, dict[int, float]]) -> None:
        self.scales.clear()
        if not cfg:
            self.active = False
            return
        for L, head_map in cfg.items():
            vec = torch.ones((1, 1, NUM_HEADS, 1), dtype=torch.float32, device=self.device)
            for h, s in head_map.items():
                vec[0, 0, int(h), 0] = float(s)
            self.scales[int(L)] = vec
        self.active = True

    def clear(self) -> None:
        self.scales.clear()
        self.active = False


class ResidualRecorder:
    def __init__(self, model: torch.nn.Module) -> None:
        self.active = False
        self.pos_t: torch.Tensor | None = None
        self.captured: dict[int, np.ndarray] = {}
        for L in TARGET_LAYERS:
            model.decoder.layers[L].register_forward_hook(self._make_hook(L))

    def _make_hook(self, layer_idx: int):
        rec = self

        def hook(_module, _inputs, outputs):
            if not rec.active or rec.pos_t is None:
                return
            hidden = outputs[0] if isinstance(outputs, tuple) else outputs
            sel = hidden[rec.pos_t, 0, :].to(torch.float16).cpu().numpy()
            rec.captured[layer_idx] = sel

        return hook


def _forward_logits(model: torch.nn.Module, tok_ids: list[int], device: torch.device) -> torch.Tensor:
    """Single forward pass returning logits [S, V] on device (float32 only where sliced)."""
    s = len(tok_ids)
    input_ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
    position_ids = torch.arange(s, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
    # Megatron GPTModel returns [B, S, V] (or [S, B, V] depending on layout)
    if out.shape[0] == 1 and out.shape[1] == s:
        return out[0]
    if out.shape[1] == 1 and out.shape[0] == s:
        return out[:, 0, :]
    raise RuntimeError(f"Unexpected logits shape {tuple(out.shape)} for seq_len={s}")


def _render_item3_oracle(it: dict[str, Any]) -> str:
    if it["family"] == "code_edits":
        lines = []
        for h in it["expected"]["handlers"]:
            lines.append(
                f"def {h['fn']}(x: int) -> int:\n    acc = x * {h['scale']}\n    acc = acc + {h['offset']}\n    return acc"
            )
        return "```python\n" + "\n\n".join(lines) + "\n```"
    if it["family"] == "tool_retries" and it["mode"] == "progress_req":
        return "```json\n" + json.dumps(
            {"tool": "abort_task", "args": {"error_code": it["expected"]["error_code"], "reason": "non-retryable"}}
        ) + "\n```"
    return "```json\n" + json.dumps(it["expected"]) + "\n```"


def _build_item3_traces(tok: Any, max_items: int = 120) -> list[dict[str, Any]]:
    """Build deterministic Item 3 legitimate-copy oracle traces using disjoint training seed=999
    (strictly disjoint from loop-regress's seed=20261229 evaluation suite!).
    """
    suite = build_suite(seed=999)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in suite:
        # Focus primarily on copy_req (legitimate verbatim copying) so F2 learns NOT to fire on copies
        if it.get("mode") == "copy_req":
            by_fam[it["family"]].append(it)
    per_fam = max(1, max_items // max(1, len(by_fam)))
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        for it in by_fam[fam][:per_fam]:
            prompt_str = it["prompt"]
            reply_str = _render_item3_oracle(it)
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": prompt_str}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(p_ids, dict) or hasattr(p_ids, "input_ids"):
                p_ids = list(p_ids["input_ids"])
            r_ids = tok.encode(reply_str, add_special_tokens=False)
            full = list(p_ids) + list(r_ids)
            if len(full) > 8192:
                full = full[:8192]
            if len(full) - len(p_ids) < 16:
                continue
            out.append(
                {
                    "record_id": f"item3_{it['id']}",
                    "family": f"copy_{fam}",
                    "role": ROLE_ITEM3_COPY,
                    "is_val": 1 if (hash(it["id"]) % 5 == 0) else 0,
                    "period": 0,
                    "prompt_len": len(p_ids),
                    "onset_abs": None,
                    "token_ids": full,
                }
            )
    return out


def _prepare_corpus_trace(rec: dict[str, Any], role: int, max_seq_len: int = 12288) -> dict[str, Any] | None:
    ids = rec.get("replay_token_ids") or []
    if len(ids) < 32:
        return None
    p_len = int(rec.get("replay_prompt_len") or 0)
    onset_off = rec.get("replay_onset_resp_offset")
    onset_abs = (p_len + int(onset_off)) if onset_off is not None else None
    period = int(rec.get("period_tok") or 0)

    # Trim long sequences while preserving [onset - 4096 .. onset + 2048] if onset exists
    if len(ids) > max_seq_len:
        if onset_abs is not None and onset_abs > max_seq_len - 1024:
            # Keep prompt prefix (up to 1024) + onset window, or slice tail containing onset
            start = max(0, min(onset_abs - (max_seq_len - 2048), len(ids) - max_seq_len))
            ids = ids[start : start + max_seq_len]
            p_len = max(0, p_len - start)
            onset_abs = onset_abs - start
        else:
            ids = ids[:max_seq_len]
            if onset_abs is not None and onset_abs >= len(ids) - 8:
                onset_abs = None

    if len(ids) - p_len < 16:
        return None
    fam = str(rec.get("family") or "unknown")
    is_val = 1 if (role != ROLE_AUX_LOOP and fam in VAL_FAMILIES) else 0
    return {
        "record_id": str(rec.get("record_id") or ""),
        "family": fam,
        "role": role,
        "is_val": is_val,
        "period": period,
        "period_bucket": str(rec.get("period_bucket") or ""),
        "prompt_len": p_len,
        "onset_abs": onset_abs,
        "token_ids": ids,
    }


def run_part_a_p1_ablation(
    model: torch.nn.Module,
    scaler: HeadScalerHooks,
    traces_by_slice: dict[str, list[dict[str, Any]]],
    device: torch.device,
    rank: int,
) -> dict[str, Any]:
    """Run all 12 head-edit configs over the 4 diagnostic slices and compare vs Arm 0."""
    t0 = time.monotonic()
    # Select fixed eval positions per trace (up to 128 response tokens per trace)
    eval_items: list[dict[str, Any]] = []
    for sname, tlist in traces_by_slice.items():
        for tr in tlist:
            ids = tr["token_ids"][:8192]
            s = len(ids)
            p_len = min(tr["prompt_len"], max(0, s - 32))
            onset = tr["onset_abs"]
            if sname in ("loop_le2k", "loop_gt2k") and onset is not None and onset < s - 16:
                pos = _clamp_window(onset, min(s - 1, onset + 512), p_len, s - 1, 96)
            else:
                pos = _clamp_window(p_len, s - 1, p_len, s - 1, 96)
            if len(pos) < 8:
                continue
            eval_items.append(
                {
                    "slice": sname,
                    "record_id": tr["record_id"],
                    "family": tr["family"],
                    "token_ids": ids,
                    "pos": pos,  # predict token at pos+1 from logits[pos]
                    "prev_tok": np.asarray([ids[i] for i in pos], dtype=np.int64),
                    "next_tok": np.asarray([ids[i + 1] for i in pos], dtype=np.int64),
                }
            )

    if rank == 0:
        print(f"[partA] Running 12 configs x {len(eval_items)} traces ({dict(Counter(x['slice'] for x in eval_items))})", flush=True)

    # Step 1: Arm 0 reference pass (cache log_probs at sampled positions on CPU fp32 for KL/top1)
    scaler.clear()
    base_cache: list[dict[str, Any]] = []
    for it in eval_items:
        logits = _forward_logits(model, it["token_ids"], device)
        pos_t = torch.as_tensor(it["pos"], dtype=torch.long, device=device)
        sel = logits[pos_t].float()  # [K, V]
        logp = F.log_softmax(sel, dim=-1)
        probs = logp.exp()
        ent = -(probs * logp).sum(dim=-1)  # [K]
        top1 = sel.argmax(dim=-1)
        prev_t = torch.as_tensor(it["prev_tok"], dtype=torch.long, device=device)
        next_t = torch.as_tensor(it["next_tok"], dtype=torch.long, device=device)
        p_self = probs.gather(1, prev_t[:, None]).squeeze(1)
        p_next = probs.gather(1, next_t[:, None]).squeeze(1)
        self_top1 = (top1 == prev_t).float()
        base_cache.append(
            {
                "logp": logp.cpu(),  # [K, V] fp32 (~60 MB total for 44 traces? Wait: 44*96*131072*4 = 2.2GB, keep top-k or bf16!)
                "ent": ent.cpu().numpy(),
                "top1": top1.cpu().numpy(),
                "p_self": p_self.cpu().numpy(),
                "p_next": p_next.cpu().numpy(),
                "self_top1": self_top1.cpu().numpy(),
            }
        )
        # Keep memory light by storing base probs in bf16 (~1.1GB)
        base_cache[-1]["logp"] = logp.to(torch.bfloat16).cpu()
        del logits, sel, logp, probs

    # Step 2: Evaluate all 12 configs
    results: dict[str, Any] = {}
    for cname, cfg in ABLATION_CONFIGS.items():
        tc = time.monotonic()
        scaler.set_config(cfg)
        by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for idx, it in enumerate(eval_items):
            bc = base_cache[idx]
            if cname == "arm0_baseline":
                dH = 0.0
                kl = 0.0
                flip = 0.0
                p_self = float(bc["p_self"].mean())
                self_top1 = float(bc["self_top1"].mean())
                dP_next = 0.0
                flip_off_next = 0.0
                ent_mean = float(bc["ent"].mean())
            else:
                logits = _forward_logits(model, it["token_ids"], device)
                pos_t = torch.as_tensor(it["pos"], dtype=torch.long, device=device)
                sel = logits[pos_t].float()
                logp = F.log_softmax(sel, dim=-1)
                probs = logp.exp()
                ent = -(probs * logp).sum(dim=-1)
                top1 = sel.argmax(dim=-1)
                prev_t = torch.as_tensor(it["prev_tok"], dtype=torch.long, device=device)
                next_t = torch.as_tensor(it["next_tok"], dtype=torch.long, device=device)
                p_self_t = probs.gather(1, prev_t[:, None]).squeeze(1)
                p_next_t = probs.gather(1, next_t[:, None]).squeeze(1)
                base_logp = bc["logp"].to(device=device, dtype=torch.float32)
                base_p = base_logp.exp()
                kl_t = (base_p * (base_logp - logp)).sum(dim=-1).clamp(min=0.0)

                base_top1 = torch.as_tensor(bc["top1"], dtype=torch.long, device=device)
                dH = float((ent.cpu().numpy() - bc["ent"]).mean())
                kl = float(kl_t.mean().item())
                flip = float((top1 != base_top1).float().mean().item())
                p_self = float(p_self_t.mean().item())
                self_top1 = float((top1 == prev_t).float().mean().item())
                dP_next = float((p_next_t.cpu().numpy() - bc["p_next"]).mean())
                flip_off_next = float(((base_top1 == next_t) & (top1 != next_t)).float().mean().item())
                ent_mean = float(ent.mean().item())
                del logits, sel, logp, probs, base_logp, base_p, kl_t

            st = by_slice[it["slice"]]
            st["kl"].append(kl)
            st["flip"].append(flip)
            st["dH"].append(dH)
            st["ent"].append(ent_mean)
            st["p_self"].append(p_self)
            st["self_top1"].append(self_top1)
            st["dP_next"].append(dP_next)
            st["flip_off_next"].append(flip_off_next)

        summary = {
            sn: {m: round(float(np.mean(vals)), 5) for m, vals in md.items()}
            for sn, md in sorted(by_slice.items())
        }
        results[cname] = summary
        if rank == 0:
            gd = summary.get("genomeqa_dna", {})
            l2 = summary.get("loop_le2k", {})
            lg = summary.get("loop_gt2k", {})
            cl = summary.get("clean_and_benign", {})
            print(
                f"[partA] {cname:36s} ({time.monotonic()-tc:4.1f}s) | "
                f"dna_pSelf={gd.get('p_self',0):.4f} top1Self={gd.get('self_top1',0):.4f} dnaKL={gd.get('kl',0):.4f} | "
                f"le2k_dH={l2.get('dH',0):+.4f} dP={l2.get('dP_next',0):+.4f} | "
                f"gt2k_dH={lg.get('dH',0):+.4f} dP={lg.get('dP_next',0):+.4f} | "
                f"cleanKL={cl.get('kl',0):.4f} flip={cl.get('flip',0):.4f}",
                flush=True,
            )

    scaler.clear()
    return {"elapsed_sec": round(time.monotonic() - t0, 1), "n_eval_items": len(eval_items), "configs": results}


def run_part_b_extract_f2v2(
    model: torch.nn.Module,
    recorder: ResidualRecorder,
    traces: list[dict[str, Any]],
    out_prefix: str,
    device: torch.device,
    rank: int,
) -> dict[str, Any]:
    """Extract post-layer residual activations for F2 v2 hysteresis probe training."""
    t0 = time.monotonic()
    layer_chunks: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
    meta_role: list[np.ndarray] = []
    meta_win: list[np.ndarray] = []
    meta_val: list[np.ndarray] = []
    meta_period: list[np.ndarray] = []
    meta_trace_idx: list[np.ndarray] = []
    trace_families: list[str] = []
    trace_roles: list[int] = []
    trace_ids: list[str] = []

    for idx, tr in enumerate(traces):
        ids = tr["token_ids"]
        pos, wids = _sample_positions(tr["prompt_len"], len(ids), tr["onset_abs"], tr["period"])
        if len(pos) == 0:
            continue
        recorder.captured = {}
        recorder.pos_t = torch.as_tensor(pos, dtype=torch.long, device=device)
        recorder.active = True
        _ = _forward_logits(model, ids, device)
        recorder.active = False

        if rank == 0:
            n_k = len(pos)
            for L in TARGET_LAYERS:
                layer_chunks[L].append(recorder.captured[L])
            meta_role.append(np.full(n_k, tr["role"], dtype=np.int8))
            meta_win.append(wids)
            meta_val.append(np.full(n_k, tr["is_val"], dtype=np.int8))
            meta_period.append(np.full(n_k, min(tr["period"], 1_000_000), dtype=np.int32))
            meta_trace_idx.append(np.full(n_k, len(trace_ids), dtype=np.int32))
            trace_families.append(tr["family"])
            trace_roles.append(int(tr["role"]))
            trace_ids.append(tr["record_id"])
            if (idx + 1) % 50 == 0 or (idx + 1) == len(traces):
                tot_tok = sum(len(x) for x in meta_role)
                print(f"[partB] {idx+1}/{len(traces)} traces -> {tot_tok:,} tokens ({time.monotonic()-t0:.1f}s)", flush=True)

    summary: dict[str, Any] = {}
    if rank == 0:
        out_pfx = out_prefix.rstrip("/")
        meta_buf = Path("/tmp/f2v2_token_meta.npz")
        np.savez(
            meta_buf,
            role_id=np.concatenate(meta_role),
            window_id=np.concatenate(meta_win),
            is_val=np.concatenate(meta_val),
            period=np.concatenate(meta_period),
            trace_idx=np.concatenate(meta_trace_idx),
            trace_families=np.asarray(trace_families),
            trace_roles=np.asarray(trace_roles, dtype=np.int8),
            trace_ids=np.asarray(trace_ids),
        )
        _write_s3_bytes(f"{out_pfx}/token_meta.npz", meta_buf.read_bytes())
        for L in TARGET_LAYERS:
            mat = np.concatenate(layer_chunks[L], axis=0)  # [N, 6144] fp16
            lp = Path(f"/tmp/f2v2_L{L:02d}.npy")
            np.save(lp, mat)
            _write_s3_bytes(f"{out_pfx}/L{L:02d}.npy", lp.read_bytes())
            lp.unlink(missing_ok=True)
            del mat
        n_tok = int(sum(len(x) for x in meta_role))
        role_counts = Counter(int(x) for x in np.concatenate(meta_role))
        summary = {
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "n_traces": len(trace_ids),
            "n_tokens": n_tok,
            "layers": list(TARGET_LAYERS),
            "token_role_counts": {str(k): int(v) for k, v in sorted(role_counts.items())},
            "out_prefix": out_pfx,
        }
        _write_s3_bytes(f"{out_pfx}/manifest.json", json.dumps(summary, indent=2).encode("utf-8"))
        print(f"[partB] Saved {n_tok:,} tokens x {len(TARGET_LAYERS)} layers to {out_pfx}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--corpus-v1-prefix", default=CORPUS_V1)
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=world_size,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)

    if rank == 0:
        print(f"[p1_f2v2] Loading Mochi SFT2 on world_size={world_size} (EP={world_size})...", flush=True)
    model = load_mochi_megatron(args.model_source_uri, Path(args.local_metadata_dir), device)
    model.eval()

    # Load tokenizer + build trace panels deterministically on all ranks so forward passes stay in lockstep
    tok = AutoTokenizer.from_pretrained(args.local_metadata_dir, trust_remote_code=True)
    cpfx = args.corpus_v1_prefix.rstrip("/")

    sft2_real_raw = _load_jsonl_gz(f"{cpfx}/sft2_unmodified_real.jsonl.gz")
    sft2_benign_raw = _load_jsonl_gz(f"{cpfx}/sft2_unmodified_benign.jsonl.gz")
    sft2_clean_raw = _load_jsonl_gz(f"{cpfx}/sft2_unmodified_clean_ctrl.jsonl.gz")
    aux_real_raw = _load_jsonl_gz(f"{cpfx}/auxiliary_real.jsonl.gz")

    sft2_real = [t for r in sft2_real_raw if (t := _prepare_corpus_trace(r, ROLE_SFT2_LOOP)) is not None]
    sft2_benign = [t for r in sft2_benign_raw if (t := _prepare_corpus_trace(r, ROLE_BENIGN_ARC)) is not None]
    sft2_clean = [t for r in sft2_clean_raw if (t := _prepare_corpus_trace(r, ROLE_CLEAN)) is not None]
    item3_traces = _build_item3_traces(tok, max_items=120)

    # Sample 200 diverse auxiliary RL loops (prioritizing P>2048 and 65_2048) for SFT2 text-replay
    rng = random.Random(20261229)
    aux_cand = [t for r in aux_real_raw if (t := _prepare_corpus_trace(r, ROLE_AUX_LOOP)) is not None]
    aux_gt2k = [t for t in aux_cand if t["period"] > 2048]
    aux_mid = [t for t in aux_cand if 64 < t["period"] <= 2048]
    aux_short = [t for t in aux_cand if t["period"] <= 64]
    rng.shuffle(aux_gt2k)
    rng.shuffle(aux_mid)
    rng.shuffle(aux_short)
    aux_sample = aux_gt2k[:80] + aux_mid[:90] + aux_short[:30]

    # Build Part A diagnostic slices (46 traces total)
    dna_traces = [t for t in sft2_clean if "genomeqa" in t["family"]][:5] + [t for t in sft2_real if "genomeqa" in t["family"]][:5]
    le2k_traces = [t for t in sft2_real if 64 < t["period"] <= 2048 and t["onset_abs"] is not None][:12]
    gt2k_traces = [t for t in sft2_real if t["period"] > 2048 and t["onset_abs"] is not None][:12]
    clean_benign_traces = sft2_clean[:6] + sft2_benign[:6] + item3_traces[:6]

    scaler = HeadScalerHooks(model, device)
    part_a = run_part_a_p1_ablation(
        model,
        scaler,
        {
            "genomeqa_dna": dna_traces,
            "loop_le2k": le2k_traces,
            "loop_gt2k": gt2k_traces,
            "clean_and_benign": clean_benign_traces,
        },
        device,
        rank,
    )

    if rank == 0:
        out_pfx = args.out_prefix.rstrip("/")
        _write_s3_bytes(f"{out_pfx}/partA_p1_ablation.json", json.dumps(part_a, indent=2).encode("utf-8"))
        print("PART_A_P1_ABLATION_BEGIN", flush=True)
        print(json.dumps(part_a, indent=2), flush=True)
        print("PART_A_P1_ABLATION_END", flush=True)

    # Part B: Extract expanded SFT2 activations for F2 v2 hysteresis probes
    all_part_b = sft2_real + sft2_benign + sft2_clean + item3_traces + aux_sample
    recorder = ResidualRecorder(model)
    part_b = run_part_b_extract_f2v2(
        model,
        recorder,
        all_part_b,
        f"{args.out_prefix.rstrip('/')}/f2_v2_activations",
        device,
        rank,
    )

    if rank == 0:
        print("PART_B_F2V2_EXTRACT_BEGIN", flush=True)
        print(json.dumps(part_b, indent=2), flush=True)
        print("PART_B_F2V2_EXTRACT_END", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
