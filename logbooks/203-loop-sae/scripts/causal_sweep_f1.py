# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fast 16x GB200 teacher-forced causal KL & loop-breaking sweep for Arm F1 hooks vs Arm D.

Evaluates multiple candidate F1 hook .npz files (plus Arm D static head scaling reference!)
on a compact held-out val panel (real medium loops, real P>2048 loops, clean Arm 0 responses,
and benign ARC grids / legitimate-copy traces).

For every variant, measures exact causal next-token effects:
  - clean_ctrl: KL(p_base || p_hook), top-1 flip rate, max KL
  - legit_copy: KL(p_base || p_hook), top-1 flip rate
  - loop_onset & in_loop (split by P<=2048 and P>2048):
      * delta_logp_copy (reduction in log-prob of the verbatim repeated next token)
      * delta_p_copy (reduction in prob of the copied next token)
      * delta_entropy (boost in next-token Shannon entropy vs SFT2 baseline)
      * top1_away_from_copy_rate (fraction of in-loop tokens where top-1 flips off the copied token)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import megatron.core.parallel_state as mpu
import numpy as np
import skyrl_train.models.grug_megatron_bridge  # noqa: F401
import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import tensor_parallel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from f1_collect_token_activations import _clamp_window, _read_s3_bytes, _write_s3_bytes, load_mochi_megatron

# Exact Arm D 6-head static scales (from #198 / edit_armD_ref.json)
ARMD_HEAD_SCALES: dict[int, dict[int, float]] = {
    46: {0: 2.0, 1: 1.5, 2: 0.5, 3: 0.5},
    43: {0: 0.5},
    35: {1: 2.0},
}


class HookController:
    """Switchable Megatron forward hooks for F1 SAE clamping, F2 probe gating, and static head scaling."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.mode: str = "none"  # "none" | "f1" | "armD"
        self.f1_cfg: dict[int, dict[str, Any]] = {}
        self.f1_attn_cfg: dict[int, dict[str, Any]] = {}
        self.f1_kvg0_cfg: dict[int, dict[str, Any]] = {}
        self.f2_cfg: dict[int, dict[str, Any]] = {}
        self.static_cfg: dict[int, torch.Tensor] = {}
        self.latch_cfg: dict[str, Any] | None = None
        self._latched_gp: torch.Tensor | None = None
        self._last_layer_in: dict[int, torch.Tensor] = {}
        self.clamp_mode: str = "hard"
        self.armd_scales: dict[int, torch.Tensor] = {}

        layers = model.decoder.layers
        n_heads = int(getattr(layers[46].self_attention.config, "num_attention_heads", 48))
        for L, hmap in ARMD_HEAD_SCALES.items():
            vec = torch.ones((1, 1, n_heads, 1), dtype=torch.float32, device=device)
            for h_idx, sc in hmap.items():
                vec[0, 0, h_idx, 0] = sc
            self.armd_scales[L] = vec

        # Register hooks on layers 34..46 for static head scaling, F2 probe gating, and F1 SAE clamping (resid + attn + kvg0)
        for L in range(34, 47):
            self._reg_layer_pre_hook(L, layers[L])
            self._reg_attn_pre_hook(L, layers[L], n_heads)
            self._reg_attn_post_hook(L, layers[L])
            self._reg_f1_hook(L, layers[L])

    def _apply_sae(self, x_t: torch.Tensor, cfg: dict[str, Any], gate_x: torch.Tensor | None = None) -> torch.Tensor:
        x_f = x_t.float()
        if cfg.get("unit_rms", False):
            rms = (x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
            x_in = x_f / rms
        else:
            rms = None
            x_in = x_f
        z_pre = F.linear(x_in - cfg["b_dec"], cfg["w_enc"], cfg["b_enc"])
        if self.clamp_mode == "excess":
            z = F.relu(z_pre - cfg["thresh"])
        else:
            z = torch.where(z_pre > cfg["thresh"], z_pre, torch.zeros_like(z_pre))
        if cfg.get("use_latched_gate", False) and self._latched_gp is not None:
            z = z * self._latched_gp
        elif "gate_w" in cfg:
            gx = gate_x if gate_x is not None else x_f
            gp = torch.sigmoid(F.linear(gx.float(), cfg["gate_w"], cfg["gate_b"]) * cfg["gate_sharp"])
            z = z * gp
        delta = F.linear(z * cfg["alpha"], cfg["w_dec"])
        if rms is not None:
            delta = delta * rms
        norm_cap = float(cfg.get("norm_cap", 0.0))
        if norm_cap > 0.0:
            ok = x_f.norm(dim=-1, keepdim=True) <= norm_cap
            delta = torch.where(ok, delta, torch.zeros_like(delta))
        return x_t - delta.to(x_t.dtype)

    def _reg_layer_pre_hook(self, layer_idx: int, layer: torch.nn.Module) -> None:
        ctrl = self

        def pre_hook(_module, args, kwargs):
            if ctrl.mode != "f1":
                return None
            is_latch_in = (
                ctrl.latch_cfg is not None
                and ctrl.latch_cfg["layer"] == layer_idx
                and ctrl.latch_cfg["on_input"]
            )
            need = (
                is_latch_in
                or (layer_idx in ctrl.f2_cfg)
                or ((layer_idx in ctrl.f1_cfg) and bool(ctrl.f1_cfg[layer_idx].get("gate_on_input", False)))
                or ((layer_idx in ctrl.f1_attn_cfg) and ("gate_w" in ctrl.f1_attn_cfg[layer_idx]))
                or ((layer_idx in ctrl.f1_kvg0_cfg) and ("gate_w" in ctrl.f1_kvg0_cfg[layer_idx]))
            )
            if not need:
                return None
            h = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if h is not None:
                if is_latch_in:
                    lc = ctrl.latch_cfg
                    assert lc is not None
                    ctrl._latched_gp = torch.sigmoid(F.linear(h.float(), lc["w"], lc["b"]) * lc["sharp"])
                ctrl._last_layer_in[layer_idx] = h
            return None

        layer.register_forward_pre_hook(pre_hook, with_kwargs=True)

    def _reg_attn_pre_hook(self, layer_idx: int, layer: torch.nn.Module, n_heads: int) -> None:
        ctrl = self

        def pre_hook(_module, inputs):
            if ctrl.mode == "armD":
                if layer_idx not in ctrl.armd_scales:
                    return inputs
                x = inputs[0]
                s_len, b_sz, hdim = x.shape
                dh = hdim // n_heads
                sc = ctrl.armd_scales[layer_idx].to(x.dtype)
                return ((x.view(s_len, b_sz, n_heads, dh) * sc).reshape(s_len, b_sz, hdim), *inputs[1:])

            if ctrl.mode != "f1":
                return inputs
            has_st = layer_idx in ctrl.static_cfg
            has_f2 = layer_idx in ctrl.f2_cfg
            has_kv = layer_idx in ctrl.f1_kvg0_cfg
            if not has_st and not has_f2 and not has_kv:
                return inputs

            x = inputs[0]  # [S, B, H * Dh]
            if has_st or has_f2:
                s_len, b_sz, hdim = x.shape
                dh = hdim // n_heads
                eff_scale: torch.Tensor = ctrl.static_cfg[layer_idx] if has_st else torch.ones(
                    (1, 1, n_heads, 1), dtype=torch.float32, device=x.device
                )
                if has_f2:
                    f2 = ctrl.f2_cfg[layer_idx]
                    h_in = ctrl._last_layer_in[layer_idx]
                    logit = F.linear(h_in.float(), f2["w"], f2["b"])  # [S, B, 1]
                    gp = torch.sigmoid(logit * f2["sharp"]).unsqueeze(-1)  # [S, B, 1, 1]
                    eff_scale = eff_scale + gp * f2["delta"]  # [S, B, H, 1]
                x = (x.view(s_len, b_sz, n_heads, dh) * eff_scale.to(x.dtype)).reshape(s_len, b_sz, hdim)
            if has_kv:
                kv_cfg = ctrl.f1_kvg0_cfg[layer_idx]
                kv_dim = kv_cfg["b_dec"].shape[0]
                gx = ctrl._last_layer_in.get(layer_idx) if "gate_w" in kv_cfg else None
                kv_new = ctrl._apply_sae(x[..., :kv_dim], kv_cfg, gate_x=gx)
                x = torch.cat([kv_new, x[..., kv_dim:]], dim=-1)
            return (x, *inputs[1:])

        layer.self_attention.linear_proj.register_forward_pre_hook(pre_hook)

    def _reg_attn_post_hook(self, layer_idx: int, layer: torch.nn.Module) -> None:
        ctrl = self

        def post_hook(_module, _inputs, outputs):
            if ctrl.mode != "f1" or layer_idx not in ctrl.f1_attn_cfg:
                return outputs
            cfg = ctrl.f1_attn_cfg[layer_idx]
            is_tup = isinstance(outputs, tuple)
            y = outputs[0] if is_tup else outputs
            gx = ctrl._last_layer_in.get(layer_idx) if "gate_w" in cfg else None
            y_new = ctrl._apply_sae(y, cfg, gate_x=gx)
            return (y_new, *outputs[1:]) if is_tup else y_new

        layer.self_attention.linear_proj.register_forward_hook(post_hook)

    def _reg_f1_hook(self, layer_idx: int, layer: torch.nn.Module) -> None:
        ctrl = self

        def hook(_module, _inputs, outputs):
            if ctrl.mode != "f1":
                return outputs
            is_tup = isinstance(outputs, tuple)
            hidden = outputs[0] if is_tup else outputs  # [S, B, D]
            if ctrl.latch_cfg is not None and ctrl.latch_cfg["layer"] == layer_idx and (not ctrl.latch_cfg["on_input"]):
                lc = ctrl.latch_cfg
                ctrl._latched_gp = torch.sigmoid(F.linear(hidden.float(), lc["w"], lc["b"]) * lc["sharp"])
            if layer_idx not in ctrl.f1_cfg:
                ctrl._last_layer_in.pop(layer_idx, None)
                return outputs
            cfg = ctrl.f1_cfg[layer_idx]
            gx = ctrl._last_layer_in.get(layer_idx) if cfg.get("gate_on_input", False) else None
            new_h = ctrl._apply_sae(hidden, cfg, gate_x=gx)
            ctrl._last_layer_in.pop(layer_idx, None)
            return (new_h, *outputs[1:]) if is_tup else new_h

        layer.register_forward_hook(hook)

    def set_none(self) -> None:
        self.mode = "none"
        self.f1_cfg = {}
        self.f1_attn_cfg = {}
        self.f1_kvg0_cfg = {}
        self.f2_cfg = {}
        self.static_cfg = {}
        self.latch_cfg = None
        self._latched_gp = None
        self._last_layer_in.clear()

    def set_armd(self) -> None:
        self.mode = "armD"
        self.f1_cfg = {}
        self.f1_attn_cfg = {}
        self.f1_kvg0_cfg = {}
        self.f2_cfg = {}
        self.static_cfg = {}
        self.latch_cfg = None
        self._latched_gp = None
        self._last_layer_in.clear()

    def load_f1_npz(self, npz_path: Path, alpha_mult: float = 1.0, clamp_mode_override: str | None = None) -> None:
        self.f1_cfg = {}
        self.f1_attn_cfg = {}
        self.f1_kvg0_cfg = {}
        self.f2_cfg = {}
        self.static_cfg = {}
        self.latch_cfg = None
        self._latched_gp = None
        self._last_layer_in.clear()
        with np.load(npz_path, allow_pickle=False) as d:
            spec = json.loads(str(d["spec_json"].item()))
            self.clamp_mode = clamp_mode_override or str(spec.get("f1_clamp_mode", "hard"))
            if spec.get("f1_latch_layer") is not None:
                self.latch_cfg = {
                    "layer": int(spec["f1_latch_layer"]),
                    "on_input": bool(spec.get("f1_latch_on_input", True)),
                    "w": torch.as_tensor(d["f1_latch_w"], dtype=torch.float32, device=self.device),
                    "b": torch.as_tensor(d["f1_latch_b"], dtype=torch.float32, device=self.device),
                    "sharp": torch.as_tensor(d["f1_latch_sharpness"], dtype=torch.float32, device=self.device),
                }
            for L in spec.get("static_layers", []):
                L = int(L)
                sc = torch.as_tensor(d[f"static_L{L}_scale"], dtype=torch.float32, device=self.device)
                self.static_cfg[L] = sc.view(1, 1, -1, 1)
            for L in spec.get("f2_layers", []):
                L = int(L)
                pfx = f"f2_L{L}_"
                self.f2_cfg[L] = {
                    "w": torch.as_tensor(d[pfx + "w"], dtype=torch.float32, device=self.device),
                    "b": torch.as_tensor(d[pfx + "b"], dtype=torch.float32, device=self.device),
                    "sharp": torch.as_tensor(d[pfx + "sharpness"], dtype=torch.float32, device=self.device),
                    "delta": torch.as_tensor(d[pfx + "delta_scale"], dtype=torch.float32, device=self.device).view(1, 1, -1, 1),
                }

            def _load_sae_dict(tag: str, L: int) -> dict[str, Any]:
                pfx = f"{tag}_L{L}_"
                cfg: dict[str, Any] = {
                    "w_enc": torch.as_tensor(d[pfx + "w_enc"], dtype=torch.float32, device=self.device),
                    "b_enc": torch.as_tensor(d[pfx + "b_enc"], dtype=torch.float32, device=self.device),
                    "w_dec": torch.as_tensor(d[pfx + "w_dec"], dtype=torch.float32, device=self.device),
                    "b_dec": torch.as_tensor(d[pfx + "b_dec"], dtype=torch.float32, device=self.device),
                    "thresh": torch.as_tensor(d[pfx + "thresh"], dtype=torch.float32, device=self.device),
                    "alpha": torch.as_tensor(d[pfx + "alpha"] * alpha_mult, dtype=torch.float32, device=self.device),
                    "unit_rms": bool(int(d[pfx + "unit_rms"].item())) if (pfx + "unit_rms") in d else False,
                    "norm_cap": float(d[pfx + "norm_cap"].item()) if (pfx + "norm_cap") in d else 0.0,
                    "use_latched_gate": bool(int(d[pfx + "use_latched_gate"].item())) if (pfx + "use_latched_gate") in d else False,
                }
                if (pfx + "gate_w") in d:
                    cfg["gate_w"] = torch.as_tensor(d[pfx + "gate_w"], dtype=torch.float32, device=self.device)
                    cfg["gate_b"] = torch.as_tensor(d[pfx + "gate_b"], dtype=torch.float32, device=self.device)
                    cfg["gate_sharp"] = torch.as_tensor(d[pfx + "gate_sharpness"], dtype=torch.float32, device=self.device)
                    cfg["gate_on_input"] = (
                        bool(int(d[pfx + "gate_on_input"].item())) if (pfx + "gate_on_input") in d else False
                    )
                return cfg

            for L in spec.get("f1_layers", []):
                self.f1_cfg[int(L)] = _load_sae_dict("f1", int(L))
            for L in spec.get("f1_attn_layers", []):
                self.f1_attn_cfg[int(L)] = _load_sae_dict("f1_attn", int(L))
            for L in spec.get("f1_kvg0_layers", []):
                self.f1_kvg0_cfg[int(L)] = _load_sae_dict("f1_kvg0", int(L))
        self.mode = "f1"


def _sample_eval_positions(rec: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Return (positions [K] predicting token pos+1, bucket_labels [K])."""
    prompt_len = int(rec["prompt_len"])
    eval_len = int(rec["eval_len"])
    onset = int(rec["onset_abs"])
    period = max(1, int(rec["period"]))
    role = str(rec["role"])

    lo = min(prompt_len, max(0, eval_len - 3))
    hi = max(lo + 1, eval_len - 2)  # need pos + 1 < eval_len

    if role == "non_loop_control":
        pos = _clamp_window(lo, hi, lo, hi, 192)
        return pos, ["clean_ctrl"] * len(pos)
    if role == "legitimate_copy":
        pos = _clamp_window(lo, hi, lo, hi, 192)
        return pos, ["legit_copy"] * len(pos)

    # strict_loop: split by medium (<=2048) vs long (>2048)
    ptag = "gt2k" if period > 2048 else "le2k"
    w_pre = _clamp_window(onset - 64, onset, lo, hi, 48)
    w_on = _clamp_window(onset, onset + max(period, 96), lo, hi, 64)
    in_start = min(onset + max(period, 128), max(onset, hi - 96))
    w_in = _clamp_window(in_start, hi, lo, hi, 96)

    pos_map: dict[int, str] = {}
    for arr, lbl in ((w_pre, f"pre64_{ptag}"), (w_on, f"onset_{ptag}"), (w_in, f"inloop_{ptag}")):
        for p in arr.tolist():
            pos_map[p] = lbl
    items = sorted(pos_map.items())
    return np.asarray([p for p, _ in items], dtype=np.int64), [lbl for _, lbl in items]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-s3", required=True)
    parser.add_argument("--variants-json", required=True, help="JSON list of {name, type, hook_s3?, alpha_mult?, clamp_mode?}")
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-s3", required=True)
    parser.add_argument("--max-per-group", type=int, default=16)
    parser.add_argument("--pad-multiple", type=int, default=64)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)

    t0 = time.monotonic()
    variants = json.loads(args.variants_json) if args.variants_json.strip().startswith("[") else json.loads(Path(args.variants_json).read_text())

    # Stage hook npz files locally on every rank
    hook_dir = Path(f"/tmp/causal_hooks_r{rank}")
    hook_dir.mkdir(parents=True, exist_ok=True)
    staged_hooks: dict[str, Path] = {}
    for v in variants:
        if v.get("hook_s3") and v["hook_s3"] not in staged_hooks:
            lp = hook_dir / f"h_{len(staged_hooks)}.npz"
            lp.write_bytes(_read_s3_bytes(v["hook_s3"]))
            staged_hooks[v["hook_s3"]] = lp

    # Load compact HELD-OUT VAL subset from panel
    raw_gz = _read_s3_bytes(args.panel_s3)
    all_recs = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").splitlines() if line.strip()]
    val_recs = [r for r in all_recs if r.get("split") == "val"]
    by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_recs:
        if r["role"] == "strict_loop":
            g = "loop_gt2k" if int(r.get("period", 0)) > 2048 else "loop_le2k"
        elif r["role"] == "non_loop_control":
            g = "clean_ctrl"
        elif r["role"] == "legitimate_copy":
            g = "legit_copy"
        else:
            continue
        by_g[g].append(r)

    traces: list[dict[str, Any]] = []
    for g in ("loop_le2k", "loop_gt2k", "clean_ctrl", "legit_copy"):
        lst = sorted(by_g[g], key=lambda x: int(x["eval_len"]))
        traces.extend(lst[: args.max_per_group])
    traces.sort(key=lambda r: (int(r["eval_len"]), int(r.get("trace_idx", 0))))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)

    if rank == 0:
        print(f"[causal_sweep] n_traces={n_real} batches={n_batches} n_variants={len(variants)}", flush=True)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    ctrl = HookController(model, device)
    dist.barrier()

    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    # Accumulators: variant -> bucket -> sum of metrics + count
    acc: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]

        batch_recs = traces[b * world_size : min(n_real, (b + 1) * world_size)]
        raw_max_len = max(int(r["eval_len"]) for r in batch_recs)
        padded_len = int(math.ceil(raw_max_len / args.pad_multiple) * args.pad_multiple)

        toks = list(rec["eval_token_ids"])
        if len(toks) < padded_len:
            toks = toks + [pad_id] * (padded_len - len(toks))
        input_ids = torch.tensor([toks], dtype=torch.long, device=device)
        position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)

        if not is_dummy:
            pos_arr, b_labels = _sample_eval_positions(rec)
            pos_t = torch.as_tensor(pos_arr, dtype=torch.long, device=device)
            next_toks = torch.as_tensor([toks[p + 1] for p in pos_arr.tolist()], dtype=torch.long, device=device)
        else:
            pos_t = None
            b_labels = []
            next_toks = None

        # 1. Baseline pass (unmodified Mochi SFT2)
        ctrl.set_none()
        with torch.no_grad():
            logits_base = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            if not is_dummy and pos_t is not None and next_toks is not None:
                lb = logits_base[0].index_select(0, pos_t).float()  # [K, V]
                logp_b = F.log_softmax(lb, dim=-1)
                p_b = logp_b.exp()
                H_b = -(p_b * logp_b).sum(dim=-1)  # [K]
                top1_b = lb.argmax(dim=-1)  # [K]
                tgt_logp_b = logp_b.gather(-1, next_toks.unsqueeze(-1)).squeeze(-1)
                tgt_p_b = tgt_logp_b.exp()
                end_think_b = logp_b[:, 128003]
                eot_b = logp_b[:, 128009]
                eos_b = logp_b[:, 128001]
                ans_b = logp_b[:, 22559]
                del lb
            del logits_base
        dist.barrier()

        # 2. Sweep all intervention variants on this batch
        for v in variants:
            vname = v["name"]
            if v["type"] == "armD":
                ctrl.set_armd()
            elif v["type"] == "f1":
                ctrl.load_f1_npz(
                    staged_hooks[v["hook_s3"]],
                    alpha_mult=float(v.get("alpha_mult", 1.0)),
                    clamp_mode_override=v.get("clamp_mode"),
                )
            else:
                raise ValueError(f"Unknown variant type {v['type']!r}")

            with torch.no_grad():
                logits_v = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
                if not is_dummy and pos_t is not None and next_toks is not None:
                    lv = logits_v[0].index_select(0, pos_t).float()
                    logp_v = F.log_softmax(lv, dim=-1)
                    p_v = logp_v.exp()
                    H_v = -(p_v * logp_v).sum(dim=-1)
                    top1_v = lv.argmax(dim=-1)
                    tgt_logp_v = logp_v.gather(-1, next_toks.unsqueeze(-1)).squeeze(-1)
                    tgt_p_v = tgt_logp_v.exp()

                    kl = (p_b * (logp_b - logp_v)).sum(dim=-1).clamp_min(0.0)
                    flip = (top1_v != top1_b).float()
                    away_copy = (top1_v != next_toks).float()
                    base_was_copy = (top1_b == next_toks).float()
                    d_logp = tgt_logp_v - tgt_logp_b
                    d_p = tgt_p_v - tgt_p_b
                    d_H = H_v - H_b
                    d_end_think = logp_v[:, 128003] - end_think_b
                    d_eot = logp_v[:, 128009] - eot_b
                    d_eos = logp_v[:, 128001] - eos_b
                    d_ans = logp_v[:, 22559] - ans_b
                    eos_top1 = ((top1_v == 128009) | (top1_v == 128001)).float()
                    p_eot_v = logp_v[:, 128009].exp()

                    # Move small [K] vectors to CPU and accumulate by bucket
                    arrs = {
                        "kl": kl.cpu().numpy(),
                        "flip": flip.cpu().numpy(),
                        "away_copy": away_copy.cpu().numpy(),
                        "base_was_copy": base_was_copy.cpu().numpy(),
                        "d_logp": d_logp.cpu().numpy(),
                        "d_p": d_p.cpu().numpy(),
                        "H_b": H_b.cpu().numpy(),
                        "H_v": H_v.cpu().numpy(),
                        "d_H": d_H.cpu().numpy(),
                        "d_end_think": d_end_think.cpu().numpy(),
                        "d_eot": d_eot.cpu().numpy(),
                        "d_eos": d_eos.cpu().numpy(),
                        "d_ans": d_ans.cpu().numpy(),
                        "eos_top1": eos_top1.cpu().numpy(),
                        "p_eot_v": p_eot_v.cpu().numpy(),
                    }
                    for i_p, bl in enumerate(b_labels):
                        d_b = acc[vname][bl]
                        d_b["n"] += 1.0
                        for mk, mv in arrs.items():
                            d_b[mk] += float(mv[i_p])
                    del lv, logp_v, p_v
                del logits_v
            dist.barrier()

        if not is_dummy:
            del logp_b, p_b, H_b, top1_b, tgt_logp_b, tgt_p_b, end_think_b, eot_b, eos_b, ans_b
        if rank == 0:
            print(f"[causal_sweep] batch {b + 1}/{n_batches} done (padded={padded_len}, {time.monotonic() - t0:.1f}s)", flush=True)

    # Gather all rank accumulators to rank 0
    gathered = [None for _ in range(world_size)]
    plain_acc = {vn: {bk: dict(mv) for bk, mv in bmap.items()} for vn, bmap in acc.items()}
    dist.all_gather_object(gathered, plain_acc)

    if rank == 0:
        merged: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        for g_obj in gathered:
            if not g_obj:
                continue
            for vn, bmap in g_obj.items():
                for bk, mv in bmap.items():
                    for mk, val in mv.items():
                        merged[vn][bk][mk] += float(val)

        summary_variants: dict[str, Any] = {}
        for vn, bmap in merged.items():
            summary_variants[vn] = {}
            for bk, mv in sorted(bmap.items()):
                n = max(1.0, mv["n"])
                summary_variants[vn][bk] = {
                    "n": int(mv["n"]),
                    "kl_mean": round(mv["kl"] / n, 5),
                    "flip_rate": round(mv["flip"] / n, 4),
                    "base_top1_is_copy": round(mv["base_was_copy"] / n, 4),
                    "top1_away_from_copy": round(mv["away_copy"] / n, 4),
                    "delta_logp_copy": round(mv["d_logp"] / n, 4),
                    "delta_p_copy": round(mv["d_p"] / n, 4),
                    "H_base": round(mv["H_b"] / n, 4),
                    "H_hook": round(mv["H_v"] / n, 4),
                    "delta_H": round(mv["d_H"] / n, 4),
                    "delta_logp_end_think": round(mv["d_end_think"] / n, 4),
                    "delta_logp_eot": round(mv["d_eot"] / n, 4),
                    "delta_logp_eos": round(mv["d_eos"] / n, 4),
                    "delta_logp_answer": round(mv["d_ans"] / n, 4),
                    "eos_top1_rate": round(mv["eos_top1"] / n, 5),
                    "p_eot_mean": round(mv["p_eot_v"] / n, 5),
                }

        report = {
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "n_traces": n_real,
            "variants": summary_variants,
        }
        payload = json.dumps(report, indent=2)
        _write_s3_bytes(args.out_s3, payload.encode("utf-8"))
        print("LOOPSAE_CAUSAL_SWEEP_BEGIN")
        print(payload)
        print("LOOPSAE_CAUSAL_SWEEP_END")

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
