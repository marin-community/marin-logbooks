# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""16-way EP=16 parallel Megatron diagnostic & activation extractor for #203 Round-2:

Part A — Causal P=1 Collapse Ablation & Safe-Strong Head Sweep (12 configs, ~45s):
  Hooks decoder.layers[L].self_attention.linear_proj input across 12 head-edit configs
  (Arm 0, Arm D, Arm E, 6 leave-one-group-out ablations of Arm E, and 3 safe-strong candidates).
  Evaluates 48 pure unmodified SFT2 traces (16-way parallel across 16 GPUs = 3 batches/config!)
  covering genomeqa_dna, loop_le2k, loop_gt2k, and clean/benign/Item3-copy slices.

Part B — Expanded Pure Unmodified SFT2 Activation Extraction on loop-corpus/v2/ + Item 3 (~90s):
  Streams unmodified Mochi SFT2 (step-404731) 16-way parallel over ~1,160 pure SFT2 traces:
    - 480 stratified unmodified SFT2 real loops across all 23 families (160 P>2048, 220 65-2048, 100 <=64)
    - 240 unmodified SFT2 benign repeats (ARC grids & structured repeats)
    - 320 stratified 23-family clean unmodified SFT2 controls
    - 120 disjoint seed=999 Item 3 legitimate-copy oracles (copy_req across 5 families x 4 distances)
  Records post-layer residual activations at layers (34, 38, 42, 43, 44, 45) -> S3 for F2 v2
  hysteresis probe training (and shared with loop-sae for F1 v2).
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

CORPUS_V2 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-v2/loop-corpus/v2"
TARGET_LAYERS = (34, 38, 42, 43, 44, 45)
NUM_HEADS = 48
HEAD_DIM = 128

ROLE_CLEAN = 0
ROLE_SFT2_LOOP = 1
ROLE_BENIGN_ARC = 2
ROLE_ITEM3_COPY = 3

# Held-out validation families (strictly disjoint from train families)
VAL_FAMILIES = frozenset({"gpqa-diamond", "ifbench", "pdbthink", "livecodebench", "imo-proofbench"})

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
    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.scales: dict[int, torch.Tensor] = {}
        self.active = False
        self.device = device
        for L in (35, 39, 43, 46):
            model.decoder.layers[L].self_attention.linear_proj.register_forward_pre_hook(self._make_hook(L))

    def _make_hook(self, layer_idx: int):
        owner = self

        def pre_hook(_module, inputs):
            if not owner.active or layer_idx not in owner.scales:
                return inputs
            x = inputs[0]  # [S, B, 48*128]
            sc = owner.scales[layer_idx]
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
            rec.captured[layer_idx] = hidden[rec.pos_t, 0, :].to(torch.float16).cpu().numpy()

        return hook


def _forward_logits(model: torch.nn.Module, tok_ids: list[int], padded_len: int, pad_id: int, device: torch.device) -> torch.Tensor:
    toks = tok_ids + [pad_id] * (padded_len - len(tok_ids)) if len(tok_ids) < padded_len else tok_ids[:padded_len]
    input_ids = torch.tensor([toks], dtype=torch.long, device=device)
    position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
    if out.shape[0] == 1 and out.shape[1] == padded_len:
        return out[0]
    if out.shape[1] == 1 and out.shape[0] == padded_len:
        return out[:, 0, :]
    raise RuntimeError(f"Unexpected logits shape {tuple(out.shape)} for padded_len={padded_len}")


def _render_item3_oracle(it: dict[str, Any]) -> str:
    if it["family"] == "code_edits":
        lines = [
            f"def {h['fn']}(x: int) -> int:\n    acc = x * {h['scale']}\n    acc = acc + {h['offset']}\n    return acc"
            for h in it["expected"]["handlers"]
        ]
        return "```python\n" + "\n\n".join(lines) + "\n```"
    if it["family"] == "tool_retries" and it["mode"] == "progress_req":
        return "```json\n" + json.dumps(
            {"tool": "abort_task", "args": {"error_code": it["expected"]["error_code"], "reason": "non-retryable"}}
        ) + "\n```"
    return "```json\n" + json.dumps(it["expected"]) + "\n```"


def _build_item3_traces(tok: Any, max_items: int = 120) -> list[dict[str, Any]]:
    """Disjoint training seed=999 (loop-regress evaluates seed=20261229)."""
    suite = build_suite(seed=999)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in suite:
        if it.get("mode") == "copy_req":
            by_fam[it["family"]].append(it)
    per_fam = max(1, max_items // max(1, len(by_fam)))
    out: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        for idx, it in enumerate(by_fam[fam][:per_fam]):
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(p_ids, dict) or hasattr(p_ids, "input_ids"):
                p_ids = list(p_ids["input_ids"])
            r_ids = tok.encode(_render_item3_oracle(it), add_special_tokens=False)
            full = (list(p_ids) + list(r_ids))[:8192]
            if len(full) - len(p_ids) < 16:
                continue
            out.append(
                {
                    "record_id": f"item3_{it['id']}",
                    "family": f"copy_{fam}",
                    "role": ROLE_ITEM3_COPY,
                    "is_val": 1 if (idx % 5 == 0) else 0,
                    "period": 0,
                    "prompt_len": len(p_ids),
                    "onset_abs": None,
                    "token_ids": full,
                }
            )
    return out


def _prepare_corpus_trace(rec: dict[str, Any], role: int, max_seq_len: int = 10240) -> dict[str, Any] | None:
    ids = rec.get("replay_token_ids") or []
    if len(ids) < 32:
        return None
    p_len = int(rec.get("replay_prompt_len") or 0)
    onset_off = rec.get("replay_onset_resp_offset")
    onset_abs = (p_len + int(onset_off)) if onset_off is not None else None
    period = int(rec.get("period_tok") or 0)

    if len(ids) > max_seq_len:
        if onset_abs is not None and onset_abs > max_seq_len - 1024:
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
    is_val = 1 if fam in VAL_FAMILIES else 0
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


def _stratified_pick(items: list[dict[str, Any]], key_fn, target_n: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(items) <= target_n:
        return list(items)
    by_k: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_k[key_fn(it)].append(it)
    for k in by_k:
        rng.shuffle(by_k[k])
    out: list[dict[str, Any]] = []
    keys = sorted(by_k.keys(), key=str)
    ptrs = {k: 0 for k in keys}
    while len(out) < target_n:
        progressed = False
        for k in keys:
            if ptrs[k] < len(by_k[k]) and len(out) < target_n:
                out.append(by_k[k][ptrs[k]])
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def run_part_a_parallel(
    model: torch.nn.Module,
    scaler: HeadScalerHooks,
    traces_by_slice: dict[str, list[dict[str, Any]]],
    pad_id: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    """16-way parallel causal ablation across all 12 head-edit configs."""
    t0 = time.monotonic()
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
                    "token_ids": ids,
                    "pos": pos,
                    "prev_tok": np.asarray([ids[i] for i in pos], dtype=np.int64),
                    "next_tok": np.asarray([ids[i + 1] for i in pos], dtype=np.int64),
                }
            )

    # Sort by length so 16-way batches have minimal padding
    eval_items.sort(key=lambda x: len(x["token_ids"]))
    n_real = len(eval_items)
    n_batches = math.ceil(n_real / world_size)

    if rank == 0:
        print(
            f"[partA] 12 configs x {n_real} traces ({n_batches} EP=16 batches/config; {dict(Counter(x['slice'] for x in eval_items))})",
            flush=True,
        )

    # Step 1: Arm 0 baseline pass (each rank caches ONLY its own assigned traces!)
    scaler.clear()
    local_base: dict[int, dict[str, Any]] = {}
    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        it = eval_items[-1] if is_dummy else eval_items[idx]
        batch_items = eval_items[b * world_size : min(n_real, (b + 1) * world_size)]
        padded_len = int(math.ceil(max(len(x["token_ids"]) for x in batch_items) / 64) * 64)

        logits = _forward_logits(model, it["token_ids"], padded_len, pad_id, device)
        if not is_dummy:
            pos_t = torch.as_tensor(it["pos"], dtype=torch.long, device=device)
            sel = logits[pos_t].float()
            logp = F.log_softmax(sel, dim=-1)
            probs = logp.exp()
            ent = -(probs * logp).sum(dim=-1)
            top1 = sel.argmax(dim=-1)
            prev_t = torch.as_tensor(it["prev_tok"], dtype=torch.long, device=device)
            next_t = torch.as_tensor(it["next_tok"], dtype=torch.long, device=device)
            local_base[idx] = {
                "logp": logp.to(torch.bfloat16).cpu(),
                "ent": ent.cpu().numpy(),
                "top1": top1.cpu().numpy(),
                "p_self": probs.gather(1, prev_t[:, None]).squeeze(1).cpu().numpy(),
                "p_next": probs.gather(1, next_t[:, None]).squeeze(1).cpu().numpy(),
                "self_top1": (top1 == prev_t).float().cpu().numpy(),
            }
            del sel, logp, probs
        del logits

    # Step 2: Evaluate all 12 configs in parallel
    results: dict[str, Any] = {}
    for cname, cfg in ABLATION_CONFIGS.items():
        tc = time.monotonic()
        scaler.set_config(cfg)
        local_rows: list[dict[str, Any]] = []
        for b in range(n_batches):
            idx = b * world_size + rank
            is_dummy = idx >= n_real
            it = eval_items[-1] if is_dummy else eval_items[idx]
            batch_items = eval_items[b * world_size : min(n_real, (b + 1) * world_size)]
            padded_len = int(math.ceil(max(len(x["token_ids"]) for x in batch_items) / 64) * 64)

            if cname == "arm0_baseline":
                if not is_dummy:
                    bc = local_base[idx]
                    local_rows.append(
                        {
                            "slice": it["slice"],
                            "kl": 0.0,
                            "flip": 0.0,
                            "dH": 0.0,
                            "ent": float(bc["ent"].mean()),
                            "p_self": float(bc["p_self"].mean()),
                            "self_top1": float(bc["self_top1"].mean()),
                            "dP_next": 0.0,
                            "flip_off_next": 0.0,
                        }
                    )
                continue

            logits = _forward_logits(model, it["token_ids"], padded_len, pad_id, device)
            if not is_dummy:
                bc = local_base[idx]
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
                local_rows.append(
                    {
                        "slice": it["slice"],
                        "kl": float(kl_t.mean().item()),
                        "flip": float((top1 != base_top1).float().mean().item()),
                        "dH": float((ent.cpu().numpy() - bc["ent"]).mean()),
                        "ent": float(ent.mean().item()),
                        "p_self": float(p_self_t.mean().item()),
                        "self_top1": float((top1 == prev_t).float().mean().item()),
                        "dP_next": float((p_next_t.cpu().numpy() - bc["p_next"]).mean()),
                        "flip_off_next": float(((base_top1 == next_t) & (top1 != next_t)).float().mean().item()),
                    }
                )
                del sel, logp, probs, base_logp, base_p, kl_t
            del logits

        gathered: list[list[dict[str, Any]] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_rows)
        if rank == 0:
            by_slice: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for chunk in gathered:
                assert chunk is not None
                for row in chunk:
                    st = by_slice[row["slice"]]
                    for k, v in row.items():
                        if k != "slice":
                            st[k].append(float(v))
            summary = {
                sn: {m: round(float(np.mean(vals)), 5) for m, vals in md.items()}
                for sn, md in sorted(by_slice.items())
            }
            results[cname] = summary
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
    return {"elapsed_sec": round(time.monotonic() - t0, 1), "n_eval_items": n_real, "configs": results}


def run_part_b_parallel(
    model: torch.nn.Module,
    recorder: ResidualRecorder,
    traces: list[dict[str, Any]],
    out_prefix: str,
    pad_id: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, Any]:
    """16-way EP=16 parallel residual extraction across ~1,160 pure unmodified SFT2 traces."""
    t0 = time.monotonic()
    traces = sorted(traces, key=lambda x: len(x["token_ids"]))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)
    if rank == 0:
        print(f"[partB] Extracting {n_real} traces ({n_batches} EP=16 batches) across layers {TARGET_LAYERS}", flush=True)

    # Each rank accumulates its own shards locally, writes rank shard to S3, then rank 0 merges!
    out_pfx = out_prefix.rstrip("/")
    local_layers: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
    local_role: list[np.ndarray] = []
    local_win: list[np.ndarray] = []
    local_val: list[np.ndarray] = []
    local_period: list[np.ndarray] = []
    local_tidx: list[np.ndarray] = []
    local_fams: list[str] = []
    local_roles: list[int] = []
    local_ids: list[str] = []

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        tr = traces[-1] if is_dummy else traces[idx]
        batch_trs = traces[b * world_size : min(n_real, (b + 1) * world_size)]
        padded_len = int(math.ceil(max(len(x["token_ids"]) for x in batch_trs) / 64) * 64)

        if not is_dummy:
            pos, wids = _sample_positions(tr["prompt_len"], len(tr["token_ids"]), tr["onset_abs"], tr["period"])
            recorder.captured = {}
            recorder.pos_t = torch.as_tensor(pos, dtype=torch.long, device=device)
            recorder.active = len(pos) > 0
        else:
            pos, wids = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)
            recorder.active = False

        logits = _forward_logits(model, tr["token_ids"], padded_len, pad_id, device)
        recorder.active = False
        del logits

        if not is_dummy and len(pos) > 0:
            n_k = len(pos)
            for L in TARGET_LAYERS:
                local_layers[L].append(recorder.captured[L])
            local_role.append(np.full(n_k, tr["role"], dtype=np.int8))
            local_win.append(wids)
            local_val.append(np.full(n_k, tr["is_val"], dtype=np.int8))
            local_period.append(np.full(n_k, min(tr["period"], 1_000_000), dtype=np.int32))
            local_tidx.append(np.full(n_k, idx, dtype=np.int32))
            local_fams.append(tr["family"])
            local_roles.append(int(tr["role"]))
            local_ids.append(tr["record_id"])

        if rank == 0 and ((b + 1) % 10 == 0 or (b + 1) == n_batches):
            print(f"[partB] batch {b+1}/{n_batches} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Save each rank's shard to S3 so rank 0 can concatenate cleanly without huge NCCL RAM spikes
    shard_p = Path(f"/tmp/f2v2_rank{rank:02d}.npz")
    np.savez(
        shard_p,
        role_id=np.concatenate(local_role) if local_role else np.empty(0, dtype=np.int8),
        window_id=np.concatenate(local_win) if local_win else np.empty(0, dtype=np.int8),
        is_val=np.concatenate(local_val) if local_val else np.empty(0, dtype=np.int8),
        period=np.concatenate(local_period) if local_period else np.empty(0, dtype=np.int32),
        trace_idx=np.concatenate(local_tidx) if local_tidx else np.empty(0, dtype=np.int32),
        **{
            f"L{L:02d}": (np.concatenate(local_layers[L], axis=0) if local_layers[L] else np.empty((0, 6144), dtype=np.float16))
            for L in TARGET_LAYERS
        },
    )
    _write_s3_bytes(f"{out_pfx}/rank_shards/r{rank:02d}.npz", shard_p.read_bytes())
    shard_p.unlink(missing_ok=True)
    dist.barrier()

    summary: dict[str, Any] = {}
    if rank == 0:
        all_role, all_win, all_val, all_per, all_tidx = [], [], [], [], []
        all_L: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
        for r in range(world_size):
            rp = Path(f"/tmp/f2v2_merge_r{r:02d}.npz")
            rp.write_bytes(_read_s3_bytes(f"{out_pfx}/rank_shards/r{r:02d}.npz"))
            with np.load(rp, allow_pickle=False) as d:
                all_role.append(d["role_id"])
                all_win.append(d["window_id"])
                all_val.append(d["is_val"])
                all_per.append(d["period"])
                all_tidx.append(d["trace_idx"])
                for L in TARGET_LAYERS:
                    all_L[L].append(d[f"L{L:02d}"])
            rp.unlink(missing_ok=True)

        meta_p = Path("/tmp/f2v2_token_meta.npz")
        role_cat = np.concatenate(all_role)
        np.savez(
            meta_p,
            role_id=role_cat,
            window_id=np.concatenate(all_win),
            is_val=np.concatenate(all_val),
            period=np.concatenate(all_per),
            trace_idx=np.concatenate(all_tidx),
            trace_families=np.asarray([tr["family"] for tr in traces]),
            trace_roles=np.asarray([int(tr["role"]) for tr in traces], dtype=np.int8),
            trace_ids=np.asarray([tr["record_id"] for tr in traces]),
        )
        _write_s3_bytes(f"{out_pfx}/token_meta.npz", meta_p.read_bytes())
        meta_p.unlink(missing_ok=True)

        for L in TARGET_LAYERS:
            mat = np.concatenate(all_L[L], axis=0)
            lp = Path(f"/tmp/f2v2_L{L:02d}.npy")
            np.save(lp, mat)
            _write_s3_bytes(f"{out_pfx}/L{L:02d}.npy", lp.read_bytes())
            lp.unlink(missing_ok=True)
            del mat

        role_counts = Counter(int(x) for x in role_cat)
        summary = {
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "n_traces": n_real,
            "n_tokens": int(len(role_cat)),
            "layers": list(TARGET_LAYERS),
            "token_role_counts": {str(k): int(v) for k, v in sorted(role_counts.items())},
            "out_prefix": out_pfx,
        }
        _write_s3_bytes(f"{out_pfx}/manifest.json", json.dumps(summary, indent=2).encode("utf-8"))
        print(f"[partB] Merged {len(role_cat):,} tokens x {len(TARGET_LAYERS)} layers -> {out_pfx}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--corpus-v1-prefix", default=CORPUS_V2)
    parser.add_argument("--out-prefix", required=True)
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

    t_load = time.monotonic()
    if rank == 0:
        print(f"[p1_f2v2] Loading Mochi SFT2 on world_size={world_size} (EP={world_size})...", flush=True)
    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    dist.barrier()
    if rank == 0:
        print(f"[p1_f2v2] Mochi loaded in {time.monotonic() - t_load:.1f}s", flush=True)

    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    tok = AutoTokenizer.from_pretrained(args.local_metadata_dir, trust_remote_code=True)
    cpfx = args.corpus_v1_prefix.rstrip("/")

    rng = random.Random(20261229)
    sft2_real_all = [t for r in _load_jsonl_gz(f"{cpfx}/sft2_unmodified_real.jsonl.gz") if (t := _prepare_corpus_trace(r, ROLE_SFT2_LOOP)) is not None]
    sft2_benign_all = [t for r in _load_jsonl_gz(f"{cpfx}/sft2_unmodified_benign.jsonl.gz") if (t := _prepare_corpus_trace(r, ROLE_BENIGN_ARC)) is not None]
    sft2_clean_all = [t for r in _load_jsonl_gz(f"{cpfx}/sft2_unmodified_clean_ctrl.jsonl.gz") if (t := _prepare_corpus_trace(r, ROLE_CLEAN)) is not None]
    item3_traces = _build_item3_traces(tok, max_items=120)

    # Stratified balanced pure-SFT2 selection from loop-corpus/v2 (12,363 real / 744 benign / 518 clean!)
    real_gt2k = _stratified_pick([t for t in sft2_real_all if t["period"] > 2048 and t["onset_abs"] is not None], lambda x: x["family"], 160, rng)
    real_mid = _stratified_pick([t for t in sft2_real_all if 64 < t["period"] <= 2048 and t["onset_abs"] is not None], lambda x: x["family"], 220, rng)
    real_short = _stratified_pick([t for t in sft2_real_all if 0 < t["period"] <= 64 and t["onset_abs"] is not None], lambda x: x["family"], 100, rng)
    sft2_real = real_gt2k + real_mid + real_short
    sft2_benign = _stratified_pick(sft2_benign_all, lambda x: x["family"], 240, rng)
    sft2_clean = _stratified_pick(sft2_clean_all, lambda x: x["family"], 320, rng)

    # Part A: 48-trace causal P=1 ablation & safe-strong head sweep (12 configs x 3 EP=16 batches!)
    dna_traces = [t for t in sft2_clean_all if "genomeqa" in t["family"]][:6] + [t for t in sft2_real_all if "genomeqa" in t["family"]][:6]
    le2k_traces = [t for t in real_mid if t["is_val"] == 1][:12] or real_mid[:12]
    gt2k_traces = [t for t in real_gt2k if t["is_val"] == 1][:12] or real_gt2k[:12]
    clean_benign_traces = sft2_clean[:4] + sft2_benign[:4] + item3_traces[:4]

    scaler = HeadScalerHooks(model, device)
    part_a = run_part_a_parallel(
        model,
        scaler,
        {
            "genomeqa_dna": dna_traces,
            "loop_le2k": le2k_traces,
            "loop_gt2k": gt2k_traces,
            "clean_and_benign": clean_benign_traces,
        },
        pad_id,
        device,
        rank,
        world_size,
    )

    if rank == 0:
        out_pfx = args.out_prefix.rstrip("/")
        _write_s3_bytes(f"{out_pfx}/partA_p1_ablation.json", json.dumps(part_a, indent=2).encode("utf-8"))
        print("PART_A_P1_ABLATION_BEGIN", flush=True)
        print(json.dumps(part_a, indent=2), flush=True)
        print("PART_A_P1_ABLATION_END", flush=True)

    # Part B: 1,160 pure unmodified SFT2 + Item 3 traces (73 EP=16 batches -> ~90s!)
    all_part_b = sft2_real + sft2_benign + sft2_clean + item3_traces
    recorder = ResidualRecorder(model)
    part_b = run_part_b_parallel(
        model,
        recorder,
        all_part_b,
        f"{args.out_prefix.rstrip('/')}/f2_v2_activations",
        pad_id,
        device,
        rank,
        world_size,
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
