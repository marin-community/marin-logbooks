# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect L46 attention-output [6144] and KV-group-0 H00-H03 [4*head_dim] activations on Mochi SFT2.

Implements Recipe (d) of DIRECTIVE-1145-L46: capture activations directly at the head-level
site where L46H00/01 (brakes) and L46H02/03 (copiers) live (before L46's MoE MLP).
Runs on 16x GB200 via launch_collect_v2.py (~5 min on a 640-trace balanced subset of panel_v2).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import megatron.core.parallel_state as mpu
import numpy as np
import skyrl_train.models.grug_megatron_bridge  # noqa: F401
import torch
import torch.distributed as dist
from megatron.core import tensor_parallel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from collect_v2_activations import ROLE_TO_ID, SPLIT_TO_ID, WINDOW_NAMES, sample_v2_positions
from f1_collect_token_activations import _read_s3_bytes, _write_s3_bytes, load_mochi_megatron


class L46AttnRecorder:
    def __init__(self, model: torch.nn.Module) -> None:
        self.active = False
        self.positions: torch.Tensor | None = None
        self.kvg0_buf: np.ndarray | None = None
        self.attn_out_buf: np.ndarray | None = None

        layer46 = model.decoder.layers[46]
        self.n_heads = int(getattr(layer46.self_attention.config, "num_attention_heads", 48))

        def pre_hook(_module, inputs):
            if not self.active or self.positions is None:
                return
            x = inputs[0]  # [S, B, H * Dh]
            if x.ndim == 3:
                x = x[:, 0, :]
            dh = x.shape[-1] // self.n_heads
            kvg0 = x.index_select(0, self.positions)[:, : 4 * dh]  # H00..H03
            self.kvg0_buf = kvg0.detach().to(torch.float16).cpu().numpy()

        def post_hook(_module, _inputs, outputs):
            if not self.active or self.positions is None:
                return
            y = outputs[0] if isinstance(outputs, tuple) else outputs
            if y.ndim == 3:
                y = y[:, 0, :]
            self.attn_out_buf = y.index_select(0, self.positions).detach().to(torch.float16).cpu().numpy()

        layer46.self_attention.linear_proj.register_forward_pre_hook(pre_hook)
        layer46.self_attention.linear_proj.register_forward_hook(post_hook)

    def start(self, pos_arr: np.ndarray, device: torch.device) -> None:
        self.positions = torch.from_numpy(pos_arr).to(device=device, dtype=torch.long)
        self.kvg0_buf = None
        self.attn_out_buf = None
        self.active = True

    def stop(self) -> tuple[np.ndarray, np.ndarray]:
        self.active = False
        self.positions = None
        assert self.kvg0_buf is not None and self.attn_out_buf is not None
        return self.attn_out_buf, self.kvg0_buf


def _select_balanced_subset(traces: list[dict[str, Any]], max_traces: int) -> list[dict[str, Any]]:
    """Keep all val traces, all P>2048 loops, all legit_copy, and a balanced train sample."""
    if len(traces) <= max_traces:
        return traces
    must_keep = []
    rest = []
    for r in traces:
        if r.get("split") == "val" or int(r.get("period", 0)) > 2048 or r.get("role") == "legitimate_copy":
            must_keep.append(r)
        else:
            rest.append(r)
    rng = np.random.default_rng(42)
    need = max(0, max_traces - len(must_keep))
    if need < len(rest):
        # Stratify rest by role
        by_role: dict[str, list[dict[str, Any]]] = {}
        for r in rest:
            by_role.setdefault(str(r.get("role")), []).append(r)
        picked = []
        per_r = max(1, need // max(len(by_role), 1))
        for _, lst in sorted(by_role.items()):
            idx = rng.choice(len(lst), size=min(len(lst), per_r), replace=False)
            picked.extend(lst[int(i)] for i in idx)
        chosen = must_keep + picked[:need]
    else:
        chosen = must_keep + rest
    chosen.sort(key=lambda r: int(r["eval_len"]))
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--max-traces", type=int, default=768)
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
        expert_model_parallel_size=world_size,
        expert_tensor_parallel_size=1,
    )
    tensor_parallel.model_parallel_cuda_manual_seed(42)
    t0 = time.monotonic()

    raw_bytes = _read_s3_bytes(args.panel_s3)
    all_traces = [json.loads(line) for line in gzip.decompress(raw_bytes).decode("utf-8").splitlines() if line.strip()]
    traces = _select_balanced_subset(all_traces, args.max_traces)
    benches = sorted({r["benchmark"] for r in traces})
    bench_to_id = {b: i for i, b in enumerate(benches)}
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)
    if rank == 0:
        print(f"[l46_attn_collect] Selected {n_real}/{len(all_traces)} traces ({n_batches} batches)", flush=True)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, world_size)
    recorder = L46AttnRecorder(model)
    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    out_prefix = args.out_prefix.rstrip("/")
    local_dir = Path("/tmp/loopsae_l46_attn_shards")
    local_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]
        shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{rank:02d}.npz"

        batch_recs = traces[b * world_size : min(n_real, (b + 1) * world_size)]
        raw_max_len = max(int(r["eval_len"]) for r in batch_recs)
        padded_len = int(math.ceil(raw_max_len / args.pad_multiple) * args.pad_multiple)

        toks = list(rec["eval_token_ids"])
        if len(toks) < padded_len:
            toks = toks + [pad_id] * (padded_len - len(toks))
        input_ids = torch.tensor([toks], dtype=torch.long, device=device)
        position_ids = torch.arange(padded_len, dtype=torch.long, device=device).unsqueeze(0)

        t_b = time.monotonic()
        if not is_dummy:
            pos_arr, wid_arr = sample_v2_positions(rec)
            recorder.start(pos_arr, device)
        else:
            recorder.active = False

        with torch.no_grad():
            logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
            del logits
        torch.cuda.synchronize(device)

        if not is_dummy:
            attn_out, kvg0 = recorder.stop()
            k_n = int(pos_arr.size)
            lf = local_dir / f"b{b:03d}_r{rank:02d}.npz"
            np.savez(
                lf,
                attn_out=attn_out,
                kvg0=kvg0,
                pos=pos_arr.astype(np.int32),
                win_id=wid_arr.astype(np.int8),
                trace_idx=np.full(k_n, int(rec["trace_idx"]), dtype=np.int32),
                role_id=np.full(k_n, ROLE_TO_ID.get(rec["role"], 0), dtype=np.int8),
                split_id=np.full(k_n, SPLIT_TO_ID.get(rec["split"], 0), dtype=np.int8),
                bench_id=np.full(k_n, bench_to_id[rec["benchmark"]], dtype=np.int16),
                period=np.full(k_n, int(rec["period"]), dtype=np.int32),
            )
            _write_s3_bytes(shard_uri, lf.read_bytes())
            lf.unlink(missing_ok=True)
        else:
            recorder.active = False

        dist.barrier()
        if rank == 0 and ((b + 1) % 8 == 0 or b == n_batches - 1):
            print(f"[l46_attn_collect] batch {b+1}/{n_batches} done (padded={padded_len}, {time.monotonic()-t_b:.1f}s)", flush=True)

    dist.barrier()
    if rank == 0:
        attn_chunks, kvg0_chunks = [], []
        meta_cols: dict[str, list[np.ndarray]] = {
            k: [] for k in ("pos", "win_id", "trace_idx", "role_id", "split_id", "bench_id", "period")
        }
        for b in range(n_batches):
            for r in range(world_size):
                idx = b * world_size + r
                if idx >= n_real:
                    continue
                shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{r:02d}.npz"
                tp = local_dir / f"m_{b}_{r}.npz"
                tp.write_bytes(_read_s3_bytes(shard_uri))
                with np.load(tp) as d:
                    attn_chunks.append(d["attn_out"].copy())
                    kvg0_chunks.append(d["kvg0"].copy())
                    for k in meta_cols:
                        meta_cols[k].append(d[k].copy())
                tp.unlink(missing_ok=True)

        meta_merged = {k: np.concatenate(v, axis=0) for k, v in meta_cols.items()}
        mp = local_dir / "token_meta.npz"
        np.savez_compressed(mp, **meta_merged)
        _write_s3_bytes(f"{out_prefix}/token_meta.npz", mp.read_bytes())
        mp.unlink(missing_ok=True)

        for name, chunks in (("attn_out", attn_chunks), ("kvg0", kvg0_chunks)):
            arr = np.concatenate(chunks, axis=0)
            chunks.clear()
            lp = local_dir / f"l46_{name}.npy"
            np.save(lp, arr)
            _write_s3_bytes(f"{out_prefix}/l46_{name}.npy", lp.read_bytes())
            norms = np.linalg.norm(arr.astype(np.float32), axis=-1)
            print(
                f"[l46_attn_collect] Uploaded l46_{name}.npy shape={arr.shape} "
                f"norm p50={np.percentile(norms, 50):.2f} p99={np.percentile(norms, 99):.2f} max={norms.max():.2f}",
                flush=True,
            )
            lp.unlink(missing_ok=True)
            del arr

        summary = {
            "n_traces": n_real,
            "n_tokens": int(meta_merged["pos"].size),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        _write_s3_bytes(f"{out_prefix}/meta.json", json.dumps(summary, indent=2).encode("utf-8"))
        print(f"[l46_attn_collect] DONE: {json.dumps(summary)}", flush=True)

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
