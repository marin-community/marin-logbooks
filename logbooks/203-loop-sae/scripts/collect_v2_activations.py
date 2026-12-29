# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Collect single-token residual activations for expanded v2 panel (loops + controls + legitimate-copy).

Runs on 4x gb200-4x (16 GPUs, NVLink, EP=16, BF16, torch.no_grad()), streaming Mochi SFT2
step-404731 from S3 via RemoteSafetensorsTensorStore.

Records post-layer residual activations at (34, 35, 39, 42, 43, 44, 45, 46) with role_id:
  0: non_loop_control
  1: strict_loop
  2: rambling_loop
  3: legitimate_copy (benign finished ARC grids + item3 copy oracle traces + benign corpus repeats)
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
from skyrl_train.io import io

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "203-mochi-loop-v2" / "scripts"))
from f1_collect_token_activations import (
    TARGET_LAYERS,
    WINDOW_NAMES,
    TokenResidualRecorder,
    _clamp_window,
    _read_s3_bytes,
    _write_s3_bytes,
    load_mochi_megatron,
)

ROLE_TO_ID = {
    "non_loop_control": 0,
    "strict_loop": 1,
    "rambling_loop": 2,
    "legitimate_copy": 3,
}
SPLIT_TO_ID = {"train": 0, "val": 1}


def sample_v2_positions(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    prompt_len = int(rec["prompt_len"])
    eval_len = int(rec["eval_len"])
    onset = int(rec["onset_abs"])
    period = max(1, int(rec["period"]))
    role = str(rec["role"])

    lo = min(prompt_len, max(0, eval_len - 2))
    hi = max(lo + 1, eval_len - 1)

    if role == "legitimate_copy":
        # Dense coverage of the entire copy/grid response region
        w_all = _clamp_window(lo, hi, lo, hi, 384)
        w_on = _clamp_window(onset, min(hi, onset + 256), lo, hi, 192)
        pos_u = np.unique(np.concatenate([w_all, w_on]))
        return pos_u.astype(np.int64), np.full(pos_u.size, 6, dtype=np.int8)

    if role == "non_loop_control":
        pos_u = _clamp_window(lo, hi, lo, hi, 448)
        return pos_u.astype(np.int64), np.full(pos_u.size, 6, dtype=np.int8)

    far_end = max(lo + 128, onset - max(3 * period, 1024))
    far_start = max(lo, far_end - 128)
    w0 = _clamp_window(far_start, far_start + 128, lo, hi, 64)
    w1 = _clamp_window(onset - 256, onset - 128, lo, hi, 64)
    w2 = _clamp_window(onset - 128, onset - 64, lo, hi, 64)
    w3 = _clamp_window(onset - 64, onset, lo, hi, 64)
    w4 = _clamp_window(onset, onset + max(period, 96), lo, hi, 96)
    in_start = min(onset + max(period, 128), max(onset, hi - 128))
    w5 = _clamp_window(in_start, hi, lo, hi, 128)
    w6 = _clamp_window(lo, hi, lo, hi, 96)

    pos_to_wid: dict[int, int] = {}
    for wid, arr in enumerate((w6, w0, w1, w2, w3, w4, w5)):
        real_wid = 6 if wid == 0 else wid - 1
        for p in arr.tolist():
            pos_to_wid[p] = real_wid
    items = sorted(pos_to_wid.items())
    return (
        np.asarray([p for p, _ in items], dtype=np.int64),
        np.asarray([w for _, w in items], dtype=np.int8),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-s3", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--local-metadata-dir", required=True)
    parser.add_argument("--out-prefix", required=True)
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
    raw_gz = _read_s3_bytes(args.traces_s3)
    traces = [json.loads(line) for line in gzip.decompress(raw_gz).decode("utf-8").splitlines() if line.strip()]
    benches = sorted({r["benchmark"] for r in traces})
    bench_to_id = {b: i for i, b in enumerate(benches)}
    traces.sort(key=lambda r: (int(r["eval_len"]), int(r["trace_idx"])))
    n_real = len(traces)
    n_batches = math.ceil(n_real / world_size)

    if rank == 0:
        print(f"[collect_v2] n_traces={n_real} batches={n_batches} layers={TARGET_LAYERS}", flush=True)

    model, hf_config = load_mochi_megatron(args.model_source_uri, args.local_metadata_dir, ep_size=world_size)
    dist.barrier()
    if rank == 0:
        print(f"[collect_v2] Mochi loaded in {time.monotonic() - t0:.1f}s", flush=True)

    recorder = TokenResidualRecorder(model)
    raw_pad = getattr(hf_config, "pad_token_id", None)
    if raw_pad is None:
        raw_eos = getattr(hf_config, "eos_token_id", 0)
        raw_pad = raw_eos[0] if isinstance(raw_eos, (list, tuple)) else (raw_eos or 0)
    pad_id = int(raw_pad)

    out_prefix = args.out_prefix.rstrip("/")
    local_dir = Path("/tmp/loopsae_v2_shards")
    local_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_batches):
        idx = b * world_size + rank
        is_dummy = idx >= n_real
        rec = traces[-1] if is_dummy else traces[idx]
        shard_uri = f"{out_prefix}/shards/batch_{b:03d}_rank_{rank:02d}.npz"

        local_exists = 1 if (is_dummy or io.exists(shard_uri)) else 0
        exists_t = torch.tensor([local_exists], device=device, dtype=torch.int32)
        dist.all_reduce(exists_t, op=dist.ReduceOp.MIN)
        if int(exists_t.item()) == 1:
            continue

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
            acts = recorder.stop()
            k_n = int(pos_arr.size)
            lf = local_dir / f"b{b:03d}_r{rank:02d}.npz"
            np.savez(
                lf,
                acts=acts,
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
        if rank == 0 and ((b + 1) % 5 == 0 or b == n_batches - 1):
            print(f"[collect_v2] batch {b + 1}/{n_batches} done (padded={padded_len}, {time.monotonic() - t_b:.1f}s)", flush=True)

    dist.barrier()
    if rank == 0:
        print(f"[collect_v2] Merging {n_real} trace shards on rank 0...", flush=True)
        per_layer_chunks: dict[int, list[np.ndarray]] = {L: [] for L in TARGET_LAYERS}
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
                    acts = d["acts"]
                    for slot, L in enumerate(TARGET_LAYERS):
                        per_layer_chunks[L].append(acts[slot].copy())
                    for k in meta_cols:
                        meta_cols[k].append(d[k].copy())
                tp.unlink(missing_ok=True)

        meta_merged = {k: np.concatenate(v, axis=0) for k, v in meta_cols.items()}
        n_tok = int(meta_merged["pos"].size)
        mp = local_dir / "token_meta.npz"
        np.savez_compressed(mp, **meta_merged)
        _write_s3_bytes(f"{out_prefix}/token_meta.npz", mp.read_bytes())
        mp.unlink(missing_ok=True)

        for L in TARGET_LAYERS:
            arr = np.concatenate(per_layer_chunks[L], axis=0)
            per_layer_chunks[L].clear()
            lp = local_dir / f"layer_{L:02d}.npy"
            np.save(lp, arr)
            _write_s3_bytes(f"{out_prefix}/layer_{L:02d}.npy", lp.read_bytes())
            print(f"[collect_v2] Uploaded layer_{L:02d}.npy shape={arr.shape} ({lp.stat().st_size / 1e9:.2f} GB)", flush=True)
            lp.unlink(missing_ok=True)
            del arr

        summary = {
            "n_traces": n_real,
            "n_tokens": n_tok,
            "target_layers": list(TARGET_LAYERS),
            "window_names": list(WINDOW_NAMES),
            "role_to_id": ROLE_TO_ID,
            "split_to_id": SPLIT_TO_ID,
            "benchmarks": benches,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        _write_s3_bytes(f"{out_prefix}/meta.json", json.dumps(summary, indent=2).encode("utf-8"))
        print(f"[collect_v2] COMPLETE: {json.dumps(summary)}", flush=True)

    dist.barrier()
    mpu.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
